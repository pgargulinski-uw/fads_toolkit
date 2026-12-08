"""fads_tools — shared analysis tools for FPGA multichannel FADS data.

Version 0.1.0 (2026-12-01). Built from earlier analysis notebooks (261103, 261113, 261117).
See CHANGELOG.md for changes and DECISIONS.md for method choices.

Conventions (project overview, section 6):
  * droplet columns: sorted, amp1, width1, area1, fwhm1, amp2, width2, area2, fwhm2
    (all relative to the threshold: amp = max(signal) - threshold);
  * VT columns: pmt1, pmt2 [V]; t = index x sampling time (default 5 us);
  * the "signal PMT" (`sig`, 1 or 2) is set per experiment; all steps use it;
  * colours: PMT1 green, PMT2 blue, thresholds/gates grey dashed, flagged red, populations tab10.

Each analysis imports its own frozen copy of this file (run_XX/tools/), so results never change
when the shared copy changes.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

__version__ = "0.4.0.dev21"
__date__ = "2026-12-08"

DROPLET_COLS = ["sorted", "amp1", "width1", "area1", "fwhm1", "amp2", "width2", "area2", "fwhm2"]
PMT_COLOR = {1: "tab:green", 2: "tab:blue"}
PMT_ROLE_DEFAULT = {1: "fluorescence", 2: "scattering"}
GATE_STYLE = dict(color="0.45", ls="--", lw=1.2)
FLAG_COLOR = "tab:red"
POP_COLORS = [plt.get_cmap("tab10")(i) for i in range(10)]
OUTSIDE_COLOR = "0.6"
CLASS_ORDER = ["noise", "satellite", "single", "double", "subpop"]
CLASS_COLORS = {"noise": "0.75", "satellite": "tab:orange", "single": "tab:blue", "double": "tab:purple", "subpop": "tab:brown"}
# double = longer than the window at single-droplet amplitude (touching pairs etc.);
# subpop = longer than the window with amplitude differing from the band's singles by > subpop_amp_ratio
#          (long events, ~1.5–2x groups – subpopulations of unknown origin, kept and reported).

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "font.family": "DejaVu Sans",
                     "axes.grid": True, "grid.alpha": 0.3})


# =============================================================================
#  Configuration and paths
# =============================================================================
def _read_yaml(path):
    import yaml  # PyYAML
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_yaml(obj, path):
    import yaml
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def find_data_root(analysis_root: Path | None = None) -> Path:
    """Location of FADS_data. Order: env FADS_DATA_ROOT, ~/.fads_local.yaml, then the nearest local_config.yaml
    in *analysis_root* or any folder above it (0.4.0.dev17: chip-subfolder analyses such as
    <FADS_analysis>/<experiment>/SADS sit one level deeper and found no local_config.yaml before)."""
    if os.environ.get("FADS_DATA_ROOT"):
        return Path(os.environ["FADS_DATA_ROOT"])
    cands = [Path.home() / ".fads_local.yaml"]
    if analysis_root is not None:
        start = Path(analysis_root).resolve()
        cands += [d / "local_config.yaml" for d in [start, *start.parents]]
    for c in cands:
        if c.exists():
            return Path(_read_yaml(c)["data_root"])
    raise FileNotFoundError("data_root not set: set FADS_DATA_ROOT or create local_config.yaml with 'data_root: <path to FADS_data>' "
                            "in FADS_analysis (or any folder above the analysis)")


def load_defaults(path) -> dict:
    return _read_yaml(path)


def deep_update(base: dict, new: dict) -> dict:
    out = dict(base)
    for k, v in (new or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


# =============================================================================
#  Run context
# =============================================================================
class Run:
    """Everything one per-run notebook needs: metadata row, file paths, parameters, output folders."""

    def __init__(self, run_dir, data_root=None):
        self.dir = Path(run_dir).resolve()
        self.cfg = _read_yaml(self.dir / "config.yaml")
        self.analysis_dir = self.dir.parents[1]          # <experiment>/runs/run_XX -> <experiment>
        self.analysis_root = self.analysis_dir.parent     # FADS_analysis
        self.data_root = Path(data_root) if data_root else find_data_root(self.analysis_root)
        exp = self.cfg["experiment"]
        self.data_dir = self.data_root / exp.get("data_folder", exp["name"])
        self.raw_dir = self.data_dir / exp.get("raw_subfolder", "") if exp.get("raw_subfolder") else self.data_dir
        runs = read_runs_csv(self.data_dir / "runs.csv")
        rid = str(self.cfg["run_id"])
        if rid not in runs.index:
            raise KeyError(f"run {rid} not in runs.csv")
        self.meta = runs.loc[rid]
        self.run_id = rid
        self.sig = int(self.cfg.get("signal_pmt", 2))
        self.p = self.cfg["params"]
        for sub in ["tables", "figures", "cache"]:
            (self.dir / sub).mkdir(exist_ok=True)

    # -- files ---------------------------------------------------------------
    @property
    def droplets_path(self):
        f = str(self.meta.get("droplets_file", "") or "")
        return self.raw_dir / f if f else None

    @property
    def vt_path(self):
        f = str(self.meta.get("vt_file", "") or "")
        return self.raw_dir / f if f else None

    @property
    def vt_after_path(self):
        """Second VT recorded after the droplets file (runs.csv `vt_file_after`; VT → droplets → VT, since 0.4.0)."""
        f = str(self.meta.get("vt_file_after", "") or "")
        return self.raw_dir / f if f else None

    def session_trace_path(self, kind):
        """Per-session reference trace (since 0.4.0): kind = 'laser_off' (dark offset), 'no_droplets'
        (oil flowing, laser on) or 'laser_off_droplets' (laser off, droplets flowing; 0.4.0.dev16).
        File name from config.yaml `experiment.<kind>_file`, else from
        experiment.yaml in the data folder; None when not recorded. Each is optional on its own."""
        key = f"{kind}_file"
        f = self.cfg.get("experiment", {}).get(key)
        if not f and (self.data_dir / "experiment.yaml").exists():
            f = _read_yaml(self.data_dir / "experiment.yaml").get(key)
        return self.raw_dir / str(f) if f else None

    @property
    def threshold_source(self):
        """'metadata' (runs.csv), 'assumed' (config params.threshold_assumed_v) or 'unknown'."""
        v = str(self.meta.get(f"threshold{self.sig}", "")).strip().lower()
        if v not in ("", "nan", "unknown"):
            return "metadata"
        return "assumed" if self.p.get("threshold_assumed_v") is not None else "unknown"

    @property
    def threshold(self):
        """Threshold from runs.csv; if missing ('' / 'unknown'), params.threshold_assumed_v (since 0.3.1)."""
        src = self.threshold_source
        if src == "metadata":
            return float(self.meta.get(f"threshold{self.sig}"))
        if src == "assumed":
            return float(self.p["threshold_assumed_v"])
        return None

    def threshold_flags(self):
        if self.threshold_source == "assumed":
            return [("warning", f"threshold not in metadata – ASSUMED {self.threshold} V ({self.p.get('threshold_assumed_note', 'params.threshold_assumed_v')}); "
                                "affects saturation level and threshold−baseline only")]
        if self.threshold_source == "unknown":
            return [("warning", "threshold not recorded (no assumed value): saturation only from a pile of events at the maximum "
                                "amplitude; amplitude above VT baseline not available")]
        return []

    def saturation_level(self, amps):
        """Amplitude [V] from which events count as saturated, or None (since 0.3.2).

        Known threshold: detector_max_v − threshold − saturation_margin_v.
        Unknown threshold: saturated events all sit at the same maximum amplitude, so a pile of
        ≥ saturation_min_pile events at max(amps) gives max(amps) − margin (as step 2
        `threshold_inferred_V`); no pile → None (no event reached the detector limit)."""
        mg = self.p.get("saturation_margin_v", 0.01)
        if self.threshold is not None:
            return self.p.get("detector_max_v", 10.0) - self.threshold - mg
        a = np.asarray(amps, float)
        if len(a) and (a >= a.max() - 0.0005).sum() >= self.p.get("saturation_min_pile", 3):
            return float(a.max()) - mg
        return None

    def table(self, name):
        return self.dir / "tables" / name

    def fig(self, name):
        return self.dir / "figures" / name

    @property
    def chip(self):
        """Microfluidic chip of this run (backlog item 8, 0.4.0.dev19): runs.csv `chip`, else config.yaml
        `experiment.chip`, else experiment.yaml `chip` in the data folder; None when not recorded."""
        for v in (self.meta.get("chip", ""), self.cfg.get("experiment", {}).get("chip"),
                  _read_yaml(self.data_dir / "experiment.yaml").get("chip") if (self.data_dir / "experiment.yaml").exists() else None):
            if chip_tokens(v):
                return str(v).strip()
        return None

    def label(self):
        return f"run {self.run_id} – {self.meta.get('sample', '')} – chip {self.chip or 'not recorded'}"

    def header(self):
        m = self.meta
        rows = [("run", self.run_id), ("chip", self.chip or "not recorded"), ("sample", m.get("sample", "")), ("droplets file", m.get("droplets_file", "") or "—"),
                ("VT file", m.get("vt_file", "") or "—")] + \
               ([("VT file after", m.get("vt_file_after"))] if m.get("vt_file_after", "") else []) + \
               [("signal PMT", f"PMT{self.sig} ({m.get('signal_pmt', '')})"),
                (f"gain{self.sig} [V]", m.get(f"gain{self.sig}", "")), (f"threshold{self.sig} [V]", self.threshold),
                ("flows sample [uL/h]", f"{m.get('flow_sample1', '')} / {m.get('flow_sample2', '') or '—'}"),
                ("flow RI [uL/h]", m.get("flow_RI", "")), ("realigned", m.get("realigned", "")),
                ("tools", f"fads_tools {self.cfg.get('tools_version', '?')}")]
        return pd.DataFrame(rows, columns=["field", "value"]).set_index("field")


def read_runs_csv(path) -> pd.DataFrame:
    r = pd.read_csv(path, dtype=str).fillna("")
    key = "run_id" if "run_id" in r.columns else "index"
    return r.set_index(key, drop=False)


# =============================================================================
#  Loading
# =============================================================================
def detect_decimal(path, n_lines=20) -> str:
    """',' (Polish locale, older files) or '.' — from the first data lines."""
    with open(path, encoding="latin-1") as f:
        f.readline()
        lines = [f.readline() for _ in range(n_lines)]
    txt = "".join(lines)
    return "," if re.search(r"\d,\d", txt) else "."


def load_droplets(path) -> pd.DataFrame:
    dec = detect_decimal(path)
    df = pd.read_csv(path, sep="\t", decimal=dec)
    if df.shape[1] != 9:
        raise ValueError(f"{path}: expected 9 columns, got {df.shape[1]}")
    df.columns = DROPLET_COLS
    df.attrs.update(decimal=dec, source=str(path))
    return df


def load_vt(path, sampling_us=5.0) -> pd.DataFrame:
    dec = detect_decimal(path)
    v = pd.read_csv(path, sep="\t", decimal=dec, dtype=np.float32)
    v.columns = ["pmt1", "pmt2"]
    v.attrs.update(decimal=dec, source=str(path), sampling_us=sampling_us)
    return v


# =============================================================================
#  Step 2 – QC
# =============================================================================
def vt_baseline(x, method="median"):
    return float(np.median(x)) if method == "median" else float(np.percentile(x, 5))


def vt_noise_sd(x, baseline, window=0.1):
    """Baseline noise: robust SD (1.4826 x MAD) of samples within +-window V of the baseline (pulses excluded)."""
    lo = x[np.abs(x - baseline) < window]
    if len(lo) < 100:
        return np.nan
    return float(1.4826 * np.median(np.abs(lo - np.median(lo))))


def segment_vt(x, baseline, level=0.03, medfilt=9, merge_gap=10, sampling_us=5.0):
    """Pulses in a VT channel: contiguous runs of median-filtered (signal - baseline) > level.
    Gaps shorter than merge_gap samples are merged. Returns one row per pulse (261117 method)."""
    s = median_filter(x - baseline, medfilt)
    on = np.r_[0, (s > level).astype(np.int8), 0]
    e = np.flatnonzero(np.diff(on))
    if len(e) == 0:
        return pd.DataFrame(columns=["start", "end", "amp_V", "plateau_V", "width_us", "fwhm_us"])
    st, en = e[::2], e[1::2]
    m = [[st[0], en[0]]]
    for a, b in zip(st[1:], en[1:]):
        if a - m[-1][1] < merge_gap:
            m[-1][1] = b
        else:
            m.append([a, b])
    rows = []
    for a, b in m:
        seg = s[a:b]
        mx = float(seg.max())
        top = seg[seg > 0.8 * mx]
        rows.append(dict(start=a, end=b, amp_V=mx, plateau_V=float(np.median(top)),
                         width_us=(b - a) * sampling_us, fwhm_us=float((seg > mx / 2).sum() * sampling_us)))
    return pd.DataFrame(rows)


def qc_vt(vt: pd.DataFrame, sig: int, threshold: float | None, p: dict) -> dict:
    us = vt.attrs.get("sampling_us", 5.0)
    x = vt[f"pmt{sig}"].to_numpy(np.float64)
    other = 3 - sig
    xo = vt[f"pmt{other}"].to_numpy(np.float64)
    base = vt_baseline(x)
    n = len(x)
    dur = n * us * 1e-6
    noise = vt_noise_sd(x, base)
    level = max(p.get("vt_event_level_v", 0.03), 5 * noise) if noise == noise else p.get("vt_event_level_v", 0.03)
    pulses = segment_vt(x, base, level=level, sampling_us=us)
    pulses["above_threshold"] = (pulses["amp_V"] + base > threshold) if threshold is not None else True
    pulses_thr = pulses[pulses["above_threshold"]]
    big = pulses[pulses["fwhm_us"] >= p.get("vt_min_pulse_fwhm_us", 200)]   # droplet-like pulses
    sec = int(round(1 / (us * 1e-6)))
    first = vt_baseline(x[:sec]); last = vt_baseline(x[-sec:])
    seg = baseline_segments(x, p.get("baseline_wander_segments", 10), p.get("baseline_wander_percentile", 20))
    wander = float(seg.max() - seg.min())
    dip = p.get("clog_dip_v", 0.3)
    return dict(
        vt_samples=n, vt_duration_s=round(dur, 3), vt_decimal=vt.attrs.get("decimal"),
        baseline_V=round(base, 4), noise_sd_V=round(noise, 5),
        baseline_first_s_V=round(first, 4), baseline_last_s_V=round(last, 4),
        threshold_minus_baseline_V=round(threshold - base, 4) if threshold is not None else np.nan,
        vt_event_level_V=round(level, 4),
        vt_pulses=len(pulses), vt_pulse_rate_hz=round(len(pulses) / dur, 1),
        vt_droplet_like_pulses=len(big),
        vt_droplet_like_below_threshold=int((~big["above_threshold"]).sum()) if len(big) else 0,
        vt_pulses_above_threshold=len(pulses_thr), vt_rate_above_threshold_hz=round(len(pulses_thr) / dur, 1),
        vt_pulse_fwhm_median_us=round(float(pulses_thr["fwhm_us"].median()), 0) if len(pulses_thr) else np.nan,
        vt_pulse_plateau_median_V=round(float(pulses_thr["plateau_V"].median()), 3) if len(pulses_thr) else np.nan,
        vt_frac_samples_saturated=round(float(np.mean(x >= p.get("detector_max_v", 10.0) - 0.005)), 5),
        other_pmt_range_V=round(float(xo.max() - xo.min()), 4),
        other_pmt_active=bool(xo.max() - xo.min() > 0.05),
        # 0.4.0: baseline wander within the VT and the clog signature (samples far below baseline)
        baseline_wander_V=round(wander, 4), baseline_wander_rel=round(wander / base, 4) if base > 0 else np.nan,
        frac_below_baseline_dip=round(float(np.mean(x < base - dip)), 5),
    ), pulses


def baseline_segments(x, n=10, pct=20):
    """Baseline per segment: the pct-th percentile of each of n equal segments (pulses lie above the
    baseline, so a low percentile follows the baseline even with many droplets). Since 0.4.0."""
    return np.array([np.percentile(s, pct) for s in np.array_split(np.asarray(x, np.float64), n)])


def qc_droplets(df: pd.DataFrame, sig: int, threshold: float | None, p: dict) -> dict:
    a = df[f"amp{sig}"]
    other = 3 - sig
    vmax = p.get("detector_max_v", 10.0)
    amax = float(a.max()) if len(a) else np.nan
    cap_n = int((a >= amax - 0.0005).sum()) if len(a) else 0
    inferred = round(vmax - amax, 3) if len(a) and cap_n >= p.get("saturation_min_pile", 3) else np.nan
    thr = threshold if threshold is not None else inferred
    sat = a >= (vmax - thr - p.get("saturation_margin_v", 0.01)) if thr == thr else pd.Series(False, index=a.index)
    noise = a < p["noise_cut_v"]
    big = a[~noise]
    modes = width_modes(df.loc[~noise, f"fwhm{sig}"]) if (~noise).sum() > 50 else []
    return dict(
        n_events=len(df), droplets_decimal=df.attrs.get("decimal"),
        n_sorted=int(df["sorted"].sum()),
        n_signal_pmt_zero=int((a == 0).sum()),
        n_other_pmt_nonzero=int((df[f"amp{other}"] > 0).sum()),
        n_noise=int(noise.sum()), frac_noise=round(float(noise.mean()), 4),
        amp_max_V=round(amax, 4), n_at_amp_max=cap_n,
        threshold_meta_V=threshold, threshold_inferred_V=inferred,
        n_saturated=int(sat.sum()), frac_saturated=round(float(sat.mean()), 4),
        amp_median_V=round(float(big.median()), 4) if len(big) else np.nan,
        amp_p5_V=round(float(big.quantile(0.05)), 4) if len(big) else np.nan,
        amp_p95_V=round(float(big.quantile(0.95)), 4) if len(big) else np.nan,
        width_median_us=float(df.loc[~noise, f"width{sig}"].median()) if len(big) else np.nan,
        fwhm_median_us=float(df.loc[~noise, f"fwhm{sig}"].median()) if len(big) else np.nan,
        fwhm_modes=";".join(f"{m:.0f}us:{fr*100:.0f}%" for m, fr in modes),
        n_fwhm_modes=len(modes),
    )


def width_modes(values, bw=0.05, min_prom=0.05, half_width_log=0.08):
    """Modes of log10(width/FWHM) (KDE maxima) with the fraction of events within +-half_width_log of each."""
    x = np.log10(np.asarray(values, float)[np.asarray(values) > 0])
    g = np.linspace(x.min(), x.max(), 1000)
    k = gaussian_kde(x, bw)(g)
    pk, _ = find_peaks(k, prominence=min_prom * k.max())
    return [(10 ** g[i], float(np.mean(np.abs(x - g[i]) < half_width_log))) for i in pk]


def qc_flags(q: dict, prev: pd.DataFrame | None, p: dict) -> list[tuple[str, str]]:
    """List of (level, text). level: warning | blocking | info."""
    f = []
    tm, ti = q.get("threshold_meta_V"), q.get("threshold_inferred_V")
    if tm is not None and ti == ti and abs(tm - ti) > 0.02:
        f.append(("warning", f"threshold from saturation peak {ti} V differs from metadata {tm} V"))
    if q.get("n_events", 1) == 0:
        f.append(("blocking", "droplets file is empty (header only)"))
    if q.get("frac_noise", 0) > p.get("flag_max_noise_fraction", 0.3):
        f.append(("warning", f"{q['frac_noise']*100:.0f} % of events below noise cut {p['noise_cut_v']} V"))
    if q.get("frac_saturated", 0) > p.get("flag_max_saturated_fraction", 0.05):
        f.append(("warning", f"{q['frac_saturated']*100:.1f} % of events saturated"))
    if q.get("n_signal_pmt_zero", 0) and q.get("n_events") and q["n_signal_pmt_zero"] / q["n_events"] > 0.5:
        f.append(("blocking", "signal PMT has no pulse in most events"))
    g = q.get("threshold_minus_baseline_V", np.nan)
    if g == g and g < p.get("flag_min_threshold_gap_v", 0.1):
        f.append(("warning", f"threshold only {g:.3f} V above VT baseline"))
    if q.get("n_fwhm_modes", 1) > 1:
        f.append(("warning", f"{q['n_fwhm_modes']} FWHM modes ({q['fwhm_modes']}) – more than one event type (singles + doubles/satellites?)"))
    nb, nl = q.get("vt_droplet_like_below_threshold", 0), q.get("vt_droplet_like_pulses", 0)
    if nl and nb / nl > 0.05:
        f.append(("warning", f"{nb}/{nl} droplet-like VT pulses ({nb/nl*100:.0f} %) stay below the threshold (not in droplets file)"))
    if tm is not None and ti != ti and q.get("n_at_amp_max", 0) < p.get("saturation_min_pile", 3):
        f.append(("info", f"threshold not checkable from saturation (only {q.get('n_at_amp_max')} events at max)"))
    if q.get("other_pmt_active") and not p.get("other_pmt_expected", False):
        f.append(("info", "other PMT shows signal in VT although marked inactive"))
    if q.get("vt_frac_samples_saturated", 0) > 0.001:
        f.append(("info", f"{q['vt_frac_samples_saturated']*100:.2f} % of VT samples at detector maximum"))
    if prev is not None and len(prev):
        for col, lab, tol in [("baseline_V", "baseline", 0.05), ("vt_rate_above_threshold_hz", "pulse rate", 0.4),
                              ("amp_median_V", "median amplitude", 0.3)]:
            if col in prev and q.get(col) == q.get(col) and q.get(col) is not None:
                ref = pd.to_numeric(prev[col], errors="coerce").dropna()
                if len(ref):
                    r = ref.iloc[-1]
                    rid = prev.loc[ref.index[-1], "run_id"]          # last run that HAS this value
                    if col == "baseline_V":
                        if abs(q[col] - r) > tol:
                            f.append(("info", f"{lab} {q[col]:.3f} V vs {r:.3f} V in run {rid}"))
                    elif r > 0 and abs(q[col] / r - 1) > tol:
                        f.append(("info", f"{lab} {q[col]:.3g} vs {r:.3g} in run {rid} ({(q[col]/r-1)*100:+.0f} %)"))
    return f


def previous_runs(run: Run, table_name: str) -> pd.DataFrame | None:
    """Collect a fixed-name table from runs already analysed (ordered by analysis_order in runs.csv)."""
    rows = []
    for d in sorted((run.analysis_dir / "runs").glob("run_*")):
        if d.resolve() == run.dir:
            continue
        t = d / "tables" / table_name
        if t.exists():
            x = pd.read_csv(t)
            rows.append(x)
    if not rows:
        return None
    out = pd.concat(rows, ignore_index=True)
    if "analysis_order" in out:
        out = out.sort_values("analysis_order")
    return out


def _flags_footer(fig, flags, y0=0.035, dy=0.03):
    """Flags as text lines under the panels (red = warning/blocking, grey = info)."""
    if not flags:
        fig.text(0.01, y0, "FLAGS: none", fontsize=10, color="0.3")
        return
    for i, (lev, txt) in enumerate(flags):
        fig.text(0.01, y0 - i * dy, f"{lev.upper()}: {txt}", fontsize=10,
                 color=FLAG_COLOR if lev != "info" else "0.3", fontweight="bold" if lev == "blocking" else "normal")


def _log_ticks(ax, axis="x"):
    """Plain log ticks: 1-2-5 per decade for short ranges, one per decade when the range exceeds 3 decades."""
    from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    subs = (1,) if hi / max(lo, 1e-12) > 1e3 else (1, 2, 5)
    a.set_major_locator(LogLocator(base=10, subs=subs))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def _plain_log_x(ax, axis="x"):
    """Plain numbers (1, 2, 5, 10, 20 …) on a log axis instead of 2×10^0 labels."""
    from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def plot_step2_checkpoint(run: Run, df, vt, pulses, q, flags, prev, out_png):
    sig, thr = run.sig, run.threshold
    c = PMT_COLOR[sig]
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], hspace=0.45, wspace=0.28)
    fig.suptitle(f"Step 2 – QC  |  {run.label()}  |  {run.meta.get('signal_pmt', '') or f'PMT{sig}'}", fontsize=13, fontweight="bold", x=0.01, ha="left")

    # VT snippet
    ax = fig.add_subplot(gs[0, :2])
    if vt is not None:
        us = vt.attrs.get("sampling_us", 5.0)
        x = vt[f"pmt{sig}"].to_numpy()
        i0 = int(pulses["start"].iloc[0]) - 2000 if len(pulses) else 0
        i0 = max(i0, 0); n = int(run.p.get("vt_snippet_ms", 100) * 1000 / us)
        seg = x[i0:i0 + n]
        t = np.arange(len(seg)) * us / 1000
        ax.plot(t, seg, color=c, lw=0.7, label=f"PMT{sig}")
        b_vt = q.get("vt_before_baseline_V", q["baseline_V"])        # this VT's own baseline (0.4.0)
        ax.axhline(b_vt, color="k", lw=0.8, alpha=0.6,
                   label=f"baseline {b_vt:.3f} V" + (" (VT before)" if "vt_before_baseline_V" in q else ""))
        if thr is not None:
            ax.axhline(thr, **GATE_STYLE, label=f"threshold {thr} V" + (" (ASSUMED)" if run.threshold_source == "assumed" else ""))
        ax.set_xlabel("time [ms] (from first pulse − 10 ms)"); ax.set_ylabel("V")
        ax.set_title(f"VT snippet ({Path(str(run.vt_path)).name})", loc="left"); ax.legend(fontsize=8, loc="upper right")
    else:
        ax.text(0.5, 0.5, "no VT file for this run", ha="center", va="center", transform=ax.transAxes); ax.set_axis_off()

    # key numbers
    ax = fig.add_subplot(gs[0, 2]); ax.set_axis_off()
    keys = [("events", "n_events"), ("noise (< cut)", "frac_noise"), ("saturated", "frac_saturated"),
            ("threshold meta / inferred", None), ("median amp [V]", "amp_median_V"), ("median width [µs]", "width_median_us"),
            ("median FWHM [µs]", "fwhm_median_us"), ("run baseline [V]", "baseline_V"), ("VT noise SD [V]", "noise_sd_V"),
            ("FWHM modes", "fwhm_modes"),
            ("thr − baseline [V]", "threshold_minus_baseline_V"), ("VT pulses > thr [1/s]", "vt_rate_above_threshold_hz"),
            ("VT droplet-like < thr", "vt_droplet_like_below_threshold"),
            ("VT duration [s]", "vt_duration_s")]
    if "vt_after_baseline_V" in q:
        keys += [("VT before / after [V]", "_ba"), ("baseline change", "baseline_change_rel")]
    lines = []
    for lab, k in keys:
        if k is None:
            v = f"{q.get('threshold_meta_V')} / {q.get('threshold_inferred_V')}"
        elif k == "_ba":
            v = f"{q['vt_before_baseline_V']:.3f} / {q['vt_after_baseline_V']:.3f}"
        else:
            v = q.get(k, "—")
            if isinstance(v, float) and (k.startswith("frac") or k.endswith("_rel")):
                v = f"{v*100:+.1f} %" if k == "baseline_change_rel" else f"{v*100:.1f} %"
        lines.append(f"{lab:<26s} {v}")
    ax.text(0, 1, "Key numbers\n" + "\n".join(lines), va="top", family="DejaVu Sans Mono",
            fontsize=9 if len(lines) <= 15 else 7.5, linespacing=1.1)
    _flags_footer(fig, flags)

    if df is not None and len(df):
        a = df[f"amp{sig}"]; ok = a >= run.p["noise_cut_v"]
        # width histogram
        for j, (col, lab) in enumerate([(f"width{sig}", "Width"), (f"fwhm{sig}", "FWHM")]):
            ax = fig.add_subplot(gs[1, j])
            v = df.loc[ok, col]; v = v[v > 0]
            bins = np.geomspace(max(v.min(), 5), v.max() * 1.05, 120) if len(v) else 50
            ax.hist(v, bins=bins, color=c, alpha=0.85)
            ax.set_xscale("log"); ax.set_yscale("log"); _plain_log_x(ax)
            ax.set_xlabel(f"PMT{sig} {lab} [µs]"); ax.set_ylabel("events")
            ax.set_title(f"{lab} (events ≥ noise cut, n={ok.sum()})", loc="left")
        # 2D amp vs fwhm
        ax = fig.add_subplot(gs[1, 2])
        d = df[ok & (df[f"fwhm{sig}"] > 0)]
        if len(d) > 10:
            ax.hist2d(d[f"fwhm{sig}"], d[f"amp{sig}"], bins=[np.geomspace(max(d[f'fwhm{sig}'].min(), 5), d[f'fwhm{sig}'].max() * 1.05, 80),
                                                             np.geomspace(run.p["noise_cut_v"], max(d[f'amp{sig}'].max(), 0.1) * 1.05, 80)],
                      norm=LogNorm(), cmap="Blues" if sig == 2 else "Greens", cmin=1)
            ax.set_xscale("log"); ax.set_yscale("log"); _plain_log_x(ax)
        ax.set_xlabel(f"PMT{sig} FWHM [µs]"); ax.set_ylabel(f"PMT{sig} amplitude [V]"); ax.set_title("amplitude vs FWHM", loc="left")
        # amplitude lin + log
        ax = fig.add_subplot(gs[2, 0])
        ax.hist(a, bins=200, color=c, alpha=0.85)
        if thr is not None:
            ax.axvline(run.p.get("detector_max_v", 10) - thr, color=FLAG_COLOR, ls="--", lw=1, label="saturation (10 V − thr)")
        ax.axvline(run.p["noise_cut_v"], **GATE_STYLE, label=f"noise cut {run.p['noise_cut_v']} V")
        ax.set_yscale("log"); ax.set_xlabel(f"PMT{sig} amplitude [V] (rel. to threshold)"); ax.set_ylabel("events")
        ax.set_title("amplitude (linear x)", loc="left"); ax.legend(fontsize=8)
        ax = fig.add_subplot(gs[2, 1])
        aa = a[a > 0]
        ax.hist(np.log10(aa), bins=200, color=c, alpha=0.85)
        ax.axvline(np.log10(run.p["noise_cut_v"]), **GATE_STYLE)
        ax.set_xlabel(f"log₁₀ PMT{sig} amplitude [log V]"); ax.set_ylabel("events"); ax.set_title("amplitude (log x)", loc="left")
    else:
        ax = fig.add_subplot(gs[1:, :2]); ax.set_axis_off()
        ax.text(0.5, 0.5, "no droplets file – VT-only QC", ha="center", va="center", fontsize=14)
        if vt is not None and len(pulses):
            ax = fig.add_subplot(gs[2, 0])
            ax.hist(pulses["plateau_V"], bins=100, color=c); ax.set_yscale("log")
            ax.set_xlabel("VT pulse plateau above baseline [V]"); ax.set_title("VT pulses", loc="left")

    # comparison with earlier runs
    ax = fig.add_subplot(gs[2, 2])
    if prev is not None and len(prev):
        pr = pd.concat([prev, pd.DataFrame([dict(q, run_id=run.run_id)])], ignore_index=True)
        xs = np.arange(len(pr))
        ax.plot(xs, pr["amp_median_V"], "o-", color=c, label="median amp [V]")
        if "baseline_V" in pr:
            ax.plot(xs, pr["baseline_V"], "s--", color="k", alpha=0.6, label="VT baseline [V]")
        ax.set_xticks(xs); ax.set_xticklabels(pr["run_id"].astype(str), rotation=90, fontsize=7)
        ax.legend(fontsize=7); ax.set_title("vs runs already analysed", loc="left")
    else:
        ax.set_axis_off(); ax.text(0.5, 0.5, "first analysed run –\nno earlier runs to compare", ha="center", va="center")
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    return fig


def run_step2(run: Run, show=True) -> dict:
    p = run.p
    df = load_droplets(run.droplets_path) if run.droplets_path else None
    vt = load_vt(run.vt_path, p.get("sampling_us", 5.0)) if run.vt_path else None
    vt_a = load_vt(run.vt_after_path, p.get("sampling_us", 5.0)) if run.vt_after_path else None
    if vt is None and vt_a is not None:          # only a VT after: use it as the run's VT
        vt, vt_a = vt_a, None
    q = dict(run_id=run.run_id, analysis_order=run.meta.get("analysis_order", ""))
    pulses, pulses_a = pd.DataFrame(), pd.DataFrame()
    if df is not None:
        q.update(qc_droplets(df, run.sig, run.threshold, p))
    if vt is not None:
        qv, pulses = qc_vt(vt, run.sig, run.threshold, p)
        q.update(qv)
        pulses.to_csv(run.dir / "cache" / "vt_pulses.csv", index=False)
        q["baseline_source"] = "VT"
    else:
        q["baseline_source"] = "none"
    if vt_a is not None:
        qa, pulses_a = qc_vt(vt_a, run.sig, run.threshold, p)
        pulses_a.to_csv(run.dir / "cache" / "vt_pulses_after.csv", index=False)
        q.update(combine_vt_baselines(q, qa, run.threshold))
    q["threshold_source"] = run.threshold_source
    prev = previous_runs(run, "qc_summary.csv")
    flags = run.threshold_flags() + qc_flags(q, prev, p)
    if not run.table("baseline_run.csv").exists():
        flags.append(("info", "step 2a (baseline) not run – baseline trend/swings, clog and reference checks are there"))
    q["flags"] = " | ".join(f"{l}: {t}" for l, t in flags)
    pd.DataFrame([q]).to_csv(run.table("qc_summary.csv"), index=False)
    fig = plot_step2_checkpoint(run, df, vt, pulses, q, flags, prev, run.dir / "step2_checkpoint.png")
    write_step_summary(run, 2, "QC", {k: v for k, v in q.items() if k not in ("flags",)}, flags,
                       params={k: p.get(k) for k in ["noise_cut_v", "vt_event_level_v", "saturation_margin_v", "sampling_us"]})
    if show:
        plt.show()
    else:
        plt.close(fig)
    return dict(qc=q, flags=flags, droplets=df, vt=vt, pulses=pulses, vt_after=vt_a, pulses_after=pulses_a)


def combine_vt_baselines(q: dict, qa: dict, threshold: float | None) -> dict:
    """Two VTs per run (VT before → droplets → VT after, since 0.4.0). The run's baseline_V becomes the
    mean of both (Paweł 2026-12-03), with half the change as its uncertainty; both baselines and the
    change are kept. VT pulse statistics stay those of the VT before (cache/vt_pulses.csv)."""
    b0, b1 = q["baseline_V"], qa["baseline_V"]
    mean = round((b0 + b1) / 2, 4)
    out = dict(vt_before_baseline_V=b0, vt_after_baseline_V=b1,
               baseline_change_V=round(b1 - b0, 4), baseline_change_rel=round((b1 - b0) / b0, 4) if b0 > 0 else np.nan,
               baseline_V=mean, baseline_unc_V=round(abs(b1 - b0) / 2, 4),
               baseline_source="mean of VT before/after",
               threshold_minus_baseline_V=round(threshold - mean, 4) if threshold is not None else np.nan)
    for k in ["noise_sd_V", "vt_duration_s", "vt_rate_above_threshold_hz", "vt_pulse_plateau_median_V",
              "baseline_wander_V", "baseline_wander_rel", "frac_below_baseline_dip"]:
        out[f"vt_after_{k.replace('vt_', '', 1)}"] = qa.get(k)
    return out


# =============================================================================
#  Step 2a – Baseline (since 0.4.0; first per-run step, before step 2 QC)
# =============================================================================
# Defaults used when a run's config.yaml predates them (Paweł 2026-12-03: limits 2 % / 4 % / 0.6 %).
DEFAULT_BASELINE = dict(
    baseline_window_ms=50,            # one baseline value per window (median of samples outside droplet pulses)
    baseline_mask_margin=0.5,         # pulses cut out with this fraction of their length added on each side
    baseline_min_coverage=0.1,        # skip windows with less than this fraction of samples left
    baseline_slow_window_s=0.5,       # running median separating slow (>= this) from fast (< this) swings
    flag_max_baseline_trend_rel=0.02,  # |straight-line change over the recording| / baseline
    flag_max_baseline_slow_rel=0.04,   # range of the slow (running-median) curve / baseline
    flag_max_baseline_fast_rel=0.006,  # SD of the fast part / baseline
    flag_max_baseline_change_rel=0.03,  # VT before -> VT after
    clog_dip_v=0.3, clog_dip_fraction=0.01, clog_baseline_factor=3.0,
)
BASELINE_COLORS = {"trend": "tab:red", "slow": "tab:green", "fast": "tab:purple"}


def _bp(p: dict, k: str):
    return p.get(k, DEFAULT_BASELINE[k])


def baseline_trace(x, p: dict, sampling_us: float = 5.0) -> pd.DataFrame:
    """Baseline every `baseline_window_ms`: droplet pulses (segment_vt at max(vt_event_level_v, 5 × noise SD))
    are cut out with `baseline_mask_margin` × pulse length on each side; the median of the remaining samples
    gives one value per window (windows with < `baseline_min_coverage` of samples left are skipped).
    attrs: median_V, noise_sd_V, n_pulses, keep (bool mask of samples used)."""
    x = np.asarray(x, np.float64)
    b = vt_baseline(x); sd = vt_noise_sd(x, b)
    lvl = max(p.get("vt_event_level_v", 0.03), 5 * sd) if sd == sd else p.get("vt_event_level_v", 0.03)
    pul = segment_vt(x, b, level=lvl, sampling_us=sampling_us)
    keep = np.ones(len(x), bool); mg = _bp(p, "baseline_mask_margin")
    for s, e in zip(pul["start"].astype(int), pul["end"].astype(int)):
        w = int((e - s) * mg); keep[max(0, s - w): e + w] = False
    n = int(round(_bp(p, "baseline_window_ms") * 1000 / sampling_us)); rows = []
    for i in range(len(x) // n):
        sl = slice(i * n, (i + 1) * n); kk = keep[sl]
        if kk.sum() > _bp(p, "baseline_min_coverage") * n:
            rows.append(((i + 0.5) * n * sampling_us * 1e-6, float(np.median(x[sl][kk])), float(kk.mean())))
    out = pd.DataFrame(rows, columns=["t_s", "baseline_V", "coverage"])
    out.attrs.update(median_V=b, noise_sd_V=sd, n_pulses=len(pul), keep=keep)
    return out


def baseline_decompose(bt: pd.DataFrame, base: float, p: dict) -> dict:
    """Split a baseline trace into TREND (straight-line fit; change start → end), SLOW swing (range of the
    `baseline_slow_window_s` running median of what is left) and FAST swing (SD of the rest). Values in V and
    relative to `base` (the VT median). Adds columns trend_V, slow_V, fast_V to bt."""
    t, y = bt["t_s"].to_numpy(), bt["baseline_V"].to_numpy()
    if len(t) < 5:
        return dict(trend_V=np.nan, trend_rel=np.nan, slow_swing_V=np.nan, slow_swing_rel=np.nan, fast_sd_V=np.nan, fast_sd_rel=np.nan)
    a, c = np.polyfit(t, y, 1); trend = a * t + c; res = y - trend
    k = int(round(_bp(p, "baseline_slow_window_s") / (_bp(p, "baseline_window_ms") / 1000))) | 1
    slow = median_filter(res, k, mode="nearest"); fast = res - slow
    bt["trend_V"], bt["slow_V"], bt["fast_V"] = trend, slow, fast
    tr, sw, fs = float(trend[-1] - trend[0]), float(slow.max() - slow.min()), float(fast.std())
    return dict(trend_V=round(tr, 4), trend_rel=round(tr / base, 4), slow_swing_V=round(sw, 4), slow_swing_rel=round(sw / base, 4),
                fast_sd_V=round(fs, 5), fast_sd_rel=round(fs / base, 5))


def analyse_baseline(x, p: dict, sampling_us: float = 5.0):
    """One trace (VT, laser-off or flow without droplets): baseline trace + decomposition + clog dip fraction.
    Returns (row dict, baseline trace DataFrame)."""
    x = np.asarray(x, np.float64)
    bt = baseline_trace(x, p, sampling_us); b = bt.attrs["median_V"]
    row = dict(duration_s=round(len(x) * sampling_us * 1e-6, 3), baseline_V=round(b, 4), noise_sd_V=round(bt.attrs["noise_sd_V"], 5),
               n_pulses=bt.attrs["n_pulses"], n_windows=len(bt), coverage=round(float(bt["coverage"].mean()), 3) if len(bt) else np.nan)
    row.update(baseline_decompose(bt, b, p))
    row["frac_below_baseline_dip"] = round(float(np.mean(x < b - _bp(p, "clog_dip_v"))), 5)
    return row, bt


def baseline_flags(rows: list, r: dict, prev_median: float, p: dict) -> list[tuple[str, str]]:
    """Step 2a flags. VT traces → warning; reference traces (laser off, flow without droplets) → info.
    Trend / slow swing / fast swing relative to the trace's baseline; before → after change.
    Clog (0.4.0.dev19, backlog item 9) = the 261201 run 03 signature: baseline > clog_baseline_factor × the
    reference level (median of runs analysed so far; else the flow-without-droplets level) **and** > clog_dip_fraction
    of samples > clog_dip_v below baseline (droplets seen as dips) → warning 'possible clog'. Dips alone → info
    (dense / dim droplets not cut out as pulses raise the between-pulse baseline – 261202 run 03, no clog observed);
    raised baseline alone → warning 'raised baseline' (not the clog signature)."""
    f = []
    lim = {k: _bp(p, f"flag_max_baseline_{k}_rel") for k in ["trend", "slow", "fast", "change"]}
    fac, dip_v, dip_f = _bp(p, "clog_baseline_factor"), _bp(p, "clog_dip_v"), _bp(p, "clog_dip_fraction")
    nd = [w["baseline_V"] for w in rows if w["role"] == "flow, no droplets"]
    if prev_median == prev_median and prev_median is not None and prev_median > 0:
        ref, ref_txt = prev_median, f"median of runs analysed so far ({prev_median:.3f} V)"
    elif nd and nd[0] == nd[0] and nd[0] > 0:
        ref, ref_txt = nd[0], f"flow-without-droplets level ({nd[0]:.3f} V; no earlier runs analysed)"
    else:
        ref, ref_txt = np.nan, ""
    for w in rows:
        lev = "info" if w["reference"] else "warning"; lab = w["role"]
        if lab == "laser off":      # level near 0 V: relative swings meaningless – level only (dark offset)
            continue
        if w["trend_rel"] == w["trend_rel"] and abs(w["trend_rel"]) > lim["trend"]:
            f.append((lev, f"{lab}: baseline TREND {w['trend_V']*1000:+.0f} mV ({w['trend_rel']*100:+.1f} %) over the recording "
                           f"(limit {lim['trend']*100:g} %)"))
        if w["slow_swing_rel"] == w["slow_swing_rel"] and w["slow_swing_rel"] > lim["slow"]:
            f.append((lev, f"{lab}: baseline moves up and down by {w['slow_swing_V']*1000:.0f} mV ({w['slow_swing_rel']*100:.1f} %) "
                           f"over ≥ {_bp(p, 'baseline_slow_window_s'):g} s – SLOW SWING (limit {lim['slow']*100:g} %)"))
        if w["fast_sd_rel"] == w["fast_sd_rel"] and w["fast_sd_rel"] > lim["fast"]:
            f.append((lev, f"{lab}: FAST SWING SD {w['fast_sd_V']*1000:.1f} mV ({w['fast_sd_rel']*100:.2f} %) "
                           f"(limit {lim['fast']*100:g} %)"))
        dips = w["frac_below_baseline_dip"] > dip_f
        dtxt = f"{w['frac_below_baseline_dip']*100:.1f} % of samples > {dip_v:g} V below baseline"
        if w["reference"]:
            if dips:
                f.append(("info", f"{lab}: {dtxt}"))
            continue
        high = ref == ref and w["baseline_V"] > fac * ref
        rtxt = f"{w['baseline_V'] / ref:.1f}× the {ref_txt}" if ref == ref else ""
        if high and dips:
            f.append(("warning", f"{lab}: possible clog – baseline {w['baseline_V']:.3f} V = {rtxt} (limit {fac:g}×) and {dtxt} "
                                 "(droplets as dips; clog reference 261201 run 03: 8× and 17 %)"))
        elif dips:
            f.append(("info", f"{lab}: {dtxt}, " + (f"baseline not raised ({rtxt}, limit {fac:g}×)" if ref == ref else
                              "no reference level to compare the baseline with (first run, no flow-without-droplets trace) – "
                              "clog neither confirmed nor excluded") +
                              " – not the clog signature: dense or dim droplets not cut out as pulses (261202 run 03, no clog observed)"))
        elif high:
            f.append(("warning", f"{lab}: raised baseline {w['baseline_V']:.3f} V = {rtxt} (limit {fac:g}×) without droplets as dips – "
                                 "not the clog signature: realignment, setting change or stray light?"))
    ch = r.get("baseline_change_rel", np.nan)
    if ch == ch and ch is not None and abs(ch) > lim["change"]:
        f.append(("warning", f"baseline changed {r['baseline_change_V']*1000:+.0f} mV ({ch*100:+.1f} %) from VT before to VT after "
                             f"(limit {lim['change']*100:g} %); mean {r['baseline_V']:.3f} ± {r['baseline_unc_V']:.3f} V used"))
    return f


def _baseline_slug(role: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", role.lower()).strip("_")


def run_step2a(run: Run, show=True) -> dict:
    """Step 2a – baseline of every trace of the run (VT, VT before/after) and of the session references
    (laser-off, flow without droplets): trend, slow and fast swings, clog signature, run baseline (mean of
    VT before/after), reference levels. Writes tables/baseline_traces.csv (one row per trace),
    tables/baseline_run.csv (one row), cache/baseline_<role>.csv, step2a_checkpoint.png, step2a_summary.md."""
    p, us = run.p, run.p.get("sampling_us", 5.0)
    items, flags = [], []
    vts = [x for x in [run.vt_path, run.vt_after_path] if x is not None]
    if len(vts) == 2:
        items += [("VT before", run.vt_path, False), ("VT after", run.vt_after_path, False)]
    elif vts:
        items.append(("VT", vts[0], False))
    for kind, lab in REFERENCE_LABELS.items():
        pth = run.session_trace_path(kind)
        if pth is not None:
            items.append((lab, pth, True))
    rows, series = [], {}
    for role, pth, ref in items:
        if not pth.exists():
            flags.append(("warning", f"{role}: file '{pth.name}' not found in the data folder")); continue
        x = load_vt(pth, us)[f"pmt{run.sig}"].to_numpy(np.float64)
        row, bt = analyse_baseline(x, p, us)
        rows.append(dict(run_id=run.run_id, role=role, file=pth.name, reference=ref, **row))
        bt.drop(columns=[]).to_csv(run.dir / "cache" / f"baseline_{_baseline_slug(role)}.csv", index=False)
        series[role] = (x, bt)
    by = {w["role"]: w for w in rows}
    r = dict(run_id=run.run_id, analysis_order=run.meta.get("analysis_order", ""))
    if "VT before" in by and "VT after" in by:
        c = combine_vt_baselines({"baseline_V": by["VT before"]["baseline_V"]}, {"baseline_V": by["VT after"]["baseline_V"]}, run.threshold)
        r.update(baseline_source=c["baseline_source"], baseline_V=c["baseline_V"], baseline_unc_V=c["baseline_unc_V"],
                 vt_before_baseline_V=c["vt_before_baseline_V"], vt_after_baseline_V=c["vt_after_baseline_V"],
                 baseline_change_V=c["baseline_change_V"], baseline_change_rel=c["baseline_change_rel"])
    elif "VT" in by:
        r.update(baseline_source="VT", baseline_V=by["VT"]["baseline_V"])
    else:
        r.update(baseline_source="none", baseline_V=np.nan)
    base = r["baseline_V"]
    if "laser off" in by:
        r["dark_level_V"] = by["laser off"]["baseline_V"]
        if base == base: r["optical_background_V"] = round(base - r["dark_level_V"], 4)
    if "flow, no droplets" in by:
        r["no_droplets_level_V"] = by["flow, no droplets"]["baseline_V"]
        if base == base: r["baseline_minus_no_droplets_V"] = round(base - r["no_droplets_level_V"], 4)
    if "dark_level_V" in r and "no_droplets_level_V" in r:
        r["no_droplets_minus_dark_V"] = round(r["no_droplets_level_V"] - r["dark_level_V"], 4)
    if "laser off, droplets" in by:                   # 0.4.0.dev16: does flowing droplets change the dark level?
        r["laser_off_droplets_level_V"] = by["laser off, droplets"]["baseline_V"]
        if "dark_level_V" in r:
            r["laser_off_droplets_minus_dark_V"] = round(r["laser_off_droplets_level_V"] - r["dark_level_V"], 4)
    # median baseline of runs analysed so far (step 2a tables, else step 2)
    prev = previous_runs(run, "baseline_run.csv")
    if prev is None or "baseline_V" not in prev:
        prev = previous_runs(run, "qc_summary.csv")
    pb = pd.to_numeric(prev["baseline_V"], errors="coerce").dropna() if prev is not None and "baseline_V" in prev else pd.Series(dtype=float)
    prev_median = float(pb.median()) if len(pb) else np.nan
    if not vts:
        flags.append(("info", "no VT for this run – no run baseline (only reference traces, if any)"))
    flags += baseline_flags(rows, r, prev_median, p)
    missing = [lab for kind, lab in [("laser_off", "laser-off trace"), ("no_droplets", "flow-without-droplets trace")]
               if run.session_trace_path(kind) is None]
    if missing:
        flags.append(("info", f"not recorded for this session: {', '.join(missing)}"))
    r["flags"] = " | ".join(f"{l}: {t}" for l, t in flags)
    tr = pd.DataFrame(rows)
    tr.to_csv(run.table("baseline_traces.csv"), index=False)
    pd.DataFrame([r]).to_csv(run.table("baseline_run.csv"), index=False)
    fig = plot_step2a_checkpoint(run, rows, series, r, flags, run.dir / "step2a_checkpoint.png")
    numbers = {k: v for k, v in r.items() if k != "flags"}
    for w in rows:
        for k in ["file", "baseline_V", "noise_sd_V", "trend_rel", "slow_swing_rel", "fast_sd_rel", "frac_below_baseline_dip"]:
            numbers[f"{w['role']} – {k}"] = w[k]
    write_step_summary(run, "2a", "Baseline", numbers, flags, params={k: _bp(p, k) for k in DEFAULT_BASELINE})
    if show:
        plt.show()
    else:
        plt.close(fig)
    return dict(run=r, traces=tr, flags=flags, series=series)


def plot_step2a_checkpoint(run: Run, rows: list, series: dict, r: dict, flags, out_png):
    """One row per trace: (1) raw trace, pulses grey, 50 ms baseline + straight line (TREND); (2) baseline − line
    with running median (SLOW SWING); (3) what is left (FAST SWING, ±1 SD band). Last row: baseline over time
    across VT before / droplets file / VT after, reference levels, limits table. Swing panels in % of the trace's
    baseline; titles red when over the limit."""
    p, sig, us = run.p, run.sig, run.p.get("sampling_us", 5.0)
    lim = {k: _bp(p, f"flag_max_baseline_{k}_rel") for k in ["trend", "slow", "fast"]}
    n = len(rows)
    fig = plt.figure(figsize=(17, 3.3 * (n + 1) + 0.8))
    gs = fig.add_gridspec(n + 1, 3, width_ratios=[1.5, 1, 1], hspace=0.6, wspace=0.22)
    fig.suptitle(f"Step 2a – Baseline  |  {run.label()}  |  PMT{sig}", fontsize=13, fontweight="bold", x=0.01, ha="left")
    if n == 0:
        ax = fig.add_subplot(gs[0, :]); ax.set_axis_off()
        ax.text(0.5, 0.5, "no VT and no reference traces for this run", ha="center", va="center", fontsize=14)
    for i, w in enumerate(rows):
        x, bt = series[w["role"]]; b = w["baseline_V"]
        col = "0.3" if w["reference"] else PMT_COLOR[sig]
        pc = lambda v: np.asarray(v) / b * 100
        # (1) raw
        ax = fig.add_subplot(gs[i, 0]); keep = bt.attrs["keep"]
        t = np.arange(len(x)) * us * 1e-6; st = max(1, len(x) // 40000)
        ax.plot(t[::st], np.where(keep, np.nan, x)[::st], color="0.8", lw=0.4)
        ax.plot(t[::st], np.where(keep, x, np.nan)[::st], color=col, lw=0.4, alpha=0.8)
        if len(bt):
            ax.plot(bt["t_s"], bt["baseline_V"], color="k", lw=1.2, label=f"baseline per {_bp(p, 'baseline_window_ms'):g} ms")
            if "trend_V" in bt:
                ax.plot(bt["t_s"], bt["trend_V"], color=BASELINE_COLORS["trend"], ls="--", lw=1.6, label="straight line (trend)")
            lo, hi = np.percentile(x[keep], [0.1, 99.9]) if keep.any() else (x.min(), x.max())
            ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.6 * (hi - lo))
        bad = abs(w["trend_rel"]) > lim["trend"] if w["trend_rel"] == w["trend_rel"] else False
        ax.set_title(f"{w['role']}: {w['file']}\nbaseline {b:.3f} V  |  TREND {w['trend_V']*1000:+.0f} mV ({w['trend_rel']*100:+.1f} %)",
                     loc="left", fontsize=9.5, color=FLAG_COLOR if bad else "k", fontweight="bold" if bad else "normal")
        ax.set_ylabel(f"PMT{sig} [V]"); ax.legend(fontsize=7, loc="upper right")
        if i == n - 1: ax.set_xlabel("time in recording [s]  (grey = droplet pulses, cut out)")
        # (2) slow
        ax2 = fig.add_subplot(gs[i, 1])
        if "slow_V" in bt:
            tt = bt["t_s"]
            ax2.plot(tt, pc(bt["baseline_V"] - bt["trend_V"]), ".-", color="0.65", ms=2, lw=0.6, label="baseline − line")
            ax2.plot(tt, pc(bt["slow_V"]), color=BASELINE_COLORS["slow"], lw=2.2, label=f"{_bp(p, 'baseline_slow_window_s'):g} s running median")
            for v in [bt["slow_V"].max(), bt["slow_V"].min()]:
                ax2.axhline(pc(v), color=BASELINE_COLORS["slow"], ls=":", lw=1)
            ax2.legend(fontsize=7, loc="lower left")
        bad = w["slow_swing_rel"] > lim["slow"] if w["slow_swing_rel"] == w["slow_swing_rel"] else False
        ax2.set_title(f"SLOW SWING {w['slow_swing_V']*1000:.0f} mV ({w['slow_swing_rel']*100:.1f} %; limit {lim['slow']*100:g} %)",
                      loc="left", fontsize=9.5, color=FLAG_COLOR if bad else BASELINE_COLORS["slow"], fontweight="bold")
        ax2.set_ylabel("% of baseline"); ax2.axhline(0, color="k", lw=0.5, alpha=0.5)
        # (3) fast
        ax3 = fig.add_subplot(gs[i, 2], sharey=ax2)
        if "fast_V" in bt:
            ax3.plot(bt["t_s"], pc(bt["fast_V"]), ".-", color=BASELINE_COLORS["fast"], ms=2, lw=0.6)
            s = pc(bt["fast_V"].std()); ax3.axhspan(-s, s, color=BASELINE_COLORS["fast"], alpha=0.15)
        bad = w["fast_sd_rel"] > lim["fast"] if w["fast_sd_rel"] == w["fast_sd_rel"] else False
        ax3.set_title(f"FAST SWING SD {w['fast_sd_V']*1000:.1f} mV ({w['fast_sd_rel']*100:.2f} %; limit {lim['fast']*100:g} %)",
                      loc="left", fontsize=9.5, color=FLAG_COLOR if bad else BASELINE_COLORS["fast"], fontweight="bold")
        ax3.axhline(0, color="k", lw=0.5, alpha=0.5)
        if i == n - 1:
            ax2.set_xlabel("time [s]"); ax3.set_xlabel("time [s]")
    # last row: timeline, levels, limits table
    vts = [w for w in rows if not w["reference"]]
    ax = fig.add_subplot(gs[n, 0])
    if vts:
        t0, ticks = 0.0, []
        for k, w in enumerate(vts):
            x, bt = series[w["role"]]; dur = w["duration_s"]
            c_ = PMT_COLOR[sig] if k == 0 else "tab:purple"
            ax.plot(t0 + bt["t_s"], bt["baseline_V"], ".-", color=c_, ms=2, lw=0.7, label=f"{w['role']} (median {w['baseline_V']:.3f} V)")
            ticks.append((t0 + dur / 2, w["role"]))
            if k == 0 and len(vts) == 2:
                gap = 0.35 * dur
                ax.axvspan(t0 + dur, t0 + dur + gap, color="0.9", zorder=0)
                ax.text(t0 + dur + gap / 2, 0.5, "droplets\nfile", ha="center", va="center", fontsize=8, color="0.4",
                        transform=ax.get_xaxis_transform())
                t0 += dur + gap
        if r.get("baseline_V") == r.get("baseline_V"):
            ax.axhline(r["baseline_V"], color="k", lw=1.2, alpha=0.7, label=f"run baseline {r['baseline_V']:.3f} V ({r['baseline_source']})")
        # droplet detection threshold ('noise' level of the droplets file), where known (0.4.0.dev16, Paweł 2026-12-07)
        thr, tsrc = run.threshold, run.threshold_source
        if thr is not None:
            gap = f", {thr - r['baseline_V']:+.3f} V vs run baseline" if r.get("baseline_V") == r.get("baseline_V") else ""
            ax.axhline(thr, color="0.35", ls="--" if tsrc == "metadata" else ":", lw=1.3,
                       label=f"droplet detection threshold {thr:.3f} V" + (" (ASSUMED)" if tsrc == "assumed" else "") + gap)
            lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ + 0.6 * (hi_ - lo_))      # headroom: legend above the line
        else:
            ax.plot([], [], " ", label="droplet detection threshold: unknown")
        ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks])
        ch = r.get("baseline_change_rel")
        ax.set_title("run baseline" + (f" – change before → after {r['baseline_change_V']*1000:+.0f} mV ({ch*100:+.1f} %)" if ch is not None and ch == ch else ""),
                     loc="left", fontsize=9.5,
                     color=FLAG_COLOR if (ch is not None and ch == ch and abs(ch) > _bp(p, "flag_max_baseline_change_rel")) else "k")
        ax.set_ylabel(f"PMT{sig} baseline [V]"); ax.legend(fontsize=7, loc="upper center" if thr is not None else "best")
    else:
        ax.set_axis_off(); ax.text(0.5, 0.5, "no VT – no run baseline", ha="center", va="center", transform=ax.transAxes)
    # levels
    ax = fig.add_subplot(gs[n, 1])
    lv = [(w["role"], w["baseline_V"], "0.3" if w["reference"] else (PMT_COLOR[sig] if w["role"] != "VT after" else "tab:purple")) for w in rows]
    if r.get("baseline_V") == r.get("baseline_V"):
        lv.append(("run baseline", r["baseline_V"], "k"))
    if lv:
        ys = np.arange(len(lv))
        ax.barh(ys, [v for _, v, _ in lv], color=[c_ for _, _, c_ in lv], alpha=0.8)
        for y_, (_, v, _) in zip(ys, lv):
            ax.text(v, y_, f" {v:.3f}", va="center", fontsize=8)
        ax.set_yticks(ys); ax.set_yticklabels([l for l, _, _ in lv], fontsize=8)
        ax.set_xlim(0, max(v for _, v, _ in lv) * 1.3); ax.set_xlabel(f"PMT{sig} level [V]")
    ax.set_title("levels (medians)", loc="left", fontsize=9.5)
    # level differences – in the text panel (inside the bar panel the box covered the lowest bar; Paweł 2026-12-04)
    sub = [f"{lab:<29s}{r[k]:+.3f} V" for k, lab in [("optical_background_V", "baseline − laser off"),
                                                       ("baseline_minus_no_droplets_V", "baseline − flow no droplets"),
                                                       ("no_droplets_minus_dark_V", "flow no droplets − laser off"),
                                                       ("laser_off_droplets_minus_dark_V", "laser off: droplets − none")] if k in r]
    # limits table
    ax = fig.add_subplot(gs[n, 2]); ax.set_axis_off()
    hdr = f"{'trace':<18s}{'trend':>9s}{'slow':>8s}{'fast SD':>9s}{'dip':>7s}"
    lines = [hdr, f"{'limit':<18s}{lim['trend']*100:>8.1f}%{lim['slow']*100:>7.1f}%{lim['fast']*100:>8.2f}%{_bp(p, 'clog_dip_fraction')*100:>6.1f}%"]
    for w in rows:
        lines.append(f"{w['role'][:17]:<18s}{w['trend_rel']*100:>+8.1f}%{w['slow_swing_rel']*100:>7.1f}%{w['fast_sd_rel']*100:>8.2f}%"
                     f"{w['frac_below_baseline_dip']*100:>6.1f}%")
    ax.text(0, 1, "All relative to the trace's baseline\n\n" + "\n".join(lines)
            + ("\n\nLevel differences\n" + "\n".join(sub) if sub else ""), va="top", family="DejaVu Sans Mono", fontsize=8.5,
            transform=ax.transAxes)
    _flags_footer(fig, flags, y0=0.01, dy=0.32 / fig.get_size_inches()[1])
    fig.savefig(out_png, dpi=100, bbox_inches="tight")
    return fig


# =============================================================================
#  Step 3 – Cleaning (single-droplet window)
# =============================================================================
WINDOW_SUGGEST = dict(bw_dex=0.04, floor_us=200.0, tail=0.20, valley=0.30, prominence=0.05)


def suggest_window(values, bw=0.03, lo_factor=0.55, hi_factor=1.6, method: str = "peak", floor_us: float | None = None,
                   info: dict | None = None):
    """Suggest a single-droplet window on log10(width or FWHM), limited to [mode*lo_factor, mode*hi_factor].

    *method* 'peak' (default since 0.4.0.dev18, backlog item 12): KDE with a fixed bandwidth of 0.04 dex; the droplet
    peak is the highest KDE peak at or above *floor_us* (default 200 µs, ``params.min_droplet_fwhm_us``) – short
    events below it are not droplets even when they outnumber them (day 4 SADS 05); from the peak outwards to where
    the KDE falls below 20 % of the peak or reaches a valley below 30 % of it.
    *method* 'nearest_min' (before 0.4.0.dev18): highest KDE peak (bandwidth *bw* × SD of the data), bounds at the
    nearest KDE minima – a ripple inside the cluster could cut it (day 4 SADS 04), short events could win.
    *info* (dict, optional) receives ``short_peak_us`` / ``short_frac`` when the highest peak lay below the floor.
    Returns (lo, hi, mode)."""
    v = np.log10(np.asarray(values, float)[np.asarray(values) > 0])
    if method == "nearest_min":
        grid = np.linspace(v.min() - 0.1, v.max() + 0.1, 2000)
        k = gaussian_kde(v, bw_method=bw)(grid)
        m = int(np.argmax(k)); mode = 10 ** grid[m]
        mins, _ = find_peaks(-k)
        lo_c = [10 ** grid[i] for i in mins if i < m]
        hi_c = [10 ** grid[i] for i in mins if i > m]
        lo = max(lo_c[-1] if lo_c else 0, mode * lo_factor)
        hi = min(hi_c[0] if hi_c else np.inf, mode * hi_factor)
        return round(lo, -1), round(hi, -1), mode
    if method != "peak":
        raise ValueError(f"window_suggest must be 'peak' or 'nearest_min', not {method!r}")
    S = WINDOW_SUGGEST; floor = S["floor_us"] if floor_us is None else float(floor_us)
    g = np.linspace(v.min() - 0.2, v.max() + 0.2, 3000)
    k = gaussian_kde(v, bw_method=S["bw_dex"] / v.std())(g) if v.std() > 0 else np.exp(-0.5 * ((g - v[0]) / S["bw_dex"]) ** 2)
    pk, _ = find_peaks(k, prominence=S["prominence"] * k.max())
    pk = list(pk) or [int(np.argmax(k))]
    cand = [i for i in pk if 10 ** g[i] >= floor] or pk
    m = max(cand, key=lambda i: k[i]); top = max(pk, key=lambda i: k[i])
    if info is not None and top != m:
        info.update(short_peak_us=float(10 ** g[top]), short_frac=float(np.mean(v < np.log10(floor))))
    p = k[m]; mode = 10 ** g[m]

    def walk(step):
        i = m
        while 0 < i < len(g) - 1:
            i += step
            if k[i] < S["tail"] * p or (k[i] < S["valley"] * p and k[i] <= k[i - 1] and k[i] <= k[i + 1]):
                break
        return 10 ** g[i]
    return round(max(walk(-1), mode * lo_factor), -1), round(min(walk(1), mode * hi_factor), -1), mode


def classify_events(df, sig, window, by, noise_cut, sat_level):
    a = df[f"amp{sig}"]; w = df[f"{by}{sig}"]
    lo, hi = window
    cls = np.select([a < noise_cut, w < lo, w > hi], ["noise", "satellite", "double"], "single")
    out = df.copy()
    out["class"] = cls
    out["saturated"] = a >= sat_level
    return out


def _bands(p):
    """Window bands: list of dicts {name, amp_v: [lo, hi], window_us: [lo, hi] | None}.
    Without `window_bands` one band covers all amplitudes and uses `single_window_us`."""
    b = p.get("window_bands")
    if b:
        return [dict(name=x.get("name", f"band{i+1}"), amp_v=[float(x["amp_v"][0]), float(x["amp_v"][1])],
                     window_us=x.get("window_us")) for i, x in enumerate(b)]
    return [dict(name="all", amp_v=[0.0, np.inf], window_us=p.get("single_window_us"))]


# --- amplitude-following window ('ridge', since 0.4.0 – backlog item 7) ------------------------------------
# The FPGA FWHM counts the samples above half of the threshold-relative amplitude × 5 µs (Paweł 2026-12-04, confirmed);
# re-measuring VT pulses at threshold + (peak − threshold)/2 reproduces the droplets-file FWHM. Small pulses are
# therefore measured near their top (narrower), and FWHM grows with amplitude when the threshold is close to the
# background (261201 pool 06b); real width differences between populations add to it. One window in µs, or
# per-band windows suggested from very sharp peaks, fail; the window follows the typical FWHM instead.

def fwhm_ridge(a, w, n_per_bin: int = 300, max_bins: int = 30, bw: float = 0.04,
               up_dex: float = 0.05, down_dex: float = 0.25, prominence: float = 0.05):
    """Typical FWHM (or width) as a function of amplitude: the 'ridge' of the main droplet cluster.

    Events are split into equal-count bins of log amplitude; in each bin the KDE peaks of log width are found.
    The ridge starts in the bin with the strongest peak (height × events) and walks to higher and lower
    amplitudes, each step taking the strongest peak within +*up_dex* / −*down_dex* (walking up) or
    −*down_dex* / +*up_dex* (walking down) of the previous point – FWHM at half the threshold-relative amplitude
    can fall steeply towards the threshold but rises only slowly with amplitude, so the walk does not climb
    onto long-event clusters. It ends after two bins without such a peak. Running median of 3.
    Returns ``(x, y)`` = log10 amplitude, log10 width of the ridge points (constant beyond both ends)."""
    la, lw = np.log10(np.asarray(a, float)), np.log10(np.asarray(w, float))
    nb = int(np.clip(len(la) // n_per_bin, 4, max_bins))
    edges = np.quantile(la, np.linspace(0, 1, nb + 1))
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (la >= lo) & (la <= hi)
        if m.sum() < 30 or np.ptp(lw[m]) == 0:
            bins.append(None); continue
        g = np.linspace(lw[m].min() - 0.1, lw[m].max() + 0.1, 800); k = gaussian_kde(lw[m], bw)(g)
        pk, _ = find_peaks(k, prominence=prominence * k.max())
        bins.append(dict(x=float(np.median(la[m])), n=int(m.sum()), peaks=g[pk], heights=k[pk]))
    score = [b["heights"].max() * b["n"] if b and len(b["peaks"]) else -1 for b in bins]
    s = int(np.argmax(score))
    ridge = {s: bins[s]["peaks"][np.argmax(bins[s]["heights"])]}
    for direction in (1, -1):
        ref = ridge[s]; i = s + direction; miss = 0
        while 0 <= i < len(bins) and miss < 2:
            b = bins[i]
            if b and len(b["peaks"]):
                dl = b["peaks"] - ref
                ok = (np.abs(dl) <= up_dex) if direction == 1 else ((dl >= -down_dex) & (dl <= up_dex))
                if ok.any():
                    j = np.flatnonzero(ok)[np.argmax(b["heights"][ok])]
                    ridge[i] = b["peaks"][j]; ref = ridge[i]; miss = 0
                else:
                    miss += 1
            i += direction
    idx = sorted(ridge)
    x = np.array([bins[i]["x"] for i in idx]); y = np.array([ridge[i] for i in idx])
    ys = y.copy()
    for i in range(1, len(y) - 1):
        ys[i] = np.median(y[i - 1:i + 2])
    return x, ys


def ridge_at(ridge, amp):
    """Ridge width [µs] at amplitude(s) *amp* (log-log interpolation, constant beyond the ends)."""
    x, y = ridge
    return 10 ** np.interp(np.log10(np.asarray(amp, float)), x, y)


def _ridge_factors(r, tail_frac: float, valley_frac: float = 0.5, bw: float = 0.02,
                   lo_cap: float = 0.55, hi_cap: float = 1.6):
    """Window on log10(width / ridge): from the peak outwards to the first point where the KDE falls below
    *tail_frac* × peak height or reaches a valley deeper than *valley_frac* × peak; capped as suggest_window."""
    v = np.log10(np.asarray(r, float)); v = v[np.abs(v) < 0.6]
    g = np.linspace(-0.6, 0.6, 2400); k = gaussian_kde(v, bw)(g)
    m = int(np.argmax(k)); pk = k[m]

    def walk(step):
        i = m
        while 0 < i < len(g) - 1:
            i += step
            if k[i] < tail_frac * pk or (k[i] < valley_frac * pk and k[i] <= k[i - 1] and k[i] <= k[i + 1]):
                break
        return g[i]
    return max(10 ** walk(-1), lo_cap), min(10 ** walk(1), hi_cap)


def suggest_ridge_window(a, w, n_per_bin: int = 300, narrow_tail: float = 0.10, wide_tail: float = 0.005,
                         narrow_valley: float = 0.5, wide_valley: float = 0.2, core_dex: float = 0.15, **kw) -> dict:
    """Amplitude-following single-droplet window (backlog item 7, since 0.4.0).

    *a*, *w*: amplitudes and widths (FWHM) of the events to learn from (≥ noise cut, not saturated).
    Ridge = ``fwhm_ridge``; all widths divided by the ridge collapse into one peak, on which two factor pairs
    are found (``_ridge_factors``): *narrow* (KDE down to 10 % of the peak, or a valley < 50 % of it) and *wide*
    (0.5 %, or a valley < 20 % – a shallow dip on the shoulder does not stop it). Where the
    scatter around the ridge is larger than overall (near the threshold, few samples above the half level),
    the factors are widened in log by the ratio of local to overall robust SD; this widening may only
    shrink with amplitude, so clusters of other events at high amplitude do not widen it.
    Returns dict(ridge, narrow, wide, spread_x, spread_scale, n_events)."""
    a = np.asarray(a, float); w = np.asarray(w, float)
    ridge = fwhm_ridge(a, w, n_per_bin=n_per_bin, **kw)
    r = w / ridge_at(ridge, a)
    lr, la = np.log10(r), np.log10(a); core = np.abs(lr) < core_dex
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    s0 = mad(lr[core])
    qe = np.quantile(la, np.linspace(0, 1, int(np.clip(len(a) // n_per_bin, 4, 30)) + 1))
    cx, cs = [], []
    for lo_, hi_ in zip(qe[:-1], qe[1:]):
        m = core & (la >= lo_) & (la <= hi_)
        if m.sum() >= 30:
            cx.append(float(np.median(la[m]))); cs.append(mad(lr[m]))
    cs = np.minimum.accumulate(np.array(cs)) if cs else np.array([s0])
    cx = np.array(cx) if cx else np.array([0.0])
    return dict(ridge=ridge, narrow=_ridge_factors(r, narrow_tail, narrow_valley), wide=_ridge_factors(r, wide_tail, wide_valley),
                spread_x=cx, spread_scale=np.maximum(1.0, cs / s0) if s0 > 0 else np.ones_like(cs), n_events=len(a))


def ridge_bounds(sugg: dict, amp, factors) -> tuple:
    """Lower / upper window bound [µs] at amplitude(s) *amp* for a factor pair (lo, hi)."""
    amp = np.asarray(amp, float)
    sc = np.interp(np.log10(amp), sugg["spread_x"], sugg["spread_scale"])
    base = ridge_at(sugg["ridge"], amp)
    lo = np.maximum(10 ** (np.log10(factors[0]) * sc), 0.55); hi = np.minimum(10 ** (np.log10(factors[1]) * sc), 1.6)
    return base * lo, base * hi


def run_step3(run: Run, show=True) -> dict:
    p = run.p; sig = run.sig
    if p.get("window_mode", "bands") == "ridge":
        return _run_step3_ridge(run, show)
    df = load_droplets(run.droplets_path)
    by = p.get("window_param", "fwhm")
    a = df[f"amp{sig}"]; w = df[f"{by}{sig}"]
    sat_level = run.saturation_level(a)
    cls = pd.Series("noise", index=df.index, dtype=object)
    band_col = pd.Series("", index=df.index, dtype=object)
    rows, bands = [], _bands(p)
    for b in bands:
        m = (a >= max(b["amp_v"][0], p["noise_cut_v"])) & (a < b["amp_v"][1])
        info = {}
        if m.sum() < 20:
            lo = hi = mode = np.nan
        else:
            lo, hi, mode = suggest_window(w[m], method=p.get("window_suggest", "peak"), floor_us=p.get("min_droplet_fwhm_us"), info=info)
        b["short"] = info
        win = tuple(b["window_us"]) if b["window_us"] else (lo, hi)
        cls[m] = np.select([w[m] < win[0], w[m] > win[1]], ["satellite", "double"], "single")
        sm = m & (cls == "single")
        if sm.sum() >= 20:
            med = float(a[sm].median()); ratio = p.get("subpop_amp_ratio", 1.25)
            far = np.abs(np.log(a / med)) > np.log(ratio)
            cls[m & (cls == "double") & far] = "subpop"
            b["single_median"] = med
        band_col[m] = b["name"]
        b.update(win=win, sugg=(lo, hi), mode=mode, mask=m)
    d = df.copy(); d["class"] = cls; d["band"] = band_col; d["saturated"] = (a >= sat_level) if sat_level is not None else False
    d.to_csv(run.table("droplets_clean.csv"), index=False)
    cnt = d["class"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
    for b in bands:
        cb = d.loc[b["mask"], "class"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
        rows.append(dict(run_id=run.run_id, band=b["name"], amp_lo_v=b["amp_v"][0], amp_hi_v=b["amp_v"][1], param=f"{by}{sig}",
                         lo_us=b["win"][0], hi_us=b["win"][1], suggested_lo_us=b["sugg"][0], suggested_hi_us=b["sugg"][1],
                         mode_us=round(b["mode"]) if b["mode"] == b["mode"] else np.nan,
                         source="config" if b["window_us"] else "suggested",
                         **{f"n_{k}": int(cb[k]) for k in CLASS_ORDER if k != "noise"},
                         n_noise=int(cnt["noise"]) if b is bands[0] else 0,
                         n_saturated_single=int(d.loc[b["mask"] & (d["class"] == "single"), "saturated"].sum())))
    cw = pd.DataFrame(rows); cw["frac_single_total"] = round(cnt["single"] / max(len(d), 1), 4)
    cw.to_csv(run.table("cleaning_window.csv"), index=False)
    prev = previous_runs(run, "cleaning_window.csv")
    flags = run.threshold_flags()
    fs = cnt["single"] / max(len(d), 1)
    if fs < p.get("min_single_fraction", 0.5):
        flags.append(("warning", f"singles only {fs*100:.0f} % of events"))
    if cnt["double"] / max(len(d), 1) > 0.15:
        flags.append(("warning", f"{cnt['double']/len(d)*100:.0f} % doubles"))
    unb = int(((a >= p["noise_cut_v"]) & (band_col == "")).sum())
    if unb:
        flags.append(("warning", f"{unb} events outside all amplitude bands (classed noise)"))
    for b in bands:                                   # 0.4.0.dev18: short events outnumbering the droplets
        if b.get("short") and not b["window_us"]:
            flags.append(("info", f"{'band ' + b['name'] + ': ' if len(bands) > 1 else ''}highest {by} peak at {b['short']['short_peak_us']:.0f} µs "
                                  f"({b['short']['short_frac']*100:.0f} % of events below {p.get('min_droplet_fwhm_us') or WINDOW_SUGGEST['floor_us']:g} µs) "
                                  f"not taken as droplets; window from the peak at {b['mode']:.0f} µs – check it (params.min_droplet_fwhm_us)"))
    if prev is not None and len(prev) and len(bands) == 1 and "param" in prev:
        same = prev[prev["param"] == f"{by}{sig}"]
        if len(same):
            r = same.iloc[-1]; win = bands[0]["win"]
            if abs(win[0] / r["lo_us"] - 1) > 0.3 or abs(win[1] / r["hi_us"] - 1) > 0.3:
                flags.append(("info", f"window {win[0]:.0f}–{win[1]:.0f} µs vs {r['lo_us']:.0f}–{r['hi_us']:.0f} µs in run {r['run_id']}"))
    # figure
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(f"Step 3 – Cleaning  |  {run.label()}  |  window on PMT{sig} {by.upper()}" + (f"  |  {len(bands)} amplitude bands" if len(bands) > 1 else ""),
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    v = d.loc[d["class"] != "noise", f"{by}{sig}"]; v = v[v > 0]
    bins = np.geomspace(max(v.min(), 5), v.max() * 1.05, 120)
    for k in ["satellite", "single", "double", "subpop"]:
        axs[0].hist(d.loc[d["class"] == k, f"{by}{sig}"], bins=bins, color=CLASS_COLORS[k], alpha=0.85, label=f"{k} ({cnt[k]})")
    ttl = []
    for i, b in enumerate(bands):
        axs[0].axvspan(*b["win"], color="0.5", alpha=0.10)
        for x_ in b["win"]:
            axs[0].axvline(x_, **GATE_STYLE)
        if len(bands) > 1:
            axs[0].text(np.sqrt(b["win"][0] * b["win"][1]), 0.97 - 0.06 * i, b["name"], transform=axs[0].get_xaxis_transform(), ha="center", va="top", fontsize=8)
        ttl.append(f"{b['win'][0]:.0f}–{b['win'][1]:.0f}")
    axs[0].set_xscale("log"); axs[0].set_yscale("log"); _plain_log_x(axs[0]); axs[0].legend(fontsize=8, loc="center right")
    axs[0].set_xlabel(f"PMT{sig} {by.upper()} [µs]"); axs[0].set_title("window " + " | ".join(ttl) + " µs", loc="left")
    dd = d[d["class"] != "noise"]
    for k in ["satellite", "single", "double", "subpop"]:
        s_ = dd[dd["class"] == k]
        axs[1].scatter(s_[f"{by}{sig}"], s_[f"amp{sig}"], s=3, color=CLASS_COLORS[k], alpha=0.4, rasterized=True)
    axs[1].scatter(dd.loc[dd["saturated"], f"{by}{sig}"], dd.loc[dd["saturated"], f"amp{sig}"], s=6, color=FLAG_COLOR, label="saturated")
    for b in bands:
        ylo = max(b["amp_v"][0], p["noise_cut_v"]); yhi = min(b["amp_v"][1], p.get("detector_max_v", 10.0))
        axs[1].add_patch(plt.Rectangle((b["win"][0], ylo), b["win"][1] - b["win"][0], yhi - ylo, fill=False, **GATE_STYLE))
        if len(bands) > 1:
            axs[1].axhline(b["amp_v"][1] if np.isfinite(b["amp_v"][1]) else np.nan, color="0.7", lw=0.8, ls=":")
    axs[1].set_xscale("log"); axs[1].set_yscale("log"); _plain_log_x(axs[1]); _plain_log_x(axs[1], axis="y"); axs[1].legend(fontsize=8)
    axs[1].set_xlabel(f"PMT{sig} {by.upper()} [µs]"); axs[1].set_ylabel(f"PMT{sig} amplitude [V]"); axs[1].set_title("amplitude vs width class (boxes = windows)", loc="left")
    axs[2].bar(CLASS_ORDER, cnt.values, color=[CLASS_COLORS[k] for k in CLASS_ORDER])
    for i, k in enumerate(CLASS_ORDER):
        axs[2].text(i, cnt[k], f"{cnt[k]/len(d)*100:.1f} %", ha="center", va="bottom", fontsize=9)
    axs[2].set_title(f"event classes (n={len(d)})", loc="left")
    fig.tight_layout(rect=(0, 0.06 + 0.03 * len(flags), 1, 1)); _flags_footer(fig, flags, y0=0.02 + 0.03 * max(len(flags) - 1, 0))
    fig.savefig(run.dir / "step3_checkpoint.png", dpi=110, bbox_inches="tight")
    nums = {f"window_{b['name']}": f"{b['win'][0]:.0f}–{b['win'][1]:.0f} µs on {by}{sig} (amp {b['amp_v'][0]:g}–{b['amp_v'][1]:g} V; suggested {b['sugg'][0]:.0f}–{b['sugg'][1]:.0f})" for b in bands}
    nums.update({f"n_{k}": int(v) for k, v in cnt.items()}, frac_single=round(fs, 3))
    for r_ in rows:
        if len(bands) > 1:
            nums[f"n_single_{r_['band']}"] = r_["n_single"]
    write_step_summary(run, 3, "Cleaning", nums, flags,
                       params=dict(window_param=by, single_window_us=p.get("single_window_us"),
                                   window_bands=[{k: b[k] for k in ("name", "amp_v", "window_us")} for b in bands] if len(bands) > 1 else None,
                                   noise_cut_v=p["noise_cut_v"], window_suggest=p.get("window_suggest", "peak"),
                                   min_droplet_fwhm_us=p.get("min_droplet_fwhm_us")))
    plt.show() if show else plt.close(fig)
    return dict(clean=d, window=bands[0]["win"] if len(bands) == 1 else [b["win"] for b in bands], counts=cnt, flags=flags, bands=rows)


def _run_step3_ridge(run: Run, show=True) -> dict:
    """Step 3 with ``window_mode: ridge`` (since 0.4.0): single = width within the amplitude-following window
    (``suggest_ridge_window``); option ``ridge_option`` wide (default) / narrow, or ``ridge_factors: [lo, hi]``
    set by hand. Below the window → satellite, above → double; doubles whose amplitude is more than
    ``subpop_amp_ratio`` from every amplitude peak of the singles → subpop. Writes the same tables as the band
    version plus ``tables/fwhm_ridge.csv`` (ridge and both window options on an amplitude grid)."""
    p = run.p; sig = run.sig
    df = load_droplets(run.droplets_path)
    by = p.get("window_param", "fwhm")
    a = df[f"amp{sig}"]; w = df[f"{by}{sig}"]
    sat_level = run.saturation_level(a)
    sat = (a >= sat_level) if sat_level is not None else pd.Series(False, index=df.index)
    ev = (a >= p["noise_cut_v"]) & (w > 0)
    learn = ev & ~sat
    sugg = suggest_ridge_window(a[learn].values, w[learn].values, n_per_bin=p.get("ridge_n_per_bin", 300),
                                narrow_tail=p.get("ridge_narrow_tail", 0.10), wide_tail=p.get("ridge_wide_tail", 0.005))
    option = p.get("ridge_option", "wide")
    fac = tuple(p["ridge_factors"]) if p.get("ridge_factors") else sugg[option]
    src = "config" if p.get("ridge_factors") else f"suggested ({option})"
    lo_us, hi_us = ridge_bounds(sugg, a.clip(lower=1e-6), fac)
    cls = pd.Series("noise", index=df.index, dtype=object)
    cls[ev] = np.select([w[ev] < lo_us[ev.values], w[ev] > hi_us[ev.values]], ["satellite", "double"], "single")
    cls[(a >= p["noise_cut_v"]) & (w <= 0)] = "satellite"
    single_amp = a[cls == "single"]
    if len(single_amp) >= 20:
        pv, _, _, _ = kde_peaks(single_amp.values)
        ratio = p.get("subpop_amp_ratio", 1.25)
        far = np.abs(np.log(a.values[:, None] / pv[None, :])).min(1) > np.log(ratio)
        cls[(cls == "double") & far] = "subpop"
    d = df.copy(); d["class"] = cls; d["band"] = np.where(cls != "noise", "ridge", ""); d["saturated"] = sat
    d.to_csv(run.table("droplets_clean.csv"), index=False)
    cnt = d["class"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
    alt = "narrow" if option == "wide" else "wide"
    lo_a, hi_a = ridge_bounds(sugg, a.clip(lower=1e-6), sugg[alt])
    n_alt = int((ev & (w >= lo_a) & (w <= hi_a)).sum())
    grid = np.geomspace(max(float(a[ev].min()), p["noise_cut_v"]), float(a[ev].max()), 80)
    gt = pd.DataFrame(dict(amp_V=grid.round(4), ridge_us=ridge_at(sugg["ridge"], grid).round(1)))
    for nm, fp in [("used", fac), ("narrow", sugg["narrow"]), ("wide", sugg["wide"])]:
        l_, h_ = ridge_bounds(sugg, grid, fp); gt[f"lo_{nm}_us"] = l_.round(1); gt[f"hi_{nm}_us"] = h_.round(1)
    gt.to_csv(run.table("fwhm_ridge.csv"), index=False)
    rx, ry = sugg["ridge"]
    row = dict(run_id=run.run_id, band="ridge", amp_lo_v=p["noise_cut_v"], amp_hi_v=np.inf, param=f"{by}{sig}",
               lo_us=np.nan, hi_us=np.nan, suggested_lo_us=np.nan, suggested_hi_us=np.nan, mode_us=round(10 ** ry[0]),
               source=src, window_mode="ridge", lo_factor=round(fac[0], 3), hi_factor=round(fac[1], 3),
               narrow_lo=round(sugg["narrow"][0], 3), narrow_hi=round(sugg["narrow"][1], 3),
               wide_lo=round(sugg["wide"][0], 3), wide_hi=round(sugg["wide"][1], 3),
               ridge_us_min=round(10 ** ry.min()), ridge_us_max=round(10 ** ry.max()),
               ridge_amp_lo_v=round(10 ** rx.min(), 3), ridge_amp_hi_v=round(10 ** rx.max(), 3),
               **{f"n_{k}": int(cnt[k]) for k in CLASS_ORDER if k != "noise"}, n_noise=int(cnt["noise"]),
               n_saturated_single=int(d.loc[d["class"] == "single", "saturated"].sum()), n_single_other_option=n_alt)
    cw = pd.DataFrame([row]); cw["frac_single_total"] = round(cnt["single"] / max(len(d), 1), 4)
    cw.to_csv(run.table("cleaning_window.csv"), index=False)
    flags = run.threshold_flags()
    fs = cnt["single"] / max(len(d), 1)
    if fs < p.get("min_single_fraction", 0.5):
        flags.append(("warning", f"singles only {fs*100:.0f} % of events"))
    if cnt["double"] / max(len(d), 1) > 0.15:
        flags.append(("warning", f"{cnt['double']/len(d)*100:.0f} % doubles"))
    rise = 10 ** (ry.max() - ry.min())
    if rise > 1.2:
        flags.append(("info", f"typical {by.upper()} changes {rise:.1f}× over {10 ** rx.min():.2f}–{10 ** rx.max():.2f} V "
                              f"({10 ** ry.min():.0f}–{10 ** ry.max():.0f} µs) – measured at half the threshold-relative amplitude, "
                              "so partly a threshold effect"))
    if sugg["n_events"] < 300:
        flags.append(("warning", f"only {sugg['n_events']} events to learn the ridge from"))
    # figure
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(f"Step 3 – Cleaning  |  {run.label()}  |  amplitude-following window on PMT{sig} {by.upper()}",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    lr = np.log10(w[ev] / ridge_at(sugg["ridge"], a[ev]))
    bins = np.linspace(-0.6, 0.6, 200)
    for k in ["satellite", "single", "double", "subpop"]:
        axs[0].hist(lr[d.loc[ev, "class"] == k].clip(-0.6, 0.6), bins=bins, color=CLASS_COLORS[k], alpha=0.85, label=f"{k} ({cnt[k]})")
    for fp, sty, nm in [(fac, dict(color="k", lw=1.3), "used"), (sugg[alt], dict(color="k", lw=1, ls=":"), alt)]:
        for x_ in fp:
            axs[0].axvline(np.log10(x_), **sty)
    axs[0].set_yscale("log"); axs[0].legend(fontsize=8, loc="upper right")
    axs[0].set_xlabel(f"log10({by.upper()} / typical {by.upper()} at that amplitude)")
    widen = float(np.max(sugg["spread_scale"]))
    axs[0].set_title(f"window × {fac[0]:.2f} – × {fac[1]:.2f} ({src}); dotted: {alt} × {sugg[alt][0]:.2f} – {sugg[alt][1]:.2f}"
                     + (f"\nlines = base factors; up to {widen:.1f}× wider (log) at low amplitude, where FWHM scatters more" if widen > 1.05 else ""),
                     loc="left", fontsize=9)
    dd = d[d["class"] != "noise"]
    for k in ["satellite", "single", "double", "subpop"]:
        s_ = dd[dd["class"] == k]
        axs[1].scatter(s_[f"{by}{sig}"].clip(lower=1), s_[f"amp{sig}"], s=3, color=CLASS_COLORS[k], alpha=0.4, rasterized=True)
    axs[1].scatter(dd.loc[dd["saturated"], f"{by}{sig}"].clip(lower=1), dd.loc[dd["saturated"], f"amp{sig}"], s=6, color=FLAG_COLOR, label="saturated")
    axs[1].plot(gt.ridge_us, gt.amp_V, color="tab:red", lw=1.2, label="typical width (ridge)")
    axs[1].plot(10 ** ry, 10 ** rx, "o", color="tab:red", ms=3)
    axs[1].plot(gt.lo_used_us, gt.amp_V, color="k", lw=1.3, label="window used"); axs[1].plot(gt.hi_used_us, gt.amp_V, color="k", lw=1.3)
    axs[1].plot(gt[f"lo_{alt}_us"], gt.amp_V, color="k", lw=1, ls=":", label=f"{alt} option ({n_alt} singles)")
    axs[1].plot(gt[f"hi_{alt}_us"], gt.amp_V, color="k", lw=1, ls=":")
    axs[1].set_xscale("log"); axs[1].set_yscale("log"); _plain_log_x(axs[1]); _plain_log_x(axs[1], axis="y"); axs[1].legend(fontsize=8)
    axs[1].set_xlabel(f"PMT{sig} {by.upper()} [µs]"); axs[1].set_ylabel(f"PMT{sig} amplitude [V]")
    axs[1].set_title("amplitude vs width class (lines = window)", loc="left")
    axs[2].bar(CLASS_ORDER, cnt.values, color=[CLASS_COLORS[k] for k in CLASS_ORDER])
    for i, k in enumerate(CLASS_ORDER):
        axs[2].text(i, cnt[k], f"{cnt[k]/len(d)*100:.1f} %", ha="center", va="bottom", fontsize=9)
    axs[2].set_title(f"event classes (n={len(d)})", loc="left")
    fig.tight_layout(rect=(0, 0.06 + 0.03 * len(flags), 1, 1)); _flags_footer(fig, flags, y0=0.02 + 0.03 * max(len(flags) - 1, 0))
    fig.savefig(run.dir / "step3_checkpoint.png", dpi=110, bbox_inches="tight")
    nums = {"window": f"amplitude-following on {by}{sig}: typical × {fac[0]:.3f} – × {fac[1]:.3f} ({src}); "
                      f"typical {10 ** ry.min():.0f}–{10 ** ry.max():.0f} µs over {10 ** rx.min():.2f}–{10 ** rx.max():.2f} V",
            "options": f"narrow × {sugg['narrow'][0]:.3f} – {sugg['narrow'][1]:.3f}, wide × {sugg['wide'][0]:.3f} – {sugg['wide'][1]:.3f}; "
                       f"{alt} would give {n_alt} singles ({n_alt - int(cnt['single']):+d})"}
    nums.update({f"n_{k}": int(v) for k, v in cnt.items()}, frac_single=round(fs, 3))
    write_step_summary(run, 3, "Cleaning", nums, flags,
                       params=dict(window_param=by, window_mode="ridge", ridge_option=option, ridge_factors=p.get("ridge_factors"),
                                   noise_cut_v=p["noise_cut_v"]))
    plt.show() if show else plt.close(fig)
    return dict(clean=d, window=fac, counts=cnt, flags=flags, bands=[row], ridge=sugg)


# =============================================================================
#  Step 4 – Populations (KDE + monotonic matching, 261113/261117)
# =============================================================================
def kde_peaks(amp, bw=0.02, min_frac=0.002):
    """KDE maxima on log10(amp). `bw` is an ABSOLUTE bandwidth in log10 units (since 0.1.1;
    scipy's bw_method is a factor of the data SD, so it is converted here)."""
    x = np.log10(amp)
    grid = np.linspace(x.min() - 0.2, x.max() + 0.2, 3000)
    sd = x.std(ddof=1)
    kde = gaussian_kde(x, bw_method=bw / sd if sd > 0 else bw)(grid)
    pk, _ = find_peaks(kde, prominence=0.01 * kde.max())
    pv = 10 ** grid[pk]
    w = np.array([((amp > v / 1.08) & (amp < v * 1.08)).mean() for v in pv])
    keep = w >= min_frac
    return pv[keep], w[keep], grid, kde


def align_peaks(pv, w, conc, k, lam=0.10, mu=0.002):
    P, Q = len(pv), len(conc)
    cost = np.zeros((P + 1, Q + 1)); back = {}
    cost[0, :] = mu * np.arange(Q + 1)
    cost[:, 0] = lam * np.r_[0, np.cumsum(w)]
    for i in range(1, P + 1):
        for j in range(1, Q + 1):
            cost[i, j], back[i, j] = min((cost[i-1, j-1] + w[i-1] * np.log(pv[i-1] / (k * conc[j-1])) ** 2, "m"),
                                         (cost[i-1, j] + lam * w[i-1], "p"), (cost[i, j-1] + mu, "c"))
    i, j, match = P, Q, {}
    while i > 0 and j > 0:
        t = back[i, j]
        if t == "m":
            match[j-1] = i-1; i, j = i-1, j-1
        elif t == "p":
            i -= 1
        else:
            j -= 1
    return cost[P, Q], match


def identify_populations(amp, conc, k=None, bw=0.02, min_frac=0.002, lam=0.10, mu=0.002):
    pv, w, grid, kde = kde_peaks(amp, bw, min_frac)
    if k is None:
        k_grid = np.geomspace(pv.min() / conc.max() / 3, pv.max() / conc.min() * 3, 800)
        _, match, k = min(((*align_peaks(pv, w, conc, kk, lam, mu), kk) for kk in k_grid), key=lambda t: t[0])
    else:
        _, match = align_peaks(pv, w, conc, k, lam, mu)
    return dict(k=k, peaks=pv, weights=w, match=match, grid=grid, kde=kde)


def _k_text(k, unit, digits):
    """k for titles / summaries: 'n/a' when there is no k (only concentration-0 populations)."""
    return f"{k:.{digits}g} V/{unit}" if k == k else "n/a (concentration 0 only)"


def blank_center(amp, ref_v=None, bw=0.02, min_frac=0.002, max_ratio=3.0):
    """Centre of a concentration-0 population (not on the k·c line; backlog item 13, 0.4.0.dev14).
    Strongest KDE peak among the singles dimmer than ref_v / max_ratio (ref_v = dimmest centre of the other
    populations; the KDE runs on that dim subset only, so a small dim population is not lost next to a bright one),
    or among all singles when ref_v is None (concentration 0 is the only population).
    Returns (centre_V or nan, upper limit of the search in V or nan)."""
    lim = ref_v / max_ratio if ref_v is not None and ref_v == ref_v else np.nan
    sub = amp if lim != lim else amp[amp < lim]
    if len(sub) < 3:
        return np.nan, lim
    pv, w, _, _ = kde_peaks(sub, bw, min_frac)
    return (float(pv[np.argmax(w)]) if len(pv) else np.nan), lim


def gate(amp, centers, n_conc, tol=0.15):
    cent = np.array([centers.get(q, np.nan) for q in range(n_conc)])
    d = np.abs(np.log(amp[:, None]) - np.log(cent[None, :]))
    d[:, np.isnan(cent)] = np.inf
    j = d.argmin(1)
    return np.where(d[np.arange(len(amp)), j] < np.log(1 + tol), j, -1)


def run_step4(run: Run, show=True) -> dict:
    p = run.p; sig = run.sig
    d = pd.read_csv(run.table("droplets_clean.csv"))
    d = d.drop(columns=[c for c in d.columns if c.startswith(("population", "concentration"))])   # re-run safe
    conc = np.array([float(c) for c in run.cfg["populations"]["expected"]], float)
    unit = run.cfg["populations"].get("unit", "")
    s = d[d["class"] == "single"].copy()
    amp = s[f"amp{sig}"].to_numpy()
    zero = conc == 0                                  # concentration-0 populations: not on the k·c line (item 13)
    blank_info = {}
    if not zero.any():
        info = identify_populations(amp, conc, k=p.get("k_fixed"), bw=p["kde_bandwidth_log10"], min_frac=p["peak_min_fraction"])
        centers = {q: info["peaks"][i] for q, i in info["match"].items()}
    else:
        ipos = np.flatnonzero(~zero)
        if len(ipos):                                 # k fitted and peaks matched on the concentrations > 0 only
            info = identify_populations(amp, conc[ipos], k=p.get("k_fixed"), bw=p["kde_bandwidth_log10"], min_frac=p["peak_min_fraction"])
            info["match"] = {int(ipos[q]): i for q, i in info["match"].items()}
        else:                                         # only concentration 0: no k
            pv_, w_, grid_, kde_ = kde_peaks(amp, p["kde_bandwidth_log10"], p["peak_min_fraction"])
            info = dict(k=np.nan, peaks=pv_, weights=w_, match={}, grid=grid_, kde=kde_)
        centers = {q: info["peaks"][i] for q, i in info["match"].items()}
    auto_centers = dict(centers)
    for c_, v in (p.get("manual_centers") or {}).items():
        centers[list(conc).index(float(c_))] = float(v)
    if zero.any():                                    # after manual centres: the dim search uses the reviewed centres
        ratio = float(p.get("blank_max_ratio", 3.0))
        others = [v for q, v in centers.items() if not zero[q] and v == v]
        for q in np.flatnonzero(zero):
            cen, lim = blank_center(amp, min(others) if others else None, p["kde_bandwidth_log10"], p["peak_min_fraction"], ratio)
            auto_centers[q] = cen; blank_info[q] = dict(limit=lim, ratio=ratio)
            if q not in centers and cen == cen:
                centers[q] = cen
    lab = gate(amp, centers, len(conc), p["gate_tolerance"])
    s["population"] = lab
    s["concentration"] = np.where(lab >= 0, conc[np.clip(lab, 0, None)], np.nan)
    d = d.merge(s[["population", "concentration"]], left_index=True, right_index=True, how="left")
    d.to_csv(run.table("droplets_clean.csv"), index=False)
    # nearest population (no gate) -> outside fraction per population
    cent_arr = np.array([centers.get(q, np.nan) for q in range(len(conc))])
    if np.isfinite(cent_arr).any():
        dist = np.abs(np.log(amp[:, None]) - np.log(cent_arr[None, :])); dist[:, ~np.isfinite(cent_arr)] = np.inf
        nearest = dist.argmin(1)
    else:
        nearest = np.full(len(amp), -1)
    rows = []
    manual_keys = [float(c_) for c_ in (p.get("manual_centers") or {}).keys()]
    for q, c_ in enumerate(conc):
        n_ = int((lab == q).sum()); cen = centers.get(q, np.nan); nn = int((nearest == q).sum())
        on_line = c_ != 0                             # concentration 0: no model value, no deviation (was ∞)
        rows.append(dict(run_id=run.run_id, concentration=c_, unit=unit, k_V_per_unit=info["k"], model_V=info["k"] * c_ if on_line else np.nan,
                         center_V=cen, deviation_pct=(cen / (info["k"] * c_) - 1) * 100 if cen == cen and on_line else np.nan, n=n_,
                         n_nearest=nn, outside_pct=round((nn - n_) / nn * 100, 1) if nn else np.nan,
                         manual=str(c_) in map(str, (p.get("manual_centers") or {}).keys())))
        if zero.any():                                # extra columns only for runs with a concentration-0 population
            rows[-1].update(center_auto_V=auto_centers.get(q, np.nan),
                            center_rule="manual (params.manual_centers)" if float(c_) in manual_keys else
                            ("k·c match" if on_line else "concentration 0: strongest dim KDE peak"))
    cal = pd.DataFrame(rows); cal.to_csv(run.table("calibration.csv"), index=False)
    out_frac = float((lab < 0).mean()) if len(lab) else np.nan
    used = set(info["match"].values())
    for q in blank_info:                              # the KDE peak taken as a concentration-0 centre is not 'unassigned'
        used |= {i for i, v in enumerate(info["peaks"]) if q in centers and abs(np.log(v / centers[q])) < 0.01}
    extra =[(round(float(info["peaks"][i]), 3), round(float(info["weights"][i]) * 100, 1)) for i in range(len(info["peaks"])) if i not in used]
    flags = run.threshold_flags()
    for q, b in blank_info.items():
        where = (f"singles below {b['limit']:.3g} V (dimmest other centre ÷ {b['ratio']:g})" if b["limit"] == b["limit"] else "all singles")
        auto = auto_centers.get(q, np.nan)
        if float(conc[q]) in manual_keys:
            flags.append(("info", f"concentration 0: manual centre {centers[q]:.4g} V used (automatic: "
                                  f"{'none' if auto != auto else f'{auto:.4g} V'}, strongest KDE peak of {where})"))
        elif auto == auto:
            flags.append(("info", f"concentration 0: centre {auto:.4g} V = strongest KDE peak of {where} – check it; adjust with "
                                  f"params.manual_centers {{0.0: <V>}} or params.blank_max_ratio"))
    if cal["center_V"].isna().any():
        flags.append(("warning", "missing population(s): " + ", ".join(f"{c:g}" for c in cal.loc[cal['center_V'].isna(), 'concentration'])))
    if extra:
        flags.append(("warning", f"unassigned KDE peaks [V, %]: {extra}"))
    if out_frac > p.get("max_outside_fraction", 0.10):
        flags.append(("warning", f"{out_frac*100:.1f} % singles outside gates"))
    for _, r_ in cal.iterrows():
        if len(conc) > 1 and r_["outside_pct"] == r_["outside_pct"] and r_["outside_pct"] > p.get("max_outside_fraction", 0.10) * 100:
            flags.append(("warning", f"{r_['concentration']:g} {unit}: {r_['outside_pct']:.1f} % of its singles outside the gate ({r_['n_nearest'] - r_['n']} of {r_['n_nearest']})"))
    sat_level = run.saturation_level(d[f"amp{sig}"])
    sat_level = np.inf if sat_level is None else sat_level
    top = max(centers.values()) * (1 + p["gate_tolerance"]) if centers else np.inf
    n_sat_out = int(((lab < 0) & (amp >= sat_level)).sum())
    if top < sat_level and n_sat_out >= max(3, 0.005 * len(amp)):   # ignore single saturated outliers
        flags.append(("warning", f"{n_sat_out} saturated singles lie above the top gate ({top:.2f} V < saturation {sat_level + p.get('saturation_margin_v', 0.01):.2f} V) – gated stats exclude them"))
    if len(conc) > 1 and cal["deviation_pct"].abs().max() > 25:
        flags.append(("warning", f"max deviation from k·c model {cal['deviation_pct'].abs().max():.0f} %"))
    # gate composition: ALL events (every class) inside each population gate
    tol = p["gate_tolerance"]; aa = d[f"amp{sig}"].to_numpy()
    comp = []
    for q, c_ in enumerate(conc):
        cen = centers.get(q, np.nan)
        if cen != cen:
            continue
        m = (aa >= cen / (1 + tol)) & (aa < cen * (1 + tol))
        comp.append(dict(run_id=run.run_id, concentration=c_, gate_lo_V=cen / (1 + tol), gate_hi_V=cen * (1 + tol), n_all=int(m.sum()),
                         **{f"n_{k}": int((m & (d["class"] == k).to_numpy()).sum()) for k in CLASS_ORDER}))
    comp = pd.DataFrame(comp); comp.to_csv(run.table("gate_composition.csv"), index=False)
    # figure: A singles (linear), A' singles (log y), B all events by class (log y)
    fig = plt.figure(figsize=(17, 12.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.4, 1], hspace=0.38, wspace=0.18)
    fig.suptitle(f"Step 4 – Populations  |  {run.label()}  |  PMT{sig}, singles n={len(s)} of {len(d)} events", fontsize=13, fontweight="bold", x=0.01, ha="left")
    la_all = np.log10(np.clip(aa, 1e-4, None))
    lo_x = min(np.log10(p["noise_cut_v"]) - 0.2, info["grid"][0]); hi_x = max(np.log10(p.get("detector_max_v", 10.0)) + 0.05, info["grid"][-1])
    bins = np.linspace(lo_x, hi_x, 280); la = np.log10(amp)
    sat = sat_level + p.get("saturation_margin_v", 0.01) if np.isfinite(sat_level) else None
    def _marks(ax):
        for q, v in centers.items():
            for e in (v / (1 + tol), v * (1 + tol)):
                ax.axvline(np.log10(e), **GATE_STYLE)
        if sat is not None:
            ax.axvline(np.log10(sat), color=FLAG_COLOR, ls="--", lw=1)
        ax.axvline(np.log10(p["noise_cut_v"]), color="0.3", ls=":", lw=1)
        ax.set_xlim(lo_x, hi_x)
    pops = sorted(set(lab), key=lambda x: (x < 0, x))
    for row, ylog in [(0, False), (1, True)]:
        ax = fig.add_subplot(gs[row, 0])
        ax.hist([la[lab == pop] for pop in pops], bins=bins, stacked=True,
                color=[OUTSIDE_COLOR if pop < 0 else POP_COLORS[pop % 10] for pop in pops],
                label=[("singles outside gates" if pop < 0 else f"{conc[pop]:g} {unit} (gated)") + f": n={(lab == pop).sum()}" for pop in pops])
        if not ylog:
            ax.plot(info["grid"], info["kde"] * len(amp) * (bins[1] - bins[0]), "k-", lw=1, label="KDE (singles)")
        else:
            ax.set_yscale("log")
        _marks(ax); ax.set_ylabel("singles"); ax.legend(fontsize=8, loc="upper left")
        ax.set_title(("A. singles only" if row == 0 else "A. singles only – log y") +
                     (f";  k = {_k_text(info['k'], unit, 3)};  outside gates {out_frac*100:.1f} %" if row == 0 else ""), loc="left")
    ax = fig.add_subplot(gs[2, 0])
    n_off = int((la_all < lo_x).sum())
    ax.hist([la_all[(d["class"] == k).to_numpy()] for k in CLASS_ORDER], bins=bins, stacked=True,
            color=[CLASS_COLORS[k] for k in CLASS_ORDER], label=[f"{k}: n={(d['class'] == k).sum()}" for k in CLASS_ORDER])
    ax.set_yscale("log"); _marks(ax); ax.set_ylabel("events"); ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"B. all events, nothing removed (colour = step 3 class) – log y" + (f";  {n_off} events below {10**lo_x:.3g} V not shown" if n_off else ""), loc="left")
    ax.set_xlabel(f"log₁₀ PMT{sig} amplitude [log V]   (grey dashed = ±{tol*100:.0f} % gates, red = saturation, dotted = noise cut {p['noise_cut_v']} V)")
    # calibration
    ax = fig.add_subplot(gs[0, 1])
    prev = previous_runs(run, "calibration.csv")
    if prev is not None:
        for rid, g in prev.groupby("run_id"):
            ax.scatter(g["concentration"], g["center_V"], s=25, color="0.6", alpha=0.7)
        ax.scatter([], [], s=25, color="0.6", label="earlier runs")
    cc = np.linspace(0, conc.max() * 1.1, 50)
    ax.plot(cc, info["k"] * cc, **GATE_STYLE, label="k·c")
    ax.scatter(cal["concentration"], cal["center_V"], s=50, color=[POP_COLORS[i % 10] for i in range(len(conc))], zorder=3, label=f"run {run.run_id}")
    ax.set_xlabel(f"concentration [{unit}]"); ax.set_ylabel("population centre [V]"); ax.legend(fontsize=8); ax.set_title("calibration", loc="left")
    # tables: per-population outside and gate composition
    ax = fig.add_subplot(gs[1:, 1]); ax.set_axis_off()
    cells = [[f"{r_['concentration']:g}", f"{r_['center_V']:.3f}", f"{int(r_['n'])}", f"{int(r_['n_nearest'])}",
              f"{r_['outside_pct']:.1f}" if r_['outside_pct'] == r_['outside_pct'] else "–"] for _, r_ in cal.iterrows()]
    h1 = 0.06 * (len(cells) + 1)
    t1 = ax.table(cellText=cells, colLabels=[f"conc [{unit}]", "centre [V]", "gated", "nearest", "outside %"], bbox=[0, 0.92 - h1, 1, h1],
                  colWidths=[0.26, 0.2, 0.18, 0.18, 0.18])
    t1.auto_set_font_size(False); t1.set_fontsize(9)
    ax.text(0, 0.95, "singles per population (nearest centre, no gate)", fontsize=10, transform=ax.transAxes)
    if len(comp):
        cells2 = [[f"{r_['concentration']:g}", f"{r_['gate_lo_V']:.2f}–{r_['gate_hi_V']:.2f}", f"{r_['n_all']}"] + [f"{r_[f'n_{k}']}" for k in CLASS_ORDER]
                  for _, r_ in comp.iterrows()]
        y2 = 0.92 - h1 - 0.12; h2 = 0.06 * (len(cells2) + 1)
        ax.text(0, y2 + 0.03, "all events inside each gate, by step 3 class", fontsize=10, transform=ax.transAxes)
        t2 = ax.table(cellText=cells2, colLabels=["conc", "gate [V]", "all"] + CLASS_ORDER, bbox=[0, y2 - h2, 1, h2],
                      colWidths=[0.08, 0.18, 0.1, 0.11, 0.15, 0.11, 0.12, 0.13])
        t2.auto_set_font_size(False); t2.set_fontsize(9)
    fig.subplots_adjust(bottom=0.06 + 0.022 * len(flags), top=0.93, left=0.05, right=0.98)
    _flags_footer(fig, flags, y0=0.015 + 0.022 * max(len(flags) - 1, 0))
    fig.savefig(run.dir / "step4_checkpoint.png", dpi=110, bbox_inches="tight")
    write_step_summary(run, 4, "Populations", dict(k=_k_text(info['k'], unit, 4), outside_pct=round(out_frac * 100, 1),
                                                   **{f"center_{c:g}": round(v, 3) for c, v in zip(conc, cal["center_V"])}), flags,
                       params={k: p.get(k) for k in ["kde_bandwidth_log10", "peak_min_fraction", "gate_tolerance", "manual_centers", "k_fixed"]
                               + (["blank_max_ratio"] if zero.any() else [])})
    plt.show() if show else plt.close(fig)
    return dict(clean=d, calibration=cal, info=info, flags=flags, gate_composition=comp)


# =============================================================================
#  Step 5 – Readouts
# =============================================================================
def population_summary(d, sig, unit=""):
    s = d[d["class"] == "single"].copy()
    s["population"] = s["population"].fillna(-1) if "population" in s else -1
    rows = []
    for pop, g in s.groupby("population"):
        a = g[f"amp{sig}"]
        rows.append(dict(population=int(pop), concentration=g["concentration"].iloc[0] if pop >= 0 else np.nan, unit=unit, n=len(g),
                         fraction=len(g) / len(s), amp_median_V=a.median(), amp_cv_pct=a.std() / a.mean() * 100 if len(g) > 1 else np.nan,
                         frac_saturated=g["saturated"].mean(), area_median=g[f"area{sig}"].median(),
                         width_median_us=g[f"width{sig}"].median(), fwhm_median_us=g[f"fwhm{sig}"].median()))
    band = s["band"].fillna("all").replace("", "all") if "band" in s else pd.Series("all", index=s.index)
    for bname, g in s.groupby(band, sort=False):
        a = g[f"amp{sig}"]
        rows.append(dict(population=-9, band=bname, concentration=np.nan, unit=unit, n=len(g), fraction=len(g) / len(s), amp_median_V=a.median(),
                         amp_cv_pct=a.std() / a.mean() * 100 if len(g) > 1 else np.nan, frac_saturated=g["saturated"].mean(),
                         area_median=g[f"area{sig}"].median(), width_median_us=g[f"width{sig}"].median(), fwhm_median_us=g[f"fwhm{sig}"].median()))
    allev = d.copy()
    bandall = allev["band"].fillna("all").replace("", "all") if "band" in allev else pd.Series("all", index=allev.index)
    for bname, g in allev[allev["class"] == "subpop"].groupby(bandall[allev["class"] == "subpop"], sort=False):
        a = g[f"amp{sig}"]
        rows.append(dict(population=-5, band=bname, concentration=np.nan, unit=unit, n=len(g), fraction=np.nan, amp_median_V=a.median(),
                         amp_cv_pct=a.std() / a.mean() * 100 if len(g) > 1 else np.nan, frac_saturated=g["saturated"].mean(),
                         area_median=g[f"area{sig}"].median(), width_median_us=g[f"width{sig}"].median(), fwhm_median_us=g[f"fwhm{sig}"].median()))
    out = pd.DataFrame(rows)
    if "band" not in out:
        out["band"] = ""
    out["band"] = out["band"].fillna("")
    return out   # population: >=0 gated, -1 outside gates, -9 all singles of one band, -5 subpopulation events of one band (not singles)


def positive_fraction(d, col, threshold, by="population"):
    s = d[d["class"] == "single"]
    return s.groupby(by)[col].apply(lambda x: (x > threshold).mean()).rename("positive_fraction").reset_index()


def run_step5(run: Run, show=True) -> dict:
    p = run.p; sig = run.sig
    d = pd.read_csv(run.table("droplets_clean.csv"))
    unit = run.cfg.get("populations", {}).get("unit", "")
    t = populations = population_summary(d, sig, unit)
    t.insert(0, "run_id", run.run_id)
    t.to_csv(run.table("populations_summary.csv"), index=False)
    flags = run.threshold_flags()
    for _, r in t[t["population"] >= 0].iterrows():
        if r["n"] < p.get("min_n_per_population", 100):
            flags.append(("warning", f"{r['concentration']:g} {unit}: n={r['n']}"))
        if r["frac_saturated"] > 0.05:
            flags.append(("warning", f"{r['concentration']:g} {unit}: {r['frac_saturated']*100:.1f} % saturated (median underestimated)"))
        if r["amp_median_V"] > p.get("nonlinear_above_v", 5.0):
            flags.append(("info", f"{r['concentration']:g} {unit}: median {r['amp_median_V']:.2f} V in possibly non-linear range"))
    pos = None
    if p.get("positive_threshold") is not None:
        pos = positive_fraction(d, p.get("positive_col", f"amp{sig}"), p["positive_threshold"])
        pos.insert(0, "run_id", run.run_id); pos.to_csv(run.table("positive_fraction.csv"), index=False)
    s = d[d["class"] == "single"]
    dd = d[d[f"amp{sig}"] > 0]
    pop_s = s[s["population"].fillna(-1) >= 0] if "population" in s else s.iloc[0:0]
    centers_v = []
    calf = run.table("calibration.csv")
    if calf.exists():
        centers_v = pd.read_csv(calf)["center_V"].dropna().tolist()
    tol = p.get("gate_tolerance", 0.15)
    ro, ro_notes = step5_readouts(run, d, t)
    flags += ro_notes
    fig = plt.figure(figsize=(19, 21))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 0.55, 0.8], hspace=0.36, wspace=0.22)
    _plot_step5_readouts(fig, [gs[3, 0], gs[3, 1], gs[3, 2]], run, ro, t, unit)
    fig.suptitle(f"Step 5 – Readouts  |  {run.label()}  |  grey = background data, colour = identified populations",
                 fontsize=13, fontweight="bold", x=0.01, ha="left")
    params_ = [(f"area{sig}", "area [V·µs]"), (f"fwhm{sig}", "FWHM [µs]"), (f"width{sig}", "width [µs]")]
    for row, (bg, tag, bg_lab) in enumerate([(dd, f"UNFILTERED – all events (n={len(dd)})", "all events"),
                                             (s, f"FILTERED – singles only (n={len(s)}; grey = singles outside gates)", "singles outside gates")]):
        for col, (y, lab) in enumerate(params_):
            ax = fig.add_subplot(gs[row, col]); ok = bg[y] > 0
            ax.scatter(bg.loc[ok, f"amp{sig}"], bg.loc[ok, y], s=3, color="0.72", alpha=0.5, lw=0, rasterized=True, label=bg_lab)
            for q in sorted(pop_s["population"].dropna().unique()):
                g = pop_s[pop_s["population"] == q]
                ax.scatter(g[f"amp{sig}"], g[y], s=4, color=POP_COLORS[int(q) % 10], alpha=0.6, lw=0, rasterized=True,
                           label=f"{g['concentration'].iloc[0]:g} {unit} gated singles (n={len(g)})")
            sat_ = bg[bg["saturated"] & ok]
            ax.scatter(sat_[f"amp{sig}"], sat_[y], s=9, facecolor="none", edgecolor=FLAG_COLOR, lw=0.7, label=f"saturated (n={len(sat_)})")
            ax.set_xscale("log"); ax.set_yscale("log")
            for c_ in centers_v:
                for e in (c_ / (1 + tol), c_ * (1 + tol)):
                    ax.axvline(e, **GATE_STYLE)
            if row == 0:
                ax.axvline(p["noise_cut_v"], color="0.3", ls=":", lw=1)
            _log_ticks(ax, "x"); _log_ticks(ax, "y")
            ax.set_xlabel(f"PMT{sig} amplitude [V]"); ax.set_ylabel(f"PMT{sig} {lab}")
            n0 = int((~ok).sum())
            if col == 0:
                ax.set_title(tag, loc="left", fontsize=11); ax.legend(fontsize=8, loc="upper left", markerscale=3)
            elif n0:
                ax.set_title(f"{n0} events with {lab.split(' [')[0]} = 0 not shown (log axis)", loc="left", fontsize=8, color="0.4")
    ax = fig.add_subplot(gs[2, :]); ax.set_axis_off()
    show_cols = ["concentration", "n", "fraction", "amp_median_V", "amp_cv_pct", "frac_saturated", "fwhm_median_us"]
    ts = t.sort_values("population", key=lambda x: x.replace({-1: 1e9, -9: 2e9, -5: 3e9}))
    tt, tt_pop, tt_band = ts[show_cols], ts["population"].tolist(), ts["band"].tolist()
    def _lab(pop_, c_, b_):
        if pop_ == -9:
            return "all singles" if b_ in ("", "all") else f"all: {b_}"
        if pop_ == -5:
            return "subpop" if b_ in ("", "all") else f"subpop: {b_}"
        return "outside" if c_ != c_ else f"{c_:g} {unit}"
    cells = [[_lab(pop_, c_, b_), f"{int(n_)}", "–" if fr != fr else f"{fr*100:.1f}", f"{m:.3f}", f"{cv:.1f}", f"{sa*100:.1f}", f"{fw:.0f}"]
             for pop_, b_, (c_, n_, fr, m, cv, sa, fw) in zip(tt_pop, tt_band, tt.itertuples(index=False))]
    h = min(0.13 * (len(cells) + 1), 0.9)
    tb = ax.table(cellText=cells, colLabels=["population", "n", "% singles", "median [V]", "CV %", "sat. %", "FWHM [µs]"],
                  bbox=[0, 0.92 - h, 0.6, h], colWidths=[0.22, 0.1, 0.12, 0.14, 0.12, 0.12, 0.14])
    tb.auto_set_font_size(False); tb.set_fontsize(9.5)
    ax.text(0, 0.95, "singles by population (\"all\" = all singles of a band; \"subpop\" = subpopulation events, not singles)", transform=ax.transAxes, fontsize=10, va="bottom")
    y_txt = 0.92
    cw = run.table("cleaning_window.csv")
    if cw.exists():
        cwt = pd.read_csv(cw)
        nk = {k: int(cwt[f"n_{k}"].sum()) if f"n_{k}" in cwt else 0 for k in CLASS_ORDER}
        ntot = max(sum(nk.values()), 1)
        wins = "; ".join(f"{r_.get('band', 'all')}: {r_['lo_us']:.0f}–{r_['hi_us']:.0f}" for _, r_ in cwt.iterrows())
        ax.text(0.63, y_txt, "all events: " + ", ".join(f"{k} {nk[k]} ({nk[k]/ntot*100:.0f} %)" for k in CLASS_ORDER)
                + f"\nsingle window(s) on {cwt['param'].iloc[0]}:\n  " + wins.replace("; ", "\n  ") + " µs"
                + f"\ngates: ±{tol*100:.0f} % around population centres (dashed)", transform=ax.transAxes, fontsize=9.5, va="top")
    fig.subplots_adjust(top=0.95, bottom=0.03 + 0.016 * len(flags), left=0.05, right=0.98)
    _flags_footer(fig, flags, y0=0.01 + 0.016 * max(len(flags) - 1, 0))
    fig.savefig(run.dir / "step5_readouts_checkpoint.png", dpi=110, bbox_inches="tight")
    _nums = {f"median_{r['concentration']:g}": round(r["amp_median_V"], 3) for _, r in t[t["population"] >= 0].iterrows()}
    if ro["drift"]:
        _nums.update(drift_common_offset_p2p_mV=ro["drift"]["common_offset_p2p_mV"], drift_dimmest_shift_pct=ro["drift"]["dimmest_shift_pct"],
                     drift_brightest_shift_pct=ro["drift"]["brightest_shift_pct"])
    _nums.update({f"snr_{r.concentration:g}": r.snr for r in ro["snr"].itertuples()} if len(ro["snr"]) else {})
    _nums.update({f"snr_vt_{r.concentration:g}": r.snr_vt for r in ro["snr_vt"].itertuples()} if len(ro["snr_vt"]) else {})
    _nums.update({f"subpop_{r['band']}": f"n={int(r['n'])}, median {r['amp_median_V']:.3f} V, width {r['width_median_us']:.0f} µs" for _, r in t[t["population"] == -5].iterrows()})
    write_step_summary(run, 5, "Readouts", _nums, flags,
                       params={k: p.get(k) for k in ["positive_threshold", "positive_col", "min_n_per_population"]})
    plt.show() if show else plt.close(fig)
    return dict(summary=t, positive=pos, flags=flags, readouts=ro)


# =============================================================================
#  Summaries, overview, tools copy
# =============================================================================
def write_step_summary(run: Run, step: int, name: str, numbers: dict, flags, params: dict | None = None):
    lines = [f"# Step {step} – {name} – {run.label()}", "",
             f"*{_dt.date.today().isoformat()} · fads_tools {run.cfg.get('tools_version', __version__)} · signal PMT{run.sig}"
             f" · chip {run.chip or 'not recorded'}*", "",
             "## Parameters", "| parameter | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in (params or {}).items()]
    lines += ["", "## Key numbers", "| quantity | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in numbers.items()]
    lines += ["", "## Flags"] + ([f"- **{l}:** {t}" for l, t in flags] or ["- none"])
    notes = (run.cfg.get("notes") or {}).get(f"step{step}") or []
    if notes:
        lines += ["", "## Notes"] + [f"- {n}" for n in notes]
    (run.dir / f"step{step}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_note(run: Run, step, text: str):
    """Store a note for step N (or 'run') in config.yaml and refresh the Notes section of stepN_summary.md.
    Notes kept in config survive re-running a step."""
    key = f"step{step}" if re.fullmatch(r"\d+[a-z]?", str(step)) else str(step)
    cfg = _read_yaml(run.dir / "config.yaml")
    cfg.setdefault("notes", {}).setdefault(key, [])
    if text not in cfg["notes"][key]:
        cfg["notes"][key].append(text)
    _write_yaml(cfg, run.dir / "config.yaml"); run.cfg = cfg
    f = run.dir / f"{key}_summary.md"
    if f.exists():
        body = f.read_text(encoding="utf-8").split("\n## Notes")[0].rstrip("\n")
        f.write_text(body + "\n\n## Notes\n" + "\n".join(f"- {n}" for n in cfg["notes"][key]) + "\n", encoding="utf-8")


def size_check(analysis_dir, max_file_mb=10, max_folder_mb=100):
    """Write manifest.csv (one row per file under runs/ and comparison folders) and return it."""
    analysis_dir = Path(analysis_dir); rows = []
    for p_ in sorted(analysis_dir.rglob("*")):
        if not p_.is_file() or "__pycache__" in p_.parts or p_.name == "manifest.csv":
            continue
        rel = p_.relative_to(analysis_dir); top = rel.parts[2] if len(rel.parts) > 3 and rel.parts[0] == "runs" else ""
        rows.append(dict(file=str(rel).replace("\\", "/"), size_MB=round(p_.stat().st_size / 1e6, 3),
                         regenerable=top in ("cache", "tables", "figures") or p_.suffix == ".png",
                         kept="no (cache, not uploaded)" if top == "cache" else "yes"))
    m = pd.DataFrame(rows)
    m["over_file_limit"] = m["size_MB"] > max_file_mb
    m.to_csv(analysis_dir / "manifest.csv", index=False)
    return m


def update_runs_overview(run: Run, **fields):
    path = run.analysis_dir / "runs_overview.csv"
    ov = pd.read_csv(path, dtype=str).fillna("") if path.exists() else pd.DataFrame(columns=["run_id"])
    if run.run_id not in set(ov["run_id"]):
        ov = pd.concat([ov, pd.DataFrame([dict(run_id=run.run_id)])], ignore_index=True)
    for k, v in fields.items():
        if k not in ov.columns:
            ov[k] = ""
        ov.loc[ov["run_id"] == run.run_id, k] = str(v)
    ov.to_csv(path, index=False)


def create_run_folder(analysis_dir, run_id, toolkit_dir, experiment: dict, signal_pmt: int, params: dict, populations: dict | None = None,
                      template="run_template.ipynb") -> Path:
    """Create runs/run_<id>/ with frozen tools copy, config.yaml and the per-run notebook."""
    toolkit_dir = Path(toolkit_dir)
    rd = Path(analysis_dir) / "runs" / f"run_{run_id}"
    (rd / "tools").mkdir(parents=True, exist_ok=True)
    shutil.copy2(toolkit_dir / "fads_tools.py", rd / "tools" / "fads_tools.py")
    cfg = dict(run_id=str(run_id), experiment=experiment, signal_pmt=signal_pmt, mode="step",
               tools_version=__version__, tools_date=__date__, tools_copied=_dt.date.today().isoformat(),
               params=params, populations=populations or {})
    _write_yaml(cfg, rd / "config.yaml")
    nb = rd / f"run_{run_id}.ipynb"
    if not nb.exists():
        txt = (toolkit_dir / "templates" / template).read_text(encoding="utf-8").replace("{{RUN_ID}}", str(run_id))
        nb.write_text(txt, encoding="utf-8")
    return rd


# =============================================================================
#  Width-vs-FWHM comparison helper (step 3, multi-sample runs)
# =============================================================================

def compare_windows(df: pd.DataFrame, sig: int, threshold: float, p: dict,
                    show: bool = True) -> dict:
    """Compare width-based vs FWHM-based single-droplet windows (step 3).

    Runs the full band + subpop classification for both window parameters and
    returns class counts, a cross-tabulation, and a side-by-side figure.  Call
    this before setting ``window_param`` and ``single_window_us`` /
    ``window_bands`` in config.yaml for multi-sample (mixture / pool) runs.

    Parameters
    ----------
    df : pd.DataFrame
        Raw droplets (output of ``load_droplets``).
    sig : int
        Signal PMT (1 or 2).
    threshold : float
        Detection threshold [V] (``run.threshold`` or from config).
    p : dict
        Params block.  ``window_bands`` (if present) is used for both; only
        ``window_param`` is overridden.  ``single_window_us`` is used as the
        window if set.
    show : bool
        Whether to call ``plt.show()``.

    Returns
    -------
    dict with keys ``'width'``, ``'fwhm'``, ``'crosstab'``.
    ``'width'`` / ``'fwhm'`` → ``{'classified': df, 'bands': list, 'counts': Series}``.
    ``'crosstab'`` → pd.DataFrame (width-class rows × fwhm-class columns).
    """
    sat_level = (p.get("detector_max_v", 10.0) - threshold - p.get("saturation_margin_v", 0.01)
                 if threshold is not None else np.inf)   # unknown threshold: no saturation level (0.3.2)
    results: dict = {}
    for param in ("width", "fwhm"):
        p_ = dict(p, window_param=param)
        a = df[f"amp{sig}"]
        cls = pd.Series("noise", index=df.index, dtype=object)
        band_col = pd.Series("", index=df.index, dtype=object)
        bands = _bands(p_)
        for b in bands:
            w = df[f"{param}{sig}"]
            lo_a = max(b["amp_v"][0], p_["noise_cut_v"])
            m = (a >= lo_a) & (a < b["amp_v"][1])
            if m.sum() < 20:
                lo_w, hi_w, mode = np.nan, np.nan, np.nan
            else:
                lo_w, hi_w, mode = suggest_window(w[m], method=p_.get("window_suggest", "peak"), floor_us=p_.get("min_droplet_fwhm_us"))
            win = tuple(b["window_us"]) if b.get("window_us") else (lo_w, hi_w)
            b["_win"] = win; b["_mode"] = mode; b["_mask"] = m
            if win[0] != win[0]:          # nan → no window, leave as noise
                band_col[m] = b["name"]; continue
            cls[m] = np.select([w[m] < win[0], w[m] > win[1]], ["satellite", "double"], "single")
            sm = m & (cls == "single")
            if sm.sum() >= 20:
                med = float(a[sm].median())
                far = np.abs(np.log(a / med)) > np.log(p_.get("subpop_amp_ratio", 1.25))
                cls[m & (cls == "double") & far] = "subpop"
                b["single_median"] = med
            band_col[m] = b["name"]
        d_ = df.copy(); d_["class"] = cls; d_["band"] = band_col; d_["saturated"] = a >= sat_level
        cnt = d_["class"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
        results[param] = dict(classified=d_, bands=[dict(b) for b in bands], counts=cnt)

    ct = pd.crosstab(results["width"]["classified"]["class"],
                     results["fwhm"]["classified"]["class"],
                     margins=True, margins_name="total")
    ct.index.name = "width_class"; ct.columns.name = "fwhm_class"

    if show:
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
        fig.suptitle(f"Step 3 – width vs FWHM window comparison  |  PMT{sig}",
                     fontsize=12, fontweight="bold", x=0.01, ha="left")
        for i, param in enumerate(("width", "fwhm")):
            d_, cnt_, bands_ = results[param]["classified"], results[param]["counts"], results[param]["bands"]
            v = d_.loc[d_["class"] != "noise", f"{param}{sig}"]; v = v[v > 0]
            bins = np.geomspace(max(v.min(), 5), v.max() * 1.05, 120) if len(v) else 50
            for k in ["satellite", "single", "double", "subpop"]:
                axs[i].hist(d_.loc[d_["class"] == k, f"{param}{sig}"], bins=bins,
                            color=CLASS_COLORS[k], alpha=0.85, label=f"{k} ({int(cnt_[k])})")
            for b in bands_:
                win = b.get("_win", (np.nan, np.nan))
                if win[0] == win[0]:
                    axs[i].axvspan(*win, color="0.5", alpha=0.10)
                    for xv in win: axs[i].axvline(xv, **GATE_STYLE)
            axs[i].set_xscale("log"); axs[i].set_yscale("log"); _plain_log_x(axs[i])
            axs[i].legend(fontsize=8, loc="center right")
            n_s = int(cnt_["single"])
            axs[i].set_xlabel(f"PMT{sig} {param.upper()} [µs]")
            axs[i].set_title(f"{param.upper()} window | singles: {n_s} ({n_s/max(len(d_),1)*100:.0f} %)", loc="left")
        axs[2].set_axis_off()
        tdata = [[str(ct.iloc[r, c]) for c in range(len(ct.columns))] for r in range(len(ct.index))]
        t = axs[2].table(cellText=tdata,
                          rowLabels=[f"w={r}" for r in ct.index],
                          colLabels=[f"f={c}" for c in ct.columns], bbox=[0, 0.05, 1, 0.9])
        t.auto_set_font_size(False); t.set_fontsize(9)
        axs[2].set_title("crosstab (width rows × FWHM cols)", loc="left")
        fig.tight_layout()
        plt.show()
    return dict(width=results["width"], fwhm=results["fwhm"], crosstab=ct)


# =============================================================================
#  Step 6 – Comparison (collect, reference, calibration, counts, plots,
#                        summary figures, report)
# =============================================================================

# ---------------------------------------------------------------------------
# Colour and annotation helpers
# ---------------------------------------------------------------------------

_DEFAULT_LC: dict = {"A": "tab:red", "B": "tab:orange", "C": "tab:green",
                     "D": "tab:blue", "E": "grey", "F": "k"}


def _conc_color(c: float, cmap_name: str = "viridis",
                log_lo: float = -1.0, log_hi: float = 0.0) -> tuple:
    """Map a concentration to a colour on a log₁₀ scale (default: 0.1→dark, 1.0→bright)."""
    t = np.clip((np.log10(max(float(c), 1e-12)) - log_lo) / max(log_hi - log_lo, 1e-9) * 0.9, 0, 1)
    return plt.get_cmap(cmap_name)(t)


def _ring(ax, x, y, s: int = 170) -> None:
    """Red open circle to flag an inferred or uncertain VT baseline."""
    ax.scatter(x, y, s=s, facecolor="none", edgecolor="red", lw=1.4, zorder=4)


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collect_populations(experiment_dir, vt_source_map: dict,
                        rc: pd.DataFrame, sig: int = 2) -> pd.DataFrame:
    """Collect per-population results from all analysed runs into one table.

    Parameters
    ----------
    experiment_dir
        The ``<experiment>`` folder (must contain ``runs/``).
    vt_source_map
        ``{run_id: vt_run_id}`` for runs that have no own VT file
        (e.g. ``{"01b": "01a", "14a": "14b"}``).
    rc
        ``runs.csv`` as a DataFrame with ``run_id`` as index.
    sig
        Signal PMT; selects ``threshold{sig}`` from *rc*.

    Returns
    -------
    pd.DataFrame with columns: ``run_id``, ``loading``, ``time``, ``kind``
    (``'single'`` / ``'mixture'`` / ``'pool'``), ``flow_per_sample_ulh``,
    ``total_sample_flow_ulh``, ``concentration``, ``unit``, ``n``,
    ``median_thr_rel_V``, ``cv_pct``, ``threshold_V``, ``vt_baseline_V``,
    ``vt_from``, ``thr_minus_base_V``, ``median_base_corr_V``.
    """
    exp = Path(experiment_dir); rows = []
    for rd in sorted((exp / "runs").glob("run_*")):
        rid = rd.name[4:]
        ps = rd / "tables" / "populations_summary.csv"
        if not ps.exists() or rid not in rc.index:
            continue
        m = rc.loc[rid]
        vt_rid = vt_source_map.get(rid, rid)
        qc_path = exp / "runs" / f"run_{vt_rid}" / "tables" / "qc_summary.csv"
        if not qc_path.exists():
            continue
        q = pd.read_csv(qc_path).iloc[0]
        try:   # 'unknown' / '' → NaN: above-baseline values not available (0.3.2)
            thr = float(m.get(f"threshold{sig}", np.nan))
        except (TypeError, ValueError):
            thr = np.nan
        base = float(q["baseline_V"])
        p = pd.read_csv(ps); p = p[p["population"] >= 0]
        pops_str = str(m.get("populations", ""))
        conc_list = [] if pops_str.lower() in ("", "nan", "none") else \
                    [float(c) for c in pops_str.split(",")]
        kind = "pool" if len(conc_list) > 2 else ("mixture" if len(conc_list) == 2 else "single")
        f1, f2 = str(m.get("flow_sample1", "")), str(m.get("flow_sample2", ""))
        flows = [float(x) for x in [f1, f2] if x not in ("", "nan")]
        for _, r in p.iterrows():
            rows.append(dict(
                run_id=rid, loading=str(m.get("group", "")),
                time=str(m.get("time_saved", "")), kind=kind,
                flow_per_sample_ulh=flows[0] if flows else np.nan,
                total_sample_flow_ulh=sum(flows) if flows else np.nan,
                concentration=float(r["concentration"]),
                unit=str(r.get("unit", "")),
                n=int(r["n"]),
                median_thr_rel_V=float(r["amp_median_V"]),
                cv_pct=float(r["amp_cv_pct"]) if r["amp_cv_pct"] == r["amp_cv_pct"] else np.nan,
                threshold_V=thr, vt_baseline_V=base, vt_from=vt_rid,
                thr_minus_base_V=round(thr - base, 4),
                median_base_corr_V=round(float(r["amp_median_V"]) + thr - base, 4),
                # 0.4.0: two VTs per run → baseline_V is their mean; change after − before (NaN with one VT)
                vt_baseline_source=str(q.get("baseline_source", "VT")),
                vt_baseline_change_V=float(q["baseline_change_V"]) if "baseline_change_V" in q and q["baseline_change_V"] == q["baseline_change_V"] else np.nan,
            ))
    return pd.DataFrame(rows)


def reference_for(kind_a: str, kind_b: str) -> str:
    """Amplitude reference rule (Paweł 2026-12-01).

    * single vs single → ``'above VT baseline'``
    * anything involving a mixture or pool → ``'threshold-relative'``
    """
    return "above VT baseline" if kind_a == "single" and kind_b == "single" \
           else "threshold-relative"


def vt_amplitude_check(d: pd.DataFrame, experiment_dir,
                       unc_tol: float = 0.03) -> pd.DataFrame:
    """VT-peak vs droplet-median check for single runs with their own VT.

    For each single run where ``vt_from == run_id``, reads
    ``cache/vt_pulses.csv``, filters to droplet-like pulses near the expected
    amplitude, and compares the median VT peak above baseline with the
    threshold-relative droplet median.

    ``offset_V = vt_peak_above_base_V − droplet_median_thr_rel_V`` should
    equal ``thr_minus_base_V``.  ``offset_minus_thr_base_V ≈ 0`` means the VT
    baseline matches the detection conditions of the droplets file.  A
    deviation > *unc_tol* V makes the baseline *uncertain*.

    Returns
    -------
    pd.DataFrame with one row per successfully checked run.
    """
    exp = Path(experiment_dir); rows = []
    checked = d[(d["kind"] == "single") & (d["vt_from"] == d["run_id"])].drop_duplicates("run_id")
    for _, s in checked.iterrows():
        rid = s["run_id"]; cache = exp / "runs" / f"run_{rid}" / "cache" / "vt_pulses.csv"
        if not cache.exists(): continue
        v = pd.read_csv(cache); exp_ = float(s["median_base_corr_V"])
        if not np.isfinite(exp_): continue   # threshold unknown (0.3.2)
        v = v[(v["fwhm_us"] > 300) & (v["amp_V"] > 0.6 * exp_) & (v["amp_V"] < 1.4 * exp_)]
        if len(v) == 0: continue
        offset = round(float(v["amp_V"].median()) - float(s["median_thr_rel_V"]), 4)
        rows.append(dict(
            run_id=rid, loading=s["loading"],
            concentration=s["concentration"], unit=s.get("unit", ""),
            n_vt_pulses=len(v),
            vt_peak_above_base_V=round(float(v["amp_V"].median()), 4),
            droplet_median_thr_rel_V=round(float(s["median_thr_rel_V"]), 4),
            thr_minus_base_V=float(s["thr_minus_base_V"]),
            offset_V=offset,
            offset_minus_thr_base_V=round(offset - float(s["thr_minus_base_V"]), 4),
        ))
    return pd.DataFrame(rows)


def baseline_status_map(d: pd.DataFrame, vt_check: pd.DataFrame,
                        unc_tol: float = 0.03,
                        extra_uncertain: dict | None = None) -> dict:
    """Determine VT baseline status for each run.

    Parameters
    ----------
    d
        ``collect_populations`` output (must have ``run_id``, ``vt_from``).
    vt_check
        ``vt_amplitude_check`` output.
    unc_tol
        Tolerance [V] above which the VT-check offset is flagged as uncertain.
    extra_uncertain
        ``{run_id: reason_string}`` for runs that must be marked uncertain
        regardless of the VT check (e.g. pooled emulsions where the VT was
        recorded before or after the droplets file with a drifting baseline).

    Returns
    -------
    dict ``{run_id: (status_str, note_str)}``.
    *status_str* is one of ``'measured'``, ``'inferred'``, ``'uncertain'``,
    or a comma-separated combination (e.g. ``'inferred, uncertain'``).
    """
    extra_uncertain = extra_uncertain or {}
    pairs = d.drop_duplicates("run_id")[["run_id", "vt_from"]].values
    result = {}
    for rid, vt_from in pairs:
        reasons, st = [], []
        if vt_from != rid:
            st.append("inferred"); reasons.append(f"no own VT – baseline of VT {vt_from}")
        chk = vt_check[vt_check["run_id"] == rid]
        if len(chk) and abs(float(chk["offset_minus_thr_base_V"].iloc[0])) > unc_tol:
            st.append("uncertain")
            reasons.append(f"VT check off by {chk['offset_minus_thr_base_V'].iloc[0]:+.3f} V")
        src = vt_check[vt_check["run_id"] == vt_from]
        if vt_from != rid and len(src) and abs(float(src["offset_minus_thr_base_V"].iloc[0])) > unc_tol:
            st.append("uncertain")
            reasons.append(f"source VT {vt_from} check off by {src['offset_minus_thr_base_V'].iloc[0]:+.3f} V")
        if rid in extra_uncertain:
            st.append("uncertain"); reasons.append(extra_uncertain[rid])
        result[rid] = (", ".join(dict.fromkeys(st)) or "measured", "; ".join(reasons))
    return result


def annotate_baseline_status(d: pd.DataFrame, status_map: dict) -> pd.DataFrame:
    """Add ``baseline_status`` and ``baseline_note`` columns to *d*."""
    d = d.copy()
    d["baseline_status"] = d["run_id"].map(lambda r: status_map.get(r, ("unknown", ""))[0])
    d["baseline_note"]   = d["run_id"].map(lambda r: status_map.get(r, ("unknown", ""))[1])
    return d


def detection_settings_table(d: pd.DataFrame, status_map: dict) -> pd.DataFrame:
    """One-row-per-run detection-settings table (threshold, VT baseline, status)."""
    rows = []
    for _, r in d.drop_duplicates("run_id").iterrows():
        rid = r["run_id"]; st, note = status_map.get(rid, ("unknown", ""))
        rows.append(dict(run_id=rid, loading=r["loading"], time=r["time"],
                         threshold_V=r["threshold_V"], vt_baseline_V=r["vt_baseline_V"],
                         vt_from=r["vt_from"], thr_minus_base_V=r["thr_minus_base_V"],
                         baseline_status=st, baseline_note=note))
    return pd.DataFrame(rows)


def signal_ratio_to_pool(d: pd.DataFrame, pool_ref_id: str,
                         exclude_run_ids: list | None = None) -> pd.DataFrame:
    """Signal ratio of every population to a reference pool run.

    For each (run_id, concentration) not in *exclude_run_ids*, computes
    ``median / pool_ref_median`` for both amplitude references.

    Parameters
    ----------
    exclude_run_ids
        Run IDs excluded (defaults to ``[pool_ref_id]``).  Pass all pool run
        IDs to prevent the pool from comparing to itself.
    """
    if exclude_run_ids is None: exclude_run_ids = [pool_ref_id]
    P = d[d["run_id"] == pool_ref_id].set_index("concentration")
    g = d[~d["run_id"].isin(exclude_run_ids)].copy()
    g["ratio_thr_rel"]   = (g["median_thr_rel_V"]  / g["concentration"].map(P["median_thr_rel_V"])).round(4)
    g["ratio_base_corr"] = (g["median_base_corr_V"] / g["concentration"].map(P["median_base_corr_V"])).round(4)
    return g


def pool_calibration(d: pd.DataFrame, pool_ids: list,
                     ref_cols: tuple = ("median_thr_rel_V", "median_base_corr_V"),
                     single_subset: pd.DataFrame | None = None,
                     single_subset_label: str | None = None,
                     single_ref_col: str = "median_base_corr_V") -> pd.DataFrame:
    """Linear calibration fits (amplitude = k · concentration + b) for pool runs.

    Parameters
    ----------
    pool_ids
        Run IDs of pool runs; each gets a row per *ref_col*.
    ref_cols
        Amplitude columns to fit; first column is ``primary=True``.
    single_subset
        Pre-filtered subset of *d* for an additional single-run fit
        (e.g. ``d[(d.kind=='single') & (d.total_sample_flow_ulh==30)]``).
    single_subset_label
        Label for the single-run row (defaults to ``'single runs'``).
    single_ref_col
        Amplitude column for the single-run fit.

    Returns
    -------
    pd.DataFrame with columns: ``pool``, ``reference``, ``primary``,
    ``k_V_per_conc``, ``intercept_V``, ``max_abs_resid_V``, ``rms_resid_V``,
    ``resid_<c>`` for each concentration value.
    """
    rows = []
    for pid in pool_ids:
        p = d[d["run_id"] == pid]
        for col in ref_cols:
            c, y = p["concentration"].values, p[col].values
            k, b = np.polyfit(c, y, 1); res = y - (k * c + b)
            row = dict(pool=pid, reference=col, primary=(col == ref_cols[0]),
                       k_V_per_conc=round(k, 3), intercept_V=round(b, 3),
                       max_abs_resid_V=round(np.abs(res).max(), 3),
                       rms_resid_V=round(np.sqrt((res**2).mean()), 3))
            row.update({f"resid_{cv}": round(rv, 3) for cv, rv in zip(c, res)})
            rows.append(row)
    if single_subset is not None and len(single_subset):
        c, y = single_subset["concentration"].values, single_subset[single_ref_col].values
        k, b = np.polyfit(c, y, 1); res = y - (k * c + b)
        label = single_subset_label or "single runs"
        row = dict(pool=label, reference=single_ref_col, primary=True,
                   k_V_per_conc=round(k, 3), intercept_V=round(b, 3),
                   max_abs_resid_V=round(np.abs(res).max(), 3),
                   rms_resid_V=round(np.sqrt((res**2).mean()), 3))
        row.update({f"resid_{cv}": round(rv, 3) for cv, rv in zip(c, res)})
        rows.append(row)
    return pd.DataFrame(rows)


def flow_effect(d: pd.DataFrame, pairs: list) -> pd.DataFrame:
    """Signal change between flow-rate-paired runs at the same concentration.

    Parameters
    ----------
    pairs
        List of ``(run_ref, run_cmp, concentration)`` tuples.
        *run_ref* = lower-flow run, *run_cmp* = higher-flow run.

    Returns
    -------
    pd.DataFrame with one row per pair, including ``loading``,
    ``concentration``, ``run_ref``, ``run_cmp``, ``kind_ref``, ``kind_cmp``,
    ``flow_ref``, ``flow_cmp``, ``change_thr_rel_pct``,
    ``change_base_corr_pct``, ``baseline_status_ref``,
    ``baseline_status_cmp``, ``reference``, ``change_pct`` (using the agreed
    reference per ``reference_for``).
    """
    rows = []
    for lo, hi, conc in pairs:
        ar = d[(d["run_id"] == lo) & (d["concentration"] == conc)]
        br = d[(d["run_id"] == hi) & (d["concentration"] == conc)]
        if ar.empty or br.empty: continue
        a = ar.iloc[0]; b_ = br.iloc[0]
        ref = reference_for(a["kind"], b_["kind"])
        rows.append(dict(
            loading=a["loading"], concentration=conc, run_ref=lo, run_cmp=hi,
            kind_ref=a["kind"], kind_cmp=b_["kind"],
            flow_ref=a["total_sample_flow_ulh"], flow_cmp=b_["total_sample_flow_ulh"],
            change_thr_rel_pct=round(100 * (b_["median_thr_rel_V"] / a["median_thr_rel_V"] - 1), 1),
            change_base_corr_pct=round(100 * (b_["median_base_corr_V"] / a["median_base_corr_V"] - 1), 1),
            baseline_ref_V=a["vt_baseline_V"], baseline_cmp_V=b_["vt_baseline_V"],
            baseline_status_ref=a.get("baseline_status", ""),
            baseline_status_cmp=b_.get("baseline_status", ""),
            reference=ref,
        ))
    fl = pd.DataFrame(rows)
    if len(fl):
        fl["change_pct"] = np.where(fl["reference"] == "above VT baseline",
                                     fl["change_base_corr_pct"],
                                     np.where(fl["reference"] == "threshold-relative",
                                              fl["change_thr_rel_pct"], np.nan))
    return fl


def vt_spacing(experiment_dir, run_ids: list, rc: pd.DataFrame,
               min_amp_V: float = 1.0, min_fwhm_us: float = 200) -> pd.DataFrame:
    """Droplet spacing regularity in VT recordings (CV of inter-droplet gaps).

    Reads ``cache/vt_pulses.csv`` for each run, filters to bright droplet-like
    pulses (amp_V ≥ *min_amp_V* and fwhm_us ≥ *min_fwhm_us*), and computes
    the coefficient of variation of gaps between consecutive pulses (gap =
    start[i+1] − end[i] in samples).  High CV indicates irregular spacing.

    Returns
    -------
    pd.DataFrame with columns: ``run_id``, ``loading``, ``n_pulses``,
    ``gap_mean_samples``, ``gap_cv``.
    """
    exp = Path(experiment_dir); rows = []
    for rid in run_ids:
        cache = exp / "runs" / f"run_{rid}" / "cache" / "vt_pulses.csv"
        if not cache.exists(): continue
        v = pd.read_csv(cache)
        v = v[(v["fwhm_us"] >= min_fwhm_us) & (v["amp_V"] >= min_amp_V)].sort_values("start")
        if len(v) < 3: continue
        gaps = v["start"].values[1:] - v["end"].values[:-1]; gaps = gaps[gaps > 0]
        m = rc.loc[rid] if rid in rc.index else {}
        rows.append(dict(
            run_id=rid, loading=str(m.get("group", "")), n_pulses=len(v),
            gap_mean_samples=round(float(np.mean(gaps)), 1) if len(gaps) else np.nan,
            gap_cv=round(float(np.std(gaps) / np.mean(gaps)), 3)
                   if len(gaps) > 1 and np.mean(gaps) > 0 else np.nan,
        ))
    return pd.DataFrame(rows)


def vt_rates(d: pd.DataFrame, experiment_dir, run_ids: list,
             rc: pd.DataFrame) -> pd.DataFrame:
    """VT droplet-like pulse rates for the given runs.

    Parameters
    ----------
    d
        ``collect_populations`` output (not all *run_ids* need to appear).
    run_ids
        Run IDs to process (must have ``cache/vt_pulses.csv`` and
        ``tables/qc_summary.csv``).

    Returns
    -------
    pd.DataFrame with one row per run: ``run_id``, ``loading``,
    ``populations``, ``total_sample_flow_ulh``, ``vt_duration_s``,
    ``droplet_like_pulses``, ``droplet_like_rate_hz``,
    ``bright_droplet_like_rate_hz``, ``vt_baseline_V``.
    """
    exp = Path(experiment_dir); rows = []
    for rid in run_ids:
        qc_path = exp / "runs" / f"run_{rid}" / "tables" / "qc_summary.csv"
        cache   = exp / "runs" / f"run_{rid}" / "cache" / "vt_pulses.csv"
        if not qc_path.exists() or not cache.exists(): continue
        q = pd.read_csv(qc_path).iloc[0]
        v = pd.read_csv(cache)
        bright = v[(v["fwhm_us"] >= 200) & (v["amp_V"] > 1.0)]
        m = rc.loc[rid] if rid in rc.index else {}
        f1, f2 = str(m.get("flow_sample1", "")), str(m.get("flow_sample2", ""))
        flows = [float(x) for x in [f1, f2] if x not in ("", "nan")]
        rows.append(dict(
            run_id=rid, loading=str(m.get("group", "")),
            populations=str(m.get("populations", "")),
            total_sample_flow_ulh=sum(flows) if flows else np.nan,
            vt_duration_s=float(q["vt_duration_s"]),
            droplet_like_pulses=int(q["vt_droplet_like_pulses"]),
            droplet_like_rate_hz=round(float(q["vt_droplet_like_pulses"]) / float(q["vt_duration_s"]), 1),
            bright_droplet_like_rate_hz=round(len(bright) / float(q["vt_duration_s"]), 2),
            vt_baseline_V=float(q["baseline_V"]),
        ))
    return pd.DataFrame(rows)


def mixture_composition(d: pd.DataFrame, mix_run_ids: list,
                        experiment_dir, rc: pd.DataFrame,
                        sig: int = 2,
                        dim_band_prefix: str = "dim",
                        subpop_amp_factor: float = 2.1,
                        subpop_amp_ratio: float = 1.25) -> pd.DataFrame:
    """Composition of two-component mixture runs (dim + bright emulsion).

    For each mixture run, reports:

    * ``dim_fraction_singles`` — gate-based fraction of the lower-concentration
      emulsion (singles only).
    * ``dim_fraction_events`` — fraction in the dim amplitude band
      (singles + doubles + subpop, no reassignment).
    * ``dim_fraction_length_weighted`` — same, weighted by FWHM of the signal
      PMT (a volume proxy), after reassigning dim-origin subpops from the
      bright band.
    * ``dim_subpop_in_bright_band`` — number of events reassigned: amplitude
      ≈ *subpop_amp_factor* × dim single median and closer to that centre
      than to the bright single median.

    Parameters
    ----------
    sig
        Signal PMT; sets ``amp{sig}`` / ``fwhm{sig}`` columns.
    dim_band_prefix
        Prefix of the amplitude band containing the dim emulsion.
    """
    exp = Path(experiment_dir); mix_rows, extra_rows = [], []
    for rid in mix_run_ids:
        f = exp / "runs" / f"run_{rid}" / "tables" / "droplets_clean.csv"
        if not f.exists(): continue
        x = pd.read_csv(f); m = rc.loc[rid] if rid in rc.index else {}
        conc = sorted(float(c) for c in str(m.get("populations", "0,1")).split(","))
        bands = sorted(x["band"].dropna().unique(), key=lambda b: 0 if b.startswith(dim_band_prefix) else 1)
        if len(bands) < 2: continue
        ev = x[x["class"].isin(["single", "double", "subpop"])]
        n_dim_s = int((x["population"] == 0).sum()); n_br_s = int((x["population"] == 1).sum())
        n_dim_e = int((ev["band"] == bands[0]).sum()); n_br_e = int((ev["band"] == bands[1]).sum())
        f1, f2 = str(m.get("flow_sample1", "")), str(m.get("flow_sample2", ""))
        mix_rows.append(dict(
            run_id=rid, loading=str(m.get("group", "")),
            dim_conc=conc[0], bright_conc=conc[1], flows=f"{f1}+{f2}",
            singles_in_gate_dim=n_dim_s, singles_in_gate_bright=n_br_s,
            dim_fraction_singles=round(n_dim_s / max(n_dim_s + n_br_s, 1), 3),
            events_dim_band=n_dim_e, events_bright_band=n_br_e,
            dim_fraction_events=round(n_dim_e / max(n_dim_e + n_br_e, 1), 3),
            ratio_text=f"1 : {n_br_e / n_dim_e:.1f}" if n_dim_e else "1 : –",
        ))
        # subpopulation reassignment
        amp_col, fwhm_col = f"amp{sig}", f"fwhm{sig}"
        ev2 = ev.copy()
        dmed = float(x[x["population"] == 0][amp_col].median()) if (x["population"] == 0).any() else np.nan
        bmed = float(x[x["population"] == 1][amp_col].median()) if (x["population"] == 1).any() else np.nan
        br = ev2[ev2["band"] != bands[0]].copy()
        if dmed == dmed and bmed == bmed and len(br):
            l2 = np.abs(np.log(br[amp_col] / (subpop_amp_factor * dmed)))
            lb = np.abs(np.log(br[amp_col] / bmed))
            cand = br[(br["class"] != "single") & (l2 < lb) & (l2 < np.log(subpop_amp_ratio))]
        else:
            cand = br.iloc[0:0]
        ev2["origin"] = np.where(ev2["band"] == bands[0], "dim", "bright")
        ev2.loc[cand.index, "origin"] = "dim"
        nc = ev2["origin"].value_counts(); fc = ev2.groupby("origin")[fwhm_col].sum()
        extra_rows.append(dict(
            run_id=rid, dim_subpop_in_bright_band=len(cand),
            dim_fraction_events_reassigned=round(nc.get("dim", 0) / max(nc.sum(), 1), 3),
            dim_fraction_length_weighted=round(fc.get("dim", 0.0) / max(fc.sum(), 1e-9), 3),
        ))
    if not mix_rows: return pd.DataFrame()
    return pd.DataFrame(mix_rows).merge(pd.DataFrame(extra_rows), on="run_id")


def pool_composition(d: pd.DataFrame, pool_ids: list) -> pd.DataFrame:
    """Population counts and fractions for pool runs (one row per concentration).

    Returns
    -------
    pd.DataFrame with columns ``concentration``, then per pool run:
    ``{pid}``, ``frac_{pid}``, ``n_per_conc_{pid}``.
    """
    p = d[d["run_id"].isin(pool_ids)]
    pc = p.pivot_table(index="concentration", columns="run_id", values="n",
                       aggfunc="sum").reset_index()
    for pid in pool_ids:
        if pid in pc.columns:
            total = pc[pid].sum()
            pc[f"frac_{pid}"]     = (pc[pid] / total).round(4)
            pc[f"n_per_conc_{pid}"] = (pc[pid] / pc["concentration"]).round(0)
    return pc


def nearest_population_counts(d: pd.DataFrame, pops: pd.DataFrame, sig: int = 2,
                              max_ratio: float = 1.4) -> pd.DataFrame:
    """Composition of one recording counted two ways (backlog item 5).

    *gated*: singles inside the ±15 % population gates (``population >= 0``, as reported).
    *nearest*: ALL singles with amplitude > 0, each assigned to the population centre
    (``amp_median_V`` of ``populations_summary``) nearest in log amplitude; singles farther
    than a factor *max_ratio* from every centre stay unassigned (the assignment is not
    stretched into empty regions). If the two agree, gate losses do not explain
    composition differences.

    Returns one row per concentration: ``concentration, n_gated, n_nearest, frac_gated,
    frac_nearest, diff_pct_points`` (nearest − gated) and the run totals ``n_gated_total,
    n_nearest_total, n_unassigned``.
    """
    col = f"amp{sig}"
    cen = pops[pops["population"] >= 0].set_index("concentration")["amp_median_V"].sort_index()
    s = d[(d["class"] == "single") & (d[col] > 0)]
    dist = np.abs(np.log(s[col].values[:, None] / cen.values[None, :]))
    near = np.array(cen.index)[dist.argmin(1)]
    far = dist.min(1) > np.log(max_ratio)
    gated = s[s["population"] >= 0].groupby("concentration").size()
    nearest = pd.Series(near[~far]).value_counts()
    rows = [dict(concentration=c, n_gated=int(gated.get(c, 0)), n_nearest=int(nearest.get(c, 0)),
                 frac_gated=round(gated.get(c, 0) / gated.sum(), 4),
                 frac_nearest=round(nearest.get(c, 0) / nearest.sum(), 4)) for c in cen.index]
    out = pd.DataFrame(rows)
    out["diff_pct_points"] = ((out["frac_nearest"] - out["frac_gated"]) * 100).round(2)
    out["n_gated_total"] = int(gated.sum()); out["n_nearest_total"] = int(nearest.sum())
    out["n_unassigned"] = int(far.sum()); out["max_ratio"] = max_ratio
    return out


def pool_composition_both(experiment_dir, pool_ids: list, sig: int = 2,
                          max_ratio: float = 1.4) -> pd.DataFrame:
    """``nearest_population_counts`` for each pool run (reads ``droplets_clean.csv`` and
    ``populations_summary.csv``); long table with ``run_id`` first. Pass the result as
    ``pcn`` to ``plot_step6b_checkpoint`` to show both counts in panel (c)."""
    out = []
    for rid in pool_ids:
        t = _run_tables(experiment_dir, rid)
        if not (t / "droplets_clean.csv").exists() or not (t / "populations_summary.csv").exists():
            continue
        r = nearest_population_counts(pd.read_csv(t / "droplets_clean.csv"),
                                      pd.read_csv(t / "populations_summary.csv"), sig, max_ratio)
        out.append(r.assign(run_id=rid)[["run_id"] + list(r.columns)])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def subpop_fractions(d: pd.DataFrame,
                     single_run_ids: list,
                     mix_run_ids: list,
                     experiment_dir,
                     rc: pd.DataFrame,
                     dim_band_prefix: str = "dim") -> pd.DataFrame:
    """Subpopulation fractions for single runs (whole run) and mixture dim bands.

    For single runs: subpop % of all single+double+subpop events.
    For mixture runs: subpop % of events in the dim amplitude band only
    (the bright band is excluded because it mixes both emulsions).
    """
    exp = Path(experiment_dir); rows = []
    for rid in single_run_ids:
        f = exp / "runs" / f"run_{rid}" / "tables" / "droplets_clean.csv"
        if not f.exists(): continue
        x = pd.read_csv(f); ev = x[x["class"].isin(["single", "double", "subpop"])]
        m = rc.loc[rid] if rid in rc.index else {}
        pops_str = str(m.get("populations", ""))
        conc = float(pops_str) if pops_str not in ("", "nan", "none") and "," not in pops_str else np.nan
        rows.append(dict(run_id=rid, loading=str(m.get("group", "")), kind="single",
                         concentration=conc, n_events=len(ev),
                         n_subpop=int((ev["class"] == "subpop").sum()),
                         subpop_frac=round(float((ev["class"] == "subpop").mean()), 4)))
    for rid in mix_run_ids:
        f = exp / "runs" / f"run_{rid}" / "tables" / "droplets_clean.csv"
        if not f.exists(): continue
        x = pd.read_csv(f); m = rc.loc[rid] if rid in rc.index else {}
        pops_str = str(m.get("populations", ""))
        conc_list = [float(c) for c in pops_str.split(",") if c not in ("", "nan")]
        conc = min(conc_list) if conc_list else np.nan
        dim_b = [b for b in x["band"].dropna().unique() if b.startswith(dim_band_prefix)]
        if not dim_b: continue
        ev = x[x["class"].isin(["single", "double", "subpop"]) & (x["band"] == dim_b[0])]
        rows.append(dict(run_id=rid, loading=str(m.get("group", "")),
                         kind=f"mixture ({dim_b[0]} band)",
                         concentration=conc, n_events=len(ev),
                         n_subpop=int((ev["class"] == "subpop").sum()),
                         subpop_frac=round(float((ev["class"] == "subpop").mean()), 4)))
    return pd.DataFrame(rows)


def cv_table(d: pd.DataFrame) -> pd.DataFrame:
    """Add ``cv_above_vt_pct`` (CV in the above-VT-baseline reference) to *d*.

    ``cv_above_vt_pct = cv_pct × median_thr_rel_V / median_base_corr_V``
    (scales the coefficient of variation from threshold-relative to
    baseline-corrected amplitude).
    """
    out = d.copy()
    out["cv_above_vt_pct"] = (out["cv_pct"] * out["median_thr_rel_V"] /
                               out["median_base_corr_V"]).round(2)
    return out


# ---------------------------------------------------------------------------
# Step 6 checkpoint plots
# ---------------------------------------------------------------------------

def _cal_label(pid, row, unit: str, width: int = 34) -> str:
    """Legend label for a calibration line; long pool names are wrapped."""
    fit = (f"{row['k_V_per_conc']:.2f} V/{unit} {row['intercept_V']:+.2f} V, "
           f"max resid {row['max_abs_resid_V']:.2f} V")
    name = str(pid)
    if len(name) <= width:
        return f"{name}: {fit}"
    return "\n".join(textwrap.wrap(name, width)) + f":\n  {fit}"


def plot_step6a_checkpoint(d: pd.DataFrame, vt_check: pd.DataFrame,
                           signal_ratio: pd.DataFrame, cal: pd.DataFrame,
                           flow_eff: pd.DataFrame, ds: pd.DataFrame,
                           status_map: dict, out_png,
                           pool_ref_id: str | None = None,
                           pool_pair: tuple | None = None,
                           load_order: list | None = None,
                           unc_tol: float = 0.03,
                           cmap_name: str = "viridis",
                           signal_pmt: int = 2,
                           single_subset: pd.DataFrame | None = None,
                           single_ref_col: str = "median_base_corr_V",
                           exp_label: str | None = None) -> plt.Figure:
    """Step 6A checkpoint: detection settings, VT check, calibration, flow effect.

    Parameters
    ----------
    d
        ``collect_populations`` output (may include ``baseline_status`` column
        after ``annotate_baseline_status``).
    vt_check
        ``vt_amplitude_check`` output.
    signal_ratio
        ``signal_ratio_to_pool`` output (pool runs excluded).
    cal
        ``pool_calibration`` output.
    flow_eff
        ``flow_effect`` output.
    ds
        ``detection_settings_table`` output.
    status_map
        ``baseline_status_map`` output.
    pool_ref_id
        Run ID of the reference pool (for labels).
    pool_pair
        ``(ref_id, cmp_id)`` – two pool runs of the same emulsion recorded
        with different thresholds (panel b).  If None, panel b is omitted.
    load_order
        Order of loading labels for the x-axis of the ratio panels.
    single_subset
        Optional single-run populations (same subset as passed to
        ``pool_calibration``) drawn as grey diamonds in panel (e), with red
        rings where the baseline is inferred / uncertain.
    single_ref_col
        Amplitude column used for *single_subset* in panel (e).
    exp_label
        Experiment name shown in the figure title.
    """
    flagged = lambda rid: status_map.get(rid, ("measured", ""))[0] != "measured"
    cc = lambda c: _conc_color(c, cmap_name)
    if load_order is None:
        load_order = sorted(d["loading"].dropna().unique())
    unit = d["unit"].iloc[0] if "unit" in d.columns and len(d) else ""

    fig = plt.figure(figsize=(17, 14))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.75, 1, 1])
    _lbl = f"  |  {exp_label}" if exp_label else ""
    fig.suptitle(f"Step 6A – amplitude reference, calibration, flow{_lbl}  |  PMT{signal_pmt}",
                 fontweight="bold", x=0.01, ha="left")

    # (0) detection settings --------------------------------------------------
    a00 = fig.add_subplot(gs[0, :]); xs = np.arange(len(ds))
    a00.scatter(xs, ds["threshold_V"], marker="_", s=500, lw=3, color="k",
                label="threshold = 'noise' setting", zorder=3)
    ok = (ds["baseline_status"] == "measured").values
    a00.scatter(xs[ok], ds.loc[ok, "vt_baseline_V"], marker="s", s=50,
                color="tab:blue", edgecolor="k", label="VT baseline, measured", zorder=3)
    a00.scatter(xs[~ok], ds.loc[~ok, "vt_baseline_V"], marker="s", s=50,
                facecolor="white", edgecolor="tab:blue", zorder=3)
    if (~ok).any():
        _ring(a00, xs[~ok], ds.loc[~ok, "vt_baseline_V"].values)
        a00.scatter([], [], s=120, facecolor="none", edgecolor="red", lw=1.4,
                    label="VT baseline INFERRED or UNCERTAIN")
    for i, r in ds.reset_index(drop=True).iterrows():
        a00.plot([i, i], [r["vt_baseline_V"], r["threshold_V"]], color="grey", lw=1)
        flag_str = "" if r["baseline_status"] == "measured" else f"\n{r['baseline_status'].upper()}"
        vt_lbl = "" if r["vt_from"] == r["run_id"] else f"\n(VT {r['vt_from']})"
        a00.annotate(f"thr {r['threshold_V']:.2f}\nbase {r['vt_baseline_V']:.3f}{vt_lbl}"
                     f"\nΔ {r['thr_minus_base_V']:.3f}{flag_str}",
                     (i, r["threshold_V"]), xytext=(0, 6), textcoords="offset points",
                     ha="center", fontsize=7)
    a00.set_xticks(xs)
    a00.set_xticklabels([f"{r['run_id']}\n{r['loading']} {str(r['time'])[:5]}"
                         for _, r in ds.iterrows()], fontsize=8)
    for i, (_, r) in enumerate(ds.iterrows()):
        if r["baseline_status"] != "measured":
            a00.get_xticklabels()[i].set_color("red")
    ylo = min(float(ds["vt_baseline_V"].min()) - 0.15, 0.5)
    yhi = max(float(ds["threshold_V"].max()) + 0.35, 1.5)
    a00.set_ylim(ylo, yhi); a00.set_ylabel(f"PMT{signal_pmt} [V]"); a00.grid(alpha=.3, axis="y")
    a00.set_title("(0) detection settings: threshold ('noise') and VT baseline; "
                  "Δ = threshold − baseline (added to threshold-relative amplitudes)",
                  loc="left", fontsize=10)
    a00.legend(fontsize=8, loc="upper right", ncol=3)

    ax = np.array([[fig.add_subplot(gs[i, j]) for j in range(3)] for i in (1, 2)])

    # (a) VT amplitude check --------------------------------------------------
    a0 = ax[0, 0]
    if len(vt_check):
        rng = max(float(vt_check["thr_minus_base_V"].max()), float(vt_check["offset_V"].max())) * 1.1
        a0.plot([0, rng], [0, rng], color="grey", ls="--", lw=1, label="1 : 1")
        for _, r in vt_check.iterrows():
            a0.scatter(r["thr_minus_base_V"], r["offset_V"],
                       color=cc(r["concentration"]), s=60, edgecolor="k", zorder=3)
            a0.annotate(r["run_id"], (r["thr_minus_base_V"], r["offset_V"]),
                        xytext=(4, -10), textcoords="offset points", fontsize=8)
            if abs(r["offset_minus_thr_base_V"]) > unc_tol:
                _ring(a0, r["thr_minus_base_V"], r["offset_V"])
        a0.scatter([], [], s=120, facecolor="none", edgecolor="red", lw=1.4,
                   label=f"off by > {unc_tol} V → baseline uncertain")
    a0.set_xlabel("threshold − VT baseline [V]")
    a0.set_ylabel("VT peak above baseline − droplet median [V]")
    a0.set_title("(a) droplet amplitude = VT peak − threshold?", loc="left")
    a0.legend(loc="upper left", fontsize=8); a0.grid(alpha=.3)

    # (b) pool pair comparison ------------------------------------------------
    a1 = ax[0, 1]
    if pool_pair is not None:
        pid_x, pid_y = pool_pair
        pa = d[d["run_id"] == pid_y].set_index("concentration")
        pb = d[d["run_id"] == pid_x].set_index("concentration")
        rng = max(float(pb["median_thr_rel_V"].max()), float(pa["median_thr_rel_V"].max())) * 1.1
        a1.plot([0, rng], [0, rng], color="grey", ls="--", lw=1, label="1 : 1")
        thr_x = float(ds[ds["run_id"] == pid_x]["threshold_V"].iloc[0]) if (ds["run_id"] == pid_x).any() else np.nan
        thr_y = float(ds[ds["run_id"] == pid_y]["threshold_V"].iloc[0]) if (ds["run_id"] == pid_y).any() else np.nan
        if thr_x == thr_x and thr_y == thr_y:
            # same droplet peak → amplitude above a lower threshold is larger
            off = thr_x - thr_y
            a1.plot([0, rng], [off, rng + off], color="grey", ls=":", lw=1,
                    label=f"expected ({off:+.2f} V, thr {thr_y:g} vs {thr_x:g})")
        common = pa.index.intersection(pb.index)
        a1.scatter(pb.loc[common, "median_thr_rel_V"], pa.loc[common, "median_thr_rel_V"],
                   c=[cc(c) for c in common], s=60, edgecolor="k", zorder=3)
        try:
            kp, bp_ = np.polyfit(pb.loc[common, "median_thr_rel_V"].values,
                                  pa.loc[common, "median_thr_rel_V"].values, 1)
            xx = np.array([0.0, rng])
            a1.plot(xx, kp * xx + bp_, color="k", lw=1,
                    label=f"fit: {pid_y} = {kp:.3f}·{pid_x} + {bp_:.3f} V")
        except Exception:
            pass
        a1.set_xlabel(f"{pid_x} median, threshold-relative [V]")
        a1.set_ylabel(f"{pid_y} median, threshold-relative [V]")
        a1.set_title(f"(b) same pool: {pid_x} vs {pid_y}", loc="left")
        a1.legend(loc="upper left", fontsize=8)
    else:
        a1.set_axis_off()
        a1.text(0.5, 0.5, "no pool pair specified", ha="center", va="center",
                transform=a1.transAxes, color="0.5")
    a1.grid(alpha=.3)

    # (c)/(d) signal ratio to pool --------------------------------------------
    if len(signal_ratio):
        try:
            xpos = {rid: i for i, rid in enumerate(
                sorted(signal_ratio["run_id"].unique(),
                       key=lambda r: (load_order.index(signal_ratio.loc[signal_ratio["run_id"] == r,
                                                                        "loading"].iloc[0])
                                       if signal_ratio.loc[signal_ratio["run_id"] == r,
                                                           "loading"].iloc[0] in load_order else 99, r)))}
        except Exception:
            xpos = {rid: i for i, rid in enumerate(sorted(signal_ratio["run_id"].unique()))}
        spread = signal_ratio.groupby("loading").agg(
            sd_thr_rel=("ratio_thr_rel", "std"),
            sd_base_corr=("ratio_base_corr", "std")).round(3)
        for axx, col, ttl, agreed in [
            (ax[0, 2], "ratio_thr_rel",   "(c) threshold-relative", True),
            (ax[1, 0], "ratio_base_corr", "(d) baseline-corrected (+ thr − VT baseline)", False)]:
            for _, r in signal_ratio.iterrows():
                mk = {"single": "o", "mixture": "s", "pool": "^"}.get(r.get("kind", ""), "o")
                axx.scatter(xpos[r["run_id"]], r[col], color=cc(r["concentration"]),
                            marker=mk, s=60, edgecolor="k", zorder=3)
                if not agreed and flagged(r["run_id"]):
                    _ring(axx, xpos[r["run_id"]], r[col])
            for iL, L in enumerate(sorted(signal_ratio["loading"].unique(),
                                          key=lambda v: load_order.index(v) if v in load_order else 99)):
                ids = [xpos[x] for x in signal_ratio[signal_ratio["loading"] == L]["run_id"].unique()]
                if not ids: continue
                if iL % 2 == 0:
                    axx.axvspan(min(ids) - 0.5, max(ids) + 0.5, color="0.5", alpha=0.08, lw=0, zorder=0)
                sd_col = "sd_thr_rel" if col == "ratio_thr_rel" else "sd_base_corr"
                sd_val = float(spread.loc[L, sd_col]) if L in spread.index else np.nan
                sd_txt = f"\nSD {sd_val:.3f}" if sd_val == sd_val else ""
                axx.text(np.mean(ids), 1.30, f"loading {L}{sd_txt}", ha="center", fontsize=8)
            axx.set_xticks(list(xpos.values()))
            axx.set_xticklabels(list(xpos.keys()), fontsize=8)
            if not agreed:
                for lab in axx.get_xticklabels():
                    if flagged(lab.get_text()): lab.set_color("red")
                axx.scatter([], [], s=120, facecolor="none", edgecolor="red", lw=1.4,
                            label="baseline inferred / uncertain")
                axx.legend(fontsize=8, loc="lower left")
            axx.set_ylim(0.6, 1.4); axx.axhline(1, color="grey", lw=1, ls="--")
            axx.set_ylabel(f"median / pool {pool_ref_id or 'ref'} (same concentration)")
            note = ("\nAGREED reference" if agreed
                    else "\nfor comparison only – not the agreed reference")
            axx.set_title(f"{ttl}: signal ratio to pool{note}", loc="left", fontsize=10)
            axx.grid(alpha=.3, axis="y")
        # concentration legend on panel (c)
        for c in sorted(signal_ratio["concentration"].unique()):
            ax[0, 2].scatter([], [], color=cc(c), edgecolor="k", s=40, label=f"{c:g} {unit}")
        ax[0, 2].scatter([], [], color="w", edgecolor="k", marker="s", label="mixture")
        ax[0, 2].legend(fontsize=7, ncol=2, loc="lower left")

    # (e) pool calibration ----------------------------------------------------
    a4 = ax[1, 1]
    if len(cal) and len(d):
        prim_cal = cal[cal["primary"] == True] if "primary" in cal.columns else cal
        if single_subset is not None and len(single_subset):
            for _, r in single_subset.iterrows():
                a4.scatter(r["concentration"], r[single_ref_col], marker="D", s=40,
                           color="0.75", edgecolor="0.4", zorder=2)
                if flagged(r["run_id"]):
                    _ring(a4, r["concentration"], r[single_ref_col])
            a4.scatter([], [], marker="D", s=40, color="0.75", edgecolor="0.4",
                       label="single runs (above VT baseline)")
            if any(flagged(r) for r in single_subset["run_id"]):
                a4.scatter([], [], s=120, facecolor="none", edgecolor="red", lw=1.4,
                           label="baseline inferred / uncertain")
        _ls = iter(["-", ":", "--", "-."])
        for _, row in prim_cal.iterrows():
            pid = row["pool"]
            pd_sub = d[d["run_id"] == pid] if pid in d["run_id"].values else pd.DataFrame()
            if len(pd_sub):
                for c, v_ in pd_sub.set_index("concentration")["median_thr_rel_V"].items():
                    mk_ = "o" if (pool_pair is None or pid == pool_pair[0]) else "^"
                    a4.scatter(c, v_, color=cc(c), edgecolor="k", marker=mk_, s=60, zorder=3)
            xx = np.array([0.0, float(d["concentration"].max()) * 1.05])
            is_pool = pid in d["run_id"].values
            a4.plot(xx, row["k_V_per_conc"] * xx + row["intercept_V"],
                    color="k" if is_pool else "0.5", ls=next(_ls, "-"), lw=1,
                    label=_cal_label(pid, row, unit))
        a4.set_xlabel(f"concentration [{unit}]"); a4.set_ylabel("median amplitude [V]")
        a4.set_title("(e) calibration: pools threshold-rel." +
                     ("; single runs above VT" if single_subset is not None and len(single_subset) else ""),
                     loc="left", fontsize=10)
        a4.legend(fontsize=7, loc="upper left"); a4.grid(alpha=.3)

    # (f) flow effect ---------------------------------------------------------
    a5 = ax[1, 2]
    if len(flow_eff) and {"flow_ref", "flow_cmp"} <= set(flow_eff.columns):
        flow_eff = flow_eff[flow_eff["flow_ref"] != flow_eff["flow_cmp"]].reset_index(drop=True)
    if len(flow_eff):
        for i, (_, r) in enumerate(flow_eff.iterrows()):
            prim_col = "change_base_corr_pct" if r["reference"] == "above VT baseline" \
                       else "change_thr_rel_pct"
            sec_col  = "change_thr_rel_pct" if prim_col == "change_base_corr_pct" \
                       else "change_base_corr_pct"
            a5.scatter(i, r[sec_col],  color="lightgrey", edgecolor="grey", s=35, zorder=2)
            a5.scatter(i, r[prim_col], color=cc(r["concentration"]), edgecolor="k", s=60, zorder=3)
            if r["reference"] == "above VT baseline":
                if flagged(r["run_ref"]) or flagged(r["run_cmp"]):
                    _ring(a5, i, r[prim_col])
        a5.scatter([], [], color="k", label="agreed reference")
        a5.scatter([], [], color="lightgrey", edgecolor="grey", label="other reference")
        a5.scatter([], [], s=120, facecolor="none", edgecolor="red", lw=1.4,
                   label="baseline inferred / uncertain")
        a5.set_xticks(range(len(flow_eff)))
        a5.set_xticklabels([f"{r['loading']} {r['concentration']:g}\n{r['run_ref']}→{r['run_cmp']}"
                             for _, r in flow_eff.iterrows()], fontsize=6.5)
        for lab, (_, r) in zip(a5.get_xticklabels(), flow_eff.iterrows()):
            if r["reference"] == "above VT baseline" and (flagged(r["run_ref"]) or flagged(r["run_cmp"])):
                lab.set_color("red")
        vals = flow_eff[["change_thr_rel_pct", "change_base_corr_pct"]]
        a5.set_ylim(min(-5, float(vals.min().min()) - 1), max(13, float(vals.max().max()) + 1))
        a5.axhline(0, color="grey", ls="--", lw=1); a5.set_ylabel("change of median [%]")
        a5.set_title("(f) flow effect (same loading, flow increase)",
                     loc="left", fontsize=10)
        a5.legend(fontsize=7, loc="upper right"); a5.grid(alpha=.3, axis="y")

    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out_png, dpi=110)
    return fig


def plot_step6b_checkpoint(d: pd.DataFrame, ds: pd.DataFrame,
                           rates: pd.DataFrame, mix: pd.DataFrame,
                           pc: pd.DataFrame, sp: pd.DataFrame,
                           cv: pd.DataFrame, status_map: dict, out_png,
                           pool_ids: list | None = None,
                           empty_run_id: str | None = None,
                           signal_pmt: int = 2,
                           cmap_name: str = "viridis",
                           lc: dict | None = None,
                           exp_label: str | None = None,
                           pcn: pd.DataFrame | None = None) -> plt.Figure:
    """Step 6B checkpoint: counts, composition, subpopulations, CV.

    Parameters
    ----------
    d
        ``collect_populations`` output.
    ds
        ``detection_settings_table`` output.
    rates
        ``vt_rates`` output.
    mix
        ``mixture_composition`` output.
    pc
        ``pool_composition`` output.
    sp
        ``subpop_fractions`` output.
    cv
        ``cv_table`` output.
    pool_ids
        Run IDs of pool runs (for panel (c) labels and pool composition panel).
    empty_run_id
        Run ID of an empty-droplet / background control for the VT rate panel.
    lc
        Loading → colour dict.  Defaults to ``_DEFAULT_LC``.
    exp_label
        Experiment name shown in the figure title.
    pcn
        Optional ``pool_composition_both`` output: panel (c) then also marks, on each bar,
        the fraction counted from all singles assigned to the nearest population (black tick).
    """
    flagged = lambda rid: status_map.get(rid, ("measured", ""))[0] != "measured"
    cc = lambda c: _conc_color(c, cmap_name)
    LC = lc or _DEFAULT_LC
    unit = d["unit"].iloc[0] if "unit" in d.columns and len(d) else ""

    fig = plt.figure(figsize=(17, 13))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.55, 1, 1])
    _lbl = f"  |  {exp_label}" if exp_label else ""
    fig.suptitle(f"Step 6B – counts, composition, subpopulations, CV{_lbl}  |  PMT{signal_pmt}",
                 fontweight="bold", x=0.01, ha="left")

    # (0) detection settings --------------------------------------------------
    a0 = fig.add_subplot(gs[0, :]); xs = np.arange(len(ds))
    a0.scatter(xs, ds["threshold_V"], marker="_", s=500, lw=3, color="k", label="threshold")
    ok = (ds["baseline_status"] == "measured").values
    a0.scatter(xs[ok], ds.loc[ok, "vt_baseline_V"], marker="s", s=45,
               color="tab:blue", edgecolor="k", label="VT baseline, measured")
    a0.scatter(xs[~ok], ds.loc[~ok, "vt_baseline_V"], marker="s", s=45,
               facecolor="w", edgecolor="tab:blue")
    if (~ok).any():
        _ring(a0, xs[~ok], ds.loc[~ok, "vt_baseline_V"].values, s=150)
        a0.scatter([], [], s=120, facecolor="none", edgecolor="red", lw=1.4,
                   label="VT baseline INFERRED / UNCERTAIN")
    for i, r in ds.reset_index(drop=True).iterrows():
        a0.plot([i, i], [r["vt_baseline_V"], r["threshold_V"]], color="grey", lw=1)
        a0.annotate(f"{r['threshold_V']:.2f} / {r['vt_baseline_V']:.3f}",
                    (i, r["threshold_V"]), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=7)
    a0.set_xticks(xs); a0.set_xticklabels(ds["run_id"], fontsize=8)
    for i, (_, r) in enumerate(ds.iterrows()):
        if r["baseline_status"] != "measured":
            a0.get_xticklabels()[i].set_color("red")
    ylo = min(float(ds["vt_baseline_V"].min()) - 0.1, 0.5)
    yhi = max(float(ds["threshold_V"].max()) + 0.2, 1.5)
    a0.set_ylim(ylo, yhi); a0.set_ylabel(f"PMT{signal_pmt} [V]")
    a0.grid(alpha=.3, axis="y"); a0.legend(fontsize=8, ncol=3, loc="upper right")
    a0.set_title("(0) detection settings: threshold / VT baseline [V]", loc="left", fontsize=10)

    ax = np.array([[fig.add_subplot(gs[i, j]) for j in range(3)] for i in (1, 2)])

    # (a) VT droplet rates (single runs) --------------------------------------
    a = ax[0, 0]
    if len(rates):
        s_rates = rates[~rates["populations"].str.contains(",", na=False)]
        if len(s_rates):
            ref_flow = float(s_rates["total_sample_flow_ulh"].mode().iloc[0])
            s30 = s_rates[s_rates["total_sample_flow_ulh"] == ref_flow]
            for _, r in s30.iterrows():
                try:
                    c = float(r["populations"])
                    a.scatter(c, r["droplet_like_rate_hz"],
                              color=cc(c), edgecolor="k", s=60, zorder=3)
                    a.annotate(r["run_id"], (c, r["droplet_like_rate_hz"]),
                                xytext=(4, 3), textcoords="offset points", fontsize=8)
                except (ValueError, TypeError):
                    pass
            if empty_run_id is not None:
                bg = rates[rates["run_id"] == empty_run_id]
                if len(bg):
                    a.axhline(float(bg.iloc[0]["bright_droplet_like_rate_hz"]), color="grey", ls=":",
                              label=f"run {empty_run_id} (empty): "
                                    f"{bg.iloc[0]['bright_droplet_like_rate_hz']:.1f} /s bright")
            a.set_xlabel(f"concentration [{unit}]")
            a.set_ylabel("droplet-like VT pulses [1/s]")
            a.set_title(f"(a) VT droplet rate (single runs, {ref_flow:.0f} µL/h)",
                        loc="left", fontsize=10)
            a.legend(fontsize=8, loc="lower left"); a.grid(alpha=.3)

    # (b) mixture composition -------------------------------------------------
    a = ax[0, 1]
    if len(mix):
        xm = np.arange(len(mix)); bw = 0.26
        a.bar(xm - bw, mix["dim_fraction_singles"], bw, color="tab:blue", edgecolor="k",
              label="singles in gate")
        a.bar(xm,      mix["dim_fraction_events_reassigned"], bw, color="lightgrey",
              edgecolor="grey", label="all events incl. subpop (reassigned)")
        a.bar(xm + bw, mix["dim_fraction_length_weighted"], bw, color="white", edgecolor="k",
              hatch="//", label="same, weighted by FWHM ≈ volume")
        a.axhline(0.5, color="k", ls="--", lw=1, label="1 : 1 (equal flows)")
        for i, r in mix.iterrows():
            top = max(r["dim_fraction_events_reassigned"],
                      r["dim_fraction_singles"],
                      r["dim_fraction_length_weighted"])
            a.text(i, top + 0.02, f"{r['dim_fraction_length_weighted']:.2f}",
                   ha="center", fontsize=8)
        a.set_xticks(xm)
        a.set_xticklabels([f"{r['run_id']} ({r['loading']})\n"
                            f"{r['dim_conc']:g} + {r['bright_conc']:g}\n{r['flows']} µL/h"
                            for _, r in mix.iterrows()], fontsize=8)
        a.set_ylim(0, 0.85); a.set_ylabel("share of lower-concentration emulsion")
        a.grid(alpha=.3, axis="y"); a.legend(fontsize=7, loc="upper right")
        a.set_title("(b) mixtures: share of the lower-concentration emulsion",
                    loc="left", fontsize=10)

    # (c) pool composition ----------------------------------------------------
    a = ax[0, 2]
    if len(pc) and pool_ids:
        w = float((pc["concentration"].iloc[1] - pc["concentration"].iloc[0])) * 0.3 \
            if len(pc) > 1 else 0.03
        for i, pid in enumerate(pool_ids):
            if f"frac_{pid}" in pc.columns:
                offset = (i - len(pool_ids) / 2 + 0.5) * w
                a.bar(pc["concentration"] + offset, pc[f"frac_{pid}"], w,
                      color=[cc(c) for c in pc["concentration"]], edgecolor="k",
                      alpha=0.7 if i > 0 else 1.0, label=pid)
                if pcn is not None and len(pcn):
                    q = pcn[pcn["run_id"] == pid]
                    if len(q):
                        a.scatter(q["concentration"] + offset, q["frac_nearest"], marker="_",
                                  s=150, lw=2.5, color="k", zorder=4)
                        a.text(0.99, 0.97 - 0.06 * i,
                               f"{pid}: {int(q['n_unassigned'].iloc[0])} singles > "
                               f"{(float(q['max_ratio'].iloc[0]) - 1) * 100:.0f} % from any centre not assigned",
                               transform=a.transAxes, ha="right", va="top", fontsize=7)
        if pcn is not None and len(pcn):
            a.scatter([], [], marker="_", s=150, lw=2.5, color="k",
                      label="all singles, nearest population")
        a.axhline(1 / len(pc), color="k", ls="--", lw=1, label="equal share")
        a.set_xlabel(f"concentration [{unit}]")
        a.set_ylabel("fraction of singles" if pcn is not None and len(pcn) else "fraction of gated singles")
        a.grid(alpha=.3, axis="y"); a.legend(fontsize=8, loc="upper left")
        a.set_title("(c) pool composition: bars = gated singles (threshold-relative gates)"
                    + ("\n— = all singles assigned to the nearest population" if pcn is not None and len(pcn) else ""),
                    loc="left", fontsize=10)

    # (d) subpop fraction vs concentration ------------------------------------
    a = ax[1, 0]
    if len(sp):
        for _, r in sp.iterrows():
            mk = "o" if r["kind"] == "single" else "s"
            fc = LC.get(r["loading"], "grey") if r["kind"] == "single" else "white"
            a.scatter(r["concentration"], 100 * r["subpop_frac"],
                      marker=mk, s=60, facecolor=fc,
                      edgecolor=LC.get(r["loading"], "grey"), lw=1.5, zorder=3)
            a.annotate(r["run_id"], (r["concentration"], 100 * r["subpop_frac"]),
                       xytext=(4, 3), textcoords="offset points", fontsize=7)
        for L in sorted(sp["loading"].unique()):
            a.scatter([], [], color=LC.get(L, "grey"), label=f"loading {L}")
        a.scatter([], [], marker="s", facecolor="w", edgecolor="k", label="mixture, dim band")
        a.set_xlabel(f"concentration [{unit}]")
        a.set_ylabel("subpop events [% of single+double+subpop]")
        a.set_title("(d) subpopulations (unknown origin) vs concentration",
                    loc="left", fontsize=10)
        a.legend(fontsize=8); a.grid(alpha=.3)

    # (e) CV ------------------------------------------------------------------
    a = ax[1, 1]
    if len(cv):
        for _, r in cv.iterrows():
            mk = {"single": "o", "mixture": "s", "pool": "^"}.get(r.get("kind", ""), "o")
            a.scatter(r["concentration"], r["cv_pct"], marker=mk,
                      color=cc(r["concentration"]), edgecolor="k", s=50, zorder=3)
            if r.get("kind") == "single" and "cv_above_vt_pct" in cv.columns:
                a.scatter(r["concentration"], r["cv_above_vt_pct"],
                          marker="o", facecolor="none", edgecolor="grey", s=40, zorder=2)
                if flagged(r["run_id"]): _ring(a, r["concentration"], r["cv_above_vt_pct"])
        for mk_, lab in [("o", "single – thr-rel"), ("s", "mixture – thr-rel"),
                         ("^", "pool – thr-rel")]:
            a.scatter([], [], marker=mk_, color="grey", edgecolor="k", label=lab)
        a.scatter([], [], marker="o", facecolor="none", edgecolor="grey",
                  label="single – above VT baseline")
        a.scatter([], [], s=120, facecolor="none", edgecolor="red", lw=1.4,
                  label="baseline inferred / uncertain")
        a.set_xlabel(f"concentration [{unit}]"); a.set_ylabel("CV of amplitude [%]")
        a.set_title("(e) population CV vs concentration", loc="left", fontsize=10)
        a.legend(fontsize=7, loc="upper right"); a.grid(alpha=.3)

    # (f) pool counts proportional to concentration? --------------------------
    a = ax[1, 2]
    if len(pc) and pool_ids:
        for pid in pool_ids:
            if f"n_per_conc_{pid}" in pc.columns:
                npc = pc[f"n_per_conc_{pid}"]
                norm = npc / npc.median()
                a.plot(pc["concentration"], norm, "o-", label=f"{pid}: n/conc (norm.)")
        a.axhline(1, color="grey", lw=1, ls="--"); a.set_ylim(0, 1.7)
        a.set_xlabel(f"concentration [{unit}]")
        a.set_ylabel("count / concentration (normalised)")
        a.set_title("(f) pool: are counts ∝ concentration?", loc="left", fontsize=10)
        a.legend(fontsize=8, loc="lower right"); a.grid(alpha=.3)

    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out_png, dpi=110)
    return fig


# ---------------------------------------------------------------------------
# Summary figure functions
# ---------------------------------------------------------------------------

def fig0_goals(experiment_dir, pool_ids: list, ds: pd.DataFrame, out_png,
               sig: int = 2, cmap_name: str = "viridis") -> None:
    """Fig 0: calibration curve and population separation (pool data)."""
    from math import erf, sqrt
    exp = Path(experiment_dir); cc = lambda c: _conc_color(c, cmap_name)
    amp_col = f"amp{sig}"; ds_idx = ds.set_index("run_id")
    stats, seps = {}, {}
    for pid in pool_ids:
        x = pd.read_csv(exp / "runs" / f"run_{pid}" / "tables" / "droplets_clean.csv")
        g = x[x["population"] >= 0]
        st = g.groupby("concentration")[amp_col].agg(["median", "count"]).copy()
        st["rsd"] = g.groupby("concentration")[amp_col].apply(
            lambda a: 1.4826 * np.median(np.abs(a - a.median())))
        k_, b_ = np.polyfit(st.index.values, st["median"].values, 1)
        st["sigma_c"] = st["rsd"] / k_; st.attrs.update(k=k_, b=b_)
        stats[pid] = (st, g)
        rows = []
        for i in range(len(st) - 1):
            m1, m2 = st["median"].iloc[i], st["median"].iloc[i + 1]
            s1, s2 = st["rsd"].iloc[i], st["rsd"].iloc[i + 1]
            z = (m2 - m1) / max(s1 + s2, 1e-9)
            rows.append(dict(pair=f"{st.index[i]:g}–{st.index[i + 1]:g}",
                              c1=st.index[i], c2=st.index[i + 1],
                              dmed_V=round(m2 - m1, 3),
                              misclass_pct=round(100 * 0.5 * (1 - erf(z / sqrt(2))), 3)))
        seps[pid] = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9))
    unit = ""
    a = ax[0]
    for pid in pool_ids:
        st, g = stats[pid]; mk_ = "o" if pid == pool_ids[0] else "^"
        if pid == pool_ids[0]:
            w_v = max(st.index) * 0.08
            parts = a.violinplot([g[g["concentration"] == c][amp_col].values for c in st.index],
                                  positions=st.index.values, widths=w_v, showextrema=False)
            for pc_, c in zip(parts["bodies"], st.index):
                pc_.set_facecolor(cc(c)); pc_.set_edgecolor("k"); pc_.set_alpha(0.8)
        xx = np.array([0.0, float(st.index.max()) * 1.05])
        k_, b_ = st.attrs["k"], st.attrs["b"]
        ls = "-" if pid == pool_ids[0] else ":"
        base_str = ""
        if pid in ds_idx.index:
            r_ = ds_idx.loc[pid]
            base_str = (f" (thr {r_['threshold_V']:.2f} / base {r_['vt_baseline_V']:.3f} V,"
                        f" {r_['baseline_status']})")
        a.plot(xx, k_ * xx + b_, color="k", ls=ls, lw=1.2,
               label=f"{pid}: A = {k_:.2f}·c {b_:+.2f} V{base_str}")
        a.scatter(st.index, st["median"], marker=mk_, color="w", edgecolor="k", s=25, zorder=4)
    a.set_xlabel(f"concentration [{unit}]"); a.set_ylabel("amplitude, threshold-relative [V]")
    a.legend(fontsize=7, loc="upper left"); a.grid(alpha=.3)
    a.set_title("(a) Goal 1 – calibration curve (pool; violins = first pool singles)",
                loc="left", fontsize=9)
    b_ = ax[1]; w = 0.38
    for i, (pid, col_) in enumerate(zip(pool_ids, ["tab:blue", "lightgrey"])):
        if pid in seps and len(seps[pid]):
            xp = np.arange(len(seps[pid])); offset = (i - 0.5) * w
            b_.bar(xp + offset, seps[pid]["misclass_pct"].clip(lower=1e-4), w,
                   color=col_, edgecolor="k", label=pid)
            for j, r_ in seps[pid].iterrows():
                if r_["misclass_pct"] < 1e-4:
                    b_.text(j + offset, 1.5e-4, "< 0.0001 %", ha="center", fontsize=7, rotation=90)
    if pool_ids and pool_ids[0] in seps and len(seps[pool_ids[0]]):
        xp = np.arange(len(seps[pool_ids[0]]))
        b_.set_xticks(xp); b_.set_xticklabels(seps[pool_ids[0]]["pair"], fontsize=8)
    b_.set_yscale("log"); b_.set_ylim(1e-4, 10)
    b_.axhline(1, color="grey", ls="--", lw=1, label="1 %")
    b_.set_xlabel("neighbouring concentrations"); b_.set_ylabel("single droplets misassigned [%]")
    b_.legend(fontsize=8); b_.grid(alpha=.3, axis="y")
    b_.set_title("(b) Goal 2 – are neighbouring concentrations resolved?", loc="left", fontsize=9)
    c_ = ax[2]
    for pid, mk_, col_ in zip(pool_ids, ["o-", "^:"], ["tab:blue", "grey"]):
        if pid in stats:
            st = stats[pid][0]
            c_.plot(st.index, 1000 * st["sigma_c"], mk_, color=col_, label=pid)
    c_.set_xlabel(f"concentration [{unit}]")
    c_.set_ylabel("concentration uncertainty [µg/mL or equiv.]")
    c_.legend(fontsize=7, loc="upper left"); c_.grid(alpha=.3)
    c_.set_title("(c) Goal 2 – resolution: single droplet vs systematic limits",
                 loc="left", fontsize=9)
    fig.suptitle("Fig. 0 – Goals: calibration curve and sensitivity to concentration changes",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=120); plt.close(fig)


def fig1_design(rc: pd.DataFrame, out_png,
                lc: dict | None = None, cmap_name: str = "viridis") -> None:
    """Fig 1: experiment timeline (samples, flows and loadings over the day)."""
    LC = lc or _DEFAULT_LC; cc = lambda c: _conc_color(c, cmap_name)
    def _tmin(t): return int(str(t)[:2]) * 60 + int(str(t)[3:5])
    fig, ax = plt.subplots(figsize=(13, 4.2))
    for _, r in rc.iterrows():
        t = _tmin(r["time_saved"]); L = r["group"]
        pops_str = str(r.get("populations", ""))
        concs = [] if pops_str.lower() in ("none", "", "nan") else \
                [float(c) for c in pops_str.split(",")]
        f1, f2 = str(r.get("flow_sample1", "")), str(r.get("flow_sample2", ""))
        flows = [float(x) for x in [f1, f2] if x not in ("", "nan")]
        fl = sum(flows) if flows and concs else 0
        if not concs:
            ax.scatter(t, 0.02, marker="x", color="grey", s=60, zorder=3)
        for c in concs:
            ax.scatter(t, c, color=cc(c), edgecolor="k", s=40 + fl * 1.2, zorder=3)
        off = {"01a": -7, "01b": 7, "02a": -7, "02b": 7}.get(str(r.get("run_id", "")), 0)
        top = max(concs) if concs else 0.02
        ax.annotate(str(r.get("run_id", "")), (t, top),
                    xytext=(off, 9), textcoords="offset points", ha="center", fontsize=8)
    for L, g in rc.groupby("group"):
        ts = [_tmin(t) for t in g["time_saved"]]
        ax.axvspan(min(ts) - 2, max(ts) + 2, color=LC.get(L, "grey"), alpha=0.08)
        ax.text(np.mean(ts), float(rc["populations"].apply(
                    lambda p: max([float(c) for c in str(p).split(",")]
                                   if str(p) not in ("none", "", "nan") else [0])
                ).max()) * 1.15,
               f"loading {L}", ha="center", fontsize=9, color=LC.get(L, "grey"))
    for s_, lab in [(30, "30 µL/h total"), (120, "120 µL/h total")]:
        ax.scatter([], [], s=40 + s_ * 1.2, color="lightgrey", edgecolor="k", label=lab)
    ax.set_ylim(-0.05); ax.set_xlabel("clock time"); ax.set_ylabel("concentration")
    ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=.3)
    ax.set_title("Fig. 1 – Experiment design: samples, flows and loadings (marker size = total sample flow)",
                 loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out_png, dpi=120); plt.close(fig)


REFERENCE_ROLES = ["laser_off", "no_droplets", "laser_off_droplets"]   # per-session reference traces (3rd since 0.4.0.dev16)
REFERENCE_LABELS = {"laser_off": "laser off", "no_droplets": "flow, no droplets", "laser_off_droplets": "laser off, droplets"}

_TIMING_SKIP = {"runs.csv", "experiment.yaml", "notes.md", "readme.md", "desktop.ini", "thumbs.db"}


def _name_num(tok: str) -> float:
    """Number as written in a file name: '1.2' → 1.2, '01' / '085' → 0.1 / 0.85 (leading zero =
    decimal point, lab convention), '1' / '30' → 1 / 30."""
    tok = tok.strip()
    if "." in tok:
        return float(tok)
    return float("0." + tok[1:]) if len(tok) > 1 and tok[0] == "0" else float(tok)


def parse_file_name(name: str) -> dict:
    """What a LabVIEW file name says (since 0.4.0): ``name_kind`` (vt / droplets / other),
    ``name_run`` ('01'), ``name_conc`` (tuple, from every '…mgml' in the name), ``name_flow`` (tuple of sample flows,
    '…ulh', else 'droplets30' / 'droplets15+15'), ``name_oil_flow`` (tuple, 'oil600'; flows in µL/h),
    ``name_threshold`` ('noise…'), ``name_second`` (VT name ending in ' 2'), ``name_extra``
    (remaining words, e.g. 'pool', 'CLOGGED CHANNEL', 'flow with no droplets')."""
    s = str(name)
    kind = "vt" if re.match(r"(?i)^vt\b", s) else "droplets" if re.match(r"(?i)^droplets\b", s) else "other"
    out = dict(name_kind=kind, name_run="", name_conc=(), name_flow=(), name_oil_flow=(), name_threshold=np.nan, name_second=False, name_extra="")
    if kind == "other":
        return out
    rest = re.sub(r"(?i)^(vt|droplets)\s*", "", s)
    m = re.match(r"(\d+)\b\s*", rest)
    if m:
        out["name_run"] = m.group(1); rest = rest[m.end():]
    if kind == "vt" and re.search(r"\s2$", rest):
        out["name_second"] = True; rest = rest[:-2]
    conc = []                                         # every concentration in the name (0.4.0.dev16: 'PET 05mgml PET0 mgml' -> 0.5, 0)
    for m in list(re.finditer(r"([\d.]+(?:\s*\+\s*[\d.]+)*)\s*mg\s*/?\s*ml", rest, re.I)):
        try:
            conc += [_name_num(x) for x in m.group(1).split("+")]
        except ValueError:
            pass
        rest = rest.replace(m.group(0), " ", 1)
    out["name_conc"] = tuple(conc)
    m = re.search(r"(\d+(?:\s*\+\s*\d+)*)\s*u\s*l\s*/?\s*h", rest, re.I)
    if not m:                                         # 0.4.0.dev16: 'droplets30' / 'droplets15+15' / 'droplets 30' = sample flow(s), µL/h
        m = re.search(r"\bdroplets\s*(\d+(?:\s*\+\s*\d+)*)\b", rest, re.I)
    if m:
        out["name_flow"] = tuple(float(x) for x in m.group(1).split("+")); rest = rest.replace(m.group(0), " ")
    m = re.search(r"\boil\s*(\d+)\b", rest, re.I)     # 'oil600' = oil flow, µL/h (0.4.0.dev16)
    if m:
        out["name_oil_flow"] = (float(m.group(1)),); rest = rest.replace(m.group(0), " ")
    m = re.search(r"noise\s*([\d.]+)", rest, re.I)
    if m:
        try:
            out["name_threshold"] = _name_num(m.group(1))
        except ValueError:
            pass
        rest = rest.replace(m.group(0), " ")
    out["name_extra"] = " ".join(rest.split())
    return out


def _fmt_nums(v) -> str:
    return "+".join(f"{x:g}" for x in v) if v else ""


def file_timing_table(experiment_dir=None, sig: int = 2, data_dir=None, raw_dir=None, data_root=None,
                      read_traces: bool = True, clog_baseline_factor: float | None = None) -> pd.DataFrame:
    """Every raw file of a session at its save time (backlog item 6; intake timing check since 0.4.0).

    Works from the raw files alone; ``runs.csv`` is used when it exists. Give either
    *experiment_dir* (an analysis folder with run configs) or *data_dir* (+ *raw_dir* when the
    raw files sit in a subfolder). One row per file:
    ``saved`` (file modification time), ``size_MB``, ``role`` (vt / droplets / vt_after /
    laser_off / no_droplets / laser_off_droplets / other), ``run_id``, ``concentrations`` + ``conc_source``, ``gain_V``,
    the parsed file name (``parse_file_name``), ``in_runs_csv`` and ``exists`` (a runs.csv entry
    whose file is missing keeps a row with ``exists`` False). Droplets files: ``threshold_V`` +
    ``threshold_source`` (runs.csv 'metadata'; an assumed value from the run's config 'assumed';
    without runs.csv the file name, 'file name'; else 'unknown'), ``run_vt_file`` /
    ``run_vt_after_file`` and ``vt_to_droplets_min``. With *read_traces*, VT and reference traces
    get the signal-PMT ``baseline_V`` (median), ``seg_p20_min_V`` / ``seg_p20_max_V`` (20th
    percentile over 10 segments), ``frac_below_baseline_dip``, ``baseline_high`` (baseline >
    clog_baseline_factor × median VT baseline) and ``clog_suspect`` (baseline_high **and** dip fraction >
    clog_dip_fraction – step 2a rule, 0.4.0.dev19).
    Without runs.csv, files are grouped by the run number in their names: 'VT NN … 2' = VT after,
    names with 'laser off' / 'no laser' / 'dark' = laser off (with 'droplets on' or a concentration: laser off,
    droplets flowing), otherwise 'no droplets' = flow without droplets – reference traces. With runs.csv the
    references come from experiment.yaml (``laser_off_file``, ``no_droplets_file``, ``laser_off_droplets_file``).
    """
    cfgs = {}
    if experiment_dir is not None:
        exp = Path(experiment_dir)
        cfgs = {q.parent.name[4:]: q for q in sorted((exp / "runs").glob("run_*/config.yaml"))}
    if data_dir is None:
        if not cfgs:
            raise FileNotFoundError("no runs/run_*/config.yaml – pass data_dir")
        c = _read_yaml(next(iter(cfgs.values())))["experiment"]
        root = Path(data_root) if data_root else find_data_root(Path(experiment_dir).parent)
        data_dir = root / c.get("data_folder", c["name"])
        raw = data_dir / c["raw_subfolder"] if c.get("raw_subfolder") else data_dir
    else:
        data_dir = Path(data_dir); raw = Path(raw_dir) if raw_dir else data_dir
    rc = read_runs_csv(data_dir / "runs.csv") if (data_dir / "runs.csv").exists() else None
    ey = _read_yaml(data_dir / "experiment.yaml") if (data_dir / "experiment.yaml").exists() else {}
    fct = clog_baseline_factor or DEFAULT_BASELINE["clog_baseline_factor"]

    def saved(f):
        return pd.Timestamp(os.path.getmtime(raw / f), unit="s", tz="UTC").tz_convert("Europe/Warsaw").tz_localize(None).floor("s")

    rows, seen = [], set()
    files = sorted(q.name for q in raw.iterdir() if q.is_file() and q.name.lower() not in _TIMING_SKIP
                   and not q.name.lower().startswith("description")
                   and q.suffix.lower() not in (".csv", ".yaml", ".md", ".txt"))
    if rc is not None:
        for rid, m in rc.iterrows():
            pops = str(m.get("populations", "")).strip()
            conc = "" if pops.lower() in ("", "nan", "none") else pops
            thr, src = None, "unknown"
            v = str(m.get(f"threshold{sig}", "")).strip()
            if v.lower() not in ("", "nan", "unknown"):
                thr, src = float(v), "metadata"
            elif rid in cfgs:
                pa = _read_yaml(cfgs[rid]).get("params", {})
                if pa.get("threshold_assumed_v") is not None:
                    thr, src = float(pa["threshold_assumed_v"]), "assumed"
            gain = pd.to_numeric(m.get(f"gain{sig}", ""), errors="coerce")
            for role, col in [("vt", "vt_file"), ("droplets", "droplets_file"), ("vt_after", "vt_file_after")]:
                f = str(m.get(col, "") or "").strip()
                if not f or f in seen:
                    continue
                seen.add(f); ex = (raw / f).exists()
                rows.append(dict(file=f, role=role, run_id=rid, saved=saved(f) if ex else pd.NaT, exists=ex, in_runs_csv=True,
                                 concentrations=conc, conc_source="runs.csv", gain_V=gain,
                                 threshold_V=thr if role == "droplets" else np.nan,
                                 threshold_source=src if role == "droplets" else "",
                                 run_vt_file=str(m.get("vt_file", "") or "").strip() if role == "droplets" else "",
                                 run_vt_after_file=str(m.get("vt_file_after", "") or "").strip() if role == "droplets" else ""))
        for role in REFERENCE_ROLES:
            f = ey.get(f"{role}_file")
            if f and f not in seen:
                seen.add(f); ex = (raw / f).exists()
                rows.append(dict(file=f, role=role, run_id="", saved=saved(f) if ex else pd.NaT, exists=ex, in_runs_csv=False))
        for f in files:
            if f not in seen:
                rows.append(dict(file=f, role="other", run_id="", saved=saved(f), exists=True, in_runs_csv=False))
    else:   # no runs.csv: group by the run number in the file names
        pn = {f: parse_file_name(f) for f in files}
        for f in files:
            n = pn[f]; low = f.lower()
            no_drop = re.search(r"no droplets|without droplets", low)
            if n["name_kind"] == "vt" and re.search(r"no[ _-]?laser|without laser|laser[ _-]?off|dark", low):
                flowing = not no_drop and (n["name_conc"] or re.search(r"droplets[ _-]?on", low))
                role, rid = ("laser_off_droplets" if flowing else "laser_off"), ""     # laser off checked first (0.4.0.dev16)
            elif n["name_kind"] == "vt" and no_drop:
                role, rid = "no_droplets", ""
            elif n["name_kind"] == "other":
                role, rid = "other", ""
            else:
                role = "vt_after" if n["name_second"] else n["name_kind"]; rid = n["name_run"]
            rows.append(dict(file=f, role=role, run_id=rid, saved=saved(f), exists=True, in_runs_csv=False))
        t0 = pd.DataFrame(rows)
        for rid, g in t0[t0.run_id != ""].groupby("run_id"):
            dr = g[g.role == "droplets"]; vt = g[g.role == "vt"]; va = g[g.role == "vt_after"]
            src = dr if len(dr) else vt
            conc = _fmt_nums(pn[src.file.iloc[0]]["name_conc"]).replace("+", ",") if len(src) else ""
            for i in g.index:
                rows[i].update(concentrations=conc, conc_source="file name" if conc else "", gain_V=np.nan)
                if rows[i]["role"] == "droplets":
                    th = pn[rows[i]["file"]]["name_threshold"]
                    rows[i].update(threshold_V=th, threshold_source="file name" if th == th else "unknown",
                                   run_vt_file=vt.file.iloc[0] if len(vt) else "",
                                   run_vt_after_file=va.file.iloc[0] if len(va) else "")
    t = pd.DataFrame(rows)
    for c, dflt in [("concentrations", ""), ("conc_source", ""), ("gain_V", np.nan), ("threshold_V", np.nan),
                    ("threshold_source", ""), ("run_vt_file", ""), ("run_vt_after_file", "")]:
        t[c] = t[c].fillna(dflt) if c in t.columns else dflt
    t["size_MB"] = [round((raw / f).stat().st_size / 1e6, 3) if e else np.nan for f, e in zip(t.file, t.exists)]
    nm = pd.DataFrame([parse_file_name(f) for f in t.file], index=t.index)
    t = pd.concat([t, nm], axis=1)
    t = t.sort_values("saved", na_position="last").reset_index(drop=True)
    for c in ["baseline_V", "seg_p20_min_V", "seg_p20_max_V", "vt_to_droplets_min", "frac_below_baseline_dip"]:
        t[c] = np.nan
    if read_traces:
        dip_v = DEFAULT_BASELINE["clog_dip_v"]
        for i, r in t[t.role.isin(["vt", "vt_after", *REFERENCE_ROLES]) & t.exists].iterrows():
            x = load_vt(raw / r.file)[f"pmt{sig}"].values
            seg = baseline_segments(x); b = vt_baseline(x)
            t.loc[i, ["baseline_V", "seg_p20_min_V", "seg_p20_max_V", "frac_below_baseline_dip"]] = [
                round(b, 4), round(seg.min(), 4), round(seg.max(), 4), round(float(np.mean(x < b - dip_v)), 5)]
    for i, r in t[(t.role == "droplets") & t.exists].iterrows():
        v = t[(t.file == r.run_vt_file) & t.exists]
        if len(v):
            t.loc[i, "vt_to_droplets_min"] = round((r.saved - v.saved.iloc[0]).total_seconds() / 60, 1)
    med = t[t.role.isin(["vt", "vt_after"])].baseline_V.median()
    # 0.4.0.dev19 (backlog item 9): clog = raised baseline AND droplets as dips (step 2a rule); raised baseline alone is
    # only 'baseline_high' (kept off the baseline axis of Fig. 1, but not called a clog)
    t["baseline_high"] = t.role.isin(["vt", "vt_after"]) & (t.baseline_V > fct * med)
    t["clog_suspect"] = t.baseline_high & (t.frac_below_baseline_dip > DEFAULT_BASELINE["clog_dip_fraction"])
    # chip per file (backlog item 8, 0.4.0.dev19): runs.csv `chip` of its run, else experiment.yaml `chip`;
    # files outside runs: experiment.yaml, else the single chip of runs.csv
    ych = str(ey.get("chip")).strip() if chip_tokens(ey.get("chip")) else ""
    per_run = {rid: str(c).strip() for rid, c in rc["chip"].items() if chip_tokens(c)} if rc is not None and "chip" in rc.columns else {}
    one = _chip_list(per_run.values())
    t["chip"] = [per_run.get(r, ych) if r else (ych or (one[0] if len(one) == 1 else "")) for r in t.run_id]
    t.attrs.update(runs_csv=rc is not None, raw_dir=str(raw), data_dir=str(data_dir), session_date=str(ey.get("date", "") or ""),
                   experiment_yaml=ey)
    return t


def timing_checks(t: pd.DataFrame, runs_csv: pd.DataFrame | None = None, sig: int = 2,
                  same_time_s: float = 3, long_delay_min: float = 10, isolated_h: float = 2,
                  size_tolerance: float = 0.3, expect_vt_after: bool = False,
                  expect_laser_off: bool = False) -> pd.DataFrame:
    """Anomalies on the time scale and in the file names, before any analysis (intake, since 0.4.0).

    *t* = ``file_timing_table`` output; *runs_csv* (optional) for name ↔ metadata checks.
    Returns rows ``level`` (warning / info), ``run_id``, ``file``, ``check``, ``message``:
    listed-but-missing files and data files not in runs.csv; files on another date or saved far
    from the rest (edited / re-saved later? – renaming keeps the save time, editing or re-saving
    changes it); order within a run (VT → droplets → VT after) violated or not confirmable (same
    second); run numbers out of time order; long VT → droplets delays; different files saved within
    *same_time_s*; VT / droplets / VT-after names disagreeing (concentration, flow, run number);
    names disagreeing with runs.csv (populations, threshold, flows); runs with only a VT or only a
    droplets file; VT size far from the session's typical VT; suspected clogs; protocol
    expectations (VT after each droplets file, a laser-off trace) when asked for.
    """
    out = []
    add = lambda lv, rid, f, chk, msg: out.append(dict(level=lv, run_id=rid, file=f, check=chk, message=msg))
    ok = t[t.exists].copy()
    data = ok[ok.role.isin(["vt", "droplets", "vt_after", *REFERENCE_ROLES]) | ok.name_kind.isin(["vt", "droplets"])]
    for r in t[~t.exists].itertuples():
        add("warning", r.run_id, r.file, "missing file", f"listed in runs.csv as {r.role} but not found in the data folder")
    if t.attrs.get("runs_csv"):
        for r in ok[(ok.role == "other") & ok.name_kind.isin(["vt", "droplets"])].itertuples():
            add("warning", "", r.file, "not in runs.csv", "data file not listed in runs.csv (renamed, or forgotten in the metadata?)")
    # dates / isolated files
    if len(data):
        sd = t.attrs.get("session_date") or data.saved.dt.date.mode().iloc[0].isoformat()
        for r in data[data.saved.dt.date.astype(str) != str(sd)].itertuples():
            add("warning", r.run_id, r.file, "other date", f"saved {r.saved:%Y-%m-%d %H:%M} – session date {sd}; edited or re-saved later?")
    s = ok.sort_values("saved")
    if len(s) > 1:
        gaps = s.saved.diff().dt.total_seconds() / 3600
        near = np.fmin(gaps.fillna(np.inf).values, gaps.shift(-1).fillna(np.inf).values)
        for r, g in zip(s.itertuples(), near):
            if g > isolated_h:
                add("warning", r.run_id, r.file, "isolated in time",
                    f"saved {g:.1f} h away from any other file – recorded at another time, or edited / re-saved later? "
                    "(renaming keeps the save time; editing or re-saving changes it)")
    # how often each kind of file name carries a concentration / flow in this session
    nk = ok[ok.name_kind != "other"]
    habit = {(k, col): float(g[col].map(bool).mean()) for k, g in nk.groupby("name_kind") for col in ["name_conc", "name_flow", "name_oil_flow"]}
    # order within a run
    order = {"vt": 0, "droplets": 1, "vt_after": 2}
    for rid, g in ok[ok.run_id != ""].groupby("run_id", sort=False):
        g = g[g.role.isin(order)]
        dr = g[g.role == "droplets"]
        for a_, b_ in [("vt", "droplets"), ("droplets", "vt_after"), ("vt", "vt_after")]:
            A_, B_ = g[g.role == a_], g[g.role == b_]
            if a_ == "vt" and b_ == "vt_after" and len(dr):
                continue
            for ra in A_.itertuples():
                for rb in B_.itertuples():
                    d = (rb.saved - ra.saved).total_seconds()
                    if d < 0:
                        add("warning", rid, rb.file, "order in run",
                            f"{b_.replace('_', ' ')} saved {abs(d):.0f} s BEFORE the {a_.replace('_', ' ')} ({ra.file}) – "
                            "recorded in another order, or a file re-saved / misnamed?")
                    elif d < same_time_s:
                        add("warning", rid, rb.file, "order in run",
                            f"{b_.replace('_', ' ')} and {a_.replace('_', ' ')} ({ra.file}) saved within {d:.0f} s – "
                            "order of recording cannot be confirmed from the save times")
        for r in dr.itertuples():
            if r.vt_to_droplets_min == r.vt_to_droplets_min and r.vt_to_droplets_min > long_delay_min:
                add("info", rid, r.file, "long delay", f"droplets file saved {r.vt_to_droplets_min:.1f} min after its VT – "
                    "baseline may have moved in between")
        has_vt = g.role.isin(["vt", "vt_after"]).any() or (len(dr) and (dr.run_vt_file != "").any())
        if len(dr) and not has_vt:
            add("info", rid, dr.file.iloc[0], "no VT", "droplets file without a VT")
        if not len(dr) and len(g):
            add("info", rid, g.file.iloc[0], "VT only", "VT without a droplets file (aborted run, clog, or baseline-only recording?)")
        if expect_vt_after and len(dr) and not (g.role == "vt_after").any():
            add("info", rid, dr.file.iloc[0], "protocol", "no VT after the droplets file (expected: VT → droplets → VT)")
        # names within the run
        names = g[g.name_kind != "other"]
        for col, what in [("name_conc", "concentration"), ("name_flow", "flow"), ("name_oil_flow", "oil flow")]:
            vals = {r.file: getattr(r, col) for r in names.itertuples()}
            given = {k: v for k, v in vals.items() if v}
            if len(set(given.values())) > 1:
                add("warning", rid, "; ".join(given), "names disagree",
                    f"{what} differs between the file names of run {rid}: " +
                    ", ".join(f"'{k}' = {_fmt_nums(v)}" for k, v in given.items()))
            elif given and len(given) < len(vals):
                # only where files of the same kind usually carry it in this session (a session habit is not an anomaly)
                miss = [r.file for r in names.itertuples() if not getattr(r, col) and habit.get((r.name_kind, col), 0) >= 0.5]
                if miss:
                    add("info", rid, "; ".join(miss), "names incomplete",
                        f"{what} missing in some file names of run {rid} (others: {_fmt_nums(next(iter(given.values())))}; "
                        "most files of this kind in the session have it)")
        runs_in_names = {r.name_run for r in names.itertuples() if r.name_run}
        if len(runs_in_names) > 1:
            add("warning", rid, "; ".join(names.file), "names disagree", f"run numbers in the file names differ: {sorted(runs_in_names)}")
    # run numbers in time order
    dn = data[(data.name_run != "") & data.saved.notna()].sort_values("saved")
    mx = None
    for r in dn.itertuples():
        n = int(r.name_run)
        if mx is not None and n < mx[0]:
            add("warning", r.run_id, r.file, "run order",
                f"run {r.name_run} saved after a file of run {mx[1]} ({mx[2]}) – numbering mistake, or a file re-saved later?")
        if mx is None or n > mx[0]:
            mx = (n, r.name_run, r.file)
    # different files saved at nearly the same time (not already reported within a run)
    reported = {(c["run_id"], c["file"]) for c in out if c["check"] == "order in run"}
    for a_, b_ in zip(dn.itertuples(), list(dn.itertuples())[1:]):
        d = (b_.saved - a_.saved).total_seconds()
        if d < same_time_s and (b_.run_id, b_.file) not in reported and (a_.run_id, a_.file) not in reported and a_.run_id != b_.run_id:
            add("info", b_.run_id, f"{a_.file}; {b_.file}", "same time", f"saved within {d:.0f} s of each other")
    # names vs runs.csv
    if runs_csv is not None:
        rcx = runs_csv
        for r in data[data.in_runs_csv].itertuples():
            m = rcx.loc[r.run_id] if r.run_id in rcx.index else None
            if m is None:
                continue
            digits = re.match(r"\d+", str(r.run_id))
            if r.name_run and digits and int(r.name_run) != int(digits.group(0)):
                add("warning", r.run_id, r.file, "name vs runs.csv", f"run number {r.name_run} in the name, run_id {r.run_id} in runs.csv")
            pops = [x for x in str(m.get("populations", "")).split(",") if x.strip() not in ("", "nan", "none")]
            if r.name_conc and pops and "pool" not in r.name_extra.lower():
                try:
                    pv = sorted(float(x) for x in pops)
                    if sorted(r.name_conc) != pv:
                        add("warning", r.run_id, r.file, "name vs runs.csv",
                            f"concentration {_fmt_nums(r.name_conc)} in the name, populations {','.join(pops)} in runs.csv")
                except ValueError:
                    pass
            thr = pd.to_numeric(m.get(f"threshold{sig}", ""), errors="coerce")
            if r.role == "droplets" and r.name_threshold == r.name_threshold and thr == thr and abs(thr - r.name_threshold) > 1e-6:
                add("warning", r.run_id, r.file, "name vs runs.csv",
                    f"threshold {r.name_threshold:g} V in the name, {thr:g} V in runs.csv")
            fl = [pd.to_numeric(m.get(c, ""), errors="coerce") for c in ["flow_sample1", "flow_sample2"]]
            fl = [x for x in fl if x == x]
            if r.name_flow and fl and sorted(r.name_flow) != sorted(fl):
                add("warning", r.run_id, r.file, "name vs runs.csv",
                    f"flow {_fmt_nums(r.name_flow)} µL/h in the name, {'+'.join(f'{x:g}' for x in fl)} in runs.csv")
    # VT size, clog, protocol
    vts = ok[ok.role.isin(["vt", "vt_after"])]
    if len(vts) > 2:
        ms = vts.size_MB.median()
        for r in vts[(vts.size_MB - ms).abs() > size_tolerance * ms].itertuples():
            add("info", r.run_id, r.file, "VT size", f"{r.size_MB:.1f} MB vs typical {ms:.1f} MB – recording length differs?")
    fac = DEFAULT_BASELINE["clog_baseline_factor"]
    for r in ok[ok.clog_suspect].itertuples():
        add("warning", r.run_id, r.file, "clog?", f"VT baseline {r.baseline_V:.2f} V > {fac:g}× the session median and "
            f"{r.frac_below_baseline_dip * 100:.1f} % of samples > {DEFAULT_BASELINE['clog_dip_v']:g} V below it (droplets as dips)")
    if "baseline_high" in ok.columns:
        for r in ok[ok.baseline_high & ~ok.clog_suspect].itertuples():
            add("warning", r.run_id, r.file, "raised baseline", f"VT baseline {r.baseline_V:.2f} V > {fac:g}× the session median "
                "without droplets as dips – not the clog signature: realignment, setting change or stray light?")
    if expect_laser_off and not (ok.role == "laser_off").any():
        add("info", "", "", "protocol", "no laser-off trace in this session")
    c = pd.DataFrame(out, columns=["level", "run_id", "file", "check", "message"])
    return c.sort_values("level", key=lambda x: x.map({"warning": 0, "info": 1}), kind="stable").reset_index(drop=True)


_DESC_COLS = [("run_id", r"^run"), ("vt_file", r"\bvt"), ("droplets_file", r"droplet"), ("sample", r"sample|conc"),
              ("threshold", r"threshold|noise"), ("flow", r"flow"), ("time", r"time|clock"), ("comment", r"comment|note|remark")]


def find_description(*folders) -> list:
    """Written experiment description(s) in the data folder (since 0.4.0): files named
    ``description*`` (.md / .txt / .docx / .pdf / …), searched in each folder given."""
    out = []
    for d in folders:
        if d is not None and Path(d).is_dir():
            out += [p for p in sorted(Path(d).iterdir()) if p.is_file() and p.name.lower().startswith("description")]
    return list(dict.fromkeys(out))


# ---- chip (backlog items 8 + 16, 0.4.0.dev19) --------------------------------------------------
_CHIP_STOP = {"chip", "chips", "the", "and", "with", "of", "on", "in", "for", "folder", "subfolder", "data", "raw", "files"}
_CHIP_VER = r"v\d+(?:\.\d+)?"          # version word ('v9'); plain numbers are neither name nor version


def chip_tokens(s) -> set:
    """Distinctive words of a chip name, lower case ('SADS v9' → {'sads', 'v9'}, 'lens chip' → {'lens'});
    empty for '', 'unknown', 'none', 'n/a', NaN. Used to compare chip names written in different places
    (runs.csv, experiment.yaml, folder names, the description)."""
    if s is None or (isinstance(s, float) and s != s):
        return set()
    s = str(s).strip()
    if s.lower() in ("", "nan", "none", "unknown", "n/a", "-", "—"):
        return set()
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) >= 2 and w not in _CHIP_STOP}


def same_chip(a, b) -> bool:
    """True when two chip texts name the same chip: they share a name word ('SADS chip' ~ 'SADS v9'), and
    their versions, when both give one, overlap ('SADS v9' ≁ 'SADS v8'). *b* may be a longer text (a folder
    name, the description's Setup section)."""
    ta, tb = chip_tokens(a), chip_tokens(b)
    va, vb = {w for w in ta if re.fullmatch(_CHIP_VER, w)}, {w for w in tb if re.fullmatch(_CHIP_VER, w)}
    na, nb = {w for w in ta - va if not w.isdigit()}, {w for w in tb - vb if not w.isdigit()}
    if va and vb and not (va & vb):
        return False
    return bool(na & nb) if na and nb else bool(ta & tb)


def _chip_list(chips) -> list:
    """Distinct recorded chip names in order of appearance (same chip written twice counted once)."""
    out = []
    for c in chips:
        if chip_tokens(c) and not any(str(c).strip() == o for o in out):
            out.append(str(c).strip())
    return out


def _log_label(lines, start, header_cell) -> str:
    """Chip label of a run-log table starting at line *start*: a 'Chip: …' line, else the first **bold** text of
    the paragraph just above the table (stops at a heading or another table), else the words before 'run' in the
    table's first header cell ('lens run' → 'lens')."""
    para, j = [], start - 1
    while j >= 0 and not lines[j].lstrip().startswith(("#", "|")):
        if lines[j].strip():
            para.insert(0, lines[j])
        elif para:
            break
        j -= 1
    txt = "\n".join(para)
    m = re.search(r"(?im)\bchip\s*\**\s*:\s*\**\s*([^\n*`(|]+)", txt)
    if m and m.group(1).strip():
        return m.group(1).strip().rstrip(".")
    m = re.search(r"\*\*([^*]+)\*\*", txt)
    if m:
        return m.group(1).strip()
    pre = re.split(r"(?i)\brun", header_cell)[0].strip()
    return pre


def read_description(path) -> dict:
    """Text and run log(s) of a written experiment description (since 0.4.0).

    Returns ``text`` (None for .docx / .pdf – read those by hand), ``sections`` (markdown headings),
    ``setup`` (text of the Setup section, '' if none) and ``runs``: every markdown table whose first
    column is '… run…' (0.4.0.dev19, backlog item 16: one run log per chip, e.g. 'run' and 'lens run'),
    with columns mapped to run_id / vt_file / droplets_file / sample / threshold / flow / time / comment
    (unknown columns kept as they are) plus ``log`` (1, 2, … in document order) and ``log_chip`` (chip
    label of that table, ``_log_label``). ``logs`` = one dict per table (log, chip, n_runs).
    Template: ``templates/experiment_description_template.md``.
    """
    p = Path(path)
    if p.suffix.lower() not in (".md", ".txt", ""):
        return dict(path=p, text=None, sections=[], setup="", runs=pd.DataFrame(), logs=[])
    text = p.read_text(encoding="utf-8", errors="replace")
    sections = [ln.lstrip("#").strip() for ln in text.splitlines() if ln.startswith("#")]
    m = re.search(r"(?ims)^#+\s*setup\b.*?$(.*?)(?=^#{1,2}\s|\Z)", text)
    setup = m.group(1) if m else ""
    tables, logs = [], []
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if ln.strip().startswith("|") and cells and re.search(r"(?i)(^|\s)run(\b|s\b)", cells[0]) and i + 1 < len(lines) \
                and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            names = ["run_id"]
            for c in cells[1:]:
                key = next((k for k, rx in _DESC_COLS if re.search(rx, c, re.I)), c)
                names.append(key if key not in names else c)
            rows = []
            for ln2 in lines[i + 2:]:
                if not ln2.strip().startswith("|"):
                    break
                v = [c.strip() for c in ln2.strip().strip("|").split("|")]
                rows.append(dict(zip(names, v + [""] * (len(names) - len(v)))))
            r = pd.DataFrame(rows, columns=names)
            r = r[r["run_id"].astype(str).str.strip() != ""].reset_index(drop=True)
            k = len(logs) + 1
            lab = _log_label(lines, i, cells[0])
            r.insert(0, "log_chip", lab); r.insert(0, "log", k)
            tables.append(r); logs.append(dict(log=k, chip=lab, n_runs=len(r)))
    runs = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return dict(path=p, text=text, sections=sections, setup=setup, runs=runs, logs=logs)


def select_run_logs(desc: dict, chips) -> tuple:
    """The run log(s) of *desc* that belong to *chips* (backlog item 16, 0.4.0.dev19) → (runs, note, level).
    One run log: used as it is (level 'warning' if its chip label names another chip). Several: those whose
    label is the same chip as one of *chips* (``same_chip``); none matching → empty runs + warning."""
    d, logs = desc["runs"], desc.get("logs") or []
    chips = [c for c in chips if chip_tokens(c)]
    if len(logs) <= 1:
        lab = logs[0]["chip"] if logs else ""
        if lab and chips and chip_tokens(lab) and not any(same_chip(c, lab) for c in chips):
            return d, f"the only run log is labelled '{lab}', the data are from chip {' / '.join(chips)} – checked anyway", "warning"
        return d, "", ""
    names = ", ".join(f"'{x['chip'] or 'unlabelled'}'" for x in logs)
    use = [x["log"] for x in logs if x["chip"] and any(same_chip(c, x["chip"]) for c in chips)]
    if not use:
        why = (f"none is labelled with the chip of these data ({' / '.join(chips)})" if chips
               else "no chip recorded for these data, so the right one is not known")
        return d.iloc[0:0], (f"description has {len(logs)} run logs ({names}); {why} – run log not checked. Label each run "
                             "log with its chip (a '**Chip:** <name>' line above the table) and record the chip in "
                             "experiment.yaml / runs.csv"), "warning"
    other = [f"'{x['chip'] or 'unlabelled'}'" for x in logs if x["log"] not in use]
    used = [f"'{x['chip']}'" for x in logs if x["log"] in use]
    return d[d.log.isin(use)].reset_index(drop=True), (f"description has {len(logs)} run logs: checked {', '.join(used)} "
                                                        f"(chip of these data), skipped {', '.join(other)}"), "info"


def chip_checks(t: pd.DataFrame, runs_csv: pd.DataFrame | None, exp_yaml: dict | None, desc: dict | None,
                folders=()) -> pd.DataFrame:
    """Is the microfluidic chip recorded, and do all sources agree? (backlog item 8, 0.4.0.dev19).
    Same columns as ``timing_checks``. *t* = ``file_timing_table`` (column ``chip``); *folders* = data / raw
    folders of the session. Warnings: no chip recorded (runs.csv `chip` / experiment.yaml `chip`); runs without
    a chip; a chip subfolder whose name names another chip (a folder starting with YYMMDD is the session
    folder and not compared); a recorded chip not named in the description's Setup section. Info: chips of the
    session; runs.csv chip differing from experiment.yaml."""
    out, cols = [], ["level", "run_id", "file", "check", "message"]
    add = lambda lv, rid, f, msg: out.append(dict(level=lv, run_id=rid, file=f, check="chip", message=msg))
    ey = exp_yaml or {}
    data = t[t.exists & t.role.isin(["vt", "droplets", "vt_after"])] if len(t) else t
    chips = _chip_list(data.chip) if "chip" in data.columns else []
    subs = list(dict.fromkeys(Path(f).name for f in folders if f is not None and not re.match(r"^\d{6}", Path(f).name)))
    if not chips:
        hint = ""
        if subs:
            hint += f"; the raw files sit in subfolder '{subs[0]}' – is that the chip? (a folder name alone is not a record)"
        said = [ln.strip(" -*") for ln in (desc or {}).get("setup", "").splitlines()
                if re.search(r"(?i)\bchip", ln) and re.sub(r"(?i)^[^:]*chips?[^:]*:\**", "", ln).strip(" -*")]
        if said:
            hint += f"; description Setup says: “{said[0].replace('**', '').replace('`', '')[:120]}”"
        add("warning", "", "", "chip not recorded – add `chip` to experiment.yaml (one chip in the session) or a `chip` "
            "column to runs.csv (per run, when a session compares chips)" + hint)
        return pd.DataFrame(out, columns=cols)
    add("info", "", "", f"chip(s): {', '.join(chips)}")
    missing = sorted({r.run_id for r in data.itertuples() if not chip_tokens(r.chip) and r.run_id})
    if missing:
        add("warning", ", ".join(missing), "", "no chip recorded for these runs (runs.csv `chip` empty, no `chip` in experiment.yaml)")
    ych = ey.get("chip")
    if runs_csv is not None and "chip" in runs_csv.columns and chip_tokens(ych):
        for rid, c in runs_csv["chip"].items():
            if chip_tokens(c) and not same_chip(c, ych):
                add("info", rid, "", f"runs.csv chip '{c}' differs from experiment.yaml chip '{ych}' (runs.csv used)")
    for s in subs:
        if chip_tokens(s) and not any(same_chip(c, s) for c in chips):
            add("warning", "", "", f"data folder '{s}' does not name the recorded chip ({', '.join(chips)}) – which is right?")
    if desc is not None and desc.get("text") is not None:
        where = desc.get("setup") or desc["text"]
        sec = "Setup section" if desc.get("setup") else "description (no Setup section)"
        for c in chips:
            if not same_chip(c, where):
                add("warning", "", desc["path"].name, f"chip '{c}' not named in the {sec} – check Setup → Chip")
    return pd.DataFrame(out, columns=cols)


def _cell_nums(s) -> tuple:
    """Numbers written in a description cell ('0.1 + 1 mg/mL' → (0.1, 1.0)); () when none / unknown."""
    return tuple(float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(s).replace(",", ".")))


def description_checks(desc: dict | None, t: pd.DataFrame, time_tolerance_min: float = 10, chips=()) -> pd.DataFrame:
    """Run log of the written description vs the raw files (since 0.4.0). Same columns as
    ``timing_checks``. Warnings: no description; runs described but without files / files without a
    described run; files named in the description that do not exist; concentration, threshold or
    flow in the description differing from the file names. Info: description without a run log
    (free text only – read and cross-check by hand), not machine-readable (.docx / .pdf), described
    time > *time_tolerance_min* from the save time. The free text itself is not checked here.
    Several run logs (one per chip, 0.4.0.dev19): only the one labelled with the chip of these data
    (*chips*) is checked (``select_run_logs``)."""
    out = []
    add = lambda lv, rid, f, chk, msg: out.append(dict(level=lv, run_id=rid, file=f, check=chk, message=msg))
    cols = ["level", "run_id", "file", "check", "message"]
    if desc is None:
        add("warning", "", "", "description", "no written experiment description in the data folder (description.md) – ask the operators "
            "for one (template: fads_toolkit/templates/experiment_description_template.md)")
        return pd.DataFrame(out, columns=cols)
    if desc["text"] is None:
        add("info", "", desc["path"].name, "description", "description is not plain text – read it by hand and cross-check every statement")
        return pd.DataFrame(out, columns=cols)
    if not len(desc["runs"]):
        add("info", "", desc["path"].name, "description", "description has no run-log table – runs, samples and thresholds "
            "only in free text: cross-check by hand")
        return pd.DataFrame(out, columns=cols)
    d, note, lv = select_run_logs(desc, chips)
    if note:
        add(lv, "", desc["path"].name, "description run logs", note)
    if not len(d):
        return pd.DataFrame(out, columns=cols)
    ok = t[t.exists & t.name_kind.isin(["vt", "droplets"])]
    num = lambda s: int(m.group(0)) if (m := re.match(r"\d+", str(s).strip())) else None
    by_run = {n: g for n, g in ok.groupby(ok.name_run.map(num)) if n is not None}
    described = set()
    for r in d.itertuples():
        rid = str(r.run_id).strip(); n = num(rid); described.add(n)
        g = by_run.get(n)
        named = [f.strip() for c in ("vt_file", "droplets_file") if c in d.columns
                 for f in re.split(r";|\n|<br>", str(getattr(r, c))) if f.strip() and f.strip() not in ("-", "—", "none")]
        for f in named:
            if not (t.file == f).any():
                add("warning", rid, f, "description vs files", "file named in the description not found in the data folder")
        if g is None or not len(g):
            add("warning", rid, "", "description vs files", "run in the description but no VT / droplets file with this number")
            continue
        sel = g[g.name_kind == "droplets"]
        sel = sel if len(sel) else g
        files_c = {x for x in sel.name_conc if x}
        dc = _cell_nums(getattr(r, "sample", "")) if "sample" in d.columns else ()
        if dc and files_c and "pool" not in str(getattr(r, "sample", "")).lower() and all(sorted(dc) != sorted(fc) for fc in files_c):
            add("warning", rid, "; ".join(sel.file), "description vs files",
                f"concentration {getattr(r, 'sample')} in the description, {', '.join(_fmt_nums(x) for x in files_c)} in the file names")
        if "threshold" in d.columns:
            dt = _cell_nums(getattr(r, "threshold"))
            ft_ = {x for x in g[g.name_kind == "droplets"].name_threshold if x == x}
            if dt and ft_ and all(abs(dt[0] - x) > 1e-6 for x in ft_):
                add("warning", rid, "; ".join(g[g.name_kind == "droplets"].file), "description vs files",
                    f"threshold {getattr(r, 'threshold')} in the description, {', '.join(f'{x:g}' for x in ft_)} V in the file names")
        if "flow" in d.columns:
            df_ = _cell_nums(getattr(r, "flow"))
            ff = {x for x in g.name_flow if x}
            if df_ and ff and all(sorted(df_) != sorted(x) for x in ff):
                add("warning", rid, "; ".join(g.file), "description vs files",
                    f"flow {getattr(r, 'flow')} in the description, {', '.join(_fmt_nums(x) for x in ff)} in the file names")
        if "time" in d.columns and (m := re.search(r"(\d{1,2})[:.h](\d{2})", str(getattr(r, "time")))):
            day0 = g.saved.min().normalize()
            tt = day0 + pd.Timedelta(hours=int(m.group(1)), minutes=int(m.group(2)))
            dmin = min(abs((s - tt).total_seconds()) for s in g.saved) / 60
            if dmin > time_tolerance_min:
                add("info", rid, "", "description vs files", f"time {m.group(0)} in the description, files saved "
                    f"{g.saved.min():%H:%M}–{g.saved.max():%H:%M} ({dmin:.0f} min apart)")
    for n, g in by_run.items():
        if n not in described:
            add("warning", g.run_id.iloc[0] or f"{n:02d}", "; ".join(g.file), "description vs files", "files of this run are not in the description's run log")
    return pd.DataFrame(out, columns=cols)


_WRITTEN_RX = r"(?im)^\**\s*written by\s*/\s*when\s*:?\**\s*:?(.*)$"


def document_dates_checks(paths, session_date, desc_text=None) -> pd.DataFrame:
    """Dates of the written documents vs the experiment date (since 0.4.0.dev10, Paweł 2026-12-04).

    For each existing file in *paths* (description, notes.md, …): info with its creation and
    modification date and the number of days after *session_date* (date of the raw files). File times
    change when a file is copied, so they are only a cross-check; the date written in the description
    ('Written by / when' line, *desc_text*) is what counts: warning when that line has no date, info
    when it states a date other than the experiment date. Same columns as ``timing_checks``."""
    out, cols = [], ["level", "run_id", "file", "check", "message"]
    add = lambda lv, f, msg: out.append(dict(level=lv, run_id="", file=f, check="document dates", message=msg))
    d0 = pd.Timestamp(session_date).normalize() if session_date is not None else None
    for pth in [Path(x) for x in paths if x is not None]:
        if not pth.is_file():
            continue
        st = pth.stat()
        cr = pd.Timestamp(_dt.datetime.fromtimestamp(getattr(st, "st_birthtime", st.st_ctime)))
        mo = pd.Timestamp(_dt.datetime.fromtimestamp(st.st_mtime))
        rel = "" if d0 is None else (f" – created {(cr.normalize() - d0).days:+d} d, modified {(mo.normalize() - d0).days:+d} d "
                                     f"vs the experiment ({d0:%Y-%m-%d}); file times change on copying, check the date written in the document")
        add("info", pth.name, f"created {cr:%Y-%m-%d %H:%M}, modified {mo:%Y-%m-%d %H:%M}{rel}")
    if desc_text is not None:
        m = re.search(_WRITTEN_RX, desc_text)
        line = m.group(1).strip() if m else ""
        dates = re.findall(r"(20\d\d)-(\d\d)-(\d\d)", line)
        if not dates:
            add("warning", "description", "the description does not state when it was written ('Written by / when:' with a "
                "YYYY-MM-DD date) – ask the authors whether it was written on the day of the experiment")
        elif d0 is not None:
            ds = sorted({pd.Timestamp(f"{y}-{mo_}-{dd}") for y, mo_, dd in dates})
            late = [x for x in ds if x != d0]
            if late:
                add("info", "description", f"written {', '.join(f'{x:%Y-%m-%d} ({(x - d0).days:+d} d)' for x in ds)} – not on the "
                    f"day of the experiment ({d0:%Y-%m-%d}): statements from memory or copied notes, cross-check with extra care")
    return pd.DataFrame(out, columns=cols)


def run_intake_timing(out_dir, experiment_dir=None, data_dir=None, raw_dir=None, sig: int = 2,
                      notes: dict | None = None, exp_label: str = "", unit: str = "mg/mL",
                      conc_label: str = "concentration", expect_vt_after: bool = False,
                      expect_laser_off: bool = False, show: bool = False, description=None, **kw) -> dict:
    """Step 1 timing check (intake, since 0.4.0) – the first thing to run on a new session.

    ``file_timing_table`` + ``timing_checks`` + Fig. 1 with the flags listed below it →
    *out_dir*/tables/file_timing.csv, tables/timing_checks.csv, step1_timing_checkpoint.png,
    step1_timing_summary.md. *out_dir* is normally ``<analysis>/00_intake``. Raw data are only read.
    The written experiment description (*description* path, else ``find_description`` in the data
    and raw folders) is copied to *out_dir* and its run log checked (``description_checks``); a
    missing description is a warning. Its free text is read and cross-checked at intake by hand.
    """
    out = Path(out_dir); (out / "tables").mkdir(parents=True, exist_ok=True)
    t = file_timing_table(experiment_dir, sig=sig, data_dir=data_dir, raw_dir=raw_dir, **kw)
    ddir = Path(data_dir) if data_dir else None
    if ddir is None and experiment_dir is not None:
        ddir = Path(t.attrs["raw_dir"])
        while ddir != ddir.parent and not (ddir / "runs.csv").exists():
            ddir = ddir.parent
    rc = read_runs_csv(ddir / "runs.csv") if ddir is not None and (ddir / "runs.csv").exists() else None
    chk = timing_checks(t, rc, sig=sig, expect_vt_after=expect_vt_after, expect_laser_off=expect_laser_off)
    rawd = Path(t.attrs["raw_dir"])
    dfiles = [Path(description)] if description else find_description(ddir, rawd)
    if not dfiles and ddir is not None and re.match(r"^\d{6}", ddir.parent.name):
        dfiles = find_description(ddir.parent)     # chip subfolder with its own runs.csv: description one level up (day 4)
    desc = read_description(dfiles[0]) if dfiles else None
    if desc is not None:
        shutil.copy(desc["path"], out / f"copy_of_{desc['path'].name}")
        if len(desc["runs"]):
            desc["runs"].to_csv(out / "tables" / "description_runs.csv", index=False)
    okd = t[t.exists & t.role.isin(["vt", "droplets", "vt_after"])]
    chips = _chip_list(okd.chip)
    folders = [rawd] + ([ddir] if ddir is not None else [])
    cchk = chip_checks(t, rc, t.attrs.get("experiment_yaml"), desc, folders)
    sub_chip = [f.name for f in folders if not re.match(r"^\d{6}", f.name)]
    dchk = description_checks(desc, t, chips=chips or sub_chip)
    dchk = pd.concat([cchk, dchk], ignore_index=True)
    ddates = document_dates_checks([desc['path'] if desc is not None else None] + ([ddir / 'notes.md'] if ddir is not None else []),
                                   t[t.exists].saved.min() if t.exists.any() else None,
                                   desc['text'] if desc is not None else None)
    dchk = pd.concat([dchk, ddates], ignore_index=True)
    if len(dfiles) > 1:
        dchk = pd.concat([dchk, pd.DataFrame([dict(level="info", run_id="", file="; ".join(p.name for p in dfiles[1:]),
                                                   check="description", message="more than one description file – only the first was checked")])])
    chk = pd.concat([chk, dchk], ignore_index=True)
    chk = chk.sort_values("level", key=lambda x: x.map({"warning": 0, "info": 1}), kind="stable").reset_index(drop=True)
    cols = ["file", "role", "run_id", "saved", "size_MB", "exists", "in_runs_csv", "concentrations", "conc_source",
            "gain_V", "threshold_V", "threshold_source", "vt_to_droplets_min", "baseline_V", "seg_p20_min_V",
            "seg_p20_max_V", "clog_suspect", "name_kind", "name_run", "name_conc", "name_flow", "name_oil_flow", "name_threshold",
            "name_second", "name_extra", "chip", "frac_below_baseline_dip", "baseline_high"]
    tt = t[cols].copy()
    for c in ["name_conc", "name_flow", "name_oil_flow"]:
        tt[c] = tt[c].map(_fmt_nums)
    tt.to_csv(out / "tables" / "file_timing.csv", index=False)
    chk.to_csv(out / "tables" / "timing_checks.csv", index=False)
    flags = [(r.level, f"{'run ' + r.run_id + ': ' if r.run_id else ''}{r.message}" + (f"  [{r.file}]" if r.file and r.check not in ("names disagree", "same time", "names incomplete") else ""))
             for r in chk.itertuples()]
    warn = {f for r in chk[chk.level == "warning"].itertuples() for f in str(r.file).split("; ") if f}
    fig = fig1_file_timing(t, out / "step1_timing_checkpoint.png", notes=notes, exp_label=exp_label, unit=unit,
                           conc_label=conc_label, sig=sig, flags=flags, warn_files=warn,
                           title=f"Step 1 – file timing check (intake)  |  chip: {', '.join(chips) or 'NOT RECORDED'}")
    nw, ni = int((chk.level == "warning").sum()), int((chk.level == "info").sum())
    src = "runs.csv" if t.attrs.get("runs_csv") else "file names only (no runs.csv yet)"
    md = [f"# Step 1 – file timing check{' – ' + exp_label if exp_label else ''}", "",
          f"fads_tools {__version__} · raw folder `{t.attrs['raw_dir']}` · runs from {src}", "",
          f"- chip: {', '.join(chips) or '**not recorded**'}",
          f"- files: {int(t.exists.sum())} ({int((t.role == 'vt').sum() + (t.role == 'vt_after').sum())} VT, "
          f"{int((t.role == 'droplets').sum())} droplets, {int(t.role.isin(REFERENCE_ROLES).sum())} reference, "
          f"{int((t.role == 'other').sum())} other)",
          f"- saved {t.saved.min():%Y-%m-%d %H:%M} – {t.saved.max():%H:%M}",
          f"- checks: {nw} warning(s), {ni} info", "", "## Experiment description", ""]
    if desc is None:
        md += ["**None found** in the data folder – ask the operators for `description.md` "
               "(template `fads_toolkit/templates/experiment_description_template.md`).", ""]
    else:
        md += [f"`{desc['path'].name}` (copied here as `copy_of_{desc['path'].name}`)" +
               (f"; sections: {', '.join(desc['sections'])}" if desc["sections"] else "") +
               (f"; run log{'s' if len(desc['logs']) > 1 else ''}: " + ", ".join(f"{x['chip'] or 'unlabelled'} – {x['n_runs']} runs" for x in desc["logs"])
                + " (`tables/description_runs.csv`)" if len(desc["runs"]) else "; no run-log table"), "",
               "Run log checked against the files below. **Free text: read every statement and cross-check it against the data, "
               "screenshots and file times before using it** (operator notes can carry copied boilerplate – 261201 laser / sorting / oil). "
               "Record conflicts as open questions and the source of each final value in `provenance.csv`.", ""]
    md += ["## Flags", ""]
    md += [f"- **{r.level}** – {r.check}: " + (f"run {r.run_id}: " if r.run_id else "") + r.message + (f" (`{r.file}`)" if r.file else "")
           for r in chk.itertuples()] or ["- none"]
    md += ["", "Each warning needs an answer before step 2a: correct runs.csv, or record why the file is as it is (notes.md / provenance)."]
    (out / "step1_timing_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if not show:
        plt.close(fig)
    return dict(table=t, checks=chk, fig=fig, chips=chips)


def _stagger(times, min_gap, levels=3):
    """Label level (0, 1, 2, …) per time so that labels closer than *min_gap* do not overlap."""
    out, last = [], {}
    for x in times:
        lv = next((k for k in range(levels) if k not in last or x - last[k] >= min_gap), 0)
        last[lv] = x; out.append(lv)
    return out


def fig1_file_timing(t: pd.DataFrame, out_png, notes: dict | None = None, exp_label: str = "",
                     unit: str = "mg/mL", conc_label: str = "concentration", sig: int = 2,
                     cmap_name: str = "viridis", flags: list | None = None, title: str | None = None,
                     warn_files: set | None = None) -> plt.Figure:
    """Fig. 1 – experiment design and file timing (backlog item 6, since 0.4.0).

    Top: every VT (open square), droplets file (filled circle) and VT after (open square) at its
    save time and concentration(s), joined per run; runs without populations at 0 (×).
    Below: VT baseline (dot) with its within-file range (bar) and the droplets-file threshold
    (black bar; 'assumed' / 'unknown' written out) – one panel per gain. Other files (screenshots,
    camera images) as dotted lines, labelled by ``notes[file]`` or the file name; suspected clogs
    shaded red and their off-scale baseline written out. *t* = ``file_timing_table`` output.
    Step 1 checkpoint (``run_intake_timing``): *flags* [(level, text)] listed under the figure,
    files in *warn_files* ringed red, *title* replaces 'Fig. 1 – …'.
    """
    import matplotlib.dates as mdates
    notes = notes or {}; warn_files = warn_files or set()
    if "baseline_high" not in t.columns:            # tables from before 0.4.0.dev19
        t = t.assign(baseline_high=t.clog_suspect)
    if "exists" in t.columns:
        t = t[t.exists.astype(bool)]
    cc = lambda c: _conc_color(c, cmap_name)
    gains = [g for g in t.gain_V.dropna().unique()] or [np.nan]
    fig, axs = plt.subplots(1 + len(gains), 1, figsize=(15, 4.8 + 3.4 * len(gains)), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.35] + [1] * len(gains), hspace=0.12))
    a = axs[0]
    span = (t.saved.max() - t.saved.min()) or pd.Timedelta(minutes=10)
    pad = span * 0.012
    concs_all = sorted({float(c) for s in t.concentrations if s for c in str(s).split(",")}) or [1.0]
    cmax = max(concs_all)
    labels = []
    for rid, g in t[t.run_id != ""].groupby("run_id", sort=False):
        cs = [float(c) for c in str(g.concentrations.iloc[0]).split(",")] if g.concentrations.iloc[0] else []
        pts = g[g.role.isin(["vt", "droplets", "vt_after"])]
        dr0 = pts[pts.role == "droplets"]
        if len(dr0):   # VT files shared with another run (e.g. 01a / 01b) belong to this run too
            own = {dr0.run_vt_file.iloc[0], dr0.run_vt_after_file.iloc[0]} - {""}
            pts = pd.concat([pts, t[t.file.isin(own) & ~t.file.isin(pts.file)]])
        pts = pts.sort_values("saved")
        for c in (cs or [0.0]):
            col = cc(c) if cs else "0.4"
            if len(pts) > 1:
                a.plot(pts.saved, [c] * len(pts), color=col, lw=1, alpha=0.6, zorder=2)
            for r in pts.itertuples():
                if r.role == "droplets":
                    a.scatter(r.saved, c, marker="o" if cs else "X", s=70, color=col, edgecolor="k", zorder=3)
                else:
                    if cs:
                        a.scatter(r.saved, c, marker="s", s=55, facecolor="white", edgecolor=col, lw=1.8, zorder=3)
                    else:
                        a.scatter(r.saved, c, marker="x", s=55, color=col, lw=1.8, zorder=3)
                if r.file in warn_files:
                    a.scatter(r.saved, c, s=230, facecolor="none", edgecolor="red", lw=1.5, zorder=4)
        dr = pts[pts.role == "droplets"]
        labels.append((dr.saved.iloc[0] if len(dr) else pts.saved.iloc[0], max(cs) if cs else 0, rid,
                       dr.vt_to_droplets_min.iloc[0] if len(dr) else np.nan))
    # run labels: staggered among neighbours at the same height; delay only where there is room
    gap = span * 0.045
    for y0 in sorted({z[1] for z in labels}):
        zs = sorted([z for z in labels if z[1] == y0], key=lambda z: z[0])
        for i, ((x0, _, rid, dly), lv) in enumerate(zip(zs, _stagger([z[0] for z in zs], gap))):
            room = all(abs(x0 - z[0]) >= 2 * gap for j, z in enumerate(zs) if j != i)
            lab = rid + (f"\nVT→droplets {dly:.1f} min" if room and dly == dly and dly >= 0.5 else "")
            a.annotate(lab, (x0, y0), xytext=(0, 9 + 11 * lv), textcoords="offset points", ha="center", fontsize=8)
    for r in t[t.clog_suspect].itertuples():
        for ax_ in axs:
            ax_.axvspan(r.saved - pad, r.saved + pad, color="tab:red", alpha=0.12)
        a.text(r.saved, cmax * 0.5, f"run {r.run_id}:\nclog?", color="tab:red", fontsize=8, ha="center")
    oth = t[t.role.isin(["other", *REFERENCE_ROLES])].reset_index(drop=True)
    for i, r in oth.iterrows():
        for ax_ in axs:
            ax_.axvline(r.saved, color="0.5", ls=":", lw=1)
        lab = notes.get(r.file, {"laser_off": "laser-off trace", "no_droplets": "flow without droplets", "laser_off_droplets": "laser off, droplets flowing"}.get(r.role, r.file))
        a.text(r.saved, cmax * (1.33 - 0.12 * (i % 3)), " " + lab, fontsize=7.5, color="0.35", ha="left", va="top")
    a.scatter([], [], marker="s", s=55, facecolor="white", edgecolor="0.3", lw=1.8, label="VT file (raw trace; before / after)")
    a.scatter([], [], marker="o", s=70, color="0.6", edgecolor="k", label="droplets file")
    a.plot([], [], color="0.5", label="files of the same run")
    if warn_files:
        a.scatter([], [], s=150, facecolor="none", edgecolor="red", lw=1.5, label="file with a timing / name warning")
    a.set_ylim(-0.05 * cmax, 1.45 * cmax); a.set_ylabel(f"{conc_label} [{unit}]")
    a.legend(fontsize=8, loc="upper right", ncol=3, framealpha=0.9)
    gtxt = ", ".join(f"{g:g} V" for g in gains if g == g) or "not recorded"
    a.set_title(f"{title or 'Fig. 1 – Experiment design and file timing'}{'  |  ' + exp_label if exp_label else ''}  |  PMT{sig}, gain {gtxt}",
                loc="left", fontsize=10)
    a.grid(alpha=.3)
    for b, g in zip(axs[1:], gains):
        sel = (t.gain_V == g) if g == g else t.gain_V.isna()
        sel_ref = t.role.isin(REFERENCE_ROLES)
        tg = t[sel | (sel_ref if len(gains) == 1 else False)]
        v = tg[tg.role.isin(["vt", "vt_after", *REFERENCE_ROLES]) & ~tg.baseline_high.astype(bool)]
        b.vlines(v.saved, v.seg_p20_min_V, v.seg_p20_max_V, color="tab:blue", lw=5, alpha=0.3,
                 label="range within the VT (20th pct., 10 segments)")
        vv = v[v.role.isin(["vt", "vt_after"])]
        b.plot(vv.saved, vv.baseline_V, "o", color="tab:blue", label="VT baseline (median)")
        vv = vv.sort_values("saved")
        for r, lv in zip(vv.itertuples(), _stagger(list(vv.saved), span * 0.04)):
            b.annotate(f"{r.run_id}{' after' if r.role == 'vt_after' else ''}: {r.baseline_V:.3f}", (r.saved, r.baseline_V),
                       xytext=(6, (-3, 7, -13)[lv]), textcoords="offset points", fontsize=8)
        for r in v[v.role.isin(REFERENCE_ROLES)].itertuples():
            b.plot(r.saved, r.baseline_V, "D", color="0.3")
            b.annotate(f"{ {'laser_off': 'laser off', 'no_droplets': 'no droplets', 'laser_off_droplets': 'laser off, droplets'}[r.role] }: {r.baseline_V:.3f}", (r.saved, r.baseline_V),
                       xytext=(6, -3), textcoords="offset points", fontsize=8)
        dr = tg[tg.role == "droplets"]
        known = dr[dr.threshold_V.notna()]
        lv = [*v.seg_p20_min_V, *v.seg_p20_max_V, *v.baseline_V, *known.threshold_V]
        lo, hi = (min(lv), max(lv)) if lv else (0, 1)
        rng = max(hi - lo, 0.05)
        b.set_ylim(lo - 0.25 * rng, hi + 0.3 * rng)
        prev = None
        for r in known.sort_values("saved").itertuples():
            b.scatter(r.saved, r.threshold_V, marker="_", s=400, lw=3, color="k", zorder=3)
            key = (r.threshold_V, r.threshold_source)
            if key != prev:   # write the value only when it changes
                b.annotate(f"threshold {r.threshold_V:.2f} V" + {"assumed": " (assumed)", "file name": " (file name)"}.get(r.threshold_source, ""),
                           (r.saved, r.threshold_V), xytext=(0, 6), textcoords="offset points", fontsize=8, ha="center")
            prev = key
        for r in dr[dr.threshold_V.isna()].itertuples():
            b.annotate("threshold\nunknown", (r.saved, hi + 0.15 * rng), ha="center", fontsize=8, color="0.4")
        for r in tg[tg.baseline_high.astype(bool)].itertuples():
            b.text(r.saved, lo - 0.15 * rng, f"{r.run_id}: {r.baseline_V:.2f} V\n({'clog?' if r.clog_suspect else 'raised baseline'}, off scale)", color="tab:red",
                   fontsize=8, ha="center")
        b.scatter([], [], marker="_", s=400, lw=3, color="k", label="threshold of the droplets file")
        b.set_ylabel(f"PMT{sig} [V]" + (f"  (gain {g:g} V)" if g == g else ""))
        b.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, frameon=False); b.grid(alpha=.3)
        ok = vv[vv.role == "vt"]
        if len(ok) > 1:
            b.set_title(f"VT baselines {ok.baseline_V.min():.3f}–{ok.baseline_V.max():.3f} V "
                        f"({(ok.baseline_V.max() - ok.baseline_V.min()) * 1000:.0f} mV range, clogs / raised baselines excluded)",
                        loc="left", fontsize=9)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axs[-1].set_xlabel(f"clock time file saved ({t.saved.min():%d %b %Y})")
    axs[0].set_xlim(t.saved.min() - span * 0.04, t.saved.max() + span * 0.06)
    if flags is not None:
        H = fig.get_figheight(); dy = 0.2 / H; y = 0.0
        fig.text(0.01, y, "Timing / name checks" + ("" if flags else ": no flags"), fontsize=10, fontweight="bold", va="top")
        for lv, txt in flags[:30]:
            y -= dy
            fig.text(0.01, y, ("⚠ " if lv == "warning" else "ℹ ") + txt, fontsize=8.5, va="top",
                     color="#b00000" if lv == "warning" else "0.25")
        if len(flags) > 30:
            fig.text(0.01, y - dy, f"… {len(flags) - 30} more in tables/timing_checks.csv", fontsize=8.5, va="top")
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    return fig


def fig2_pipeline(experiment_dir, example_run_id: str, ds: pd.DataFrame, out_png,
                  sig: int = 2, cmap_name: str = "viridis") -> None:
    """Fig 2: analysis pipeline example (step 3 window + step 4 populations)."""
    exp = Path(experiment_dir); cc = lambda c: _conc_color(c, cmap_name)
    amp_col, fwhm_col = f"amp{sig}", f"fwhm{sig}"
    x = pd.read_csv(exp / "runs" / f"run_{example_run_id}" / "tables" / "droplets_clean.csv")
    s = ds.set_index("run_id").loc[example_run_id] if example_run_id in ds["run_id"].values else {}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ev = x[x[amp_col] >= 0.05]
    ax[0].scatter(ev[fwhm_col], ev[amp_col], s=2, color="lightgrey",
                  label="all events (≥ 0.05 V)", rasterized=True)
    for p_, g in x[x["population"] >= 0].groupby("population"):
        ax[0].scatter(g[fwhm_col], g[amp_col], s=2, color=cc(g["concentration"].iloc[0]),
                      rasterized=True)
    # draw window box(es) from cleaning_window.csv
    cw_path = exp / "runs" / f"run_{example_run_id}" / "tables" / "cleaning_window.csv"
    if cw_path.exists():
        cw = pd.read_csv(cw_path)
        for _, wr in cw.iterrows():
            ax[0].plot([wr["lo_us"], wr["hi_us"], wr["hi_us"], wr["lo_us"], wr["lo_us"]],
                       [0.05, 0.05, 15, 15, 0.05], color="k", ls="--", lw=1)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel(f"PMT{sig} FWHM [µs]"); ax[0].set_ylabel(f"PMT{sig} amplitude [V]")
    ax[0].set_title(f"(a) step 3: single-droplet windows – colour = gated populations",
                    loc="left", fontsize=9)
    ax[0].legend(fontsize=8, markerscale=4, loc="lower right")
    bins = np.logspace(np.log10(max(ev[amp_col].min(), 0.3)), np.log10(ev[amp_col].max() + 0.1), 160)
    ax[1].hist(ev[amp_col], bins=bins, color="lightgrey", label="all events")
    for p_, g in x[x["population"] >= 0].groupby("population"):
        c_ = g["concentration"].iloc[0]
        ax[1].hist(g[amp_col], bins=bins, color=cc(c_), label=f"{c_:g}")
    ax[1].set_xscale("log")
    ax[1].set_xlabel(f"PMT{sig} amplitude [V]"); ax[1].set_ylabel("events per bin")
    ax[1].set_title("(b) step 4: KDE peaks → ±15 % gates, matched to concentrations",
                    loc="left", fontsize=9)
    ax[1].legend(fontsize=7, ncol=2)
    thr_str = f"threshold {s.get('threshold_V', '?'):.2f} V / VT baseline {s.get('vt_baseline_V', '?'):.3f} V" \
               if hasattr(s, "get") else ""
    fig.suptitle(f"Fig. 2 – Analysis example: pool {example_run_id} ({thr_str})",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=120); plt.close(fig)


def fig3_results(d: pd.DataFrame, ds: pd.DataFrame, out_png,
                 lc: dict | None = None, cmap_name: str = "viridis") -> None:
    """Fig 3: median amplitude of every population (both amplitude references)."""
    LC = lc or _DEFAULT_LC; cc_flag = lambda rid: ds[ds["run_id"] == rid]["baseline_status"].iloc[0] != "measured" \
                                                   if (ds["run_id"] == rid).any() else False
    unit = d["unit"].iloc[0] if "unit" in d.columns and len(d) else ""
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for col, a, ttl in [
        ("median_thr_rel_V",  ax[0], "(a) threshold-relative – reference for anything involving a mixture/pool"),
        ("median_base_corr_V", ax[1], "(b) above VT baseline – reference for single vs single")]:
        sub = d if col == "median_thr_rel_V" else d[d["kind"] == "single"]
        if col == "median_base_corr_V":
            a.scatter(d["concentration"], d["median_base_corr_V"], color="lightgrey", s=20,
                      zorder=1, label="mixtures / pools (not compared in this reference)")
        for _, r in sub.iterrows():
            mk = {"single": "o", "mixture": "s", "pool": "^"}.get(r["kind"], "o")
            a.scatter(r["concentration"], r[col], marker=mk,
                      color=LC.get(r["loading"], "grey"), edgecolor="k", s=55, zorder=3)
            if col == "median_base_corr_V" and cc_flag(r["run_id"]):
                _ring(a, r["concentration"], r[col])
        a.set_xlabel(f"concentration [{unit}]"); a.set_ylabel("population median [V]")
        a.grid(alpha=.3); a.set_title(ttl, loc="left", fontsize=9)
    for L in sorted(d["loading"].unique()):
        ax[0].scatter([], [], color=LC.get(L, "grey"), label=f"loading {L}")
    for mk_, lab in [("o", "single"), ("s", "mixture"), ("^", "pool")]:
        ax[0].scatter([], [], marker=mk_, color="w", edgecolor="k", label=lab)
    ax[0].legend(fontsize=8, ncol=2)
    ax[1].scatter([], [], s=120, facecolor="none", edgecolor="red", lw=1.4,
                  label="VT baseline inferred / uncertain"); ax[1].legend(fontsize=8)
    n_pops = len(d); n_runs = d["run_id"].nunique()
    fig.suptitle(f"Fig. 3 – Median amplitude of every population ({n_pops} populations, {n_runs} droplets files)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=120); plt.close(fig)


def fig5_quality(ds: pd.DataFrame, sp_df: pd.DataFrame, out_png,
                 signal_pmt: int = 2) -> None:
    """Fig 5: data quality – detection settings and droplet spacing regularity.

    Parameters
    ----------
    sp_df
        ``vt_spacing`` output (columns: ``run_id``, ``gap_cv``).
    """
    def _tmin(t): return int(str(t)[:2]) * 60 + int(str(t)[3:5])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    a = ax[0]; tt = np.array([_tmin(v) for v in ds["time"]])
    ok = (ds["baseline_status"] == "measured").values
    a.scatter(tt, ds["threshold_V"], marker="_", s=300, lw=3, color="k",
              label="threshold ('noise')", zorder=3)
    a.scatter(tt[ok],  ds.loc[ok,  "vt_baseline_V"], marker="s", color="tab:blue",
              edgecolor="k", s=40, label="VT baseline – measured", zorder=3)
    a.scatter(tt[~ok], ds.loc[~ok, "vt_baseline_V"], marker="s", facecolor="w",
              edgecolor="tab:blue", s=40, zorder=3)
    if (~ok).any():
        _ring(a, tt[~ok], ds.loc[~ok, "vt_baseline_V"].values, 150)
        a.scatter([], [], s=120, facecolor="none", edgecolor="red", lw=1.4,
                  label="VT baseline – inferred / uncertain")
    for i, (_, r) in enumerate(ds.iterrows()):
        dx = {"01a": -6, "01b": 6, "02a": -6, "02b": 6, "03a": -6, "03b": 6}.get(r["run_id"], 0)
        a.annotate(r["run_id"], (tt[i], r["vt_baseline_V"]),
                   xytext=(dx, -13), textcoords="offset points", ha="center", fontsize=7,
                   color="red" if r["baseline_status"] != "measured" else "k")
    all_t = list(range(int(tt.min() // 30) * 30, int(tt.max() // 30 + 2) * 30, 30))
    a.set_xticks(all_t); a.set_xticklabels([f"{v // 60}:{v % 60:02d}" for v in all_t])
    a.set_ylim(float(ds["vt_baseline_V"].min()) - 0.15, float(ds["threshold_V"].max()) + 0.25)
    a.set_ylabel(f"PMT{signal_pmt} [V]"); a.grid(alpha=.3); a.legend(fontsize=7, loc="upper right")
    a.set_title("(a) threshold and VT baseline over the day", loc="left", fontsize=9)
    b = ax[1]
    if len(sp_df):
        colors = ["tab:blue" if v < 0.3 else "lightgrey" for v in sp_df["gap_cv"]]
        b.bar(range(len(sp_df)), sp_df["gap_cv"], color=colors, edgecolor="k")
        b.set_xticks(range(len(sp_df))); b.set_xticklabels(sp_df["run_id"], fontsize=8)
        b.set_ylabel("CV of gaps between VT droplets")
        b.set_title("(b) droplet spacing regularity (blue = regular, CV < 0.3)",
                    loc="left", fontsize=9); b.grid(alpha=.3, axis="y")
    fig.suptitle("Fig. 5 – Data quality: detection settings and droplet spacing",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=120); plt.close(fig)


def fig6_suggestions(ds: pd.DataFrame, vt_check: pd.DataFrame,
                     signal_ratio: pd.DataFrame, out_png,
                     lc: dict | None = None) -> None:
    """Fig 6: evidence behind the instrument suggestions."""
    LC = lc or _DEFAULT_LC
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    a = ax[0]
    a.bar(range(len(ds)), ds["thr_minus_base_V"],
          color=["white" if s != "measured" else "tab:blue" for s in ds["baseline_status"]],
          edgecolor=["red" if s != "measured" else "k" for s in ds["baseline_status"]], lw=1.4)
    a.set_xticks(range(len(ds))); a.set_xticklabels(ds["run_id"], fontsize=7, rotation=90)
    a.set_ylabel("threshold − VT baseline [V]")
    a.set_title("(a) threshold height above baseline varied\n→ set threshold relative to baseline",
                loc="left", fontsize=9); a.grid(alpha=.3, axis="y")
    b = ax[1]
    if len(vt_check):
        b.bar(vt_check["run_id"], vt_check["offset_minus_thr_base_V"],
              color=["white" if abs(v) > 0.03 else "tab:blue" for v in vt_check["offset_minus_thr_base_V"]],
              edgecolor=["red" if abs(v) > 0.03 else "k" for v in vt_check["offset_minus_thr_base_V"]], lw=1.4)
        b.axhspan(-0.03, 0.03, color="grey", alpha=.15)
        b.set_ylabel("VT-vs-droplets mismatch [V]")
        b.set_title("(b) VT baseline ≠ baseline during droplets file (red > 0.03 V)\n"
                    "→ record a VT with every droplets file", loc="left", fontsize=9)
        b.grid(alpha=.3, axis="y")
    c = ax[2]
    if len(signal_ratio):
        for L in sorted(signal_ratio["loading"].unique()):
            sub = signal_ratio[(signal_ratio["loading"] == L) & (signal_ratio["kind"] == "single")]
            if len(sub):
                c.scatter([L] * len(sub), sub["ratio_base_corr"],
                          color=LC.get(L, "grey"), edgecolor="k", s=50, zorder=3)
                for _, r in sub.iterrows():
                    if r.get("baseline_status", "measured") != "measured":
                        _ring(c, L, r["ratio_base_corr"])
        c.axhline(1, color="grey", ls="--")
        c.set_ylabel("single-run median / pool (above VT baseline)")
        c.set_title("(c) signal level differs by loading (realignment)\n"
                    "→ reference sample in every loading", loc="left", fontsize=9)
        c.grid(alpha=.3, axis="y")
    fig.suptitle("Fig. 6 – Evidence behind the suggestions",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=120); plt.close(fig)


def fig8_open(mix: pd.DataFrame, pc: pd.DataFrame, sp: pd.DataFrame, out_png,
              pool_ids: list | None = None,
              lc: dict | None = None, cmap_name: str = "viridis") -> None:
    """Fig 8: open questions – composition bias and subpopulations."""
    LC = lc or _DEFAULT_LC; cc = lambda c: _conc_color(c, cmap_name)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    a = ax[0]
    if len(mix):
        xm = np.arange(len(mix)); bw = 0.26
        a.bar(xm - bw, mix["dim_fraction_singles"], bw, color="lightgrey", edgecolor="grey",
              label="singles only")
        a.bar(xm,      mix["dim_fraction_events_reassigned"], bw, color="tab:blue", edgecolor="k",
              label="all events incl. subpop")
        a.bar(xm + bw, mix["dim_fraction_length_weighted"], bw, color="w", edgecolor="k",
              hatch="//", label="length-weighted")
        a.axhline(0.5, color="k", ls="--")
        a.set_xticks(xm)
        a.set_xticklabels([f"{r['run_id']}\n{r['dim_conc']:g}+{r['bright_conc']:g}"
                            for _, r in mix.iterrows()], fontsize=8)
        a.set_ylabel("share of lower-concentration emulsion")
        a.set_ylim(0, 0.75); a.legend(fontsize=7); a.grid(alpha=.3, axis="y")
        a.set_title("(a) mixtures (threshold-relative; expected 0.5)", loc="left", fontsize=9)
    b = ax[1]
    if len(pc) and pool_ids:
        pid = pool_ids[0]
        if f"frac_{pid}" in pc.columns:
            w = float(pc["concentration"].iloc[1] - pc["concentration"].iloc[0]) * 0.4 if len(pc) > 1 else 0.05
            b.bar(pc["concentration"], pc[f"frac_{pid}"], w,
                  color=[cc(c) for c in pc["concentration"]], edgecolor="k")
            b.axhline(1 / len(pc), color="k", ls="--", label="equal share")
            b.set_xlabel("concentration"); b.set_ylabel("fraction of gated singles")
            b.legend(fontsize=8); b.grid(alpha=.3, axis="y")
            b.set_title(f"(b) pool {pid} composition (threshold-relative)", loc="left", fontsize=9)
    c = ax[2]
    if len(sp):
        s1 = sp[sp["kind"] == "single"]
        for _, r in s1.iterrows():
            c.scatter(r["concentration"], 100 * r["subpop_frac"],
                      color=LC.get(r["loading"], "grey"), edgecolor="k", s=55, zorder=3)
            c.annotate(r["run_id"], (r["concentration"], 100 * r["subpop_frac"]),
                       xytext=(4, 3), textcoords="offset points", fontsize=7)
        for L in sorted(s1["loading"].unique()):
            c.scatter([], [], color=LC.get(L, "grey"), label=f"loading {L}")
        c.set_xlabel("concentration"); c.set_ylabel("subpop events [%] (single runs)")
        c.legend(fontsize=8); c.grid(alpha=.3)
        c.set_title("(c) subpopulations of unknown origin", loc="left", fontsize=9)
    fig.suptitle("Fig. 8 – Open questions: composition bias and subpopulations",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(out_png, dpi=120); plt.close(fig)


def fig_tldr(experiment_dir, example_run_id: str, out_png,
             sig: int = 2, cmap_name: str = "viridis") -> None:
    """TL;DR fig page 1: pool histogram + calibration line."""
    cc = lambda c: _conc_color(c, cmap_name)
    amp_col = f"amp{sig}"
    exp = Path(experiment_dir)
    x = pd.read_csv(exp / "runs" / f"run_{example_run_id}" / "tables" / "droplets_clean.csv")
    st = x[x["population"] >= 0].groupby("concentration")[amp_col].agg(["median"])
    k_, b_ = np.polyfit(st.index.values, st["median"].values, 1)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    a = ax[0]; ev = x[x[amp_col] >= 0.05]
    bins = np.logspace(np.log10(max(ev[amp_col].min(), 0.3)), np.log10(ev[amp_col].max() + 0.1), 160)
    a.hist(ev[amp_col], bins=bins, color="lightgrey", label="all detected events")
    for c_, g in x[x["population"] >= 0].groupby("concentration"):
        h = a.hist(g[amp_col], bins=bins, color=cc(c_))
        a.text(float(g[amp_col].median()), h[0].max() * 1.04 + 20,
               f"{c_:g}", ha="center", fontsize=9, fontweight="bold")
    a.set_ylim(0, a.get_ylim()[1] * 1.1); a.set_xscale("log")
    a.set_xlabel("scattering signal per droplet [V]"); a.set_ylabel("number of droplets")
    a.legend(fontsize=8, loc="upper left")
    a.set_title("(a) All concentrations in one sample: each forms its own peak (labels)",
                loc="left", fontsize=10)
    a2 = ax[1]
    a2.scatter(st.index, st["median"], c=[cc(c) for c in st.index], edgecolor="k", s=70, zorder=3)
    xx = np.array([0.0, float(st.index.max()) * 1.05])
    a2.plot(xx, k_ * xx + b_, color="k", lw=1.2, label=f"straight line: {k_:.1f} V per unit")
    a2.set_xlabel("concentration"); a2.set_ylabel("typical signal per droplet [V]")
    a2.legend(fontsize=9, loc="upper left"); a2.grid(alpha=.3)
    a2.set_title("(b) Signal grows in proportion to concentration", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)


def fig_tldr_background(experiment_dir, example_run_id: str, ds: pd.DataFrame,
                        vt_path, out_png,
                        sig: int = 2, snippet_start: int = 2400,
                        snippet_end: int = 15200) -> None:
    """TL;DR fig page 2: VT snippet + baseline drift over the day.

    Parameters
    ----------
    vt_path
        Path to the raw VT file for the example run (the actual VT data file,
        not the pulse table).
    snippet_start, snippet_end
        Sample indices for the VT snippet window.
    """
    def _tmin(t): return int(str(t)[:2]) * 60 + int(str(t)[3:5])
    pmt_col = f"pmt{sig}"
    vt = load_vt(Path(vt_path))
    r10 = ds.set_index("run_id").loc[example_run_id] if example_run_id in ds["run_id"].values else {}
    base = float(r10.get("vt_baseline_V", 0)) if hasattr(r10, "get") else float(r10["vt_baseline_V"])
    thr  = float(r10.get("threshold_V",   0)) if hasattr(r10, "get") else float(r10["threshold_V"])
    i0, i1 = snippet_start, snippet_end
    y = vt[pmt_col].values[i0:i1]; t = (np.arange(i0, i1) - i0) * 5e-3
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    a = ax[0]
    a.plot(t, y, color="tab:blue", lw=0.8, label="detector signal")
    a.axhline(base, color="tab:blue", ls="--", lw=1.2,
              label=f"background (median) = {base:.3f} V")
    a.axhline(thr,  color="k", lw=1.6, label=f"detection threshold = {thr:.2f} V")
    j = int(np.argmax(y[3500:4800]) + 3500) if len(y) > 4800 else int(np.argmax(y))
    pk = y[j]; tj = t[j]
    a.annotate("", xy=(tj + 2.5, pk), xytext=(tj + 2.5, thr),
               arrowprops=dict(arrowstyle="<->", color="k"))
    a.text(tj + 3.2, (pk + thr) / 2,
           f"signal for this droplet\n= peak − threshold ≈ {pk - thr:.1f} V",
           fontsize=8, va="center")
    a.set_xlim(0, t[-1]); a.set_xlabel("time [ms]"); a.set_ylabel(f"PMT{sig} signal [V]")
    a.grid(alpha=.3); a.legend(fontsize=8, loc="upper right")
    a.set_title(f"(c) Example recording (run {example_run_id}): each bump is one droplet",
                loc="left", fontsize=10)
    a3 = ax[1]; tt = np.array([_tmin(v) for v in ds["time"]])
    ok = (ds["baseline_status"] == "measured").values
    a3.scatter(tt, ds["threshold_V"], marker="_", s=250, lw=3, color="k",
               label="detection threshold", zorder=3)
    a3.scatter(tt[ok],  ds.loc[ok,  "vt_baseline_V"], marker="s", s=40,
               color="tab:blue", edgecolor="k", label="background (measured)", zorder=3)
    a3.scatter(tt[~ok], ds.loc[~ok, "vt_baseline_V"], marker="s", s=40,
               facecolor="w", edgecolor="tab:blue", zorder=3)
    if (~ok).any():
        _ring(a3, tt[~ok], ds.loc[~ok, "vt_baseline_V"].values, 130)
        a3.scatter([], [], s=100, facecolor="none", edgecolor="red", lw=1.4,
                   label="background estimated / uncertain")
    if example_run_id in ds["run_id"].values:
        i10 = list(ds["run_id"]).index(example_run_id)
        a3.annotate("example in (c)", (tt[i10], ds.iloc[i10]["vt_baseline_V"]),
                    xytext=(-10, -32), textcoords="offset points", fontsize=8,
                    ha="center", arrowprops=dict(arrowstyle="->", color="grey"))
    all_t = list(range(int(tt.min() // 60) * 60, int(tt.max() // 60 + 2) * 60, 60))
    a3.set_xticks(all_t); a3.set_xticklabels([f"{v // 60}:00" for v in all_t])
    a3.set_ylim(float(ds["vt_baseline_V"].min()) - 0.15, float(ds["threshold_V"].max()) + 0.25)
    a3.set_xlabel("time of day"); a3.set_ylabel(f"PMT{sig} signal [V]")
    a3.grid(alpha=.3); a3.legend(fontsize=7.5, loc="upper right")
    a3.set_title("(d) Background drifted over the experiment at constant settings",
                 loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)


def make_summary_figures(experiment_dir, out_dir,
                         d: pd.DataFrame, ds: pd.DataFrame, rc: pd.DataFrame,
                         status_map: dict,
                         vt_check: pd.DataFrame,
                         signal_ratio: pd.DataFrame,
                         mix: pd.DataFrame,
                         pc: pd.DataFrame,
                         sp: pd.DataFrame,
                         pool_ids: list,
                         example_run_id: str,
                         data_root=None,
                         vt_file_name: str | None = None,
                         lc: dict | None = None,
                         sig: int = 2,
                         cmap_name: str = "viridis") -> list:
    """Generate all summary figures and return a list of paths written.

    Calls fig0_goals, fig1_design, fig2_pipeline, fig3_results, fig5_quality,
    fig6_suggestions, fig8_open, fig_tldr, and fig_tldr_background.

    Parameters
    ----------
    experiment_dir
        The ``<experiment>`` folder.
    out_dir
        Output directory for the PNG files (created if absent).
    d
        ``collect_populations`` output (with ``baseline_status`` from
        ``annotate_baseline_status``).
    ds
        ``detection_settings_table`` output.
    rc
        ``runs.csv`` as a DataFrame with ``run_id`` as index.
    status_map
        ``baseline_status_map`` output.
    vt_check
        ``vt_amplitude_check`` output.
    signal_ratio
        ``signal_ratio_to_pool`` output.
    mix
        ``mixture_composition`` output.
    pc
        ``pool_composition`` output.
    sp
        ``subpop_fractions`` output.
    pool_ids
        Run IDs of pool runs (for fig0, fig8).
    example_run_id
        Run to use for fig2 and fig_tldr (should be a pool run with many populations).
    data_root
        Root of ``FADS_data/`` (required only when *vt_file_name* is set).
    vt_file_name
        Name of the raw VT file for *example_run_id* inside the experiment's
        raw-data folder (e.g. ``'VT 10 0.5mgml'``).  Pass this to generate
        ``fig_tldr_background``.
    lc
        Loading → colour dict.  Defaults to ``_DEFAULT_LC``.
    sig
        Signal PMT.
    cmap_name
        Colour map name for concentration colour coding.
    """
    exp = Path(experiment_dir); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    sp_df = vt_spacing(exp, [r for r in d["run_id"].unique() if
                              (exp / "runs" / f"run_{r}" / "cache" / "vt_pulses.csv").exists()],
                       rc)
    written = []
    tasks = [
        ("fig0_goals.png",          lambda p: fig0_goals(exp, pool_ids, ds, p, sig, cmap_name)),
        ("fig1_design.png",         lambda p: fig1_design(rc, p, lc, cmap_name)),
        ("fig2_pipeline.png",       lambda p: fig2_pipeline(exp, example_run_id, ds, p, sig, cmap_name)),
        ("fig3_results.png",        lambda p: fig3_results(d, ds, p, lc, cmap_name)),
        ("fig5_quality.png",        lambda p: fig5_quality(ds, sp_df, p, sig)),
        ("fig6_suggestions.png",    lambda p: fig6_suggestions(ds, vt_check, signal_ratio, p, lc)),
        ("fig8_open_questions.png", lambda p: fig8_open(mix, pc, sp, p, pool_ids, lc, cmap_name)),
        ("fig_tldr.png",            lambda p: fig_tldr(exp, example_run_id, p, sig, cmap_name)),
    ]
    for name, fn in tasks:
        p = out / name
        try:
            fn(p); written.append(p)
        except Exception as e:
            print(f"WARNING: {name} failed: {e}")
    if vt_file_name and data_root:
        exp_name = exp.name
        vt_path = Path(data_root) / exp_name / vt_file_name
        if not vt_path.exists():
            # try without subdirectory
            vt_path = Path(data_root) / vt_file_name
        if vt_path.exists():
            p = out / "fig_tldr_background.png"
            try:
                fig_tldr_background(exp, example_run_id, ds, vt_path, p, sig)
                written.append(p)
            except Exception as e:
                print(f"WARNING: fig_tldr_background failed: {e}")
        else:
            print(f"WARNING: VT file not found for fig_tldr_background: {vt_path}")
    return written


# =============================================================================
#  Standard readouts (since 0.4.0; ported from 261201 07_day1_vs_day2: compare_days.py A,
#  snr.py, noise_in_amplitude.py, baseline.py). Per-recording functions take data; the
#  experiment-level wrappers take explicit run lists (no hidden globals).
# =============================================================================
def _run_tables(experiment_dir, rid):
    return Path(experiment_dir) / "runs" / f"run_{rid}" / "tables"


def _qc_row(experiment_dir, rid):
    return pd.read_csv(_run_tables(experiment_dir, rid) / "qc_summary.csv").iloc[0]


def _pops(experiment_dir, rid):
    p = pd.read_csv(_run_tables(experiment_dir, rid) / "populations_summary.csv")
    return p[p.population >= 0].sort_values("concentration")


# --- drift inside a droplets file ------------------------------------------------------------
def drift_in_recording(d: pd.DataFrame, sig: int = 2, n_chunks: int = 8, min_n: int = 20,
                       fit_min_conc: float = 0.2, min_fit_pops: int = 4, min_chunks_own: int = 6):
    """Drift inside one droplets file (no timestamps → events split into `n_chunks` by order in the file).

    Per chunk: median of each gated single population minus its overall median (populations with ≥ `min_n`
    singles in the chunk); common offset = median of these. With ≥ `min_fit_pops` populations at
    ≥ `fit_min_conc`: deviation = additive + multiplicative × overall median (fixed threshold: a baseline
    shift is additive, a gain/laser change multiplicative). Per population its own shift = max − min of its
    chunk medians (≥ `min_chunks_own` chunks), in V and % of its median.

    Parameters: `d` = droplets_clean.csv of a run (class, population, concentration, amp{sig}).
    Returns (chunks DataFrame, summary dict) or (None, None) when there are < n_chunks × min_n gated singles.
    """
    a = f"amp{sig}"
    if len(d) < n_chunks * min_n:
        return None, None
    d = d.copy(); d["chunk"] = pd.qcut(np.arange(len(d)), n_chunks, labels=False)
    g = d[(d["class"] == "single") & (d.population >= 0)]
    if len(g) < n_chunks * min_n:
        return None, None
    overall = g.groupby("concentration")[a].median()
    med = g.groupby(["concentration", "chunk"])[a].agg(["median", "size"])
    rows, offs = [], []
    for ch in range(n_chunks):
        dv = {c: med.loc[(c, ch), "median"] - overall[c] for c in overall.index
              if (c, ch) in med.index and med.loc[(c, ch), "size"] >= min_n}
        off = float(np.median(list(dv.values()))) if dv else np.nan
        row = dict(chunk=ch + 1, n_gated=int((g.chunk == ch).sum()),
                   noise_fraction=round(float((d.loc[d.chunk == ch, "class"] == "noise").mean()), 3), offset_mV=round(off * 1000, 1))
        fc = [c for c in dv if c >= fit_min_conc]
        if len(fc) >= min_fit_pops:
            sl, ic = np.polyfit([overall[c] for c in fc], [dv[c] for c in fc], 1)
            row.update(additive_mV=round(ic * 1000, 1), multiplicative_pct=round(sl * 100, 2))
        row.update({f"dev_{c:g}_mV": round(v * 1000, 1) for c, v in dv.items()})
        rows.append(row); offs.append(off)
    offs = np.array(offs)
    own = {}
    for c in overall.index:
        mc = med.loc[c]; mc = mc[mc["size"] >= min_n]["median"]
        if len(mc) >= min_chunks_own:
            own[c] = (mc.max() - mc.min(), (mc.max() - mc.min()) / overall[c] * 100)
    cd, cb = (min(own), max(own)) if own else (np.nan, np.nan)
    summ = dict(concentrations=",".join(f"{c:g}" for c in overall.index), n_gated=len(g),
                common_offset_p2p_mV=round((np.nanmax(offs) - np.nanmin(offs)) * 1000, 1),
                dimmest_conc=cd, dimmest_shift_mV=round(own[cd][0] * 1000, 1) if own else np.nan,
                dimmest_shift_pct=round(own[cd][1], 1) if own else np.nan,
                brightest_conc=cb, brightest_shift_mV=round(own[cb][0] * 1000, 1) if own else np.nan,
                brightest_shift_pct=round(own[cb][1], 1) if own else np.nan,
                noise_first_last_chunk=f"{rows[0]['noise_fraction']:.2f} -> {rows[-1]['noise_fraction']:.2f}")
    return pd.DataFrame(rows), summ


def drift_within_recordings(experiment_dir, pool_ids: list, sig: int = 2, **kw):
    """drift_in_recording for every run with droplets_clean.csv + populations_summary.csv.
    kind = pool (run in `pool_ids`) / mixture (2 populations) / single. Returns (summary, chunks)."""
    summ, chunks = [], []
    for rd in sorted((Path(experiment_dir) / "runs").glob("run_*")):
        rid = rd.name[4:]
        if not ((rd / "tables" / "droplets_clean.csv").exists() and (rd / "tables" / "populations_summary.csv").exists()):
            continue
        ch, s = drift_in_recording(pd.read_csv(rd / "tables" / "droplets_clean.csv"), sig=sig, **kw)
        if ch is None:
            continue
        npop = len(s["concentrations"].split(","))
        summ.append(dict(run_id=rid, kind="pool" if rid in pool_ids else ("mixture" if npop == 2 else "single"), **s))
        chunks.append(ch.assign(run_id=rid))
    chunks = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    if len(chunks):
        chunks = chunks[["run_id"] + [c for c in chunks.columns if c != "run_id"]]
    return pd.DataFrame(summ), chunks


# --- signal-to-noise ------------------------------------------------------------------------
def snr_per_population(pops: pd.DataFrame, threshold_V: float, baseline_V: float, noise_sd_V: float) -> pd.DataFrame:
    """SNR per population of one droplets file: signal above baseline = median threshold-relative amplitude
    + threshold − VT baseline; noise = VT noise SD (per 5 µs sample). Also droplet SD, CV, the CV floor set
    by noise (1/SNR) and the upper bound of the noise share of the droplet variance ((noise / droplet SD)²;
    an upper bound because how much per-sample noise reaches the amplitude depends on the FPGA – raw maximum,
    see noise_in_amplitude). Needs a known threshold."""
    rows = []
    for p in pops.itertuples():
        s = p.amp_median_V + threshold_V - baseline_V
        sd = p.amp_median_V * p.amp_cv_pct / 100
        rows.append(dict(concentration=p.concentration, n=p.n, signal_above_base_V=round(s, 4),
                         noise_sd_mV=round(noise_sd_V * 1000, 2), snr=round(s / noise_sd_V, 1),
                         droplet_sd_mV=round(sd * 1000, 1), droplet_sd_over_noise=round(sd / noise_sd_V, 2),
                         cv_pct=round(p.amp_cv_pct, 2), noise_cv_floor_pct=round(noise_sd_V / s * 100, 2),
                         max_noise_share_of_variance_pct=round((noise_sd_V / sd) ** 2 * 100, 1)))
    return pd.DataFrame(rows)


def snr_droplets(experiment_dir, ds: pd.DataFrame) -> pd.DataFrame:
    """snr_per_population for every run of the detection-settings table `ds` (step 6:
    detection_settings_table) with a known threshold; noise SD from the qc_summary of its VT run (`vt_from`)."""
    rows = []
    for r in ds.itertuples():
        if not (r.threshold_V == r.threshold_V):
            continue
        q = _qc_row(experiment_dir, r.vt_from)
        t = snr_per_population(_pops(experiment_dir, r.run_id), r.threshold_V, r.vt_baseline_V, q.noise_sd_V)
        t.insert(0, "run_id", r.run_id)
        t["baseline_status"] = r.baseline_status
        t["threshold_source"] = getattr(r, "threshold_source", "metadata")
        rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def snr_vt(pulses: pd.DataFrame, pops: pd.DataFrame, noise_sd_V: float, expected_above_base: pd.Series | None = None,
           fwhm_min_us: float = 300, min_pulses: int = 30, mode_bw: float = 0.1, mode_tol: float = 1.25,
           pool_tol: float = 1.08, min_per_pop: int = 5) -> pd.DataFrame:
    """Threshold-free SNR from VT pulses (peak above baseline / noise SD), droplet-like pulses (FWHM > fwhm_min_us).
    Single-population run: pulses within ×/÷ mode_tol of the KDE mode of log amplitude. Multi-population run:
    give `expected_above_base` (concentration → V, e.g. snr_per_population signal_above_base_V); pulses
    assigned to the nearest expected value within ×/÷ pool_tol. Empty when < min_pulses pulses."""
    pl = pulses[pulses.fwhm_us > fwhm_min_us]; rows = []
    if len(pl) < min_pulses:
        return pd.DataFrame()
    if len(pops) == 1:
        la = np.log(pl.amp_V.values); gg = np.linspace(la.min(), la.max(), 800)
        mode = np.exp(gg[np.argmax(gaussian_kde(la, mode_bw)(gg))])
        v = pl.amp_V[(pl.amp_V > mode / mode_tol) & (pl.amp_V < mode * mode_tol)]
        rows.append(dict(concentration=pops.concentration.iloc[0], n_vt=len(v), vt_peak_V=round(float(v.median()), 4),
                         noise_sd_mV=round(noise_sd_V * 1000, 2), snr_vt=round(float(v.median()) / noise_sd_V, 1)))
    elif expected_above_base is not None and len(expected_above_base):
        a = pl.amp_V.values; dist = np.abs(np.log(a[:, None] / expected_above_base.values[None, :]))
        j = dist.argmin(1); ok = dist.min(1) < np.log(pool_tol)
        for i, c in enumerate(expected_above_base.index):
            v = a[ok & (j == i)]
            if len(v) >= min_per_pop:
                rows.append(dict(concentration=c, n_vt=len(v), vt_peak_V=round(float(np.median(v)), 4),
                                 noise_sd_mV=round(noise_sd_V * 1000, 2), snr_vt=round(float(np.median(v)) / noise_sd_V, 1)))
    return pd.DataFrame(rows)


def snr_vt_table(experiment_dir, multi_ids: list, snr_df: pd.DataFrame, **kw) -> pd.DataFrame:
    """snr_vt for every run with its own VT pulses (cache/vt_pulses.csv) and populations: single-population runs
    always; multi-population runs only if listed in `multi_ids` and present in `snr_df` (expected values).
    Clogged VTs (file name contains 'CLOG') are skipped."""
    out = []
    for rd in sorted((Path(experiment_dir) / "runs").glob("run_*")):
        rid = rd.name[4:]
        if not ((rd / "cache" / "vt_pulses.csv").exists() and (rd / "tables" / "populations_summary.csv").exists()):
            continue
        try:
            vp = Run(rd).vt_path
        except Exception:
            continue
        if "CLOG" in str(vp):
            continue
        pl = pd.read_csv(rd / "cache" / "vt_pulses.csv"); q = _qc_row(experiment_dir, rid); P = _pops(experiment_dir, rid)
        exp_ = None
        if len(P) > 1:
            if rid not in multi_ids or not len(snr_df):
                continue
            exp_ = snr_df[snr_df.run_id == rid].set_index("concentration").signal_above_base_V
        t = snr_vt(pl, P, q.noise_sd_V, exp_, **kw)
        if len(t):
            t.insert(0, "run_id", rid); out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def pool_sensitivity(pops: pd.DataFrame, noise_sd_V: float, snr_rows: pd.DataFrame) -> dict:
    """Sensitivity of a pool calibration: slope k (linear fit of median amplitude vs concentration, V per unit),
    k / noise SD (per unit) and c(3σ) = 3 · noise SD / k (concentration whose signal equals 3× the noise),
    SNR at the lowest and highest concentration (from snr_per_population rows of the same run)."""
    k = np.polyfit(pops.concentration, pops.amp_median_V, 1)[0]
    s = snr_rows.sort_values("concentration")
    return dict(k_V_per_conc=round(k, 3), noise_sd_mV=round(noise_sd_V * 1000, 2), k_over_noise_per_conc=round(k / noise_sd_V, 0),
                c_3sigma=3 * noise_sd_V / k, snr_at_min_conc=s.snr.iloc[0], snr_at_max_conc=s.snr.iloc[-1],
                min_conc=s.concentration.iloc[0], max_conc=s.concentration.iloc[-1])


# --- detector noise in the raw-maximum amplitude ----------------------------------------------
def _moving_average(y, k):
    c = np.cumsum(np.r_[0, y]); out = (c[k:] - c[:-k]) / k
    return np.r_[np.full(k // 2, out[0]), out, np.full(len(y) - len(out) - k // 2, out[-1])]


def noise_in_amplitude(x, baseline_V: float, expected_above_base: pd.Series, droplet_sd_V: pd.Series, cv_pct: pd.Series,
                       rng, nrep: int = 200, windows_us=(100, 200), sampling_us: float = 5.0, margin_samples: int = 200,
                       fwhm_min_us: float = 300, pool_tol: float = 1.08, main_window_us: int = 200) -> pd.DataFrame:
    """How much detector noise reaches the droplet amplitude when the FPGA takes the RAW MAXIMUM (Paweł 2026-12-02).

    From the run's VT only: droplet-like pulses assigned to the nearest expected population (×/÷ pool_tol);
    noise-free shape = moving average of the pulse (`windows_us`); real noise = pulse-free stretches of the same
    VT (outside pulses ± margin_samples, within ±0.1 V of the baseline) cut to the pulse length; for each pulse
    `nrep` noise stretches are added and the raw maximum taken: bias = mean(max(shape+noise) − max(shape)),
    spread = SD. Noise share of the droplet variance = spread² / droplet SD². `rng`: numpy Generator (pass the
    same one through several runs to reproduce a sequence). Columns for `main_window_us` unsuffixed, others
    suffixed _ma<window>."""
    x = np.asarray(x, np.float64); y = x - baseline_V
    n0 = vt_noise_sd(x, baseline_V); pl = segment_vt(x, baseline_V, level=max(0.03, 5 * n0), sampling_us=sampling_us)
    keep = np.ones(len(x), bool)
    for a_, e_ in zip(pl.start.astype(int), pl.end.astype(int)):
        keep[max(a_ - margin_samples, 0):e_ + margin_samples] = False
    keep &= np.abs(y) < 0.1
    idx = np.flatnonzero(np.diff(np.r_[0, keep.astype(int), 0])); free = list(zip(idx[::2], idx[1::2]))
    big = pl[pl.fwhm_us > fwhm_min_us]; a = big.amp_V.values
    dist = np.abs(np.log(a[:, None] / expected_above_base.values[None, :])); j = dist.argmin(1); ok = dist.min(1) < np.log(pool_tol)
    wins = [(w, int(round(w / sampling_us))) for w in windows_us]
    rows = []
    for i, c in enumerate(expected_above_base.index):
        sel = big[ok & (j == i)]; res = {w: [] for w, _ in wins}
        for st, en in zip(sel.start.astype(int), sel.end.astype(int)):
            seg = y[st:en]; L = len(seg)
            cand = [(f0, f1) for f0, f1 in free if f1 - f0 >= L]
            if not cand:
                continue
            for w, k in wins:
                shape = _moving_average(seg, k); m0 = shape.max(); dd = []
                for _ in range(nrep):
                    f0, f1 = cand[rng.integers(len(cand))]; o = rng.integers(f0, f1 - L + 1)
                    nz = y[o:o + L] - np.median(y[o:o + L])
                    dd.append((shape + nz).max() - m0)
                res[w].append(dd)
        if not res[main_window_us]:
            continue
        sd_drop = float(droplet_sd_V[c]); row = dict(concentration=c, n_pulses=len(res[main_window_us]), noise_sd_mV=round(n0 * 1000, 2))
        dm = np.concatenate(res[main_window_us])
        for w, _ in wins:
            dw = np.concatenate(res[w]); sfx = "" if w == main_window_us else f"_ma{w}"
            row[f"amp_noise_bias_mV{sfx}"] = round(dw.mean() * 1000, 1); row[f"amp_noise_sd_mV{sfx}"] = round(dw.std() * 1000, 1)
        row["droplet_sd_mV"] = round(sd_drop * 1000, 1)
        for w, _ in wins:
            dw = np.concatenate(res[w]); sfx = "" if w == main_window_us else f"_ma{w}"
            row[f"noise_share_of_variance_pct{sfx}"] = round((dw.std() / sd_drop) ** 2 * 100, 1)
        row["cv_pct"] = cv_pct[c]
        row["cv_without_noise_pct"] = round(cv_pct[c] * np.sqrt(max(1 - (dm.std() / sd_drop) ** 2, 0)), 2)
        rows.append(row)
    return pd.DataFrame(rows)


# --- background level --------------------------------------------------------------------
def vt_background(x, sampling_us: float = 5.0, margin_samples: int = 200, window_V: float = 0.1,
                  n_seg: int = 10, pct: float = 20) -> dict:
    """Baseline level and fluctuations of one VT: pulse-free samples = outside every pulse (segment_vt at
    5× noise SD) ± margin_samples and within ±window_V of the median. baseline = median of the trace; noise SD
    (robust) and peak-to-peak (99.9th − 0.1th percentile) of the pulse-free samples; wander = range of the
    pct-th percentile over n_seg segments (step 2a gives the finer trend / slow / fast split)."""
    x = np.asarray(x, np.float64); b = float(np.median(x))
    n0 = vt_noise_sd(x, b); pl = segment_vt(x, b, level=max(0.03, 5 * n0), sampling_us=sampling_us)
    keep = np.ones(len(x), bool)
    for a_, e_ in zip(pl.start.astype(int), pl.end.astype(int)):
        keep[max(a_ - margin_samples, 0):e_ + margin_samples] = False
    q = x[keep & (np.abs(x - b) < window_V)]
    seg = np.array([np.percentile(s, pct) for s in np.array_split(x, n_seg)])
    return dict(baseline_V=round(b, 4), noise_sd_mV=round(1.4826 * np.median(np.abs(q - np.median(q))) * 1000, 2),
                p2p_noise_mV=round((np.percentile(q, 99.9) - np.percentile(q, 0.1)) * 1000, 1),
                wander_mV=round((seg.max() - seg.min()) * 1000, 1), duration_s=round(len(x) * sampling_us * 1e-6, 2),
                pulse_free_fraction=round(float(keep.mean()), 3))


def vt_background_table(experiment_dir, sig: int = 2) -> pd.DataFrame:
    """vt_background for every distinct VT file of the experiment's runs (first run using it), with the
    file save time (local) and a 'clogged' mark (file name contains 'CLOG')."""
    import os
    rows, seen = [], set()
    for rd in sorted((Path(experiment_dir) / "runs").glob("run_*")):
        try:
            r = Run(rd); vp = r.vt_path
        except Exception:
            continue
        if vp is None or not Path(vp).exists() or Path(vp).name in seen:
            continue
        seen.add(Path(vp).name)
        x = load_vt(vp, r.p.get("sampling_us", 5.0))[f"pmt{sig}"].to_numpy(np.float64)
        t = pd.Timestamp(os.path.getmtime(vp), unit="s", tz="UTC").tz_convert("Europe/Warsaw").tz_localize(None).strftime("%H:%M:%S")
        rows.append(dict(run_id=rd.name[4:], vt_file=Path(vp).name, vt_time=t, **vt_background(x, r.p.get("sampling_us", 5.0)),
                         clogged="CLOG" in Path(vp).name))
    return pd.DataFrame(rows)


def signal_to_background(snr_rows: pd.DataFrame, baseline_V: float, dark_level_V: float | None = None) -> pd.DataFrame:
    """Signal above baseline / baseline level per population (snr_per_population rows of one run). The recorded
    baseline includes the electronic (dark) offset; with a laser-off level (step 2a dark_level_V) also signal /
    optical background (baseline − dark)."""
    s = snr_rows[["concentration", "signal_above_base_V", "snr"]].copy()
    s["baseline_V"] = baseline_V; s["signal_to_background"] = (s.signal_above_base_V / baseline_V).round(3)
    if dark_level_V is not None and dark_level_V == dark_level_V:
        s["optical_background_V"] = round(baseline_V - dark_level_V, 4)
        s["signal_to_optical_background"] = (s.signal_above_base_V / s.optical_background_V).round(3)
    return s


def step5_readouts(run: Run, d: pd.DataFrame, pops_tbl: pd.DataFrame):
    """Per-run standard readouts for step 5 (since 0.4.0): drift inside the droplets file, SNR per population
    (droplets file – needs a known threshold and the run's own VT; VT pulses – threshold-free), signal-to-background
    (+ optical background with a step 2a laser-off level). Writes tables/drift_chunks.csv, drift_summary.csv,
    snr_droplets.csv, snr_vt.csv, signal_to_background.csv. Nothing is assumed: missing inputs → 'not available'.
    Baseline status (measured / inferred / uncertain) is decided in step 6; step 5 uses the run's own VT baseline."""
    sig, rid = run.sig, run.run_id
    out, notes = dict(drift_chunks=None, drift=None, snr=pd.DataFrame(), snr_vt=pd.DataFrame(), s2b=pd.DataFrame()), []
    ch, sm = drift_in_recording(d, sig)
    if ch is not None:
        ch.insert(0, "run_id", rid); ch.to_csv(run.table("drift_chunks.csv"), index=False)
        pd.DataFrame([dict(run_id=rid, **sm)]).to_csv(run.table("drift_summary.csv"), index=False)
        out["drift_chunks"], out["drift"] = ch, sm
    else:
        notes.append(("info", "drift inside the recording not computed: fewer than 8 × 20 gated singles"))
    P = pops_tbl[pops_tbl["population"] >= 0].sort_values("concentration")
    qf = run.table("qc_summary.csv")
    q = pd.read_csv(qf).iloc[0] if qf.exists() else None
    base = float(q["baseline_V"]) if q is not None and "baseline_V" in q and q["baseline_V"] == q["baseline_V"] else np.nan
    noise = float(q["noise_sd_V"]) if q is not None and "noise_sd_V" in q and q["noise_sd_V"] == q["noise_sd_V"] else np.nan
    if not len(P):
        notes.append(("info", "no identified populations – SNR not computed"))
        return out, notes
    if noise != noise:
        notes.append(("info", "no VT for this run – SNR not available in step 5 (step 6 can use another run's VT)"))
        return out, notes
    if run.threshold is None:
        notes.append(("info", "threshold unknown – SNR from the droplets file and signal-to-background not available (VT-pulse SNR only)"))
    else:
        s = snr_per_population(P, run.threshold, base, noise)
        s.insert(0, "run_id", rid)
        s["threshold_source"] = run.threshold_source; s["baseline_source"] = q.get("baseline_source", "VT")
        s.to_csv(run.table("snr_droplets.csv"), index=False); out["snr"] = s
        dark = np.nan
        br = run.table("baseline_run.csv")
        if br.exists():
            b2a = pd.read_csv(br).iloc[0]; dark = b2a.get("dark_level_V", np.nan)
        sb = signal_to_background(s, base, dark if dark == dark else None)
        sb.insert(0, "run_id", rid); sb.to_csv(run.table("signal_to_background.csv"), index=False); out["s2b"] = sb
    pc = run.dir / "cache" / "vt_pulses.csv"
    if pc.exists():
        exp_ = out["snr"].set_index("concentration").signal_above_base_V if len(out["snr"]) else None
        if len(P) > 1 and exp_ is None:
            notes.append(("info", "VT-pulse SNR for a multi-population run needs the expected signals (known threshold) – not computed"))
        else:
            v = snr_vt(pd.read_csv(pc), P, noise, exp_)
            if len(v):
                v.insert(0, "run_id", rid); v.to_csv(run.table("snr_vt.csv"), index=False); out["snr_vt"] = v
    return out, notes


def _plot_step5_readouts(fig, gs_row, run: Run, ro: dict, pops_tbl: pd.DataFrame, unit: str):
    """Step 5 readout row: (a) drift per chunk, (b) SNR per population, (c) readout table."""
    P = pops_tbl[pops_tbl["population"] >= 0].sort_values("concentration")
    colors = {float(r.concentration): POP_COLORS[int(r.population) % 10] for r in P.itertuples()}
    ax = fig.add_subplot(gs_row[0]); ch = ro["drift_chunks"]
    if ch is not None:
        for c, col in colors.items():
            k = f"dev_{c:g}_mV"
            if k in ch:
                ax.plot(ch["chunk"], ch[k], "-o", ms=3, color=col, label=f"{c:g} {unit}")
        ax.plot(ch["chunk"], ch["offset_mV"], "k--", lw=2, label="common offset")
        ax.axhline(0, color="0.3", lw=0.8); ax.legend(fontsize=7, ncol=2)
        s = ro["drift"]
        ax.set_title(f"(a) drift inside the recording – common offset {s['common_offset_p2p_mV']:.0f} mV p2p; "
                     f"dimmest shift {s['dimmest_shift_pct']:.1f} %", loc="left", fontsize=10)
    else:
        ax.set_axis_off(); ax.text(0.5, 0.5, "drift not computed\n(fewer than 8 × 20 gated singles)", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(a) drift inside the recording", loc="left", fontsize=10)
    ax.set_xlabel("chunk of the droplets file (event order, 1/8 each)"); ax.set_ylabel("median − overall median [mV]")
    ax = fig.add_subplot(gs_row[1]); s, v = ro["snr"], ro["snr_vt"]
    if len(s) or len(v):
        if len(s):
            ax.bar(np.arange(len(s)), s["snr"], color=[colors.get(float(c), "0.5") for c in s["concentration"]], alpha=0.85, label="droplets file")
            xs = {float(c): i for i, c in enumerate(s["concentration"])}
        else:
            xs = {float(c): i for i, c in enumerate(P["concentration"])}
        if len(v):
            ax.scatter([xs.get(float(c), np.nan) for c in v["concentration"]], v["snr_vt"], marker="x", s=60, color="k", zorder=3, label="VT pulses (threshold-free)")
        ax.set_xticks(list(xs.values())); ax.set_xticklabels([f"{c:g}" for c in xs]); ax.set_yscale("log")
        ax.set_xlabel(f"concentration [{unit}]"); ax.set_ylabel("SNR = signal above baseline / noise SD"); ax.legend(fontsize=8)
        src = f" (threshold {run.threshold_source})" if len(s) else " (threshold unknown: VT only)"
        ax.set_title("(b) signal-to-noise per population" + src, loc="left", fontsize=10)
    else:
        ax.set_axis_off(); ax.text(0.5, 0.5, "SNR not available\n(see flags)", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(b) signal-to-noise per population", loc="left", fontsize=10)
    ax = fig.add_subplot(gs_row[2]); ax.set_axis_off()
    lines = [f"{'conc':>6s} {'signal V':>9s} {'SNR':>7s} {'SNR VT':>7s} {'CV %':>6s} {'floor %':>8s} {'S/B':>6s}"]
    sv = v.set_index("concentration")["snr_vt"] if len(v) else pd.Series(dtype=float)
    sb = ro["s2b"].set_index("concentration") if len(ro["s2b"]) else None
    for r in P.itertuples():
        c = float(r.concentration); rr = s[s.concentration == c].iloc[0] if len(s) and (s.concentration == c).any() else None
        f_ = lambda x, fmt: (fmt.format(x) if x is not None and x == x else "n/a")
        lines.append(f"{c:>6g} {f_(rr.signal_above_base_V if rr is not None else None, '{:.3f}'):>9s} {f_(rr.snr if rr is not None else None, '{:.1f}'):>7s} "
                     f"{f_(sv.get(c), '{:.1f}'):>7s} {r.amp_cv_pct:>6.2f} {f_(rr.noise_cv_floor_pct if rr is not None else None, '{:.2f}'):>8s} "
                     f"{f_(sb.loc[c, 'signal_to_background'] if sb is not None and c in sb.index else None, '{:.2f}'):>6s}")
    ax.text(0, 1, "(c) readouts per population\n\n" + "\n".join(lines) +
            "\n\nsignal = above VT baseline; noise = VT noise SD per sample;\nfloor = CV from noise alone (1/SNR); S/B = signal / baseline level"
            + ("\noptical S/B (baseline − laser off) in signal_to_background.csv" if sb is not None and "signal_to_optical_background" in sb else ""),
            va="top", family="DejaVu Sans Mono", fontsize=9, transform=ax.transAxes)


def run_step6_readouts(experiment_dir, ds: pd.DataFrame, pool_ids: list, out_dir, sig: int = 2, seed: int = 1,
                       exp_label: str = "", unit: str = "mg/mL", show: bool = False) -> dict:
    """Step 6C – standard readouts across the runs of one experiment (since 0.4.0).

    ds: detection_settings_table (step 6A: run_id, vt_from, threshold_V, vt_baseline_V, baseline_status, …).
    pool_ids: pool runs (drift kind; pool sensitivity and noise in amplitude). seed: each pool's noise_in_amplitude
    gets its own numpy Generator default_rng(seed), so its result does not depend on which other pools are listed. Writes into out_dir/tables: snr_all_runs.csv, snr_vt_all_runs.csv,
    drift_within_recordings.csv, drift_chunks.csv, pool_sensitivity.csv, noise_in_amplitude.csv,
    vt_background.csv, signal_to_background_pools.csv; out_dir/step6c_readouts_checkpoint.png and step6c_summary.md."""
    exp = Path(experiment_dir); out = Path(out_dir); T = out / "tables"; T.mkdir(parents=True, exist_ok=True)
    notes = []
    snr = snr_droplets(exp, ds); snr.to_csv(T / "snr_all_runs.csv", index=False)
    vts = snr_vt_table(exp, pool_ids, snr); vts.to_csv(T / "snr_vt_all_runs.csv", index=False)
    dsum, dch = drift_within_recordings(exp, pool_ids, sig=sig)
    dsum.to_csv(T / "drift_within_recordings.csv", index=False); dch.to_csv(T / "drift_chunks.csv", index=False)
    sens, nia, sb = [], [], []
    bg = vt_background_table(exp, sig); bg.to_csv(T / "vt_background.csv", index=False)
    for pid in pool_ids:
        s = snr[snr.run_id == pid] if len(snr) else snr
        if not len(s):
            notes.append(("info", f"pool {pid}: threshold unknown or no VT – sensitivity, noise in amplitude and S/B not available")); continue
        vf = ds.set_index("run_id").loc[pid, "vt_from"]; q = _qc_row(exp, vf)
        r = pool_sensitivity(_pops(exp, pid), q.noise_sd_V, s); sens.append(dict(pool=pid, vt_from=vf, **r))
        rd = exp / "runs" / f"run_{vf}"
        try:
            x = load_vt(Run(rd).vt_path)[f"pmt{sig}"].to_numpy(np.float64)
            si = s.set_index("concentration")
            nia.append(noise_in_amplitude(x, q.baseline_V, si.signal_above_base_V, si.droplet_sd_mV / 1000, si.cv_pct,
                                          np.random.default_rng(seed)).assign(pool=pid))
        except Exception as e:
            notes.append(("info", f"pool {pid}: noise in amplitude not computed ({e})"))
        dark = np.nan
        br = rd / "tables" / "baseline_run.csv"
        if br.exists():
            dark = pd.read_csv(br).iloc[0].get("dark_level_V", np.nan)
        base = float(ds.set_index("run_id").loc[pid, "vt_baseline_V"])
        sb.append(signal_to_background(s, base, dark if dark == dark else None).assign(pool=pid))
    sens = pd.DataFrame(sens); nia = pd.concat(nia, ignore_index=True) if nia else pd.DataFrame()
    sb = pd.concat(sb, ignore_index=True) if sb else pd.DataFrame()
    sens.to_csv(T / "pool_sensitivity.csv", index=False); nia.to_csv(T / "noise_in_amplitude.csv", index=False)
    sb.to_csv(T / "signal_to_background_pools.csv", index=False)
    fig = plot_step6c_checkpoint(snr, vts, dsum, dch, sens, nia, bg, sb, pool_ids, notes, out / "step6c_readouts_checkpoint.png", exp_label, unit)
    lines = [f"# Step 6C – Standard readouts{' – ' + exp_label if exp_label else ''}", "",
             f"*{_dt.date.today().isoformat()} · fads_tools {__version__}*", "",
             "Tables in `tables/`: snr_all_runs, snr_vt_all_runs, drift_within_recordings, drift_chunks, pool_sensitivity, "
             "noise_in_amplitude, vt_background, signal_to_background_pools.", ""]
    if len(sens):
        lines += ["## Pool sensitivity", "| pool | k [V per unit] | noise SD [mV] | k/σ [per unit] | c(3σ) [unit] | SNR lowest / highest |", "|---|---|---|---|---|---|"]
        lines += [f"| {r.pool} | {r.k_V_per_conc} | {r.noise_sd_mV} | {r.k_over_noise_per_conc:.0f} | {r.c_3sigma:.4f} | {r.snr_at_min_conc} / {r.snr_at_max_conc} |" for r in sens.itertuples()]
    if len(dsum):
        lines += ["", "## Drift inside the recordings", "| run | kind | common offset p2p [mV] | dimmest shift [%] | brightest shift [%] |", "|---|---|---|---|---|"]
        lines += [f"| {r.run_id} | {r.kind} | {r.common_offset_p2p_mV} | {r.dimmest_shift_pct} | {r.brightest_shift_pct} |" for r in dsum.itertuples()]
    lines += ["", "## Notes"] + ([f"- **{l}:** {t}" for l, t in notes] or ["- none"])
    (out / "step6c_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plt.show() if show else plt.close(fig)
    return dict(snr=snr, snr_vt=vts, drift=dsum, drift_chunks=dch, sensitivity=sens, noise_in_amplitude=nia,
                background=bg, s2b=sb, notes=notes)


def plot_step6c_checkpoint(snr, vts, dsum, dch, sens, nia, bg, sb, pool_ids, notes, out_png, exp_label="", unit="mg/mL"):
    """Step 6C checkpoint (3 × 3): SNR per concentration; c(3σ) per pool; measured CV vs noise floor | drift shift per
    recording; common offset per chunk (pools); noise in the raw-max amplitude | VT baseline over the day; S/B; notes."""
    fig = plt.figure(figsize=(19, 15)); gs = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.25)
    fig.suptitle(f"Step 6C – Standard readouts{'  |  ' + exp_label if exp_label else ''}", fontsize=13, fontweight="bold", x=0.01, ha="left")
    pc = {pid: POP_COLORS[i % 10] for i, pid in enumerate(pool_ids)}
    # (a) SNR
    ax = fig.add_subplot(gs[0, 0])
    if len(snr):
        for pid in pool_ids:
            s = snr[snr.run_id == pid]
            if len(s): ax.plot(s.concentration, s.snr, "-o", color=pc[pid], label=f"pool {pid} (droplets file)")
        o = snr[~snr.run_id.isin(pool_ids)]
        ax.scatter(o.concentration, o.snr, facecolor="none", edgecolor="0.4", s=35, label="single / mixture runs")
    if len(vts):
        ax.scatter(vts.concentration, vts.snr_vt, marker="x", color="k", s=30, label="VT pulses (threshold-free)")
    ax.set_xscale("log"); ax.set_yscale("log"); _log_ticks(ax, "x")
    ax.set_xlabel(f"concentration [{unit}]"); ax.set_ylabel("SNR = signal above baseline / noise SD"); ax.legend(fontsize=7)
    ax.set_title("(a) signal-to-noise per concentration", loc="left", fontsize=10)
    # (b) sensitivity
    ax = fig.add_subplot(gs[0, 1])
    if len(sens):
        xs = np.arange(len(sens)); ax.bar(xs, sens.c_3sigma, color=[pc[p] for p in sens.pool])
        for i, r in enumerate(sens.itertuples()):
            ax.annotate(f"{r.c_3sigma:.4f} {unit}\nk/σ = {r.k_over_noise_per_conc:.0f} per {unit}", (i, r.c_3sigma), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(xs); ax.set_xticklabels([f"pool {p}" for p in sens.pool]); ax.set_ylim(0, sens.c_3sigma.max() * 1.4)
    else:
        ax.text(0.5, 0.5, "no pool with known threshold", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel(f"c(3σ) [{unit}]"); ax.set_title("(b) concentration whose signal = 3× noise", loc="left", fontsize=10)
    # (c) CV vs floor
    ax = fig.add_subplot(gs[0, 2])
    for pid in pool_ids:
        s = snr[snr.run_id == pid] if len(snr) else snr
        if len(s):
            ax.plot(s.concentration, s.cv_pct, "-o", color=pc[pid], label=f"pool {pid}: measured CV")
            ax.plot(s.concentration, s.noise_cv_floor_pct, "--o", color=pc[pid], mfc="none", label=f"pool {pid}: noise floor 1/SNR")
    ax.set_xscale("log"); _log_ticks(ax, "x"); ax.set_xlabel(f"concentration [{unit}]"); ax.set_ylabel("CV [%]"); ax.legend(fontsize=7)
    ax.set_title("(c) measured spread vs floor set by detector noise", loc="left", fontsize=10)
    # (d) drift per recording
    ax = fig.add_subplot(gs[1, 0])
    if len(dsum):
        xs = np.arange(len(dsum))
        ax.bar(xs - 0.2, dsum.dimmest_shift_pct, 0.4, color="0.45", label="dimmest population")
        ax.bar(xs + 0.2, dsum.brightest_shift_pct, 0.4, color="0.75", label="brightest population")
        ax.set_xticks(xs); ax.set_xticklabels([f"{r.run_id} ({r.kind})" for r in dsum.itertuples()], fontsize=7, rotation=90); ax.legend(fontsize=8)
    ax.set_ylabel("shift inside the recording [% of signal, max − min]")
    ax.set_title("(d) drift inside each droplets file (8 chunks)", loc="left", fontsize=10)
    # (e) common offset per chunk
    ax = fig.add_subplot(gs[1, 1])
    for pid in pool_ids:
        x = dch[dch.run_id == pid] if len(dch) else dch
        if len(x):
            ax.plot(x.chunk, x.offset_mV, "-o", color=pc[pid], label=f"pool {pid}: common offset")
            if "multiplicative_pct" in x and x.multiplicative_pct.notna().any():
                ax.plot([], [], " ", label=f"  multiplicative part {x.multiplicative_pct.min():+.1f} … {x.multiplicative_pct.max():+.1f} %")
    ax.axhline(0, color="0.3", lw=0.8); ax.set_xlabel("chunk (event order)"); ax.set_ylabel("offset [mV]"); ax.legend(fontsize=7)
    ax.set_title("(e) pools: common shift of all populations per chunk", loc="left", fontsize=10)
    # (f) noise in amplitude
    ax = fig.add_subplot(gs[1, 2])
    if len(nia):
        for pid in nia.pool.unique():
            r = nia[nia.pool == pid]
            ax.plot(r.concentration, r.droplet_sd_mV, "o-", color=pc.get(pid, "0.4"), label=f"pool {pid}: droplet-to-droplet SD")
            ax.plot(r.concentration, r.amp_noise_sd_mV, "s--", color=pc.get(pid, "0.4"), mfc="none", label=f"pool {pid}: spread from noise (raw max)")
            ax.plot(r.concentration, r.amp_noise_bias_mV, "^:", color=pc.get(pid, "0.4"), mfc="none", label=f"pool {pid}: upward bias from noise")
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "not computed", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(f"concentration [{unit}]"); ax.set_ylabel("[mV]"); ax.set_title("(f) detector noise in the droplet amplitude", loc="left", fontsize=10)
    # (g) VT baseline over the day
    ax = fig.add_subplot(gs[2, 0])
    if len(bg):
        v = bg[~bg.clogged]; t = pd.to_datetime("2000-01-01 " + v.vt_time)
        ax.errorbar(t, v.baseline_V * 1000, yerr=v.p2p_noise_mV / 2, fmt="o", color="tab:blue", capsize=3, label="baseline (bar = peak-to-peak noise)")
        for tt, r in zip(t, v.itertuples()):
            ax.annotate(r.run_id, (tt, r.baseline_V * 1000), xytext=(4, 3), textcoords="offset points", fontsize=7)
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); ax.legend(fontsize=7)
        if bg.clogged.any():
            ax.set_title(f"(g) VT baseline over the day (clogged VT not shown: {', '.join(bg[bg.clogged].run_id)})", loc="left", fontsize=10)
        else:
            ax.set_title("(g) VT baseline over the day", loc="left", fontsize=10)
    ax.set_xlabel("VT file saved"); ax.set_ylabel("baseline [mV]")
    # (h) S/B
    ax = fig.add_subplot(gs[2, 1])
    if len(sb):
        for pid in sb.pool.unique():
            s = sb[sb.pool == pid]
            ax.plot(s.concentration, s.signal_to_background, "-o", color=pc.get(pid, "0.4"), label=f"pool {pid} (baseline {s.baseline_V.iloc[0]:.2f} V)")
            if "signal_to_optical_background" in s:
                ax.plot(s.concentration, s.signal_to_optical_background, "--o", mfc="none", color=pc.get(pid, "0.4"), label=f"pool {pid}: vs optical background")
        ax.set_xscale("log"); ax.set_yscale("log"); _log_ticks(ax, "x"); ax.legend(fontsize=7)
    ax.set_xlabel(f"concentration [{unit}]"); ax.set_ylabel("signal above baseline / baseline"); ax.set_title("(h) signal-to-background", loc="left", fontsize=10)
    ax = fig.add_subplot(gs[2, 2]); ax.set_axis_off()
    ax.text(0, 1, "Notes\n\n" + ("\n".join(textwrap.fill(f"{l}: {t}", 60) for l, t in notes) or "none")
            + "\n\nSNR needs a known threshold (no assumed values);\nVT-pulse SNR is threshold-free.", va="top", fontsize=9, transform=ax.transAxes)
    fig.savefig(out_png, dpi=100, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Report helper (markdown → self-contained HTML → PDF)
# ---------------------------------------------------------------------------

def report_chip_line(*data_dirs) -> str:
    """Chip line for a report / TL;DR header (backlog item 8, 0.4.0.dev19), from runs.csv `chip` (else
    experiment.yaml `chip`) of each data folder: '**Chip:** SADS v9 (runs 04–08) · lens chip (runs 04–07)'.
    Unrecorded chips are written as 'not recorded'."""
    parts = []
    for dd in data_dirs:
        dd = Path(dd)
        ey = _read_yaml(dd / "experiment.yaml") if (dd / "experiment.yaml").exists() else {}
        rc = read_runs_csv(dd / "runs.csv") if (dd / "runs.csv").exists() else None
        by = {}
        if rc is not None:
            for rid, c in (rc["chip"] if "chip" in rc.columns else pd.Series("", index=rc.index)).items():
                c = str(c).strip() if chip_tokens(c) else (str(ey.get("chip")).strip() if chip_tokens(ey.get("chip")) else "not recorded")
                by.setdefault(c, []).append(str(rid))
        else:
            by[str(ey.get("chip")).strip() if chip_tokens(ey.get("chip")) else "not recorded"] = []
        for c, ids in by.items():
            parts.append(c + (f" (run{'s' if len(ids) > 1 else ''} {ids[0]}{'–' + ids[-1] if len(ids) > 1 else ''})" if ids else ""))
    return "**Chip:** " + " · ".join(parts)


def render_report(md_path, out_html, out_pdf=None) -> None:
    """Convert a markdown report to self-contained HTML and optionally PDF.

    All images referenced as ``![](relative/path.png)`` are embedded as
    base64 data URIs so the HTML file is fully portable.

    PDF rendering uses Playwright (``pip install playwright`` and
    ``playwright install chromium``).

    Parameters
    ----------
    md_path
        Input markdown file.
    out_html
        Output HTML file.
    out_pdf
        If set, also render to PDF via Playwright (A4, 20 mm margins).
    """
    import base64, re
    try:
        import markdown as _md_lib
    except ImportError:
        raise ImportError("pip install markdown  (needed for render_report)")

    md_path = Path(md_path); md_dir = md_path.parent
    text = md_path.read_text(encoding="utf-8")
    if not re.search(r"(?i)\bchips?\b", "\n".join(text.splitlines()[:15])):
        print(f"render_report: {md_path.name} – the header (first 15 lines) does not name the chip; "
              "add the line from report_chip_line(<data folder(s)>)")
    body = _md_lib.markdown(text, extensions=["tables", "fenced_code"])

    _MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
             "gif": "image/gif", "svg": "image/svg+xml", "webp": "image/webp"}

    def _embed_src(m):
        src = m.group(1)
        if src.startswith(("data:", "http://", "https://")): return m.group(0)
        p_ = (md_dir / src).resolve()
        if not p_.exists(): return m.group(0)
        mime = _MIME.get(p_.suffix.lstrip(".").lower(), "image/png")
        data = base64.b64encode(p_.read_bytes()).decode()
        return f'src="data:{mime};base64,{data}"'

    body = re.sub(r'src="([^"]+)"', _embed_src, body)

    html = (
        '<!DOCTYPE html>\n<html><head><meta charset="utf-8">\n'
        '<style>\n'
        'body{font-family:Arial,sans-serif;max-width:950px;margin:40px auto;'
        'font-size:11pt;line-height:1.5;color:#222}\n'
        'h1{font-size:16pt;border-bottom:2px solid #333;padding-bottom:6px}\n'
        'h2{font-size:13pt;border-bottom:1px solid #aaa;padding-bottom:4px;margin-top:2em}\n'
        'h3{font-size:11pt;margin-top:1.5em}\n'
        'table{border-collapse:collapse;width:100%;margin:1em 0;font-size:10pt}\n'
        'th,td{border:1px solid #ccc;padding:4px 8px;text-align:left}\n'
        'th{background:#f0f0f0;font-weight:bold}\n'
        'img{max-width:100%;height:auto;display:block;margin:1em 0}\n'
        'code{background:#f5f5f5;padding:1px 4px;border-radius:2px;font-size:10pt}\n'
        'pre{background:#f5f5f5;padding:10px;border-radius:4px;overflow-x:auto}\n'
        'p{margin:0.5em 0}\n'
        '</style>\n</head><body>\n'
        + body
        + '\n</body></html>'
    )
    Path(out_html).write_text(html, encoding="utf-8")

    if out_pdf is not None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise ImportError("pip install playwright && playwright install chromium  "
                              "(needed for PDF export in render_report)")
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto(f"file:///{Path(out_html).resolve().as_posix()}")
            page.pdf(path=str(out_pdf), format="A4",
                     margin={"top": "20mm", "bottom": "20mm",
                             "left": "20mm", "right": "20mm"})
            browser.close()


# =============================================================================
#  VT-pulse readout (since 0.4.0.dev11, backlog item 10)
# =============================================================================

def vt_local_pulses(x, sampling_us: float = 5.0, det_v: float = 0.03, min_dur_us: float = 200,
                    smooth_us: float = 50, base_window_ms: float = 40, noise_win_v: float = 0.04) -> pd.DataFrame:
    """Droplet pulses measured directly in a VT trace, amplitude above the LOCAL baseline – independent of the
    FPGA threshold (Paweł 2026-12-04: 'VT files more useful' when the threshold is badly placed).

    Local baseline = running median over ~*base_window_ms* (on every 20th sample). Detection: the *smooth_us*
    moving average > local baseline + *det_v* for >= *min_dur_us*. Per pulse: ``local_base_V``, ``peak_raw_V`` /
    ``amp_raw_V`` (raw maximum, as the FPGA), ``amp_sm_V`` (smoothed peak, less noise bias), ``fwhm_sm_us``
    (smoothed trace above base + amp_sm/2), ``dur_us``. attrs: ``noise_sd_V`` (raw samples whose smoothed trace is within
    *noise_win_v* of the local baseline – fixed, so the noise and SNR do not depend on det_v), ``duration_s``.
    Validated on 261130 singles (0.2–1 mg/mL within ±1.7 % of the droplets files). Default det_v 0.03 V since 0.4.0.dev15
    (was 0.08 V: missed dim populations ~0.07 V on day 4; days 1–3 main populations unchanged within 1 %)."""
    x = np.asarray(x, np.float64); n_sm = max(1, int(round(smooth_us / sampling_us)))
    sm = np.convolve(x, np.ones(n_sm) / n_sm, "same")
    k = int(round(base_window_ms * 1000 / sampling_us / 20)) | 1
    base = median_filter(x[::20], size=k, mode="nearest").repeat(20)[:len(x)]
    noise = float(np.std((x - base)[np.abs(sm - base) < noise_win_v]))
    above = sm > base + det_v
    d = np.diff(above.astype(np.int8)); st = np.where(d == 1)[0] + 1; en = np.where(d == -1)[0] + 1
    if len(en) and len(st) and en[0] < st[0]:
        en = en[1:]
    st = st[:len(en)]; rows = []
    for s, e in zip(st, en):
        if (e - s) * sampling_us < min_dur_us:
            continue
        lb = float(base[s]); seg, sseg = x[s:e], sm[s:e]; a = sseg.max() - lb
        rows.append(dict(t_s=s * (sampling_us / 1e6), local_base_V=lb, peak_raw_V=seg.max(), amp_raw_V=seg.max() - lb,
                         amp_sm_V=a, fwhm_sm_us=int((sseg > lb + a / 2).sum()) * sampling_us, dur_us=(e - s) * sampling_us))
    p = pd.DataFrame(rows, columns=["t_s", "local_base_V", "peak_raw_V", "amp_raw_V", "amp_sm_V", "fwhm_sm_us", "dur_us"])
    p.attrs.update(noise_sd_V=noise, duration_s=len(x) * sampling_us * 1e-6)
    return p


def vt_local_populations(p: pd.DataFrame, bands: dict, fwhm_us=(400, 2400), spread: float = 1.5,
                         kde_bw_log10: float = 0.02):
    """Main population(s) among VT pulses. For each {label: (lo_V, hi_V)} search band: mode of the smoothed amplitude
    (KDE on log10, bandwidth *kde_bw_log10*) among pulses with FWHM in *fwhm_us*; main = that FWHM range and
    amplitude within mode / *spread* … mode × *spread*. Other pulses typed 'long' (FWHM >= hi), 'short' (< lo) or
    'other'. Returns (summary per label, type per pulse: 'main <label>' / 'long' / 'short' / 'other')."""
    typ = pd.Series("other", index=p.index, dtype=object)
    typ[p.fwhm_sm_us < fwhm_us[0]] = "short"; typ[p.fwhm_sm_us >= fwhm_us[1]] = "long"
    ok = (p.fwhm_sm_us >= fwhm_us[0]) & (p.fwhm_sm_us < fwhm_us[1]); rows = []
    for lab, (lo, hi) in bands.items():
        a = p[ok].amp_sm_V.to_numpy(); a = a[(a >= lo) & (a <= hi)]
        if len(a) < 5:
            rows.append(dict(label=str(lab), n=len(a), mode_V=np.nan)); continue
        la = np.log10(a); kd = gaussian_kde(la, bw_method=kde_bw_log10 / max(la.std(), 1e-3)); g = np.linspace(la.min(), la.max(), 500)
        mo = float(10 ** g[np.argmax(kd(g))])
        sel = ok & (p.amp_sm_V >= mo / spread) & (p.amp_sm_V <= mo * spread); typ[sel] = f"main {lab}"; s = p[sel]
        rows.append(dict(label=str(lab), n=int(sel.sum()), mode_V=mo, median_V=s.amp_sm_V.median(), p25_V=s.amp_sm_V.quantile(.25),
                         p75_V=s.amp_sm_V.quantile(.75), cv_pct=s.amp_sm_V.std() / s.amp_sm_V.mean() * 100,
                         median_raw_V=s.amp_raw_V.median(), fwhm_us=s.fwhm_sm_us.median(), base_V=s.local_base_V.median()))
    return pd.DataFrame(rows), typ


def threshold_capture(p: pd.DataFrame, thresholds_above_base=None, threshold_V=None, target: float = 0.95) -> dict:
    """What a fixed threshold would capture. Curve: share of pulses with raw amplitude above each threshold given
    relative to the local baseline (default 0.05–0.60 V). With the actual *threshold_V*: gap to the local baseline
    at each pulse and the share whose raw peak reached it. ``advice_V``: highest threshold above the baseline that
    still captures *target* of the pulses (bench advice)."""
    t = np.linspace(0.05, 0.6, 56) if thresholds_above_base is None else np.asarray(thresholds_above_base, float)
    a = p.amp_raw_V.to_numpy() if len(p) else np.array([])
    cap = np.array([(a > v).mean() if len(a) else np.nan for v in t])
    out = dict(curve=pd.DataFrame(dict(threshold_above_base_V=t, share_captured=cap)),
               advice_V=float(np.interp(target, cap[::-1], t[::-1])) if len(a) else np.nan, target=target)
    if threshold_V is not None and len(a):
        gap = threshold_V - p.local_base_V
        out.update(gap_median_V=float(gap.median()), gap_min_V=float(gap.min()), gap_max_V=float(gap.max()),
                   share_reached=float((p.peak_raw_V > threshold_V).mean()))
    return out


def run_vt_readout(run, bands=None, show: bool = False, fwhm_us=None, **pulse_kw) -> dict:
    """Optional per-run readout from the VT trace(s) (VT before + after pooled), since 0.4.0.dev11.

    *bands* {label: (lo_V, hi_V)}: amplitude search band per expected population (e.g. {'0.1': (0.12, 0.5)});
    None = one population over (det_v, 10 V). Detection level and droplet FWHM range (0.4.0.dev15): argument
    ``det_v`` / *fwhm_us*, else ``params.vt_det_v`` / ``params.vt_fwhm_us`` of the run config, else 0.03 V / 400–2400 µs;
    the values used are written to vt_readout.csv and the summary, and a flag is raised when > 30 % of a band's pulses
    fall outside the FWHM range (e.g. long flat lens pulses). Writes cache/vt_local_pulses.csv, tables/vt_readout.csv
    (one row per population), tables/threshold_capture.csv, vt_readout_checkpoint.png, vt_readout_summary.md. Threshold-
    independent; the droplets-file threshold (if known) is only used to report how much of the main pulses reached it."""
    files = [x for x in [run.vt_path, run.vt_after_path] if x is not None]
    pulse_kw.setdefault("det_v", float(run.p.get("vt_det_v", 0.03)))
    fwhm_us = tuple(float(v) for v in (fwhm_us if fwhm_us is not None else run.p.get("vt_fwhm_us", (400, 2400))))
    us = run.p.get("sampling_us", 5.0); ps, nz, dur = [], [], 0.0
    for f in files:
        q = vt_local_pulses(load_vt(f, us)[f"pmt{run.sig}"].to_numpy(np.float64), us, **pulse_kw)
        nz.append(q.attrs["noise_sd_V"]); dur += q.attrs["duration_s"]; q.insert(0, "file", f.name); ps.append(q)
    p = pd.concat(ps, ignore_index=True) if ps else pd.DataFrame(columns=["file", "t_s", "local_base_V", "peak_raw_V", "amp_raw_V", "amp_sm_V", "fwhm_sm_us", "dur_us"])
    det = pulse_kw["det_v"]; bands = bands or {"all": (det, 10.0)}
    if len(p):
        pops, typ = vt_local_populations(p, bands, fwhm_us=fwhm_us); p["type"] = typ
    else:
        pops = pd.DataFrame(); p["type"] = []
    flags = []                                        # band pulses outside the FWHM range (item 14)
    for lab, (lo, hi) in bands.items():
        b = p[(p.amp_sm_V >= lo) & (p.amp_sm_V <= hi)] if len(p) else p
        for kind, sel, side in [("longer", b.fwhm_sm_us >= fwhm_us[1] if len(b) else [], "upper"),
                                ("shorter", b.fwhm_sm_us < fwhm_us[0] if len(b) else [], "lower")]:
            n_out = int(np.sum(sel))
            if len(b) >= 10 and n_out > 0.3 * len(b):
                flags.append(("warning", f"band {lab}: {n_out} of {len(b)} pulses {kind} than the FWHM range {fwhm_us[0]:.0f}–{fwhm_us[1]:.0f} µs "
                                         f"(their median FWHM {b[sel].fwhm_sm_us.median():.0f} µs) – check; change the {side} limit with params.vt_fwhm_us"))
    noise = float(np.mean(nz)) if nz else np.nan
    main = p[p["type"].astype(str).str.startswith("main")]
    thr = run.threshold; tc = threshold_capture(main, threshold_V=thr)
    if len(pops):
        pops.insert(0, "run_id", run.run_id); pops["rate_hz"] = pops["n"] / dur; pops["noise_sd_V"] = noise
        pops["snr"] = pops["median_V"] / noise if "median_V" in pops else np.nan
        pops["threshold_V"] = thr; pops["share_reaching_threshold"] = tc.get("share_reached", np.nan)
        pops["threshold_gap_median_V"] = tc.get("gap_median_V", np.nan); pops["advice_threshold_above_base_V"] = tc["advice_V"]
        pops["det_v"] = det; pops["fwhm_lo_us"], pops["fwhm_hi_us"] = fwhm_us
    p.to_csv(run.dir / "cache" / "vt_local_pulses.csv", index=False)
    pops.to_csv(run.table("vt_readout.csv"), index=False); tc["curve"].to_csv(run.table("threshold_capture.csv"), index=False)
    # ---- checkpoint
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6)); col = {"long": "#eb6834", "short": "#eda100", "other": "#c8c8c8"}
    for t_, g in (p.groupby("type") if len(p) else []):
        ax[0].scatter(g.fwhm_sm_us, g.amp_sm_V, s=6, c=col.get(t_, "#2a78d6"), label=f"{t_} ({len(g)})")
    ax[0].set(xscale="log", yscale="log", xlabel="FWHM (smoothed) [µs]", ylabel="amplitude above local baseline [V]", title="VT pulses by type")
    ax[0].legend(fontsize=7)
    if len(p):
        bins = np.logspace(np.log10(max(det, p.amp_sm_V.min())), np.log10(p.amp_sm_V.max() * 1.05), 70)
        ax[1].hist(p.amp_sm_V, bins=bins, color="#c8c8c8", label="all pulses")
        for t_, g in main.groupby("type"):
            ax[1].hist(g.amp_sm_V, bins=bins, color="#2a78d6", alpha=.8, label=f"{t_}: {g.amp_sm_V.median():.3f} V")
    ax[1].set(xscale="log", xlabel="amplitude above local baseline [V]", ylabel="pulses", title="amplitudes"); ax[1].legend(fontsize=7)
    c = tc["curve"]; ax[2].plot(c.threshold_above_base_V, c.share_captured * 100, c="#2a78d6")
    if "gap_median_V" in tc:
        ax[2].axvline(tc["gap_median_V"], c="#eb6834", ls="--", label=f"actual threshold: {tc['gap_median_V']:.2f} V above baseline, {tc['share_reached']:.0%} reached")
    if tc["advice_V"] == tc["advice_V"]:
        ax[2].axvline(tc["advice_V"], c="#1baf7a", ls=":", label=f"<= {tc['advice_V']:.2f} V captures {tc['target']:.0%}")
    ax[2].set(xlabel="threshold above local baseline [V]", ylabel="main pulses captured [%]", title="what a threshold would capture")
    ax[2].legend(fontsize=7); ax[2].grid(alpha=.3)
    fig.suptitle(f"VT readout – {run.label()} – PMT{run.sig} (threshold-independent; detection {det:g} V, droplet FWHM "
                 f"{fwhm_us[0]:.0f}–{fwhm_us[1]:.0f} µs)", fontweight="bold"); fig.tight_layout()
    if flags:
        fig.subplots_adjust(bottom=0.14 + 0.05 * len(flags)); _flags_footer(fig, flags, y0=0.01 + 0.04 * max(len(flags) - 1, 0))
    fig.savefig(run.dir / "vt_readout_checkpoint.png", dpi=120)
    if show:
        plt.show()
    else:
        plt.close(fig)
    md = [f"# VT readout – {run.label()}", "",
          f"*{_dt.date.today().isoformat()} · fads_tools {__version__} · VT files: {', '.join(f.name for f in files)} ({dur:.1f} s) · noise SD {noise * 1000:.1f} mV*", "",
          "| population | n | median [V] | IQR [V] | CV [%] | FWHM [µs] | SNR | reached threshold |", "|---|---|---|---|---|---|---|---|"]
    for r in pops.itertuples():
        if r.n and r.mode_V == r.mode_V:
            reach = "n/a (threshold unknown)" if thr is None else f"{r.share_reaching_threshold:.0%}"
            md.append(f"| {r.label} | {r.n} | {r.median_V:.3f} | {r.p25_V:.3f}–{r.p75_V:.3f} | {r.cv_pct:.1f} | {r.fwhm_us:.0f} | {r.snr:.1f} | {reach} |")
    md += ["", f"- Settings: detection {det:g} V above the local baseline, droplet FWHM {fwhm_us[0]:.0f}–{fwhm_us[1]:.0f} µs "
               f"(change with params.vt_det_v / params.vt_fwhm_us)."]
    md += [f"- **{l.upper()}:** {t}" for l, t in flags]
    md += [("- Pulse types: " + ", ".join(f"{k} {v}" for k, v in p["type"].value_counts().items())) if len(p) else "- no pulses"]
    if tc["advice_V"] == tc["advice_V"]:
        md.append(f"- Threshold advice: <= {tc['advice_V']:.2f} V above the local baseline captures {tc['target']:.0%} of the main pulses.")
    (run.dir / "vt_readout_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return dict(pulses=p, populations=pops, capture=tc, fig=fig, flags=flags)

# =============================================================================
#  VT-area readout + length rule C (since 0.4.0.dev21, backlog item 11)
# =============================================================================
VT_AREA_COLS = ["t_s", "local_base_V", "amp_raw_V", "amp_sm_V", "dur_ext_us", "fwhm_sm_us", "area_Vus", "fill", "raw_over_sm"]
VT_AREA_DEFAULTS = dict(vt_area_det_v=0.03, vt_area_ext_v=0.01, vt_area_min_len_us=1000.0, vt_area_rule_c_q=0.95,
                        vt_area_cplus_amp_v=0.15, vt_area_cplus_area_factor=2.0, vt_area_cminus_frac=0.85)


def vt_area_pulses(x, sampling_us: float = 5.0, det_v: float = 0.03, ext_v: float = 0.01, smooth_us: float = 50,
                   min_dur_us: float = 200, base_window_ms: float = 40, keep_trace: bool = False):
    """Droplet pulses in a VT trace with their AREA, threshold-free (port of the 261203 day-4 step 6 detector, Paweł:
    VT area = main readout for spiky / partly digested droplets).

    Local baseline = running median over ~*base_window_ms* (every 20th sample, as ``vt_local_pulses``). A pulse starts
    where the *smooth_us* moving average rises above base + *det_v* for >= *min_dur_us*; its extent is extended both
    ways to where the smoothed trace falls below base + *ext_v* (overlapping extents skipped). Per pulse: ``t_s``
    (extent start), ``local_base_V``, ``amp_raw_V`` (raw max above base), ``amp_sm_V`` (smoothed peak above base),
    ``dur_ext_us`` (extent = droplet length), ``fwhm_sm_us``, ``area_Vus`` = Σ(raw − local base) × sampling time over
    the extent, ``fill`` = area / (amp_sm × length) (low = spiky / peaked), ``raw_over_sm``. With *keep_trace* also
    returns each pulse's trace (± 100 samples, minus its local base)."""
    x = np.asarray(x, np.float64); us = sampling_us
    n_sm = max(1, int(round(smooth_us / us)))
    sm = np.convolve(x, np.ones(n_sm) / n_sm, "same"); k = int(round(base_window_ms * 1000 / us / 20)) | 1
    base = median_filter(x[::20], size=k, mode="nearest").repeat(20)[:len(x)]
    above = sm > base + det_v; dd = np.diff(above.astype(np.int8)); st = np.where(dd == 1)[0] + 1; en = np.where(dd == -1)[0] + 1
    if len(en) and len(st) and en[0] < st[0]:
        en = en[1:]
    st = st[:len(en)]; low = sm > base + ext_v; rows, tr = [], []; last = 0
    for s, e in zip(st, en):
        if (e - s) * us < min_dur_us or s < last:
            continue
        a0 = s
        while a0 > 0 and low[a0 - 1]:
            a0 -= 1
        b0 = e
        while b0 < len(x) and low[b0]:
            b0 += 1
        last = b0; lb = float(base[s]); seg = x[a0:b0] - lb; ssg = sm[a0:b0] - lb; a = float(ssg.max())
        rows.append(dict(t_s=a0 * us * 1e-6, local_base_V=lb, amp_raw_V=float(seg.max()), amp_sm_V=a, dur_ext_us=(b0 - a0) * us,
                         fwhm_sm_us=int((ssg > a / 2).sum()) * us, area_Vus=float(seg.sum() * us)))
        if keep_trace:
            tr.append(x[max(0, a0 - 100):b0 + 100] - lb)
    p = pd.DataFrame(rows, columns=VT_AREA_COLS[:7])
    p["fill"] = p.area_Vus / (p.amp_sm_V * p.dur_ext_us) if len(p) else pd.Series(dtype=float)
    p["raw_over_sm"] = p.amp_raw_V / p.amp_sm_V if len(p) else pd.Series(dtype=float)
    p.attrs.update(duration_s=len(x) * us * 1e-6)
    return (p, tr) if keep_trace else p


def _vta(p: dict, k: str):
    return p.get(k, VT_AREA_DEFAULTS[k])


def vt_area_run_pulses(run, det_v=None, ext_v=None) -> pd.DataFrame:
    """``vt_area_pulses`` of every VT of a run (VT before + after), with run_id / role / file / vt_s columns. Reads only."""
    p = run.p; us = p.get("sampling_us", 5.0); out = []
    for role, pth in [("VT before", run.vt_path), ("VT after", run.vt_after_path)]:
        if pth is None or not pth.exists():
            continue
        x = load_vt(pth, us)[f"pmt{run.sig}"].to_numpy(np.float64)
        q = vt_area_pulses(x, us, det_v=det_v if det_v is not None else _vta(p, "vt_area_det_v"),
                           ext_v=ext_v if ext_v is not None else _vta(p, "vt_area_ext_v"))
        q["run_id"], q["role"], q["file"], q["vt_s"] = run.run_id, role, pth.name, len(x) * us * 1e-6
        out.append(q)
    cols = VT_AREA_COLS + ["run_id", "role", "file", "vt_s"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def droplet_pulses(p: pd.DataFrame, min_len_us: float = 1000, amp_range=None) -> pd.DataFrame:
    """Droplet-like VT-area pulses: extent >= *min_len_us* (shorter = oil events / fragments, day 4), optionally
    amp_sm in [lo, hi) (*amp_range*, e.g. one sample of a two-sample run, or an upper cut for bright foreign events)."""
    q = p[p.dur_ext_us >= min_len_us]
    if amp_range is not None:
        q = q[(q.amp_sm_V >= amp_range[0]) & (q.amp_sm_V < amp_range[1])]
    return q


def length_rule_c(p: pd.DataFrame, ref: pd.DataFrame, q: float = 0.95) -> dict:
    """Length rule C (Paweł 2026-12-04): remove only droplets LONGER than the *q* quantile (p95) of the reference
    (C−, undigested) droplet length – merged droplets; keep shorter ones (digested droplets can be short / spiky).
    *p*, *ref*: droplet-like pulses (``droplet_pulses``). Returns kept, ref_kept (the rule applied to the reference
    too), cutoff_us, n_all, n_kept, frac_removed."""
    hi = float(ref.dur_ext_us.quantile(q)) if len(ref) else np.nan
    kept = p[p.dur_ext_us <= hi]
    return dict(kept=kept, ref_kept=ref[ref.dur_ext_us <= hi], cutoff_us=hi, n_all=len(p), n_kept=len(kept),
                frac_removed=1 - len(kept) / max(len(p), 1))


def vt_area_readouts(pulses: dict, ref: str = "C−", cplus: str | None = "C+", min_len_us: float = 1000,
                     q: float = 0.95, amp_range: dict | None = None, cplus_amp_v: float = 0.15,
                     cplus_area_factor: float = 2.0, cminus_frac: float = 0.85, window: bool = True) -> dict:
    """Readouts of every sample relative to the reference (*ref*, C−) from VT-area pulses, under length rule C.

    *pulses* {sample: all VT-area pulses of its run(s)}; *amp_range* {sample: (lo, hi)} amplitude selection per sample
    (applied to that sample only, also when it is the reference or C+). Returns:
    ``readouts`` – one row per sample other than *ref*: n_all (droplet-like), n_rule (kept by rule C), frac_removed_long,
    area_rel_rule / amp_rel_rule (median / median of the rule-C reference), area_rel_all (no rule, vs all reference
    droplets), and with *window* the C−-length window p5–p95 (n_window, area_rel_window – side column only);
    ``classes`` – one row per sample (reference included) × on area / amplitude: n, removed_long_pct and the shares
    (in %) C+-like (< *cplus_amp_v* V on amplitude, < *cplus_area_factor* × the rule-C C+ median on area), C−-like
    (>= *cminus_frac* × the rule-C reference median) and between; no C+ sample → area C+-like limit n/a (NaN);
    ``cutoff_us`` (rule-C length limit) and ``window_us`` (p5, p95)."""
    amp_range = amp_range or {}
    dp = {k: droplet_pulses(v, min_len_us, amp_range.get(k)) for k, v in pulses.items()}
    cm = dp[ref]; rc = {k: length_rule_c(v, cm, q) for k, v in dp.items()}
    cmu = rc[ref]["kept"]; lo_w, hi_w = (cm.dur_ext_us.quantile(round(1 - q, 10)), cm.dur_ext_us.quantile(q)) if len(cm) else (np.nan, np.nan)
    cmw = cm[(cm.dur_ext_us >= lo_w) & (cm.dur_ext_us <= hi_w)]
    med = lambda s: s.median() if len(s) else np.nan
    rows = []
    for k, p in dp.items():
        if k == ref:
            continue
        u = rc[k]["kept"]; w = p[(p.dur_ext_us >= lo_w) & (p.dur_ext_us <= hi_w)]
        r = dict(sample=k, n_all=len(p), n_rule=len(u), frac_removed_long=rc[k]["frac_removed"],
                 area_rel_rule=med(u.area_Vus) / med(cmu.area_Vus), amp_rel_rule=med(u.amp_sm_V) / med(cmu.amp_sm_V),
                 area_rel_all=med(p.area_Vus) / med(cm.area_Vus))
        if window:
            r.update(n_window=len(w), area_rel_window=med(w.area_Vus) / med(cmw.area_Vus))
        rows.append(r)
    cp_area = cplus_area_factor * med(rc[cplus]["kept"].area_Vus) if cplus in rc else np.nan
    cls = []
    for k in dp:
        u = rc[k]["kept"]
        for on, col, lo in [("area", "area_Vus", cp_area), ("amplitude", "amp_sm_V", cplus_amp_v)]:
            hi = cminus_frac * med(cmu[col]); a = u[col]
            cls.append(dict(sample=k, on=on, n=len(a), removed_long_pct=rc[k]["frac_removed"] * 100,
                            C_plus_like=(a < lo).mean() * 100 if lo == lo and len(a) else np.nan,
                            between=((a >= lo) & (a < hi)).mean() * 100 if lo == lo and len(a) else np.nan,
                            C_minus_like=(a >= hi).mean() * 100 if len(a) else np.nan))
    return dict(readouts=pd.DataFrame(rows), classes=pd.DataFrame(cls), cutoff_us=rc[ref]["cutoff_us"], window_us=(lo_w, hi_w),
                droplets=dp, rule_c=rc)


def run_vt_area(run, show: bool = False) -> dict:
    """Optional per-run VT-area step (since 0.4.0.dev21): ``vt_area_pulses`` on the run's VT(s) → cache/vt_area_pulses.csv,
    tables/vt_area_summary.csv (droplet-like pulses >= ``params.vt_area_min_len_us``: n, rate, median area / amplitude /
    length / fill, short pulses per s), vt_area_checkpoint.png, vt_area_summary.md. Parameters from the run config
    (``vt_area_det_v`` 0.03 V, ``vt_area_ext_v`` 0.01 V, ``vt_area_min_len_us`` 1000 µs). Length rule C and the
    readouts relative to C− need several runs: ``run_vt_area_comparison``."""
    p = run.p; ml = float(_vta(p, "vt_area_min_len_us"))
    v = vt_area_run_pulses(run); v.to_csv(run.dir / "cache" / "vt_area_pulses.csv", index=False)
    dur = float(v.drop_duplicates("file").vt_s.sum()) if len(v) else np.nan
    d = droplet_pulses(v, ml)
    s = dict(run_id=run.run_id, chip=run.chip, vt_s=dur, n_pulses=len(v), n_droplets=len(d),
             droplets_per_s=len(d) / dur if dur == dur and dur else np.nan, short_per_s=(len(v) - len(d)) / dur if dur == dur and dur else np.nan,
             area_med_Vus=d.area_Vus.median(), area_iqr_rel_pct=(d.area_Vus.quantile(.75) - d.area_Vus.quantile(.25)) / d.area_Vus.median() * 100 if len(d) else np.nan,
             amp_med_V=d.amp_sm_V.median(), dur_med_us=d.dur_ext_us.median(), fill_med=d.fill.median(),
             det_v=_vta(p, "vt_area_det_v"), ext_v=_vta(p, "vt_area_ext_v"), min_len_us=ml)
    pd.DataFrame([s]).to_csv(run.table("vt_area_summary.csv"), index=False)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    sh = v[v.dur_ext_us < ml]
    for a, (yc, yl) in zip(ax[:2], [("area_Vus", "area [V·µs]"), ("fill", "fill = area / (amplitude × length)")]):
        a.scatter(sh.amp_sm_V, sh[yc], s=5, color="0.75", label=f"short < {ml:.0f} µs ({len(sh)})")
        a.scatter(d.amp_sm_V, d[yc], s=6, color="#2a78d6", label=f"droplet-like ({len(d)})")
        a.set(xscale="log", yscale="log" if yc == "area_Vus" else "linear", xlabel="amplitude above local baseline [V]", ylabel=yl)
        a.legend(fontsize=7)
    ax[0].set_title("area vs amplitude"); ax[1].set_title("pulse fill (low = spiky)")
    if len(v):
        bins = np.logspace(np.log10(max(v.dur_ext_us.min(), 50)), np.log10(v.dur_ext_us.max() * 1.05), 60)
        ax[2].hist(v.dur_ext_us, bins=bins, color="0.75", label="all pulses"); ax[2].hist(d.dur_ext_us, bins=bins, color="#2a78d6", label="droplet-like")
    ax[2].axvline(ml, color="k", ls=":", lw=1); ax[2].set(xscale="log", xlabel=f"pulse length at base + {s['ext_v']:g} V [µs]", ylabel="pulses",
                                                         title="pulse length"); ax[2].legend(fontsize=7)
    fig.suptitle(f"VT area – {run.label()} – PMT{run.sig} (threshold-free; detection {s['det_v']:g} V, extent to base + {s['ext_v']:g} V)",
                 fontweight="bold"); fig.tight_layout(); fig.savefig(run.dir / "vt_area_checkpoint.png", dpi=110)
    md = [f"# VT area – {run.label()}", "", f"*{_dt.date.today().isoformat()} · fads_tools {__version__} · VT files: "
          f"{', '.join(v.file.unique()) if len(v) else 'none'} ({dur:.1f} s)*", "",
          "| quantity | value |", "|---|---|"] + [f"| {k} | {round(x, 4) if isinstance(x, float) else x} |" for k, x in s.items()]
    (run.dir / "vt_area_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plt.show() if show else plt.close(fig)
    return dict(pulses=v, droplets=d, summary=s, fig=fig)


def _md_table(t: pd.DataFrame) -> str:
    """Markdown table without the optional 'tabulate' package."""
    return "\n".join(["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
                     + ["| " + " | ".join("" if x != x else str(x) for x in r) + " |" for r in t.itertuples(index=False)])


def run_vt_area_comparison(experiment_dir, samples: dict, out_dir, ref: str = "C−", cplus: str | None = "C+",
                           amp_range: dict | None = None, exp_label: str = "", show: bool = False, **kw) -> dict:
    """Step 6 VT-area readout across runs (since 0.4.0.dev21): readouts relative to *ref* (C−) under length rule C.

    *samples* {label: run_id} in *experiment_dir*/runs (several labels may share a run, split with *amp_range*
    {label: (lo, hi)}). Pulses from ``vt_area_run_pulses`` (raw VTs, read only; nothing is written in the run folders).
    Parameters (``vt_area_*``) from the first run's config unless given in *kw* (min_len_us, q, cplus_amp_v,
    cplus_area_factor, cminus_frac). Writes *out_dir*/tables/vt_pulses_all.csv, vt_area_readouts.csv,
    vt_area_classes_rule_C.csv and step6_vt_area_checkpoint.png + step6_vt_area_summary.md. All samples must be from one
    chip and one gain (ratios to the own C− only – compare chips by ratios, never volts)."""
    exp = Path(experiment_dir); out = Path(out_dir); (out / "tables").mkdir(parents=True, exist_ok=True)
    runs = {rid: Run(exp / "runs" / f"run_{rid}") for rid in dict.fromkeys(samples.values())}
    p0 = next(iter(runs.values())).p
    par = dict(min_len_us=float(kw.get("min_len_us", _vta(p0, "vt_area_min_len_us"))), q=float(kw.get("q", _vta(p0, "vt_area_rule_c_q"))),
               cplus_amp_v=float(kw.get("cplus_amp_v", _vta(p0, "vt_area_cplus_amp_v"))),
               cplus_area_factor=float(kw.get("cplus_area_factor", _vta(p0, "vt_area_cplus_area_factor"))),
               cminus_frac=float(kw.get("cminus_frac", _vta(p0, "vt_area_cminus_frac"))))
    allp = {rid: vt_area_run_pulses(r) for rid, r in runs.items()}
    v = pd.concat(allp.values(), ignore_index=True); v.to_csv(out / "tables" / "vt_pulses_all.csv", index=False)
    res = vt_area_readouts({k: allp[rid] for k, rid in samples.items()}, ref=ref, cplus=cplus, amp_range=amp_range, **par)
    ro = res["readouts"]; ro.insert(1, "run_id", ro["sample"].map(samples)); cl = res["classes"]
    ro.to_csv(out / "tables" / "vt_area_readouts.csv", index=False); cl.to_csv(out / "tables" / "vt_area_classes_rule_C.csv", index=False)
    chips = _chip_list(r.chip for r in runs.values()); gains = sorted({str(r.meta.get(f"gain{r.sig}", "")) for r in runs.values()})
    flags = []
    if len(chips) > 1:
        flags.append(("warning", f"runs from several chips ({', '.join(chips)}) – compare chips by their own C− ratios, not in one table"))
    if len(gains) > 1:
        flags.append(("warning", f"runs at several gains ({', '.join(gains)} V) – amplitudes / areas not comparable in volts"))
    # ---- checkpoint
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    keys = list(samples); cmu = res["rule_c"][ref]["ref_kept"]; refA = cmu.area_Vus.median()
    for i, k in enumerate(keys):
        u = res["rule_c"][k]["kept"]; r = u.area_Vus / refA if len(u) else pd.Series(dtype=float)
        if len(r):
            ax[0].plot([r.quantile(.1), r.quantile(.9)], [i, i], color="0.55", lw=1.2)
            ax[0].plot([r.quantile(.25), r.quantile(.75)], [i, i], color="#2a78d6", lw=7, solid_capstyle="round")
            ax[0].plot(r.median(), i, "o", color="white", mec="#2a78d6", mew=2, ms=9)
            ax[0].annotate(f"{r.median():.3g}×  n={len(u)}", (1, i), xycoords=("axes fraction", "data"), xytext=(4, 0),
                           textcoords="offset points", va="center", fontsize=8)
    ax[0].set_yticks(range(len(keys))); ax[0].set_yticklabels(keys); ax[0].invert_yaxis(); ax[0].set_xscale("log"); ax[0].axvline(1, color="0.5", lw=1)
    ax[0].set(xlabel=f"VT area / {ref} median (rule C)", title=f"VT area relative to {ref} (median, IQR, p10–p90)")
    x = 0; xt, xl = [], []
    for k in keys:
        for on, hatch in [("amplitude", ""), ("area", "//")]:
            r = cl[(cl["sample"] == k) & (cl.on == on)].iloc[0]; bot = 0
            for f_, c_ in [("C_plus_like", "#eb6834"), ("between", "#b5bd3a"), ("C_minus_like", "#555555")]:
                val = 0 if r[f_] != r[f_] else r[f_]
                ax[1].bar(x, val, 0.8, bottom=bot, color=c_, hatch=hatch, edgecolor="white", label=f_.replace("_", " ") if x == 0 else None); bot += val
            xt.append(x); xl.append(f"{k}\n{on[:4]}" if on == "amplitude" else f"\n{on[:4]}"); x += 1
        x += 0.5
    ax[1].set_xticks(xt); ax[1].set_xticklabels(xl, fontsize=7.5); ax[1].set(ylabel="% of droplets (rule C)",
                                                                            title="class shares on amplitude vs area"); ax[1].legend(fontsize=7)
    bins = np.logspace(np.log10(par["min_len_us"]), np.log10(max(v.dur_ext_us.max(), par["min_len_us"] * 2) * 1.05), 50) if len(v) else 10
    for k in keys:
        d = res["droplets"][k]
        if len(d):
            ax[2].hist(d.dur_ext_us, bins=bins, histtype="step", lw=1.6, density=True, label=f"{k} (n={len(d)}, {res['rule_c'][k]['frac_removed']:.0%} removed)")
    ax[2].axvline(res["cutoff_us"], color="k", ls="--", lw=1.2, label=f"rule C: {ref} p{par['q']*100:.0f} = {res['cutoff_us']:.0f} µs")
    ax[2].set(xscale="log", xlabel="droplet length [µs]", ylabel="density", title="droplet length and the rule-C limit"); ax[2].legend(fontsize=7)
    fig.suptitle(f"Step 6 – VT area (threshold-free) under length rule C{'  |  ' + exp_label if exp_label else ''}  |  chip {', '.join(chips) or 'not recorded'}",
                 fontsize=12, fontweight="bold", x=0.01, ha="left"); fig.tight_layout()
    if flags:
        fig.subplots_adjust(bottom=0.16 + 0.04 * len(flags)); _flags_footer(fig, flags, y0=0.01 + 0.04 * max(len(flags) - 1, 0))
    fig.savefig(out / "step6_vt_area_checkpoint.png", dpi=110, bbox_inches="tight")
    md = [f"# Step 6 – VT area under length rule C{' – ' + exp_label if exp_label else ''}", "",
          f"*{_dt.date.today().isoformat()} · fads_tools {__version__} · chip {', '.join(chips) or 'not recorded'} · gain {', '.join(gains)} V*", "",
          f"Droplet-like = length ≥ {par['min_len_us']:.0f} µs; rule C removes droplets longer than the {ref} p{par['q']*100:.0f} length "
          f"({res['cutoff_us']:.0f} µs). Class limits: C+-like < {par['cplus_amp_v']:g} V (amplitude) / < {par['cplus_area_factor']:g}× the {cplus} median "
          f"(area); C−-like ≥ {par['cminus_frac']:.0%} of the {ref} median.", "", "## Readouts relative to " + ref, "",
          _md_table(ro.round(4)), "", "## Class shares (rule C, %)", "",
          _md_table(cl.round(1)), "", "## Flags"] + \
         ([f"- **{l}:** {t}" for l, t in flags] or ["- none"])
    (out / "step6_vt_area_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plt.show() if show else plt.close(fig)
    return dict(pulses=v, readouts=ro, classes=cl, cutoff_us=res["cutoff_us"], window_us=res["window_us"], flags=flags, fig=fig, params=par)
