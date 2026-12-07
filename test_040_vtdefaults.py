"""Verification of backlog item 14 (fads_tools 0.4.0.dev15): run_vt_readout defaults and adjustable settings.
  1. noise estimate independent of det_v (fixed ±0.04 V window) and identical to the validated one at det_v 0.08;
  2. new default det_v 0.03 V vs the validated 0.08 V on days 2–3 (8 runs): main populations within 2 % (n) / 0.5 % (median);
  3. day 4 SADS 05 (dim C+ ~0.07 V): found with the default, missed with 0.08 V;
  4. day 4 lens 05 (long flat C+ pulses): default FWHM range raises the flag; params.vt_fwhm_us [400, 6000] in the run
     config takes them in (flag gone); settings written to vt_readout.csv and the summary.
Scratch copies only (temp folder); FADS_data / FADS_analysis are only read.  Usage: python test_040_vtdefaults.py
"""
import shutil, tempfile
import numpy as np, pandas as pd, yaml
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
from pathlib import Path
from scipy.ndimage import median_filter
import fads_tools as f

S = Path(tempfile.gettempdir()) / "fads_test_040_vtdefaults"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
print(f"fads_tools {f.__version__}")
bad = {}
SPEC = [("day3", "01", ["VT 01 1mgml 30ulh", "VT 01 1mgml 30ulh 2"], {"1.0": (0.8, 2.5)}),
        ("day3", "02", ["VT 02 11mgml 30ulh", "VT 02 11mgml 30ulh 2"], {"0.1": (0.12, 0.5)}),
        ("day3", "03", ["VT 03 1+01mgml 30ulh", "VT 03 1+01mgml 30ulh 2"], {"0.1": (0.12, 0.5), "1.0": (0.8, 2.5)}),
        ("day3", "05", ["VT 05 05mgml"], {"0.5": (0.3, 0.8)}),
        ("day3", "06", ["VT 06 04mgml"], {"0.4": (0.3, 0.8)}),
        ("day2", "01", ["VT 01 02mgml"], {"0.2": (0.15, 1.0)}),
        ("day2", "04", ["VT 04 1mgml"], {"1.0": (0.8, 3.5)}),
        ("day2", "05", ["VT 05 01mgml"], {"0.1": (0.08, 0.6)})]

# 1 + 2
rows, n_noise = [], 0
for alias, rid, files, bands in SPEC:
    xs = [f.load_vt(td.data(alias, raw=True) / fn).pmt2.to_numpy(np.float64) for fn in files]
    res = {}
    for det in [0.08, 0.03]:
        ps = [f.vt_local_pulses(x, det_v=det) for x in xs]
        res[det] = (pd.concat(ps, ignore_index=True), [q.attrs["noise_sd_V"] for q in ps])
    for x, nz in zip(xs, res[0.08][1]):      # validated formula (window = det_v / 2 at 0.08 V)
        sm = np.convolve(x, np.ones(10) / 10, "same"); base = median_filter(x[::20], size=int(round(40000 / 5 / 20)) | 1, mode="nearest").repeat(20)[:len(x)]
        n_noise += int(nz != float(np.std((x - base)[np.abs(sm - base) < 0.08 / 2])))
    n_noise += int(res[0.08][1] != res[0.03][1])
    old, _ = f.vt_local_populations(res[0.08][0], bands); new, _ = f.vt_local_populations(res[0.03][0], bands)
    for o, n in zip(old.itertuples(), new.itertuples()):
        rows.append(dict(run=f"{alias} {rid}", pop=o.label, n_008=o.n, n_003=n.n, dn_pct=round((n.n / o.n - 1) * 100, 2),
                         med_008=round(o.median_V, 4), med_003=round(n.median_V, 4), dmed_pct=round((n.median_V / o.median_V - 1) * 100, 2)))
t = pd.DataFrame(rows); print(t.to_string(index=False))
bad["noise: identical at 0.08 V and independent of det_v"] = n_noise
bad["days 2–3 main populations: n within 2 %, median within 0.5 %"] = int(((t.dn_pct.abs() > 2) | (t.dmed_pct.abs() > 0.5)).sum())


def scratch(alias, rid, tag, params=None):
    src = td.analysis(alias) / "runs" / f"run_{rid}"; dst = S / alias / tag / "runs" / f"run_{rid}"; dst.mkdir(parents=True)
    cfg = yaml.safe_load(open(src / "config.yaml", encoding="utf-8")); cfg["params"].update(params or {})
    yaml.safe_dump(cfg, open(dst / "config.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
    for sub in ["tables", "cache"]:
        if (src / sub).exists():
            shutil.copytree(src / sub, dst / sub)
    return f.Run(dst)


# 3. SADS 05: dim C+ (accepted: main n 68, median 0.0712 V, read with det_v 0.03 by hand)
band = {"0": (0.04, 0.2)}
r_new = f.run_vt_readout(scratch("day4_sads", "05", "default"), bands=band)
r_old = f.run_vt_readout(scratch("day4_sads", "05", "det008"), bands=band, det_v=0.08)
pn, po = r_new["populations"].iloc[0], r_old["populations"].iloc[0]
print(f"\nSADS 05 C+: default det {pn.det_v} V -> n {pn.n}, median {pn.median_V:.4f} V | det 0.08 V -> n {po.n}")
bad["SADS 05 C+ found with default (n 68, median 0.0712 V as accepted)"] = int(not (pn.n == 68 and abs(pn.median_V - 0.0712) < 5e-5))
bad["SADS 05 C+ missed with 0.08 V"] = int(not po.n < 10)

# 4. lens 05: long flat C+ pulses
bands = {"0": (0.3, 1.2), "C- level": (3.0, 7.0)}
r_def = f.run_vt_readout(scratch("day4_lens", "05", "default"), bands=bands)
r_wide = f.run_vt_readout(scratch("day4_lens", "05", "wide", dict(vt_fwhm_us=[400, 6000])), bands=bands)
for tag, r in [("default", r_def), ("vt_fwhm_us 400–6000", r_wide)]:
    q = r["populations"].set_index("label")
    print(f"lens 05 {tag}: C+ n {q.loc['0', 'n']}, median {q.loc['0', 'median_V']:.4f} V; C− n {q.loc['C- level', 'n']}; "
          f"settings {q.loc['0', 'fwhm_lo_us']:.0f}–{q.loc['0', 'fwhm_hi_us']:.0f} µs; flags {[t for _, t in r['flags']]}")
fd, fw = r_def["populations"].set_index("label"), r_wide["populations"].set_index("label")
bad["lens 05: default flags the long pulses in band 0"] = int(not any("band 0:" in t and "longer" in t for _, t in r_def["flags"]))
bad["lens 05: vt_fwhm_us from config used, C+ taken in, flag gone"] = int(not (fw.loc["0", "fwhm_hi_us"] == 6000 and fw.loc["0", "n"] > 3 * fd.loc["0", "n"]
                                                                            and not any("band 0:" in t for _, t in r_wide["flags"])))
bad["lens 05: C− unchanged by the wider range"] = int(fd.loc["C- level", "n"] != fw.loc["C- level", "n"])
summ = (S / "day4_lens" / "wide" / "runs" / "run_05" / "vt_readout_summary.md").read_text(encoding="utf-8")
bad["settings in the summary"] = int("droplet FWHM 400–6000 µs" not in summ)
for tag in ["default", "wide"]:
    shutil.copy(S / "day4_lens" / tag / "runs" / "run_05" / "vt_readout_checkpoint.png", S / f"lens05_{tag}_vt_readout.png")
print("\nSUMMARY:", {k: "OK" if v == 0 else v for k, v in bad.items()}, f"\nfigures in {S}")
