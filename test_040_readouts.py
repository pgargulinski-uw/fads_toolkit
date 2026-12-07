"""Verification of fads_tools 0.4.0 standard readouts (backlog item 4) against the 261201 day-1-vs-day-2 tables
(day 2 analysis folder: 07_day1_vs_day2/tables, made by compare_days.py, snr.py,
noise_in_amplitude.py, baseline.py with fads_tools 0.3.2). Every common column must match to the stored decimal.
Writes nothing into the analyses. Usage: python test_040_readouts.py
"""
import sys, os, io
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd
from pathlib import Path
import fads_tools as f

D1, D2 = td.analysis("day1"), td.analysis("day2")
TBL = D2 / "07_day1_vs_day2" / "tables"
DAYS = {"day 1": dict(exp=D1, pools=["14a", "14b"], pool="14b", gain=0.545),
        "day 2": dict(exp=D2, pools=["06b"], pool="06b", gain=0.55)}
print(f"fads_tools {f.__version__}")
RESULTS = {}


def roundtrip(df):
    b = io.StringIO(); df.to_csv(b, index=False); b.seek(0)
    return pd.read_csv(b, dtype={"run_id": str, "pool": str})


def compare(name, new, keys, skip=()):
    old = pd.read_csv(TBL / name, dtype={"run_id": str, "pool": str}); new = roundtrip(new)
    cols = [c for c in old.columns if c in new.columns and c not in keys and c not in skip]
    miss = [c for c in old.columns if c not in new.columns and c not in skip]
    for k in keys:
        for t in (old, new):
            t[k] = t[k].round(6) if pd.api.types.is_float_dtype(t[k]) else t[k].astype(str)
    m = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    bad = int((m._merge != "both").sum())
    if bad:
        print(f"  [{name}] rows not in both:\n{m.loc[m._merge != 'both', keys + ['_merge']].to_string()}")
    m = m[m._merge == "both"]
    for c in cols:
        a, b = m[f"{c}_old"], m[f"{c}_new"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            diff = ~np.isclose(a.astype(float), b.astype(float), rtol=0, atol=1e-9, equal_nan=True)
        else:
            diff = a.fillna("").astype(str).str.strip() != b.fillna("").astype(str).str.strip()
        if diff.any():
            bad += int(diff.sum()); print(f"  [{name}] MISMATCH {c}:\n{m.loc[diff, keys + [f'{c}_old', f'{c}_new']].head(10).to_string()}")
    print(f"  [{name}] {len(m)} rows x {len(cols)} cols" + (f"; columns not produced: {miss}" if miss else "") + f" -> {'OK' if not bad else f'{bad} mismatches'}")
    RESULTS[name] = bad


# --- drift
S, C = [], []
for day, cfg in DAYS.items():
    s, c = f.drift_within_recordings(cfg["exp"], cfg["pools"], sig=2)
    S.append(s.assign(day=day)); C.append(c.assign(day=day))
compare("drift_within_recordings.csv", pd.concat(S), ["day", "run_id"])
compare("drift_chunks.csv", pd.concat(C), ["day", "run_id", "chunk"])

# --- SNR (droplets file)
snr = []
for day, cfg in DAYS.items():
    ds = pd.read_csv(cfg["exp"] / "06_comparison" / "tables" / "detection_settings.csv", dtype={"run_id": str, "vt_from": str})
    t = f.snr_droplets(cfg["exp"], ds).assign(day=day)
    if day == "day 1":
        t["threshold_source"] = "metadata"           # snr.py wrote 'metadata' for every day-1 run
    snr.append(t); cfg["ds"] = ds
snr = pd.concat(snr, ignore_index=True)
compare("snr_droplets.csv", snr, ["day", "run_id", "concentration"])

# --- SNR (VT, threshold-free)
v = pd.concat([f.snr_vt_table(cfg["exp"], [cfg["pool"]], snr[snr.day == day]).assign(day=day) for day, cfg in DAYS.items()])
compare("snr_vt_threshold_free.csv", v, ["day", "run_id", "concentration"])

# --- sensitivity
sens = []
for day, cfg in DAYS.items():
    s = snr[(snr.day == day) & (snr.run_id == cfg["pool"])]
    n = s.noise_sd_mV.iloc[0] / 1000                   # as snr.py (rounded mV)
    r = f.pool_sensitivity(f._pops(cfg["exp"], cfg["pool"]), n, s)
    nv = [f._qc_row(cfg["exp"], vf).noise_sd_V for vf in cfg["ds"].drop_duplicates("vt_from").vt_from]
    sens.append(dict(day=day, pool=cfg["pool"], gain_V=cfg["gain"], k_V_per_mgml=r["k_V_per_conc"], noise_sd_mV=r["noise_sd_mV"],
                     k_over_noise_per_mgml=r["k_over_noise_per_conc"], c_3sigma_ug_per_mL=round(r["c_3sigma"] * 1000, 1),
                     snr_at_0p1=r["snr_at_min_conc"], snr_at_1p0=r["snr_at_max_conc"],
                     noise_sd_vts_of_droplet_runs_mV=f"{min(nv) * 1000:.1f}–{max(nv) * 1000:.1f}"))
compare("snr_sensitivity_pools.csv", pd.DataFrame(sens), ["day", "pool"])

# --- noise in the raw-maximum amplitude (one generator through day 1 then day 2, as the script)
rng = np.random.default_rng(1); rows = []
for day, cfg in DAYS.items():
    rd = cfg["exp"] / "runs" / f"run_{cfg['pool']}"
    x = f.load_vt(f.Run(rd).vt_path).pmt2.to_numpy(float); q = f._qc_row(cfg["exp"], cfg["pool"])
    s = snr[(snr.day == day) & (snr.run_id == cfg["pool"])].set_index("concentration")
    t = f.noise_in_amplitude(x, q.baseline_V, s.signal_above_base_V, s.droplet_sd_mV / 1000, s.cv_pct, rng)
    rows.append(t.assign(day=day, pool=cfg["pool"]))
compare("noise_in_amplitude.csv", pd.concat(rows), ["day", "pool", "concentration"])

# --- background
vt = pd.concat([f.vt_background_table(cfg["exp"]).assign(day=day) for day, cfg in DAYS.items()], ignore_index=True)
compare("vt_baseline_noise_both_days.csv", vt, ["day", "run_id"])
summ = vt[~vt.clogged].groupby("day").agg(n_vts=("vt_file", "size"), baseline_min_V=("baseline_V", "min"), baseline_max_V=("baseline_V", "max"),
                                          noise_sd_median_mV=("noise_sd_mV", "median"), p2p_median_mV=("p2p_noise_mV", "median"),
                                          wander_median_mV=("wander_mV", "median"), wander_max_mV=("wander_mV", "max")).round(3).reset_index()
compare("vt_baseline_noise_summary.csv", summ, ["day"])
sb = []
for day, cfg in DAYS.items():
    base = float(cfg["ds"].set_index("run_id").loc[cfg["pool"], "vt_baseline_V"])
    t = f.signal_to_background(snr[(snr.day == day) & (snr.run_id == cfg["pool"])], base)
    sb.append(t.assign(day=day, run_id=cfg["pool"]))
compare("signal_to_background_pools.csv", pd.concat(sb), ["day", "run_id", "concentration"])

print("\nSUMMARY:", {k: ("OK" if v == 0 else f"{v} mismatches") for k, v in RESULTS.items()})
