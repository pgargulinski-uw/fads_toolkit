"""Verification of fads_tools 0.3.0 step-6 functions against 261130 ground-truth tables.

Usage:  python test_030.py [check numbers, e.g. 1 2 3 4]   (default: all)
"""
import sys
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import os
import matplotlib; matplotlib.use("Agg")
from fads_tools import *
import fads_tools
import pandas as pd, numpy as np
from pathlib import Path

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

EXP  = td.analysis("day1")
DATA = td.data("day1")
TBL  = EXP / "06_comparison" / "tables"
rc   = read_runs_csv(DATA / "runs.csv")
VT_SOURCE = {"01b": "01a", "02b": "02a", "03b": "03a", "14a": "14b"}
EXTRA = {
    "14a": "baseline during recording ~0.05 V above VT (14a vs 14b fit; 74 % noise triggers impossible 7 σ below threshold)",
    "14b": "VT 14 saved before both pool files; baseline drifted between 14a and 14b (see 14a)",
}
PAIRS = [("01a","01b",0.1),("02a","02b",1.0),("03a","03b",0.1),("03a","03b",1.0),
         ("05","06",0.2),("04","06",0.8),("08","09",0.3),("07","09",0.6),
         ("11","12",0.4),("10","12",0.5),("01a","03a",0.1),("02a","03a",1.0)]
MIX_RUNS = ["03a","03b","06","09","12"]

CHECKS = [int(a) for a in sys.argv[1:]] or list(range(1, 8))
RESULTS = {}
print(f"fads_tools {fads_tools.__version__} ({fads_tools.__date__})")


def gt(name, dtype=None):
    return pd.read_csv(TBL / name, dtype={"run_id": str, "pool": str, **(dtype or {})})


def compare(new, old, keys, cols, dp=4, rename=None, label=""):
    """Compare numeric/string columns of two tables joined on keys. Returns n mismatches."""
    new = new.rename(columns=rename or {})
    for k in keys:
        for t in (new, old):
            if t[k].dtype == object:
                t[k] = t[k].astype(str)
            else:
                t[k] = t[k].round(6)
    m = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    bad = 0
    only = m[m["_merge"] != "both"]
    if len(only):
        print(f"  [{label}] rows not in both:\n{only[keys + ['_merge']].to_string()}")
        bad += len(only)
    m = m[m["_merge"] == "both"]
    for c in cols:
        a, b = m[f"{c}_old"], m[f"{c}_new"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            diff = ~(np.isclose(a.round(dp), b.round(dp), atol=0.6 * 10**-dp, equal_nan=True))
        else:
            diff = a.fillna("").astype(str).str.strip() != b.fillna("").astype(str).str.strip()
        if diff.any():
            bad += int(diff.sum())
            print(f"  [{label}] MISMATCH in {c}:")
            print(m.loc[diff, keys + [f"{c}_old", f"{c}_new"]].to_string())
    print(f"  [{label}] {len(m)} rows compared, {len(cols)} cols -> {'OK' if bad == 0 else f'{bad} mismatches'}")
    return bad


# ---------------------------------------------------------------- 1
d = collect_populations(EXP, VT_SOURCE, rc, sig=2)
if 1 in CHECKS:
    print("\n=== 1. collect_populations ===")
    print(d[d.run_id == "14b"].sort_values("concentration")[["concentration", "median_thr_rel_V"]].round(3).to_string())
    old = gt("populations_all_runs.csv")
    num = [c for c in ["n", "median_thr_rel_V", "cv_pct", "threshold_V", "vt_baseline_V",
                       "thr_minus_base_V", "median_base_corr_V", "flow_per_sample_ulh",
                       "total_sample_flow_ulh"] if c in d.columns]
    print("  columns missing in new:", sorted(set(old.columns) - set(d.columns) - {"conc_mgml"}))
    RESULTS[1] = compare(d.copy(), old, ["run_id", "conc_mgml"], num + ["vt_from"],
                         rename={"concentration": "conc_mgml"}, label="populations")

# ---------------------------------------------------------------- 2
vt_chk = vt_amplitude_check(d, EXP)
if 2 in CHECKS:
    print("\n=== 2. vt_amplitude_check ===")
    print(vt_chk[["run_id", "offset_minus_thr_base_V"]].round(3).to_string())
    old = gt("vt_amplitude_check.csv")
    cols = [c for c in old.columns if c not in ("run_id", "loading", "conc_mgml") and c in vt_chk.columns]
    RESULTS[2] = compare(vt_chk.copy(), old, ["run_id"], cols, label="vt_check")

# ---------------------------------------------------------------- 3
stt = baseline_status_map(d, vt_chk, unc_tol=0.03, extra_uncertain=EXTRA)
d2 = annotate_baseline_status(d, stt)
if 3 in CHECKS:
    print("\n=== 3. baseline_status_map ===")
    for rid, (st, note) in sorted(stt.items()):
        print(f"  {rid:4s} {st:20s} {note[:70]}")
    old = gt("populations_all_runs.csv")[["run_id", "baseline_status", "baseline_note"]].drop_duplicates("run_id")
    new = pd.DataFrame([(r, s, n) for r, (s, n) in stt.items()], columns=["run_id", "baseline_status", "baseline_note"])
    RESULTS[3] = compare(new, old, ["run_id"], ["baseline_status", "baseline_note"], label="status")

# ---------------------------------------------------------------- 4
if 4 in CHECKS:
    print("\n=== 4. pool_calibration ===")
    sg = d2[(d2.kind == "single") & (d2.total_sample_flow_ulh == 30)].sort_values("concentration")
    cal = pool_calibration(d2, ["14b", "14a"], single_subset=sg,
                           single_subset_label="single runs 30 µL/h (01a, 05, 08, 11, 10, 07, 04, 02a; 4 loadings)")
    print(cal.round(3).to_string())
    old = gt("pool_calibration.csv")
    cal2 = cal.rename(columns={"k_V_per_conc": "k_V_per_mgml"})
    cols = [c for c in old.columns if c not in ("pool", "reference") and c in cal2.columns]
    print("  columns missing in new:", sorted(set(old.columns) - set(cal2.columns)))
    RESULTS[4] = compare(cal2.copy(), old, ["pool", "reference"], cols, dp=3, label="pool_cal")

# ---------------------------------------------------------------- 5
if 5 in CHECKS:
    print("\n=== 5. detection_settings_table ===")
    ds_tbl = detection_settings_table(d2, stt)
    old = gt("detection_settings.csv")
    cols = [c for c in old.columns if c != "run_id"]
    print("  columns missing in new:", sorted(set(old.columns) - set(ds_tbl.columns)))
    RESULTS[5] = compare(ds_tbl.copy(), old, ["run_id"], [c for c in cols if c in ds_tbl.columns], label="det_settings")

# ---------------------------------------------------------------- 6
if 6 in CHECKS:
    print("\n=== 6. flow_effect ===")
    fl = flow_effect(d2, PAIRS)
    print(fl.to_string())
    old = gt("flow_effect.csv", dtype={"run_ref": str, "run_cmp": str})
    fl2 = fl.rename(columns={"concentration": "conc_mgml"})
    print("  columns missing in new:", sorted(set(old.columns) - set(fl2.columns)))
    cols = [c for c in old.columns if c not in ("run_ref", "run_cmp", "conc_mgml") and c in fl2.columns]
    RESULTS[6] = compare(fl2.copy(), old, ["run_ref", "run_cmp", "conc_mgml"], cols, label="flow")

# ---------------------------------------------------------------- 7
if 7 in CHECKS:
    print("\n=== 7. mixture_composition ===")
    mix = mixture_composition(d2, MIX_RUNS, EXP, rc, sig=2)
    print(mix.to_string())
    old = gt("mixture_composition.csv")
    mix2 = mix.rename(columns={"dim_conc": "dim_mgml", "bright_conc": "bright_mgml"})
    print("  columns missing in new:", sorted(set(old.columns) - set(mix2.columns)))
    cols = [c for c in old.columns if c != "run_id" and c in mix2.columns]
    RESULTS[7] = compare(mix2.copy(), old, ["run_id"], cols, dp=3, label="mixture")

print("\nSUMMARY:", {k: ("OK" if v == 0 else f"{v} mismatches") for k, v in RESULTS.items()})
