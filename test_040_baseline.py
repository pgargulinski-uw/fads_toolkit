"""Verification of fads_tools 0.4.0 step 2a metrics (trend / slow swing / fast swing) on all VTs of
261130, 261201 and 261202 against dev/baseline_metrics_all_VTs.csv (the numbers shown in
dev/baseline_within_recording_explained.png, computed by the independent script dev/explain.py).
Usage: python test_040_baseline.py"""
import sys, glob, os
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import numpy as np, pandas as pd, yaml
import fads_tools as f

p = yaml.safe_load(open(td.TOOLKIT / "defaults.yaml", encoding="utf-8"))["params"]
ref = pd.read_csv(td.TOOLKIT / "dev" / "baseline_metrics_all_VTs.csv")
print(f"fads_tools {f.__version__}")
bad, n = 0, 0
for exp, day in [(td.data("day1", raw=True), "day 1"), (td.data("day2", raw=True), "day 2"), (td.data("day3", raw=True), "day 3")]:
    for path in sorted(glob.glob(os.path.join(exp, "VT *"))):
        x = f.load_vt(path)["pmt2"].to_numpy(np.float64)
        row, _ = f.analyse_baseline(x, p)
        r = ref[(ref.day == day) & (ref.name == os.path.basename(path))].iloc[0]
        new = dict(trend=abs(row["trend_rel"]) * 100, slow=row["slow_swing_rel"] * 100, fast=row["fast_sd_rel"] * 100)
        # reference CSV rounded to 3 decimals of %; toolkit rounds rel to 4 (trend/slow) / 5 (fast) decimals
        tol = dict(trend=0.0051, slow=0.0051, fast=0.0006)
        diff = {k: (round(new[k], 3), r[k]) for k in new if abs(new[k] - r[k]) > tol[k]}
        n += 1
        if diff:
            bad += 1; print(f"  MISMATCH {day} {os.path.basename(path)}: {diff}")
print(f"{n} VTs compared -> {'OK' if bad == 0 else f'{bad} mismatches'}")
