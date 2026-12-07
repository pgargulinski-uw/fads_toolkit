"""Verification of backlog item 6 (fads_tools 0.4.0): Fig. 1 design + file timing.
  1. file_timing_table for 261201 day 2 reproduces 00_intake/timeline.csv (save time of every file) and
     06_comparison/tables/baseline_over_day.csv (VT baseline, 20th-percentile segment range) to the decimal;
     run 03 is the only clog suspect; thresholds 01 = 0.60 assumed, 04/05 unknown, 06b = 0.85 from runs.csv;
  2. Fig. 1 for day 1 and day 2 → %TEMP%/fads_test_040_timing. FADS_data / FADS_analysis are only read.
Usage: python test_040_timing.py
"""
import sys, os, tempfile
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd
from pathlib import Path
import fads_tools as f

A = td.ANALYSIS_ROOT
S = Path(tempfile.gettempdir()) / "fads_test_040_timing"; S.mkdir(exist_ok=True)
print(f"fads_tools {f.__version__}")
bad = {}

E2 = td.analysis("day2")
t = f.file_timing_table(E2)
print(t[["file", "role", "run_id", "saved", "baseline_V", "seg_p20_min_V", "seg_p20_max_V", "threshold_V", "threshold_source",
         "vt_to_droplets_min", "clog_suspect"]].to_string())
tl = pd.read_csv(E2 / "00_intake" / "timeline.csv"); tl["saved"] = pd.to_datetime(tl.saved)
m = tl.merge(t, on="file", how="outer", suffixes=("_07", ""), indicator=True)
bad["timeline files"] = int((m._merge != "both").sum())
bad["timeline times"] = int((m.saved != m.saved_07).sum())
print(f"  [timeline] {len(tl)} files; missing/extra {bad['timeline files']}, time differences {bad['timeline times']}")
bo = pd.read_csv(E2 / "06_comparison" / "tables" / "baseline_over_day.csv", dtype={"run_id": str})
m = bo.merge(t, left_on="vt_file", right_on="file", suffixes=("_07", ""))
n = 0
for c in ["baseline_V", "seg_p20_min_V", "seg_p20_max_V"]:
    d = ~np.isclose(m[c], m[c + "_07"], rtol=0, atol=5e-5)
    n += int(d.sum())
    if d.any(): print(m.loc[d, ["vt_file", c, c + "_07"]])
bad["baseline_over_day"] = n + (len(m) != len(bo))
print(f"  [baseline_over_day] {len(m)}/{len(bo)} VTs, {n} differences")
dr = t[t.role == "droplets"].set_index("run_id")
exp_thr = {"01": (0.60, "assumed"), "04": (np.nan, "unknown"), "05": (np.nan, "unknown"), "06b": (0.85, "metadata")}
n = 0
for rid, (v, s) in exp_thr.items():
    r = dr.loc[rid]
    if not ((np.isnan(v) and np.isnan(r.threshold_V)) or r.threshold_V == v) or r.threshold_source != s:
        n += 1; print(f"  threshold {rid}: {r.threshold_V} {r.threshold_source} (expected {v} {s})")
bad["thresholds"] = n
bad["clog"] = int(set(t[t.clog_suspect].run_id) != {"03"})
f.fig1_file_timing(t, S / "day2_fig1.png", exp_label="261201 day 2", conc_label="PET concentration",
                   notes={"laser+detector.png": "screenshot: laser + detector\n(Noise Level 0.6)",
                          "culprit camera.png": "camera: particle\nin detection area"})

t1 = f.file_timing_table(td.analysis("day1"))
print(t1[["file", "role", "run_id", "saved", "baseline_V", "threshold_V", "threshold_source", "vt_to_droplets_min", "clog_suspect"]].to_string())
f.fig1_file_timing(t1, S / "day1_fig1.png", exp_label="261130 day 1", conc_label="PET concentration")
# 3. step 1 intake timing check on all three days (day 3: no runs.csv yet - file names only)
D = td.DATA_ROOT
res = {}
res["day 1"] = f.run_intake_timing(S / "day1_intake", experiment_dir=td.analysis("day1"), exp_label="261130 day 1",
                                   conc_label="PET concentration")
res["day 2"] = f.run_intake_timing(S / "day2_intake", experiment_dir=E2, exp_label="261201 day 2", conc_label="PET concentration",
                                   notes={"laser+detector.png": "screenshot: laser + detector", "culprit camera.png": "camera: particle"})
res["day 3"] = f.run_intake_timing(S / "day3_intake", data_dir=td.data("day3"), raw_dir=td.data("day3", raw=True),
                                   exp_label="261202 day 3", conc_label="PET concentration", expect_vt_after=True, expect_laser_off=True)
for k, r in res.items():
    print(f"\n--- {k} checks")
    print(r["checks"].to_string(max_colwidth=120))
c3 = res["day 3"]["checks"]
want = [("01", "order in run"), ("02", "names disagree"), ("03", "VT only"), ("05", "protocol"), ("06", "protocol"), ("", "protocol")]
bad["day 3 known anomalies"] = sum(not ((c3.run_id == r) & (c3.check == c)).any() for r, c in want)
c1 = res["day 1"]["checks"]
bad["day 1 run 07 order"] = int(not ((c1.run_id == "07") & (c1.check == "order in run") & (c1.level == "warning")).any())
# 4. written description: day 1 has none (warning); synthetic day 3 description with planted errors
bad["day 1 no description"] = int(not ((c1.check == "description") & (c1.level == "warning")).any())
desc = S / "description_test.md"
desc.write_text("""# Experiment description - 261202 day 3 (TEST, planted errors)

## Setup
- test

## Run log
| run | VT file(s) | droplets file | sample | threshold [V] | flow [uL/h] | time | comment |
|---|---|---|---|---|---|---|---|
| 01 | VT 01 1mgml 30ulh; VT 01 1mgml 30ulh 2 | droplets 01 1mgml 30ulh noise2 | 1 | 2 | 30 | 13:16 | ok |
| 02 | VT 02 11mgml 30ulh | droplets 02 01mgml 30ulh noise2 | 0.1 | 2 | 30 | 13:23 | ok |
| 03 | VT 03 1+01mgml 30ulh | - | 0.1 + 1 |  | 30 | 13:27 | no droplets file |
| 05 | VT 05 05mgml | droplets 05 05mgml noise1.7 | 0.5 | 1.5 | 30 | 13:45 | planted: threshold, file name |
| 06 | VT 06 04mgml | droplets 06 04mgml 30ulh noise2.1 | 0.6 | 2.1 | 30 | 15:10 | planted: sample, time |
| 07 |  |  | 0.8 |  |  |  | planted: no files |
""", encoding="utf-8")
r3 = f.run_intake_timing(S / "day3_intake_desc", data_dir=td.data("day3"), raw_dir=td.data("day3", raw=True),
                         exp_label="261202 day 3 (test description)", conc_label="PET concentration",
                         expect_vt_after=True, expect_laser_off=True, description=desc)
cd = r3["checks"][r3["checks"].check.str.startswith("description")]
print("\n--- day 3 description checks\n" + cd.to_string(max_colwidth=130))
want = [("05", "threshold 1.5"), ("05", "not found"), ("06", "concentration 0.6"), ("06", "time 15:10"), ("07", "no VT / droplets"), ("04", "not in the description")]
bad["day 3 description planted errors"] = sum(not ((cd.run_id == r) & cd.message.str.contains(m, regex=False)).any() for r, m in want)
bad["day 3 description no false flags"] = int(cd.run_id.isin(["01", "02", "03"]).any())
print("\nSUMMARY:", {k: "OK" if v == 0 else v for k, v in bad.items()}, f"\nfigures in {S}")
