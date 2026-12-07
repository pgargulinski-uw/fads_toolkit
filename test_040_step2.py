"""Verification of fads_tools 0.4.0 steps 2a + 2: two VTs per run, laser-off and no-droplets references.
Works on scratch copies in the temp folder (FADS_data is only read); checkpoints are copied to that folder.
Case A: 261201 06b with VT 06 pool as before / VT 06 pool 2 as after (expected 0.688 / 0.717 V, +29 mV), a synthetic
laser-off trace (0.050 V) and day-3 VT 04 as no-droplets trace (mechanics only).
Case B: day-3 runs 01/02 with a temporary runs.csv (VT before + after), day-3 VT 04 as no-droplets trace.
Usage: python test_040_step2.py"""
import sys, shutil, tempfile, numpy as np, pandas as pd, yaml
from pathlib import Path
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
import fads_tools as f

S = Path(tempfile.gettempdir()) / "fads_test_040_step2"; shutil.rmtree(S, ignore_errors=True)   # scratch copies only
REAL = td.DATA_ROOT
D = S / "data"; A = S / "analysis"
p = yaml.safe_load(open(td.TOOLKIT / "defaults.yaml", encoding="utf-8"))["params"]
print(f"fads_tools {f.__version__}")


def mkrun(exp, folder, rid):
    d = A / exp / "runs" / f"run_{rid}"; d.mkdir(parents=True)
    e = dict(name=exp, data_folder=folder, **({"raw_subfolder": td.raw_sub("day3")} if folder == td.data_name("day3") else {}))
    yaml.safe_dump(dict(run_id=rid, experiment=e, signal_pmt=2, params=p), open(d / "config.yaml", "w", encoding="utf-8"), allow_unicode=True)
    return d


def show(res2a, q):
    for l, t in res2a["flags"]:
        print(f"     2a {l}: {t}")
    print(f"     step 2 baseline_V {q['baseline_V']} ({q['baseline_source']}), flags: {len(q['flags'].split(' | '))}")


# --- case A
src = td.data("day2"); dd = D / td.data_name("day2"); dd.mkdir(parents=True)
for fn in ["VT 06 pool", "VT 06 pool 2", "droplets 06 pool noise 085"]:
    shutil.copy(src / fn, dd / fn)
shutil.copy(td.data("day3", raw=True) / "VT 04 flow with no droplets", dd / "VT no droplets (copied from day 3)")
rng = np.random.default_rng(0)
pd.DataFrame({"PMT 1 Voltage [V]": rng.normal(-0.006, 0.0005, 200000), "PMT 2 Voltage [V]": rng.normal(0.050, 0.002, 200000)}
             ).to_csv(dd / "laser off (synthetic)", sep="\t", index=False, float_format="%.6f")
rc = pd.read_csv(src / "runs.csv", dtype=str)
rc = rc[rc.run_id == "06b"].copy(); rc["vt_file"] = "VT 06 pool"; rc["vt_file_after"] = "VT 06 pool 2"
rc.to_csv(dd / "runs.csv", index=False)
yaml.safe_dump(dict(laser_off_file="laser off (synthetic)", no_droplets_file="VT no droplets (copied from day 3)"), open(dd / "experiment.yaml", "w"))
run = f.Run(mkrun(td.analysis_name("day2"), td.data_name("day2"), "06b"), data_root=D)
a = f.run_step2a(run, show=False); r = a["run"]
q = f.run_step2(run, show=False)["qc"]
print("\nCASE A (261201 06b, both VTs + both references)")
print(a["traces"][["role", "baseline_V", "trend_rel", "slow_swing_rel", "fast_sd_rel", "frac_below_baseline_dip"]].to_string(index=False))
for k in ["baseline_V", "baseline_unc_V", "baseline_change_V", "baseline_change_rel", "dark_level_V", "optical_background_V",
          "no_droplets_level_V", "baseline_minus_no_droplets_V", "no_droplets_minus_dark_V"]:
    print(f"  {k:30s} {r.get(k)}")
show(a, q)
assert abs(r["vt_before_baseline_V"] - 0.688) < 0.001 and abs(r["vt_after_baseline_V"] - 0.717) < 0.001
assert r["baseline_V"] == q["baseline_V"] == round((r["vt_before_baseline_V"] + r["vt_after_baseline_V"]) / 2, 4)   # 2a and 2 agree
assert abs(q["threshold_minus_baseline_V"] - round(0.85 - q["baseline_V"], 4)) < 1e-9
assert abs(r["dark_level_V"] - 0.050) < 0.001 and abs(r["no_droplets_level_V"] - 1.705) < 0.001
assert not any("2a (baseline) not run" in t for _, t in [tuple(s.split(": ", 1)) for s in q["flags"].split(" | ")])
for fn in ["step2a_checkpoint.png", "step2_checkpoint.png", "step2a_summary.md"]:
    shutil.copy(run.dir / fn, S / f"caseA_{fn}")

# --- case B
src = td.data("day3", raw=True); dd = D / td.data_name("day3") / td.raw_sub("day3"); dd.mkdir(parents=True)
for fn in ["VT 01 1mgml 30ulh", "VT 01 1mgml 30ulh 2", "droplets 01 1mgml 30ulh noise2",
           "VT 02 11mgml 30ulh", "VT 02 11mgml 30ulh 2", "droplets 02 01mgml 30ulh noise2", "VT 04 flow with no droplets"]:
    shutil.copy(src / fn, dd / fn)
rows = [dict(run_id="01", analysis_order=1, vt_file="VT 01 1mgml 30ulh", vt_file_after="VT 01 1mgml 30ulh 2",
             droplets_file="droplets 01 1mgml 30ulh noise2", sample="1 mg/mL", populations="1", threshold2="unknown"),
        dict(run_id="02", analysis_order=2, vt_file="VT 02 11mgml 30ulh", vt_file_after="VT 02 11mgml 30ulh 2",
             droplets_file="droplets 02 01mgml 30ulh noise2", sample="?", populations="", threshold2="unknown")]
pd.DataFrame(rows).to_csv(D / td.data_name("day3") / "runs.csv", index=False)
yaml.safe_dump(dict(no_droplets_file="VT 04 flow with no droplets"), open(D / td.data_name("day3") / "experiment.yaml", "w"))
print("\nCASE B (day 3, temporary runs.csv; no laser-off trace)")
for rid in ["01", "02"]:
    run = f.Run(mkrun(td.analysis_name("day3"), td.data_name("day3"), rid), data_root=D)
    a = f.run_step2a(run, show=False); q = f.run_step2(run, show=False)["qc"]; r = a["run"]
    print(f"  run {rid}: before {r['vt_before_baseline_V']} after {r['vt_after_baseline_V']} change {r['baseline_change_V']:+.4f} "
          f"({r['baseline_change_rel']*100:+.1f} %) mean {r['baseline_V']} ± {r['baseline_unc_V']}")
    show(a, q)
    assert r["baseline_V"] == q["baseline_V"]
    for fn in ["step2a_checkpoint.png", "step2_checkpoint.png"]:
        shutil.copy(run.dir / fn, S / f"caseB_run{rid}_{fn}")
print(f"\nall assertions OK – checkpoints in {S}")
