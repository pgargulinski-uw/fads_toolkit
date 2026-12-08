"""Verification of backlog item 9 (fads_tools 0.4.0.dev20): clog = raised baseline AND droplets as dips.
  1. step 1 (file_timing_table) on days 1–4 (both day-4 chips): the only clog suspect is day 2 run 03 (baseline ≫ session
     median and dips); no other VT has a raised baseline;
  2. step 2a flags on the real VTs: day 2 run 03 (reference = median of the other day-2 VTs) -> warning 'possible clog';
     day 3 run 03 before / after (reference = median of the other day-3 runs) -> info 'not the clog signature', no warning
     on dips (Paweł: no clog observed);
  3. synthetic rows: raised baseline without dips -> warning 'raised baseline'; dips without any reference level -> info
     'neither confirmed nor excluded'; reference trace with dips -> info;
  4. run_step2a end-to-end on a scratch copy of day 3 run 03 as the first run analysed: reference = flow-without-droplets
     level, no 'possible clog'.
FADS_data is only read; outputs -> %TEMP%/fads_test_040_clog.  Usage: python test_040_clog.py
"""
import shutil, tempfile
import numpy as np, pandas as pd, yaml
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
from pathlib import Path
import fads_tools as f

S = Path(tempfile.gettempdir()) / "fads_test_040_clog"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
print(f"fads_tools {f.__version__}")
p = yaml.safe_load(open(td.TOOLKIT / "defaults.yaml", encoding="utf-8"))["params"]
bad, tabs = {}, {}

# 1. step 1 on every dataset
for alias in ["day1", "day2", "day3", "day4_sads", "day4_lens"]:
    kw = dict(data_dir=td.data(alias, raw=True)) if alias.startswith("day4") else \
        dict(data_dir=td.data(alias), raw_dir=td.data(alias, raw=True))
    t = f.file_timing_table(**kw); tabs[alias] = t
    v = t[t.role.isin(["vt", "vt_after"]) & t.exists]
    print(f"{alias}: VT baselines {v.baseline_V.min():.3f}–{v.baseline_V.max():.3f} V, max dips {v.frac_below_baseline_dip.max()*100:.1f} %; "
          f"clog {sorted(set(v[v.clog_suspect].run_id))}, raised baseline {sorted(set(v[v.baseline_high].run_id))}")
    want = {"03"} if alias == "day2" else set()
    bad[f"step 1 {alias}: clog suspects {want or 'none'}, no other raised baseline"] = int(
        set(v[v.clog_suspect].run_id) != want or set(v[v.baseline_high].run_id) != want)
d3 = tabs["day3"]; r3 = d3[(d3.run_id == "03") & d3.role.isin(["vt", "vt_after"])]
print(f"day 3 run 03 in step 1: dips {r3.frac_below_baseline_dip.tolist()}, baseline {r3.baseline_V.tolist()}")

# 2. step 2a flags on the real VTs
def flags_for(alias, rid):
    t = tabs[alias]; v = t[t.role.isin(["vt", "vt_after"]) & t.exists]
    ref = float(v[v.run_id != rid].baseline_V.median())
    rows = []
    for r in v[v.run_id == rid].itertuples():
        x = f.load_vt(Path(t.attrs["raw_dir"]) / r.file)["pmt2"].to_numpy(np.float64)
        row, _ = f.analyse_baseline(x, p)
        rows.append(dict(role="VT after" if r.role == "vt_after" else "VT before", reference=False, **row))
    fl = [x for x in f.baseline_flags(rows, {}, ref, p) if "clog" in x[1] or "dips" in x[1] or "below baseline" in x[1]]
    print(f"{alias} run {rid} (reference {ref:.3f} V):\n" + "\n".join(f"   {l}: {m}" for l, m in fl))
    return fl

fl = flags_for("day2", "03")
bad["step 2a day 2 run 03: warning 'possible clog'"] = int(not any(l == "warning" and "possible clog" in m for l, m in fl))
fl = flags_for("day3", "03")
bad["step 2a day 3 run 03: no 'possible clog', dips reported as info"] = int(
    any("possible clog" in m for _, m in fl) or not any(l == "info" and "not the clog signature" in m for l, m in fl))

# 3. synthetic
row = dict(role="VT", reference=False, baseline_V=3.0, trend_rel=0, slow_swing_rel=0, fast_sd_rel=0, frac_below_baseline_dip=0.0)
fl = f.baseline_flags([row], {}, 0.6, p)
bad["raised baseline without dips -> warning 'raised baseline', not clog"] = int(
    not any(l == "warning" and "raised baseline" in m for l, m in fl) or any("possible clog" in m for _, m in fl))
fl = f.baseline_flags([dict(row, baseline_V=0.6, frac_below_baseline_dip=0.05)], {}, np.nan, p)
bad["dips, no reference level -> info 'neither confirmed nor excluded'"] = int(
    not any(l == "info" and "neither confirmed nor excluded" in m for l, m in fl) or any(l == "warning" for l, _ in fl))
fl = f.baseline_flags([dict(row, role="flow, no droplets", reference=True, baseline_V=0.6, frac_below_baseline_dip=0.05)], {}, 0.6, p)
bad["reference trace with dips -> info only"] = int(fl != [("info", "flow, no droplets: 5.0 % of samples > 0.3 V below baseline")])
fl = f.baseline_flags([dict(row, frac_below_baseline_dip=0.05)], {}, 0.6, p)
bad["raised baseline + dips -> one warning 'possible clog'"] = int([l for l, m in fl if "clog" in m] != ["warning"])
for l, m in fl:
    print(f"   synthetic clog: {l}: {m}")

# 4. run_step2a end-to-end, day 3 run 03 as the first run analysed (scratch copy)
D = S / "data" / td.data_name("day3"); R = D / td.raw_sub("day3"); R.mkdir(parents=True)
rc = pd.read_csv(td.data("day3") / "runs.csv", dtype=str); rc = rc[rc.run_id == "03"]
ey = yaml.safe_load(open(td.data("day3") / "experiment.yaml", encoding="utf-8"))
for fn in [rc.vt_file.iloc[0], rc.vt_file_after.iloc[0], ey["no_droplets_file"]]:
    shutil.copy(td.data("day3", raw=True) / fn, R / fn)
rc.to_csv(D / "runs.csv", index=False)
yaml.safe_dump(dict(no_droplets_file=ey["no_droplets_file"], chip=ey.get("chip")), open(D / "experiment.yaml", "w", encoding="utf-8"), allow_unicode=True)
rd = S / "analysis" / "x" / "runs" / "run_03"; rd.mkdir(parents=True)
yaml.safe_dump(dict(run_id="03", experiment=dict(name="x", data_folder=td.data_name("day3"), raw_subfolder=td.raw_sub("day3")),
                    signal_pmt=2, params=p), open(rd / "config.yaml", "w", encoding="utf-8"), allow_unicode=True)
res = f.run_step2a(f.Run(rd, data_root=S / "data"), show=False)
fl = [x for x in res["flags"] if "clog" in x[1] or "below baseline" in x[1]]
print("run_step2a day 3 run 03 (first run):\n" + "\n".join(f"   {l}: {m}" for l, m in fl))
bad["run_step2a day 3 run 03: reference = flow without droplets, no 'possible clog'"] = int(
    any("possible clog" in m for _, m in fl) or not any("flow-without-droplets level" in m for _, m in fl))

print("\n" + "\n".join(f"{'OK  ' if v == 0 else 'FAIL'} {k}" + ("" if v == 0 else f" ({v})") for k, v in bad.items()))
print("ALL OK" if not any(bad.values()) else "SOME CHECKS FAILED")
