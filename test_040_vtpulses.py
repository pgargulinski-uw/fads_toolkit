"""0.4.0.dev11 – VT-pulse readout (backlog item 10): the toolkit port must reproduce the prototype tables to the decimal.
Prototype: day 3 analysis folder, 06_comparison/step6.py (pulses + populations) and pre/vt_pulse_analysis.py
(day 1 validation, run 02 threshold capture). run_vt_readout is exercised on a scratch copy of 261202 run 02.
The prototype used det_v 0.08 V (default 0.03 V since 0.4.0.dev15) - passed explicitly here."""
import sys, shutil, tempfile
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import fads_tools as f
DATA = td.DATA_ROOT; E3 = td.analysis("day3")
res = {}
typed = pd.read_csv(E3 / "06_comparison/tables/vt_pulses_typed.csv", dtype={"run_id": str})
popsP = pd.read_csv(E3 / "06_comparison/tables/populations_all_sources.csv", dtype={"run_id": str}); popsP = popsP[popsP.source == "VT pulses"]
SPEC = [("day 3", "01", td.data("day3", raw=True), ["VT 01 1mgml 30ulh", "VT 01 1mgml 30ulh 2"], {1.0: (0.8, 2.5)}),
        ("day 3", "02", td.data("day3", raw=True), ["VT 02 11mgml 30ulh", "VT 02 11mgml 30ulh 2"], {0.1: (0.12, 0.5)}),
        ("day 3", "03", td.data("day3", raw=True), ["VT 03 1+01mgml 30ulh", "VT 03 1+01mgml 30ulh 2"], {0.1: (0.12, 0.5), 1.0: (0.8, 2.5)}),
        ("day 3", "05", td.data("day3", raw=True), ["VT 05 05mgml"], {0.5: (0.3, 0.8)}),
        ("day 3", "06", td.data("day3", raw=True), ["VT 06 04mgml"], {0.4: (0.3, 0.8)}),
        ("day 2", "01", td.data("day2"), ["VT 01 02mgml"], {0.2: (0.15, 1.0)}),
        ("day 2", "04", td.data("day2"), ["VT 04 1mgml"], {1.0: (0.8, 3.5)}),
        ("day 2", "05", td.data("day2"), ["VT 05 01mgml"], {0.1: (0.08, 0.6)})]
cols = ["t_s", "local_base_V", "peak_raw_V", "amp_raw_V", "amp_sm_V", "fwhm_sm_us"]
ok_p, ok_pop, ok_typ = True, True, True
for day, rid, raw, files, bands in SPEC:
    ps = []
    for fn in files:
        q = f.vt_local_pulses(f.load_vt(raw / fn).pmt2.to_numpy(np.float64), det_v=0.08); q.insert(0, "file", fn); ps.append(q)
    p = pd.concat(ps, ignore_index=True)
    ref = typed[(typed.day == day) & (typed.run_id == rid)].reset_index(drop=True)
    same = len(p) == len(ref) and all(np.allclose(p[c].round(5), ref[c], atol=1e-9) for c in cols)
    ok_p &= same
    pops, typ = f.vt_local_populations(p, {f"{c:g}": b for c, b in bands.items()})
    rtyp = ref.type.str.replace(r" \(.*", "", regex=True).str.replace("long", "long").str.replace("short", "short")
    mt = typ.replace({"long": "long (≥ 2400 µs)", "short": "short (< 400 µs)"})
    ok_typ &= bool((mt.values == ref.type.values).all())
    for r in pops.itertuples():
        q = popsP[(popsP.day == day) & (popsP.run_id == rid) & (np.isclose(popsP.conc, float(r.label)))].iloc[0]
        ok_pop &= (r.n == q.n) and all(abs(getattr(r, a) - q[a]) < 5e-5 for a in ["median_V", "p25_V", "p75_V", "mode_V"]) and abs(r.cv_pct - q.cv_pct) < 5e-3
    print(f"{day} run {rid}: pulses {len(p)} vs {len(ref)} – {'same' if same else 'DIFFERENT'}")
res["pulses identical (8 runs, 6 columns, 5 decimals)"] = ok_p
res["pulse types identical"] = ok_typ
res["main populations identical (n, median, IQR, mode, CV)"] = ok_pop
# day 1 validation values
V = pd.read_csv(E3 / "06_comparison/pre/validation.csv", dtype={"run_id": str})
d1 = pd.read_csv(td.data("day1") / "runs.csv", dtype=str).fillna("").set_index("run_id"); okv = True
for r in V[V.day == "day 1"].itertuples():
    p = f.vt_local_pulses(f.load_vt(td.data("day1") / d1.loc[r.run_id, "vt_file"]).pmt2.to_numpy(np.float64), det_v=0.08)
    okv &= abs(p.amp_raw_V.median() - r.vt_amp_raw_V) < 5e-5 and abs(p.amp_sm_V.median() - r.vt_amp_sm_V) < 5e-5 and len(p) == r.n_vt
res["day 1 validation medians identical (7 runs)"] = okv
# run 02 threshold capture (prototype: all pulses, threshold 2.0 V: 2.3 % reached, advice 0.11 V)
r2 = typed[(typed.day == "day 3") & (typed.run_id == "02")]
tc = f.threshold_capture(r2, threshold_V=2.0)
res["run 02 capture: 2.3 % reached, advice 0.11 V, gap 0.431 V"] = round(tc["share_reached"], 3) == 0.023 and round(tc["advice_V"], 2) == 0.11 and round(tc["gap_median_V"], 3) == 0.431
# run_vt_readout on a scratch copy of run 02
with tempfile.TemporaryDirectory() as tmp:
    rd = Path(tmp) / td.analysis_name("day3") / "runs" / "run_02"; rd.mkdir(parents=True)
    shutil.copy(E3 / "runs/run_02/config.yaml", rd / "config.yaml")
    run = f.Run(rd, data_root=DATA); out = f.run_vt_readout(run, bands={"0.1": (0.12, 0.5)}, det_v=0.08)
    q = out["populations"].iloc[0]; ref = popsP[(popsP.day == "day 3") & (popsP.run_id == "02")].iloc[0]
    res["run_vt_readout run 02: same population, files written"] = (q.n == ref.n and abs(q.median_V - ref.median_V) < 5e-5
        and all((rd / x).exists() for x in ["cache/vt_local_pulses.csv", "tables/vt_readout.csv", "tables/threshold_capture.csv", "vt_readout_checkpoint.png", "vt_readout_summary.md"]))
    shutil.copy(rd / "vt_readout_checkpoint.png", Path(tempfile.gettempdir()) / "fads_test_040_vtreadout_run02.png")
    print((rd / "vt_readout_summary.md").read_text(encoding="utf-8"))
print("SUMMARY:", {k: "OK" if v else "FAIL" for k, v in res.items()})
