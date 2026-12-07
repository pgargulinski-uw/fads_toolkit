"""Verification of backlog item 15 (fads_tools 0.4.0.dev16): intake file names and the 'laser off, droplets flowing' reference.
  1. parse_file_name: every concentration in a name ('PET 05mgml PET0 mgml' -> 0.5, 0), day-4 flows ('droplets30',
     'droplets15+15' -> sample flow, 'oil600' -> oil flow, µL/h), earlier forms unchanged;
  2. step 1 WITHOUT runs.csv (day 4 as delivered, both chips): 'no laser' recognised – VT 01 laser off, VT 02 flow without
     droplets, VT 03 laser off with droplets flowing; no 'no laser-off trace' message any more;
  3. step 1 WITH runs.csv + experiment.yaml (chip folders): the three references from experiment.yaml;
  4. step 2a on scratch copies of day 4 SADS 04 and lens 04: baseline_run.csv identical to the accepted one in every accepted
     column, plus laser_off_droplets_level_V and laser_off_droplets_minus_dark_V (level = the VT 03 baseline from step 1).
FADS_data / FADS_analysis are only read; outputs -> %TEMP%/fads_test_040_intakenames.  Usage: python test_040_intakenames.py
"""
import shutil, tempfile
import numpy as np, pandas as pd, yaml
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
from pathlib import Path
import fads_tools as f

S = Path(tempfile.gettempdir()) / "fads_test_040_intakenames"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
print(f"fads_tools {f.__version__}")
bad = {}

# 1. parser
cases = {"VT 06 PET 05mgml PET0 mgml mix oil600 droplets15+15": (0.5, 0.0),
         "droplets 03 PET 05mgml PET 0mgml oil600 droplets15+15 noise01": (0.5, 0.0),
         "VT 03 1+01mgml 30ulh": (1.0, 0.1), "VT 05 01mgml": (0.1,), "droplets 02 01mgml 30ulh noise2": (0.1,),
         "VT 06 0.6mgml": (0.6,), "VT 04 flow with no droplets": ()}
n = 0
for name, want in cases.items():
    got = f.parse_file_name(name)["name_conc"]
    ok = len(got) == len(want) and np.allclose(got, want)
    n += not ok; print(f"  parse '{name}': {got} {'OK' if ok else f'expected {want}'}")
bad["parser: every concentration, earlier forms unchanged"] = n
bad["parser: threshold still read next to two concentrations"] = int(f.parse_file_name(list(cases)[1])["name_threshold"] != 0.1)
fcases = {"VT 06 PET 05mgml PET0 mgml mix oil600 droplets15+15": ((15.0, 15.0), (600.0,)),
          "droplets 04 PET 05mgml oil600 droplets30 noise012": ((30.0,), (600.0,)),
          "VT 05 C+ oil600 droplets 30": ((30.0,), (600.0,)), "VT 04 droplets15": ((15.0,), ()),
          "VT 03 1+01mgml 30ulh": ((30.0,), ()), "VT 04 flow with no droplets": ((), ()),
          "VT 03 no laser droplets on PET 05mgml": ((), ())}
n = 0
for name, (wf, wo) in fcases.items():
    p_ = f.parse_file_name(name); got = (p_["name_flow"], p_["name_oil_flow"])
    ok = got == (wf, wo)
    n += not ok; print(f"  flow '{name}': sample {got[0]}, oil {got[1]} {'OK' if ok else f'expected {(wf, wo)}'}")
bad["parser: day-4 flow notation (droplets30, droplets15+15, oil600), ulh unchanged"] = n
bad["parser: 'noise' threshold still read next to oil/droplets flows"] = int(f.parse_file_name(list(fcases)[1])["name_threshold"] != 0.12)

# 2 + 3. step 1 roles
want = {"VT 01 no laser no droplets oil on": "laser_off", "VT 02 no droplets oil on": "no_droplets",
        "VT 03 no laser droplets on PET 05mgml": "laser_off_droplets"}
for alias in ["day4_sads", "day4_lens"]:
    for mode, kw in [("without runs.csv", dict(data_dir=td.data(alias), raw_dir=td.data(alias, raw=True))),
                     ("with runs.csv", dict(data_dir=td.data(alias, raw=True)))]:
        assert (mode == "with runs.csv") == (Path(kw["data_dir"]) / "runs.csv").exists(), "test setup: runs.csv expectation"
        r = f.run_intake_timing(S / f"{alias}_{mode.replace(' ', '_')}", exp_label=f"{alias} ({mode})", expect_laser_off=True, **kw)
        t = r["table"].set_index("file") if "table" in r else r["timing"].set_index("file")
        roles = {fn: t.loc[fn, "role"] for fn in want}
        miss = [fn for fn, ro in want.items() if roles[fn] != ro]
        no_lo = r["checks"].message.str.contains("no laser-off trace").any()
        print(f"{alias} {mode}: roles {roles}; 'no laser-off trace' message: {bool(no_lo)}")
        bad[f"{alias} {mode}: three references recognised"] = len(miss) + int(no_lo)
        if mode == "with runs.csv":
            fw = r["checks"][r["checks"].message.str.contains("flow", case=False)]
            nf = int((t.name_flow.map(bool)).sum())
            print(f"{alias}: files with a sample flow in the name {nf}; flow warnings/infos {len(fw)}" + "".join("\n    " + m for m in fw.message))
            bad[f"{alias} with runs.csv: flows read from names, no flow disagreement"] = int(nf == 0) + len(fw)
        if alias == "day4_sads" and mode == "with runs.csv":
            vt03_base = float(t.loc["VT 03 no laser droplets on PET 05mgml", "baseline_V"])

# 4. step 2a with the new reference
for alias in ["day4_sads", "day4_lens"]:
    src = td.analysis(alias) / "runs" / "run_04"; dst = S / alias / "runs" / "run_04"; dst.mkdir(parents=True)
    shutil.copy(src / "config.yaml", dst / "config.yaml")
    for sub in ["tables", "cache"]:
        shutil.copytree(src / sub, dst / sub)
    run = f.Run(dst); a = f.run_step2a(run, show=False)
    old = pd.read_csv(src / "tables" / "baseline_run.csv", dtype={"run_id": str}); new = pd.read_csv(run.table("baseline_run.csv"), dtype={"run_id": str})
    cols = [c for c in old.columns if c != "flags"]
    diff = [c for c in cols if not (old[c].astype(str) == new[c].astype(str)).all()]
    flags_same = str(old["flags"].iloc[0]) == str(new["flags"].iloc[0])
    lv, dk = new.get("laser_off_droplets_level_V", pd.Series([np.nan])).iloc[0], new.get("laser_off_droplets_minus_dark_V", pd.Series([np.nan])).iloc[0]
    print(f"{alias} run 04 step 2a: accepted columns {'identical' if not diff else diff}; flags {'identical' if flags_same else 'DIFFERENT'}; "
          f"laser off + droplets {lv} V, minus laser off {dk:+.4f} V; dark {new.dark_level_V.iloc[0]} V")
    bad[f"{alias} step 2a: accepted columns + flags identical"] = len(diff) + int(not flags_same)
    bad[f"{alias} step 2a: new reference level reported"] = int(not (lv == lv and dk == dk))
    if alias == "day4_sads":
        bad["SADS step 2a level = step 1 baseline of VT 03"] = int(abs(lv - vt03_base) > 1e-4)
    shutil.copy(dst / "step2a_checkpoint.png", S / f"{alias}_04_step2a.png")
print("\nSUMMARY:", {k: "OK" if v == 0 else v for k, v in bad.items()}, f"\noutputs in {S}")
