"""Verification of backlog item 11 (fads_tools 0.4.0.dev21): VT-area readout + length rule C as toolkit functions.
Port of the day-4 analysis scripts (SADS/lens 06_comparison/step6.py `vt_pulses`, 07_SADS_vs_lens/compare.py rule C);
must reproduce their tables to the decimal:
  1. vt_area_run_pulses on every VT of day 4 SADS (runs 04–08) and lens (04–07) = the stored vt_pulses_all.csv
     (same pulses, every column to 1e-9 relative);
  2. vt_area_readouts (SADS) = SADS/06_comparison/tables/classes_rule_C.csv (n, removed %, class shares, 1 decimal);
  3. vt_area_readouts (SADS and lens, lens C+ amplitude < 2.5 V) = 07_SADS_vs_lens/tables/readouts_rel_to_C_minus.csv
     (every numeric column, 4 decimals; the 'status' column is a human judgement and not produced);
  4. run_vt_area_comparison end-to-end on both chips into a scratch folder: same tables, checkpoint written, chip and
     gain in the header, no flags; run_vt_area on a scratch run folder (day 4 SADS 04): summary + figure written.
FADS_data / FADS_analysis are only read; outputs -> %TEMP%/fads_test_040_vtarea.  Usage: python test_040_vtarea.py
"""
import shutil, tempfile
import numpy as np, pandas as pd, yaml
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
from pathlib import Path
import fads_tools as f

S = Path(tempfile.gettempdir()) / "fads_test_040_vtarea"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
print(f"fads_tools {f.__version__}")
bad = {}
EXP = td.analysis("day4_sads").parent               # day-4 analysis (chip subfolders + chip comparison)
CMP = [p for p in EXP.iterdir() if p.is_dir() and (p / "tables" / "readouts_rel_to_C_minus.csv").exists()][0]
RUNS = {"day4_sads": {"C−": "04", "C+": "05", "Enzyme 1": "07", "Enzyme 2": "08"},
        "day4_lens": {"C−": "04", "C+": "05", "Enzyme 1": "06", "Enzyme 2": "07"}}
ALL = {"day4_sads": ["04", "05", "06", "07", "08"], "day4_lens": ["04", "05", "06", "07"]}
AMP = {"day4_sads": None, "day4_lens": {"C+": (0, 2.5)}}
NUM = f.VT_AREA_COLS


def same(a, b, cols, rtol=1e-9, atol=1e-12):
    return all(np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=rtol, atol=atol, equal_nan=True) for c in cols)


# 1. pulses
pulses = {}
for alias in RUNS:
    an = td.analysis(alias)
    v = pd.concat([f.vt_area_run_pulses(f.Run(an / "runs" / f"run_{rid}")) for rid in ALL[alias]], ignore_index=True)
    pulses[alias] = v
    old = pd.read_csv(an / "06_comparison" / "tables" / "vt_pulses_all.csv", dtype={"run_id": str})
    ok = len(v) == len(old) and (v.run_id.values == old.run_id.values).all() and (v.file.values == old.file.values).all() and same(v, old, NUM)
    if "vt_s" in old:
        ok = ok and same(v, old, ["vt_s"])
    print(f"{alias}: {len(v)} pulses (stored {len(old)}) -> {'identical' if ok else 'DIFFERENT'}")
    if not ok and len(v) == len(old):
        for c in NUM:
            d = np.nanmax(np.abs(v[c].to_numpy(float) - old[c].to_numpy(float)))
            print(f"   max |diff| {c}: {d:.3g}")
    bad[f"{alias}: every VT pulse identical to vt_pulses_all.csv"] = int(not ok)


def readouts(alias):
    v = pulses[alias]
    return f.vt_area_readouts({k: v[v.run_id == rid] for k, rid in RUNS[alias].items()}, amp_range=AMP[alias])


# 2. classes rule C (SADS)
r = readouts("day4_sads"); cl = r["classes"]
old = pd.read_csv(td.analysis("day4_sads") / "06_comparison" / "tables" / "classes_rule_C.csv")
num = ["n", "removed_long_pct", "C_plus_like", "between", "C_minus_like"]
ok = (cl[["sample", "on"]].values == old[["sample", "on"]].values).all() and same(cl.round(1), old, num, rtol=0, atol=1e-9)
print(f"SADS classes_rule_C: {'identical' if ok else 'DIFFERENT'}  (rule-C cutoff {r['cutoff_us']:.0f} µs)")
if not ok:
    print(cl.round(1).to_string()); print(old.to_string())
bad["SADS classes_rule_C.csv reproduced"] = int(not ok)

# 3. readouts relative to C−, both chips
old = pd.read_csv(CMP / "tables" / "readouts_rel_to_C_minus.csv")
num = ["n_all", "n_rule", "frac_removed_long", "area_rel_rule", "amp_rel_rule", "area_rel_all", "n_window", "area_rel_window"]
for alias, chip in [("day4_sads", "SADS"), ("day4_lens", "lens")]:
    ro = readouts(alias)["readouts"].set_index("sample"); o = old[old.chip == chip].set_index("sample")
    ro = ro.loc[o.index]
    ok = same(ro.round(4), o, num, rtol=0, atol=1e-9)
    print(f"{chip} readouts_rel_to_C_minus: {'identical' if ok else 'DIFFERENT'}")
    if not ok:
        print(ro[num].round(4).to_string()); print(o[num].to_string())
    bad[f"{chip}: readouts_rel_to_C_minus.csv reproduced (4 decimals)"] = int(not ok)

# 4. end-to-end into scratch folders
for alias in RUNS:
    an = td.analysis(alias)
    res = f.run_vt_area_comparison(an, RUNS[alias], S / alias, amp_range=AMP[alias], exp_label=alias)
    t = pd.read_csv(S / alias / "tables" / "vt_area_readouts.csv")
    md = (S / alias / "step6_vt_area_summary.md").read_text(encoding="utf-8")
    ok = (S / alias / "step6_vt_area_checkpoint.png").exists() and len(t) == 3 and not res["flags"] and "chip " in md and "gain " in md \
        and same(t.set_index("sample").loc[["Enzyme 1", "Enzyme 2", "C+"]], readouts(alias)["readouts"].set_index("sample").loc[["Enzyme 1", "Enzyme 2", "C+"]], num)
    print(f"{alias} run_vt_area_comparison: {len(res['pulses'])} pulses, flags {res['flags']}, checkpoint {'ok' if ok else 'PROBLEM'}")
    bad[f"{alias}: run_vt_area_comparison writes the same tables + checkpoint, no flags"] = int(not ok)

src = td.analysis("day4_sads") / "runs" / "run_04"; rd = S / "scratch_analysis" / "x" / "runs" / "run_04"; rd.mkdir(parents=True)
cfg = yaml.safe_load(open(src / "config.yaml", encoding="utf-8"))
yaml.safe_dump(cfg, open(rd / "config.yaml", "w", encoding="utf-8"), allow_unicode=True)
out = f.run_vt_area(f.Run(rd))
s = out["summary"]; v = pulses["day4_sads"]; d4 = v[(v.run_id == "04") & (v.dur_ext_us >= 1000)]
ok = (rd / "vt_area_checkpoint.png").exists() and (rd / "tables" / "vt_area_summary.csv").exists() and s["n_droplets"] == len(d4) \
    and np.isclose(s["area_med_Vus"], d4.area_Vus.median()) and s["chip"] == "SADS v9"
print(f"run_vt_area day4 SADS 04 (scratch): {s['n_droplets']} droplets, area median {s['area_med_Vus']:.1f} V·µs, "
      f"{s['droplets_per_s']:.1f}/s, chip {s['chip']} -> {'ok' if ok else 'PROBLEM'}")
bad["run_vt_area on a scratch run: summary + figure, same droplets as the comparison"] = int(not ok)

print("\n" + "\n".join(f"{'OK  ' if v == 0 else 'FAIL'} {k}" + ("" if v == 0 else f" ({v})") for k, v in bad.items()))
print("ALL OK" if not any(bad.values()) else "SOME CHECKS FAILED")
