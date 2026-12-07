"""Verification of backlog item 13 (fads_tools 0.4.0.dev14): concentration-0 populations in step 4.
Step 4 re-run on scratch copies of all day 4 runs with step 4 (SADS 04–08, lens 04–05; FADS_analysis is only read):
  1. as accepted (config unchanged, manual centres kept): calibration.csv (centre, n, nearest, outside, manual),
     gate_composition.csv and the population labels in droplets_clean.csv identical to the accepted analysis;
     k / model / deviation identical for runs without concentration 0; for runs with it: no ∞ any more (n/a);
  2. automatic (manual centres removed) for the three runs with concentration 0 (SADS 05, SADS 06, lens 05):
     centres within 1 % of the accepted manual centres; gated counts reported vs accepted;
  3. manual override still works: a manual concentration-0 centre is used and the automatic one reported.
Checkpoints -> %TEMP%/fads_test_040_zeroconc.  Usage: python test_040_zeroconc.py
"""
import shutil, tempfile
import numpy as np, pandas as pd, yaml
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
from pathlib import Path
import fads_tools as f

S = Path(tempfile.gettempdir()) / "fads_test_040_zeroconc"; shutil.rmtree(S, ignore_errors=True)
RUNS = [("day4_sads", r) for r in ["04", "05", "06", "07", "08"]] + [("day4_lens", r) for r in ["04", "05"]]   # lens 06/07: no step 4
ZERO = {("day4_sads", "05"), ("day4_sads", "06"), ("day4_lens", "05")}
print(f"fads_tools {f.__version__}")
bad = {}


def scratch(alias, rid, tag, edit=None):
    src = td.analysis(alias) / "runs" / f"run_{rid}"
    dst = S / alias / tag / "runs" / f"run_{rid}"; dst.mkdir(parents=True)
    cfg = yaml.safe_load(open(src / "config.yaml", encoding="utf-8"))
    if edit:
        edit(cfg)
    yaml.safe_dump(cfg, open(dst / "config.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
    for sub in ["tables", "cache"]:
        if (src / sub).exists():
            shutil.copytree(src / sub, dst / sub)
    return src, f.Run(dst)


def same(a, b, cols):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if len(a) != len(b):
        return [f"rows {len(a)} vs {len(b)}"]
    out = []
    for c in cols:
        x, y = a[c], b[c]
        if x.dtype.kind in "fi" and y.dtype.kind in "fi":
            ok = np.isclose(x.astype(float), y.astype(float), rtol=0, atol=1e-9, equal_nan=True).all()
        else:
            ok = (x.astype(str) == y.astype(str)).all()
        if not ok:
            out.append(c)
    return out


# 1. as accepted
for alias, rid in RUNS:
    src, run = scratch(alias, rid, "accepted")
    r = f.run_step4(run, show=False)
    old = pd.read_csv(src / "tables" / "calibration.csv", dtype={"run_id": str})
    new = pd.read_csv(run.table("calibration.csv"), dtype={"run_id": str})
    base_cols = ["run_id", "concentration", "unit", "center_V", "n", "n_nearest", "outside_pct", "manual"]
    k_cols = ["k_V_per_unit", "model_V", "deviation_pct"]
    diff = same(new, old, base_cols + ([] if (alias, rid) in ZERO else k_cols))
    gc_new = pd.read_csv(run.table("gate_composition.csv"), dtype={"run_id": str})
    gc_old = pd.read_csv(src / "tables" / "gate_composition.csv", dtype={"run_id": str})
    diff += [f"gate_composition.{c}" for c in same(gc_new, gc_old, list(gc_old.columns))]
    dn = pd.read_csv(run.table("droplets_clean.csv")); do = pd.read_csv(src / "tables" / "droplets_clean.csv")
    diff += [f"droplets_clean.{c}" for c in same(dn, do, ["population", "concentration"])]
    label = f"{alias} run {rid}"
    if (alias, rid) in ZERO:
        inf_left = bool(np.isinf(new[k_cols].astype(float).to_numpy()).any())
        diff += ["∞ still in k / model / deviation"] if inf_left else []
        print(f"{label}: as accepted – {'identical' if not diff else diff}; k old {old.k_V_per_unit.tolist()} -> new {new.k_V_per_unit.round(4).tolist()}, "
              f"deviation old {old.deviation_pct.round(1).tolist()} -> new {new.deviation_pct.round(1).tolist()}")
        print(f"     flags: {[t for l, t in r['flags'] if 'concentration 0' in t]}")
    else:
        print(f"{label}: as accepted – {'identical' if not diff else diff}")
    bad[f"as accepted {label}"] = len(diff)
    shutil.copy(run.dir / "step4_checkpoint.png", S / f"{alias}_{rid}_accepted_step4.png")

# 2. automatic: manual centres removed
rows = []
for alias, rid in sorted(ZERO):
    def drop_manual(cfg):
        cfg["params"]["manual_centers"] = {}
    src, run = scratch(alias, rid, "automatic", drop_manual)
    r = f.run_step4(run, show=False)
    old = pd.read_csv(src / "tables" / "calibration.csv", dtype={"run_id": str}).set_index("concentration")
    new = pd.read_csv(run.table("calibration.csv"), dtype={"run_id": str}).set_index("concentration")
    for c in old.index:
        dev = (new.loc[c, "center_V"] / old.loc[c, "center_V"] - 1) * 100
        rows.append(dict(run=f"{alias} {rid}", concentration=c, center_manual=old.loc[c, "center_V"], center_auto=round(new.loc[c, "center_V"], 4),
                         diff_pct=round(dev, 2), n_accepted=int(old.loc[c, "n"]), n_auto=int(new.loc[c, "n"]), rule=new.loc[c, "center_rule"]))
        bad[f"automatic centre within 1 % {alias} {rid} c={c:g}"] = int(not abs(dev) <= 1)
    print(f"{alias} run {rid}: automatic – k {_k if (_k := new.k_V_per_unit.iloc[0]) == _k else 'n/a'}; flags: {[t for _, t in r['flags']]}")
    shutil.copy(run.dir / "step4_checkpoint.png", S / f"{alias}_{rid}_automatic_step4.png")
auto = pd.DataFrame(rows); auto.to_csv(S / "automatic_vs_manual.csv", index=False)
print("\nautomatic vs accepted manual centres\n" + auto.to_string(index=False))

# 3. manual override: a deliberately different concentration-0 centre on SADS 05
def set_manual(cfg):
    cfg["params"]["manual_centers"] = {0.0: 0.07}
src, run = scratch("day4_sads", "05", "override", set_manual)
r = f.run_step4(run, show=False); cal = pd.read_csv(run.table("calibration.csv"))
ok = cal.center_V.iloc[0] == 0.07 and abs(cal.center_auto_V.iloc[0] - 0.0609) < 5e-4 and cal.center_rule.iloc[0].startswith("manual")
ok &= any("manual centre 0.07 V used" in t for _, t in r["flags"])
bad["manual override used, automatic reported"] = int(not ok)
print(f"\noverride: centre {cal.center_V.iloc[0]}, automatic {cal.center_auto_V.iloc[0]:.4f}, rule '{cal.center_rule.iloc[0]}', n {cal.n.iloc[0]}")

print("\nSUMMARY:", {k: "OK" if v == 0 else v for k, v in bad.items()}, f"\nfigures in {S}")
