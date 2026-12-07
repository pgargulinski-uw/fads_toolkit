"""Verification of backlog item 5 (fads_tools 0.4.0): pool composition counted both ways.
  1. pool_composition_both reproduces 261201 07_day1_vs_day2/tables/pool_composition_gated_vs_nearest.csv
     (day 1 pools 14a, 14b; day 2 pool 06b) – every count and fraction, and the unassigned totals;
  2. n_gated equals the gated counts that step 6B pool_composition uses (populations_summary n);
  3. step 6B checkpoint for 261130 with the nearest-population layer (pcn) → %TEMP%/fads_test_040_composition.
FADS_analysis is only read.  Usage: python test_040_composition.py
"""
import sys, re, tempfile
from pathlib import Path
sys.argv = [sys.argv[0], "0"]          # run test_030 setup only (day 1 step 6 inputs), no checks
exec(open(Path(__file__).resolve().with_name("test_030.py"), encoding="utf-8").read())
import fads_tools as f

old = pd.read_csv(td.analysis("day2") / "07_day1_vs_day2" / "tables" / "pool_composition_gated_vs_nearest.csv",
                  dtype={"run_id": str})
S = Path(tempfile.gettempdir()) / "fads_test_040_composition"; S.mkdir(exist_ok=True)
print(f"fads_tools {f.__version__}")
bad = {}
for day, exp, pools in [("day 1", td.analysis("day1"), ["14a", "14b"]), ("day 2", td.analysis("day2"), ["06b"])]:
    new = f.pool_composition_both(exp, pools, sig=2)
    o = old[old.day == day]
    per = o[o.concentration.notna()].merge(new, on=["run_id", "concentration"], suffixes=("_07", ""))
    n = 0
    for c in ["n_gated", "n_nearest", "frac_gated", "frac_nearest"]:
        dd = (per[c] - per[c + "_07"]).abs() > 1e-9
        if dd.any():
            n += int(dd.sum()); print(f"  [{day}] MISMATCH {c}:\n{per.loc[dd, ['run_id', 'concentration', c, c + '_07']]}")
    for r in o[o.concentration.isna()].itertuples():
        q = new[new.run_id == r.run_id].iloc[0]
        un = int(re.match(r"(\d+)", r.note).group(1))
        ok = q.n_gated_total == r.n_gated and q.n_nearest_total == r.n_nearest and q.n_unassigned == un
        n += 0 if ok else 1
        print(f"  [{day} {r.run_id}] totals gated {q.n_gated_total}/{r.n_gated}, nearest {q.n_nearest_total}/{r.n_nearest}, "
              f"unassigned {q.n_unassigned}/{un} -> {'OK' if ok else 'MISMATCH'}")
    # 2. gated counts = populations_summary n (what pool_composition uses)
    for rid in pools:
        ps = f._pops(exp, rid).set_index("concentration")["n"]
        g = new[new.run_id == rid].set_index("concentration")["n_gated"]
        if not (ps.reindex(g.index) == g).all():
            n += 1; print(f"  [{day} {rid}] n_gated differs from populations_summary n")
    bad[day] = n
    print(f"  [{day}] {len(per)} rows vs 07 table -> {'OK' if not n else 'MISMATCH'}")
    print(new[["run_id", "concentration", "n_gated", "n_nearest", "frac_gated", "frac_nearest", "diff_pct_points"]].to_string(index=False))

# 3. step 6B checkpoint with the layer (day 1)
pcn = f.pool_composition_both(EXP, ["14a", "14b"], sig=2)
mix = mixture_composition(d2, MIX_RUNS, EXP, rc, sig=2)
sp_df = subpop_fractions(d2, ["01a","01b","02a","02b","04","05","07","08","10","11"], ["03a","03b","06","09","12"], EXP, rc)
rates = vt_rates(d2, EXP, ["01a","02a","03a","04","05","06","07","08","09","10","11","12","13","14b"], rc)
f.plot_step6b_checkpoint(d2, detection_settings_table(d2, stt), rates, mix, pool_composition(d2, ["14a", "14b"]), sp_df,
                         cv_table(d2), stt, out_png=S / "step6b_with_nearest.png", pool_ids=["14a", "14b"], empty_run_id="13",
                         signal_pmt=2, exp_label="261130 day 1 (test)", pcn=pcn)
print("\nSUMMARY:", {k: "OK" if v == 0 else v for k, v in bad.items()}, f"\nfigure: {S / 'step6b_with_nearest.png'}")
