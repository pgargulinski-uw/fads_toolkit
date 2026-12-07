"""Step 3 of the 0.3.0 handoff: regenerate step-6 checkpoint figures for 261130."""
import sys, tempfile; from pathlib import Path; sys.argv = [sys.argv[0], "0"]          # run test_030 setup only, no checks
exec(open(Path(__file__).resolve().with_name("test_030.py"), encoding="utf-8").read())

OUT = Path(tempfile.gettempdir()) / "fads_test_030_figs"; OUT.mkdir(exist_ok=True)   # never into the analysis folder

# ---- 6A
sig_ratio = signal_ratio_to_pool(d2, "14b", exclude_run_ids=["14a", "14b"])
sg = d2[(d2.kind == "single") & (d2.total_sample_flow_ulh == 30)].sort_values("concentration")
cal_full = pool_calibration(d2, ["14b", "14a"], single_subset=sg,
                            single_subset_label="single runs 30 µL/h (01a, 05, 08, 11, 10, 07, 04, 02a; 4 loadings)")
ds_tbl2 = detection_settings_table(d2, stt)
fl = flow_effect(d2, PAIRS)
plot_step6a_checkpoint(d2, vt_chk, sig_ratio, cal_full, fl, ds_tbl2, stt,
    out_png=OUT / "step6a_new.png",
    pool_ref_id="14b", pool_pair=("14b", "14a"),
    load_order=["A", "B", "C", "D", "F"], signal_pmt=2,
    single_subset=sg, exp_label="261130 day 1")
print("wrote step6a_new.png")

# pool-pair fit 14a vs 14b (handoff: 14a = 0.964*14b + 0.089 V)
pa = d2[d2.run_id == "14a"].sort_values("concentration")
pb = d2[d2.run_id == "14b"].sort_values("concentration")
k, b = np.polyfit(pb.median_thr_rel_V, pa.median_thr_rel_V, 1)
print(f"pool pair fit: 14a = {k:.3f} * 14b + {b:.3f} V")

# ---- 6B
mix = mixture_composition(d2, MIX_RUNS, EXP, rc, sig=2)
sp_df = subpop_fractions(d2, ["01a","01b","02a","02b","04","05","07","08","10","11"],
                         ["03a","03b","06","09","12"], EXP, rc)
pc = pool_composition(d2, ["14a", "14b"])
cv_df = cv_table(d2)
rates = vt_rates(d2, EXP, ["01a","02a","03a","04","05","06","07","08","09","10","11","12","13","14b"], rc)
plot_step6b_checkpoint(d2, ds_tbl2, rates, mix, pc, sp_df, cv_df, stt,
    out_png=OUT / "step6b_new.png",
    pool_ids=["14a", "14b"], empty_run_id="13", signal_pmt=2,
    exp_label="261130 day 1")
print("wrote step6b_new.png")

# ---- compare the step-6B tables that feed the figure
for name, new, keys in [("signal_ratio_vs_pool.csv", sig_ratio.rename(columns={"concentration": "conc_mgml"}), ["run_id", "conc_mgml"]),
                        ("pool_composition.csv", pc.rename(columns=lambda c: c.replace("concentration","conc_mgml").replace("n_per_conc","n_per_mgml")), ["conc_mgml"]),
                        ("subpop_fractions.csv", sp_df, ["run_id"]),
                        ("cv_all.csv", cv_df.rename(columns={"concentration": "conc_mgml"}), ["run_id", "conc_mgml"]),
                        ("vt_rates.csv", rates, ["run_id"])]:
    old = gt(name)
    print(f"\n--- {name}: old cols {list(old.columns)}\n    new cols {list(new.columns)}")
    if keys is None:
        keys = [c for c in old.columns if c in new.columns and old[c].dtype == object][:2]
    if not all(k in new.columns and k in old.columns for k in keys):
        print("    (keys differ – skipped)"); continue
    cols = [c for c in old.columns if c in new.columns and c not in keys]
    compare(new.copy(), old.copy(), keys, cols, dp=3, label=name)
