"""Verification of fads_tools 0.4.0 step 5 readouts and step 6C (run_step6_readouts) on scratch copies of all
261130 / 261201 runs with populations (FADS_analysis is only read).
  1. step 5 re-run: populations_summary.csv identical to the analysis;
  2. step 5 per-run readout tables = the matching rows of 261201 07_day1_vs_day2/tables (where step 5 uses the
     same inputs: own VT, same threshold);
  3. step 6C tables = the 07 tables. noise_in_amplitude: 6C seeds each pool separately (default_rng(1)); the 07 script ran one
     generator through day 1 then day 2 → day 1 must match exactly, day 2 only within Monte-Carlo scatter (test_040_readouts.py
     shows the function reproduces day 2 exactly with the script's generator state).
Usage: python test_040_wiring.py
"""
import sys, os, shutil, tempfile
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd
from pathlib import Path
import fads_tools as f

TBL = td.analysis("day2") / "07_day1_vs_day2" / "tables"
S = Path(tempfile.gettempdir()) / "fads_test_040_wiring"; shutil.rmtree(S, ignore_errors=True)
DAYS = {"day 1": dict(exp=td.analysis("day1"), pools=["14a", "14b"], pool="14b"),
        "day 2": dict(exp=td.analysis("day2"), pools=["06b"], pool="06b")}
print(f"fads_tools {f.__version__}")
bad = {}


def same(a, b, keys, label):
    a = a.copy(); b = b.copy()
    for t in (a, b):
        for k in keys:
            t[k] = t[k].round(6) if pd.api.types.is_float_dtype(t[k]) else t[k].astype(str)
    m = a.merge(b, on=keys, how="inner", suffixes=("_a", "_b"))
    cols = [c for c in a.columns if c in b.columns and c not in keys]
    n = 0
    for c in cols:
        x, y = m[f"{c}_a"], m[f"{c}_b"]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            d = ~np.isclose(x.astype(float), y.astype(float), rtol=0, atol=1e-9, equal_nan=True)
        else:
            d = x.fillna("").astype(str) != y.fillna("").astype(str)
        if d.any():
            n += int(d.sum()); print(f"  [{label}] MISMATCH {c}:\n{m.loc[d, keys + [f'{c}_a', f'{c}_b']].head().to_string()}")
    bad[label] = n + (0 if len(m) else 1)
    print(f"  [{label}] {len(m)} rows x {len(cols)} cols -> {'OK' if not bad[label] else 'MISMATCH'}")


old = {n: pd.read_csv(TBL / n, dtype={"run_id": str, "pool": str}) for n in
       ["drift_chunks.csv", "drift_within_recordings.csv", "snr_droplets.csv", "snr_vt_threshold_free.csv", "signal_to_background_pools.csv",
        "noise_in_amplitude.csv", "snr_sensitivity_pools.csv", "vt_baseline_noise_both_days.csv"]}
for day, cfg in DAYS.items():
    print(f"\n=== {day}")
    dst = S / cfg["exp"].name
    for rd in sorted((cfg["exp"] / "runs").glob("run_*")):
        n = dst / "runs" / rd.name; n.mkdir(parents=True)
        shutil.copy(rd / "config.yaml", n / "config.yaml")
        for sub in ["tables", "cache"]:
            if (rd / sub).exists():
                shutil.copytree(rd / sub, n / sub)
    # 1 + 2: step 5
    P5, D5, C5, N5, V5, B5 = [], [], [], [], [], []
    ds = pd.read_csv(cfg["exp"] / "06_comparison" / "tables" / "detection_settings.csv", dtype={"run_id": str, "vt_from": str}).set_index("run_id")
    for rd in sorted((dst / "runs").glob("run_*")):
        if not (rd / "tables" / "droplets_clean.csv").exists() or not (rd / "tables" / "populations_summary.csv").exists():
            continue
        orig = pd.read_csv(rd / "tables" / "populations_summary.csv")
        run = f.Run(rd); r5 = f.run_step5(run, show=False)
        new = pd.read_csv(rd / "tables" / "populations_summary.csv")
        ok = orig.shape == new.shape and np.allclose(orig.select_dtypes("number").values, new.select_dtypes("number").values, equal_nan=True)
        P5.append(ok)
        ro = r5["readouts"]; rid = run.run_id
        if ro["drift_chunks"] is not None: C5.append(ro["drift_chunks"].assign(day=day))
        if ro["drift"]: D5.append(pd.DataFrame([dict(run_id=rid, day=day, **ro["drift"])]))
        own = rid in ds.index and ds.loc[rid, "vt_from"] == rid
        if len(ro["snr"]) and own: N5.append(ro["snr"].assign(day=day))
        if len(ro["snr_vt"]): V5.append(ro["snr_vt"].assign(day=day))
        if len(ro["s2b"]) and rid == cfg["pool"]: B5.append(ro["s2b"].assign(day=day))
        print(f"  step 5 run {rid}: populations_summary {'identical' if ok else 'DIFFERENT'}; flags: "
              + "; ".join(t for l, t in r5["flags"] if "SNR" in t or "drift" in t or "threshold unknown" in t)[:150])
    bad[f"{day} populations_summary"] = sum(not x for x in P5)
    print(f"  [{day} populations_summary] {len(P5)} runs, {sum(not x for x in P5)} different")
    same(pd.concat(C5), old["drift_chunks.csv"], ["day", "run_id", "chunk"], f"{day} step5 drift_chunks")
    same(pd.concat(D5), old["drift_within_recordings.csv"], ["day", "run_id"], f"{day} step5 drift_summary")
    same(pd.concat(N5).drop(columns=["threshold_source"]), old["snr_droplets.csv"], ["day", "run_id", "concentration"], f"{day} step5 snr (own VT)")
    vo = old["snr_vt_threshold_free.csv"]
    same(pd.concat(V5), vo, ["day", "run_id", "concentration"], f"{day} step5 snr_vt")
    if B5:
        same(pd.concat(B5), old["signal_to_background_pools.csv"], ["day", "run_id", "concentration"], f"{day} step5 s2b pool")
    # 3: step 6C
    r6 = f.run_step6_readouts(dst, ds.reset_index(), cfg["pools"], dst / "06c", exp_label=f"{cfg['exp'].name} (test)")
    snr6 = r6["snr"].assign(day=day)
    if day == "day 1": snr6["threshold_source"] = "metadata"
    same(snr6, old["snr_droplets.csv"], ["day", "run_id", "concentration"], f"{day} 6C snr_all_runs")
    v6 = r6["snr_vt"].assign(day=day)
    v6 = v6[~(v6.run_id.isin(cfg["pools"]) & (v6.run_id != cfg["pool"]))]
    same(v6, vo, ["day", "run_id", "concentration"], f"{day} 6C snr_vt")
    same(r6["drift"].assign(day=day), old["drift_within_recordings.csv"], ["day", "run_id"], f"{day} 6C drift")
    nia = r6["noise_in_amplitude"].assign(day=day)
    if day == "day 1":
        same(nia, old["noise_in_amplitude.csv"], ["day", "pool", "concentration"], f"{day} 6C noise_in_amplitude")
    else:
        m = nia.merge(old["noise_in_amplitude.csv"], on=["day", "pool", "concentration"], suffixes=("", "_07"))
        dmax = {c: float((m[c] - m[c + "_07"]).abs().max()) for c in ["amp_noise_bias_mV", "amp_noise_sd_mV", "noise_share_of_variance_pct", "cv_without_noise_pct"]}
        ok = len(m) == 8 and (m.n_pulses == m.n_pulses_07).all() and dmax["amp_noise_bias_mV"] <= 0.6 and dmax["amp_noise_sd_mV"] <= 0.6
        bad[f"{day} 6C noise_in_amplitude (MC scatter)"] = 0 if ok else 1
        print(f"  [{day} 6C noise_in_amplitude] other random draws than the 07 script: max |difference| {dmax} -> {'OK' if ok else 'TOO LARGE'}")
    bg = r6["background"].assign(day=day)
    same(bg, old["vt_baseline_noise_both_days.csv"], ["day", "run_id"], f"{day} 6C vt_background")
    sens = r6["sensitivity"]; so = old["snr_sensitivity_pools.csv"]; so = so[so.day == day]
    for r in sens.itertuples():
        o = so[so.pool == r.pool]
        if len(o):
            o = o.iloc[0]
            ok = (r.k_V_per_conc == o.k_V_per_mgml and r.snr_at_min_conc == o.snr_at_0p1 and r.snr_at_max_conc == o.snr_at_1p0
                  and round(r.c_3sigma * 1000, 1) == o.c_3sigma_ug_per_mL)
            bad[f"{day} 6C sensitivity {r.pool}"] = 0 if ok else 1
            print(f"  [{day} 6C sensitivity {r.pool}] k {r.k_V_per_conc} / {o.k_V_per_mgml}, c3σ {r.c_3sigma*1000:.1f} / {o.c_3sigma_ug_per_mL} µg/mL, "
                  f"k/σ {r.k_over_noise_per_conc} / {o.k_over_noise_per_mgml} -> {'OK' if ok else 'MISMATCH'}")
    shutil.copy(dst / "06c" / "step6c_readouts_checkpoint.png", S / f"{day.replace(' ', '')}_step6c_checkpoint.png")
    for rid in [cfg["pool"]]:
        shutil.copy(dst / "runs" / f"run_{rid}" / "step5_readouts_checkpoint.png", S / f"{day.replace(' ', '')}_run{rid}_step5_checkpoint.png")

print("\nSUMMARY:", {k: "OK" if v == 0 else v for k, v in bad.items()})
print(f"checkpoints in {S}")
