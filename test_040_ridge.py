"""Verification of backlog item 7 (fads_tools 0.4.0): amplitude-following single-droplet window (window_mode: ridge).
Scratch copies of the pools 14a, 14b (261130) and 06b (261201) and of two single runs (261130 08, 261201 01): step 3 with
window_mode ridge (wide and narrow), then steps 4 and 5; singles per population compared with the manual-band analysis
(populations_summary.csv). FADS_analysis is only read. Checkpoints -> %TEMP%/fads_test_040_ridge.
Usage: python test_040_ridge.py
"""
import sys, os, shutil, tempfile
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, yaml
from pathlib import Path
import fads_tools as f

S = Path(tempfile.gettempdir()) / "fads_test_040_ridge"; shutil.rmtree(S, ignore_errors=True)
RUNS = [("day1", "14a"), ("day1", "14b"), ("day2", "06b"), ("day1", "08"), ("day2", "01")]   # dataset aliases
print(f"fads_tools {f.__version__}")
rows, bad = [], {}
for alias, rid in RUNS:
    exp = td.analysis_name(alias)
    src = td.analysis(alias) / "runs" / f"run_{rid}"
    old = pd.read_csv(src / "tables" / "populations_summary.csv")
    old = old[old.population >= 0].set_index("concentration")
    for option in ["wide", "narrow"]:
        dst = S / exp / "runs" / f"run_{rid}_{option}"
        dst.mkdir(parents=True)
        cfg = yaml.safe_load(open(src / "config.yaml", encoding="utf-8"))
        cfg["run_id"] = rid
        cfg["params"].update(window_mode="ridge", ridge_option=option)
        yaml.safe_dump(cfg, open(dst / "config.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
        for sub in ["tables", "cache"]:
            if (src / sub).exists():
                shutil.copytree(src / sub, dst / sub)
        run = f.Run(dst)
        r3 = f.run_step3(run, show=False)
        f.run_step4(run, show=False); f.run_step5(run, show=False)
        new = pd.read_csv(run.table("populations_summary.csv")); new = new[new.population >= 0].set_index("concentration")
        cw = r3["bands"][0]
        for c in old.index:
            n_old = int(old.loc[c, "n"]); n_new = int(new.loc[c, "n"]) if c in new.index else 0
            rows.append(dict(run=f"{exp[:6]} {rid}", option=option, concentration=c, n_manual=n_old, n_ridge=n_new,
                             diff_pct=round((n_new / n_old - 1) * 100, 1) if n_old else np.nan,
                             amp_median_manual=round(old.loc[c, "amp_median_V"], 4),
                             amp_median_ridge=round(new.loc[c, "amp_median_V"], 4) if c in new.index else np.nan,
                             cv_manual=round(old.loc[c, "amp_cv_pct"], 2), cv_ridge=round(new.loc[c, "amp_cv_pct"], 2) if c in new.index else np.nan))
        print(f"{exp[:6]} {rid} {option}: × {cw['lo_factor']} – {cw['hi_factor']}, typical {cw['ridge_us_min']}–{cw['ridge_us_max']} µs, "
              f"singles {cw['n_single']} (other option {cw['n_single_other_option']}); flags: {[t for _, t in r3['flags']]}")
        shutil.copy(dst / "step3_checkpoint.png", S / f"{exp[:6]}_{rid}_{option}_step3.png")
# band mode (default) unchanged: step 3 re-run on scratch copies must reproduce class and cleaning_window exactly
for alias, rid in RUNS:
    exp = td.analysis_name(alias)
    src = td.analysis(alias) / "runs" / f"run_{rid}"
    dst = S / exp / "runs" / f"run_{rid}"
    dst.mkdir(parents=True)
    cfg = yaml.safe_load(open(src / "config.yaml", encoding="utf-8"))
    cfg["params"]["window_suggest"] = "nearest_min"   # accepted with the rule before 0.4.0.dev18 (suggested_* columns, day 2 01 window)
    yaml.safe_dump(cfg, open(dst / "config.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
    for sub in ["tables", "cache"]:
        if (src / sub).exists():
            shutil.copytree(src / sub, dst / sub)
    f.run_step3(f.Run(dst), show=False)
    o = pd.read_csv(src / "tables" / "droplets_clean.csv"); n = pd.read_csv(dst / "tables" / "droplets_clean.csv")
    oc = pd.read_csv(src / "tables" / "cleaning_window.csv"); nc = pd.read_csv(dst / "tables" / "cleaning_window.csv")
    num = [c for c in oc.columns if c in nc.columns and pd.api.types.is_numeric_dtype(oc[c])]
    same = (o["class"].equals(n["class"]) and o["band"].fillna("").equals(n["band"].fillna(""))
            and np.allclose(oc[num].values.astype(float), nc[num].values.astype(float), equal_nan=True))
    bad[f"band mode unchanged {exp[:6]} {rid}"] = 0 if same else 1
    print(f"band mode {exp[:6]} {rid}: {'identical' if same else 'DIFFERENT'}")
t = pd.DataFrame(rows)
print(t.to_string())
w = t[t.option == "wide"]
# acceptance: every population found; wide option within 10 % of the manual count (|diff| <= 10) for populations >= 200 singles;
# medians within 1 %, CV within 0.5 percentage points
big = w[w.n_manual >= 200]
bad["population found"] = int((t.n_ridge == 0).sum())
bad["wide counts within 10 %"] = int((big.diff_pct.abs() > 10).sum())
bad["medians within 1 %"] = int(((w.amp_median_ridge / w.amp_median_manual - 1).abs() > 0.01).sum())
bad["CV within 0.5 pp"] = int(((w.cv_ridge - w.cv_manual).abs() > 0.5).sum())
t.to_csv(S / "ridge_vs_manual.csv", index=False)
print("\nSUMMARY:", {k: "OK" if v == 0 else v for k, v in bad.items()}, f"\ncheckpoints in {S}")
