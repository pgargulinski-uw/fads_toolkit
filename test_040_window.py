"""Verification of backlog item 12 (fads_tools 0.4.0.dev18): step 3 single-droplet window suggestion (window_suggest: peak).
  1. every accepted bands-mode step 3 (days 1–4, 50 band windows): the old rule ('nearest_min') reproduces every stored
     suggestion exactly; the new rule ('peak') compared with the accepted window – edges and events inside;
  2. the day 4 failures: SADS 04 (lower edge cut the cluster), SADS 05 (short ~90 µs events taken), SADS 06 dim;
  3. step 3 on scratch copies of day 4 SADS 05 / 04 with the manual window removed: new window, info flag about the
     short events (05); 'nearest_min' gives the old suggestion back; the accepted manual window still overrides.
FADS_analysis is only read; outputs -> %TEMP%/fads_test_040_window.  Usage: python test_040_window.py
"""
import shutil, tempfile
import numpy as np, pandas as pd, yaml
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
from pathlib import Path
import fads_tools as f

S = Path(tempfile.gettempdir()) / "fads_test_040_window"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
print(f"fads_tools {f.__version__}")
bad = {}

# 1. all accepted band windows
rows = []
for p in sorted(td.ANALYSIS_ROOT.glob("**/runs/run_*/tables/cleaning_window.csv")):
    cw = pd.read_csv(p)
    if "band" not in cw or cw.band.iloc[0] == "ridge":
        continue
    rd = p.parents[1]; run = f.Run(rd)
    df = f.load_droplets(run.droplets_path); by = run.p.get("window_param", "fwhm")
    a = df[f"amp{run.sig}"].to_numpy(); w = df[f"{by}{run.sig}"].to_numpy()
    exp = rd.parents[1].name if rd.parents[1].name not in ("SADS", "lens") else rd.parents[2].name[:6] + "/" + rd.parents[1].name
    for b, r in zip(f._bands(run.p), cw.itertuples()):
        m = (a >= max(b["amp_v"][0], run.p["noise_cut_v"])) & (a < b["amp_v"][1]); wb = w[m]
        olo, ohi, _ = f.suggest_window(wb, method="nearest_min")
        nlo, nhi, _ = f.suggest_window(wb)
        n_in = lambda lo, hi: int(((wb >= lo) & (wb <= hi)).sum())
        rows.append(dict(exp=exp[:13], run=rd.name[4:], band=b["name"][:14], source=r.source, acc=f"{r.lo_us:.0f}-{r.hi_us:.0f}",
                         new=f"{nlo:.0f}-{nhi:.0f}", n_acc=n_in(r.lo_us, r.hi_us), n_new=n_in(nlo, nhi),
                         shared=n_in(max(nlo, r.lo_us), min(nhi, r.hi_us)) / max(n_in(r.lo_us, r.hi_us), 1),
                         edge_err=10 ** max(abs(np.log10(nlo / r.lo_us)), abs(np.log10(nhi / r.hi_us))),
                         old_repro=(olo, ohi) == (r.suggested_lo_us, r.suggested_hi_us)))
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t.round(3).to_string())
t.to_csv(S / "windows_all_runs.csv", index=False)
print(f"\nnew rule: {len(t)} windows, median edge error {t.edge_err.median():.3f}x, edges > 25 % off: {(t.edge_err > 1.25).sum()}, "
      f"< 80 % of accepted singles inside: {(t.shared < 0.8).sum()}")
bad["old rule reproduces every stored suggestion"] = int((~t.old_repro).sum())
bad["new rule: edges > 25 % off in <= 6 of 50"] = int((t.edge_err > 1.25).sum() > 6)
bad["new rule: >= 80 % of accepted singles inside in >= 47 of 50"] = int((t.shared < 0.8).sum() > 3)

# 2. day 4 failures
d4 = t[t.exp.str.startswith("261203/SADS")].set_index(["run", "band"])
for key in [("04", "all"), ("05", "all"), ("06", "dim (C+)")]:
    r = d4.loc[key]
    ok = r.edge_err < 1.25 and abs(r.n_new / r.n_acc - 1) < 0.15
    print(f"SADS {key}: accepted {r.acc} (n {r.n_acc}), new {r.new} (n {r.n_new})")
    bad[f"day 4 SADS {key[0]} {key[1]}: within 25 % edges, n within 15 %"] = int(not ok)

# 3. step 3 on scratch copies, manual window removed
for rid, want_flag in [("05", True), ("04", False)]:
    src = td.analysis("day4_sads") / "runs" / f"run_{rid}"
    acc = pd.read_csv(src / "tables" / "cleaning_window.csv").iloc[0]
    for rule in ["peak", "nearest_min", "manual"]:
        dst = S / f"SADS_{rid}_{rule}" / "runs" / f"run_{rid}"; dst.mkdir(parents=True)
        cfg = yaml.safe_load(open(src / "config.yaml", encoding="utf-8"))
        if rule != "manual":
            cfg["params"].update(single_window_us=None, window_suggest=rule)
        yaml.safe_dump(cfg, open(dst / "config.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
        for sub in ["tables", "cache"]:
            shutil.copytree(src / sub, dst / sub)
        r3 = f.run_step3(f.Run(dst), show=False)
        cw = pd.read_csv(dst / "tables" / "cleaning_window.csv").iloc[0]
        fl = [m for _, m in r3["flags"] if "not taken as droplets" in m]
        print(f"SADS {rid} {rule}: window {cw.lo_us:.0f}-{cw.hi_us:.0f} ({cw.source}), singles {cw.n_single}; short-event flag: {fl}")
        shutil.copy(dst / "step3_checkpoint.png", S / f"SADS_{rid}_{rule}_step3.png")
        if rule == "nearest_min":
            bad[f"SADS {rid}: nearest_min gives the stored suggestion"] = int((cw.lo_us, cw.hi_us) != (acc.suggested_lo_us, acc.suggested_hi_us))
        elif rule == "manual":
            o = pd.read_csv(src / "tables" / "droplets_clean.csv"); n = pd.read_csv(dst / "tables" / "droplets_clean.csv")
            bad[f"SADS {rid}: manual window still overrides (classes identical)"] = int(not o["class"].equals(n["class"]))
        else:
            bad[f"SADS {rid}: peak rule singles within 15 % of accepted"] = int(abs(cw.n_single / acc.n_single - 1) > 0.15)
            bad[f"SADS {rid}: short-event flag {'shown' if want_flag else 'absent'}"] = int(bool(fl) != want_flag)
print("\nSUMMARY:", {k: "OK" if v == 0 else v for k, v in bad.items()}, f"\noutputs in {S}")
