"""Step 2 regression (0.4.0): run step 2 on scratch copies of all runs of an experiment with a given fads_tools copy;
compare qc_summary.csv of two versions afterwards (all old columns must be identical, no flag lost).
usage: python regress_step2.py <tools_dir> <out_root> <experiment_analysis_dir>"""
import sys, shutil, importlib, os
from pathlib import Path
tools, out_root, exp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, tools)
import matplotlib; matplotlib.use("Agg")
import fads_tools as f, pandas as pd
print("tools", f.__version__, f.__file__)
import testdata as td   # imported after fads_tools: the tools under test come from <tools_dir>
data_root = str(td.DATA_ROOT)
dst = out_root / exp.name
runs = sorted((exp / "runs").glob("run_*"))
cfgs = {}
for r in runs:
    d = dst / "runs" / r.name; d.mkdir(parents=True, exist_ok=True)
    shutil.copy(r / "config.yaml", d / "config.yaml")
# analysis order as in runs.csv; analyse one at a time so previous_runs() sees the same set as originally
order = []
for r in runs:
    run = f.Run(dst / "runs" / r.name, data_root=data_root)
    order.append((float(run.meta.get("analysis_order") or 0), r.name))
for _, name in sorted(order):
    run = f.Run(dst / "runs" / name, data_root=data_root)
    if hasattr(f, "run_step2a"):          # 0.4.0: step 2a (baseline) first
        res = f.run_step2a(run, show=False)
        print(name, "2a flags:", [t for l, t in res["flags"] if l != "info"])
    f.run_step2(run, show=False)
    print(name, "ok")
