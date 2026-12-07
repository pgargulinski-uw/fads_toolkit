"""Verification of backlog item 17 (fads_tools 0.4.0.dev17): find_data_root finds local_config.yaml above chip-subfolder analyses.
  1. without FADS_DATA_ROOT: Run() on day 1 (flat analysis) and day 4 SADS / lens run 04 (chip subfolders) finds FADS_data
     via the nearest local_config.yaml; file_timing_table on the day 4 chip analyses as well;
  2. order unchanged: FADS_DATA_ROOT first; the nearest local_config.yaml wins over one further up; a folder with none
     above it raises FileNotFoundError.
Needs no ~/.fads_local.yaml (it would take precedence; the test says so and stops). FADS_data / FADS_analysis only read.
Usage: python test_040_dataroot.py
"""
import os, shutil, tempfile
from pathlib import Path
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT – removed below
import fads_tools as f

print(f"fads_tools {f.__version__}")
if (Path.home() / ".fads_local.yaml").exists():
    raise SystemExit("~/.fads_local.yaml exists and takes precedence – move it away to run this test")
os.environ.pop("FADS_DATA_ROOT", None)
want = Path(f._read_yaml(td.ANALYSIS_ROOT / "local_config.yaml")["data_root"]).resolve()
bad = {}

# 1. real analyses, no env var
for alias, rid in [("day1", "01a"), ("day4_sads", "04"), ("day4_lens", "04")]:
    try:
        run = f.Run(td.analysis(alias) / "runs" / f"run_{rid}")
        ok = run.data_root.resolve() == want and run.raw_dir.exists()
        print(f"{alias} run {rid}: data_root {'= FADS_analysis/local_config.yaml' if ok else run.data_root}; raw folder exists {run.raw_dir.exists()}")
    except FileNotFoundError as e:
        ok = False; print(f"{alias} run {rid}: {e}")
    bad[f"Run() {alias} without FADS_DATA_ROOT"] = int(not ok)
for alias in ["day4_sads", "day4_lens"]:
    try:
        t = f.file_timing_table(td.analysis(alias), read_traces=False); ok = len(t) > 0
        print(f"{alias}: file_timing_table {len(t)} files")
    except FileNotFoundError as e:
        ok = False; print(f"{alias}: file_timing_table {e}")
    bad[f"file_timing_table {alias} without FADS_DATA_ROOT"] = int(not ok)

# 2. lookup order on a scratch tree
S = Path(tempfile.gettempdir()) / "fads_test_040_dataroot"; shutil.rmtree(S, ignore_errors=True)
deep = S / "top" / "mid" / "exp" / "chip"; deep.mkdir(parents=True)
(S / "top" / "local_config.yaml").write_text("data_root: X_top\n", encoding="utf-8")
(S / "top" / "mid" / "local_config.yaml").write_text("data_root: X_mid\n", encoding="utf-8")
bad["nearest local_config.yaml wins"] = int(f.find_data_root(deep).name != "X_mid")
bad["local_config.yaml in the folder itself"] = int(f.find_data_root(S / "top").name != "X_top")
os.environ["FADS_DATA_ROOT"] = str(S / "X_env")
bad["FADS_DATA_ROOT first"] = int(f.find_data_root(deep).name != "X_env")
os.environ.pop("FADS_DATA_ROOT")
lone = S / "lone"; lone.mkdir()
try:
    f.find_data_root(lone); bad["no config anywhere above -> FileNotFoundError"] = 1
except FileNotFoundError:
    bad["no config anywhere above -> FileNotFoundError"] = 0
print("\nSUMMARY:", {k: "OK" if v == 0 else v for k, v in bad.items()})
