"""Local pointers to the test datasets (used by test_*.py and dev/ scripts, not by fads_tools).

Real folder names and paths live only in `local_datasets.yaml` next to this file, which is not uploaded
(see .gitignore; template: local_datasets.example.yaml). Code refers to datasets by alias:

    import testdata as td
    td.data("day1")          # raw data folder           -> Path
    td.data("day3", raw=True)  # ... its raw-file subfolder (raw_sub), if any
    td.analysis("day2")      # analysis folder           -> Path
    td.data_name("day1"), td.analysis_name("day1")      # folder names only (for scratch copies)

Importing this module also puts the toolkit folder on sys.path and sets FADS_DATA_ROOT (if not set).
"""
import os
import sys
from pathlib import Path

import yaml

TOOLKIT = Path(__file__).resolve().parent
CONFIG_FILE = TOOLKIT / "local_datasets.yaml"

if not CONFIG_FILE.exists():
    raise FileNotFoundError(f"{CONFIG_FILE} not found – copy local_datasets.example.yaml to local_datasets.yaml "
                            "and fill in the real paths and folder names")
CFG = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")) or {}
DATASETS = CFG.get("datasets") or {}

DATA_ROOT = Path(os.environ.get("FADS_DATA_ROOT") or CFG.get("data_root") or TOOLKIT.parent / "FADS_data")
ANALYSIS_ROOT = Path(CFG.get("analysis_root") or TOOLKIT.parent / "FADS_analysis")

if str(TOOLKIT) not in sys.path:
    sys.path.insert(0, str(TOOLKIT))
os.environ.setdefault("FADS_DATA_ROOT", str(DATA_ROOT))


def _entry(alias):
    if alias not in DATASETS:
        raise KeyError(f"dataset alias {alias!r} not in {CONFIG_FILE.name} (known: {', '.join(DATASETS) or 'none'})")
    return DATASETS[alias]


def data_name(alias):
    """Raw data folder name of a dataset."""
    return _entry(alias)["data"]


def analysis_name(alias):
    """Analysis folder name of a dataset."""
    return _entry(alias)["analysis"]


def raw_sub(alias):
    """Subfolder of the data folder that holds the raw files ('' if none)."""
    return _entry(alias).get("raw_sub") or ""


def data(alias, raw=False):
    """Raw data folder of a dataset; raw=True -> its raw-file subfolder (if any)."""
    p = DATA_ROOT / data_name(alias)
    return p / raw_sub(alias) if raw and raw_sub(alias) else p


def analysis(alias):
    """Analysis folder of a dataset."""
    return ANALYSIS_ROOT / analysis_name(alias)
