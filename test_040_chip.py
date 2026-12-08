"""Verification of backlog items 8 + 16 (fads_tools 0.4.0.dev19): chip recorded per run, per-chip run logs at intake.
  1. chip_tokens / same_chip: 'SADS v9' ~ 'SADS chip' ~ folder 'SADS chip'; 'lens chip' ~ 'lens'; SADS ≁ lens; v9 ≁ v8;
     plain numbers in a long text (fibre sizes) do not count as versions;
  2. read_description on the day-4 description: two run logs (SADS 8 runs, lens 7 runs), labelled with their chip;
  3. step 1 on day 4 WITH runs.csv (chip folders): chip from runs.csv, description found one level up, only the run log
     of that chip checked, no chip warnings; WITHOUT runs.csv: 'chip not recorded' warning naming the subfolder, run log
     still picked by the subfolder name;
  4. day 3 (chip subfolder, experiment.yaml chip), days 1 / 2 (flat folders, experiment.yaml chip) – chip found, no warning;
  5. synthetic: folder naming another chip -> warning; several run logs, no chip -> warning, nothing checked;
  6. Run.chip / header / label on day 4 SADS run 04 (read only); report_chip_line for both day-4 chips.
FADS_data / FADS_analysis are only read; outputs -> %TEMP%/fads_test_040_chip.  Usage: python test_040_chip.py
"""
import shutil, tempfile
import pandas as pd
import testdata as td   # local_datasets.yaml: real folder names + paths (not uploaded); sets FADS_DATA_ROOT
import matplotlib; matplotlib.use("Agg")
from pathlib import Path
import fads_tools as f

S = Path(tempfile.gettempdir()) / "fads_test_040_chip"; shutil.rmtree(S, ignore_errors=True); S.mkdir()
print(f"fads_tools {f.__version__}")
bad = {}

# 1. name matching
cases = [("SADS v9", "SADS chip", True), ("SADS v9", "SADS v9 chip", True), ("lens chip", "lens", True),
         ("lens chip", "Lens chip", True), ("SADS v9", "lens chip", False), ("SADS v9", "SADS v8", False),
         ("SADS v9", "- SADS chip, two fibers 125 µm cladding / 25 µm core / NA 0.1", True),
         ("unknown", "SADS", False), ("", "", False)]
n = 0
for a, b, want in cases:
    got = f.same_chip(a, b); n += got != want
    print(f"  same_chip({a!r}, {b!r}) = {got}{'' if got == want else '  <-- expected ' + str(want)}")
bad["same_chip cases"] = n

# 2. day-4 description: two run logs
desc = f.read_description(td.data("day4_sads") / "description.md")
logs = [(x["chip"], x["n_runs"]) for x in desc["logs"]]
print(f"day 4 description run logs: {logs}")
bad["day-4 description: 2 run logs, SADS 8 + lens 7 runs, labelled"] = int(
    len(logs) != 2 or logs[0][1] != 8 or logs[1][1] != 7 or not f.same_chip("SADS v9", logs[0][0]) or not f.same_chip("lens chip", logs[1][0]))

# 3. step 1, day 4
want_chip = {"day4_sads": "SADS v9", "day4_lens": "lens chip"}
for alias in ["day4_sads", "day4_lens"]:
    r = f.run_intake_timing(S / f"{alias}_runs", exp_label=alias, data_dir=td.data(alias, raw=True))
    c = r["checks"]; cw = c[(c.check.isin(["chip", "description run logs"])) & (c.level == "warning")]
    note = c[c.check == "description run logs"].message.tolist()
    print(f"{alias} with runs.csv: chips {r['chips']}; run-log note {note}; chip warnings {cw.message.tolist()}")
    other = "lens" if alias == "day4_sads" else "SADS"
    bad[f"{alias} with runs.csv: chip {want_chip[alias]}, own run log only, no chip warnings"] = int(
        r["chips"] != [want_chip[alias]] or len(cw) > 0 or len(note) != 1 or f"skipped '{other}" not in note[0].replace("Lens", "lens"))
    bad[f"{alias}: chip column in file_timing.csv"] = int("chip" not in pd.read_csv(S / f"{alias}_runs" / "tables" / "file_timing.csv").columns)
    bad[f"{alias}: chip in step1 summary"] = int(f"chip: {want_chip[alias]}" not in (S / f"{alias}_runs" / "step1_timing_summary.md").read_text(encoding="utf-8"))
    r = f.run_intake_timing(S / f"{alias}_noruns", exp_label=alias, data_dir=td.data(alias), raw_dir=td.data(alias, raw=True))
    c = r["checks"]
    nr = c[(c.check == "chip") & c.message.str.contains("chip not recorded")]
    note = c[c.check == "description run logs"].message.tolist()
    print(f"{alias} without runs.csv: chips {r['chips']}; not-recorded: {nr.message.tolist()}; run-log note {note}")
    bad[f"{alias} without runs.csv: 'chip not recorded' naming the subfolder, run log picked by folder"] = int(
        len(nr) != 1 or td.raw_sub(alias) not in nr.message.iloc[0] or len(note) != 1 or "checked" not in note[0])

# 4. day 3 and day 1
r = f.run_intake_timing(S / "day3", exp_label="day3", data_dir=td.data("day3"), raw_dir=td.data("day3", raw=True))
c = r["checks"]; cw = c[(c.check == "chip") & (c.level == "warning")]
print(f"day3: chips {r['chips']}; chip warnings {cw.message.tolist()}")
bad["day3: chip found, no chip warning"] = int(not r["chips"] or len(cw) > 0)
for alias, want in [("day1", ["LENS v4"]), ("day2", ["SADS v9, 0.1 % silane"])]:   # flat folders, chip in experiment.yaml
    r = f.run_intake_timing(S / alias, exp_label=alias, data_dir=td.data(alias))
    c = r["checks"]; cw = c[(c.check == "chip") & (c.level == "warning")]
    print(f"{alias}: chips {r['chips']}; chip warnings {cw.message.tolist()}")
    bad[f"{alias} (flat, experiment.yaml chip): chip found, no chip warning"] = int(r["chips"] != want or len(cw) > 0)

# 5. synthetic
t = pd.DataFrame(dict(file=["VT 01"], role=["vt"], run_id=["01"], exists=[True], chip=["lens chip"]))
c = f.chip_checks(t, None, {}, None, [Path("261299 test"), Path("SADS chip")])
print(f"synthetic folder mismatch: {c.message.tolist()}")
bad["folder naming another chip -> warning"] = int(not ((c.level == "warning") & c.message.str.contains("SADS chip")).any())
md = S / "description.md"
md.write_text("# x\n\n## Setup\n- Chip: A1 and B2\n\n## Run log\n**Chip:** A1\n\n| run | VT file(s) |\n|---|---|\n| 01 | VT 01 |\n\n"
              "**Chip:** B2\n\n| run | VT file(s) |\n|---|---|\n| 01 | VT 01 |\n| 02 | VT 02 |\n", encoding="utf-8")
d = f.read_description(md)
runs, note, lv = f.select_run_logs(d, [])
print(f"synthetic two logs {[(x['chip'], x['n_runs']) for x in d['logs']]}; no chip: {lv} {note}")
bad["'Chip:' labels read"] = int([x["chip"] for x in d["logs"]] != ["A1", "B2"])
bad["several logs, no chip -> warning, none checked"] = int(lv != "warning" or len(runs) != 0)
runs, note, lv = f.select_run_logs(d, ["B2"])
bad["several logs, chip B2 -> its 2 runs"] = int(len(runs) != 2 or lv != "info")

# 6. Run + report line
run = f.Run(td.analysis("day4_sads") / "runs" / "run_04")
print(f"Run.chip {run.chip!r}; label {run.label()!r}")
bad["Run.chip / header / label"] = int(run.chip != "SADS v9" or run.header().loc["chip", "value"] != "SADS v9" or "SADS v9" not in run.label())
line = f.report_chip_line(td.data("day4_sads", raw=True), td.data("day4_lens", raw=True))
print(f"report line: {line}")
bad["report_chip_line"] = int(line != "**Chip:** SADS v9 (runs 04–08) · lens chip (runs 04–07)")

print("\n" + "\n".join(f"{'OK  ' if v == 0 else 'FAIL'} {k}" + ("" if v == 0 else f" ({v})") for k, v in bad.items()))
print("ALL OK" if not any(bad.values()) else "SOME CHECKS FAILED")
