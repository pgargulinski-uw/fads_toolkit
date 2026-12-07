"""0.4.0.dev10 – document_dates_checks: written date vs experiment date, file dates reported."""
import sys, os, tempfile, datetime as dt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import fads_tools as f
res = {}
c = f.document_dates_checks([], "2026-12-02", "**Written by / when:** Operator 2026-12-02")
res["same day: no flag"] = len(c) == 0
c = f.document_dates_checks([], "2026-12-02", "**Written by / when:** Claude 2026-12-04, from notes")
res["later day: info +2 d"] = list(c.level) == ["info"] and "+2 d" in c.message.iloc[0]
c = f.document_dates_checks([], "2026-12-02", "**Written by / when:** ")
res["no date: warning"] = list(c.level) == ["warning"]
c = f.document_dates_checks([], "2026-12-02", None)
res["no description text: nothing"] = len(c) == 0
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "notes.md"; p.write_text("x"); t = dt.datetime(2026, 12, 5, 10, 0).timestamp(); os.utime(p, (t, t))
    c = f.document_dates_checks([p, Path(d) / "missing.md"], "2026-12-02")
    res["file dates: one row, modified +3 d"] = len(c) == 1 and "modified +3 d" in c.message.iloc[0]
print("SUMMARY:", {k: "OK" if v else "FAIL" for k, v in res.items()})
