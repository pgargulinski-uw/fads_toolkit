"""Build the printable experiment record form: A5 pages, two per A4 landscape sheet (cut along the dashed line).

Usage:  python make_experiment_form_a5.py
Writes experiment_form_A5.html and experiment_form_A5.pdf next to this script.
Records only what the raw files do not hold (file names, save times and amplitudes come from the files);
sections follow experiment_description_template.md.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent

CSS = """
@page { size: A4 landscape; margin: 0; }
* { box-sizing: border-box; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9pt; color: #111; margin: 0; }
.sheet { width: 297mm; height: 210mm; display: flex; page-break-after: always; overflow: hidden; }
.sheet:last-child { page-break-after: auto; }
.half { width: 148.5mm; height: 210mm; padding: 11mm 11mm 8mm 12mm; position: relative; }
.half + .half { border-left: 0.3mm dashed #999; }
.foot { position: absolute; left: 12mm; right: 11mm; bottom: 6mm; font-size: 7.5pt; color: #444;
        display: flex; justify-content: space-between; }
h1 { font-size: 14pt; margin: 0 0 1.5mm; }
h2 { font-size: 11pt; margin: 5mm 0 1.5mm; border-bottom: 0.4mm solid #111; padding-bottom: 0.6mm; }
h2:first-child { margin-top: 0; }
p.note { margin: 0 0 2mm; font-size: 8pt; color: #333; line-height: 1.3; }
table { width: 100%; border-collapse: collapse; table-layout: fixed; }
td, th { border: 0.25mm solid #555; padding: 0.6mm 1.2mm; vertical-align: top; height: 8mm; }
th { background: #e8e8e8; text-align: left; font-size: 8pt; height: 6mm; }
td.l { background: #f3f3f3; font-size: 8pt; }
td.tall { height: 14mm; }
ul.check { list-style: none; padding: 0; margin: 0; }
ul.check li { margin: 0 0 2.5mm; line-height: 1.35; }
ul.check li::before { content: "\\2610"; font-size: 12pt; margin-right: 1.5mm; vertical-align: -0.6mm; }
.line { border-bottom: 0.25mm solid #555; height: 8mm; }
"""


def kv(rows, label_w="36%"):
    out = [f'<table><colgroup><col style="width:{label_w}"><col></colgroup>']
    for r in rows:
        tall = ' class="tall"' if r.endswith("*") else ""
        out.append(f'<tr><td class="l">{r.rstrip("*")}</td><td{tall}></td></tr>')
    return "".join(out) + "</table>"


def grid(headers, widths, n):
    cols = "".join(f'<col style="width:{w}">' for w in widths)
    head = "".join(f"<th>{h}</th>" for h in headers)
    rows = ("<tr>" + "<td></td>" * len(headers) + "</tr>") * n
    return f"<table><colgroup>{cols}</colgroup><tr>{head}</tr>{rows}</table>"


def lines(n):
    return '<div class="line"></div>' * n


pages = [
    # 1 - experiment, setup
    f"""<h1>FADS experiment record</h1>
<p class="note">Fill in during the session; write &ldquo;unknown&rdquo; rather than guess. File names and times
come from the files &ndash; record only what the files do not hold.</p>
<h2>Experiment</h2>
{kv(["Date", "Operators", "Aim*"])}
<h2>Setup</h2>
{kv(["Chip", "Optics (fibers, NA, Z)", "Laser power, ND filter", "PMT1: role, voltage [V]",
     "PMT2: role, voltage [V]", "Oil, surfactant", "Non-default settings*"])}""",
    # 2 - samples, checklist
    f"""<h2>Samples</h2>
{grid(["Name in files", "What, concentration", "Prepared (date), in pool?"], ["28%", "36%", "36%"], 15)}
<h2>Checklist</h2>
<ul class="check">
<li>Laser-off trace at session start</li>
<li>Every run: VT &rarr; droplets &rarr; VT</li>
<li>Threshold in every droplets file name</li>
<li>Screenshots of settings (laser, PMT, threshold)</li>
</ul>""",
    # 3 - run log
    f"""<h2>Run log</h2>
<p class="note">One row per run, in the order recorded. Sample as concentration(s) or pool; flow as 30 or 15 + 15.</p>
{grid(["Run", "Sample", "Flow [&micro;L/h]", "Thr. [V]", "Comment"], ["10%", "22%", "16%", "12%", "40%"], 18)}""",
    # 4 - events, problems
    f"""<h2>Events and changes</h2>
<p class="note">Realignment, gain / threshold / laser changes, clogs, bubbles, merged droplets, chip change,
files repeated or renamed.</p>
{grid(["After run", "What happened / changed (from &rarr; to)"], ["16%", "84%"], 10)}
<h2>Problems / check in the data</h2>
{lines(5)}""",
]

n = len(pages)
halves = [f'<div class="half">{p}<div class="foot"><span>Date ________</span><span>p. {i + 1} / {n}</span></div></div>'
          for i, p in enumerate(pages)]
sheets = ["".join(halves[i:i + 2]) for i in range(0, n, 2)]
html = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>FADS experiment record</title>"
        f"<style>{CSS}</style></head><body>"
        + "".join(f'<div class="sheet">{s}</div>' for s in sheets) + "</body></html>")

html_path = HERE / "experiment_form_A5.html"
pdf_path = HERE / "experiment_form_A5.pdf"
html_path.write_text(html, encoding="utf-8")

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto(html_path.as_uri())
    pg.pdf(path=str(pdf_path), prefer_css_page_size=True, print_background=True)
    b.close()
print(pdf_path)
