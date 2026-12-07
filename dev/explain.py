import sys, os, numpy as np, pandas as pd
sys.path.insert(0, '.'); from fine_baseline import files, f, td, WIN_MS, US
from scipy.ndimage import median_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9})


def analyse(p):
    x = f.load_vt(p)['pmt2'].to_numpy(np.float64)
    b = np.median(x); sd = f.vt_noise_sd(x, b); lvl = max(0.03, 5 * sd)
    pul = f.segment_vt(x, b, level=lvl)
    m = np.ones(len(x), bool)
    for s, e in zip(pul.start, pul.end):
        w = e - s; m[max(0, s - w // 2): e + w // 2] = False
    n = int(WIN_MS * 1000 / US); k = len(x) // n; t, y = [], []
    for i in range(k):
        sl = slice(i * n, (i + 1) * n); mm = m[sl]
        if mm.sum() > 0.1 * n:
            t.append((i + 0.5) * n * US * 1e-6); y.append(np.median(x[sl][mm]))
    t, y = np.array(t), np.array(y)
    a, c = np.polyfit(t, y, 1); trend = a * t + c; res = y - trend
    slow = median_filter(res, 11, mode='nearest'); fast = res - slow
    seg = f.baseline_segments(x)
    pc = lambda v: v / b * 100
    return dict(x=x, m=m, b=b, t=t, y=y, trend=trend, res=res, slow=slow, fast=fast, seg=seg, pc=pc,
                trend_pct=pc(trend[-1] - trend[0]), slow_pct=pc(slow.max() - slow.min()), fast_pct=pc(fast.std()),
                wander_pct=pc(seg.max() - seg.min()))


EX = [("day1", "VT 07 0.6mgml", "Day 1 VT 07\nclean, typical"),
      ("day2", "VT 04 1mgml", "Day 2 VT 04\nshifts up, then down"),
      ("day3", "VT 05 05mgml", "Day 3 VT 05\ndrop at ~7 s"),
      ("day3", "VT 06 04mgml", "Day 3 VT 06\nfast up-and-down")]
fig = plt.figure(figsize=(22, 25))
gs = fig.add_gridspec(5, 4, height_ratios=[1, 1, 1, 1, 1.15], hspace=0.55, wspace=0.22)
fig.suptitle("Baseline within one VT recording – what the three measures mean\n"
             "every panel in % of that VT's baseline (median); PMT2, 200 kS/s",
             x=0.01, ha="left", fontsize=15, fontweight="bold")
coltitles = ["(1) raw VT: droplet pulses (grey) are cut out,\n     the rest gives one baseline value per 50 ms",
             "(2) baseline every 50 ms + straight-line fit\n     TREND = how far the line moves start -> end",
             "(3) line removed; 0.5 s running median (thick)\n     SLOW SWING = top - bottom of the thick curve",
             "(4) what is left = fast wiggle (< 0.5 s)\n     FAST SWING = its standard deviation (band = +-1 SD)"]
for r, (exp, fn, title) in enumerate(EX):
    A = analyse(os.path.join(td.data(exp, raw=True), fn)); pc, b = A["pc"], A["b"]
    ax = fig.add_subplot(gs[r, 0]); x, m = A["x"], A["m"]
    tt = np.arange(len(x)) * US * 1e-6; st = 20
    xr = pc(x - b)
    ax.plot(tt[::st], np.where(m, np.nan, xr)[::st], color="0.75", lw=0.4)
    ax.plot(tt[::st], np.where(m, xr, np.nan)[::st], color="tab:blue", lw=0.4)
    lo, hi = np.percentile(xr[m], [0.1, 99.9]); ax.set_ylim(lo - 3, hi + 8)
    ax.set_ylabel(f"{title}\n\n% of baseline ({b:.3f} V)", fontsize=10, fontweight="bold")
    ax2 = fig.add_subplot(gs[r, 1]); t = A["t"]
    ax2.plot(t, pc(A["y"] - b), ".-", color="tab:blue", ms=3, lw=0.8, label="baseline per 50 ms")
    ax2.plot(t, pc(A["trend"] - b), "k--", lw=1.5, label="straight-line fit")
    segt = (np.arange(10) + 0.5) * t[-1] / 10
    ax2.plot(segt, pc(A["seg"] - b), "s", color="tab:orange", ms=6,
             label=f"old 'wander': 20th pct of 10 segments (sits lower), range {A['wander_pct']:.1f} %")
    ax2.annotate("", xy=(t[-1], pc(A["trend"][-1] - b)), xytext=(t[-1], pc(A["trend"][0] - b)),
                 arrowprops=dict(arrowstyle="<->", color="tab:red", lw=2))
    ax2.text(0.02, 0.95, f"TREND {A['trend_pct']:+.1f} %", transform=ax2.transAxes, va="top",
             color="tab:red", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=7, loc="lower left")
    ax3 = fig.add_subplot(gs[r, 2], sharey=ax2)
    ax3.plot(t, pc(A["res"]), ".-", color="0.6", ms=2, lw=0.6, label="baseline - line")
    ax3.plot(t, pc(A["slow"]), color="tab:green", lw=2.5, label="0.5 s running median")
    for v in [A["slow"].max(), A["slow"].min()]:
        ax3.axhline(pc(v), color="tab:green", ls=":", lw=1)
    ax3.text(0.02, 0.95, f"SLOW SWING {A['slow_pct']:.1f} %", transform=ax3.transAxes, va="top",
             color="tab:green", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=7, loc="lower left")
    ax4 = fig.add_subplot(gs[r, 3], sharey=ax2)
    ax4.plot(t, pc(A["fast"]), ".-", color="tab:purple", ms=2, lw=0.7)
    s = pc(A["fast"].std()); ax4.axhspan(-s, s, color="tab:purple", alpha=0.15)
    ax4.text(0.02, 0.95, f"FAST SWING SD {A['fast_pct']:.2f} %", transform=ax4.transAxes, va="top",
             color="tab:purple", fontsize=12, fontweight="bold")
    for j, a_ in enumerate([ax, ax2, ax3, ax4]):
        a_.axhline(0, color="k", lw=0.5, alpha=0.5)
        if r == 0:
            a_.set_title(coltitles[j], loc="left", fontsize=10)
        if r == 3:
            a_.set_xlabel("time in VT recording [s]")

rows = []
for p in files:
    A = analyse(p); day = "day 1" if "261130" in p else ("day 2" if "261201" in p else "day 3")
    rows.append(dict(day=day, name=os.path.basename(p), trend=abs(A["trend_pct"]), slow=A["slow_pct"],
                     fast=A["fast_pct"], wander=A["wander_pct"]))
d = pd.DataFrame(rows)
d.round(3).to_csv(td.TOOLKIT / "dev" / "baseline_metrics_all_VTs.csv", index=False)
cols = {"day 1": "tab:blue", "day 2": "tab:orange", "day 3": "tab:red"}
opts = {"trend": [1.5, 2, 3], "slow": [3, 4, 6], "fast": [0.5, 0.6, 1.0]}
labs = {"trend": "|TREND| [%]", "slow": "SLOW SWING [%]", "fast": "FAST SWING SD [%]"}
note = {"day 2/VT 03 CLOGGED CHANNEL 01+1mgml": "clog", "day 2/VT 04 1mgml": "step",
        "day 3/VT 04 flow with no droplets": "no droplets"}
for j, k in enumerate(["trend", "slow", "fast"]):
    ax = fig.add_subplot(gs[4, j])
    for i, (day, g) in enumerate(d.groupby("day")):
        xs = i + np.linspace(-0.25, 0.25, len(g))
        ax.scatter(xs, g[k], color=cols[day], s=40, zorder=3)
        for xx, (_, rr) in zip(xs, g.iterrows()):
            key = f"{day}/{rr['name']}"
            if key in note:
                ax.annotate(note[key], (xx, rr[k]), xytext=(6, 0), textcoords="offset points", fontsize=8)
    for v, ls, lab in zip(opts[k], [":", "--", "-."], ["strict", "proposed", "loose"]):
        ax.axhline(v, color="0.3", ls=ls, lw=1.2); ax.text(2.45, v, f" {lab} {v:g} %", va="center", fontsize=8)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["day 1\n(14 VTs)", "day 2\n(7 VTs)", "day 3\n(9 VTs)"])
    ax.set_xlim(-0.5, 3.1); ax.set_yscale("log"); ax.set_ylabel(labs[k])
    ax.set_title(f"all VTs: {labs[k]} with the three candidate limits", loc="left", fontsize=10)
ax = fig.add_subplot(gs[4, 3]); ax.set_axis_off()
ax.text(0, 1, "How to read it\n\n"
        "- TREND: steady drift in one direction during the\n  ~9 s recording (straight line, start -> end).\n  A step near the start or end also tilts the line\n  (day 3 VT 05: drop at ~7 s -> trend AND slow swing).\n\n"
        "- SLOW SWING: baseline moving up AND down over\n  >= 0.5 s, after the straight line is removed\n"
        "  (shifts, steps, bumps). The old 'wander' (orange\n  squares) mixes this with the trend and is coarser.\n\n"
        "- FAST SWING: quicker up-and-down (< 0.5 s),\n  i.e. over a few droplets.\n\n"
        "- All in % of the VT's own baseline. 1 % at a 0.7 V\n  baseline = 7 mV; with the threshold ~0.13 V above\n"
        "  baseline and dim droplets at ~0.1-0.2 V,\n  7 mV is 3-7 % of their amplitude.\n\n"
        "- Each 50 ms baseline value is precise to < 1 mV,\n  so the swings are real, not estimation noise.",
        va="top", fontsize=10, transform=ax.transAxes)
out = td.TOOLKIT / "dev" / "baseline_within_recording_explained.png"
fig.savefig(out, dpi=90, bbox_inches="tight"); print(out)
