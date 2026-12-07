"""Fine baseline trace: pulses masked (segment_vt + margin), median of remaining samples per window."""
import sys, glob, os, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import testdata as td; import fads_tools as f
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
root = str(td.DATA_ROOT)
WIN_MS, US = 50, 5.0
def fine(x, p):
    b = np.median(x); sd = f.vt_noise_sd(x, b)
    lvl = max(0.03, 5*sd) if sd == sd else 0.03
    pul = f.segment_vt(x, b, level=lvl)
    m = np.ones(len(x), bool)
    for s, e in zip(pul.start, pul.end):
        w = e - s; m[max(0, s - w//2): e + w//2] = False
    n = int(WIN_MS*1000/US); k = len(x)//n
    t, y, cov = [], [], []
    for i in range(k):
        sl = slice(i*n, (i+1)*n); mm = m[sl]
        cov.append(mm.mean())
        if mm.sum() > 0.1*n:
            t.append((i+0.5)*n*US*1e-6); y.append(np.median(x[sl][mm]))
    return np.array(t), np.array(y), b, np.mean(cov), len(pul)
files = []
for alias in ['day1', 'day2', 'day3']:
    files += sorted(glob.glob(os.path.join(td.data(alias, raw=True), 'VT *')))
rows = []
fig, axs = plt.subplots(len(files)//3 + 1, 3, figsize=(18, 2.2*(len(files)//3+1)))
for ax, p in zip(axs.flat, files):
    x = f.load_vt(p)['pmt2'].to_numpy(np.float64)
    t, y, b, cov, npul = fine(x, None)
    a, c = np.polyfit(t, y, 1); res = y - (a*t + c)
    # reversals: smoothed (5 windows) trace, count direction changes with excursion > 3*resid noise
    rows.append(dict(file=p.split('FADS_data')[1][1:], base=round(b,3), cov=round(cov,2), n=len(y),
                     trend_mV=round(a*(t[-1]-t[0])*1000,1), resid_sd_mV=round(res.std()*1000,1),
                     resid_range_mV=round((res.max()-res.min())*1000,1), resid_range_rel_pct=round((res.max()-res.min())/b*100,2),
                     raw_range_rel_pct=round((y.max()-y.min())/b*100,2),
                     lag1=round(np.corrcoef(res[:-1], res[1:])[0,1],2)))
    ax.plot(t, y, '.-', ms=2, lw=0.7); ax.plot(t, a*t+c, 'k--', lw=0.8)
    ax.set_title(f"{os.path.basename(os.path.dirname(p))[:6]}…/{os.path.basename(p)}  base {b:.3f}", fontsize=8)
for ax in list(axs.flat)[len(files):]: ax.set_axis_off()
fig.tight_layout(); fig.savefig("fine_baseline_all.png", dpi=80)
pd.set_option("display.width", 250); print(pd.DataFrame(rows).to_string())
