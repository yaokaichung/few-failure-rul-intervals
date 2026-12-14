"""Coverage gap analysis (R2.7, R3.5): standard CV+ vs weighted CV+, random vs earliest-failure label protocol.
Window coverage, share of test units with >= 90% of their windows covered, mean width, IS; averaged over runs.
Usage: python analysis/analyze_coverage_v4.py"""
import glob, os, numpy as np
METH = ['TGT_CAL', 'G_HEAD', 'G_FULL', 'ADAM-IS', 'RS', 'SSO-SI']
def stats(lo, hi, y, eng):
    c = (y >= lo) & (y <= hi); u = [c[eng == e].mean() >= 0.9 for e in np.unique(eng)]
    w = hi - lo; IS = w + 20 * np.maximum(lo - y, 0) + 20 * np.maximum(y - hi, 0)
    return c.mean(), np.mean(u), w.mean(), IS.mean()
for pick in ('random', 'early'):
    fs = sorted(glob.glob(f"results/ncmapss_v4{os.environ.get('SUFFIX', '')}_{pick}/preds/*.npz"))
    if not fs: print(f'[{pick}] no results yet'); continue
    print(f'\n######## protocol = {pick}  ({len(fs)} runs) ########')
    for k in (3, 5):
        print(f"k={k}  {'method':8s} | {'standard CV+: cov  units>=.9  width   IS':40s} | {'weighted CV+: cov  units>=.9  width   IS'}")
        for m in METH:
            A, B = [], []
            for f in fs:
                d = np.load(f); key = f'k{k}_{m}'
                if key not in d.files: continue
                y, eng = d['y'], d['eng']; A.append(stats(d[key][1], d[key][2], y, eng))
                if f'wcp_{key}' in d.files: B.append(stats(d[f'wcp_{key}'][0], d[f'wcp_{key}'][1], y, eng))
            a = np.mean(A, 0); line = f"      {m:8s} |              {a[0]:.3f}  {a[1]:.3f}  {a[2]:6.1f} {a[3]:6.1f}"
            if B: b = np.mean(B, 0); line += f"   |              {b[0]:.3f}  {b[1]:.3f}  {b[2]:6.1f} {b[3]:6.1f}"
            C = [stats(np.load(f)[f'unit_k{k}_{m}'][0], np.load(f)[f'unit_k{k}_{m}'][1], np.load(f)['y'], np.load(f)['eng']) for f in fs if f'unit_k{k}_{m}' in np.load(f).files]
            if C: c = np.mean(C, 0); line += f"   | unit CV+: {c[0]:.3f}  {c[1]:.3f}  {c[2]:6.1f} {c[3]:6.1f}"
            print(line)
