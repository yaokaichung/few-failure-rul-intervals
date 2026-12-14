"""Refit CV+ (paper) vs standard CV+ (Barber et al. 2021), each without / with the sigma-scale fix. All intervals clipped
to [0, 100]. Mean window coverage, mean width, mean IS, and catastrophic runs (IS > 2 x G_HEAD refit-with-fix IS of the
same run and budget). Usage: python analysis/analyze_cvplus.py"""
import glob, numpy as np
A = 0.1; CAP = 100.0; M = ['TGT_CAL', 'G_HEAD', 'ADAM-IS', 'RS', 'PSO', 'CMA-ES', 'SSO', 'SSO-SI']
def st(lo, hi, y):
    lo, hi = np.clip(lo, 0, CAP), np.clip(hi, 0, CAP); IS = (hi - lo) + 2 / A * np.maximum(lo - y, 0) + 2 / A * np.maximum(y - hi, 0)
    return ((y >= lo) & (y <= hi)).mean(), (hi - lo).mean(), IS.mean()
for d, ks in (('ncmapss', (3, 5)), ('battery', (5, 10)), ('bearing', (2,))):
    F = {fx: {f.split('/')[-1]: f for f in glob.glob(f'results/cvp_{d}_{fx}/preds/*.npz')} for fx in ('nofix', 'fix')}
    runs = sorted(set(F['nofix']) & set(F['fix']))
    if not runs: print(f'{d}: no paired runs yet'); continue
    print(f'\n### {d}: {len(runs)} paired runs      cells = cov / width / IS / #catastrophic')
    for k in ks:
        print(f"k={k:<2d} {'method':8s} | {'refit, no fix':24s} | {'refit + scale fix':24s} | {'std CV+, no fix':24s} | std CV+ + fix")
        for m in M:
            cells = {c: [] for c in ('rn', 'rf', 'cn', 'cf')}; ref = []
            for r in runs:
                dn, df = np.load(F['nofix'][r]), np.load(F['fix'][r]); key = f'k{k}_{m}'
                if key not in df.files or f'cvp_{key}' not in df.files: continue
                y = df['y']; ref.append(st(df[f'k{k}_G_HEAD'][1], df[f'k{k}_G_HEAD'][2], y)[2])
                cells['rn'].append(st(dn[key][1], dn[key][2], y)); cells['rf'].append(st(df[key][1], df[key][2], y))
                cells['cn'].append(st(dn[f'cvp_{key}'][0], dn[f'cvp_{key}'][1], y)); cells['cf'].append(st(df[f'cvp_{key}'][0], df[f'cvp_{key}'][1], y))
            if not ref: continue
            out = []
            for c in ('rn', 'rf', 'cn', 'cf'):
                a = np.array(cells[c]); cat = int((a[:, 2] > 2 * np.array(ref)).sum())
                out.append(f'{a[:,0].mean():.2f}/{a[:,1].mean():5.1f}/{a[:,2].mean():6.1f}/{cat:2d}')
            print(f'     {m:8s} | ' + ' | '.join(f'{o:24s}' for o in out))
