"""Why is the automatic anchoring ratio ('-A') 2-4 points below the best fixed ratio in coverage?
(1) Window vs unit-level (UNITMAX) calibration for every fixed ratio and for AUTO, on the same runs.
(2) Same-run check: AUTO against the fixed-ratio run that used the ratio AUTO chose (selection effect if AUTO is lower).
C-MAPSS is left out: its runs did not save unit ids (and its AUTO coverage is already 0.90-0.92).
Usage: python analysis/analyze_autoanchor_cov.py"""
import glob, json, os, numpy as np
A = 0.1
SETS = {'ncmapss': ((3, 5), {**{a: f'results/sens_ncmapss_anchor{a}/preds' for a in (0, 1, 2, 8)}, 4: 'results/ncmapss_v4u_random/preds'}),
        'battery': ((5, 10), {**{a: f'results/sens_battery_anchor{a}/preds' for a in (0, 1, 2, 8)}, 4: 'results/battery_random/preds'})}
def st(lo, hi, y, eng):
    c = (y >= lo) & (y <= hi); pu = np.array([c[eng == e].mean() for e in np.unique(eng)])
    IS = (hi - lo) + (2 / A) * np.maximum(lo - y, 0) + (2 / A) * np.maximum(y - hi, 0)
    return np.array([c.mean(), (pu >= 0.9).mean(), pu.min(), (hi - lo).mean(), IS.mean()])
def get(f, key):
    d = np.load(f); 
    if key not in d.files: return None
    y, e = d['y'], d['eng']; w = st(d[key][1], d[key][2], y, e); u = st(d['unit_' + key][0], d['unit_' + key][1], y, e)
    return w, u
for ds, (ks, refs) in SETS.items():
    auto = sorted(glob.glob(f'results/auto_{ds}/preds/*.npz')); names = [os.path.basename(f) for f in auto]
    js = {os.path.basename(p): json.load(open(p)) for p in glob.glob(f'results/auto_{ds}/results/*.json')}
    print(f'\n######## {ds}: {len(auto)} runs   cells: cov / units>=.9 / worst unit / width / IS')
    for k in ks:
        for m in ('SSO-SI', 'RS'):
            print(f'k={k} {m}')
            rows = {}
            for a, p in sorted(refs.items()):
                v = [get(f'{p}/{n}', f'k{k}_{m}') for n in names if os.path.exists(f'{p}/{n}')]; v = [x for x in v if x]
                if v: rows[f'fixed r={a}'] = (np.mean([x[0] for x in v], 0), np.mean([x[1] for x in v], 0), len(v))
            v = [get(f, f'k{k}_{m}-A') for f in auto]; v = [x for x in v if x]
            rows['AUTO'] = (np.mean([x[0] for x in v], 0), np.mean([x[1] for x in v], 0), len(v))
            for name, (w, u, n) in rows.items():
                print(f'   {name:11s} n={n:2d} | WINDOW {w[0]:.3f} {w[1]:.3f} {w[2]:.3f} {w[3]:5.1f} {w[4]:5.1f} | UNITMAX {u[0]:.3f} {u[1]:.3f} {u[2]:.3f} {u[3]:5.1f} {u[4]:5.1f}')
            # same-run comparison with the fixed ratio that AUTO chose
            dif = []
            for f, n in zip(auto, names):
                jn = n.replace('.npz', '.json'); jk = [j for j in js if j.endswith(jn) or j.replace('run_', '') == jn]
                if not jk: continue
                r = js[jk[0]].get(f'k{k}_{m}-A');  
                if not r or 'anchor_sel' not in r: continue
                a = int(r['anchor_sel']); p = refs.get(a)
                if p is None or not os.path.exists(f'{p}/{n}'): continue
                x, y = get(f, f'k{k}_{m}-A'), get(f'{p}/{n}', f'k{k}_{m}')
                if x and y: dif.append((x[0][0] - y[0][0], x[1][0] - y[1][0], x[0][4] - y[0][4]))
            if dif:
                d = np.array(dif); print(f'   AUTO minus fixed run at the chosen ratio (n={len(d)}): window cov {d[:,0].mean():+.3f}, unit cov {d[:,1].mean():+.3f}, window IS {d[:,2].mean():+.1f}')
