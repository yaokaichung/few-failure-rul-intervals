"""R1.6: comparison with the engine-level conformal rule of ref. [33] (Yan, released code, no paper): calibrate on the
MAXIMUM normalised error of each calibration unit, s_u = max_t |y - mu| / sigma, q = conformal (1-alpha) quantile of
{s_u} (with k <= 9 units the finite-sample quantile is the largest s_u). Ours (unit-level CV+): s_u = within-unit
(1-alpha) quantile of the window scores, q = max_u s_u. Window-level CV+ for reference. Same predictions, same OOF scores
(saved by run_tl_ncmapss_v4.py / run_tl_bearing.py / run_tl_battery.py), only the calibration rule differs.
Usage: python analysis/compare_ref33.py"""
import glob, numpy as np
A = 0.1; CAP = {'ncmapss_v4u_random': 100.0, 'bearing_random': 100.0, 'battery_random': 100.0}
def stats(mu, s, q, y, eng, cap):
    lo, hi = np.clip(mu - q * s, 0, cap), np.clip(mu + q * s, 0, cap); c = (y >= lo) & (y <= hi)
    IS = (hi - lo) + 2 / A * np.maximum(lo - y, 0) + 2 / A * np.maximum(y - hi, 0)
    return c.mean(), np.mean([c[eng == e].mean() >= 0.9 for e in np.unique(eng)]), (hi - lo).mean(), IS.mean()
for D, ks, meths in [('ncmapss_v4u_random', (3, 5), ['G_HEAD', 'SSO-SI']), ('battery_random', (5, 10), ['G_HEAD', 'SSO-SI']),
                     ('bearing_random', (2,), ['G_HEAD', 'SSO-SI'])]:
    fs = sorted(glob.glob(f'results/{D}/preds/*.npz')); print(f'\n### {D} ({len(fs)} runs)   cov  units>=.9  width   IS')
    for k in ks:
        for m in meths:
            R = {'window CV+': [], 'unit CV+ (ours)': [], 'max-error [33]': []}
            for f in fs:
                d = np.load(f); key = f'k{k}_{m}'
                if f'oofu_{key}' not in d.files: continue
                sc, su = np.abs(d[f'oof_{key}']), d[f'oofu_{key}']; mu, s = d[key][0], d[f'sd_{key}']; y, eng = d['y'], d['eng']
                n = len(sc); qw = np.quantile(sc, min(1, (1 - A) * (1 + 1 / n)))
                qu = max(np.quantile(sc[su == u], 1 - A) for u in np.unique(su))
                mx = np.array([sc[su == u].max() for u in np.unique(su)]); K = len(mx)
                qm = np.sort(mx)[min(K - 1, int(np.ceil((1 - A) * (K + 1))) - 1)]
                for nm, q in (('window CV+', qw), ('unit CV+ (ours)', qu), ('max-error [33]', qm)): R[nm].append(stats(mu, s, q, y, eng, CAP[D]))
            for nm, v in R.items():
                if v: a = np.mean(v, 0); print(f'k={k:<2d} {m:7s} {nm:16s} {a[0]:.3f}  {a[1]:.3f}  {a[2]:6.1f} {a[3]:6.1f}')
