"""Hierarchical conformal calibration (Lee, Barber & Willett 2023, arXiv:2306.06342) vs window- and unit-level rules.
Uses the signed out-of-fold scores (oof_k*), their unit ids (oofu_k*) and the deployed head (k*_<m>: mu; sd_k*: sigma)
already saved in results/<dir>/preds/*.npz. No model is re-run.
Rules (all applied to the same refitted head, interval mu +/- T*sigma):
  WINDOW : pooled (1-a)(1+1/n) quantile over all OOF windows (longer units weigh more)        [as in the paper]
  HCP    : each calibration unit gets total weight 1/(K+1), plus mass 1/(K+1) at +inf (finite-sample, new-unit coverage);
           infinite whenever K/(K+1) < 1-a, i.e. K < 9 units at a = 0.1
  HCP-PI : the same unit-equal weighting without the +inf mass (plug-in; no finite-sample guarantee)
  UNITMAX: max over units of the within-unit (1-a) quantile                                     [as in the paper]
Reported per rule (mean over runs): window coverage, share of test units with >= 90% of windows covered, worst test unit's
coverage, mean width, IS; for HCP also the share of runs where T = inf.
Usage: python analysis/analyze_hcp.py   (ROOT env var = folder holding results/, default '.')"""
import glob, os, re, numpy as np
ROOT = os.environ.get('ROOT', '.'); A = 0.1
SETS = [('N-CMAPSS', 'ncmapss_v4u', None), ('Bearing', 'bearing', 100.0), ('Battery', 'battery', 100.0)]

def wq(sc, w, level):
    o = np.argsort(sc); c = np.cumsum(w[o]); i = np.searchsorted(c, level - 1e-12)
    return np.inf if i >= len(sc) else sc[o][i]

def thresholds(sc, u):
    n = len(sc); K = len(np.unique(u)); Nk = {g: (u == g).sum() for g in np.unique(u)}; nk = np.array([Nk[g] for g in u])
    win = np.quantile(sc, min(1, (1 - A) * (1 + 1 / n)))
    hcp = wq(sc, 1 / ((K + 1) * nk), 1 - A)              # total finite mass K/(K+1); remainder sits at +inf
    hpi = wq(sc, 1 / (K * nk), 1 - A)
    umax = max(np.quantile(sc[u == g], 1 - A) for g in np.unique(u))
    return {'WINDOW': win, 'HCP': hcp, 'HCP-PI': hpi, 'UNITMAX': umax}, K

def stats(mu, s, T, y, eng, cap):
    lo, hi = mu - T * s, mu + T * s
    if cap is not None: lo, hi = np.clip(lo, 0, cap), np.clip(hi, 0, cap)
    elif not np.isfinite(T): lo, hi = np.full_like(mu, -np.inf), np.full_like(mu, np.inf)
    c = (y >= lo) & (y <= hi); pu = np.array([c[eng == e].mean() for e in np.unique(eng)])
    w = hi - lo; IS = w + (2 / A) * np.maximum(lo - y, 0) + (2 / A) * np.maximum(y - hi, 0)
    return np.array([c.mean(), (pu >= 0.9).mean(), pu.min(), w.mean(), IS.mean()])

for label, stem, cap in SETS:
    for pick in ('random', 'early'):
        fs = sorted(glob.glob(f'{ROOT}/results/{stem}_{pick}/preds/*.npz'))
        if not fs: print(f'[{label} {pick}] no results'); continue
        keys = {}
        for f in fs:
            for kk in np.load(f).files:
                m = re.match(r'oofu_k(\d+)_(.+)$', kk)
                if m: keys.setdefault(int(m.group(1)), set()).add(m.group(2))
        print(f'\n######## {label}  protocol={pick}  ({len(fs)} runs) ########')
        for k in sorted(keys):
            print(f'k={k}  {"method":9s} {"rule":8s}   cov   units>=.9  worst   width      IS   (inf runs)')
            for m in sorted(keys[k]):
                R = {r: [] for r in ('WINDOW', 'HCP', 'HCP-PI', 'UNITMAX')}; ninf = 0; Ks = []
                for f in fs:
                    d = np.load(f)
                    if f'oofu_k{k}_{m}' not in d.files: continue
                    sc = np.abs(d[f'oof_k{k}_{m}'].astype(float)); u = d[f'oofu_k{k}_{m}']
                    mu = d[f'k{k}_{m}'][0].astype(float); s = d[f'sd_k{k}_{m}'].astype(float); y, eng = d['y'], d['eng']
                    T, K = thresholds(sc, u); Ks.append(K); ninf += not np.isfinite(T['HCP'])
                    for r in R: R[r].append(stats(mu, s, T[r], y, eng, cap))
                for r, v in R.items():
                    a = np.mean(v, 0); extra = f'  ({ninf}/{len(v)} inf, K={min(Ks)}-{max(Ks)})' if r == 'HCP' else ''
                    print(f'      {m:9s} {r:8s} {a[0]:.3f}   {a[1]:.3f}   {a[2]:.3f} {a[3]:7.1f} {a[4]:7.1f}{extra}')
