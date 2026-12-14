"""C-MAPSS v3 tables (same statistics as analyze_ncmapss.py). Cluster = target subset (multi-source, n=4) or
source->target pair (single source, n=12); seeds averaged within cluster first. With n=4 the smallest possible
two-sided Wilcoxon p is 0.125, so for multi-source only the bootstrap CI and the count of targets favouring each
method are informative. Usage: python analysis/analyze_cmapss.py"""
import json, glob, os, numpy as np
from scipy.stats import wilcoxon
rng = np.random.default_rng(0); B = 10000; MARGIN = 0.05; REF = 'SSO-SI'
METH = ['TGT_CAL', 'G_HEAD', 'G_FULL', 'ADAM-IS', 'ADAM-IS-1', 'RS', 'RS-1', 'GA', 'PSO', 'CMA-ES', 'SSO', 'SSO-SI', 'SSO-SI-1']
D = 'results/cmapss_v3'
def load(pat):
    fs = sorted(glob.glob(f'{D}/results/{pat}'))
    R = [json.load(open(f)) for f in fs]
    for r in R: r['cl'] = '+'.join(r['sources']) + '->' + r['target'] if len(r['sources']) == 1 else r['target']
    return R
SETS = [('WKN-BiGRU-MSA, multi-source', 'run_WKN_FD*_s*.json', (5, 10, 20)),
        ('LSTM, multi-source', 'run_LSTM_FD*_s*.json', (3, 5, 10, 20)),
        ('LSTM, single source', 'run_FD00?_LSTM_FD*_s*.json', (5, 10, 20))]
for title, pat, ks in SETS:
    R = load(pat); cls = sorted({r['cl'] for r in R})
    print(f'\n################ {title}: {len(R)} runs, {len(cls)} clusters ################')
    for k in ks:
        ms = [m for m in METH if all(f'k{k}_{m}' in r for r in R)]
        T = {m: np.array([np.mean([r[f'k{k}_{m}']['IS'] for r in R if r['cl'] == c]) for c in cls]) for m in ms}
        print(f"k={k:<3d}{'method':10s} {'IS':>6s} {'width':>6s} {'cov':>6s} {'cat':>3s} | vs {REF}: diff [95% CI]  wins  p  equiv±5%")
        for m in ms:
            v = [r[f'k{k}_{m}'] for r in R]; cat = sum(r[f'k{k}_{m}']['IS'] > 2 * r[f'k{k}_G_HEAD']['IS'] for r in R)
            line = f"     {m:10s} {np.mean([x['IS'] for x in v]):6.1f} {np.mean([x['width_mean'] for x in v]):6.1f} {np.mean([x['cov90'] for x in v]):6.3f} {cat:3d}"
            if m != REF:
                d = T[m] - T[REF]; bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
                lo, hi = np.percentile(bs, [2.5, 97.5]); l9, h9 = np.percentile(bs, [5, 95]); ref = T[REF].mean()
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                line += f" | {d.mean():+5.1f} [{lo:+5.1f},{hi:+5.1f}]  {int((d < 0).sum())}/{len(d)}  {p:.3f}  {'yes' if l9 > -MARGIN*ref and h9 < MARGIN*ref else 'no'}"
            print(line)
