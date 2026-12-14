"""Revision analysis (TR-2026-2045): N-CMAPSS results -> target-level tables.
 - catastrophic runs: IS > 2 x G_HEAD IS in the same run
 - IS, width, coverage reported separately (R2.6)
 - target-level inference (R1.4, R2.6): average the 5 seeds within each target first, then
   paired Wilcoxon over the 9 targets + cluster (target) bootstrap 95% CI of the mean difference.
   Equivalence (TOST-style): 'equivalent' only if the bootstrap 90% CI lies inside +-MARGIN of the reference IS.
Usage: python analysis/analyze_ncmapss.py results/ncmapss_v3 [REF=SSO-SI]"""
import json, glob, sys, os, numpy as np
from scipy.stats import wilcoxon
D = sys.argv[1]; REF = sys.argv[2] if len(sys.argv) > 2 else 'SSO-SI'; MARGIN = 0.05; B = 10000
rng = np.random.default_rng(0)
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(D, 'results', 'run_*.json')))]
print(f'{len(R)} runs from {D}')
meths = [m for m in ['TGT_CAL', 'G_HEAD', 'G_FULL', 'ADAM-IS', 'ADAM-IS-1', 'RS', 'RS-1', 'GA', 'PSO', 'CMA-ES', 'SSO', 'SSO-SI', 'SSO-SI-1']
         if any(any(kk.endswith('_' + m) for kk in r) for r in R)]
targets = sorted({r['target'] for r in R})
for k in [int(x) for x in os.environ.get('KS', '3,5').split(',')]:
    print(f'\n===== k = {k} =====')
    print(f"{'method':11s} {'IS':>7s} {'width':>7s} {'cov':>6s} {'cat':>4s} {'worstIS':>8s} | target-level vs {REF}: diff  95%CI  p(Wilcoxon, n={len(targets)})  equiv±{int(MARGIN*100)}%")
    T = {m: {t: np.mean([r[f'k{k}_{m}']['IS'] for r in R if r['target'] == t and f'k{k}_{m}' in r]) for t in targets} for m in meths}
    for m in meths:
        v = [(r['target'], r[f'k{k}_{m}']) for r in R if f'k{k}_{m}' in r]
        cat = sum(1 for r in R if f'k{k}_{m}' in r and f'k{k}_G_HEAD' in r and r[f'k{k}_{m}']['IS'] > 2 * r[f'k{k}_G_HEAD']['IS'])
        a = lambda key: np.mean([x[key] for _, x in v])
        line = f"{m:11s} {a('IS'):7.1f} {a('width_mean'):7.1f} {a('cov90'):6.3f} {cat:4d} {max(x['IS'] for _, x in v):8.1f}"
        if m != REF and REF in T:
            d = np.array([T[m][t] - T[REF][t] for t in targets]); ref = np.mean([T[REF][t] for t in targets])
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
            lo, hi = np.percentile(bs, [2.5, 97.5]); l90, h90 = np.percentile(bs, [5, 95])
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            eq = 'yes' if (l90 > -MARGIN * ref and h90 < MARGIN * ref) else 'no'
            line += f" | {d.mean():+6.1f}  [{lo:+6.1f},{hi:+6.1f}]  p={p:.3f}  {eq}"
        print(line)
