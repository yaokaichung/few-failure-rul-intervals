"""R1.3 / R3.4: C-MAPSS single source, target-only fitness, without vs with the sigma-scale fix (same seeds).
Per method: mean IS, mean and minimum window coverage, number of catastrophic runs (IS > 2 x G_HEAD in the same run),
over 12 pairs x 3 seeds x k in {5, 10, 20}. Usage: python analysis/analyze_targetonly.py"""
import json, glob, numpy as np
M = ['RS', 'GA', 'PSO', 'CMA-ES', 'SSO', 'SSO-SI']
R = {f: [json.load(open(p)) for p in sorted(glob.glob(f'results/cmapss_to_{f}/results/*.json'))] for f in ('nofix', 'fix')}
print(f"runs: nofix {len(R['nofix'])}, fix {len(R['fix'])}\n")
print(f"{'method':8s} | {'without scale fix: IS   cov  min cov  cat':44s} | with scale fix: IS   cov  min cov  cat")
for m in M:
    line = f'{m:8s}'
    for f in ('nofix', 'fix'):
        v = [(r[f'k{k}_{m}'], r[f'k{k}_G_HEAD']) for r in R[f] for k in (5, 10, 20) if f'k{k}_{m}' in r]
        if not v: line += ' | ' + ' ' * 44; continue
        IS = [a['IS'] for a, _ in v]; cov = [a['cov90'] for a, _ in v]; cat = sum(a['IS'] > 2 * g['IS'] for a, g in v)
        line += f" |               {np.mean(IS):7.1f} {np.mean(cov):.3f}  {np.min(cov):.3f}  {cat:3d}/{len(v)}"
    print(line)
