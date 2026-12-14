"""Automatic anchoring ratio ('-A', inner leave-one-unit-out) vs fixed ratios, scale fix on everywhere.
Fixed-ratio references: C-MAPSS single source: ratio 0 = results/cmapss_to_fix, ratio 4 = results/cmapss_v3 (LSTM single
source); N-CMAPSS: results/sens_ncmapss_anchor{0,1,2,8} and results/ncmapss_v4u_random (4); batteries: results/sens_battery_
anchor{0,1,2,8} and results/battery_random (4). Cells: mean IS / mean cov / catastrophic (IS > 2 x G_HEAD of that run).
Usage: python analysis/analyze_autoanchor.py"""
import json, glob, collections, numpy as np
def L(pat): return {p.split('/')[-1]: json.load(open(p)) for p in glob.glob(pat)}
SETS = {'cmapss1': ((5, 10, 20), {'0': 'results/cmapss_to_fix/results/run_FD00?_LSTM_*.json', '4': 'results/cmapss_v3/results/run_FD00?_LSTM_*.json'}),
        'ncmapss': ((3, 5), {**{str(a): f'results/sens_ncmapss_anchor{a}/results/*.json' for a in (0, 1, 2, 8)}, '4': 'results/ncmapss_v4u_random/results/*.json'}),
        'battery': ((5, 10), {**{str(a): f'results/sens_battery_anchor{a}/results/*.json' for a in (0, 1, 2, 8)}, '4': 'results/battery_random/results/*.json'})}
for d, (ks, refs) in SETS.items():
    A = L(f'results/auto_{d}/results/*.json')
    if not A: print(f'{d}: no auto results yet'); continue
    R = {a: L(p) for a, p in sorted(refs.items(), key=lambda x: float(x[0]))}
    print(f'\n### {d}: {len(A)} runs with automatic ratio')
    for k in ks:
        for m in ('SSO-SI', 'RS'):
            line = f'k={k:<2d} {m:6s}'
            for a, Rr in R.items():
                v = [(Rr[f][f'k{k}_{m}'], Rr[f][f'k{k}_G_HEAD']) for f in A if f in Rr and f'k{k}_{m}' in Rr[f]]
                if v: line += f" | r={a}: {np.mean([x['IS'] for x, _ in v]):6.1f}/{np.mean([x['cov90'] for x, _ in v]):.2f}/{sum(x['IS'] > 2 * g['IS'] for x, g in v):2d}"
            v = [(r[f'k{k}_{m}-A'], r[f'k{k}_G_HEAD']) for r in A.values() if f'k{k}_{m}-A' in r]
            sel = collections.Counter(x['anchor_sel'] for x, _ in v)
            line += f" || AUTO: {np.mean([x['IS'] for x, _ in v]):6.1f}/{np.mean([x['cov90'] for x, _ in v]):.2f}/{sum(x['IS'] > 2 * g['IS'] for x, g in v):2d}  chosen {dict(sorted(sel.items()))}"
            print(line)
