"""Unified table generator for the TR-2026-2045 resubmission (R1.6). Reads results/<set>/results/*.json and, where a
set has them, results/<set>/preds/*.npz; writes LaTeX tables to tables/ and the underlying numbers to tables/*.csv.
All intervals computed from saved predictions are clipped to [0, CAP] (CAP = 125 C-MAPSS, 100 otherwise). C-MAPSS
tables use the per-run JSON summaries, whose intervals are not clipped (predictions not archived in the repository).
Conventions: alpha = 0.1; catastrophic run = IS > 2 x IS of G_HEAD in the same run and configuration; target-level
statistics average the seeds within each target first.
Usage: python analysis/make_tables.py   (ROOT env var = folder holding results/, default '.')"""
import os, glob, json, re, numpy as np
ROOT = os.environ.get('ROOT', '.'); A = 0.1; OUT = os.environ.get('TABLES', 'tables'); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
def P(s): return f'{ROOT}/results/{s}'
def target(f): return re.sub(r'^run_|_s\d+\.(json|npz)$', '', os.path.basename(f))
def js(s, pat='run_*.json'): return {os.path.basename(f): json.load(open(f)) for f in sorted(glob.glob(f'{P(s)}/results/{pat}'))}
def npzs(s): return sorted(glob.glob(f'{P(s)}/preds/*.npz'))
def ev(lo, hi, y, eng, cap):
    lo, hi = np.clip(lo, 0, cap), np.clip(hi, 0, cap); c = (y >= lo) & (y <= hi)
    pu = np.array([c[eng == e].mean() for e in np.unique(eng)])
    IS = (hi - lo) + (2 / A) * np.maximum(lo - y, 0) + (2 / A) * np.maximum(y - hi, 0)
    return dict(cov=c.mean(), u90=(pu >= 1 - A).mean(), worst=pu.min(), width=(hi - lo).mean(), IS=IS.mean())
def window(d, key, cap): return ev(d[key][1], d[key][2], d['y'], d['eng'], cap)
def f1(x, n=1): return '--' if x is None or not np.isfinite(x) else f'{x:.{n}f}'
def tab(name, caption, head, rows, colspec, star=False, note='', fit=False):
    env = 'table*' if star else 'table'
    s = [f'\\begin{{{env}}}[t]\\centering', f'\\caption{{{caption}}}\\label{{tab:{name}}}', '\\footnotesize\\setlength{\\tabcolsep}{3pt}',
         ('\\resizebox{\\columnwidth}{!}{' if fit else '') + f'\\begin{{tabular}}{{{colspec}}}', '\\toprule', head + '\\\\', '\\midrule'] + [r + '\\\\' if r != '\\midrule' else r for r in rows] + \
        ['\\bottomrule', '\\end{tabular}' + ('}' if fit else '')] + ([f'\\\\[2pt]\\parbox{{\\linewidth}}{{\\scriptsize {note}}}'] if note else []) + [f'\\end{{{env}}}']
    open(f'{OUT}/{name}.tex', 'w').write('\n'.join(s) + '\n'); print('\n'.join(s), '\n')

# ---------------- Table 2: scale trap (refit with/without scale identification, standard CV+) ----------------
BB = ['ADAM-IS', 'RS', 'PSO', 'CMA-ES', 'SSO', 'SSO-SI']
SC = [('N-CMAPSS', 'ncmapss', 100.0, (3, 5)), ('Bearings', 'bearing', 100.0, (2,)), ('Batteries', 'battery', 100.0, (5, 10))]
rows = []; csv = ['dataset,method,variant,n,catastrophic,min_cov,mean_IS']
res2 = {}
for lab, stem, cap, ks in SC:
    for var, sub, key in (('refit', 'nofix', 'k'), ('refit', 'fix', 'k'), ('CV+', 'nofix', 'cvp_k'), ('CV+', 'fix', 'cvp_k')):
        for m in BB:
            cat = 0; cv = []; isv = []
            for f in npzs(f'cvp_{stem}_{sub}'):
                d = np.load(f)
                for k in ks:
                    kk = f'{key}{k}_{m}'; ref = f'k{k}_G_HEAD'
                    if kk not in d.files or ref not in d.files: continue
                    r = window(d, ref, cap)
                    e = window(d, kk, cap) if key == 'k' else ev(d[kk][0], d[kk][1], d['y'], d['eng'], cap)
                    cat += e['IS'] > 2 * r['IS']; cv.append(e['cov']); isv.append(e['IS'])
            res2[(lab, var, sub, m)] = (len(cv), cat, min(cv) if cv else np.nan, np.mean(isv) if isv else np.nan)
            csv.append(f'{lab},{m},{var}-{sub},{len(cv)},{cat},{res2[(lab, var, sub, m)][2]:.3f},{res2[(lab, var, sub, m)][3]:.2f}')
open(f'{OUT}/t2_scale.csv', 'w').write('\n'.join(csv))
for m in BB:
    cells = []
    for lab, *_ in SC:
        for var, sub in (('refit', 'nofix'), ('refit', 'fix'), ('CV+', 'nofix')):
            n, c, mc, _ = res2[(lab, var, sub, m)]; cells.append(f'{c}/{f1(mc, 2)}')
    rows.append(f'{m} & ' + ' & '.join(cells))
tot = []
for lab, *_ in SC:
    for var, sub in (('refit', 'nofix'), ('refit', 'fix'), ('CV+', 'nofix')):
        tot.append(str(sum(res2[(lab, var, sub, m)][1] for m in BB)))
rows += ['\\midrule', 'Total catastrophic & ' + ' & '.join(tot)]
n_runs = {lab: res2[(lab, 'refit', 'fix', 'SSO-SI')][0] for lab, *_ in SC}
tab('scale', r'Scale trap. Catastrophic runs / minimum window coverage over runs, per optimizer, for the refit construction without and with scale identification (Remedy 1a) and for standard CV+ without scale identification (Remedy 1b). Catastrophic: IS $>2\times$ that of G\_HEAD in the same run. Runs per cell: ' + ', '.join(f'{k} {v}' for k, v in n_runs.items()) + '.',
    'Method & \\multicolumn{3}{c}{N-CMAPSS} & \\multicolumn{3}{c}{Bearings} & \\multicolumn{3}{c}{Batteries}\\\\ & refit & +scale id. & CV+ & refit & +scale id. & CV+ & refit & +scale id. & CV+',
    rows, 'l' + 'ccc' * 3, star=True)
print('CV+ nofix vs fix catastrophic:', {lab: (sum(res2[(lab, 'CV+', 'nofix', m)][1] for m in BB), sum(res2[(lab, 'CV+', 'fix', m)][1] for m in BB)) for lab, *_ in SC})

# ---------------- Table 3: overfitting on C-MAPSS single source ----------------
def cm_single(s): return {k: v for k, v in js(s).items() if '_LSTM_' in k}
SETS3 = [('target-only', cm_single('cmapss_to_nofix'), ''), ('target-only + scale id.', cm_single('cmapss_to_fix'), ''),
         ('anchored $a{=}4$', cm_single('cmapss_v3'), ''), ('automatic $a$', cm_single('auto_cmapss1'), '-A')]
M3 = ['RS', 'GA', 'PSO', 'CMA-ES', 'SSO', 'SSO-SI']; rows = []; csv = ['setting,method,k,n,catastrophic,min_cov,mean_IS']
for lab, J, suf in SETS3:
    cells = []
    for m in M3:
        cat = 0; cv = []
        for r in J.values():
            for k in (5, 10, 20):
                kk = f'k{k}_{m}{suf}'
                if kk not in r: continue
                cat += r[kk]['IS'] > 2 * r[f'k{k}_G_HEAD']['IS']; cv.append(r[kk]['cov90'])
        cells.append(f'{cat}/{f1(min(cv), 2)}' if cv else '--'); csv.append(f'{lab},{m},5-20,{len(cv)},{cat},{min(cv) if cv else ""},')
    rows.append(f'{lab} & ' + ' & '.join(cells))
open(f'{OUT}/t3_overfit.csv', 'w').write('\n'.join(csv))
tab('overfit', 'Overfitting on C-MAPSS single source (36 runs $\\times$ $k\\in\\{5,10,20\\}$). Catastrophic runs / minimum window coverage. Scale identification does not remove the collapses of a target-only fitness; source anchoring does. The automatic ratio was run for RS and SSO-SI only.',
    'Fitness & ' + ' & '.join(M3), rows, 'l' + 'c' * len(M3), star=True)

# ---------------- Figure 2 data: interval score vs anchoring ratio ----------------
F2 = []; F2rows = ['dataset,method,k,ratio,IS,cov,n']
for lab, refs, auto, ks in (('N-CMAPSS', {0: 'sens_ncmapss_anchor0', 1: 'sens_ncmapss_anchor1', 2: 'sens_ncmapss_anchor2', 4: 'ncmapss_v4u_random', 8: 'sens_ncmapss_anchor8'}, 'auto_ncmapss', (3, 5)),
                            ('Batteries', {0: 'sens_battery_anchor0', 1: 'sens_battery_anchor1', 2: 'sens_battery_anchor2', 4: 'battery_random', 8: 'sens_battery_anchor8'}, 'auto_battery', (5, 10))):
    names = [os.path.basename(f) for f in npzs(auto)]
    for m in ('SSO-SI', 'RS'):
        for k in ks:
            for a, s in list(refs.items()) + [('auto', auto)]:
                key = f'k{k}_{m}' + ('-A' if a == 'auto' else ''); v = []
                for n in names:
                    f = f'{P(s)}/preds/{n}'
                    if os.path.exists(f):
                        d = np.load(f)
                        if key in d.files: v.append(window(d, key, 100.0))
                if v: F2rows.append(f'{lab},{m},{k},{a},{np.mean([x["IS"] for x in v]):.2f},{np.mean([x["cov"] for x in v]):.3f},{len(v)}')
open(f'{OUT}/fig2_anchor.csv', 'w').write('\n'.join(F2rows)); print('\n'.join(F2rows), '\n')

# ---------------- Table 4: calibration rules (random protocol; same out-of-fold scores) ----------------
rows = []; csv = ['dataset,k,method,rule,cov,u90,worst,width,IS']
for lab, stem, cap, ks in SC:
    for k in ks:
        for m in ('G_HEAD', 'SSO-SI'):
            R = {r: [] for r in ('window', 'unit', 'engine max', 'CV+')}
            for f in npzs(f'cvp_{stem}_fix'):
                d = np.load(f); key = f'k{k}_{m}'
                if f'oofu_{key}' not in d.files: continue
                sc, su = np.abs(d[f'oof_{key}']).astype(float), d[f'oofu_{key}']; mu, s = d[key][0].astype(float), d[f'sd_{key}'].astype(float); y, eng = d['y'], d['eng']
                qw = np.quantile(sc, min(1, (1 - A) * (1 + 1 / len(sc)))); us = np.unique(su)
                qu = max(np.quantile(sc[su == u], 1 - A) for u in us)
                mx = np.sort([sc[su == u].max() for u in us]); qm = mx[min(len(mx) - 1, int(np.ceil((1 - A) * (len(mx) + 1))) - 1)]
                for nm, q in (('window', qw), ('unit', qu), ('engine max', qm)): R[nm].append(ev(mu - q * s, mu + q * s, y, eng, cap))
                R['CV+'].append(ev(d[f'cvp_{key}'][0], d[f'cvp_{key}'][1], y, eng, cap))
            for nm, v in R.items():
                if not v: continue
                a = {x: np.mean([r[x] for r in v]) for x in v[0]}
                csv.append(f'{lab},{k},{m},{nm},{a["cov"]:.3f},{a["u90"]:.3f},{a["worst"]:.3f},{a["width"]:.1f},{a["IS"]:.1f}')
                rows.append(f'{lab if (nm == "window" and m == "G_HEAD" and k == ks[0]) else ""} & {k if (nm == "window" and m == "G_HEAD") else ""} & {m.replace(chr(95), chr(92) + chr(95)) if nm == "window" else ""} & {nm} & {a["cov"]:.2f} & {a["u90"]:.2f} & {a["worst"]:.2f} & {a["width"]:.1f} & {a["IS"]:.1f}')
        rows.append('\\midrule')
rows = rows[:-1]; open(f'{OUT}/t4_calibration.csv', 'w').write('\n'.join(csv))
tab('calib', 'Calibration rules on the same out-of-fold scores (random protocol, scale identification). Window coverage, share of test units with $\\ge90\\%$ of windows covered, worst unit, mean width and interval score. Engine max: rule of~\\cite{yan2026causal}.',
    'Data & $k$ & Method & Rule & Cov. & Units & Worst & Width & IS', rows, 'llllccccc', fit=True)

# ---------------- Table 5: when adaptation pays ----------------
def tgt_stats(per_run, ref='G_HEAD'):
    """per_run: list of (target, {method: IS}). Returns mean IS per method and, vs ref, a marker from the target-level
    cluster bootstrap: 'v' better (95% CI of mean diff < 0), '^' worse (CI > 0), '=' equivalent (90% CI within +-5%)."""
    T = sorted(set(t for t, _ in per_run)); out = {}
    meths = set().union(*[set(x) for _, x in per_run])
    for m in meths:
        tv = {t: np.mean([x[m] for tt, x in per_run if tt == t and m in x]) for t in T if any(m in x for tt, x in per_run if tt == t)}
        rv = {t: np.mean([x[ref] for tt, x in per_run if tt == t and ref in x]) for t in tv}
        dif = np.array([tv[t] - rv[t] for t in tv]); refm = np.mean(list(rv.values()))
        if m == ref or len(dif) < 2: out[m] = (np.mean(list(tv.values())), ''); continue
        bs = np.array([dif[rng.integers(0, len(dif), len(dif))].mean() for _ in range(10000)])
        l95, h95 = np.percentile(bs, [2.5, 97.5]); l90, h90 = np.percentile(bs, [5, 95])
        mk = '$\\downarrow$' if h95 < 0 else '$\\uparrow$' if l95 > 0 else '$\\approx$' if (l90 > -0.05 * refm and h90 < 0.05 * refm) else ''
        out[m] = (np.mean(list(tv.values())), mk)
    return out
M5 = ['SRC_CAL', 'TGT_CAL', 'G_HEAD', 'G_FULL', 'ADAM-IS', 'RS', 'SSO-SI']
cols = []
def from_json(J, k, k0J=None):
    pr = []
    for n, r in J.items():
        x = {m: r[f'k{k}_{m}']['IS'] for m in M5 if f'k{k}_{m}' in r}; cv = {m: r[f'k{k}_{m}']['cov90'] for m in M5 if f'k{k}_{m}' in r}
        n0 = n.replace('run_LSTM_', 'run_')
        if k0J is not None and n0 in k0J and 'k0_SRC_CAL' in k0J[n0]:
            x['SRC_CAL'] = k0J[n0]['k0_SRC_CAL']['IS']; cv['SRC_CAL'] = k0J[n0]['k0_SRC_CAL']['cov90']
        pr.append((target(n), x, cv))
    return pr
def from_npz(s, k, cap):
    pr = []
    for f in npzs(s):
        d = np.load(f); x, cv = {}, {}
        for m in M5:
            key = f'k0_{m}' if m == 'SRC_CAL' else f'k{k}_{m}'
            if key in d.files: e = window(d, key, cap); x[m] = e['IS']; cv[m] = e['cov']
        pr.append((target(f), x, cv))
    return pr
cmv3 = js('cmapss_v3'); cml = js('cmapss_lstm')
SETS5 = [('C-MAPSS WKN, $k{=}10$', from_json({n: r for n, r in cmv3.items() if n.startswith('run_WKN_')}, 10)),
         ('C-MAPSS LSTM, $k{=}10$', from_json({n: r for n, r in cmv3.items() if n.startswith('run_LSTM_')}, 10, {n: r for n, r in cml.items() if re.match(r'run_FD00\d_s\d+\.json$', n)})),
         ('N-CMAPSS, $k{=}5$', from_npz('ncmapss_v3', 5, 100.0)), ('Bearings, $k{=}2$', from_npz('bearing_random', 2, 100.0)),
         ('Batteries, $k{=}10$', from_npz('battery_random', 10, 100.0))]
csv = ['set,method,IS,cov,marker,n_targets']; T5 = {}
for lab, pr in SETS5:
    st = tgt_stats([(t, x) for t, x, _ in pr]); covm = {m: np.mean([c[m] for _, _, c in pr if m in c]) for m in M5 if any(m in c for _, _, c in pr)}
    T5[lab] = (st, covm)
    for m in M5:
        if m in st: csv.append(f'"{lab}",{m},{st[m][0]:.2f},{covm[m]:.3f},{st[m][1]},{len(set(t for t, _, _ in pr))}')
open(f'{OUT}/t5_main.csv', 'w').write('\n'.join(csv))
rows = []
for m in M5:
    cells = []
    for lab, _ in SETS5:
        st, covm = T5[lab]
        cells.append(f'{st[m][0]:.1f}{st[m][1]} & {covm[m]:.2f}' if m in st else '-- & --')
    rows.append(m.replace('_', '\\_') + ' & ' + ' & '.join(cells))
tab('main', 'When adaptation pays: mean interval score and window coverage on new units. Marks against G\\_HEAD from the target-level cluster bootstrap: $\\downarrow$ lower IS (95\\% CI), $\\uparrow$ higher, $\\approx$ equivalent within $\\pm5\\%$ (90\\% CI). SRC\\_CAL uses no target failures. C-MAPSS from run summaries (intervals not clipped).',
    'Method & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{lab}}}' for lab, _ in SETS5) + '\\\\ & ' + ' & '.join(['IS & Cov.'] * len(SETS5)),
    rows, 'l' + 'rc' * len(SETS5), star=True)

# ---------------- Table 6: maintenance (first replacement) ----------------
H = 20.0; RATIOS = (10, 50)
def runs(eng):
    idx = np.flatnonzero(np.r_[True, eng[1:] != eng[:-1]]); return np.split(np.arange(len(eng)), idx[1:])
def policy(lo, y, U, W):
    out = []
    for u in U:
        hit = np.flatnonzero((lo[u] <= H) & (y[u] > 0))
        out.append((0, y[u][hit[0]], hit[0] + W) if len(hit) else (1, 0.0, len(u) - 1 + W))
    return np.array(out)
rows = []; csv = ['dataset,k,method,bound,units,miss_pct,wasted,' + ','.join(f'cost_{r}' for r in RATIOS)]
for lab, s, W, k in (('N-CMAPSS', 'ncmapss_v3', 20, 5), ('Batteries', 'battery_random', 10, 10)):
    S = {}
    for f in npzs(s):
        d = np.load(f); y = d['rtf_y']; U = runs(d['rtf_eng'])
        for m in M5:
            key = f'k0_{m}' if m == 'SRC_CAL' else f'k{k}_{m}'
            if f'rtf_{key}' not in d.files: continue
            S.setdefault((m, 'two-sided 90\\%'), []).append(policy(d[f'rtf_{key}'], y, U, W))
            mu = d[f'rtfmu_{key}'] if f'rtfmu_{key}' in d.files else (d[key][0] if len(d[key][0]) == len(y) else None)
            sd = d[f'rtfsd_{key}'] if f'rtfsd_{key}' in d.files else (d[f'sd_{key}'] if f'sd_{key}' in d.files and len(d[f'sd_{key}']) == len(y) else None)
            if mu is not None and sd is not None and f'oof_{key}' in d.files:
                sc = -d[f'oof_{key}']; q1 = np.quantile(sc, min(1, 0.95 * (1 + 1 / len(sc))))
                S.setdefault((m, 'one-sided 95\\%'), []).append(policy(mu - q1 * sd, y, U, W))
    first = True
    for (m, b), v in S.items():
        Aa = np.vstack(v); miss = Aa[:, 0]; wasted = Aa[miss == 0, 1].mean() if (miss == 0).any() else np.nan; life = Aa[:, 2].sum()
        cr = [1000 * (r * miss.sum() + (1 - miss).sum()) / life for r in RATIOS]
        csv.append(f'{lab},{k},{m},{b},{len(Aa)},{100*miss.mean():.1f},{wasted:.1f},' + ','.join(f'{c:.2f}' for c in cr))
        rows.append(f'{lab if first else ""} & {m.replace("_", chr(92) + "_")} & {b} & {100*miss.mean():.1f} & {f1(wasted)} & ' + ' & '.join(f'{c:.2f}' for c in cr)); first = False
    rows.append('\\midrule')
rows = rows[:-1]; open(f'{OUT}/t6_maint.csv', 'w').write('\n'.join(csv))
tab('maint', 'First-replacement policy on held-out run-to-failure units ($H=20$; N-CMAPSS $k=5$, batteries $k=10$, SRC\\_CAL $k=0$): missed failures, mean wasted remaining life of preventive replacements, and cost rate ($\\times10^3$ per window) for $c_f/c_p=10$ and 50.',
    'Data & Method & Lower bound & Miss \\% & Wasted & $c_f/c_p{=}10$ & 50', rows, 'lllcccc', star=True)
