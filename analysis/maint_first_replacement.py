"""R2.8: unit-level maintenance evaluation. For each held-out run-to-failure unit, walk its windows in time order and
replace at the FIRST window whose RUL lower bound <= H. Later windows are ignored (the asset is gone).
  missed failure : no trigger before failure                         -> cost c_f, life used = full life
  preventive     : trigger at true RUL y_r > 0                        -> cost c_p, wasted life = y_r
Cost rate (renewal-reward) = sum(cost) / sum(life used), per cycle; reported for several c_f/c_p.
Lower bounds compared: (a) two-sided 90% CV+ interval (as in the submitted paper);
                       (b) one-sided 95% CV+ lower bound from signed OOF scores (same 5% lower-tail level as (a)).
Usage: python analysis/maint_first_replacement.py results/ncmapss_v3 20   (window length W; H=20)"""
import glob, os, sys, numpy as np
D = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 20; PAT = sys.argv[3] if len(sys.argv) > 3 else '*.npz'; H = 20.0; RATIOS = [5, 10, 20, 50, 100]
METH = ['SRC_CAL', 'TGT_CAL', 'G_HEAD', 'G_FULL', 'ADAM-IS', 'RS', 'SSO-SI']
def units(eng):
    idx = np.flatnonzero(np.r_[True, eng[1:] != eng[:-1]]); return np.split(np.arange(len(eng)), idx[1:])
def policy(lo, y, U):
    out = []
    for u in U:
        hit = np.flatnonzero((lo[u] <= H) & (y[u] > 0))
        if len(hit): i = hit[0]; out.append((0, y[u][i], i + W))            # preventive: wasted life, used life
        else: out.append((1, 0.0, len(u) - 1 + W))                         # missed
    return np.array(out)
S = {}
for f in sorted(glob.glob(os.path.join(D, 'preds', PAT))):
    d = np.load(f); y = d['rtf_y']; eng = d['rtf_eng']; U = units(eng)
    for k in (0, 2, 3, 5, 10):
        for m in METH:
            key = f'k{k}_{m}'
            if f'rtf_{key}' not in d.files: continue
            S.setdefault((k, m, 'two-sided 90%'), []).append(policy(d[f'rtf_{key}'], y, U))
            mu = d[f'rtfmu_{key}'] if f'rtfmu_{key}' in d.files else (d[key][0] if len(d[key][0]) == len(y) else None)
            sd = d[f'rtfsd_{key}'] if f'rtfsd_{key}' in d.files else (d[f'sd_{key}'] if f'sd_{key}' in d.files and len(d[f'sd_{key}']) == len(y) else None)
            if mu is not None and sd is not None and f'oof_{key}' in d.files:
                sc = -d[f'oof_{key}']; q1 = np.quantile(sc, min(1, 0.95 * (1 + 1 / len(sc))))
                S.setdefault((k, m, 'one-sided 95%'), []).append(policy(mu - q1 * sd, y, U))
print(f'{D}: first-replacement policy, H={H:.0f}; units pooled over runs\n')
for k in (0, 2, 3, 5, 10):
    rows = [(m, b) for m in METH for b in ('two-sided 90%', 'one-sided 95%') if (k, m, b) in S]
    if not rows: continue
    print(f'===== k = {k} =====')
    print(f"{'method':9s} {'bound':14s} {'units':>5s} {'miss%':>6s} {'wasted':>7s} | cost rate x1000, c_f/c_p = " + ' '.join(f'{r:>6d}' for r in RATIOS))
    for m, b in rows:
        A = np.vstack(S[(k, m, b)]); miss = A[:, 0]; wasted = A[miss == 0, 1].mean(); life = A[:, 2].sum()
        cr = [1000 * (r * miss.sum() + (1 - miss).sum()) / life for r in RATIOS]
        print(f"{m:9s} {b:14s} {len(A):5d} {100*miss.mean():6.1f} {wasted:7.1f} | " + ' '.join(f'{c:6.2f}' for c in cr))
    print()
