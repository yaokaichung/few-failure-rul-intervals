"""N-CMAPSS -> per-flight-cycle table (mean of W and X_s over the flight; RUL, Fc, hs at the cycle).
Reads each .h5 in chunks (low RAM). Output: data/processed/ncmapss/<DS>.csv. Skips files already done."""
import h5py, numpy as np, pandas as pd, os, sys, glob, time
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = glob.glob(os.path.join(HERE, 'raw_data', 'N-CMAPSS', '**', '*.h5'), recursive=True)
OUT = os.path.join(HERE, 'processed', 'ncmapss'); os.makedirs(OUT, exist_ok=True)
CH = 400_000
for fn in sorted(SRC):
    ds = os.path.basename(fn).replace('N-CMAPSS_', '').replace('.h5', ''); out = os.path.join(OUT, ds + '.csv')
    if os.path.exists(out): continue
    t0 = time.time()
    try: f = h5py.File(fn, 'r')
    except OSError as e: print(ds, 'SKIPPED - file damaged, re-extract it:', e, flush=True); continue
    wv = [x.decode() for x in f['W_var'][:]]; xv = [x.decode() for x in f['X_s_var'][:]]
    parts = []
    for split in ('dev', 'test'):
        n = min(f[f"A_{split}"].shape[0], int(os.environ.get("LIMIT", 10**12))); acc = {}
        for a in range(0, n, CH):
            A = f[f'A_{split}'][a:a + CH]; V = np.hstack([f[f'W_{split}'][a:a + CH], f[f'X_s_{split}'][a:a + CH], A[:, 3:4], f[f'Y_{split}'][a:a + CH].astype(float)])
            key = A[:, 0].astype(np.int64) * 100000 + A[:, 1].astype(np.int64)
            u, inv = np.unique(key, return_inverse=True); S = np.zeros((len(u), V.shape[1])); np.add.at(S, inv, V); c = np.bincount(inv)
            fc = np.zeros(len(u)); fc[inv] = A[:, 2]
            for j, k in enumerate(u):
                if k in acc: acc[k][0] += S[j]; acc[k][1] += c[j]
                else: acc[k] = [S[j], c[j], fc[j]]
        keys = sorted(acc); M = np.array([acc[k][0] / acc[k][1] for k in keys])
        df = pd.DataFrame(M, columns=wv + xv + ['hs', 'RUL'])
        df.insert(0, 'n_samples', [acc[k][1] for k in keys]); df.insert(0, 'Fc', [acc[k][2] for k in keys])
        df.insert(0, 'cycle', [k % 100000 for k in keys]); df.insert(0, 'unit', [k // 100000 for k in keys]); df.insert(0, 'split', split)
        df['RUL'] = df['RUL'].round().astype(int); parts.append(df)
    pd.concat(parts).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(ds, 'rows', sum(len(p) for p in parts), f'{time.time() - t0:.0f}s', flush=True)
print('ALL DONE')
