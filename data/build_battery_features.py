"""Battery fleets for the fleet-transfer revision (TR-2026-2045, R3.6): Severson et al., Nature Energy 4 (2019) 383-391,
124 A123 APR18650M1A LFP/graphite cells, three batches with different fast-charging protocol sets = three fleets:
  B1 = 2017-05-12, B2 = 2017-06-30, B3 = 2018-04-12.
Input: data/raw_data/Severson/<date>_batchdata_updated_struct_errorcorrect.mat (MATLAB v7.3 -> h5py).
Cleaning (data notes + the authors' loading code, github.com/rdbraatz/...): barcode/channel ids are MATLAB string
objects that h5py cannot decode, so the five B1 cells resumed in B2 are stitched by index, b1c0,1,2,3,4 <- b2c7,8,9,15,16
(verified: same policies, and discharge capacity continues across the gap); cells that never reach 0.88 Ah (80 % of
nominal) are dropped, and so are the B3 cells removed as noisy by the authors (b3c2, 37, 42, 43). Life = the authors' official cycle_life (cycling stopped at 0.88 Ah, so the last capacities sit at 0.880-0.883 and a
strict '< 0.88' test fails); for stitched cells life = B1 cycle_life + length of the B2 segment; cells without a
finite cycle_life are dropped.
Per cycle: QD, QC, IR, Tavg, Tmax, Tmin, chargetime from the summary, plus dQ(V) features relative to cycle 10
(Severson's key feature): log variance, mean and min of Qdlin(cycle) - Qdlin(10). Rows are kept every STRIDE cycles.
Output: data/processed/battery/<FLEET>.csv with columns fleet, unit, cycle, RUL, features.
Usage: python data/build_battery_features.py [--inspect]"""
import os, sys, glob, numpy as np, pandas as pd, h5py
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw_data', 'Severson'); OUT = os.path.join(ROOT, 'data', 'processed', 'battery')
FILES = {'B1': '2017-05-12', 'B2': '2017-06-30', 'B3': '2018-04-12'}; STRIDE = 5; EOL = 0.88; REF = 10
DROP = {'B3': {2, 37, 42, 43}}                                                 # cell indices removed by the authors
STITCH = {0: 7, 1: 8, 2: 9, 3: 15, 4: 16}                                      # b1 index <- b2 index
SUMMARY = ['QDischarge', 'QCharge', 'IR', 'Tavg', 'Tmax', 'Tmin', 'chargetime']

def s(f, ref): return f[ref][()]
def text(f, ref):
    a = np.asarray(s(f, ref)).ravel(); return ''.join(chr(int(c)) for c in a if c)

def read_batch(fleet, inspect=False):
    fn = glob.glob(os.path.join(RAW, FILES[fleet] + '*.mat')); assert fn, f'missing {FILES[fleet]} .mat in {RAW}'
    f = h5py.File(fn[0], 'r'); b = f['batch']
    if inspect: print(fleet, 'fields:', list(b.keys()), 'cells:', b['summary'].shape[0])
    cells = []
    for i in range(3 if inspect else b['summary'].shape[0]):                # --inspect: first 3 cells only
        sm = f[b['summary'][i, 0]]; cy = f[b['cycles'][i, 0]]
        d = {k: np.asarray(sm[k][()]).ravel() for k in SUMMARY + ['cycle'] if k in sm}
        n = len(d['QDischarge']); Q = np.full((n, 1000), np.nan)
        for j in range(min(n, cy['Qdlin'].shape[0])):
            q = np.asarray(f[cy['Qdlin'][j, 0]][()]).ravel()
            if q.size == 1000: Q[j] = q
        cells.append(dict(fleet=fleet, idx=i, policy=text(f, b['policy_readable'][i, 0]), life=float(np.asarray(s(f, b['cycle_life'][i, 0])).ravel()[0]),
                          S=d, Q=Q))
        if inspect and i < 3: print('  cell', i, cells[-1]['policy'], 'life', cells[-1]['life'], 'cycles', n)
    return cells

def features(c):
    S, Q = c['S'], c['Q']; n = len(S['QDischarge']); ref = Q[min(REF, n - 1)]
    dQ = Q - ref[None]
    F = pd.DataFrame({k: S[k][:n] for k in SUMMARY if k in S})
    F['dQ_logvar'] = np.log10(np.nanvar(dQ, 1) + 1e-12); F['dQ_mean'] = np.nanmean(dQ, 1); F['dQ_min'] = np.nanmin(dQ, 1)
    F['QD_drop'] = F['QDischarge'] - F['QDischarge'].iloc[min(REF, n - 1)]
    return F

if __name__ == '__main__':
    inspect = '--inspect' in sys.argv; os.makedirs(OUT, exist_ok=True)
    B = {k: read_batch(k, inspect) for k in FILES}
    if inspect: sys.exit()
    for i1, i2 in STITCH.items():                                             # stitch the five resumed B1 cells
        c, o = B['B1'][i1], B['B2'][i2]
        c['S'] = {k: np.r_[c['S'][k], o['S'][k]] for k in c['S'] if k in o['S']}; c['Q'] = np.vstack([c['Q'], o['Q']])
        c['life'] = c['life'] + len(o['S']['QDischarge'])
        print(f'stitched b1c{i1} <- b2c{i2}', c['policy'])
    B['B2'] = [c for c in B['B2'] if c['idx'] not in STITCH.values()]
    for fl, cells in B.items():
        rows, kept = [], []
        for c in cells:
            u = c['idx']; QD = c['S']['QDischarge']; n = len(QD)
            if u in DROP.get(fl, set()) or not np.isfinite(c['life']):
                print(f'{fl} drop cell {u} ({"noisy (authors)" if u in DROP.get(fl, set()) else "no official cycle life"})'); continue
            L = int(min(c['life'], n)) - 1                                    # 0-based index of the end-of-life cycle
            if QD[L] > EOL + 0.01:                                            # cycling stopped early (cycle_life filled anyway)
                print(f'{fl} drop cell {u} (stopped at {QD[L]:.3f} Ah, never reached 0.88 Ah)'); continue
            F = features(c).iloc[:L + 1].copy()
            F.insert(0, 'RUL', (L - np.arange(len(F))).astype(float)); F.insert(0, 'cycle', np.arange(len(F)))
            F.insert(0, 'unit', u); F.insert(0, 'fleet', fl); F['policy'] = c['policy']
            rows.append(F.iloc[REF + STRIDE::STRIDE]); kept.append(L)              # skip the reference cycle itself (dQ = 0)
        D = pd.concat(rows); D.to_csv(f'{OUT}/{fl}.csv', index=False)
        print(fl, len(kept), 'cells, life (cycles) min/median/max:', min(kept) + 1, int(np.median(kept)) + 1, max(kept) + 1)
        print('   QD at end of life (min/median/max): %.3f %.3f %.3f' % tuple(np.percentile(D.groupby('unit').QDischarge.last(), [0, 50, 100])))
