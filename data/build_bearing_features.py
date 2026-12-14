"""Bearing fleets for the fleet-transfer revision (TR-2026-2045, R3.6).
Fleets = operating conditions on two different test rigs (different machines, loads, speeds and sampling layouts):
  XJTU-C1 (35 Hz, 12 kN), XJTU-C2 (37.5 Hz, 11 kN), XJTU-C3 (40 Hz, 10 kN)       5 run-to-failure bearings each
  PHM-C1 (1800 rpm, 4 kN), PHM-C2 (1650 rpm, 4.2 kN), PHM-C3 (1500 rpm, 5 kN)     7 / 7 / 3 bearings (FEMTO Full_Test_Set)
Time step = 1 minute (XJTU: one 1.28 s record per minute; PHM: six 0.1 s records per minute, features averaged).
Per record and channel (horizontal, vertical), 19 features: RMS, std, peak, peak-to-peak, kurtosis, skewness, crest,
impulse, shape and clearance factors, spectral centroid and the energy fractions of 8 bands (0-0.5-1-2-3-4-6-8-12.8 kHz).
All features except skewness are log-transformed, and each bearing's own median over its first 10 minutes is subtracted
(label-free healthy baseline). RUL = minutes to the last record. Output: data/processed/bearing/<FLEET>.csv
Usage: python data/build_bearing_features.py   (about 10-20 min, uses all CPU cores)"""
import os, sys, glob, numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XJ = os.path.join(ROOT, 'data', 'raw_data', 'XJTU_SY', 'Test_set')
PH = os.path.join(ROOT, 'data', 'raw_data', 'PHM2012', 'raw_PHM2012_Data', 'Full_Test_Set')
OUT = os.path.join(ROOT, 'data', 'processed', 'bearing'); FS = 25600.0; BASE = 10
EDGES = [0, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12800]
NAMES = ['rms', 'std', 'peak', 'p2p', 'kurt', 'skew', 'crest', 'impulse', 'shape', 'clear', 'centroid'] + [f'band{i}' for i in range(8)]
COLS = [f'{c}_{n}' for c in ('h', 'v') for n in NAMES]

def feats(x):
    x = x - x.mean(); a = np.abs(x) + 1e-12; rms = np.sqrt(np.mean(x ** 2)) + 1e-12; sd = x.std() + 1e-12
    pk = a.max(); kurt = np.mean(x ** 4) / sd ** 4; skew = np.mean(x ** 3) / sd ** 3
    P = np.abs(np.fft.rfft(x)) ** 2; f = np.fft.rfftfreq(len(x), 1 / FS); tot = P.sum() + 1e-12
    bands = [P[(f >= lo) & (f < hi)].sum() / tot + 1e-9 for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    return [rms, sd, pk, x.max() - x.min(), kurt, skew, pk / rms, pk / a.mean(), rms / a.mean(),
            pk / np.mean(np.sqrt(a)) ** 2, (f * P).sum() / tot] + bands

def read_xjtu(fp):
    return pd.read_csv(fp).values[:, :2].astype(float)

def read_phm(fp):
    try: arr = np.loadtxt(fp, delimiter=',')
    except ValueError: arr = np.loadtxt(fp, delimiter=';')
    return arr[:, 4:6].astype(float)

def bearing(job):
    fleet, unit, files, reader, per_min = job
    F = np.array([feats(s[:, 0]) + feats(s[:, 1]) for s in map(reader, files)])
    if per_min > 1:                                                            # PHM: 6 records (10 s apart) per minute
        n = len(F) // per_min; F = F[len(F) - n * per_min:].reshape(n, per_min, -1).mean(1)   # keep the end (failure) aligned
    d = pd.DataFrame(F, columns=COLS)
    for c in COLS:
        if not c.endswith('_skew'): d[c] = np.log(d[c])
        d[c] -= d[c].iloc[:BASE].median()                                     # healthy baseline of this bearing
    d.insert(0, 'RUL', np.arange(len(d) - 1, -1, -1, dtype=float)); d.insert(0, 'cycle', np.arange(len(d)))
    d.insert(0, 'unit', unit); d.insert(0, 'fleet', fleet)
    print(f'{fleet} unit {unit}: {len(files)} records -> {len(d)} minutes', flush=True); return d

def jobs():
    J = []
    for c in (1, 2, 3):
        for b in sorted(glob.glob(f'{XJ}/Condition{c}/Bearing{c}_*')):
            fs = sorted(glob.glob(f'{b}/*.csv'), key=lambda p: int(os.path.basename(p)[:-4]))
            J.append((f'XJTU-C{c}', int(b.split('_')[-1]), fs, read_xjtu, 1))
        for b in sorted(glob.glob(f'{PH}/Bearing{c}_*')):
            fs = sorted(glob.glob(f'{b}/acc_*.csv'))
            J.append((f'PHM-C{c}', int(b.split('_')[-1]), fs, read_phm, 6))
    return J

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); J = jobs()
    if len(sys.argv) > 1: J = [j for j in J if j[0] == sys.argv[1]][:1]          # quick test: one bearing of one fleet
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as p: D = p.map(bearing, J)
    D = pd.concat(D)
    for fl, g in D.groupby('fleet'):
        g.to_csv(f'{OUT}/{fl}.csv' if len(sys.argv) == 1 else f'{OUT}/_test_{fl}.csv', index=False)
        print(fl, g.unit.nunique(), 'units', len(g), 'minutes, life (min):', g.groupby('unit').cycle.max().add(1).tolist())
