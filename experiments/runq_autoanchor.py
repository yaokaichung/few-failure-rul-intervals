"""Revision (TR-2026-2045): anchoring ratio chosen automatically by inner leave-one-unit-out validation on the k labelled
units ('<M>-A' methods; candidates 0, 1, 2, 4, 8), scale fix on. Datasets and the settings that need different ratios:
  C-MAPSS single source (overfitting mode: target-only collapses), N-CMAPSS (anchoring harmful), batteries (helpful).
Writes results/auto_<dataset>. Safe to re-run: finished jobs are skipped.
Usage: python -B experiments/runq_autoanchor.py   (about 3-4 hours)"""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FD = ['FD001', 'FD002', 'FD003', 'FD004']
JOBS = [('cmapss1', os.path.join(HERE, 'cmapss_lstm', 'run_tl_lstm_v3.py'), t, s, dict(KS='5,10,20', ONE_SRC=a, TAG='LSTM_', BACKBONE='lstm'),
         f'run_{a}_LSTM_{t}_s{s}.json') for s in range(3) for a in FD for t in FD if a != t]
JOBS += [('ncmapss', os.path.join(HERE, 'ncmapss', 'run_tl_ncmapss_v4.py'), t, s, dict(KS='3,5', PICK='random'), f'run_{t}_s{s}.json')
         for s in range(5) for t in ['DS01-005', 'DS02-006', 'DS03-012', 'DS04', 'DS05', 'DS06', 'DS07', 'DS08a-009', 'DS08c-008']]
JOBS += [('battery', os.path.join(HERE, 'battery', 'run_tl_battery.py'), t, s, dict(KS='5,10', PICK='random'), f'run_{t}_s{s}.json')
         for s in range(5) for t in ['B1', 'B2', 'B3']]
LOG = os.path.join(ROOT, 'logs', 'autoanchor'); os.makedirs(LOG, exist_ok=True)
status = open(os.path.join(LOG, 'status.txt'), 'a')
for i, (d, script, t, s, extra, name) in enumerate(JOBS):
    OUT = os.path.join(ROOT, 'results', f'auto_{d}'); res = os.path.join(OUT, 'results', name)
    if os.path.exists(res): continue
    env = dict(os.environ, OUT_DIR=OUT, SCALEFIX='1', SURR='ridge', ONLY='G_HEAD,RS-A,SSO-SI-A', WCP='0', CVPLUS='0', **extra)
    for v in ('SA', 'SUFFIX', 'ANCHOR') + (() if 'ONE_SRC' in extra else ('ONE_SRC', 'TAG')): env.pop(v, None)
    t0 = time.time()
    with open(os.path.join(LOG, f'{d}_{name[:-5]}.log'), 'w') as lf:
        subprocess.run([sys.executable, '-B', script, t, str(s)], env=env, stdout=lf, stderr=subprocess.STDOUT)
    msg = f"{time.strftime('%m-%d %H:%M')}  [{i+1}/{len(JOBS)}] {d} {name[4:-5]}  {'OK' if os.path.exists(res) else 'FAIL (see log)'}  {time.time()-t0:.0f}s"
    print(msg, flush=True); status.write(msg + '\n'); status.flush()
print('ALL DONE'); status.write('ALL DONE\n')
