"""Revision (TR-2026-2045, R1.3 / R3.4): re-run the setting in which the submitted paper reported collapses of the
black-box head searches: C-MAPSS SINGLE source, TARGET-ONLY fitness (SA unset), LSTM backbone, 12 source->target pairs x
3 seeds, k = 5, 10, 20 -- once WITHOUT the sigma-scale fix (SCALEFIX=0, reproduces the old behaviour) and once WITH it
(SCALEFIX=1). Same seeds, same data, only the scale identification differs.
Writes results/cmapss_to_{nofix,fix}. Safe to re-run: finished jobs are skipped.
Usage: python -B experiments/cmapss_lstm/runq_cmapss_targetonly.py   (about 3-4 hours)"""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
FD = ['FD001', 'FD002', 'FD003', 'FD004']
ONLY = 'G_HEAD,RS,GA,PSO,CMA-ES,SSO,SSO-SI'
LOG = os.path.join(ROOT, 'logs', 'cmapss_targetonly'); os.makedirs(LOG, exist_ok=True)
status = open(os.path.join(LOG, 'status.txt'), 'a')
Q = [(fix, a, t, s) for fix in ('nofix', 'fix') for s in range(3) for a in FD for t in FD if a != t]
for i, (fix, a, t, s) in enumerate(Q):
    OUT = os.path.join(ROOT, 'results', f'cmapss_to_{fix}'); name = f'run_{a}_LSTM_{t}_s{s}.json'; res = os.path.join(OUT, 'results', name)
    if os.path.exists(res): continue
    env = dict(os.environ, OUT_DIR=OUT, BACKBONE='lstm', KS='5,10,20', TAG='LSTM_', ONLY=ONLY, ONE_SRC=a,
               SCALEFIX='1' if fix == 'fix' else '0', SURR='ridge')
    env.pop('SA', None)                                                       # target-only fitness
    t0 = time.time()
    with open(os.path.join(LOG, f'{fix}_{a}_{t}_{s}.log'), 'w') as lf:
        subprocess.run([sys.executable, '-B', os.path.join(HERE, 'run_tl_lstm_v3.py'), t, str(s)], env=env, stdout=lf, stderr=subprocess.STDOUT)
    msg = f"{time.strftime('%m-%d %H:%M')}  [{i+1}/{len(Q)}] {fix} {a}->{t} seed{s}  {'OK' if os.path.exists(res) else 'FAIL (see log)'}  {time.time()-t0:.0f}s"
    print(msg, flush=True); status.write(msg + '\n'); status.flush()
print('ALL DONE'); status.write('ALL DONE\n')
