"""Revision (TR-2026-2045): standard CV+ (Barber et al. 2021) vs the refit variant used in the paper, with and without the
sigma-scale fix. CV+ uses each fold model for the test windows, so its scores and predictions share one sigma scale; the
refit variant applies pooled fold scores to a separately refitted model, which is where the scale problem arises.
Main setting (source-anchored fitness, ANCHOR = 4, random labelled units). N-CMAPSS (k = 3, 5), batteries (k = 5, 10),
bearings (k = 2); configs fix / nofix. Writes results/cvp_<dataset>_<config>. Safe to re-run.
Usage: python -B experiments/runq_cvplus.py   (about 2 hours)"""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DS = {'ncmapss': (os.path.join(HERE, 'ncmapss', 'run_tl_ncmapss_v4.py'), '3,5',
                  ['DS01-005', 'DS02-006', 'DS03-012', 'DS04', 'DS05', 'DS06', 'DS07', 'DS08a-009', 'DS08c-008']),
      'battery': (os.path.join(HERE, 'battery', 'run_tl_battery.py'), '5,10', ['B1', 'B2', 'B3']),
      'bearing': (os.path.join(HERE, 'bearing', 'run_tl_bearing.py'), '2', ['XJTU-C1', 'XJTU-C2', 'XJTU-C3', 'PHM-C1', 'PHM-C2'])}
ONLY = 'TGT_CAL,G_HEAD,ADAM-IS,RS,PSO,CMA-ES,SSO,SSO-SI'
LOG = os.path.join(ROOT, 'logs', 'cvplus'); os.makedirs(LOG, exist_ok=True)
status = open(os.path.join(LOG, 'status.txt'), 'a')
Q = [(d, fx, s, t) for d in DS for fx in ('fix', 'nofix') for s in range(5) for t in DS[d][2]]
for i, (d, fx, s, t) in enumerate(Q):
    script, ks, _ = DS[d]; OUT = os.path.join(ROOT, 'results', f'cvp_{d}_{fx}'); res = os.path.join(OUT, 'results', f'run_{t}_s{s}.json')
    if os.path.exists(res): continue
    env = dict(os.environ, OUT_DIR=OUT, SA='1', ANCHOR='4', BUDGET='1800', KS=ks, SCALEFIX='1' if fx == 'fix' else '0',
               SURR='ridge', ONLY=ONLY, PICK='random', WCP='0', CVPLUS='1')
    for v in ('ONE_SRC', 'TAG', 'SUFFIX'): env.pop(v, None)
    t0 = time.time()
    with open(os.path.join(LOG, f'{d}_{fx}_{t}_{s}.log'), 'w') as lf:
        subprocess.run([sys.executable, '-B', script, t, str(s)], env=env, stdout=lf, stderr=subprocess.STDOUT)
    msg = f"{time.strftime('%m-%d %H:%M')}  [{i+1}/{len(Q)}] {d} {fx} ->{t} seed{s}  {'OK' if os.path.exists(res) else 'FAIL (see log)'}  {time.time()-t0:.0f}s"
    print(msg, flush=True); status.write(msg + '\n'); status.flush()
print('ALL DONE'); status.write('ALL DONE\n')
