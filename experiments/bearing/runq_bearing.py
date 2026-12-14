"""Bearing fleet transfer (R3.6): targets XJTU-C1..C3, PHM-C1, PHM-C2 (PHM-C3 has only 3 bearings: source only),
5 seeds, k = 0, 2, three configurations:
  random       : random labelled bearings, scale fix on
  early        : the 2 shortest-lived bearings are labelled (R2.7), scale fix on
  random_nofix : as random but SCALEFIX=0 (do the scale-driven collapses also occur on real data?)
Writes results/bearing_<config>. Safe to re-run: finished jobs are skipped."""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
TG = ['XJTU-C1', 'XJTU-C2', 'XJTU-C3', 'PHM-C1', 'PHM-C2']
ONLY = 'TGT_CAL,G_HEAD,G_FULL,ADAM-IS,ADAM-IS-1,RS,GA,PSO,CMA-ES,SSO,SSO-SI,SSO-SI-1'
CFG = {'random': dict(PICK='random', SCALEFIX='1'), 'early': dict(PICK='early', SCALEFIX='1'),
       'random_nofix': dict(PICK='random', SCALEFIX='0')}
LOG = os.path.join(ROOT, 'logs', 'bearing'); os.makedirs(LOG, exist_ok=True)
status = open(os.path.join(LOG, 'status.txt'), 'a')
Q = [(c, t, s) for c in CFG for s in range(5) for t in TG]
for i, (c, t, s) in enumerate(Q):
    OUT = os.path.join(ROOT, 'results', f'bearing_{c}'); res = os.path.join(OUT, 'results', f'run_{t}_s{s}.json')
    if os.path.exists(res): continue
    env = dict(os.environ, OUT_DIR=OUT, SA='1', KS='0,2', SURR='ridge', ONLY=ONLY, WCP='1', **CFG[c])
    for v in ('ONE_SRC', 'TAG', 'SUFFIX'): env.pop(v, None)
    t0 = time.time()
    with open(os.path.join(LOG, f'{c}_{t}_{s}.log'), 'w') as lf:
        subprocess.run([sys.executable, '-B', os.path.join(HERE, 'run_tl_bearing.py'), t, str(s)], env=env, stdout=lf, stderr=subprocess.STDOUT)
    msg = f"{time.strftime('%m-%d %H:%M')}  [{i+1}/{len(Q)}] {c} ->{t} seed{s}  {'OK' if os.path.exists(res) else 'FAIL (see log)'}  {time.time()-t0:.0f}s"
    print(msg, flush=True); status.write(msg + '\n'); status.flush()
print('ALL DONE'); status.write('ALL DONE\n')
