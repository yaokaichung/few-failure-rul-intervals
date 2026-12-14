"""Revision step 1 (TR-2026-2045): N-CMAPSS, 9 targets x 5 seeds, k = 0,3,5, with the sigma-scale fix (SCALEFIX=1),
ridge surrogate (SURR=ridge), and the new ADAM-IS / single-head ('-1') variants. Source-anchored fitness (SA=1).
Writes to results/ncmapss_v3 (old results untouched). Safe to re-run: finished jobs are skipped."""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'results', 'ncmapss_v3'); LOG = os.path.join(ROOT, 'logs', 'ncmapss_v3')
os.makedirs(LOG, exist_ok=True)
SUBS = ['DS01-005', 'DS02-006', 'DS03-012', 'DS04', 'DS05', 'DS06', 'DS07', 'DS08a-009', 'DS08c-008']
ONLY = 'TGT_CAL,G_HEAD,G_FULL,ADAM-IS,ADAM-IS-1,RS,RS-1,SSO,PSO,CMA-ES,SSO-SI,SSO-SI-1'
Q = [(t, s) for s in range(5) for t in SUBS]
status = open(os.path.join(LOG, 'status.txt'), 'a')
for i, (t, s) in enumerate(Q):
    res = os.path.join(OUT, 'results', f'run_{t}_s{s}.json')
    if os.path.exists(res): continue
    env = dict(os.environ, OUT_DIR=OUT, SA='1', KS='0,3,5', SCALEFIX='1', SURR='ridge', ONLY=ONLY)
    env.pop('ONE_SRC', None); env.pop('TAG', None)
    t0 = time.time()
    with open(os.path.join(LOG, f'{t}_{s}.log'), 'w') as lf:
        subprocess.run([sys.executable, '-B', os.path.join(HERE, 'run_tl_ncmapss_v3.py'), t, str(s)], env=env, stdout=lf, stderr=subprocess.STDOUT)
    msg = f"{time.strftime('%m-%d %H:%M')}  [{i+1}/{len(Q)}] ->{t} seed{s}  {'OK' if os.path.exists(res) else 'FAIL (no result file)'}  {time.time()-t0:.0f}s"
    print(msg, flush=True); status.write(msg + '\n'); status.flush()
print('ALL DONE'); status.write('ALL DONE\n')
