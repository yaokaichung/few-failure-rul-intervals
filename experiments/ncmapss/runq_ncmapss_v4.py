"""Revision step 4 (TR-2026-2045): coverage gap on N-CMAPSS.
  random : old random choice of the k labelled target units + weighted conformal (R3.5)
  early  : the k labelled units are the first k failures = shortest lives (R2.7) + weighted conformal
9 targets x 5 seeds x 2 protocols = 90 jobs, k = 3,5. Writes results/ncmapss_v4_<protocol>. Safe to re-run."""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
SUBS = ['DS01-005', 'DS02-006', 'DS03-012', 'DS04', 'DS05', 'DS06', 'DS07', 'DS08a-009', 'DS08c-008']
ONLY = 'TGT_CAL,G_HEAD,G_FULL,ADAM-IS,RS,SSO-SI'
LOG = os.path.join(ROOT, 'logs', 'ncmapss_v4'); os.makedirs(LOG, exist_ok=True)
status = open(os.path.join(LOG, 'status.txt'), 'a')
Q = [(p, t, s) for p in ('early', 'random') for s in range(5) for t in SUBS]
for i, (pick, t, s) in enumerate(Q):
    OUT = os.path.join(ROOT, 'results', f"ncmapss_v4{os.environ.get('SUFFIX', '')}_{pick}"); res = os.path.join(OUT, 'results', f'run_{t}_s{s}.json')
    if os.path.exists(res): continue
    env = dict(os.environ, OUT_DIR=OUT, SA='1', KS='3,5', SCALEFIX='1', SURR='ridge', ONLY=ONLY, PICK=pick, WCP='1')
    env.pop('ONE_SRC', None); env.pop('TAG', None)
    t0 = time.time()
    with open(os.path.join(LOG, f'{pick}_{t}_{s}.log'), 'w') as lf:
        subprocess.run([sys.executable, '-B', os.path.join(HERE, 'run_tl_ncmapss_v4.py'), t, str(s)], env=env, stdout=lf, stderr=subprocess.STDOUT)
    msg = f"{time.strftime('%m-%d %H:%M')}  [{i+1}/{len(Q)}] {pick} ->{t} seed{s}  {'OK' if os.path.exists(res) else 'FAIL (no result file)'}  {time.time()-t0:.0f}s"
    print(msg, flush=True); status.write(msg + '\n'); status.flush()
print('ALL DONE'); status.write('ALL DONE\n')
