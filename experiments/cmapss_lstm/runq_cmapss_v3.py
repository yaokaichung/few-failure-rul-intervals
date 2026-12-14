"""Revision step 2 (TR-2026-2045): C-MAPSS with the sigma-scale fix (SCALEFIX=1), ridge surrogate, ADAM-IS and '-1' variants.
All black-box methods use the source-anchored fitness (SA=1). Order = most important first:
  A) WKN-BiGRU-MSA, multi-source, 4 targets x 5 seeds, k=5,10,20   (the setting of the former 10% claim)
  B) LSTM, multi-source, 4 targets x 5 seeds, k=3,5,10,20
  C) LSTM, single source, 12 pairs x 3 seeds, k=5,10,20
Writes to results/cmapss_v3 (old results untouched). Safe to re-run: finished jobs are skipped.
Optional: PART=A (or AB) to run only some parts."""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'results', 'cmapss_v3'); LOG = os.path.join(ROOT, 'logs', 'cmapss_v3')
os.makedirs(LOG, exist_ok=True)
FD = ['FD001', 'FD002', 'FD003', 'FD004']
ONLY = 'TGT_CAL,G_HEAD,G_FULL,ADAM-IS,ADAM-IS-1,RS,RS-1,GA,PSO,CMA-ES,SSO,SSO-SI,SSO-SI-1'
JOBS  = [('A', 'wkn', '', 'WKN_', '5,10,20', t, s) for s in range(5) for t in FD]
JOBS += [('B', 'lstm', '', 'LSTM_', '3,5,10,20', t, s) for s in range(5) for t in FD]
JOBS += [('C', 'lstm', a, 'LSTM_', '5,10,20', t, s) for s in range(3) for a in FD for t in FD if a != t]
PART = os.environ.get('PART', 'ABC')
status = open(os.path.join(LOG, 'status.txt'), 'a')
for i, (part, bb, one, tag, ks, t, s) in enumerate(JOBS):
    if part not in PART: continue
    name = f"run_{(one + '_') if one else ''}{tag}{t}_s{s}.json"; res = os.path.join(OUT, 'results', name)
    if os.path.exists(res): continue
    env = dict(os.environ, OUT_DIR=OUT, BACKBONE=bb, SA='1', KS=ks, TAG=tag, ONLY=ONLY, SCALEFIX='1', SURR='ridge')
    if one: env['ONE_SRC'] = one
    else: env.pop('ONE_SRC', None)
    t0 = time.time()
    with open(os.path.join(LOG, name.replace('.json', '.log')), 'w') as lf:
        subprocess.run([sys.executable, '-B', os.path.join(HERE, 'run_tl_lstm_v3.py'), t, str(s)], env=env, stdout=lf, stderr=subprocess.STDOUT)
    msg = f"{time.strftime('%m-%d %H:%M')}  [{i+1}/{len(JOBS)}] {part} {bb} {one or 'multi'}->{t} seed{s}  {'OK' if os.path.exists(res) else 'FAIL (no result file)'}  {time.time()-t0:.0f}s"
    print(msg, flush=True); status.write(msg + '\n'); status.flush()
print('ALL DONE'); status.write('ALL DONE\n')
