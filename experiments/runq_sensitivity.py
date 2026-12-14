"""Revision (TR-2026-2045, R2.5): sensitivity to the source-anchoring ratio and to the search budget.
  anchoring ratio ANCHOR in {0 (target-only), 1, 2, 8}  (4 = main setting, already in results/ncmapss_v4u_random and
                  results/battery_random); applies to the gradient baselines' source replay as well (same data mix)
  search budget   BUDGET in {600, 5400} fitness evaluations at ANCHOR = 4 (1800 = main setting)
N-CMAPSS (9 targets x 5 seeds, k = 3, 5) and batteries (3 batches x 5 seeds, k = 5, 10); random choice of labelled units,
scale fix on. Writes results/sens_<dataset>_<config>. Safe to re-run: finished jobs are skipped.
Usage: python -B experiments/runq_sensitivity.py   (about 3 hours)"""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DS = {'ncmapss': (os.path.join(HERE, 'ncmapss', 'run_tl_ncmapss_v4.py'), '3,5',
                  ['DS01-005', 'DS02-006', 'DS03-012', 'DS04', 'DS05', 'DS06', 'DS07', 'DS08a-009', 'DS08c-008']),
      'battery': (os.path.join(HERE, 'battery', 'run_tl_battery.py'), '5,10', ['B1', 'B2', 'B3'])}
CFG = [(f'anchor{a}', dict(ANCHOR=str(a), BUDGET='1800'), 'G_HEAD,G_FULL,ADAM-IS,RS,PSO,SSO-SI') for a in (0, 1, 2, 8)] + \
      [(f'budget{b}', dict(ANCHOR='4', BUDGET=str(b)), 'RS,PSO,SSO-SI') for b in (600, 5400)]
LOG = os.path.join(ROOT, 'logs', 'sensitivity'); os.makedirs(LOG, exist_ok=True)
status = open(os.path.join(LOG, 'status.txt'), 'a')
Q = [(d, c, s, t) for d in DS for c in CFG for s in range(5) for t in DS[d][2]]
for i, (d, (cname, cenv, only), s, t) in enumerate(Q):
    script, ks, _ = DS[d]; OUT = os.path.join(ROOT, 'results', f'sens_{d}_{cname}')
    res = os.path.join(OUT, 'results', f'run_{t}_s{s}.json')
    if os.path.exists(res): continue
    env = dict(os.environ, OUT_DIR=OUT, SA='1', KS=ks, SCALEFIX='1', SURR='ridge', ONLY=only, PICK='random', WCP='0', **cenv)
    for v in ('ONE_SRC', 'TAG', 'SUFFIX'): env.pop(v, None)
    t0 = time.time()
    with open(os.path.join(LOG, f'{d}_{cname}_{t}_{s}.log'), 'w') as lf:
        subprocess.run([sys.executable, '-B', script, t, str(s)], env=env, stdout=lf, stderr=subprocess.STDOUT)
    msg = f"{time.strftime('%m-%d %H:%M')}  [{i+1}/{len(Q)}] {d} {cname} ->{t} seed{s}  {'OK' if os.path.exists(res) else 'FAIL (see log)'}  {time.time()-t0:.0f}s"
    print(msg, flush=True); status.write(msg + '\n'); status.flush()
print('ALL DONE'); status.write('ALL DONE\n')
