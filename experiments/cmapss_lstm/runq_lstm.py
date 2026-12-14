"""Runs all 56 C-MAPSS experiments with the LSTM backbone (skips finished ones; safe to restart)."""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'results', 'cmapss_lstm'); LOG = os.path.join(ROOT, 'logs', 'cmapss_lstm')
os.makedirs(os.path.join(OUT, 'results'), exist_ok=True); os.makedirs(LOG, exist_ok=True)
Q = [('', t, s) for s in range(5) for t in ['FD001', 'FD002', 'FD003', 'FD004']]
Q += [(a, t, s) for s in range(3) for a in ['FD001', 'FD002', 'FD003', 'FD004'] for t in ['FD001', 'FD002', 'FD003', 'FD004'] if a != t]
status = open(os.path.join(LOG, 'status.txt'), 'a')
for i, (one, t, s) in enumerate(Q):
    tag = f'{one}_' if one else ''
    if os.path.exists(os.path.join(OUT, 'results', f'run_{tag}{t}_s{s}.json')): continue
    env = dict(os.environ, OUT_DIR=OUT)
    if one: env['ONE_SRC'] = one; env['KS'] = '0,5,10,20'
    t0 = time.time()
    with open(os.path.join(LOG, f'{tag}{t}_{s}.log'), 'w') as lf:
        r = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'run_tl_lstm.py'), t, str(s)], env=env, stdout=lf, stderr=subprocess.STDOUT)
    msg = f"{time.strftime('%m-%d %H:%M')}  [{i+1}/{len(Q)}] {tag}{t} seed{s}  {'OK' if os.path.exists(os.path.join(OUT, 'results', f'run_{tag}{t}_s{s}.json')) else 'FAIL (no result file)'}  {time.time()-t0:.0f}s"
    print(msg, flush=True); status.write(msg + '\n'); status.flush()
done = len([f for f in os.listdir(os.path.join(OUT, 'results')) if f.endswith('.json')])
status.write(f'ALL DONE: {done}/{len(Q)} result files\n'); print('ALL DONE', done, '/', len(Q))
