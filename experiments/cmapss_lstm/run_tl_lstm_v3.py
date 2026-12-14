"""
SSO-Transfer-SI v2 — final experiment pipeline (C-MAPSS, leave-one-subset-out transfer under a label budget).

Protocol (one run = one target subset × one seed):
  * Sources = the other three subsets. A common-init CNN is trained on pooled source data, then fine-tuned per
    source (3 models). Uniform weight-space average = "soup" (valid because of the shared init).
  * Normalisation: per-operating-condition z-score, fitted on each domain's TRAIN sensor data only (no labels,
    no test data). Inputs = 14 sensors over a 30-cycle window. No time/cycle feature is given to any model.
  * Target: k labelled run-to-failure engines drawn from the target TRAIN set (k ∈ {0,3,5,10,20}).
    Evaluation on the official target TEST set (RUL_FDxxx), all windows + last window per engine.
  * Calibration: k=0 -> split conformal on held-out SOURCE engines (what you can do without target failures).
                 k>0 -> CV+ over the k target engines (unit folds), normalised score |y-mu|/sigma.
  * Methods (k>0): TGT_CAL (no adaptation, calibration only), G_FULL / G_HEAD (white-box gradient fine-tuning),
    black-box head search with equal budget: RS, GA, PSO, CMA-ES, SSO, SSO-SI, SSO-SI-REG (prior-regularised,
    lambda chosen by inner leave-one-unit-out CV on the fold-training engines).
  * Outputs: results/run_<TGT>_s<SEED>.json (metrics) and preds/<TGT>_s<SEED>.npz (mu, lo, hi per method & k).

Usage: python run_tl.py FD004 0
"""
# ---- v3 (revision 2026-12, TR-2026-2045 R&R) ----------------------------------------------------------------------
# SCALEFIX=1 (default): the IS fitness is invariant to a common rescaling of sigma (R2.3), so a searched head has an
#   unidentified sigma scale. Every archived head is re-scaled (log-variance bias) so that its own (1-alpha) quantile of
#   |y-mu|/sigma on the fitness data equals Z90=1.645. The fitness value is unchanged; fold models, the refit model and
#   the members of the posterior mixture then share one scale, so pooled CV+ scores are comparable.
# SURR=ridge (default): surrogate direction of SSO-SI = explicit ridge solution A^T (A A^T + lam I)^-1 b,
#   lam = RIDGE_REL * tr(A A^T)/m (R3.1). SURR=lstsq restores the original call.
# New methods: ADAM-IS (Adam on the same IS fitness, same data; R2.4/R3.3), '<M>-1' = single best head (no top-10
#   mixture; R2.5 ensemble factor). Extra outputs: q, signed out-of-fold scores (for one-sided bounds, R2.8).
# ------------------------------------------------------------------------------------------------------------------
import sys, os, json, copy, time, numpy as np, pandas as pd, torch, torch.nn as nn, cma
from sklearn.cluster import KMeans

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # SSO_Transfer_SI/
DATA = os.environ.get('CMAPSS_DIR', os.path.join(ROOT, 'data', 'raw_data', 'CMAPSS'))
OUT = os.environ.get('OUT_DIR', os.path.join(ROOT, 'results', 'cmapss_lstm'))
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TGT, SEED = sys.argv[1], int(sys.argv[2])
KS = [int(x) for x in os.environ.get('KS', '0,3,5,10,20').split(',')]; ALPHA = 0.1; BUDGET = 1800; P = 30; W = 30; CAP = 125.0
COLS = ['id', 'cycle', 's1', 's2', 's3'] + [f'x{i}' for i in range(1, 22)]
SENS = [f'x{i}' for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
SUBS = ['FD001', 'FD002', 'FD003', 'FD004']; SRC = [s for s in SUBS if s != TGT]
if os.environ.get('ONE_SRC'): SRC = [os.environ['ONE_SRC']]
torch.set_num_threads(2); torch.manual_seed(SEED); rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- data
def read(n): return pd.read_csv(f'{DATA}/{n}', sep=r'\s+', header=None, names=COLS)

class Normaliser:
    """Per-operating-condition z-score fitted on one domain's TRAIN sensors only."""
    def __init__(self, df):
        S = df[['s1', 's2', 's3']].round(1).values
        self.km = KMeans(6 if df['s1'].std() > 1.0 else 1, n_init=10, random_state=0).fit(S)
        c = self.km.predict(S); X = df[SENS].values.astype(float)
        self.st = {k: (X[c == k].mean(0), X[c == k].std(0) + 1e-6) for k in np.unique(c)}
    def __call__(self, df):
        df = df.copy(); c = self.km.predict(df[['s1', 's2', 's3']].round(1).values); X = df[SENS].values.astype(float)
        for k, (m, s) in self.st.items(): X[c == k] = (X[c == k] - m) / s
        df[SENS] = X; return df

def windows(df, rul_end=None):
    Xs, ys, eng = [], [], []
    for i, g in df.groupby('id'):
        X = g.sort_values('cycle')[SENS].values.astype(np.float32); T = len(X)
        r = np.arange(T - 1, -1, -1, dtype=float) + (0 if rul_end is None else rul_end[int(i) - 1])
        if T < W: X = np.vstack([np.repeat(X[:1], W - T, 0), X]); r = np.r_[np.full(W - T, r[0]), r]
        r = np.minimum(r, CAP)
        for s in range(0, len(X) - W + 1): Xs.append(X[s:s + W]); ys.append(r[s + W - 1]); eng.append(int(i))
    return np.array(Xs), np.array(ys), np.array(eng)

def load(sub):
    tr, te = read(f'train_{sub}.txt'), read(f'test_{sub}.txt'); nm = Normaliser(tr)   # fitted on TRAIN only
    Xtr, ytr, etr = windows(nm(tr)); Xte, yte, ete = windows(nm(te), np.loadtxt(f'{DATA}/RUL_{sub}.txt'))
    return (Xtr, ytr, etr), (Xte, yte, ete)

# ---------------------------------------------------------------- model
class LSTMNet(nn.Module):
    """2-layer LSTM (64 units) -> dense 32 -> Gaussian head (mu, log sigma^2)."""
    def __init__(s):
        super().__init__(); s.r = nn.LSTM(14, 64, 2, batch_first=True, dropout=0.2)
        s.f = nn.Sequential(nn.Linear(64, 32), nn.ReLU()); s.h = nn.Linear(32, 2)
    def forward(s, x):
        out, _ = s.r(x); z = s.f(out[:, -1]); o = s.h(z); return o[:, 0], o[:, 1].clamp(-8, 4), z


class MorletWKN(nn.Module):
    """Morlet wavelet-kernel convolution (WKN layer of the WKN-BiGRU-MSA backbone used in SSO-SI)."""
    def __init__(s, cin, cout, k=9):
        super().__init__(); s.k = k
        s.log_scale = nn.Parameter(torch.zeros(cout)); s.frequency = nn.Parameter(torch.linspace(0.5, 3.0, cout))
        s.channel_weight = nn.Parameter(torch.randn(cout, cin) * 0.1); s.bias = nn.Parameter(torch.zeros(cout))
        s.register_buffer('t', torch.linspace(-1, 1, k))
    def forward(s, x):
        sc = nn.functional.softplus(s.log_scale)[:, None] + 1e-3; ts = s.t[None] / sc
        w = torch.exp(-0.5 * ts ** 2) * torch.cos(2 * torch.pi * s.frequency[:, None] * ts)
        w = w - w.mean(1, keepdim=True); w = w / (w.norm(dim=1, keepdim=True) + 1e-8)
        return nn.functional.conv1d(x, s.channel_weight[:, :, None] * w[:, None, :], s.bias, padding=s.k // 2)

class WKNNet(nn.Module):
    """WKN -> BiGRU -> multi-head self-attention -> attention pooling -> dense 32 -> Gaussian head (same 66-dim head as LSTMNet)."""
    def __init__(s, cin=14, cw=32, gh=64, heads=4, drop=0.2):
        super().__init__(); s.wkn = MorletWKN(cin, cw, 9); s.bn = nn.BatchNorm1d(cw)
        s.gru = nn.GRU(cw, gh, batch_first=True, bidirectional=True)
        s.mha = nn.MultiheadAttention(2 * gh, heads, dropout=drop, batch_first=True); s.n1 = nn.LayerNorm(2 * gh)
        s.ffn = nn.Sequential(nn.Linear(2 * gh, 2 * gh), nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * gh, 2 * gh)); s.n2 = nn.LayerNorm(2 * gh)
        s.p1 = nn.Linear(2 * gh, 64); s.p2 = nn.Linear(64, 1); s.do = nn.Dropout(drop)
        s.f = nn.Sequential(nn.Linear(2 * gh, 32), nn.ReLU()); s.h = nn.Linear(32, 2)
    def forward(s, x):
        z = torch.relu(s.bn(s.wkn(x.transpose(1, 2)))).transpose(1, 2)
        h, _ = s.gru(z); a, _ = s.mha(h, h, h, need_weights=False); h = s.n1(h + s.do(a)); h = s.n2(h + s.do(s.ffn(h)))
        w = torch.softmax(s.p2(torch.tanh(s.p1(h))), 1); z = s.f(s.do((w * h).sum(1))); o = s.h(z)
        return o[:, 0], o[:, 1].clamp(-8, 4), z

Net = WKNNet if os.environ.get('BACKBONE', 'lstm').lower() == 'wkn' else LSTMNet

def fit(m, X, y, ep, lr, params=None, seed=0, freeze_bb=False):
    torch.manual_seed(seed); m.to(DEV).train()
    X, Y = torch.tensor(X), torch.tensor(y / CAP, dtype=torch.float32)
    if freeze_bb:                                 # head-only with the backbone in inference mode (frozen BN statistics, no dropout):
        m.eval()                                  # features are computed once and only the linear head is trained on them
        with torch.no_grad(): Zf = torch.cat([m(X[b:b + 4096].to(DEV))[2] for b in range(0, len(X), 4096)])
        opt = torch.optim.Adam(m.h.parameters(), lr)
        for _ in range(ep):
            p = torch.randperm(len(X))
            for b in range(0, len(X), 256):
                k = p[b:b + 256]; o = m.h(Zf[k]); mu, lv = o[:, 0], o[:, 1].clamp(-8, 4)
                loss = (0.5 * (lv + (Y[k].to(DEV) - mu) ** 2 / lv.exp())).mean(); opt.zero_grad(); loss.backward(); opt.step()
        return m.eval()
    opt = torch.optim.Adam(params if params is not None else m.parameters(), lr)
    for _ in range(ep):
        p = torch.randperm(len(X))
        for b in range(0, len(X), 256):
            k = p[b:b + 256]; mu, lv, _ = m(X[k].to(DEV)); loss = (0.5 * (lv + (Y[k].to(DEV) - mu) ** 2 / lv.exp())).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

@torch.no_grad()
def net_predict(m, X):
    m.to(DEV).eval(); X = torch.tensor(X); out = [[t.cpu() for t in m(X[b:b + 4096].to(DEV))] for b in range(0, len(X), 4096)]
    mu = torch.cat([o[0] for o in out]).numpy() * CAP; sd = torch.cat([o[1] for o in out]).exp().sqrt().numpy() * CAP
    return mu, np.maximum(sd, 1e-6)

# ---------------------------------------------------------------- sources
t0 = time.time()
src = {s: load(s)[0] for s in SRC}
Xs_all = np.concatenate([src[s][0] for s in SRC]); ys_all = np.concatenate([src[s][1] for s in SRC])
es_all = np.concatenate([src[s][2] + 1000 * j for j, s in enumerate(SRC)])          # unique engine ids across sources
src_cal_eng = rng.choice(np.unique(es_all), min(30, len(np.unique(es_all)) // 4), replace=False)                      # held out for k=0 calibration
mtr = ~np.isin(es_all, src_cal_eng)
sub = rng.choice(np.where(mtr)[0], min(60000, mtr.sum()), replace=False)
base = fit(Net(), Xs_all[sub], ys_all[sub], 8, 1e-3, seed=SEED)
SD = []
for j, s in enumerate(SRC):
    idx = np.where(mtr & (es_all // 1000 == j))[0]; idx = rng.choice(idx, min(30000, len(idx)), replace=False)
    SD.append({k: v.detach().clone() for k, v in fit(copy.deepcopy(base), Xs_all[idx], ys_all[idx], 6, 5e-4, seed=SEED * 10 + j).state_dict().items()})
SOUP = {k: sum(sd[k] for sd in SD) / len(SD) for k in SD[0]}
skel = Net().to(DEV).eval(); skel.load_state_dict(SOUP)
V0 = torch.cat([SOUP['h.weight'].flatten(), SOUP['h.bias']]).detach().cpu(); D = V0.numel()
print(f'[{TGT} s{SEED}] sources ready {time.time()-t0:.0f}s on {DEV}', flush=True)

(Xu, yu, eu), (Xa, ya, ea) = load(TGT)
last = np.zeros(len(ea), bool)
for e in np.unique(ea): last[np.where(ea == e)[0][-1]] = True

@torch.no_grad()
def feats(X):
    skel.eval(); X = torch.tensor(X); return torch.cat([skel(X[b:b + 4096].to(DEV))[2].cpu() for b in range(0, len(X), 4096)])
Za = feats(Xa)

def head_out(V, Z):
    V = V.reshape(-1, D); Wt = V[:, :64].view(-1, 2, 32); b = V[:, 64:]
    o = torch.einsum('nd,pkd->pnk', Z, Wt) + b[:, None, :]
    return o[..., 0] * CAP, torch.exp(0.5 * o[..., 1].clamp(-8, 4)) * CAP

def IS_batch(V, Z, y):
    mu, sd = head_out(V, Z); s = (y - mu).abs() / sd; q = torch.quantile(s, 1 - ALPHA, dim=1, keepdim=True)
    lo, hi = mu - q * sd, mu + q * sd
    return ((hi - lo) + (2 / ALPHA) * (lo - y).clamp(min=0) + (2 / ALPHA) * (y - hi).clamp(min=0)).mean(1)

class Obj:
    def __init__(s, Z, y, lam=0.0):
        s.Z, s.y, s.lam, s.n, s.AV, s.AF = Z, torch.tensor(y, dtype=torch.float32), lam, 0, [], []
    def __call__(s, V):
        V = torch.as_tensor(np.asarray(V), dtype=torch.float32).reshape(-1, D)
        f = (IS_batch(V, s.Z, s.y) + s.lam * ((V - V0) ** 2).mean(1)).numpy(); s.n += len(V)
        s.AV.append(V); s.AF.append(f); return f
    def posterior(s):
        V = torch.cat(s.AV); f = np.concatenate(s.AF); top = np.argsort(f)[:getattr(s, 'topn', 10)]
        w = np.exp(-(f[top] - f[top].min()) / (f[top].std() + 1e-9)) if len(top) > 1 else np.ones(1)
        Vt = fix_scale(V[top], s.Z, s.y) if SCALEFIX else V[top]
        return Vt, w / w.sum(), float(f.min())

Z90 = 1.645; SCALEFIX = os.environ.get('SCALEFIX', '1') == '1'
SURR = os.environ.get('SURR', 'ridge'); RIDGE_REL = float(os.environ.get('RIDGE_REL', '1e-3')); GSTEPS = int(os.environ.get('GSTEPS', '600'))

@torch.no_grad()
def fix_scale(V, Z, y, it=2):
    """Identify the sigma scale of each head: shift the log-variance bias so that its own (1-alpha) score quantile = Z90."""
    V = V.clone().reshape(-1, D)
    for _ in range(it):                         # 2 passes because of the clamp on log-variance
        mu, sd = head_out(V, Z); q = torch.quantile((y - mu).abs() / sd, 1 - ALPHA, dim=1)
        V[:, D - 1] += 2 * torch.log(q.clamp(min=1e-6) / Z90)
    return V

def init_pop(g): X = V0 + 0.05 * torch.randn(P, D, generator=g); X[0] = V0; return X

def opt_rs(o, g):
    for _ in range(BUDGET // P): o(V0 + 0.05 * torch.randn(P, D, generator=g))

def opt_sso(o, g, si=False, cg=.4, cp=.7, cw=.9, eta=.05, rw=.01):
    """Yeh's simplified swarm optimisation; si=True adds the SSO-SI moves of paper 1 (KNN surrogate score, RBF repulsion)."""
    X = init_pop(g); f = o(X); pb, pf = X.clone(), f.copy()
    for _ in range(BUDGET // P - 1):
        gb = pb[int(np.argmin(pf))]; r = torch.rand(P, D, generator=g)
        if si:
            ft = torch.tensor(-f, dtype=torch.float32); dist = torch.cdist(X, X); sc = torch.zeros_like(X)
            for i in range(P):
                d = dist[i].clone(); d[i] = 1e9; nb = torch.topk(d, 5, largest=False).indices
                A = X[nb] - X[i]; bb = ft[nb] - ft[i]
                if SURR == 'lstsq':
                    try: sc[i] = torch.linalg.lstsq(A, bb[:, None]).solution[:, 0]
                    except Exception: pass
                else:                                                          # ridge (min-norm) solution, well posed for m < D
                    G = A @ A.T; lam = RIDGE_REL * G.diagonal().mean() + 1e-12
                    sc[i] = A.T @ torch.linalg.solve(G + lam * torch.eye(len(nb)), bb)
            sc = sc / (sc.norm(dim=1, keepdim=True) + 1e-9) * eta
            diff = X[None] - X[:, None]; ker = torch.exp(-(diff ** 2).sum(2) / 2.0); ker.fill_diagonal_(0)
            away = -(ker[..., None] * diff).sum(1)                                   # true repulsion (away from neighbours)
            X = torch.where(r < cg, gb.expand_as(X), torch.where(r < cp, pb, torch.where(r < cw, X + sc, X + rw * away + 0.01 * torch.randn(P, D, generator=g))))
        else:
            X = torch.where(r < cg, gb.expand_as(X), torch.where(r < cp, pb, torch.where(r < cw, X, X + 0.02 * torch.randn(P, D, generator=g))))
        f = o(X); imp = f < pf; pb[imp], pf[imp] = X[imp], f[imp]

def opt_pso(o, g, w=.7, c1=1.5, c2=1.5):
    X = init_pop(g); Vv = torch.zeros_like(X); f = o(X); pb, pf = X.clone(), f.copy()
    for _ in range(BUDGET // P - 1):
        gb = pb[int(np.argmin(pf))]
        Vv = w * Vv + c1 * torch.rand(P, D, generator=g) * (pb - X) + c2 * torch.rand(P, D, generator=g) * (gb - X)
        X = X + Vv; f = o(X); imp = f < pf; pb[imp], pf[imp] = X[imp], f[imp]

def opt_ga(o, g, pm=.1):
    X = init_pop(g); f = o(X)
    for _ in range(BUDGET // P - 1):
        new = [X[int(np.argmin(f))]]
        while len(new) < P:
            a, b = [min(torch.randint(P, (2,), generator=g).tolist(), key=lambda i: f[i]) for _ in range(2)]
            lam = torch.rand(D, generator=g); c = lam * X[a] + (1 - lam) * X[b]
            c = c + (torch.rand(D, generator=g) < pm) * 0.02 * torch.randn(D, generator=g); new.append(c)
        X = torch.stack(new); f = o(X)

def opt_cma(o, g):
    es = cma.CMAEvolutionStrategy(V0.numpy().astype(float), 0.05, {'popsize': P, 'seed': int(torch.randint(1, 10**6, (1,), generator=g)), 'verbose': -9, 'maxfevals': BUDGET})
    while not es.stop() and o.n < BUDGET:
        sols = es.ask(); es.tell(sols, o(np.array(sols)).tolist())

def opt_adam(o, g, lr=1e-3):
    """Gradient descent (Adam) on the same IS fitness; the empirical quantile is differentiable almost everywhere in theta."""
    V = V0.clone().requires_grad_(True); opt = torch.optim.Adam([V], lr); every = max(1, GSTEPS // (BUDGET // P))
    for t in range(GSTEPS):
        f = IS_batch(V[None], o.Z, o.y)[0]; opt.zero_grad(); f.backward(); opt.step()
        if t % every == 0 or t == GSTEPS - 1: o(V.detach()[None])        # archive iterates (posterior = best snapshots)

BB = {'ADAM-IS': opt_adam, 'RS': opt_rs, 'GA': opt_ga, 'PSO': opt_pso, 'CMA-ES': opt_cma, 'SSO': opt_sso, 'SSO-SI': lambda o, g: opt_sso(o, g, si=True)}
LAMS = [0.0, 30.0, 300.0, 3000.0]

RATIOS = [float(x) for x in os.environ.get('RATIOS', '0,1,2,4,8').split(',')]; AUTO_A = None

def anchored(X, y, a):
    """Fitness data: the target windows plus a random sample of a x as many source windows (a = 0: target only)."""
    i = rng.choice(np.where(mtr)[0], min(mtr.sum(), int(a * len(X))), replace=False)
    return feats(np.r_[Xs_all[i], X]), np.r_[ys_all[i], y]

def select_ratio(base, X, y, e, seed):
    """Anchoring ratio by inner leave-one-unit-out on the k labelled units only: for each candidate ratio, search on k-1
    units, predict the held-out unit, pool the normalised scores, and score the pooled held-out windows with the interval
    score at the pooled (1-alpha) quantile. Returns the ratio with the smallest held-out interval score."""
    units = np.unique(e); res = {}
    for a in RATIOS:
        mu_, s_, yy = [], [], []
        for u in units:
            Z, yt = anchored(X[e != u], y[e != u], a); o = Obj(Z, yt)
            BB[base](o, torch.Generator().manual_seed(seed)); m_, sd_ = pred_bb(o, feats(X[e == u]))
            mu_.append(m_); s_.append(sd_); yy.append(y[e == u])
        mu_, s_, yy = np.concatenate(mu_), np.concatenate(s_), np.concatenate(yy)
        q = np.quantile(np.abs(yy - mu_) / s_, 1 - ALPHA); lo, hi = mu_ - q * s_, mu_ + q * s_
        res[a] = float(np.mean((hi - lo) + (2 / ALPHA) * np.maximum(lo - yy, 0) + (2 / ALPHA) * np.maximum(yy - hi, 0)))
    return min(res, key=res.get), res

def train_bb(name, X, y, e, seed):
    Z = feats(X)
    if name == 'SSO-SI-REG':                      # lambda by inner leave-one-unit-out CV (training engines only)
        units = np.unique(e); best = (np.inf, 0.0)
        if len(units) >= 3:
            for lam in LAMS:
                sc = []
                for u in units:
                    o = Obj(Z[e != u], y[e != u], lam); opt_sso(o, torch.Generator().manual_seed(seed), si=True)
                    mtr_, str_ = pred_bb(o, Z[e != u]); q_ = np.quantile(np.abs(y[e != u] - mtr_) / str_, 1 - ALPHA)
                    m_, s_ = pred_bb(o, Z[e == u]); yy = y[e == u]; lo_, hi_ = m_ - q_ * s_, m_ + q_ * s_
                    sc.append(float(np.mean((hi_ - lo_) + (2 / ALPHA) * np.maximum(lo_ - yy, 0) + (2 / ALPHA) * np.maximum(yy - hi_, 0))))
                cv = np.mean(sc)
                if cv < best[0]: best = (cv, lam)
        o = Obj(Z, y, best[1]); opt_sso(o, torch.Generator().manual_seed(seed), si=True); o.lam_sel = best[1]; return o
    if os.environ.get('SA'):                      # source-anchored fitness: same data mix as the gradient baselines (4x source windows + target)
        i = rng.choice(np.where(mtr)[0], min(mtr.sum(), 4 * len(X)), replace=False)
        Z, y = feats(np.r_[Xs_all[i], X]), np.r_[ys_all[i], y]
    if name.endswith('-A'): Z, y = anchored(X, y, AUTO_A); name = name[:-2]      # ratio chosen by select_ratio()
    base_name = name[:-2] if name.endswith('-1') else name
    o = Obj(Z, y); o.topn = 1 if name.endswith('-1') else 10
    BB[base_name](o, torch.Generator().manual_seed(seed)); return o

def pred_bb(o, Z):
    V, w, _ = o.posterior(); mu, sd = head_out(V, Z); w = torch.tensor(w, dtype=torch.float32)[:, None]
    m = (w * mu).sum(0); v = (w * (sd ** 2 + mu ** 2)).sum(0) - m ** 2
    return m.numpy(), np.sqrt(np.maximum(v.numpy(), 1e-6))

# gradient variants: name -> (head_only, epochs, lr, frozen backbone statistics). G_HEAD / G_FULL are the main-protocol settings;
# the numbered variants are a sensitivity check (reported as best-of-variants, which can only favour the gradient baselines).
GV = {'G_HEAD': (True, 15, 3e-4, False), 'G_FULL': (False, 15, 3e-4, False),
      'G_HEAD2': (True, 15, 3e-4, True), 'G_HEAD3': (True, 50, 1e-3, True), 'G_HEAD4': (True, 50, 3e-4, False),
      'G_FULL2': (False, 50, 1e-4, False), 'G_FULL3': (False, 15, 1e-3, False), 'G_FULL4': (False, 50, 3e-4, False)}
def train_grad(X, y, seed, name):
    ho, ep, lr, fz = GV[name]
    m = copy.deepcopy(skel); i = rng.choice(np.where(mtr)[0], min(mtr.sum(), 4 * len(X)), replace=False)
    return fit(m, np.r_[Xs_all[i], X], np.r_[ys_all[i], y], ep, lr, params=list(m.h.parameters()) if ho else None, seed=seed, freeze_bb=fz)

def evaluate(mu, s, q):
    lo, hi = mu - q * s, mu + q * s; cov = (ya >= lo) & (ya <= hi)
    IS = (hi - lo) + (2 / ALPHA) * np.maximum(lo - ya, 0) + (2 / ALPHA) * np.maximum(ya - hi, 0)
    nll = 0.5 * np.log(2 * np.pi * (q * s / 1.645) ** 2) + (ya - mu) ** 2 / (2 * (q * s / 1.645) ** 2)
    return {'RMSE_last': float(np.sqrt(np.mean((mu[last] - ya[last]) ** 2))), 'RMSE_all': float(np.sqrt(np.mean((mu - ya) ** 2))),
            'cov90': float(cov.mean()), 'cov90_last': float(cov[last].mean()), 'width_med': float(np.median(hi - lo)),
            'width_mean': float(np.mean(hi - lo)), 'IS': float(IS.mean()), 'NLL': float(np.mean(nll)),
            'raw_cov90': float(((ya >= mu - 1.645 * s) & (ya <= mu + 1.645 * s)).mean()),          # before conformal (Gaussian)
            'raw_IS': float(((2 * 1.645 * s) + (2 / ALPHA) * np.maximum(mu - 1.645 * s - ya, 0) + (2 / ALPHA) * np.maximum(ya - mu - 1.645 * s, 0)).mean())}, lo, hi

res = {'target': TGT, 'seed': SEED, 'sources': SRC, 'budget': BUDGET, 'alpha': ALPHA}
preds = {'y': ya, 'eng': ea, 'last': last}
pool = rng.choice(np.unique(eu), 20, replace=False)
mh = ~np.isin(eu, pool); Xh, yh = Xu[mh], yu[mh]; Zh = feats(Xh)                     # held-out run-to-failure engines
preds['rtf_y'] = yh; preds['rtf_eng'] = eu[mh]
def eval_rtf(mu, s, q):
    lo, hi = mu - q * s, mu + q * s; cov = (yh >= lo) & (yh <= hi); out = {'cov90': float(cov.mean())}
    for a, b, nm in ((0, 20, 'le20'), (20, 60, '20_60'), (60, 999, 'gt60')):
        m = (yh > a) & (yh <= b) if a else (yh <= b); out[f'cov_{nm}'] = float(cov[m].mean())
    out['IS'] = float(((hi - lo) + (2 / ALPHA) * np.maximum(lo - yh, 0) + (2 / ALPHA) * np.maximum(yh - hi, 0)).mean())
    out['RMSE'] = float(np.sqrt(np.mean((mu - yh) ** 2))); return out, lo
for k in KS:
    if k == 0:
        mc = np.isin(es_all, src_cal_eng); mu_c, s_c = net_predict(skel, Xs_all[mc])
        sc = np.abs(mu_c - ys_all[mc]) / s_c; q = np.quantile(sc, min(1, (1 - ALPHA) * (1 + 1 / len(sc))))
        mu, s = net_predict(skel, Xa)
        for name, qq in (('SRC_CAL', q), ('GAUSS', 1.645)):
            r, lo, hi = evaluate(mu, s, qq); res[f'k0_{name}'] = r; preds[f'k0_{name}'] = np.stack([mu, lo, hi])
            muh, sh = net_predict(skel, Xh); r['rtf'], loh = eval_rtf(muh, sh, qq); preds[f'rtf_k0_{name}'] = loh.astype(np.float32)
            print(TGT, SEED, 0, name, json.dumps(r), flush=True)
        continue
    units = pool[:k]; folds = np.array_split(units, min(5, k)); mk = np.isin(eu, units)
    # leakage guards: labelled engines come only from the target TRAIN file; test labels are used only in evaluate()
    assert mk.sum() > 0 and len(np.unique(eu[mk])) == k
    METHODS = ['TGT_CAL', 'G_FULL', 'G_HEAD'] + list(BB) + (['SSO-SI-REG'] if os.environ.get('REG') else [])
    if os.environ.get('ONLY'): METHODS = os.environ['ONLY'].split(',')
    for name in METHODS:
        t1 = time.time(); oof = []; extra = {}
        if name.endswith('-A'):                                               # select the anchoring ratio on the k units
            AUTO_A, sel = select_ratio(name[:-2], Xu[mk], yu[mk], eu[mk], SEED * 100 + 77)
            extra['anchor_sel'] = AUTO_A; extra['anchor_cv'] = sel
        for fi, fu in enumerate(folds):
            trm, tem = np.isin(eu, np.setdiff1d(units, fu)), np.isin(eu, fu)
            if name == 'TGT_CAL': mu, s = net_predict(skel, Xu[tem])
            elif name.startswith('G_'): mu, s = net_predict(train_grad(Xu[trm], yu[trm], SEED * 100 + fi, name), Xu[tem])
            else: mu, s = pred_bb(train_bb(name, Xu[trm], yu[trm], eu[trm], SEED * 100 + fi), feats(Xu[tem]))
            oof.append((yu[tem] - mu) / s)                                  # signed; abs taken below
        if name == 'TGT_CAL': mu, s = net_predict(skel, Xa); muh, sh = net_predict(skel, Xh)
        elif name.startswith('G_'):
            gm = train_grad(Xu[mk], yu[mk], SEED * 100 + 99, name); mu, s = net_predict(gm, Xa); muh, sh = net_predict(gm, Xh)
        else:
            o = train_bb(name, Xu[mk], yu[mk], eu[mk], SEED * 100 + 99); mu, s = pred_bb(o, Za); muh, sh = pred_bb(o, Zh)
            extra['train_obj'] = o.posterior()[2]
            if hasattr(o, 'lam_sel'): extra['lambda'] = o.lam_sel
        sgn = np.concatenate(oof); sc = np.abs(sgn); q = np.quantile(sc, min(1, (1 - ALPHA) * (1 + 1 / len(sc))))
        preds[f'oof_k{k}_{name}'] = sgn.astype(np.float32); preds[f'sd_k{k}_{name}'] = s.astype(np.float32)
        r, lo, hi = evaluate(mu, s, q); r['q'] = float(q); r.update(extra); r['sec'] = round(time.time() - t1, 1)
        r['rtf'], loh = eval_rtf(muh, sh, q); preds[f'rtf_k{k}_{name}'] = loh.astype(np.float32)
        preds[f'rtfmu_k{k}_{name}'] = muh.astype(np.float32); preds[f'rtfsd_k{k}_{name}'] = sh.astype(np.float32)
        res[f'k{k}_{name}'] = r; preds[f'k{k}_{name}'] = np.stack([mu, lo, hi]).astype(np.float32)
        print(TGT, SEED, k, name, json.dumps(r)[:300], flush=True)
os.makedirs(f'{OUT}/results', exist_ok=True); os.makedirs(f'{OUT}/preds', exist_ok=True)
tag = ((os.environ.get('ONE_SRC', '') + '_') if os.environ.get('ONE_SRC') else '') + os.environ.get('TAG', '')
json.dump(res, open(f'{OUT}/results/run_{tag}{TGT}_s{SEED}.json', 'w'), indent=2)
np.savez_compressed(f'{OUT}/preds/{tag}{TGT}_s{SEED}.npz', **preds)
print('DONE', time.time() - t0, flush=True)
