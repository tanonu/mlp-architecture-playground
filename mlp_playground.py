#!/usr/bin/env python3
"""MLP Architecture Playground (v2): synthetic data, offline training sweep, export.

  pip install torch numpy
  python mlp_playground.py data                  # 3 fixed datasets: easy, medium, hard
  python mlp_playground.py check                 # sanity check (about 1 minute)
  python mlp_playground.py plan                  # run counts per tier + time estimate
  python mlp_playground.py train --hours 16      # the sweep (resumable, Ctrl-C safe)
  python mlp_playground.py pack                  # bundle into deploy shards + manifest

Use `--max-tier N` (default 3) to choose how far the grid goes; rerun later with a
higher tier to extend. Finished runs are always skipped.

  out/data/<ds>.npz                  data incl. hidden test split (NOT deployed)
  out/results/<ds>/<key>.json        one working file per run (resume source)
  out/private/test_metrics.jsonl     hidden test scores (NOT deployed)
  out/deploy/results/*.json          shards + manifest.json (deployed next to index.html)
"""
import argparse, itertools, json, os, random, re, time, zlib
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = 'out'; EPOCHS = 100
N_TR, N_VA, N_TE = 2000, 500, 500
K_LAT = 3                      # informative latent dimensions
R0 = 1.5382                    # median of ||z|| for 3 standard normal coordinates
# lr: (low, high), scaled to the input size so that the best epoch falls between ~10 and 50
SPECS = {
    'easy':   dict(d=2000, C=2, level=0, m=1.2, sigma_n=0.1, lr=(1e-4, 3e-4)),
    'medium': dict(d=100,  C=2, level=1, sigma_n=0.1, jitter=0.15, lr=(1e-3, 3e-3)),
    'hard':   dict(d=100,  C=3, level=2, sigma_n=0.0176, jitter=0.05, delta=0.8, lr=(1e-3, 3e-3)),
}
LAMS = (0.0, 0.3, 1.0, 2.5)    # AdamW weight decay lambda: none, soft, moderate, strong (kappa = lr * lambda)
NODES_H1 = [1, 2, 4, 8, 15, 30, 80]; NODES_H2 = [2, 4, 8, 20, 50]
DROPS = [0, 0.1, 0.2, 0.3]; ACTS = ['step', 'linear', 'tanh', 'relu', 'gelu']; BATCH = [16, 32, 64]

# ---------- keys (must match keyOf()/shardOf() in index.html) ----------
def fmt(x): return '0' if x == 0 else repr(float(x))
def key(H, nodes, act, drop, bs, li, wi):
    return '_'.join([f'H{H}', '-'.join(map(str, nodes)) if H else '0', act, '-'.join(fmt(d) for d in drop), f'b{bs}', f'lr{li}', f'wd{wi}'])
def shard(ds, H, act): return f'{ds}_H{H}' + (f'_{act}' if H else '')

# ---------- data ----------
def make(ds, seed):
    sp = SPECS[ds]; rng = np.random.default_rng(seed); N = N_TR + N_VA + N_TE; d = sp['d']
    z = rng.standard_normal((N, K_LAT))
    if sp['level'] == 0:                                   # linear: class shifts z1
        y = rng.integers(0, 2, N); z[:, 0] += sp['m'] * (2 * y - 1)
    else:
        r = np.linalg.norm(z, axis=1) + sp['jitter'] * rng.standard_normal(N)
        y = (r > R0).astype(int) if sp['level'] == 1 else (np.floor(r / sp['delta']) % sp['C']).astype(int)
    nuisance = sp['sigma_n'] * rng.standard_normal((N, d - K_LAT))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))       # random rotation spreads the signal over all inputs
    X = np.hstack([z, nuisance]) @ Q
    mu, sd = X[:N_TR].mean(0), X[:N_TR].std(0) + 1e-8      # standardise with training statistics
    X = ((X - mu) / sd).astype(np.float32); y = y.astype(np.int64); a, b = N_TR, N_TR + N_VA
    return dict(Xtr=X[:a], ytr=y[:a], Xva=X[a:b], yva=y[a:b], Xte=X[b:], yte=y[b:])

def cmd_data(_):
    os.makedirs(f'{OUT}/data', exist_ok=True)
    for ds in SPECS:
        d = make(ds, zlib.crc32(ds.encode())); np.savez(f'{OUT}/data/{ds}.npz', **d)
        print(ds, d['Xtr'].shape, 'class shares', np.round(np.bincount(d['ytr']) / N_TR, 3))

_cache = {}
def data(ds):
    if ds not in _cache:
        d = np.load(f'{OUT}/data/{ds}.npz'); _cache[ds] = {n: torch.from_numpy(d[n]) for n in d.files}
    return _cache[ds]

# ---------- model ----------
def ste(z):  # step forward, clipped identity gradient backward
    c = F.hardtanh(z); return c + ((z > 0).float() - c).detach()

class Act(nn.Module):
    def __init__(s, a): super().__init__(); s.a = a
    def forward(s, x):
        a = s.a
        return ste(x) if a == 'step' else x if a == 'linear' else torch.tanh(x) if a == 'tanh' else F.relu(x) if a == 'relu' else F.gelu(x)

def build(D, k, H, nodes, act, drop):
    L, d = [], D
    if drop[0] > 0: L.append(nn.Dropout(drop[0]))
    for i in range(H):
        L += [nn.Linear(d, nodes[i]), Act(act)]; d = nodes[i]
        if drop[i + 1] > 0: L.append(nn.Dropout(drop[i + 1]))
    L.append(nn.Linear(d, 1 if (H == 0 and act == 'sigmoid') else k))
    return nn.Sequential(*L)

def loss_fn(z, y, H, act, k):
    if H > 0 or act == 'softmax': return F.cross_entropy(z, y)
    if act == 'sigmoid': return F.binary_cross_entropy_with_logits(z[:, 0], y.float())
    t = F.one_hot(y, k).float()
    return F.mse_loss(ste(z) if act == 'step' else z, t)

def predict(z, H, act): return (z[:, 0] > 0).long() if (H == 0 and act == 'sigmoid') else z.argmax(1)

def f1_macro(cm, k):
    m = cm.reshape(k, k).astype(float); tp = np.diag(m)
    p = tp / np.maximum(m.sum(0), 1); r = tp / np.maximum(m.sum(1), 1)
    return float(np.mean(np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)))

def train_core(task, epochs=EPOCHS):
    ds, H, nodes, act, drop, bs, li, wi = task; sp = SPECS[ds]; k = sp['C']; lr, lam = sp['lr'][li], LAMS[wi]
    torch.manual_seed(zlib.crc32((ds + key(H, nodes, act, drop, bs, li, wi)).encode()))
    d = data(ds); Xtr, ytr, Xva, yva = d['Xtr'], d['ytr'], d['Xva'], d['yva']; N = len(Xtr)
    model = build(Xtr.shape[1], k, H, nodes, act, drop)
    lin = [m for m in model if isinstance(m, nn.Linear)]
    opt = torch.optim.AdamW([{'params': [m.weight for m in lin], 'weight_decay': lam},
                             {'params': [m.bias for m in lin], 'weight_decay': 0.0}], lr=lr)   # decoupled decay, weights only
    R = dict(train=[], val=[], f1=[], cm=[]); best, state = -1, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(N); Xp, yp = Xtr[perm], ytr[perm]
        for i in range(0, N, bs):
            loss = loss_fn(model(Xp[i:i + bs]), yp[i:i + bs], H, act, k)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            tr = (predict(model(Xtr), H, act) == ytr).float().mean().item()
            cm = torch.bincount(yva * k + predict(model(Xva), H, act), minlength=k * k).numpy()
        va = float(np.trace(cm.reshape(k, k)) / cm.sum())
        R['train'].append(int(round(tr * 1000))); R['val'].append(int(round(va * 1000)))
        R['f1'].append(int(round(f1_macro(cm, k) * 1000))); R['cm'].append(cm.tolist())      # permille ints
        if R['val'][-1] > best: best, state = R['val'][-1], {n: v.clone() for n, v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): cmt = torch.bincount(d['yte'] * k + predict(model(d['Xte']), H, act), minlength=k * k).numpy()
    return R, dict(acc=float(np.trace(cmt.reshape(k, k)) / cmt.sum()), f1=f1_macro(cmt, k), best_epoch=int(np.argmax(R['val'])) + 1)

def run_one(task):
    tier, ds, H, nodes, act, drop, bs, li, wi = task; kk = key(H, nodes, act, drop, bs, li, wi); t0 = time.time()
    path = f'{OUT}/results/{ds}/{kk}.json'
    if os.path.exists(path): return kk, 0.0, None
    R, test = train_core((ds, H, nodes, act, drop, bs, li, wi))
    R.update(key=kk, epochs=EPOCHS, config=dict(ds=ds, hidden=H, nodes=nodes, act=act, dropout=drop, batch=bs, lr=li, wd=wi))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f: json.dump(R, f, separators=(',', ':'))
    os.replace(path + '.tmp', path)
    return kk, time.time() - t0, dict(ds=ds, **test)

# ---------- plan: tiers are complete sub-grids, shuffled inside a tier ----------
def plan(max_tier):
    T = []
    for ds, sp in SPECS.items():
        out0 = 'sigmoid' if sp['C'] == 2 else 'softmax'
        def add(tier, H, nodes, act, drop):
            for bs, li, wi in itertools.product(BATCH, (0, 1), (0, 1, 2, 3)): T.append((tier, ds, H, nodes, act, drop, bs, li, wi))
        pairs = list(itertools.product(NODES_H2, repeat=2))
        for p in DROPS:                                  # tier 1: no dropout; tier 2: same rate on every layer
            tier = 1 if p == 0 else 2
            for act in ('step', 'linear', out0): add(tier, 0, [], act, [p])
            for n in NODES_H1:
                for act in ACTS: add(tier, 1, [n], act, [p, p])
            for n1, n2 in pairs:
                for act in ACTS: add(tier, 2, [n1, n2], act, [p, p, p])
        for a, b in itertools.product(DROPS, repeat=2):  # tier 3: every other dropout mix for one hidden layer
            if a != b:
                for n in NODES_H1:
                    for act in ACTS: add(3, 1, [n], act, [a, b])
        for a, b, c in itertools.product(DROPS, repeat=3):  # tier 4: two hidden layers, no input dropout, mixed hidden dropout
            if a == 0 and b != c:
                for n1, n2 in pairs:
                    for act in ACTS: add(4, 2, [n1, n2], act, [a, b, c])
    T = [t for t in T if t[0] <= max_tier]; random.Random(0).shuffle(T); T.sort(key=lambda t: t[0])
    return T

def todo_of(T): return [t for t in T if not os.path.exists(f'{OUT}/results/{t[1]}/{key(*t[2:])}.json')]
def init_worker(): torch.set_num_threads(1)

def cmd_plan(a):
    T = plan(a.max_tier)
    for tier in sorted({t[0] for t in T}): print(f'tier {tier}: {sum(t[0] == tier for t in T)} runs')
    todo = todo_of(T); print(f'total {len(T)} runs, {len(todo)} still to do')
    if todo and all(os.path.exists(f'{OUT}/data/{d}.npz') for d in SPECS):
        torch.set_num_threads(1); s = random.Random(1).sample(todo, min(9, len(todo))); t0 = time.time()
        for t in s: train_core(t[1:], epochs=3)
        per = (time.time() - t0) / len(s) / 3 * EPOCHS
        print(f'~{per:.1f}s per run per core -> ~{len(todo) * per / a.workers / 3600:.1f} h with {a.workers} workers (rough)')

def cmd_train(a):
    todo = todo_of(plan(a.max_tier)); os.makedirs(f'{OUT}/private', exist_ok=True)
    print(f'{len(todo)} runs to do, budget {a.hours} h, {a.workers} workers'); t0 = time.time(); n = 0
    with Pool(a.workers, initializer=init_worker) as pool, open(f'{OUT}/private/test_metrics.jsonl', 'a') as priv:
        try:
            for kk, sec, test in pool.imap_unordered(run_one, todo, chunksize=1):
                n += 1
                if test: priv.write(json.dumps(dict(key=kk, **test)) + '\n'); priv.flush()
                if n % 100 == 0:
                    el = time.time() - t0; print(f'{n}/{len(todo)}  {el / 3600:.2f} h  ETA {(len(todo) - n) * el / n / 3600:.2f} h', flush=True)
                if time.time() - t0 > a.hours * 3600: print('time budget reached, stopping'); pool.terminate(); break
        except KeyboardInterrupt: pool.terminate()
    print('done; rerun the same command to resume, then: python mlp_playground.py pack')

def cmd_check(_):
    torch.set_num_threads(4)
    print('val accuracy % (best epoch) at the high learning rate, batch 32, 100 epochs; "wd" = moderate decay')
    for ds in SPECS:
        o = 'sigmoid' if SPECS[ds]['C'] == 2 else 'softmax'; res = {}
        for name, (H, nd, act, wi) in {'linear': (0, [], o, 0), 'linear+wd': (0, [], o, 2), '1x32': (1, [32], 'relu', 0),
                                       '1x32+wd': (1, [32], 'relu', 2), '2x32': (2, [32, 32], 'relu', 0), '2x32+wd': (2, [32, 32], 'relu', 2)}.items():
            R, t = train_core((ds, H, nd, act, [0] * (H + 1), 32, 1, wi)); res[name] = f"{max(R['val']) / 10:.1f} (ep {t['best_epoch']})"
        print(f'{ds:7s}', res)
    print('Expected (my NumPy calibration, one seed): easy ~85-88 for all; medium linear ~50, MLPs 87-92;'
          ' hard linear ~45-50, 1 layer ~65-69, 2 layers ~83-89. Best epochs mostly 10-50.')

def cmd_pack(_):
    """Bundle per-run files into shards per (dataset, hidden layers, activation) + manifest.json."""
    dst = f'{OUT}/deploy/results'; os.makedirs(dst, exist_ok=True); shards = {}
    o = dict(nodes_h1=set(), nodes_h2=set(), dropout=set(), batch=set(), hidden_acts=set())
    for ds in SPECS:
        src = f'{OUT}/results/{ds}'
        if not os.path.isdir(src): continue
        for fn in sorted(os.listdir(src)):
            if not fn.endswith('.json'): continue
            R = json.load(open(f'{src}/{fn}')); c = R['config']
            sh = shards.setdefault(shard(ds, c['hidden'], c['act']), dict(v=2, k=SPECS[ds]['C'], epochs=EPOCHS, scale=1000, runs={}))
            sh['runs'][R['key']] = [R['train'], R['val'], R['f1'], [x for row in R['cm'] for x in row]]   # cm epoch-major, flat
            if c['hidden'] == 1: o['nodes_h1'].add(c['nodes'][0])
            if c['hidden'] == 2: o['nodes_h2'].update(c['nodes'])
            if c['hidden'] > 0: o['hidden_acts'].add(c['act'])
            o['dropout'].update(c['dropout']); o['batch'].add(c['batch'])
    total = 0
    for name, sh in shards.items():
        p = f'{dst}/{name}.json'; json.dump(sh, open(p, 'w'), separators=(',', ':')); sz = os.path.getsize(p); total += sz
        print(f'{name}: {len(sh["runs"])} runs, {sz / 1e6:.1f} MB')
    man = {n: sorted(v) for n, v in o.items()}; man['hidden_acts'] = [x for x in ACTS if x in o['hidden_acts']]
    man.update(epochs=EPOCHS, lams=list(LAMS), datasets={d: dict(d=s['d'], classes=s['C'], lr=list(s['lr'])) for d, s in SPECS.items()})
    json.dump(man, open(f'{dst}/manifest.json', 'w'), indent=1)
    print(f'{len(shards)} shards, total {total / 1e6:.1f} MB raw (served gzipped, roughly 3-4x smaller)')

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['data', 'check', 'plan', 'train', 'pack'])
    p.add_argument('--hours', type=float, default=16.0); p.add_argument('--workers', type=int, default=8)
    p.add_argument('--max-tier', type=int, default=3); a = p.parse_args()
    {'data': cmd_data, 'check': cmd_check, 'plan': cmd_plan, 'train': cmd_train, 'pack': cmd_pack}[a.cmd](a)
