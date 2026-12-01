#!/usr/bin/env python3
"""Overview of the calculated runs: best combinations and difficulty per problem.

  python inspect_results.py                         # reads out/results (per-run files)
  python inspect_results.py --source deploy         # reads the packed shards instead (faster)
  python inspect_results.py --thresholds 70 80 90 --top 10 --csv out/overview.csv

Metrics are taken at each run's best validation epoch (the epoch the page preselects):
accuracy = max validation accuracy, F1 = validation macro-F1 at that epoch. The
validation set has only 500 samples, so differences below ~2 points are noise.
If out/private/test_metrics.jsonl exists, the hidden test scores are compared with the
validation scores of the top runs (a measure of how much picking the best run flatters it).
"""
import argparse, csv, glob, json, os, statistics
import numpy as np

DS_ORDER = ['easy', 'medium', 'hard']; LR = ['low', 'high']; WD = ['none', 'soft', 'moderate', 'strong']

def parse_key(key):
    h, nodes, act, drop, bs, lr, wd = key.split('_')
    return dict(H=int(h[1:]), nodes=[int(x) for x in nodes.split('-')] if h != 'H0' else [], act=act,
                drop=[float(x) for x in drop.split('-')], bs=int(bs[1:]), lr=int(lr[2:]), wd=int(wd[2:]))

def summarise(key, ds, train, val, f1):
    v = np.asarray(val); e = int(v.argmax())
    return dict(ds=ds, key=key, **parse_key(key), acc=v[e] / 10, f1=f1[e] / 10, epoch=e + 1,
                final=v[-1] / 10, gap=(train[e] - v[e]) / 10, n_ep=len(v))

def load(source, root):
    rows = []
    if source == 'results':
        for ds in DS_ORDER:
            for fn in glob.glob(f'{root}/{ds}/*.json'):
                R = json.load(open(fn)); rows.append(summarise(R['key'], ds, R['train'], R['val'], R['f1']))
    else:
        for fn in glob.glob(f'{root}/*_H*.json'):
            ds = os.path.basename(fn).split('_')[0]
            for key, (tr, va, f1, _) in json.load(open(fn))['runs'].items(): rows.append(summarise(key, ds, tr, va, f1))
    return rows

def table(headers, rows, left=(0,)):
    w = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    fmt = lambda r: '  '.join(str(x).ljust(w[i]) if i in left else str(x).rjust(w[i]) for i, x in enumerate(r))
    return '\n'.join([fmt(headers), '  '.join('-' * x for x in w)] + [fmt(r) for r in rows])

def describe(r):
    arch = '-'.join(map(str, r['nodes'])) if r['H'] else 'none'
    return f"H{r['H']} nodes {arch:<5} {r['act']:<8} drop {'/'.join(str(int(d * 100)) for d in r['drop']):<8} b{r['bs']:<3} lr {LR[r['lr']]:<4} wd {WD[r['wd']]}"

def q(a, p): return float(np.percentile(a, p))

def report(ds, rows, thresholds, top, test):
    acc = np.array([r['acc'] for r in rows]); best = acc.max()
    print(f"\n{'=' * 100}\n{ds.upper()}   {len(rows)} runs   best {best:.1f}%   median {np.median(acc):.1f}%\n{'=' * 100}")
    print(f"\nTop {top} by validation accuracy (runs within 2 points of the best: {(acc >= best - 2).sum()})")
    ranked = sorted(rows, key=lambda r: (-r['acc'], -r['f1']))[:top]
    print(table(['#', 'acc %', 'F1 %', 'best ep', 'train-val', 'configuration'],
                [[i + 1, f"{r['acc']:.1f}", f"{r['f1']:.1f}", r['epoch'], f"{r['gap']:+.1f}", describe(r)] for i, r in enumerate(ranked)], left=(5,)))
    print('\nDifficulty: share of runs reaching a validation accuracy (best epoch)')
    print(table(['threshold'] + [f'>= {t}%' for t in thresholds],
                [['runs %'] + [f'{100 * (acc >= t).mean():.1f}' for t in thresholds], ['runs'] + [int((acc >= t).sum()) for t in thresholds]]))
    print('\nAccuracy quantiles (%) by number of hidden layers')
    qs = [0, 10, 25, 50, 75, 90, 95, 100]; out = []
    for name, sel in [('all', rows)] + [(f'H{h}', [r for r in rows if r['H'] == h]) for h in (0, 1, 2)]:
        if sel: a = [r['acc'] for r in sel]; out.append([name, len(a)] + [f'{q(a, p):.1f}' for p in qs])
    print(table(['group', 'n'] + [f'q{p}' for p in qs], out))
    print('\nBest epoch (the page preselects it)')
    ep = np.array([r['epoch'] for r in rows]); E = max(r['n_ep'] for r in rows)
    print(table(['q10', 'median', 'q90', f'epoch 10-{E}', f'epoch >= {int(0.9 * E)} (still rising)', 'epoch <= 5'],
                [[f'{q(ep, 10):.0f}', f'{q(ep, 50):.0f}', f'{q(ep, 90):.0f}', f'{100 * ((ep >= 10) & (ep <= E)).mean():.0f}%',
                  f'{100 * (ep >= 0.9 * E).mean():.0f}%', f'{100 * (ep <= 5).mean():.0f}%']]))
    print('\nEffect of single settings (median / 90th percentile / best accuracy %, over all runs with that setting)')
    factors = [('activation (H>=1)', lambda r: r['act'] if r['H'] else None), ('weight decay', lambda r: WD[r['wd']]),
               ('learning rate', lambda r: LR[r['lr']]), ('batch size', lambda r: f"b{r['bs']}"),
               ('first-layer nodes (H>=1)', lambda r: r['nodes'][0] if r['H'] else None),
               ('max dropout', lambda r: f"{int(max(r['drop']) * 100)}%")]
    out = []
    for fname, f in factors:
        groups = {}
        for r in rows:
            lv = f(r)
            if lv is not None: groups.setdefault(lv, []).append(r['acc'])
        for lv in sorted(groups, key=str if fname.startswith('activation') or 'rate' in fname or 'decay' in fname else (lambda x: float(str(x).strip('b%')))):
            a = groups[lv]; out.append([fname, lv, len(a), f'{np.median(a):.1f}', f'{q(a, 90):.1f}', f'{max(a):.1f}'])
    print(table(['setting', 'level', 'n', 'median', 'q90', 'best'], out, left=(0, 1)))
    if test:
        have = [r for r in ranked if (ds, r['key']) in test]
        allh = [r for r in rows if (ds, r['key']) in test]
        if allh:
            print(f"\nHidden test scores (top {top} by validation; mean over all runs: val {np.mean([r['acc'] for r in allh]):.1f}% vs test {np.mean([test[(ds, r['key'])] for r in allh]):.1f}%)")
            print(table(['#', 'val %', 'test %', 'val-test'], [[i + 1, f"{r['acc']:.1f}", f"{test[(ds, r['key'])]:.1f}",
                         f"{r['acc'] - test[(ds, r['key'])]:+.1f}"] for i, r in enumerate(have)]))

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', choices=['results', 'deploy'], default='results')
    p.add_argument('--root', default=None); p.add_argument('--private', default='out/private/test_metrics.jsonl')
    p.add_argument('--top', type=int, default=8); p.add_argument('--thresholds', type=float, nargs='+', default=[50, 60, 70, 80, 85, 90])
    p.add_argument('--csv', default=None, help='also write one line per run to this CSV'); a = p.parse_args()
    root = a.root or ('out/results' if a.source == 'results' else 'out/deploy/results')
    rows = load(a.source, root)
    if not rows: raise SystemExit(f'no runs found under {root}')
    test = {}
    if os.path.exists(a.private):
        for line in open(a.private):
            t = json.loads(line); test[(t['ds'], t['key'])] = 100 * t['acc']
    for ds in DS_ORDER:
        sel = [r for r in rows if r['ds'] == ds]
        if sel: report(ds, sel, a.thresholds, a.top, test)
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['dataset', 'key', 'acc', 'f1', 'best_epoch', 'final_acc', 'train_minus_val'])
            for r in rows: w.writerow([r['ds'], r['key'], r['acc'], r['f1'], r['epoch'], r['final'], r['gap']])
        print(f'\nwrote {a.csv}')

if __name__ == '__main__':
    main()
