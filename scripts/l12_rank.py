"""L1.2: fixed-pool training and frozen, paired ranking audit."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from l1_encode import bind, check, digest, write_json
from l11_metrics import SEEDS, interval, macro
from l12_features import zscore
from l12_witness import DATA, idle

OUT = Path('results')
STATES = Path('states')
VIEWS = ('P', 'W', 'M', 'WM')
LOSSES = ('labels', 'center', 'protected')
EPOCHS, BATCH = 8, 32
BASES = ('raw', 'blend')


def read(split):
    path = DATA / (split + '.npz')
    meta = json.loads((OUT / ('features-' + split + '.json')).read_text())
    check(digest(path) == meta['path'], 'Feature checksum')
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    check((np.diff(np.sort(d['ids'], axis=1), axis=1) > 0).all(), 'Duplicate candidate')
    check((np.diff(d['raw'], axis=1) <= 0).all(), 'Candidate order')
    return d


def inputs(d, view):
    check(view in VIEWS, view)
    return np.concatenate([d['p'], d['w'] * int('W' in view),
                           d['m'] * int('M' in view)], axis=-1)


class Ranker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, base):
        return base + 1.5 * self.net(features).squeeze(-1).tanh()


def centered(x):
    return x - x.mean(1, keepdim=True)


def gap(x):
    return x[:, :, None] - x[:, None, :]


def objective(kind, score, base, teacher, labels):
    if kind == 'center':
        return (centered(score - teacher) ** 2).mean()
    counts = labels.sum(1)
    ce = -(F.log_softmax(2 * score, dim=1) * labels).sum(1)
    ce = (ce / counts.clamp(min=1)).sum() / (counts > 0).sum().clamp(min=1)
    if kind == 'labels':
        return ce
    check(kind == 'protected', kind)
    head = torch.zeros_like(labels)
    for ref in (teacher, base):
        head.scatter_(1, ref.argsort(dim=1, descending=True, stable=True)[:, :10], True)
    conflict = gap(labels.float()) * gap(teacher) < 0
    weight = .1 + .9 * (head[:, :, None] | head[:, None, :]).float()
    weight = weight.masked_fill(conflict, 0.)
    weight.diagonal(dim1=1, dim2=2).zero_()
    residual = gap(score - teacher)
    match = (weight * residual.square()).sum() / weight.sum().clamp(min=1)
    protected = labels[:, :, None] & ~labels[:, None, :] & (gap(base) > 0)
    hinge = F.relu(gap(base).clamp(max=.5) - gap(score))
    damage = (hinge * protected).sum() / protected.sum().clamp(min=1)
    return ce + .25 * match + damage


def train_one(d, seed, view, kind, task):
    name = f'{view}-{kind}'
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, base, teacher, labels = [torch.as_tensor(a, device='cuda') for a in (
        inputs(d, view), d['base'], zscore(d['teacher']).astype('f'), d['y'] > 0)]
    model = Ranker(x.size(-1)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    trace = []
    for epoch in range(EPOCHS):
        history = []
        order = rng.permutation(len(x))
        for start in range(0, len(x), BATCH):
            ix = torch.as_tensor(order[start:start + BATCH], device='cuda')
            prediction = model(x[ix], base[ix])
            loss = objective(kind, prediction, base[ix], teacher[ix], labels[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append(loss.detach())
        value = torch.stack(history).mean().item()
        check(np.isfinite(value), 'Non-finite loss')
        trace.append(value)
        if task:
            task.get_logger().report_scalar(name, str(seed), value, iteration=epoch)
    path = STATES / f'{seed}-{name}.pt'
    torch.save(model.cpu().state_dict(), path)
    print(seed, name, round(trace[0], 5), round(trace[-1], 5))
    return dict(loss=trace, sha256=digest(path))


def train(track):
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    d = read('fit')
    check(len(d['y']) == 1536, 'FIT only')
    config = dict(seeds=list(SEEDS), epochs=EPOCHS, batch=BATCH, views=list(VIEWS),
                  losses=list(LOSSES), fit=digest(DATA / 'fit.npz'),
                  files={k: digest(Path(__file__).with_name(k)) for k in [
                      'l12_rank.py', 'l12_features.py', 'l12_witness.py', 'l1-2-rank.md']})
    bind(OUT / 'config.json', config)
    check(not (OUT / 'train.json').exists(), 'Already trained')
    task = None
    if track:
        from clearml import Task
        Task.set_offline(True)
        task = Task.init(project_name='LibEvoke/L1', task_name='L1.2 witness FIT',
                         auto_connect_frameworks=False, auto_connect_arg_parser=False,
                         auto_resource_monitoring=False, reuse_last_task_id=False)
        task.connect(config.copy())
    results = {}
    start = time.perf_counter()
    try:
        for seed in SEEDS:
            for view in VIEWS:
                for kind in LOSSES:
                    key = f'{seed}-{view}-{kind}'
                    results[key] = train_one(d, seed, view, kind, task)
        write_json(OUT / 'train.json', dict(
            arms=results, seconds=time.perf_counter() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    except Exception:
        if task:
            task.mark_failed()
        raise
    finally:
        if task:
            task.close()


def measures(d, score):
    check(np.isfinite(score).all() and score.shape == d['ids'].shape, 'Invalid score')
    order = np.lexsort((d['ids'], -score), axis=1)
    ranked = np.take_along_axis(d['y'], order, axis=1)
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = d['ideal'] @ discount
    total = np.maximum(d['total'], 1)
    metrics = dict(ndcg=(ranked[:, :10] @ discount) / np.maximum(ideal, 1.),
                   r10=(ranked[:, :10] > 0).sum(1) / total,
                   r100=(ranked > 0).sum(1) / total,
                   exact10=(ranked[:, :10] == 3).sum(1) / np.maximum(1, d['exact']),
                   same1=(order[:, 0] == 0).astype(float),
                   overlap=(order[:, :10] < 10).mean(1))
    if 'teacher' not in d:
        judged = np.take_along_axis(d['judged'], order[:, :10], 1)
        metrics['judged10'] = judged.mean(1)
    return metrics


def average(d, m):
    res = {}
    for key, v in m.items():
        keep = (d['exact'] if key == 'exact10' else d['total']) > 0
        if keep.any():
            res[key] = macro(v[keep], d['domain'][keep])
    return res


@torch.inference_mode()
def predict(d, name, seed, benchmark=False):
    config = json.loads((OUT / 'train.json').read_text())
    key = f'{seed}-{name}'
    path = STATES / (key + '.pt')
    check(digest(path) == config['arms'][key]['sha256'], key)
    x = torch.from_numpy(inputs(d, name.split('-')[0]))
    base = torch.from_numpy(d['base'])
    model = Ranker(x.size(-1))
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    model.eval()
    scores = model(x, base).numpy()
    if benchmark:
        costs = []
        for i in range(len(x)):
            then = time.perf_counter_ns()
            model(x[i], base[i])
            costs.append((time.perf_counter_ns() - then) / 1000)
        return np.percentile(costs, [50, 95]).tolist()
    return scores


def panel_results(d, arms):
    runs, rows = {}, {}
    for name in (*BASES, 'teacher', 'oracle'):
        if name != 'oracle' and name not in d:
            continue
        m = measures(d, d['y'] if name == 'oracle' else d[name])
        runs[name] = m
        rows[name] = average(d, m)
    for name in arms:
        results = [measures(d, predict(d, name, seed)) for seed in SEEDS]
        runs[name] = {k: np.mean([r[k] for r in results], 0) for k in results[0]}
        rows[name] = dict(**average(d, runs[name]), seeds=[average(d, m) for m in results])
    return rows, runs


def lock():
    arms = [f'{v}-{k}' for v in VIEWS for k in LOSSES]
    d = read('tune')
    rows, _ = panel_results(d, arms)
    base = max(BASES, key=lambda k: rows[k]['ndcg'])
    arm = min((k for k in arms if 'M' not in k.split('-')[0]),
              key=lambda k: (-rows[k]['ndcg'], k))
    frozen = dict(arm=arm, base=base, tune=rows, data=digest(DATA / 'tune.npz'),
                  train=digest(OUT / 'train.json'), source=digest(Path(__file__)))
    bind(OUT / 'lock.json', frozen)
    print('Selected', arm, rows[arm]['ndcg'], 'vs', base, rows[base]['ndcg'])


def audit(split, frozen):
    d = read(split)
    name, base = frozen['arm'], frozen['base']
    rows, runs = panel_results(d, [name])
    keep = d['total'] > 0
    domain = d['domain'][keep]
    ref = runs[base]['ndcg']
    delta = runs[name]['ndcg'] - ref
    check(np.allclose(runs['raw']['r100'], runs[name]['r100'], atol=1.e-12),
          'Recall change')
    meta = json.loads((OUT / f'features-{split}.json').read_text())
    result = dict(
        rows=rows, included=int(keep.sum()), excluded=int((~keep).sum()),
        missing=int(((d['y'].max(1) == 0) & keep).sum()),
        gain=macro(delta[keep], domain), ci=interval(delta[keep], domain),
        vs_raw=macro((runs[name]['ndcg'] - runs['raw']['ndcg'])[keep], domain),
        gain10=rows[name]['r10'] - rows[base]['r10'],
        win=int((delta[keep] > 1.e-8).sum()), loss=int((delta[keep] < -1.e-8).sum()),
        by_domain={str(k): float(delta[keep][domain == k].mean()) for k in np.unique(domain)},
        forward_us=predict(d, name, SEEDS[0], True), features=meta,
        extra_bytes=meta['max_bytes'] if name.startswith('W-') else 0,
    )
    if 'teacher' in runs:
        teacher_delta = runs['teacher']['ndcg'] - ref
        for key, mask in [('teacher_better', teacher_delta > 1.e-8),
                          ('teacher_worse', teacher_delta < -1.e-8),
                          ('teacher_same', np.abs(teacher_delta) <= 1.e-8)]:
            mask = mask & keep
            result[key] = dict(n=int(mask.sum()), change_sum=float(delta[mask].sum()),
                               teacher_sum=float(teacher_delta[mask].sum()))
    np.savez(OUT / (split + '-pairs.npz'), domain=d['domain'], keep=keep,
             **{k: m['ndcg'] for k, m in runs.items()})
    return result


def gate(results, name, base):
    f = results['fresh']
    return dict(fresh_gain=f['gain'] >= .003, ci=f['ci'][0] > 0,
                seeds=all(m['ndcg'] > f['rows'][base]['ndcg'] for m in f['rows'][name]['seeds']),
                retention=all(results[k]['gain'] >= -.002 for k in ('dev', 'wands')),
                recall=all(m['gain10'] >= -.005 for m in results.values()),
                storage=all(m['extra_bytes'] <= 768 for m in results.values()))


def evaluate():
    frozen = json.loads((OUT / 'lock.json').read_text())
    check(frozen['train'] == digest(OUT / 'train.json')
          and frozen['source'] == digest(Path(__file__)), 'Changed after selection')
    results = {split: audit(split, frozen) for split in ('dev', 'fresh', 'wands')}
    checks = gate(results, frozen['arm'], frozen['base'])
    write_json(OUT / 'audit.json', dict(
        results=results, checks=checks, promote=all(checks.values()),
        selection=digest(OUT / 'lock.json')))
    print(checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train', 'select', 'evaluate'])
    parser.add_argument('--clearml', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == 'train':
        train(args.clearml)
    elif args.action == 'select':
        lock()
    else:
        evaluate()
