"""L1.4 fixed-slate ablation and one-shot evaluation. No online teacher."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest, write_json
from l12_witness import idle
from l13_eval import bootstrap
from l13_scores import D, MIX, SEEDS, SIZE, fixed, metrics, order, unchanged
from l13_train import net, optimize, pair_weights, preferences
from l14_data import DATA, OUT, base, bounds, grades, inputs

ARMS = ('S', 'T', 'X', 'A', 'XA')
STATES = Path('states')


def read_json(name):
    return json.loads((OUT / (name + '.json')).read_text())


def versions():
    code = Path(__file__).parent
    names = ['l14_data.py', 'l14_features.py', 'l14_teacher.py', 'l14_rank.py',
             'l1-4-evidence.md']
    result = {k: digest(code / k) for k in names}
    for name in ('l13_data', 'l13_train', 'l13_scores', 'l13_eval'):
        result[name] = digest(Path(__import__(name).__file__))
    return result


def dataset(split):
    db = inputs()
    ds = base(split)
    features = read_json('features')[split]
    path = DATA / f'{split}-features.npz'
    check(digest(path) == features['sha'] and features['ids'] ==
          digest(DATA / f'{split}-base.npz'), 'Feature binding')
    with np.load(path) as z:
        ds.update(t=z['t'], xtra=z['x'], a=z['a'])
    labels = grades(db, split)
    ideal, total = [], []
    y = np.zeros(ds['ids'].shape)
    seen = {j for i in bounds('fit') for j in db['docs'][i]}
    shared = []
    for n, (i, g) in enumerate(zip(bounds(split), labels)):
        mapping = dict(zip(db['docs'][i], g))
        y[n] = [mapping[j] if j >= 0 else 0. for j in ds['ids'][n]]
        total.append(np.count_nonzero(g))
        ideal.append(sum(w * v for w, v in zip(D[:10], sorted(g, reverse=True))))
        shared.append(bool(seen.intersection(mapping)))
    size = len(labels)
    ds.update(gains=y, total=np.array(total), ideal=np.array(ideal),
              domains=np.repeat('us', size), keys=np.arange(size), shared=np.array(shared))
    return ds


def view(ds, arm):
    check(arm in ARMS, arm)
    return np.concatenate([ds['x'], ds['t'] * int(arm in ('T', 'X', 'XA')),
                           ds['xtra'] * int('X' in arm), ds['a'] * int('A' in arm)], 2)


def conflicts(ds):
    """Choose one pre-label disagreement per list, never using judgments."""
    s, l = ds['x'][:, :, 0], ds['x'][:, :, 1]
    i, j = np.triu_indices(SIZE, 1)
    a, b = s[:, i] - s[:, j], l[:, i] - l[:, j]
    value = np.minimum(abs(a), abs(b)) * (D[i] - D[j])
    value[(a * b >= 0) | (ds['ids'][:, j] < 0)] = 0
    k = value.argmax(1)
    return i[k], j[k], value.max(1) > 0


def direction(ds, score, pairs):
    i, j, valid = pairs
    row = np.arange(len(i))
    gap = ds['gains'][row, i] - ds['gains'][row, j]
    pred = np.sign(score[row, i] - score[row, j])
    keep, flip = valid & (gap > 0), valid & (gap < 0)
    check(keep.any() and flip.any(), 'No direction comparison')
    return float(.5 + .25 * (pred[keep].mean() - pred[flip].mean()))


@torch.inference_mode()
def predict(ds, key, hashes):
    path = STATES / (key + '.pt')
    check(digest(path) == hashes[key], key)
    x = torch.from_numpy(view(ds, key.split('-')[0]))
    model = net(x.shape[2], False)
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return preferences(model.eval(), x, torch.from_numpy(ds['start'])).numpy()


def train(track):
    idle()
    check(not (OUT / 'train.json').exists(), 'Do not retrain')
    torch.backends.cuda.matmul.allow_tf32 = False
    ds = dataset('fit')
    keep = ds['ideal'] > 0
    mask = ds['ids'] >= 0
    weights = pair_weights(ds['gains'], ds['ideal'])
    weights *= mask[:, :, None] & mask[:, None, :]
    cfg = dict(files=versions(), features=digest(OUT / 'features.json'),
               seeds=list(SEEDS), arms=list(ARMS), n=int(keep.sum()))
    bind(OUT / 'config.json', cfg)
    task = None
    if track:
        from clearml import Task
        Task.set_offline(True)
        task = Task.init(project_name='LibEvoke/L1', task_name='L1.4 Evidence',
                         auto_connect_frameworks={'detect_repository': False,
                                                  'pytorch': False, 'matplotlib': False},
                         auto_connect_arg_parser=False,
                         auto_resource_monitoring=False, reuse_last_task_id=False)
        task.connect(cfg.copy())
    states, traces = {}, {}
    try:
        start = time.monotonic()
        for arm in ARMS:
            values = view(ds, arm)
            for seed in SEEDS:
                key = f'{arm}-{seed}'
                model, trace = optimize(values[keep], weights[keep], seed, ds['start'][keep])
                path = STATES / (key + '.pt')
                torch.save(model.state_dict(), path)
                traces[key], states[key] = trace, digest(path)
                if task:
                    for epoch, v in enumerate(trace):
                        task.get_logger().report_scalar(arm, str(seed), v, iteration=epoch)
                print(key, trace[0], trace[-1])
        write_json(OUT / 'train.json', dict(states=states, losses=traces,
                                            seconds=time.monotonic() - start,
                                            peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    finally:
        if task:
            task.close()


def verify_training():
    cfg = read_json('config')
    check(cfg['files'] == versions() and cfg['features'] == digest(OUT / 'features.json'),
          'Experiment changed')
    return read_json('train')['states']


def summarize(ds, arr):
    return arr[ds['ideal'] > 0].mean(0).tolist()


def select():
    hashes = verify_training()
    ds = dataset('tune')
    values = {}
    for arm in ARMS:
        results = [metrics(ds, order(predict(ds, f'{arm}-{s}', hashes), ds['ids']))
                   for s in SEEDS]
        values[arm] = summarize(ds, np.mean(results, 0))[0]
    mixes = [summarize(ds, metrics(ds, fixed(ds, m)))[0] for m in MIX]
    best = max(ARMS[1:], key=values.get)
    choice = dict(arm=best, tune=values, grid=mixes, mix=MIX[int(np.argmax(mixes))],
                  control='S' if values['S'] > max(mixes) else 'fixed',
                  train=digest(OUT / 'train.json'), cfg=digest(OUT / 'config.json'))
    bind(OUT / 'lock.json', choice)
    print(choice)


def summarize_delta(ds, current, ref):
    delta = current - ref
    usable = ds['ideal'] > 0
    out = dict(diff=summarize(ds, delta), ci=bootstrap(ds, delta[:, 0]),
               win=int((delta[usable, 0] > 1.e-9).sum()),
               loss=int((delta[usable, 0] < -1.e-9).sum()))
    for label, mask in [('shared', ds['shared']), ('new', ~ds['shared'])]:
        subset = usable & mask
        if subset.any():
            out[label] = [int(subset.sum()), float(delta[subset, 0].mean())]
    return out


def audit():
    hashes = verify_training()
    lock = read_json('lock')
    check(lock['train'] == digest(OUT / 'train.json')
          and lock['cfg'] == digest(OUT / 'config.json'), 'Lock mismatch')
    check(read_json('teacher')['sha'] == digest(DATA / 'qwen.npy')
          and read_json('teacher-bind')['slate'] == digest(DATA / 'eval-base.npz'),
          'Teacher slate')
    check(not (OUT / 'audit.json').exists(), 'Already evaluated')
    ds = dataset('eval')
    pairs = conflicts(ds)
    i, j, valid = pairs
    rows = np.arange(len(i))
    gap = ds['gains'][rows, i] - ds['gains'][rows, j]
    directions = dict(total=int(valid.sum()), keep=int(((gap > 0) & valid).sum()),
                      flip=int(((gap < 0) & valid).sum()))
    m = lock['mix']
    scores = dict(start=[ds['start']], qwen=[np.load(DATA / 'qwen.npy')])
    scores['fixed'] = [ds['start'] if m == 1 / 6 else
                       (1 - m) * ds['x'][:, :, 0] + m * ds['x'][:, :, 1]]
    for arm in ARMS:
        scores[arm] = [predict(ds, f'{arm}-{s}', hashes) for s in SEEDS]
    results, records, arrays = {}, {}, {}
    for k, group in scores.items():
        runs = [metrics(ds, order(a, ds['ids'])) for a in group]
        arrays[k] = np.stack(group)
        results[k] = np.mean(runs, 0)
        records[k] = dict(metrics=summarize(ds, results[k]),
                          direction=float(np.mean([direction(ds, a, pairs) for a in group])),
                          seeds=[summarize(ds, r)[0] for r in runs])
    control = lock['control']
    target = lock['arm']
    contrasts = {k: summarize_delta(ds, v, results[control]) for k, v in results.items()}
    base = summarize_delta(ds, results[target], results['start'])
    effect = contrasts[target]
    ref = records[control]['seeds']
    passes = dict(effect=effect['diff'][0] >= .003, confidence=effect['ci'][0] > 0.,
                  seeds=all(a > b for a, b in zip(records[target]['seeds'],
                                                  ref if len(ref) > 1 else ref * len(SEEDS))),
                  starting=base['diff'][0] > 0., recall=effect['diff'][1] >= -.005)
    check(np.array_equal(order(ds['start'], ds['ids']), unchanged(ds)), 'Start order')
    np.savez(OUT / 'predictions.npz', ids=ds['ids'], **arrays)
    perf = dict(lock=digest(OUT / 'lock.json'), directions=directions, rows=records,
                vs_control=contrasts, vs_start=base, checks=passes, promote=all(passes.values()),
                included=int((ds['ideal'] > 0).sum()), predictions=digest(OUT / 'predictions.npz'),
                vs_scores={k: summarize_delta(ds, results[k], results['S']) for k in ARMS[1:]})
    write_json(OUT / 'audit.json', perf)
    print(passes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train', 'select', 'audit'])
    parser.add_argument('--clearml', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == 'train':
        train(args.clearml)
    elif args.action == 'select':
        select()
    else:
        audit()
