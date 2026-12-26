"""Lock calibration choices, audit selective ranking and compare equal coverage."""

import argparse
import json
import time

import numpy as np
import torch

from l1_encode import bind, check, digest, write_json
from l13_data import OUT
from l13_scores import MIX, SEEDS, fixed, mean, metrics, read, unchanged
from l13_train import infer, load, versions

LAMBDAS = (1, 2)
LEGACY = ('dev', 'fresh', 'wands')


def select(ds, ranking, pred, risk):
    switch = pred[:, 0] > risk * pred[:, 1]
    return np.where(switch[:, None], ranking, unchanged(ds)), switch


def bootstrap(ds, delta):
    """Resample whole query groups, with domain macro weighting."""
    rng = np.random.default_rng(1301)
    samples = []
    for domain in np.unique(ds['domains']):
        take = (ds['domains'] == domain) & (ds['ideal'] > 0)
        _, ids = np.unique(ds['keys'][take], return_inverse=True)
        size = np.bincount(ids)
        total = np.bincount(ids, weights=delta[take])
        draws = []
        for _ in range(40):
            ix = rng.integers(len(size), size=(100, len(size)))
            draws.extend(total[ix].sum(1) / size[ix].sum(1))
        samples.append(draws)
    return np.quantile(np.mean(samples, axis=0), [.025, .975]).tolist()


def predict(ds, models):
    return [infer(model, ds['x'], ds['start'], ds['ids']) for model in models]


def calibrate(tune, preds):
    mix = [float(mean(tune, metrics(tune, fixed(tune, w)))[0]) for w in MIX]
    index = int(np.argmax(mix))
    always = np.mean([metrics(tune, r) for r, _ in preds], axis=0)
    always_ndcg = float(mean(tune, always)[0])
    gates = {}
    for k in LAMBDAS:
        values = [metrics(tune, select(tune, r, p, k)[0]) for r, p in preds]
        gates[k] = float(mean(tune, np.mean(values, axis=0))[0])
    return dict(mix=MIX[index], mix_grid=mix, always=always_ndcg,
                comparator='always' if always_ndcg > mix[index] else 'fixed',
                gates={str(k): v for k, v in gates.items()},
                risk=max(LAMBDAS, key=lambda k: (gates[k], k)))


def compare(ds, matrix, ref):
    diff = matrix - ref
    valid = ds['ideal'] > 0
    effect, recall = mean(ds, diff)
    return dict(gain=float(effect), r10_delta=float(recall), ci=bootstrap(ds, diff[:, 0]),
                better=int((diff[valid, 0] > 1.e-9).sum()),
                worse=int((diff[valid, 0] < -1.e-9).sum()))


def benchmark(ds, model):
    # Single request at a time with scores and proposal inputs already in RAM.
    latency = []
    for i in range(min(len(ds['x']), 512)):
        a = time.perf_counter_ns()
        infer(model, ds['x'][i:i + 1], ds['start'][i:i + 1], ds['ids'][i:i + 1])
        latency.append((time.perf_counter_ns() - a) / 1000)
    return np.percentile(latency, [50, 95]).tolist()


def audit(name, ds, lock, models):
    base = metrics(ds, unchanged(ds))
    valid = ds['ideal'] > 0
    fixed_score = metrics(ds, fixed(ds, lock['mix']))
    blocks, seed_results = [], []
    archive = dict(ids=ds['ids'], keys=ds['keys'], valid=valid,
                   base=base, fixed=fixed_score)
    for seed, (ranking, pred) in zip(SEEDS, predict(ds, models)):
        new_order, switch = select(ds, ranking, pred, lock['risk'])
        gate = metrics(ds, new_order)
        always = metrics(ds, ranking)
        rate = float(switch[valid].mean())
        # Exact expectation for uniformly selecting m of n queries.
        random = base + rate * (always - base)
        ref = always if lock['comparator'] == 'always' else fixed_score
        delta = always[:, 0] - base[:, 0]
        oracle = np.maximum(delta, 0.)
        blocks.append([gate, always, random, np.column_stack([oracle, np.minimum(delta, 0.)]),
                       np.column_stack([oracle * switch, np.minimum(delta, 0.) * switch])])
        seed_results.append(dict(seed=seed, coverage=rate, ndcg=float(mean(ds, gate)[0]),
                                 vs_static=float(mean(ds, gate - ref)[0]),
                                 always=float(mean(ds, always)[0]),
                                 changed=float((new_order[valid, :10] != np.arange(10)).any(1).mean())))
        archive[f'gate_{seed}'] = gate
        archive[f'order_{seed}'] = new_order
        archive[f'proposal_{seed}'] = ranking
        archive[f'pred_{seed}'] = pred
    gate, always, random, extrema, actual = np.mean(blocks, axis=0)
    tables = dict(base=base, fixed=fixed_score, always=always, random=random, gate=gate)
    ref = tables[lock['comparator']]
    np.savez(OUT / f'{name}-audit.npz', **archive)
    return dict(n=int(valid.sum()), excluded=int((~valid).sum()), seeds=seed_results,
                means={k: mean(ds, v).tolist() for k, v in tables.items()},
                vs_static=compare(ds, gate, ref), vs_random=compare(ds, gate, random),
                vs_base=compare(ds, gate, base), vs_always=compare(ds, gate, always),
                vs_fixed=compare(ds, gate, fixed_score),
                potential=mean(ds, extrema).tolist(), realized=mean(ds, actual).tolist(),
                cpu_us=benchmark(ds, models[0]))


def decision(results):
    hold = results['hold']
    return dict(effect=hold['vs_static']['gain'] >= .002, ci=hold['vs_static']['ci'][0] > 0,
                seeds=all(s['vs_static'] > 0 for s in hold['seeds']),
                coverage=hold['vs_random']['gain'] > 0,
                recall=hold['vs_static']['r10_delta'] >= -.005,
                transfer=float(np.mean([results[k]['vs_base']['gain'] for k in LEGACY])) >= -.002)


def main(action):
    torch.set_num_threads(1)
    config = json.loads((OUT / 'config.json').read_text())
    check(config['files'] == versions(), 'Changed training or scoring code')
    models = [load(seed) for seed in SEEDS]
    locks = OUT / 'lock.json'
    if action == 'select':
        ds = read('tune')
        fit = read('fit')
        check(set(ds['keys']).isdisjoint(fit['keys']), 'Group overlap')
        choice = calibrate(ds, predict(ds, models))
        choice['training'] = digest(OUT / 'train.json')
        choice['data'] = digest(OUT / 'data.json')
        bind(locks, choice)
        print(choice)
    else:
        lock = json.loads(locks.read_text())
        check(lock['training'] == digest(OUT / 'train.json')
              and lock['data'] == digest(OUT / 'data.json'), 'Bad lock')
        hold = read('hold')
        for split in ('fit', 'tune'):
            check(set(hold['keys']).isdisjoint(read(split)['keys']), 'Holdout overlap')
        results = {'hold': audit('hold', hold, lock, models)}
        for name in LEGACY:
            results[name] = audit(name, read(name), lock, models)
        checks = decision(results)
        write_json(OUT / 'audit.json', dict(results=results, checks=checks,
                                            lock=digest(locks), promote=all(checks.values())))
        print(checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['select', 'audit'])
    main(parser.parse_args().action)
