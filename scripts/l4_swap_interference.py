"""L4.20 post hoc count-matched ablations, no policy selection."""

from pathlib import Path
import sys

import numpy as np

from l4_ladder import load
from l4_prior_audit import interval
from l4_repair import verified
from l4_run import check, save
from l4_swap import EPS, ROLES, SEEDS, inputs, matches, panel, replay
from l4_swap_fit import FOLDS, reserve
from l4_swap_joint import (conflicts, disjoint, guard, joint, replace, subset)


DRAWS = 128
ARMS = ('control', 'count', 'query', 'atom', 'uniform')


def masks(t, seed, moves, control, model, qs, rng):
    d = moves[0]
    score = model['score'][d]
    hot = np.hstack([conflicts(q, t, seed, moves) for q in qs])
    signed = t['keys'] + 32768 * (t[str(seed)] < 0)
    slots = t[f'S{seed}']
    actual = reserve(signed, slots, moves, hot, score)
    check(np.array_equal(d[actual], control[0]), 'Packing drift')
    budget = int(actual.sum())

    def cap(keep):
        order = np.argsort(-score, kind='stable')
        take = np.zeros(len(d), bool)
        take[order[keep[order]][:budget]] = True
        return take

    query = disjoint(hot, score)
    atom = reserve(signed, slots, moves, hot[:, :0], score)
    random = np.zeros((DRAWS, len(d)), bool)
    for draw in random:
        draw[rng.choice(len(d), size=budget, replace=False)] = True
    return np.vstack((actual, cap(np.ones(len(d), bool)), cap(query),
                      cap(atom), random))


def readings(row, x, y, docs, keep):
    """Reinsert the changed columns then read exact positive ranks per mask."""
    p, n = (np.array(row[k], int) for k in ('positive', 'negative'))
    z = np.broadcast_to(x, (len(keep), len(x))).copy()
    z[:, docs] = np.where(keep, y[docs], x[docs])
    rank = np.argsort(-z, kind='stable').argsort()[:, p] + 1
    disc = 1. / np.log2(1 + rank)
    ideal = (1. / np.log2(2 + np.arange(min(len(p), 10)))).sum()
    gain = (disc * (rank <= 10)).sum(1) / ideal
    won = x[p, None] > x[n]
    lost = won & (z[:, p, None] <= z[:, None, n])
    return gain, lost.sum((1, 2))


def batch(rows, x, y, docs, keep):
    """Collapsed identical masks per query; untouched documents still rank."""
    metrics, losses = [], []
    for row, s, t in zip(rows, x, y, strict=True):
        ids = np.flatnonzero(s[docs] != t[docs])
        if not len(ids):
            metrics.append(np.zeros(len(keep)))
            losses.append(np.zeros(len(keep), int))
            continue
        bits, idx = np.unique(keep[:, ids], axis=0, return_inverse=True)
        baseline = np.zeros((1, len(ids)), bool)
        values, lost = readings(row, s, t, docs[ids], np.vstack((baseline, bits)))
        metrics.append(values[1:][idx] - values[0])
        losses.append(lost[1:][idx])
    family = np.array(metrics).reshape(2, -1, 2, len(keep)).mean((0, 2))
    return family.T, np.sum(losses, axis=0)


def audit(t, seed, unit, rows, q, qs, model, m, choices, ref, rng):
    moves = tuple(choices['eligible'])
    keep = masks(t, seed, moves, choices['control'], model, qs, rng)
    slots = t[f'S{seed}']
    x, work = replay(q, t, seed, unit, slots)
    y, all_work = replay(q, t, seed, unit, replace(slots, moves))
    family, losses = batch(rows, x, y, moves[0], keep)
    net = sum(m[k] for k in ROLES)
    isolated = keep @ net[moves] / len(rows)
    single = keep @ m['loss'][moves]
    # Both non-zero terms cost one visit even if the scores differ.
    query, keys, _ = matches(q, t, seed)
    d, k, a = moves
    old = slots[d, k]
    inc = (query[:, keys[d, a]].sign() - query[:, keys[d, old]].sign()).toarray()
    check(np.array_equal(work + inc.sum(1), all_work), 'All-visit drift')
    extra = keep @ inc.sum(0)
    check(abs(ref['gain'] - family[0].mean()) < EPS and
          ref['loss'] == losses[0] and ref['extra'] == extra[0],
          'Joint replay mismatch')
    oracle = tuple(choices['forced'])
    ok = guard(m)[oracle] & (net[oracle] > EPS)
    result, _ = joint(rows, q, t, seed, unit, m, subset(oracle, ok))
    stats = dict(ceiling=result)
    for i, key in enumerate(ARMS):
        ix = slice(i, None) if key == 'uniform' else slice(i, i + 1)
        stats[key] = dict(count=float(keep[ix].sum(1).mean()),
                          joint=float(family[ix].mean()), loss=float(losses[ix].mean()),
                          isolated=float(isolated[ix].mean()),
                          single=float(single[ix].mean()), extra=float(extra[ix].mean()))
    return stats, family


def main(out, name, pin):
    _, readout = verified(name, pin)
    locked, log = verified(*readout['source'])
    fit, info = verified(*log['source'])
    _, oracle = verified(*info['source'])
    src, meta = verified(*oracle['source'])
    t, unit, bank, latest = inputs(*meta['source'])
    stats, folds = {}, []
    rng = np.random.default_rng(4201)
    for label, (train, _) in FOLDS.items():
        rows, q = panel(bank, latest, label)
        qs = [panel(bank, latest, key)[1] for key in train]
        family = []
        for seed in SEEDS:
            tag = f'{label}{seed}'
            stats[tag], result = audit(
                t, seed, unit, rows, q, qs, load(fit, tag), load(src, tag),
                load(locked, tag), readout['stats'][tag]['control'], rng)
            family.append(result)
            print(tag, flush=True)
        folds.append(np.mean(family, axis=0))
    data = np.hstack(folds)
    np.savez(out / 'deltas.npz', values=data)
    draws = np.random.default_rng(420).integers(96, size=(10000, 96))
    paired = {k: interval(data[0] - (data[i:].mean(0) if k == 'uniform' else data[i]),
                          draws) for i, k in enumerate(ARMS) if i}
    save(out / 'summary.json', dict(source=[name, pin], stats=stats, paired=paired))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
