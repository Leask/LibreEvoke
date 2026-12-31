"""Post hoc accounting of changes in top ten, not new deployable policies."""

from itertools import permutations
import math
from pathlib import Path
import sys

import numpy as np

from l4_abstain import read
from l4_axis_fit import SEEDS
from l4_kp_eval import measure
from l4_ladder import load, prefix
from l4_ladder_readout import top
from l4_prior_audit import interval
from l4_prior_final import sources
from l4_prior_labels import constraints, legal, queries, read_rows
from l4_repair import verified
from l4_run import check, save


def partition(rows, safe):
    parts = np.full((len(rows), len(safe)), 3, np.int8)
    for i, r in enumerate(rows):
        pos = r['positive']
        parts[i, pos] = np.where(safe[pos], 0, 1)
        parts[i, r['negative']] = 2
    return parts


def shapley(values):
    check(len(values) == 16, 'Four component subsets')
    effects = np.zeros((len(values[0]), 4))
    for order in permutations(range(4)):
        mask = 0
        for group in order:
            nxt = mask | (1 << group)
            effects[:, group] += values[nxt] - values[mask]
            mask = nxt
    effects /= math.factorial(4)
    check(np.allclose(effects.sum(1), values[15] - values[0], atol=1e-12,
                      rtol=0.), 'Accounting')
    return effects


def attribution(rows, part, ref, actual):
    values = []
    for mask in range(16):
        mix = np.where((1 << part) & mask, actual, ref)
        scores = measure(mix, rows)[:, 0].reshape(-1, 3)[:, :2].mean(1)
        values.append(scores)
    return shapley(values)


def readout(table, q, unit, seed, paths, mode, model):
    code = top(table[str(seed)], paths[model])
    if mode == 'gate':
        code *= table[f'E{seed}'][:, None]
    change, _, _ = read(prefix(q, 32), prefix(table, 96), q[str(seed)], code, unit)
    return q['base'] + change


def changes(table, folder, fit, label, unit, seed):
    batch = queries(folder, [label])
    rows = read_rows(folder, label)
    ids = np.arange(len(table['keys']))
    problem = constraints(rows, batch, ids, unit)
    safe = np.zeros(len(ids), bool)
    for p, _, _ in legal(table, batch, ids, problem, seed, both=True):
        safe[p] = True
    part = partition(rows, safe)
    paths = load(fit, f'{label}{seed}')
    result = {}
    for mode in ('gate', 'full'):
        for q in batch:
            c = readout(table, q, unit, seed, paths, mode, 'C')
            for ref in (('G',) if mode == 'gate' else ('S', 'R', 'X')):
                baseline = readout(table, q, unit, seed, paths, mode, ref)
                delta = attribution(rows, part, baseline, c)
                result.setdefault(mode + ref, []).append(delta)
    return {k: np.mean(v, axis=0) for k, v in result.items()}


def audit_group(panels, bank, fresh, table, unit, fit, probes, raw, out):
    pieces, losses = [], []
    offset = 0
    for label in panels:
        folder = fresh if label == 'next' else bank
        data = load(raw, f'family_{label}')
        total = len(data['safe'])
        cases = []
        for seed in SEEDS:
            sample = load(probes, f'{label}{seed}')
            for j, owner in enumerate(sample['owners']):
                diff = np.stack([sample['C'][j] - sample[k][j] for k in 'XRS'])
                losses.append((offset + owner, diff))
            cases.append(changes(table, folder, fit, label, unit, seed))
        joined = {k: np.mean([item[k] for item in cases], axis=0) for k in cases[0]}
        for k, v in joined.items():
            expected = data[k[:-1] + 'C'][:, 0] - data[k][:, 0]
            check(np.allclose(v.sum(1), expected, atol=1e-12, rtol=0.), 'Endpoint')
        pieces.append(joined)
        offset += total
        np.savez(out / f'change_{label}.npz', **joined)
    size = sum(len(group['fullS']) for group in pieces)
    draws = np.random.default_rng(41961).integers(size, size=(10000, size))
    stats = {}
    for k in pieces[0]:
        v = np.vstack([item[k] for item in pieces])
        delta = v.sum(1)
        stats[k] = dict(parts=[interval(column, draws) for column in v.T],
                        wins=int((delta > 1e-12).sum()), lost=int((delta < -1e-12).sum()),
                        largest=[float(delta.min()), float(delta.max())])
    owners, arrays = zip(*losses, strict=True)
    weights = np.bincount(owners, minlength=size)
    for ref, values in zip('XRS', np.stack(arrays).transpose(1, 2, 3, 0), strict=True):
        stats[ref] = [[interval(np.bincount(owners, v, minlength=size), draws, weights)
                       for v in step] for step in values]
    return stats


def main(out, name, pin):
    probes, meta = verified(name, pin)
    final, report = verified(*meta['source'])
    fresh, fit, bank, unit = sources(*report['source'])
    _, info = verified(*report['source'])
    cv, _ = verified(*info['source'])
    table = load(bank, 'docs')
    results = {key: audit_group(panels, bank, fresh, table, unit, fit, probes, raw, out)
               for key, panels, raw in [('next', ['next'], final), ('cv', ['a', 'b'], cv)]}
    save(out / 'summary.json', dict(source=[name, pin], results=results))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
