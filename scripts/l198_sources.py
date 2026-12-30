"""Block-specific exposure controls for fixed held-out products."""

from hashlib import sha256

import numpy as np

from l1_encode import check
from l123_bias import balance
from l196_scaleaudit import record

SEEDS = (19801, 19802, 19803)


def sample(ids, groups, size, seed):
    check(len(ids) == len(np.unique(ids)), 'Repeated edge')
    _, inverse, counts = np.unique(groups[ids], return_inverse=True, return_counts=True)
    check(0 < len(counts) <= size <= len(ids), 'Sample size')
    if len(ids) == size:
        return np.sort(ids)
    spare = len(ids) - len(counts)
    quotient, residue = np.divmod((size - len(counts)) * (counts - 1), spare)
    take = quotient + 1
    missing = size - int(take.sum())
    take[np.argsort(-residue, kind='stable')[:missing]] += 1
    check(np.all((take >= 1) & (take <= counts)), 'Stratification')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    order = order[np.argsort(inverse[order], kind='stable')]
    rank = np.arange(len(ids)) - np.repeat(counts.cumsum() - counts, counts)
    chosen = ids[order[rank < take[inverse[order]]]]
    check(len(chosen) == size, 'Budget')
    return np.sort(chosen)


def panels(db, fold, seeds):
    ix = db['ordinary']
    block = db['block'][ix[:, 0]]
    group = db['group'][ix[:, 0]]
    check(np.array_equal(block, db['block'][ix[:, 1]]), 'Block crossing')
    full = np.flatnonzero(block != fold)
    check(len(full) > 0, 'Empty train')
    yield 'full', full
    if fold == 0:
        for i, seed in enumerate(seeds):
            for key, fraction in [('quarter', 4), ('half', 2)]:
                yield key + str(i), sample(full, group, len(full) // fraction, seed)
        return
    other = full[block[full] != 0]
    large = full[block[full] == 0]
    yield 'other', other
    for i, seed in enumerate(seeds):
        yield 'large' + str(i), sample(large, group, len(other), seed)
        yield 'mix' + str(i), sample(full, group, len(other), seed)


def info(db, keys, ids, fold):
    ix = db['ordinary'][ids]
    check(not (db['block'][ix] == fold).any(), 'Target exposure')
    return dict(edges=len(ix), queries=len(np.unique(keys[ix[:, 0], 0])),
                products=len(np.unique(keys[ix, 1])), groups=len(np.unique(db['group'][ix[:, 0]])),
                draw=sha256(ids.astype('<i8').tobytes()).hexdigest())


def summary(db, paired, scores, held):
    table = {}
    for k, ix in [('dual', db['dual']), ('ordinary', db['ordinary']), ('agree', paired['agree'][0])]:
        rows = ix[held[ix[:, 0]]]
        check(held[rows].all(), 'Mixed targets')
        group = db['group'][rows[:, 0]]
        mass = balance(group)
        table[k] = dict(n=len(rows), groups=len(np.unique(group)),
                        arms={a: record(v, rows, mass).tolist() for a, v in scores.items()})
    return table
