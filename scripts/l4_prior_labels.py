"""L4.19 fold-local constraints and document-balanced prior-conditioned targets."""

from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from l4_abstain import split
from l4_axis import WIDTH
from l4_axis_fit import SEEDS
from l4_joint import requirements
from l4_ladder import load, prefix
from l4_prefix import feasible_sets
from l4_prior_bank import groups
from l4_ps_encode import data
from l4_repair import verified
from l4_run import check, save

FOLDS = {'a': 'fb', 'b': 'fa', 'next': 'fab'}
STEPS = 120
DRAWS = 4


def read_rows(folder, label):
    return json.loads((folder / f'{label}.json').read_text())


def restrict(rows, ids, size):
    reverse = np.full(size, -1)
    reverse[ids] = np.arange(len(ids))
    result = []
    for row in rows:
        r = row.copy()
        for side in ('positive', 'negative'):
            idx = reverse[row[side]]
            check((idx >= 0).all(), 'Label outside fold')
            r[side] = idx.tolist()
        result.append(r)
    return result


def queries(folder, labels):
    pairs = []
    for j in (0, 1):
        parts = [load(folder, f'{s}{j}') for s in labels]
        pairs.append({k: np.vstack([p[k] for p in parts]) for k in parts[0]})
    return pairs


def constraints(rows, batch, ids, unit):
    local = restrict(rows, ids, batch[0]['base'].shape[1])
    pairs = [requirements(local, q['base'][:, ids] / unit) for q in batch]
    return tuple(np.vstack(t) for t in zip(*pairs, strict=True))


def legal(table, batch, ids, problem, seed, both=False):
    limit, needs = problem
    active = (needs > 0).any(0)
    if both:
        active = (needs > 0).sum(0) == 2
    vocab = sparse.vstack([split(prefix(q, 32), q[str(seed)]) for q in batch],
                          format='csc')
    triples = np.array(list(combinations(range(96), 3)), np.int32)
    for col in np.flatnonzero(active):
        doc = ids[col]
        c = table[str(seed)][doc]
        keys = table['keys'][doc] + WIDTH * (c < 0)
        effect = vocab[:, keys].toarray() / 127. * np.abs(c)
        target = needs[:, col]
        # An upper bound, not an assumption that the two optima coincide.
        best = np.sort(effect[target > 0])[:, -3:].sum(1)
        if (best < target[target > 0] - 1e-6).any():
            continue
        choices, _ = feasible_sets(effect, c != 0, limit[:, col], target, triples)
        if len(choices):
            yield doc, choices, target.max()


def sample(choices, merit, rng, count):
    weights = merit[choices].astype(float).prod(1)
    check((weights > 0).all() and np.isfinite(weights).all(), 'Nonpositive prior')
    idx = rng.choice(len(choices), count, p=weights / weights.sum())
    return rng.permuted(choices[idx], axis=1).astype(np.uint8)


def main(out, name, pin):
    bank, info = verified(name, pin)
    docs, _ = data()
    table = load(bank, 'docs')
    results = {}
    for fold, labels in FOLDS.items():
        rows = [r for label in labels for r in read_rows(bank, label)]
        roots = groups(rows)
        check(len(roots) == (111 if fold == 'next' else 79), 'Folds')
        if fold != 'next':
            check(not roots & groups(read_rows(bank, fold)), 'Panel leakage')
        ids = np.array([i for i, d in enumerate(docs) if d['group'] in roots])
        batch = queries(bank, labels)
        problem = constraints(rows, batch, ids, info['unit'])
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            idx, labels_, counts = [], [], []
            for p, sets, _ in legal(table, batch, ids, problem, seed):
                idx.append(p)
                counts.append(len(sets))
                labels_.append(sample(sets, table['merit'][p], rng, STEPS * DRAWS))
            key = f'{fold}{seed}'
            check(len(idx) > 0 and len(idx) == len(set(idx)), 'Training coverage')
            np.savez(out / f'{key}.npz', ids=idx, sizes=counts, paths=np.stack(labels_))
            results[key] = dict(corpus=len(ids), eligible=len(idx),
                                groups=len({docs[i]['group'] for i in idx}),
                                rare=sum(n <= 100 for n in counts))
            print(key, results[key], flush=True)
    save(out / 'summary.json', dict(source=[name, pin], results=results,
                                    steps=STEPS, draws=DRAWS, folds=FOLDS))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
