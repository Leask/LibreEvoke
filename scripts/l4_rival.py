"""Nested rank attribution: distinguish an unjudged rival's relation to the intent."""

from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

from l4_disagreement import BANK, QUERIES, REFERENCE, ROUTES, judgments, rank_map
from l4_kp_encode import parent
from l4_kp_eval import collection, frozen, measure
from l4_rank_burden import bootstrap, burden, decompose, gain
from l4_run import ROOT, check, save, sha, verify
from l4_score import encoded


NAMES = ('low', 'same', 'opposite', 'outside')
PATHS = [order for u in permutations((1, 2, 3)) for order in ((0, *u), (*u, 0))]


def categories(row, docs):
    unknown, same = judgments(row, docs)
    opposite = [j for j in unknown if docs[j]['topic'] == row['topic']
                and docs[j]['side'] != row['side']]
    outside = [j for j in unknown if docs[j]['topic'] != row['topic']]
    ids = [row['negative'], same, opposite, outside]
    check(sum(map(len, ids)) + len(row['positive']) == len(docs), 'Partition')
    return ids


def displacement(rank, row, ids):
    return np.stack([burden(rank, row['positive'], group)[0] for group in ids])


def attribute(first, second):
    # The three unknown causes move as a block relative to known lower grades.
    parts = np.zeros((4, 2))
    for order in PATHS:
        active = second.copy()
        last = gain(active[0], active[1:].sum(0))
        for k in order:
            active[k] = first[k]
            new = gain(active[0], active[1:].sum(0))
            parts[k] += new - last
            last = new
    return parts / len(PATHS)


def compare(left, right, rows, subsets):
    pieces = []
    effects = []
    for a, b, row, ids in zip(left, right, rows, subsets, strict=True):
        ref = decompose(a, b, row)
        parts = attribute(displacement(a, row, ids), displacement(b, row, ids))
        check(np.allclose(np.r_[parts.sum(0), parts[0], parts[1:].sum(0)], ref[:6],
                          rtol=0, atol=1e-12), 'Nested attribution')
        pieces.append(parts)
        effects.append(ref)
    result = bootstrap(rows, np.array(effects))
    for group, part in zip(NAMES, np.moveaxis(pieces, 1, 0), strict=True):
        # Reuse the identical group draws; only the first two columns are needed.
        stats = bootstrap(rows, np.pad(part, ((0, 0), (0, 5))))
        for metric in ('n10', 'r100'):
            result[group + '_' + metric] = stats[metric]
    return result


def composition(ranks, rows, subsets):
    keys = ('positive', *NAMES)
    grid = [[int((rank[ids] < 10).sum()) for ids in [r['positive'], *groups]]
            for rank, r, groups in zip(ranks, rows, subsets, strict=True)]
    check(np.all(np.sum(grid, axis=1) == 10), 'Top ten coverage')
    return dict(zip(keys, np.sum(grid, axis=0).tolist(), strict=True))


def main(out, pin):
    prior = verify(ROOT / 'runs/j03', pin)
    for old in (prior.parent / 'src').glob('*.py'):
        check(sha(old) == sha(Path(__file__).with_name(old.name)), 'Changed source')
    dense_pin, _ = json.loads((prior.parent / 'exit.json').read_text())['args']
    dense = verify(ROOT / 'runs/j01', dense_pin)
    docs, panel, *_ = collection(True)
    idx = [i for i, r in enumerate(panel) if not r['dev']]
    rows = [panel[i] for i in idx]
    check(len(rows) == 137 and len(docs) == 5583, 'Panel')
    qs, *_ = parent('g05', QUERIES, 'allq')
    bank, *_ = parent('g04', BANK, 'bank')
    q = encoded(qs, 'query', [r['query'] for r in panel])
    d = encoded(bank, 'document', [r['text'] for r in docs])
    scores, *_ = frozen(docs, rows, {k: v[idx] for k, v in q.items()}, d)
    orders = {k: np.argsort(-s, axis=1, kind='stable') for k, s in scores.items()}
    orders['dense'] = np.load(dense / 'order.npy', allow_pickle=False)
    ranks = rank_map(orders, (len(rows), len(docs)))
    reference = verify(ROOT / 'runs/i05', REFERENCE)
    with np.load(reference / 'metrics.npz', allow_pickle=False) as ref:
        for k in ROUTES:
            check(np.array_equal(measure(-ranks[k], rows), ref[k]), 'Rank drift')
    groups = [categories(r, docs) for r in rows]
    effects = {k: compare(ranks['F'], ranks[k], rows, groups) for k in ('dense', 'sae')}
    original = json.loads((prior / 'summary.json').read_text())['attribution']
    for k, values in original.items():
        check(np.allclose(effects['dense'][k], values, rtol=0, atol=1e-12), 'Parent drift')
    top = {k: composition(rank, rows, groups) for k, rank in ranks.items()}
    save(out / 'summary.json', dict(effects=effects, top=top))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
