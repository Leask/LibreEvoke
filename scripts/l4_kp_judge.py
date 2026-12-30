"""Offline only. Fit queries and their own training topics' documents."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from l4_judge import logits
from l4_kp_eval import frozen, load, switches_won
from l4_panel import shortlist
from l4_run import check, save


TASK = ('Given a key point, retrieve arguments that express the same key point, '
        'not merely the same stance on the topic')


def cluster(values, rows, seed=42002):
    values = np.asarray(values, float)
    names, idx, n = np.unique([r['group'] for r in rows], return_inverse=True,
                              return_counts=True)
    sums = np.bincount(idx, weights=values)
    samples = np.random.default_rng(seed).integers(len(n), size=(10000, len(n)))
    means = sums[samples].sum(1) / n[samples].sum(1)
    return [float(values.mean()), *np.quantile(means, [.025, .975]).tolist()]


def rotated(rows):
    sets = defaultdict(list)
    for i, row in enumerate(rows):
        sets[row['topic'], row['side']].append(i)
    selection = list(range(len(rows)))
    for group in sets.values():
        for k, i in enumerate(group):
            for j in group[k + 1:] + group[:k]:
                if rows[i]['query'] != rows[j]['query']:
                    selection[i] = j
                    break
    return selection


def slates(scores, rows):
    mask = np.ones(scores['F'].shape[1], bool)
    result = []
    for i, row in enumerate(rows):
        item = dict(marks=row['positive'] + row['negative'], id=i)
        result.append(shortlist([scores[k][i] for k in ('F', 'bm25', 'sae')], mask, item))
    return result


def wins(scores, rows):
    values = []
    for z, r in zip(scores, rows, strict=True):
        pos, neg = np.ix_(r['positive'], r['negative'])
        a, b = z[pos], z[neg]
        check(np.isfinite(a).all() and np.isfinite(b).all(), 'Unscored judgment')
        values.append((a > b) | ((a == b) & (pos < neg)))
    return values


def diagnose(arms, rows):
    result = {}
    ref = wins(arms['true'], rows)
    for name, matrix in arms.items():
        other = wins(matrix, rows)
        plus = [int(np.sum(a & ~b)) for a, b in zip(ref, other, strict=True)]
        minus = [int(np.sum(b & ~a)) for a, b in zip(ref, other, strict=True)]
        delta = [a.mean() - b.mean() for a, b in zip(ref, other, strict=True)]
        result[name] = dict(accuracy=float(np.mean([a.mean() for a in other])),
                            repaired=sum(plus), harmed=sum(minus),
                            unchanged=sum(a.size for a in ref) - sum(plus) - sum(minus),
                            true_minus=cluster(delta, rows),
                            switch=switches_won(matrix, rows))
    return result


def main(out, pins):
    docs, rows, q, d = load(pins)
    check(not any(r['dev'] for r in docs + rows), 'Only fit')
    scores, _, _ = frozen(docs, rows, q, d)
    pool = slates(scores, rows)
    rotation = rotated(rows)
    queries = [r['query'] for r in rows]
    tasks, coords = [], []
    for i, slate in enumerate(pool):
        for j in slate:
            for k, text in enumerate((queries[i], '', queries[rotation[i]])):
                coords.append((k, i, j))
                tasks.append((text, docs[j]['text']))
    values, info = logits(tasks, instruction=TASK)
    matrices = np.full((3, *scores['F'].shape), np.nan)
    matrices[tuple(np.array(coords).T)] = values
    check(np.isfinite(matrices).sum() == len(tasks), 'Repeated pair')
    metrics = diagnose(dict(true=matrices[0], blank=matrices[1],
                            rotated=matrices[2], F=scores['F']), rows)
    allowed = (all(metrics[k]['true_minus'][1] > 0 for k in ('F', 'blank', 'rotated'))
               and metrics['true']['switch'][0] > metrics['F']['switch'][0])
    np.savez_compressed(out / 'judgments.npz', scores=matrices)
    save(out / 'summary.json', dict(metrics=metrics, allow_switch=allowed,
                                    unrotated=sum(i == j for i, j in enumerate(rotation)),
                                    calls=len(tasks), **info))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2:])
