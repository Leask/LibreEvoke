"""Decompose transfer in probe space and in realized ranking decisions."""

import numpy as np

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score
from l1246_intervene import ARMS as ORIGINAL
from l1246_intervene import CONTROL, DIM, FIELDS, allocate, lists, metrics

NAMES = ('full', 'delete', 'refit')
ARMS = (*NAMES, *CONTROL)
SEED = 124701
REPS = 2000


def fit(rows):
    gram = rows['gram'].sum(0) + np.eye(DIM)
    rhs = rows['rhs'][:, :, 0].sum(0)
    full = np.linalg.solve(gram, rhs)
    refit = np.linalg.solve(gram[:4, :4], rhs[:4])
    return dict(full=full, delete=np.r_[full[:4], np.zeros(3)], refit=np.r_[refit, np.zeros(3)])


def alignment(models, sources):
    gram = sum(v['gram'].mean(0) for v in sources.values()) / 2
    answer = {}
    for k in (*NAMES, 'increment'):
        a, b = [m[k] if k in m else m['full'] - m['refit'] for m in models.values()]
        den = np.sqrt(max(0., (a @ gram @ a) * (b @ gram @ b)))
        answer[k] = float(a @ gram @ b / den) if den > 0 else None
    return answer


def effect(m, rows):
    # Each list contributes a mean, not 63 independent observations.
    out = []
    for k in NAMES:
        b = m[k]
        out.append(2 * (rows['rhs'][:, :, 0] @ b) - (rows['gram'] @ b) @ b)
    scale = (rows['utility'][:, :, 0] ** 2).mean(1)
    return np.column_stack([*out, out[0] - out[2], scale])


def bootstrap(rows, seed):
    check(rows[:, -1].sum() > 0, 'Degenerate responses')
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(REPS // 100):
        idx = rng.integers(len(rows), size=(100, len(rows)))
        sums = rows[idx].sum(1)
        valid = sums[:, -1] > 0
        samples.extend(sums[valid, :-1] / sums[valid, -1:])
    center = rows[:, :-1].sum(0) / rows[:, -1].sum()
    lower, upper = np.quantile(samples, [.05, .95], axis=0)
    fields = dict(zip((*NAMES, 'increment'), np.stack([center, lower, upper], axis=1).tolist(), strict=True))
    return dict(estimates=fields, valid=len(samples))


def table_metrics(scores, grade):
    # Preserve the L1.246 reduction width and columns for bitwise nDCG replay.
    renamed = dict(full='joint', delete='pair', refit='head')
    cols = [ORIGINAL.index(renamed.get(k, k)) for k in ARMS[:-1]]
    check(len(set(cols)) == len(cols), 'Replay columns')
    padded = np.zeros((len(grade), len(ORIGINAL)))
    padded[:, cols] = scores
    return metrics(padded, grade)[cols]


def replay(slate, probe, bank, model, flipped):
    def apply(d):
        params = dict(joint=model['refit'], full=model['full'], delete=model['delete'], flip=flipped)
        moves = allocate(d['qi'], d['qw'].astype(float), bank, params)
        moves['refit'] = moves.pop('joint')
        return moves

    actual = apply(slate)
    steps = np.stack([actual[k] for k in ARMS[:-1]], axis=1)
    w = slate['qw'].astype(float)
    values = np.stack([table_metrics(docs @ (w[j] + steps[j]).T, grade)
                       for j, (docs, grade) in enumerate(lists(slate))])
    old, arrays = score(probe, apply(probe))
    summary = {}
    for i, key in enumerate(ARMS[:-1]):
        summary[key] = {f: old[key][f] for f in FIELDS[2:]}
        for t, field in enumerate(FIELDS[:2]):
            v = values[:, i, t]
            summary[key][field] = float(v[v >= 0].mean())
    fair = {f: .5 * (summary['refit'][f] + summary['reverse'][f]) for f in FIELDS}
    m = np.stack([arrays['margin_' + k] for k in ('refit', 'reverse')], axis=1)
    fair['wins'], fair['net'] = expected(m).sum(0)[:2].tolist()
    summary['fair'] = fair
    arrays.update(steps=steps, values=values)
    return summary, arrays


def gate(scores, stats):
    ref = scores['refit']
    beats = {f: all(ref[f] > v[f] + 1.e-12 for k, v in scores.items() if k != 'refit')
             for f in FIELDS[:4]}
    beats['private'] = ref['private'] >= max(scores[k]['private'] for k in ('base', 'raw'))
    harms = (stats['estimates']['increment'][2] < 0.
             and all(ref[f] > scores['full'][f] + 1.e-12 for f in FIELDS[:2]))
    return dict(beats=beats, harms=harms, passed=all(beats.values()))
