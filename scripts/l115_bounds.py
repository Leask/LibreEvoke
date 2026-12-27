"""Post-hoc geometry bounds and attribution of vetoed actions; no fitting."""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l111_eval import interval
from l114_score import read
from l115_moves import candidates
from l115_repeats import RUN, original_bank
from l115_score import verified

STRATA = ('unavailable', 'nonpositive', 'destructive', 'fragile', 'backed')


def relax(q, x):
    """Exact single transfer, balanced box and unconstrained box optima."""
    limit = .25 * q
    order = np.argsort(-limit, axis=1)
    v = np.take_along_axis(x, order, axis=1)
    span = np.maximum.accumulate(v, axis=1) - np.minimum.accumulate(v, axis=1)
    one = (span * np.take_along_axis(limit, order, axis=1)).max(1)
    order = np.argsort(x, axis=1)
    cumulative = np.take_along_axis(limit, order, axis=1).cumsum(1)
    mid = (cumulative >= .5 * cumulative[:, -1:]).argmax(1)
    median = x[np.arange(len(q)), order[np.arange(len(q)), mid]]
    balanced = (abs(x - median[:, None]) * limit).sum(1)
    box = (abs(x) * limit).sum(1)
    return one, balanced, box


def greedy(bank, q, diff, gap):
    """Construct disjoint legal moves in descending B gain, for diagnosis."""
    _, (i, j, di, dj) = candidates(q, q * 0., *bank, True)
    out = np.full(8, gap)
    delta = diff[i] * di + diff[j] * dj
    used = set()
    count = 0
    for k in np.argsort(-delta, kind='stable'):
        if delta[k] <= 0. or count == 8:
            break
        if i[k] in used or j[k] in used:
            continue
        used.update((i[k], j[k]))
        out[count:] += delta[k]
        count += 1
    return out


def bounds(f):
    banks = original_bank(f)
    row = f['row']
    q = f['q'][row]
    x = f['x'] / q
    gap = np.einsum('ij,ij->i', x, q) + f['alpha'] * f['lex'].ravel()
    one, balanced, box = relax(q, x)
    steps = np.repeat(gap[:, None], 8, axis=1)
    for j in np.flatnonzero(gap <= 0.):
        steps[j] = greedy(banks[row[j]], q[j], x[j], gap[j])
    check((steps[:, 0] <= gap + one + 1.e-12).all(), 'Single relaxation')
    check((steps[:, -1] <= gap + balanced + 1.e-12).all(), 'Balanced relaxation')
    check((one <= balanced + 1.e-12).all() and (balanced <= box + 1.e-12).all(), 'Box')
    trials = dict(frozen=gap, one=gap + one, balanced=gap + balanced, box=gap + box)
    trials.update({f'greedy{k}': steps[:, k - 1] for k in (1, 2, 4, 8)})
    joint = {k: (v > 0.).reshape(-1, 2).all(1) for k, v in trials.items()}
    check(np.array_equal(joint['greedy1'], read(RUN / 'bound.npz')['reachable']), 'Bound drift')
    _, inv, counts = np.unique(f['g'], return_inverse=True, return_counts=True)
    w = 1. / (len(counts) * counts[inv])
    return {k: dict(extra=int((v & ~joint['frozen']).sum()),
                    gain=float(w @ (v & ~joint['frozen']))) for k, v in joint.items()}


def veto_credit(origin, moved):
    """Average the two orders of applying or undoing the two sides."""
    a, b = origin.astype('d'), moved.astype('d')
    value = .5 * (b - a) * (a + b)[:, ::-1]
    diff = moved.all(1).astype('d') - origin.all(1)
    check(np.array_equal(value.sum(1), diff), 'Credit drift')
    return value


def analyze(scores, sides):
    start = sides['side_backed'].reshape(-1, 2)
    finish = sides['side_forced'].reshape(-1, 2)
    credit = veto_credit(start, finish)
    _, inv, n = np.unique(scores['group'], return_inverse=True, return_counts=True)
    strata = {}
    for name in STRATA:
        use = sides[name].reshape(-1, 2)
        x = credit * use
        effect = np.bincount(inv, weights=x.sum(1)) / n
        strata[name] = dict(gain=float(x[x > 0.].sum()), loss=float(-x[x < 0.].sum()),
                            macro=interval(effect))
    return strata


def main():
    f = verified()
    check(not (RUN / 'geometry.json').exists(), 'Already analyzed')
    extra = json.loads((RUN / 'report.json').read_text())
    record = {}
    for key, data, root, prefix in [('primary', receipt('report'), OUT, 'direct-'),
                                    ('repeat', extra, RUN, '')]:
        for name, sha in data['files'].items():
            check(digest(root / name) == sha, name)
        record[key] = analyze(*[read(root / (prefix + k + '.npz')) for k in ('joint', 'side')])
    result = bounds(f)
    bind(RUN / 'geometry.json', dict(report=digest(RUN / 'report.json'), code=digest(Path(__file__)),
                                      bounds=result, credit=record))
    print(result)


if __name__ == '__main__':
    main()
