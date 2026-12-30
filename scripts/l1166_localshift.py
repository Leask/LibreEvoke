"""Cross the hit template with an exact local document shift."""

from itertools import permutations

import numpy as np

from l1_encode import check
from l1116_masssplit import evaluate, report

NAMES = ('common_hit', 'contrast_hit', 'common_extra', 'contrast_extra')
TRACK = ('live', 'hit', 'extra', 'radial')


def template(q, train):
    src = q[np.unique(train)]
    n = q.shape[1]
    count = np.bincount(src.indices, minlength=n)
    sums = np.bincount(src.indices, src.data.astype(float), minlength=n)
    means = np.full(n, sums.sum() / count.sum())
    np.divide(sums, count, out=means, where=count > 0)
    out = q.astype(float)
    out.data[:] = means[q.indices]
    check((out.data > 0.).all(), 'Empty support')
    return out, count


def split(margin, opposing):
    sign = -1 if opposing else 1
    half = (margin[:, 0] + sign * margin[:, 1]) / 2.
    common = np.column_stack((half, sign * half))
    return common, margin - common


def game(db, rows, scores, opposing):
    def margin(k):
        return scores[k][rows[:, ::2]] - scores[k][rows[:, 1::2]]

    baseline, final = margin('live'), margin('radial')
    hit = margin('hit') - baseline
    extra = (final - baseline) - hit
    pieces = np.stack([*split(hit, opposing), *split(extra, opposing)])
    check(np.allclose(pieces.sum(0), final - baseline, atol=1.e-12), 'Reconstruction')
    values = {}
    ids = np.arange(len(rows) * 4).reshape(-1, 4)
    for bits in range(16):
        ix = [k for k in range(4) if bits & (1 << k)]
        m = final if bits == 15 else baseline + pieces[ix].sum(0)
        if bits in (3, 12):
            endpoint = margin('hit' if bits == 3 else 'extra')
            check(np.allclose(m, endpoint, atol=1.e-12), 'Isolated endpoint')
            m = endpoint
        x = np.zeros(len(rows) * 4)
        x[ids[:, ::2]] = m
        values[str(bits)] = x
    table = report(ids, db['group'][rows[:, 0]], db['links'], values)
    v = np.stack([table['arms'][str(k)] for k in range(16)])
    return v, attribute(v)


def attribute(v):
    parts = np.zeros((4, *v.shape[1:]))
    for order in permutations(range(4)):
        mask = 0
        for k in order:
            joint = mask | (1 << k)
            parts[k] += v[joint] - v[mask]
            mask = joint
    parts /= 24
    check(np.allclose(parts.sum(0), v[-1] - v[0], atol=1.e-12), 'Attribution')
    return parts


def analyze(db, paired, scores, mask):
    result = evaluate(db, paired, scores, mask)
    stats, archive = {}, {}
    for name, ix in [('dual', db['dual']), ('agree', paired['agree'][0])]:
        rows = ix[mask[ix[:, 0]]]
        check(mask[rows].all(), 'Mixed evaluation')
        game_values, parts = game(db, rows, scores, name == 'dual')
        archive[name] = game_values
        for bits, arm in zip((0, 3, 12, 15), TRACK):
            check(np.array_equal(game_values[bits], result[name]['arms'][arm]), 'Actual rank')
        stats[name] = dict(zip(NAMES, parts.tolist()))
    return result, stats, archive


def screen(table, stats):
    def delta(k, task):
        t = table[task]['arms']
        return (np.asarray(t[k]) - t['live'])[:, 0]

    loss = -delta('radial', 'dual')
    ordinary = delta('radial', 'ordinary')[0]
    check((loss > 0.).all() and ordinary > 0., 'Unexpected conflict')
    v = np.asarray([stats['dual'][k] for k in NAMES])[:, :, 0]
    out = {}
    for label, ids in [('common_major', [0, 2]), ('hit_major', [0, 1])]:
        out[label] = bool((-v[ids].sum(0) > loss / 2.).all())
    for k in ('hit', 'extra'):
        out[k] = bool((delta(k, 'dual') > -loss / 2.).all() and
                      delta(k, 'ordinary')[0] >= ordinary / 2. and delta(k, 'agree')[0] >= 0.)
    return out
