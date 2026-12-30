"""Whole-query bootstrap of the calibrated and residual query students."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1220_pairnoise import grid
from l1246_intervene import lists, metrics
from l1294_mixreach import margins, outcomes
from l1301_scorecent import BINS, FIELDS, RIDGE, observations

ARMS = ('residual', 'human', 'calibrated')
DRAWS = 128
PILOT = 4
SEED = 130201


def project(rows, offsets, x):
    parts = []
    start = 0
    for q, (docs, grade) in enumerate(lists(rows)):
        lex = offsets[start:start + len(grade)]
        start += len(grade)
        for side in range(2):
            s = slice(side, None, 2)
            bucket, y, z = observations(docs[s], grade[s], rows['qw'][q].astype(float), lex[s])
            if not len(y):
                continue
            # One sufficient statistic per occupied query-side-cell.
            dz = (z @ x[q]) / (len(y) * x.shape[1])
            for b in np.unique(bucket):
                mask = bucket == b
                parts.append((q, side * BINS + b, mask.sum(), y[mask].sum(),
                              dz[mask].sum(0), y[mask] @ dz[mask]))
    return tuple(np.array(c) for c in zip(*parts, strict=True))


def outside(q, key, count, total, weight):
    def rest(x):
        contributions = weight[q] * x
        return np.bincount(key, weights=contributions)[key] - contributions

    return rest(total) / (rest(count) + 2.)


def refit(x, active, projected, weights):
    q, key, count, total, z, human = projected
    gram = (x.transpose(0, 2, 1) @ x) / x.shape[1]
    result = []
    for weight in weights:
        w = weight * active
        check(w.sum() > 0, 'No eligible source')
        mu = outside(q, key, count, total, weight)
        lhs = np.einsum('i,ijk->jk', w, gram) + RIDGE * w.sum() * np.eye(x.shape[-1])
        h, c = weight[q] @ human, (weight[q] * mu) @ z
        rhs = np.stack([h - c, h, c], axis=1)
        coef = np.linalg.solve(lhs, rhs)
        check(np.max(abs(lhs @ coef - rhs)) < 1.e-9, 'Regression')
        result.append(coef.T)
    return np.stack(result)


def draw(n, size, site):
    rng = np.random.default_rng([SEED, site])
    return np.stack([np.ones(n, dtype=int)] + [
        np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(size)
    ])


def sense(x, coef):
    gram = np.einsum('qij,qik->jk', x, x)
    scale = np.sqrt(np.einsum('bak,bak->ba', coef @ gram, coef))
    check((scale > 0.).all(), 'Degenerate prediction')
    cosine = np.einsum('bak,ak->ba', coef @ gram, coef[0]) / (scale * scale[0])
    return scale, cosine


def move(q, rows, x, coef, reference):
    w = rows['qw'][q].astype(float)
    priority = coef.reshape(-1, coef.shape[-1]) @ x[q].T
    ids = np.broadcast_to(rows['qi'][q], priority.shape)
    weight = np.broadcast_to(w, priority.shape)
    step = grid(ids, weight, priority[:, :, None])(np.ones(1))
    check(np.array_equal(step[:3], reference[q, :3]), 'Original actions')
    check((abs(step) <= .25 * w).all(), 'Caps')
    after = w + step
    check(np.array_equal(after.astype('e'), after) and (after > 0.).all(), 'Budget')
    return after


def ordinary(rows, offsets, x, coef, reference, original):
    result, start = [], 0
    for q, (docs, grade) in enumerate(lists(rows)):
        after = move(q, rows, x, coef, reference)
        s = docs @ after.T
        block = offsets[start:start + len(grade)]
        start += len(grade)
        raw = (s[:, None, :] + block[:, :, None]).reshape(len(grade), -1)
        values = metrics(raw, grade).reshape(4, len(coef), 3, 2)
        check(np.allclose(values[:, 0], original[q, :, :3], atol=1.e-12, rtol=0.), 'Original scores')
        result.append((values - original[q, :, None, -1:, :]).mean(0))
    return np.stack(result)


def paired(rows, x, coef, reference, original, frozen):
    w, _, private, target = evidence(rows)
    n = len(w)
    y = np.column_stack([rows['target'], -rows['target']]).ravel()
    signs = np.column_stack([y, rows['labels']])
    check(np.array_equal(signs, frozen['signs'][:n]), 'Labels')
    z = np.concatenate([target[:, None], private], axis=1) * signs[:, :, None]
    _, offsets = margins((z * w[:, None]).sum(-1), signs,
                         frozen['lexical'][:, :n], frozen['scale'])
    raw = np.stack([z[q] @ move(q, rows, x, coef, reference).T for q in range(n)])
    m = raw.reshape(-1, 1, 2, 3, len(coef), 3) + offsets[..., None, None]
    check(np.array_equal(m[..., 0, :], original[:n // 2, ..., :3]), 'Original margins')
    return totals(m) - totals(original[:n // 2, ..., None, -1:])


def totals(m):
    win, net = outcomes(np.moveaxis(m[:, :, :, 0], 2, -1))
    extra = (m[:, :, :, 1:] > 0.).sum((2, 3))
    return np.stack([win, net, extra], axis=-1).mean(1)


def summary(saved):
    z = np.concatenate([saved['ordinary'].mean(0), saved['dual'].sum(0)], axis=-1)[1:]
    learned = {k: dict(zip(FIELDS, m.tolist(), strict=True))
               for k, m in zip(ARMS, z.mean(0), strict=True)}
    r, h, c = z.transpose(1, 0, 2)
    density = saved['scale'][1:, 0] / saved['scale'][1:, 1]
    contrast = np.column_stack([r, r[:, 1] - h[:, 1], r[:, 1] - c[:, 1],
                                saved['cosine'][1:], density])
    quantile = np.quantile(contrast, [.05, .5, .95], axis=0).T.tolist()
    head = (r[:, 1] > np.maximum(0., np.maximum(h[:, 1], c[:, 1])))
    retain = (r[:, [0, 4]] >= 0.).all(1) & (r[:, 2:4] > 0.).all(1)
    passed = (head.mean() >= .9 and (head & retain).mean() >= .8)
    info = [int(head.sum()), int(retain.sum()), int((head & retain).sum())]
    return dict(learned=learned, info=info, quantile=quantile, passed=bool(passed),
                positive=(contrast > 0.).sum(0).tolist())
