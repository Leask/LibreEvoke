"""Compare bounded, label-free dense calibration on synthetic data only."""

from math import isfinite

import numpy as np

from l2_reference_metrics import centered, coefficient
from l3_graded import evaluate
from l3_supply import require


def blocks(docs, slots, width):
    """Gather actual document positions; repeated slots count each time."""
    require(docs.ndim == 2 and min(docs.shape) and docs.dtype.kind == 'f', 'Documents')
    require(slots.ndim == 1 and slots.size and slots.dtype.kind in 'iu'
            and slots.min() >= 0 and slots.max() < len(docs), 'Positions')
    require(type(width) is int and width > 0, 'Width')
    for start in range(0, len(slots), width):
        part = docs[slots[start:start + width]].astype(np.float64, copy=False)
        require(np.isfinite(part).all(), 'Nonfinite document')
        yield start, part


def scatter(docs, slots, width):
    """Merge centered blocks without subtracting two large raw moments."""
    n = 0
    for start, x in blocks(docs, slots, width):
        avg = x.mean(axis=0)
        x -= avg
        if not n:
            mean, c = avg, x.T @ x
        else:
            delta = avg - mean
            weight = len(x) / (n + len(x))
            c += x.T @ x
            c += (n * weight) * np.outer(delta, delta)
            mean += weight * delta
        n = start + len(x)
    require(n == len(slots) and np.isfinite(c).all(), 'Scatter')
    return c


def calibrate(queries, docs, slots, lexical, width, *, moments):
    """One scalar from a prespecified panel. No ranked subset or grades.

    Direct control needs one score row. Scatter mode additionally stores
    O(d^2) values but avoids the full calibration-panel inner products.
    """
    require(queries.ndim == 2 and len(queries) and queries.dtype.kind == 'f'
            and queries.shape[1:] == docs.shape[1:] and type(moments) is bool, 'Queries')
    c = scatter(docs, slots, width) if moments else None
    a, b = [], []
    for vector, row in zip(queries, lexical, strict=True):
        q = vector.astype(np.float64, copy=False)
        require(np.isfinite(q).all() and row.shape == slots.shape and row.min() >= 0, 'Calibration')
        if moments:
            a.append(float(q @ c @ q))
        else:
            scores = np.empty(len(slots))
            for start, block in blocks(docs, slots, width):
                scores[start:start + len(block)] = q @ block.T
            a.append(centered(scores))
        b.append(centered(row))
    scale = coefficient(a, b)
    require(isfinite(scale) and scale > 0, 'Scale')
    return scale


def same_ranks(a, b):
    """Small oracle: preserve every ordered tie group, not merely the first IDs."""
    require(a.shape == b.shape and a.ndim == 1 and np.isfinite([a, b]).all(), 'Oracle')
    order = a.argsort(kind='stable')
    return bool(np.array_equal(np.sign(np.diff(a[order])), np.sign(np.diff(b[order]))))


def compare(seed):
    """Separate calibration and readout queries; this is a numerical control."""
    rng = np.random.default_rng(seed)
    docs = rng.standard_normal((777, 32)).astype('f4')
    q = rng.standard_normal((21, 32)).astype('f4')
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    slots = np.r_[np.arange(len(docs)), np.full(1101, 27), [16, 16]]
    lex = rng.integers(0, 6, (len(q), len(docs))).astype(float)[:, slots]
    lex[lex < 4] = 0.
    width = 127
    matrix = q.astype(float) @ docs.astype(float).T
    reference = matrix[:, slots]
    scale = coefficient([centered(z) for z in reference[:12]], [centered(z) for z in lex[:12]])
    outputs = {}
    ids = np.array([3, 8, 17, 27, 221, 541, 849, 1878])
    grades = np.array([3, 2, 0, 1, 0, 3, 2, 1])
    for mode in (False, True):
        value = calibrate(q[:12], docs, slots, iter(lex[:12]), width, moments=mode)
        rank_changes, drift = 0, 0.
        for i in range(12, len(q)):
            parts = [(start, q[i].astype(float) @ chunk.T) for start, chunk in blocks(docs, slots, width)]
            for blend in (False, True):
                target = reference[i] + (scale * lex[i] if blend else 0.)
                trial = [(j, z + (value * lex[i, j:j + len(z)] if blend else 0.)) for j, z in parts]
                rank_changes += not same_ranks(target, np.concatenate([z for _, z in trial]))
                full = evaluate([(0, target)], len(slots), ids, grades, sparse=False)
                chunked = evaluate(iter(trial), len(slots), ids, grades, sparse=False)
                drift = max(drift, max(abs(float(full[k]) - float(chunked[k])) for k in full))
        err = abs(value - scale)
        outputs['scatter' if mode else 'direct'] = dict(
            scale=value, error=err, changed=rank_changes, metrics=drift,
            passed=err <= 1.e-12 and not rank_changes and drift <= 1.e-12)
    return dict(reference=scale, modes=outputs)


def sensitivity():
    """One ulp decides whether a relevant document shares the last slot."""
    pure = np.r_[np.ones(9), 0., -1., np.full(1101, -1.)]
    lexical = np.zeros(len(pure))
    lexical[10] = 1.
    rows = []
    for scale in (np.nextafter(1., 0.), 1., np.nextafter(1., 2.)):
        scores = pure + scale * lexical
        data = evaluate([(0, scores)], len(scores), np.array([9, 10]), np.array([0, 3]), sparse=False)
        rows.append(dict(scale=float(scale), ndcg10=float(data['ndcg10']),
                         same=same_ranks(pure + lexical, scores)))
    return rows


if __name__ == '__main__':
    import json
    print(json.dumps(dict(seeds={s: compare(s) for s in (17, 41, 103)}, ulp=sensitivity()),
                     sort_keys=True, allow_nan=False))
