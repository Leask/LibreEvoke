"""Disentangle within-list refinement from separating two score strata."""

import numpy as np


def unit(x):
    if x.ndim != 2 or x.shape[1] != 32 or not np.isfinite(x).all():
        raise ValueError('Expected finite 32-item rows')
    z = x.astype(float) - x.mean(1, keepdims=True, dtype=float)
    length = np.linalg.norm(z, axis=1, keepdims=True)
    if not (length > 1.e-12).all():
        raise ValueError('Flat full row')
    return z / length


def terms(student, teacher):
    """Return per-row contributions to full Pearson, not three correlations."""
    if student.shape != teacher.shape:
        raise ValueError('Unpaired rows')
    s, t = map(unit, (student, teacher))
    u = np.repeat([1., -1.], 16) / np.sqrt(32.)
    result = np.zeros((len(s), 3))
    for j in range(2):
        subset = slice(16 * j, 16 * (j + 1))
        x, y = s[:, subset], t[:, subset]
        result[:, j] = ((x - x.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).sum(1)
    result[:, 2] = (s @ u) * (t @ u)
    np.testing.assert_allclose(result.sum(1), (s * t).sum(1), rtol=0., atol=1.e-10)
    return result


def pairs(student, teacher):
    """Use the unnormalized scores so an exact teacher tie stays a tie."""
    if student.shape != teacher.shape or student.ndim != 2 or student.shape[1] != 32:
        raise ValueError('Unpaired rows')
    a, b = np.triu_indices(16, 1)
    values = np.full((len(student), 2), np.nan)
    for j in range(2):
        i, k = a + 16 * j, b + 16 * j
        t = np.sign(teacher[:, i] - teacher[:, k])
        s = np.sign(student[:, i] - student[:, k])
        count = (t != 0).sum(1)
        valid = count > 0
        values[valid, j] = .5 + .5 * (t * s).sum(1)[valid] / count[valid]
    return values


def summarize(values):
    n = np.isfinite(values).sum(0)
    return dict(mean=[float(x / m) if m else None for x, m in zip(np.nansum(values, 0), n, strict=True)],
                undefined=(len(values) - n).tolist())


def aggregate(ids, blocks, count=531):
    labels = np.concatenate(ids)
    if not np.array_equal(np.bincount(labels), np.full(count, 4)):
        raise ValueError('Expected four train-side exposures per topic')
    result = {}
    for name in blocks[0]:
        rows = np.vstack([b[name] for b in blocks])
        sums = np.zeros((count, rows.shape[1]))
        counts = np.zeros_like(sums)
        np.add.at(sums, labels, np.nan_to_num(rows, nan=0.))
        np.add.at(counts, labels, np.isfinite(rows))
        avg = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        result[name] = summarize(avg)
        result[name]['missing_exposures'] = (4 * count - counts.sum(0).astype(int)).tolist()
    return result


def next_step(eligible, contributions, paired):
    if eligible:
        return 'Replicate'
    if None in paired:
        return 'Undefined'
    if sum(contributions) > 0. and contributions[-1] > .5 * sum(map(abs, contributions)) and min(paired) <= 0.:
        return 'Separate'
    if min(paired) > 0.:
        return 'PositiveLink'
    return 'Support'
