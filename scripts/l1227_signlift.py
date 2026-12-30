"""Exact finite sign-assignment attribution, not an inferred p-value."""

from collections import Counter

import numpy as np

from l1_encode import check
from l1211_separate import evidence

METRICS = ('wins', 'net', 'private')


def distribution(values, base):
    """Convolve integer counts, including duplicate sign outcomes."""
    check(values.ndim == 2 and values.shape[1] == 4 and len(values), 'Four outcomes')
    check(np.issubdtype(values.dtype, np.integer), 'Integer counts')
    counts = {0: 1}
    for row in values.tolist():
        mult = Counter(row)
        nxt = Counter()
        for v, n in mult.items():
            for total, mass in counts.items():
                nxt[total + v] += mass * n
        counts = nxt
    denom = 4 ** len(values)
    check(sum(counts.values()) == denom, 'Sign mass')
    total = 0
    for quantile in sorted(counts):
        total += counts[quantile]
        if 20 * total >= 19 * denom:
            break
    mean = float(values.sum()) / 4.
    actual, reverse = int(values[:, 0].sum()), int(values[:, 3].sum())
    upper = sum(mass for s, mass in counts.items() if s >= actual)
    return dict(base=int(base), actual=actual, reverse=reverse, mean=mean, q95=quantile,
                low=min(counts), high=max(counts), mobile=int((np.ptp(values, axis=1) > 0).sum()),
                perturbation=mean - int(base), orientation=actual - mean,
                upper=upper / denom, above=actual > quantile)


def table(m, own):
    """One orientation per query, shared by target and both private pairs."""
    check(m.ndim == 2 and m.shape[1] == 2 and len(m) % 2 == 0, 'Paired signs')
    check(own.shape == m.shape + (2,) and np.isfinite(m).all() and np.isfinite(own).all(), 'Margins')
    first, second = m[::2, :, None], m[1::2, None, :]
    win = ((first > 0.) & (second > 0.)).astype(int)
    lost = (first < 0.) & (second < 0.)
    scores = (own > 0.).sum(2)
    private = scores[::2, :, None] + scores[1::2, None, :]
    return np.stack([win, win - lost, private], axis=-1).reshape(-1, 4, 3)


def analyze(data, cache):
    w, _, private, h = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).ravel()
    check(np.array_equal(cache['step_full'], -cache['step_reverse']), 'Reverse')
    m, own = [], []
    for k in ('full', 'reverse', 'base'):
        step = cache['step_' + k]
        check(step.shape == w.shape and (k != 'base' or not step.any()), 'Movement')
        after = w + step
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
        m.append((after * h).sum(1) * y)
        check(np.array_equal(m[-1], cache['margin_' + k]), 'Margin replay')
        own.append((after[:, None, :] * private).sum(2) * data['labels'])
    values = table(np.stack(m[:2], axis=1), np.stack(own[:2], axis=1))
    zero = table(np.stack([m[2]] * 2, axis=1), np.stack([own[2]] * 2, axis=1))[:, 0]
    metrics = {k: distribution(values[:, :, j], zero[:, j].sum()) for j, k in enumerate(METRICS)}
    passed = metrics['wins']['above'] and metrics['net']['above']
    passed &= metrics['private']['actual'] >= metrics['private']['base']
    info = dict(metrics=metrics, n=len(values), passed=passed, ties=int((m[2] == 0.).sum()),
                mobile=int((np.sign(m[0]) != np.sign(m[1])).sum()),
                repaired=int(((own[0] > 0.) & (own[2] <= 0.)).sum()),
                damaged=int(((own[0] <= 0.) & (own[2] > 0.)).sum()))
    return info, dict(values=values, zero=zero)
