"""Exact nDCG decomposition by prefix, including ties across the top-ten cut."""

import numpy as np

from l2_metrics import GAIN, evaluate

D = 1 / np.log2(2 + np.arange(10))
SLOPE = D - np.r_[D[1:], 0.]


def boundaries(scores, grades, lengths):
    if scores.shape != grades.shape or sum(lengths) != len(scores) or min(lengths) < 1:
        raise ValueError('Invalid lists')
    out = np.zeros((len(lengths), 10))
    a = 0
    for i, n in enumerate(lengths):
        b = a + n
        v, g = scores[a:b], GAIN[grades[a:b]]
        a = b
        k = min(n, 10)
        ideal = D[:k] @ np.sort(g)[::-1][:k]
        if not ideal:
            continue
        # Uniform inclusion within a tie; this also handles a tie crossing rank 10.
        _, group, counts = np.unique(-v, return_inverse=True, return_counts=True)
        means = np.bincount(group, weights=g) / counts
        running = np.cumsum(np.repeat(means, counts)[:k])
        out[i] = SLOPE * np.pad(running, (0, 10 - k), mode='edge') / ideal
    return out


def account(teacher, student, parts):
    if teacher.shape != student.shape or student.ndim != 2 or student.shape[1] != 10:
        raise ValueError('Misaligned deltas')
    gain = np.maximum(student, 0.)
    loss = np.maximum(-student, 0.)
    available = np.maximum(teacher, 0.)
    shared = np.minimum(gain, available)
    wrong = np.minimum(loss, np.maximum(-teacher, 0.))
    data = dict(positive=gain, damage=loss, net=student, shared=shared, shared_damage=wrong)
    result = {}
    for name, subset in parts.items():
        result[name] = {k: float(v[:, subset].sum(1).mean()) for k, v in data.items()}
    return result


def audit(data, y, sizes, sides, expected):
    if len(sizes) % sides or set(data) != set(expected):
        raise ValueError('Panel')
    ref = {}
    for arm, scores in data.items():
        ref[arm] = boundaries(scores, y, sizes)
        actual = evaluate(scores, y, sizes)[:, 0]
        if (not np.allclose(ref[arm].sum(1), actual, atol=1.e-12, rtol=0.)
                or abs(actual.mean() - expected[arm]['ndcg']) > 1.e-12):
            raise ValueError('Not the original ranking')
    effects = {}
    for arm in ref:
        x = ref[arm] - ref['zero']
        effects[arm] = np.where(abs(x) > 1.e-13, x, 0.)
    ranges = {'all': slice(None), 'first': slice(1), 'early': slice(1, 3),
              'middle': slice(3, 9), 'cut': slice(9, 10)}
    out = {k: account(effects['dense'], x, ranges) for k, x in effects.items() if k != 'zero'}
    return dict(lists=len(sizes), can_cross=int((sizes > 10).sum()), arms=out)
