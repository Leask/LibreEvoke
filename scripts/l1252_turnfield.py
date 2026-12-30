"""Extract a change in predicted slot order rather than magnitude."""

import numpy as np

from l1_encode import check
from l1249_credit import ARMS as SLOTS, FIELDS, encode, evaluate, means, rank
from l1251_farvote import ARMS as VOTES

# Reuse the fixed evaluation layout, without inheriting its supervision.
NAMES = ('turn', 'mirror', 'human', 'native_far', 'near', *SLOTS[5:])
LAYOUT = dict(zip(SLOTS, NAMES, strict=True))
FITS = ('human', 'native_far', 'near')


def targets(axes):
    check(axes.shape[1:] == (2, 8, 64), 'Teacher shape')
    return {k: axes[:, :, VOTES.index(k)].mean(1) for k in FITS}


def predict(x, b):
    return np.einsum('qif,f->qi', x, b)


def inner(u, v):
    return float((u * v).sum())


def split(x, original, correction):
    base = predict(x, original)
    shift = predict(x, correction)
    norm = inner(base, base)
    check(norm > 0., 'Unidentified projection')
    scale = inner(base, shift) / norm
    turn = correction - scale * original
    residue = predict(x, turn)
    total = inner(shift, shift)
    fraction = inner(residue, residue) / total if total else 0.
    check(abs(inner(base, residue)) < 1.e-10 * max(1., norm, total), 'Orthogonality')
    return turn, scale, fraction


def fit(x, y):
    matrix = x.reshape(-1, 12)
    gram = matrix.T @ matrix / 64 + np.eye(12)

    def solve(z):
        return np.linalg.solve(gram, matrix.T @ z.ravel() / 64)

    b = {k: solve(y[k]) for k in FITS}
    native = b['native_far']
    diff = solve(y['human'] - y['native_far'])
    check(np.allclose(native + diff, b['human'], atol=1.e-12, rtol=0.), 'Ridge identity')
    turn, scale, fraction = split(x, native, diff)
    b.update(turn=native + turn, mirror=native - turn)
    return b, dict(scale=scale, fraction=fraction)


def layout(b):
    return {k: b[label] for k, label in LAYOUT.items() if label in b}


def rename(mapping):
    return {LAYOUT.get(k, k): v for k, v in mapping.items()}


def replay(rows, x, b):
    values, _ = rank(rows, x, layout(b))
    return rename(means(values))


def assess(rows, pairs, x, xp, b, prior):
    scores, gate, arrays = evaluate(rows, pairs, x, xp, layout(b))
    scores = rename(scores)
    if prior:
        scores['credit'] = prior
        for field in FIELDS[:4]:
            gate[field] &= scores['turn'][field] > prior[field] + 1.e-12
    single = encode(rows['qi'][:1], rows['qw'][:1].astype(float), x[:1], layout(b))
    for i, slot in enumerate(SLOTS):
        check(np.array_equal(single[slot][0], arrays['steps'][0, i]), 'Isolated')
    for old, new in LAYOUT.items():
        if old != new:
            for k in ('margin_', 'step_'):
                arrays[k + new] = arrays.pop(k + old)
    return scores, gate, arrays


def diagnose(x, y, b, saved):
    base = b['native_far']
    t = b['turn'] - base
    target = y['human'] - y['native_far']
    signal = predict(x, t)
    den = np.linalg.norm(signal) * np.linalg.norm(target)
    cosine = inner(signal, target) / den if den else 0.
    _, scale, fraction = split(x, base, b['human'] - base)
    changed = {}
    for k in ('turn', 'mirror', 'human', 'near'):
        delta = saved['steps'][:, NAMES.index(k)] - saved['steps'][:, NAMES.index('native_far')]
        changed[k] = int(delta.any(1).sum())
    return dict(cosine=float(cosine), changed=changed, target_scale=scale, target_fraction=fraction)
