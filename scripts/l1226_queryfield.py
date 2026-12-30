"""Source-only query-to-direction covariance under finite action labels."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l1202_crosscodes import WIDTH
from l1216_companions import SEED, basis, companions, score, transfer
from l1217_oddpair import gate
from l1223_flipbudget import contrast, directions, stable

ARMS = ('full', 'support', 'shape', 'permuted', 'offset', 'global', 'flipped', 'margin')
FIELDS = ('norm', 'fallback', 'wins', 'net', 'private', 'repairs', 'loss')
PERM = 122601


def supervised(margin):
    side = margin.transpose(0, 4, 1, 2, 3).reshape(-1, 13, 2, 2)
    y = stable(contrast(np.sign(side)))
    actual = np.sign(contrast(side[:, :, 0]))
    check(np.array_equal(y, actual * (y != 0)), 'Single-side monotonicity')
    return y, actual


def average(votes):
    count = abs(votes).sum(1)
    active = count > 0
    n = np.repeat(active.reshape(-1, 2).sum(1), 2)
    weight = active / np.maximum(1, n)
    check(weight.sum() > 0., 'No source events')
    y = votes @ directions() / np.maximum(1, count[:, None])
    return y, weight / weight.sum()


def representation(ids, w, kind):
    if kind == 'shape':
        ids = np.broadcast_to(np.arange(64), ids.shape)
        w = np.sort(w, axis=1)
    elif kind == 'support':
        w = np.ones_like(w)
    v = w / np.linalg.norm(w, axis=1, keepdims=True)
    width = 64 if kind == 'shape' else WIDTH
    return sparse.csr_matrix((v.ravel(), ids.ravel(), np.arange(0, ids.size + 1, 64)), shape=(len(ids), width))


def fit_field(x, y, mass):
    center = mass @ y
    matrix = x.T @ (mass[:, None] * (y - center))
    offset = -(x.T @ mass) @ matrix
    return matrix, offset, center


def train(ids, w, margin):
    votes, raw = supervised(margin)
    n = len(margin)
    check(n % 2 == 0, 'Sign balance')
    flip = 2 * np.random.default_rng(SEED).permutation(np.arange(n) % 2) - 1
    signals = dict(full=votes, flipped=votes * np.repeat(flip, 2)[:, None], margin=raw)
    cache = dict(votes=votes, flip=flip, raw=raw)
    for k in ('full', 'shape', 'support', 'flipped', 'margin'):
        y, mass = average(signals.get(k, votes))
        matrix, offset, mean = fit_field(representation(ids, w, k), y, mass)
        cache[k + '_matrix'] = matrix
        cache[k + '_offset'] = offset
        cache[k + '_mean'] = mean
    cache['permutation'] = np.random.default_rng(PERM).permutation(WIDTH)
    return cache


def encode(model, bank, ids, w):
    phi = basis(w, companions(ids, bank, False))['full']
    steps, log, archive = {}, {}, {}
    for k in ARMS:
        src = 'full' if k in ('permuted', 'offset', 'global') else k
        matrix, shift, mean = (model[src + '_' + t] for t in ('matrix', 'offset', 'mean'))
        if k in ('offset', 'global'):
            b = np.tile(shift if k == 'offset' else mean, (len(w), 1))
        else:
            code = model['permutation'][ids] if k == 'permuted' else ids
            b = representation(code, w, k) @ matrix + shift
        fallback = np.linalg.norm(b, axis=1) <= 1.e-12
        b[fallback] = mean
        priority = np.einsum('ijk,ik->ij', phi, b)
        steps[k] = np.stack([transfer(*r)[0] for r in zip(ids, w, priority, strict=True)])
        archive['beta_' + k] = b
        log[k] = dict(norm=float(np.linalg.norm(matrix)), fallback=int(fallback.sum()))
    steps.update(reverse=-steps['full'], base=np.zeros_like(w))
    for k, move in steps.items():
        check(k == 'base' or np.array_equal(abs(move).sum(1), abs(steps['full']).sum(1)), 'Movement')
        check(np.array_equal(w + move, (w + move).astype('e')), 'Storage')
    return steps, log, archive


def archive(model, outcomes, directions):
    """Model offsets and per-control margins have overlapping key names."""
    saved = {'fit_' + k: v for k, v in model.items()}
    for part in (outcomes, directions):
        if not saved.keys().isdisjoint(part):
            raise ValueError('Duplicate archive key')
        saved.update(part)
    return saved


def evaluate(bank, w, target, margin):
    n = len(margin)
    model = train(bank[:2 * n], w[:2 * n], margin)
    ids, mass = target['qi'], target['qw'].astype(float)
    steps, learned, extra = encode(model, bank, ids, mass)
    for i in (0, len(ids) - 1):
        one = encode(model, bank, ids[i:i + 1], mass[i:i + 1])[0]
        for k in one:
            check(np.array_equal(one[k][0], steps[k][i]), 'Single-query replay')
    scores, raw = score(target, steps)
    for k in learned:
        learned[k].update(scores[k])
    hit = model['votes'].any(1)
    info = dict(learned=learned, scores=scores, mass=float(abs(steps['full']).sum() / mass.sum()),
                train=n, test=len(target['target']), sides=int(hit.sum()),
                episodes=int(hit.reshape(-1, 2).any(1).sum()))
    return info, archive(model, raw, extra)


def decide(result, earlier):
    scores = result['scores']
    if earlier is not None:
        check(scores['base'] == earlier['scores']['base'], 'Original comparisons')
        check(abs(result['mass'] - earlier['mass']) < 1.e-12, 'Transfer budget')
        scores.update({'old_' + k: r for k, r in earlier['scores'].items() if k != 'base'})
    tests = gate(scores)
    tests['covariance'] = result['learned']['full']['norm'] > 1.e-12
    result.update(gate=tests, passed=all(tests.values()))
