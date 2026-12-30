"""Standardize the observed coactivation against a fixed-count reference."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l1202_crosscodes import WIDTH
from l1205_pairedcurve import train
from l1211_separate import evidence
from l1216_companions import SEED, basis, companions, design, score, transfer
from l1217_oddpair import gate, reflected

ARMS = ('full', 'shifted', 'flipped')


def residual(x):
    n = len(x)
    check(n >= 4 and n % 2 == 0, 'Reference pairs')
    h = x.sum(1)[:, None] - x
    f, s = x.sum(0), h.sum(0)
    variance = f * (n - f) * (n * (h * h).sum(0) - s * s) / (n - 1.)
    check((variance >= 0).all(), 'Variance')

    def standard(y):
        num = n * (y * h).sum(0) - f * s
        return np.divide(num, np.sqrt(variance), out=np.zeros_like(f, dtype=float), where=variance > 0)

    return standard(x), standard(np.roll(x, 2 * (n // 4), axis=0))


def columns(ids, bank, w, training):
    raw = companions(ids, bank, training)
    row = np.repeat(np.arange(len(bank)), 64)
    source = sparse.csc_matrix((np.ones(len(row)), (row, bank.ravel())), shape=(len(bank), WIDTH))
    values = []
    for i, query in enumerate(ids):
        x = source[:, query].toarray()
        if training:
            x = np.delete(x, [i & ~1, i | 1], axis=0)
        check(np.array_equal(x.sum(0), raw[i, :, 0]), 'Count')
        values.append(residual(x))
    phi = dict(raw=basis(w, raw)['full'])
    for key, z in zip(('full', 'shifted'), np.stack(values).transpose(1, 0, 2), strict=True):
        data = np.stack([raw[:, :, 0], z], axis=2)
        phi[key] = basis(w, data)['full']
        check(np.array_equal(phi[key][:, :, :2], phi['raw'][:, :, :2]), 'Other features')
    return phi


def corr(f):
    """Pool within-query deviations. This is not an independent sample test."""
    a, b = (x - x.mean(1, keepdims=True) for x in (f[:, :, 1], f[:, :, 2]))
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / scale) if scale else None


def experiment(src, dst):
    w, ids, _, h = evidence(src)
    v = dst['qw'].astype(float)
    fit = columns(ids, ids, w, True)
    test = columns(dst['qi'], ids, v, False)
    n = len(src['target'])
    negative = np.random.default_rng(SEED).permutation(np.arange(n) % 2)
    steps, learned, saved = {}, {}, {}
    for arm in ARMS:
        key = 'shifted' if arm == 'shifted' else 'full'
        x = reflected(design(w, h, src['target'], fit[key]))
        y = np.tile(negative if arm == 'flipped' else np.ones(n), 2)
        beta, learned[arm] = train(x, y)
        saved['design_' + arm], saved['label_' + arm] = x, y
        priority = test[key] @ beta
        pairs = [transfer(*r) for r in zip(dst['qi'], v, priority, strict=True)]
        steps[arm] = np.stack([r[0] for r in pairs])
        learned[arm]['ties'] = sum(bool(r[1]) for r in pairs)
    steps.update(reverse=-steps['full'], base=np.zeros_like(v))
    budget = abs(steps['full']).sum(1)
    for k, step in steps.items():
        check(k == 'base' or np.array_equal(abs(step).sum(1), budget), 'Movement')
        check(np.array_equal(v + step, (v + step).astype('e')), 'Storage')
    scores, archive = score(dst, steps)
    for k in learned:
        learned[k].update(scores[k])
    correlations = {k: [corr(fit[k]), corr(test[k])] for k in fit}
    result = dict(learned=learned, scores=scores, correlations=correlations,
                  train=n, test=len(dst['target']), mass=float(budget.sum() / v.sum()))
    return result, {**saved, **archive}


def compare(info, prior):
    for k, row in prior['scores'].items():
        if k == 'base':
            check(row == info['scores']['base'], 'Identity')
        else:
            info['scores']['prior_' + k] = row
    check(abs(info['mass'] - prior['mass']) < 1.e-12, 'Cost')
    info['gate'] = gate(info['scores'])
    info['passed'] = all(info['gate'].values())
