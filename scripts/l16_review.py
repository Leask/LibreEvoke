"""Post-decision audit of direction, full DCG, and actual adjacent crossings."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l13_eval import bootstrap, compare
from l13_scores import D, SIZE, order
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l16_pairs import I, J, design


def flow(target, y, judged, matched, ideal):
    """Average left-first and right-first adjacent paths. Both telescope."""
    parts = np.zeros((3, 2))
    for step in (1, -1):
        active = list(range(SIZE))
        indices = range(SIZE) if step == 1 else reversed(range(SIZE))
        for i in indices:
            doc = target[i]
            pos = active.index(doc)
            while pos != i:
                nxt = pos - step
                other = active[nxt]
                change = (y[doc] - y[other]) * (D[nxt] - D[pos])
                lo, hi = sorted((doc, other))
                group = 0 if matched[lo, hi] else 1 if judged[lo] and judged[hi] else 2
                parts[group, int(change < 0)] += change
                active[pos], active[nxt] = active[nxt], active[pos]
                pos = nxt
    check(abs(parts.sum() * .5 - (y[target] - y) @ D) < 1.e-9, 'Crossing sum')
    return parts / (2. * max(ideal, 1.e-10))


def compute(ds, rankings, masks, threshold):
    vals, parts = [], []
    for r in rankings:
        grades = np.take_along_axis(ds['gains'], r, 1)
        vals.append(np.column_stack([
            (grades * D).sum(1) / np.maximum(1.e-10, ds['ideal']),
            (grades[:, :10] > threshold).sum(1) / np.maximum(1, ds['total'])]))
        parts.append(np.array([flow(*row) for row in zip(
            r, ds['gains'], ds['judged'], masks, ds['ideal'])]))
    return np.mean(vals, 0), np.mean(parts, 0)


def direction(d, signals):
    delta = signals[:, :, I] - signals[:, :, J]
    return ((.5 + .5 * np.sign(delta) * d['sign']) * d['matches']).sum(2).mean(0)


def audit_panel(name, result, teacher):
    path = DATA / (name + '-predictions.npz')
    check(digest(path) == result['sha'], 'Predictions')
    with np.load(path, allow_pickle=False) as z:
        ds = dict(z)
    valid = ds['ideal'] > 0
    n = len(valid)
    ds.update(domains=np.repeat(name, n), keys=np.arange(n))
    d = design(ds)
    masks = np.zeros((n, SIZE, SIZE), dtype=bool)
    masks[:, I, J] = d['matches'] > 0
    thresh = 1 if name == 'trec' else 0
    base, _ = compute(ds, [np.tile(np.arange(SIZE), (n, 1))], masks, thresh)
    check(np.allclose(base[valid].mean(0), result['base'], atol=1.e-10, rtol=0.), 'Start')
    quality, signs, out = {}, {}, {}
    arms = list(result['rows'])
    if name in teacher['files']:
        arms.append('teacher')
    for arm in arms:
        if arm == 'teacher':
            src = DATA / (name + '-teacher.npy')
            check(digest(src) == teacher['files'][name]['sha'], 'Teacher hash')
            signals = scores = np.load(src)[None].astype('d')
        else:
            signals = ds['residual_' + arm]
            scores = ds['start'] + signals
        ranks = [order(s, ds['ids']) for s in scores]
        avg, parts = compute(ds, ranks, masks, thresh)
        gains = parts[valid].mean(0)
        pred = direction(d, signals)
        chosen = d['eligible']
        sign = float(pred[chosen].mean())
        check(abs(gains.sum() - (avg - base)[valid, 0].mean()) < 1.e-9, 'Flow delta')
        if arm != 'teacher':
            expected = result['rows'][arm]
            check(abs(sign - expected['projected']['mean']) < 1.e-9 and
                  np.allclose(avg[valid].mean(0), expected['quality'], atol=1.e-10, rtol=0.),
                  'Replay ' + arm)
        signs[arm], quality[arm] = pred, avg
        out[arm] = dict(parts=gains.tolist(), sign=sign, gain=compare(ds, avg, base))
    for arm in ('P', 'D', 'teacher'):
        if arm not in signs:
            continue
        change = signs[arm] - signs['XA']
        out[arm]['vs_xa'] = dict(sign=float(change[chosen].mean()),
                                 ci=bootstrap(dict(ds, ideal=chosen), change),
                                 quality=compare(ds, quality[arm], quality['XA']))
    return out


if __name__ == '__main__':
    audit = receipt('audit')
    teacher = receipt('teacher')
    check(teacher['audit'] == digest(OUT / 'audit.json'), 'Teacher slate')
    trace = verify_trace(receipt('lock'))
    panels = {k: audit_panel(k, v, teacher) for k, v in audit['panels'].items()}
    bind(OUT / 'review.json', dict(code=digest(Path(__file__)), panels=panels, trace=trace,
                                   audit=digest(OUT / 'audit.json')))
    print('verified', trace['n'], [len(p) for p in panels.values()])
