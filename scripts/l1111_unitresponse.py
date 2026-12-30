"""Preserve training energy and separate angular and radial effects."""

import numpy as np

from l1_encode import check
from l1109_jointgrad import center
from l1110_responsemap import HEADS as BASE, choose as original, contract

SEED = 111101
HEADS = BASE + ('raw', 'reassigned', 'rawprior')
ARMS = HEADS + ('remove', 'neighbor')


def radial(y, rng, energy=None):
    length = np.sqrt(np.asarray(y.multiply(y).sum(axis=1)).ravel())
    active = np.flatnonzero(length > 0.)
    check(len(active) > 0, 'No training response')
    if energy is None:
        energy = length @ length
    rms = np.sqrt(energy / len(active))
    factor = np.zeros_like(length)
    factor[active] = 1. / length[active]
    unit = y.multiply(factor[:, None]).tocsr()
    perm = np.zeros_like(length)
    perm[active] = rng.permutation(length[active])
    return unit * rms, unit.multiply(perm[:, None]).tocsr(), length


def predict_heads(kernel, y, slots, perm, rng, energy):
    unit, reassigned, length = radial(y, rng, energy)
    result = contract(kernel, unit, slots, perm)
    if energy is not None:
        return result[:1], None, None
    raw = contract(kernel, y, slots, perm)
    swapped = contract(kernel, reassigned, slots, perm)
    extra = np.stack((raw[0], swapped[0], raw[1]))
    return result, extra, length


def choose(u, v, g, df, extra):
    out = original(u, v, g[:len(BASE)], df, extra)
    for name, values in zip(HEADS[len(BASE):], g[len(BASE):], strict=True):
        out[name] = []
        if len(values) and values.max() > 0.:
            j = values.argmax()
            out[name] = [(int(u[j]), int(v[j]))]
    return out


def mass(g, gold, u):
    if not len(u):
        return np.zeros(len(g))
    a = center(np.vstack((g, gold)), u)
    norms = np.linalg.norm(a, axis=1)
    return norms[:-1] * norms[-1] / len(u)


def concentration(x):
    check((x >= 0.).all(), 'Negative mass')
    n = (len(x) + 9) // 10
    idx = np.argsort(-x, kind='stable')[:n]
    if not x.sum():
        return idx, dict(n=n, fraction=0., effective=0.)
    return idx, dict(n=n, fraction=float(x[idx].sum() / x.sum()),
                     effective=float(x.sum() ** 2 / (x @ x)))


def describe(length, radial_mass, records):
    dot = np.stack([r[1][:, 1] for r in records])
    cos = np.stack([r[1][:, 0] for r in records])
    check(np.allclose(radial_mass * cos, dot, atol=1.e-16), 'Cosine identity')
    info = dict(training=concentration(length ** 2)[1])
    for arm in ('raw', 'rawprior', 'learned'):
        i = HEADS.index(arm)
        r = radial_mass[:, i]
        idx, stats = concentration(r)
        mean = float(r.mean() * cos[:, i].mean())
        info[arm] = dict(**stats, independent=mean, covariance=float(dot[:, i].mean() - mean),
                         top=dot[idx].sum(0).tolist(), total=dot.sum(0).tolist())
    return info


def screen(full, outside, tables, big, history):
    views = [np.array(x) for x in (full['avg'], full['macro'], outside['avg'])]
    signal = all((x[0, :2] > np.maximum(0., x[1:, :2].max(0))).all() for x in views)
    dual = tables['dual']['arms']
    rank = all(x > y for key in (*ARMS[1:], 'lexical')
               for x, y in zip(dual['learned'], dual[key], strict=True))
    other = all(dual['learned'][i] - big['learned'][i] > dual['lexical'][i] - big['lexical'][i]
                for i in (0, 1))
    retain = all(tables[k]['arms']['learned'][i] >= tables[k]['arms']['lexical'][i]
                 for k in ('ordinary', 'agree') for i in (0, 2))
    exposure = sum(x['learned']['test'] for x in history.values()) <= 0
    return dict(signal=signal, rank=rank, outside=other, retain=retain, exposure=exposure)
