"""Bounds on representable within-query changes for two nine-column bases."""

import numpy as np

from l1_encode import check
from l1126_cycles import split


def centered(keys, z):
    _, q, n = np.unique(keys[:, 0], return_inverse=True, return_counts=True)
    means = np.zeros((len(n), z.shape[1]))
    np.add.at(means, q, z)
    return z - (means / n[:, None])[q]


def core(keys):
    """Edges left after repeatedly removing degree-one endpoints."""
    live = np.ones(len(keys), bool)
    while live.any():
        q, d = keys[live].T
        keep = (np.bincount(q)[q] >= 2) & (np.bincount(d)[d] >= 2)
        if keep.all():
            break
        live[live] = keep
    return live


def geometry(keys, z):
    x = centered(keys, z)
    residual, _, hp = split(keys, x)
    g = x.T @ x
    h = residual.T @ residual
    hp['total'] = float(np.trace(g))
    hp['interaction'] = float(np.trace(h))
    check(hp['total'] > 0., 'No contrast')
    return g, h, hp


def optimal(g, h):
    # Whiten only the estimable subspace of the scored response.
    e, u = np.linalg.eigh(g)
    valid = e > 1.e-10 * e[-1]
    check(valid.any(), 'No observable direction')
    w = u[:, valid] / np.sqrt(e[valid])
    values, vectors = np.linalg.eigh(w.T @ h @ w)
    check(values.min() >= -1.e-8 and values.max() <= 1. + 1.e-8, 'Not a projection')
    direction = w @ vectors[:, -1]
    return direction / np.max(abs(direction)), values.tolist()


def measure(g, h, direction):
    signal = float(direction @ h @ direction)
    total = float(direction @ g @ direction)
    check(total > 1.e-14 and -1.e-10 <= signal <= total + 1.e-10, 'Transfer')
    return dict(ratio=signal / total, signal=signal, total=total)


def assess(keys, design, chosen=None):
    take = core(keys)
    check(take.any(), 'Acyclic exposure')
    g, h, all_info = geometry(keys, design)
    small, same, sub_info = geometry(keys[take], design[take])
    check(all_info['rank'] == sub_info['rank'], 'Wrong cycle count')
    check(np.allclose(h, same, rtol=1.e-10, atol=1.e-11), 'Lost interaction')
    out = {}
    for name, gram, info in [('all', g, all_info), ('core', small, sub_info)]:
        top, spectrum = optimal(gram, h)
        out[name] = dict(info=info, top=top.tolist(), spectrum=spectrum)
        if chosen is not None:
            out[name]['transfer'] = measure(gram, h, np.asarray(chosen[name]['top']))
    return out


def combine(history, scope):
    arms = ('doc', 'query')
    rows = [{k: hp[k]['target'][scope]['transfer'] for k in arms} for hp in history]
    out = {}
    for key in arms:
        num = sum(x[key]['signal'] for x in rows)
        den = sum(x[key]['total'] for x in rows)
        out[key] = dict(signal=num, total=den, ratio=num / den)
    out['wins'] = sum(all(x['query'][k] > x['doc'][k] for k in ('signal', 'ratio')) for x in rows)
    out['better'] = all(out['query'][k] > out['doc'][k] for k in ('signal', 'ratio'))
    return out
