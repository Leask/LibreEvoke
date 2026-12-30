"""Cross-market document compression and supervised impact calibration."""

import numpy as np
from scipy.optimize import lsq_linear


def prune(d):
    if (not d.has_canonical_format or d.format != 'csr' or not np.isfinite(d.data).all()
            or not d.shape[0] or not (d.data > 0.).all()):
        raise ValueError('Noncanonical documents')
    n, width = d.shape
    df = d.getnnz(axis=0).astype(np.int64)
    rms = np.sqrt(np.bincount(d.indices, np.square(d.data.astype(float)), minlength=width) / n)
    bins = np.searchsorted([2 * n, 20 * n], 100 * df, side='left')
    kept = d.copy()
    kept.data[kept.data <= rms[kept.indices]] = 0.
    kept.eliminate_zeros()
    return kept, rms, bins


def encode(kept, rms, bins, coef):
    if (coef.shape != (6,) or not np.isfinite(coef).all()
            or coef.min() < .5 or coef.max() > 2.):
        raise ValueError('Bad impact parameters')
    item = kept.copy()
    t = rms[item.indices]
    col = 2 * bins[item.indices]
    values = (item.data - t) * coef[col] + t * coef[col + 1]
    item.data = values.astype(np.float16).astype(np.float32)
    if not np.isfinite(item.data).all() or not (item.data > 0).all():
        raise ValueError('FP16 changed support')
    return item


def features(q, kept, sizes, rms, bins):
    if (len(sizes) != q.shape[0] or sizes.sum() != kept.shape[0]
            or not (sizes > 0).all() or not q.has_canonical_format
            or not np.isfinite(q.data).all() or not (q.data > 0).all()):
        raise ValueError('Bad input')
    v = q[np.repeat(np.arange(q.shape[0]), sizes)].astype(float)
    dot = v.multiply(kept.astype(float)).tocsr()
    hit = v.multiply(kept.sign()).tocsr()
    if not (np.array_equal(dot.indices, hit.indices) and np.array_equal(dot.indptr, hit.indptr)):
        raise ValueError('Overlap changed')
    rows = np.repeat(np.arange(kept.shape[0]), np.diff(hit.indptr))
    cols = 2 * bins[hit.indices]
    membership = hit.data * rms[hit.indices]
    x = np.zeros((kept.shape[0], 6))
    np.add.at(x, (rows, cols), dot.data - membership)
    np.add.at(x, (rows, cols + 1), membership)
    if not np.allclose(x.sum(axis=1), np.asarray(dot.sum(axis=1)).ravel(), rtol=1.e-12, atol=1.e-12):
        raise ValueError('Score decomposition')
    return x


def pairs(x, offset, grades, sizes, sham=False):
    if (x.shape != (len(grades), 6) or offset.shape != grades.shape
            or sizes.sum() != len(grades) or not (sizes > 0).all()
            or not np.isin(grades, np.arange(4)).all()):
        raise ValueError('Invalid preferences')
    rng = np.random.default_rng(21801)
    data, target = [], []
    for b, n in zip(sizes.cumsum(), sizes, strict=True):
        y = grades[b - n:b]
        if sham:
            y = rng.permutation(y)
        i, j = np.nonzero(y[:, None] > y)
        if not len(i):
            continue
        i, j = i + b - n, j + b - n
        data.append((x[i] - x[j]) / np.sqrt(len(i)))
        target.append((1. - offset[i] + offset[j]) / np.sqrt(len(i)))
    if not data:
        raise ValueError('No strict preferences')
    return (np.vstack(data) / np.sqrt(len(data)), np.concatenate(target) / np.sqrt(len(data)),
            len(data))


def fit(data, target, count, linear=False):
    if linear:
        data = data[:, ::2] + data[:, 1::2]
    solution = lsq_linear(data, target, bounds=(.5, 2.), method='bvls', tol=1.e-12)
    w = solution.x
    residue = data @ w - target
    error = float(np.max(np.abs(w - np.clip(w - data.T @ residue, .5, 2.))))
    if not solution.success or not error < 1.e-7:
        raise ValueError('Solver did not converge')
    before = data.sum(axis=1) - target
    return dict(coef=(np.repeat(w, 2) if linear else w).tolist(),
                raw_loss=float(before @ before), loss=float(residue @ residue),
                projected=error, lists=count, pairs=len(target))


def decide(markets):
    if set(markets) != {'jp', 'es'}:
        raise ValueError('Incomplete markets')
    checks = {}
    gains = {k: sum(r['diffs'][k]['ndcg']['mean'] for r in markets.values()) / 2
             for k in ('Raw', 'Linear', 'Sham')}
    for loc, report in markets.items():
        new, old = [report['stats'][name] for name in ('Curve', 'zero')]
        diffs = report['diffs']
        checks[loc] = dict(
            ranked=min(diffs['zero'][k]['ci'][0] for k in ('ndcg', 'strict')) >= -.002,
            exposure=diffs['zero']['known_e_100']['mean'] >= -.002,
            size=new['postings'] <= old['postings'] * .90,
            cost=max(new['work'][k] / old['work'][k] for k in ('mean', 'p95')) <= .70,
            reach=new['touched']['mean'] <= old['touched']['mean'] * .90,
            full=not new['empty'],
            linear=diffs['Linear']['ndcg']['mean'] > 0.,
            raw=diffs['Raw']['ndcg']['ci'][0] > 0.)
    advance = bool(min(gains.values()) >= .001 and all(all(v.values()) for v in checks.values()))
    return dict(checks=checks, gains=gains, advance=advance)
