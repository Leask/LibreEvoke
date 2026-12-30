"""Six-way corrections to the frozen Energy support. No judgments as inputs."""

import itertools

import numpy as np


def groups(d, kept):
    df, after = (x.getnnz(axis=0).astype(np.int64) for x in (d, kept))
    if d.shape != kept.shape or (after > df).any():
        raise ValueError('Unexpected posting count')
    bins = np.searchsorted([2 * d.shape[0], 20 * d.shape[0]], 100 * df, side='left')
    return 2 * bins + (2 * after < df)


def apply(kept, bins, u):
    if (u.shape != (6,) or not np.isfinite(u).all() or np.max(np.abs(u)) > .250000001
            or abs(u.sum()) > 1.e-9 or bins.shape != (kept.shape[1],)):
        raise ValueError('Bad correction')
    out = kept.copy()
    values = kept.data * (1. + u[bins[kept.indices]])
    out.data = values.astype(np.float16).astype(np.float32)
    if not np.isfinite(out.data).all() or not (out.data > 0.).all():
        raise ValueError('Lost FP16 support')
    return out


def moments(q, d, kept, bins, sizes, scale):
    """Centered per-query Gram matrices for six predictors plus the residual."""
    if (q.shape[0] != len(sizes) or d.shape[0] != sum(sizes) or (sizes < 1).any()
            or not np.isfinite(scale) or scale <= 0.):
        raise ValueError('Invalid roster')
    v = q.astype(float) / scale
    energy, original = (item.astype(float).tocsc().T for item in (kept, d))
    rng = np.random.default_rng(22020)
    offsets = np.r_[0, sizes.cumsum()]
    sums = {key: np.zeros((7, 7)) for key in ('Joint', 'Pool', 'Sham')}
    direct = dict.fromkeys(sums, 0.)
    probe = np.r_[np.linspace(-.2, .2, 6), -1.]
    for a in range(0, len(sizes), 16):
        part = v[a:a + 16]
        raw = (part @ original).toarray()
        compressed = (part @ energy).toarray()
        block = np.empty((*raw.shape, 7))
        for g in range(6):
            row = part.copy()
            row.data[bins[row.indices] != g] = 0.
            row.eliminate_zeros()
            block[:, :, g] = (row @ energy).toarray()
        if not np.allclose(block[:, :, :6].sum(axis=2), compressed, rtol=1.e-11, atol=1.e-11):
            raise ValueError('Nonadditive groups')
        block[:, :, 6] = raw - compressed
        for i, full in enumerate(block, a):
            local = full[offsets[i]:offsets[i + 1]]
            for key, rows in [('Joint', local), ('Sham', local), ('Pool', full)]:
                x = rows - rows.mean(axis=0)
                if key == 'Sham':
                    x[:, -1] = rng.permutation(x[:, -1])
                sums[key] += x.T @ x / len(x)
                direct[key] += np.mean((x @ probe) ** 2)
    for key, gram in sums.items():
        if not np.isclose(probe @ gram @ probe, direct[key], rtol=1.e-10, atol=1.e-10):
            raise ValueError('Direct loss mismatch')
        gram /= len(sizes)
    sums['Independent'] = sums['Joint'].copy()
    h = sums['Independent'][:6, :6]
    h[:] = np.diag(np.diag(h))
    return sums


def solve(gram):
    """Enumerate box faces; KKT signs certify a global optimum on a convex face."""
    h, b = gram[:6, :6], gram[:6, 6]
    if (gram.shape != (7, 7) or not np.isfinite(gram).all()
            or not np.allclose(gram, gram.T) or np.linalg.eigvalsh(h).min() < -1.e-10):
        raise ValueError('Invalid quadratic')
    for pattern in itertools.product((0, -1, 1), repeat=6):
        s = np.asarray(pattern)
        free = np.flatnonzero(s == 0)
        u = .25 * s
        if abs(s.sum()) > len(free):
            continue
        if len(free):
            # Equality multiplier uses the half-gradient convention.
            mat = np.ones((len(free) + 1, len(free) + 1))
            mat[:-1, :-1] = h[np.ix_(free, free)]
            mat[-1, -1] = 0.
            rhs = np.r_[(b - h @ u)[free], -u.sum()]
            z = np.linalg.lstsq(mat, rhs, rcond=None)[0]
            u[free], lam = z[:-1], z[-1]
        else:
            slack = b - h @ u
            lam = .5 * (slack[s < 0].max() + slack[s > 0].min())
        grad = h @ u - b + lam
        kkt = np.max(np.abs(np.clip(u - grad, -.25, .25) - u))
        if max(abs(u.sum()), kkt) <= 1.e-10:
            direction = np.r_[u, -1.]
            return dict(u=u.tolist(), multiplier=float(lam), kkt=float(kkt),
                        loss=float(direction @ gram @ direction), gram=gram.tolist())
    raise ValueError('No certified minimizer')


def decide(markets):
    if set(markets) != {'jp', 'es'}:
        raise ValueError('Incomplete transfer')
    checks = {}
    for loc, market in markets.items():
        if market['source'] != {'jp': 'es', 'es': 'jp'}[loc]:
            raise ValueError('Fitting on target')
        d, stats = market['diffs'], market['stats']
        checks[loc] = dict(
            preservation=stats['Joint']['variance'] <= .9 * stats['Energy']['variance']
            and d['Energy']['variance']['ci'][1] < 0.,
            controls=all(d[name]['variance']['mean'] < 0. for name in ('Pool', 'Independent', 'Sham')),
            retention=min(d['zero'][name]['ci'][0] for name in ('ndcg', 'strict')) >= -.002,
            exposure=d['zero']['known_e_100']['mean'] >= -.002,
            gain=d['Energy']['ndcg']['mean'] > 0.)
    gain = sum(m['diffs']['Energy']['ndcg']['mean'] for m in markets.values()) / 2
    return dict(advance=gain >= .001 and all(all(row.values()) for row in checks.values()),
                gain=gain, checks=checks)
