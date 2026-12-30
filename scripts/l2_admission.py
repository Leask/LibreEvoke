"""Learn offline list admission, retaining exact per-key D96 quotas."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from l1_encode import check
from l2_rank_credit import METHODS

SEED = 26802
MODES = ('Full', 'Cut', 'Impact', 'Unit', *METHODS)
RIDGE = .001


class Catalog:
    """Posting positions index one canonical CSR; free slots are grouped by key."""

    def __init__(self, sem, words, floor=32, limit=96):
        check(sem.format == 'csr' and sem.has_canonical_format and 0 < floor < limit, 'Input order')
        n, v = sem.shape
        count = np.diff(sem.indptr)
        check(count.min() > 0 and count.max() <= 192 and words.shape == (n,), 'Shape')
        check((sem.data > 0.).all() and np.isfinite(sem.data).all() and (words >= 0).all(), 'Values')
        check(sem.nnz < 2 ** 31 and n < 2 ** 31, 'Range')
        self.sem = sem
        self.doc = np.repeat(np.arange(n, dtype='i4'), count)
        key = sem.indices
        x = sem.data
        self.rank = np.empty(sem.nnz, 'u1')
        ordinal = np.arange(1, count.max() + 1, dtype='u1')
        for a, b in zip(sem.indptr[:-1], sem.indptr[1:], strict=True):
            order = np.lexsort((key[a:b], -x[a:b]))
            self.rank[a:b][order] = ordinal[:b - a]
        self.protect = self.rank <= floor
        self.cut = self.rank <= limit
        self.df = np.bincount(key, minlength=v)
        protected = np.bincount(key[self.protect], minlength=v)
        self.cap = np.bincount(key[self.cut], minlength=v)
        self.slots = self.cap - protected
        self.active = (self.slots > 0) & (self.cap < self.df)
        # Store position + 1 so even the first occurrence survives sparse filtering.
        ids = np.arange(1, sem.nnz + 1, dtype='i4')
        ids[self.protect | ~self.active[key]] = 0
        c = sparse.csr_matrix((ids, key.copy(), sem.indptr.copy()), shape=sem.shape)
        c.eliminate_zeros()
        c = c.tocsc()
        self.offset, self.pool = c.indptr, c.data - 1
        np.testing.assert_array_equal(np.diff(self.offset), (self.df - protected) * self.active)
        self.log_df = np.log(np.maximum(self.df, 1) / n)
        start = sem.indptr[:-1]
        total = np.add.reduceat(x, start, dtype=float)
        self.norm = np.sqrt(np.add.reduceat(np.square(x, dtype=float), start))
        peak = np.maximum.reduceat(x, start)
        avg = np.add.reduceat(x * self.log_df[key], start) / total
        self.profile = np.column_stack([np.log(self.norm), np.log(peak.astype(float)),
                                        2. * np.log(total / self.norm), np.log1p(words), avg])

    def raw(self, i):
        d = self.doc[i]
        return np.column_stack([np.log(self.sem.data[i].astype(float)), np.log(self.rank[i].astype(float)),
                                self.profile[d, :4], self.log_df[self.sem.indices[i]], self.profile[d, 4]])

    def features(self, i, scale):
        z = np.clip((self.raw(i) - scale[0]) / scale[1], -5., 5.)
        return np.column_stack([z, z[:, :1] * z[:, 2:], z[:, 1:2] * z[:, 2:]])

    def sample(self, targets, rng):
        d, k, r = [targets[key] for key in ('doc', 'key', 'rank')]
        check((d >= 0).all() and (d < self.sem.shape[0]).all(), 'Doc range')
        check((k >= 0).all() and (k < len(self.df)).all() and self.active[k].all(), 'Free key')
        order = np.lexsort((d, k))
        # Within each key the posting pool is sorted by document (therefore also CSR position).
        left = np.empty(len(k), 'i4')
        for group in np.split(order, np.flatnonzero(np.diff(k[order])) + 1):
            key = k[group[0]]
            a, b = self.offset[key:key + 2]
            left[group] = a + np.searchsorted(self.pool[a:b], self.sem.indptr[d[group]])
        check((left < self.offset[k + 1]).all(), 'Outside list')
        p = self.pool[left]
        np.testing.assert_array_equal(self.doc[p], d)
        np.testing.assert_array_equal(self.sem.indices[p], k)
        np.testing.assert_array_equal(self.rank[p], r)
        n = np.diff(self.offset)[k]
        rival = rng.integers(self.offset[k, None], (self.offset[k] + n - 1)[:, None], size=(len(d), 8))
        other = self.pool[rival + (rival >= left[:, None])]
        check((other != p[:, None]).all() and (self.sem.indices[other] == k[:, None]).all(), 'Pairing')
        return p, other

    def variant(self, mode, trained):
        if mode == 'Full':
            return self.sem
        keep = self.cut.copy()
        if mode != 'Cut':
            i = self.pool
            d, k = self.doc[i], self.sem.indices[i]
            if mode in METHODS:
                score = np.empty(len(i))
                for a in range(0, len(i), 65536):
                    sl = slice(a, a + 65536)
                    score[sl] = self.features(i[sl], trained['scale']) @ trained[mode]
            elif mode in ('Impact', 'Unit'):
                score = self.sem.data[i].astype(float)
                if mode == 'Unit':
                    score /= self.norm[d]
            else:
                raise ValueError(mode)
            check(np.isfinite(score).all(), 'Score')
            order = np.lexsort((d, self.rank[i], -score, k))
            np.testing.assert_array_equal(k[order], k)
            take = np.arange(len(i)) - self.offset[k] < self.slots[k]
            keep[i[order]] = take
        check(keep[self.protect].all(), 'Dropped protected position')
        np.testing.assert_array_equal(np.bincount(self.sem.indices[keep], minlength=len(self.df)), self.cap)
        out = self.sem.copy()
        out.data[~keep] = 0.
        out.eliminate_zeros()
        np.testing.assert_array_equal(out.data, self.sem.data[keep])
        return out


def objective(w, x, weights):
    gap = x @ w
    value = weights @ np.logaddexp(0., -gap) + .5 * RIDGE * (w @ w)
    gradient = RIDGE * w - (weights * expit(-gap)) @ x
    return value, gradient


def train(x, credit):
    check(x.ndim == 3 and len(x) == len(credit) and (credit >= 0.).all() and credit.sum() > 0., 'Targets')
    mask = credit > 0.
    a = credit[mask]
    weights = np.repeat(a / (a.sum() * x.shape[1]), x.shape[1])
    pairs = x[mask].reshape(len(weights), -1)
    opts = dict(maxiter=256, gtol=1.e-7, ftol=1.e-13)
    fit = minimize(objective, np.zeros(pairs.shape[1]), args=(pairs, weights),
                   jac=True, method='L-BFGS-B', options=opts)
    err = float(np.max(abs(fit.jac)))
    check(fit.success and err <= 1.e-5 and fit.fun <= np.log(2.) + 1.e-10, 'Convergence')
    return fit.x, dict(iterations=int(fit.nit), loss=float(fit.fun), gradient=err, pairs=len(weights))


def learn(catalog, targets):
    rng = np.random.default_rng(SEED)
    raw = catalog.raw(rng.choice(catalog.pool, 131072, replace=True))
    scale = np.stack([raw.mean(0), np.maximum(raw.std(0), 1.e-6)])
    pos, neg = catalog.sample(targets, rng)
    x = np.empty((*neg.shape, 20))
    for a in range(0, len(pos), 8192):
        sl = slice(a, a + 8192)
        centered = catalog.features(pos[sl], scale)
        rivals = catalog.features(neg[sl].ravel(), scale).reshape(len(centered), 8, -1)
        x[sl] = centered[:, None, :] - rivals
    model, summary = dict(scale=scale), {}
    for j, name in enumerate(METHODS):
        model[name], summary[name] = train(x, targets['credit'][:, j])
    return model, summary
