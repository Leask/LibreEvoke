"""Measure document-frequency pricing errors without retrieval scores."""

import itertools

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Support:
    """Read only the nonzero positions of a compact sparse matrix."""

    def __init__(self, matrix, limit):
        require(matrix.format == 'csr' and matrix.has_canonical_format, 'CSR')
        self.rows, self.width = matrix.shape
        matrix.check_format(full_check=True)
        self.indices = matrix.indices
        self.offset = matrix.indptr
        self.lengths = np.diff(self.offset)
        require(len(self.lengths) and self.lengths.min() > 0 and self.lengths.max() <= limit,
                'Row budget')
        require(np.isfinite(matrix.data).all() and np.all(matrix.data > 0), 'Positive')
        require(self.indices.min() >= 0 and self.indices.max() < self.width, 'Keys')
        self.df = np.bincount(self.indices, minlength=self.width)
        require(self.df.max() <= self.rows and self.df.sum() == matrix.nnz, 'Counts')
        self.matrix = matrix

    def sampled(self, ids):
        ids = np.asarray(ids)
        require(ids.ndim == 1 and ids.dtype.kind in 'iu' and ids.size
                and ids.min() >= 0 and ids.max() < self.rows
                and len(np.unique(ids)) == len(ids), 'Sample')
        data = self.matrix[ids]
        counts = np.bincount(data.indices, minlength=self.width)
        require(counts.sum() == self.lengths[ids].sum() and np.all(counts <= self.df), 'Subset')
        return counts

    def work(self, counts):
        require(counts.shape == self.df.shape and counts.dtype.kind == 'i' and counts.min() >= 0,
                'Key counts')
        work = np.add.reduceat(counts[self.indices], self.offset[:-1])
        require(work.sum() == self.df @ counts, 'Visit conservation')
        return work


class Groups:
    """Sample rows matched on compact support size or thread multiplicity."""

    def __init__(self, label, selected):
        self.label, self.group, self.size = np.unique(
            label, return_inverse=True, return_counts=True)
        self.order = np.argsort(self.group, kind='stable')
        self.start = self.size.cumsum() - self.size
        self.need = np.bincount(self.group[selected], minlength=len(self.size))
        self.target = np.sort(self.need[self.need > 0])[::-1]

    def take(self, rng, group, n):
        a = self.start[group]
        return self.order[a + rng.choice(self.size[group], size=n, replace=False)]

    def matched(self, rng):
        ids = np.concatenate([self.take(rng, g, self.need[g]) for g in np.flatnonzero(self.need)])
        np.testing.assert_array_equal(np.bincount(self.group[ids], minlength=len(self.size)), self.need)
        return ids

    def threads(self, rng):
        # Eligibility only grows, so draw and remove from the unused prefix.
        pool = np.argsort(-self.size, kind='stable')
        sizes = -self.size[pool]
        first, chunks = 0, []
        for n in self.target:
            stop = np.searchsorted(sizes, -n, side='right')
            require(first < stop, 'No eligible unused thread')
            slot = rng.integers(first, stop)
            pool[first], pool[slot] = pool[slot], pool[first]
            chunks.append(self.take(rng, pool[first], n))
            first += 1
        ids = np.concatenate(chunks)
        actual = np.unique(self.group[ids], return_counts=True)[1]
        np.testing.assert_array_equal(np.sort(actual)[::-1], self.target)
        return ids


def p95(x):
    return np.sort(x)[(95 * len(x) - 1) // 100]


def reference(keys, truth, sample):
    pairs = wrong = tied = mass = loss = half = 0
    for i, j in itertools.combinations(map(int, keys), 2):
        gap = int(truth[i]) - int(truth[j])
        if not gap:
            continue
        diff = int(sample[i]) - int(sample[j])
        mistake = int(gap * diff < 0)
        tie = int(diff == 0)
        pairs += 1
        wrong += mistake
        tied += tie
        mass += abs(gap)
        loss += abs(gap) * mistake
        half += abs(gap) * tie
    return pairs, wrong, tied, mass, loss, half


class Benchmark:
    def __init__(self, q, docs):
        require(q.width == docs.width, 'Vocabulary')
        self.q = q
        self.docs = docs
        self.cost = q.work(docs.df)
        require(self.cost.min() > 0, 'Undefined visit error')
        owner, left, right = [], [], []
        for i, (a, b) in enumerate(zip(q.offset[:-1], q.offset[1:], strict=True)):
            x, y = np.triu_indices(b - a, k=1)
            owner.append(np.full(len(x), i, dtype=int))
            left.append(q.indices[x + a])
            right.append(q.indices[y + a])
        l, r = np.concatenate(left), np.concatenate(right)
        gap = docs.df[l] - docs.df[r]
        self.true_ties = int((gap == 0).sum())
        active = gap != 0
        require(active.any(), 'No unequal DF')
        self.owner = np.concatenate(owner)[active]
        self.high = np.where(gap > 0, l, r)[active]
        self.low = np.where(gap > 0, r, l)[active]
        self.gap = np.abs(gap[active])

    def per_query(self, counts):
        delta = counts[self.high] - counts[self.low]
        wrong, tie = delta < 0, delta == 0
        weights = (None, wrong, tie, self.gap, self.gap * wrong, self.gap * tie)
        return np.stack([np.bincount(self.owner, w, minlength=self.q.rows)
                         for w in weights], axis=1).astype(np.int64)

    def report(self, counts, n, prefix=None):
        require(0 < n <= self.docs.rows and counts.max() <= n, 'Scale')
        visits = self.q.work(counts)
        rows = self.per_query(counts)
        if prefix is not None:
            reference_rows, reference_visits = prefix
            np.testing.assert_array_equal(rows[:len(reference_rows)], reference_rows)
            np.testing.assert_array_equal(visits[:len(reference_visits)], reference_visits)
        estimate = visits * float(self.docs.rows) / n
        pairs, wrong, ties, mass, error, ambiguous = rows.sum(axis=0)
        valid = rows[:, 3] > 0
        macro = (rows[valid, 4] + .5 * rows[valid, 5]) / rows[valid, 3]
        return dict(n=int(n), pairs=int(pairs), true_ties=self.true_ties,
                    informative=int(valid.sum()), wrong=int(wrong), ties=int(ties),
                    mass=int(mass), wrong_mass=int(error), tie_mass=int(ambiguous),
                    pooled=float((error + .5 * ambiguous) / mass), macro=float(macro.mean()),
                    unweighted=float((wrong + .5 * ties) / pairs),
                    mean_error=float(estimate.mean() / self.cost.mean() - 1.),
                    p95_error=float(p95(estimate) / p95(self.cost) - 1.),
                    query_mae=float(np.abs(estimate / self.cost - 1.).mean()))


def qualifies(record):
    return (abs(record['mean_error']) <= .02 and abs(record['p95_error']) <= .02
            and record['pooled'] <= .01)
