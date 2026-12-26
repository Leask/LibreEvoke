"""FIT-only cancellation bounds, not a learned head or a search evaluation."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l19_head import bank
from l111_eval import interval
from l111_pairs import lexical, margins, read
from l111_query import PARENT
from l111_reach import RADIUS
from l111_train import config


def movable(x, groups):
    """Each group shares one multiplier, independently per comparison."""
    _, index = np.unique(groups, return_inverse=True)
    by_group = np.zeros((len(x), index.max() + 1))
    np.add.at(by_group.T, index, x.T)
    return np.abs(by_group).sum(1)


def main():
    check(digest(OUT / 'lock.json') == PARENT and config() == receipt('lock')['config'], 'Parent')
    q, origin, *_ = bank('cross', 'query')
    d = bank('cross', 'document')[0]
    e, g = read('fit')
    alpha = receipt('lock')['stats']['calibration']['alpha']
    m = alpha * margins(*lexical(), e).ravel()
    queries = e[:, :2].ravel()
    win, lose = e[:, [2, 3]].ravel(), e[:, [3, 2]].ravel()
    rng = np.random.default_rng(11106)
    extent = {k: np.empty_like(m) for k in ('free', 'token', 'radial', 'strength')}
    shuffled = np.empty((8, len(m)))
    counts = []
    for j in np.unique(queries):
        ix = np.flatnonzero(queries == j)
        pos = slice(q.indptr[j], q.indptr[j + 1])
        left, right = (d[k[ix]][:, q.indices[pos]].astype('d') for k in (win, lose))
        x = (left - right).toarray() * q.data[pos]
        m[ix] += x.sum(1)
        ids = origin[pos]
        counts.append(len(np.unique(ids)))
        extent['free'][ix] = np.abs(x).sum(1)
        extent['radial'][ix] = np.abs(x.sum(1))
        extent['token'][ix] = movable(x, ids)
        strong = q.data[pos] > np.median(q.data[pos])
        extent['strength'][ix] = movable(x, 2 * ids + strong)
        for trial in shuffled:
            trial[ix] = movable(x, rng.permutation(ids))
    _, bins = np.unique(g, return_inverse=True)

    def success(shift):
        correct = ((m + RADIUS * shift).reshape(-1, 2) > 0.).all(1)
        return np.bincount(bins, weights=correct) / np.bincount(bins)

    score = {k: success(v) for k, v in extent.items()}
    score['base'] = success(0.)
    score['random'] = np.mean([success(v) for v in shuffled], axis=0)
    for a, b in [('free', 'strength'), ('strength', 'token'), ('token', 'radial')]:
        check((extent[a] >= extent[b] - 1.e-10).all(), 'Triangle inequality')
    out = dict(parent=PARENT, code=digest(Path(__file__)), mean_origins=float(np.mean(counts)),
               means={k: float(v.mean()) for k, v in score.items()},
               contrasts={k: interval(v - score['token']) for k, v in score.items()})
    bind(OUT / 'origins.json', out)
    print(out)


if __name__ == '__main__':
    main()
