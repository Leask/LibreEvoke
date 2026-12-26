"""After training: independent pair feasibility, NOT a serving policy."""

from contextlib import chdir
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import bind, check, digest
from l13_data import paired
from l15_slates import OUT, receipt
from l18_train import load
from l19_eval import labels
from l19_head import WIDTH, bm25, blocks
from l19_train import SIGNALS, config


def frozen(name, role):
    return sparse.vstack([sparse.csr_matrix((z['values'].astype('f'), z['ids'], z['ptr']),
                                            shape=(len(z['ptr']) - 1, WIDTH))
                          for z in blocks(name, role)], format='csr')


def radii(q, pos, neg, gap):
    """Minimum relative impact change to tie one wrong pair in real arithmetic."""
    absorb = np.asarray(q.multiply(pos + neg).sum(1)).ravel()
    leverage = np.asarray(q.multiply(abs(pos - neg)).sum(1)).ravel()

    def radius(denom):
        return np.divide(gap, denom, out=np.full(len(gap), np.inf), where=denom > 0)

    return radius(absorb), radius(leverage)


def examine(name, alpha, target):
    selected, _ = labels(name)
    with chdir(SIGNALS):
        ds, _, teacher = load('eval' if name == 'esci' else 'wands')
    ids, y, known = ds['ids'], ds['gains'], ds['judged']
    rows = np.repeat(np.arange(len(ids)), ids.shape[1])
    lq, ld = bm25(name, selected)
    lex = paired(lq, ld, rows, ids.ravel()).reshape(ids.shape)
    q = frozen(name, 'query')[selected]
    d = frozen(name, 'document')
    base = paired(q, d, rows, ids.ravel()).reshape(ids.shape) + alpha * lex
    take = known[:, :, None] & known[:, None, :]
    take &= (y[:, :, None] > y[:, None, :]) & (teacher[:, :, None] > teacher[:, None, :])
    r, i, j = np.where(take & (base[:, :, None] < base[:, None, :]))
    check(len(r) == target, 'Pair set drift')
    doc, query = radii(q[r].astype('d'), d[ids[r, i]].astype('d'), d[ids[r, j]].astype('d'),
                       base[r, j].astype('d') - base[r, i].astype('d'))
    check((doc <= query + 1.e-9).all(), 'Non-negative impacts expected')
    return {k: {str(p): int((v < p / 100.).sum()) for p in (1, 5, 10, 25)}
            for k, v in [('doc', doc), ('query', query)]}


def main():
    review, audit, lock = receipt('review'), receipt('audit'), receipt('lock')
    check(config() == lock['config'] and audit['lock'] == digest(OUT / 'lock.json'), 'Lock')
    check(review['audit'] == digest(OUT / 'audit.json'), 'Review')
    results = {n: examine(n, lock['stats']['alpha'], v['native']['good_teacher'])
               for n, v in review['results'].items()}
    bind(OUT / 'bounds.json', dict(results=results, code=digest(Path(__file__)),
                                   review=digest(OUT / 'review.json')))
    print(results)


if __name__ == '__main__':
    main()
