"""Post-hoc occupancy of the two existing FIT supports, no new cap or cutoff."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_cap import ceiling, prune
from l2_local_run import FIT, inputs
from l2_probe_run import BUDGET


def occupancy(q, d, sizes, grade):
    n = d.shape[0]
    check(q.shape[0] == len(sizes) and d.shape[1] == q.shape[1]
          and n == sizes.sum() == len(grade) and (sizes > 0).all(), 'Shape')
    check(all(x.has_canonical_format and np.isfinite(x.data).all() and (x.data > 0).all()
              for x in (q, d)), 'Noncanonical or nonpositive')
    q = q.sign().astype(np.int32)
    d = d.sign().astype(np.int32)
    df = d.getnnz(axis=0)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    key = d.tocsc().T
    rows, exact = [], []
    for start in range(0, len(sizes), 16):
        hits = (q[start:start + 16] @ key).toarray()
        for k, v in enumerate(hits):
            i = start + k
            a = starts[i]
            sl = slice(a, a + sizes[i])
            target = v[sl][grade[sl] == 3]
            if target.size:
                exact.append([target.mean(), (target == 0).mean(), (target == 1).mean()])
            active = q.indices[q.indptr[i]:q.indptr[i + 1]]
            p = df[active] / n
            check(v.sum() == df[active].sum(), 'Visit conservation')
            rows.append([v.mean(), (v > 0).mean(), 1. - np.prod(1. - p),
                         (v == 1).mean(), np.max(p, initial=0.)])
    check(len(exact) > 0, 'No E')
    mean, actual, expected, single, maximum = np.mean(rows, axis=0)
    e, empty, one = np.mean(exact, axis=0)
    return dict(lists=len(rows), with_e=len(exact), hits=mean, covered=actual, random=expected,
                single=single, largest=maximum, exact_hits=e, exact_zero=empty, exact_one=one)


def run():
    _, _, grade, sizes = inputs()
    q = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[:FIT]
    d = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[:len(grade)], 348)
    spec = ceiling(d.getnnz(axis=0), q.getnnz(axis=0))
    check(spec['cap'] == 3727 and d.nnz == 8377195, 'Not k01')
    h, _, _, _ = prune(d, spec['cap'])
    check(h.nnz == 6666291, 'Cap support')
    return dict(base=occupancy(q, d, sizes, grade), capped=occupancy(q, h, sizes, grade),
                budget=digest(BUDGET / 'receipt.json'), code=digest(Path(__file__)))


if __name__ == '__main__':
    print(json.dumps(run(), allow_nan=False, sort_keys=True))
