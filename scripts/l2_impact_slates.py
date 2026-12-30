"""Prepare per-fold frozen full-corpus competition for impact training."""

import json

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_disjoint import ORDER, SIZE
from l2_fiqa_run import parent, run
from l2_partner import K
from l2_view_anchor import DOMAINS, VIEW, calibration, front, visit

SOURCE = '9359cd351ff355c3da733ee93c10f4be968715a7f715a80efbb7e11d1dd4efe9'


def cohort():
    root, meta = parent('u5401', SOURCE)
    corpus, _ = parent('u5201', VIEW)
    roles = json.loads((root / 'roles.json').read_text())
    n = SIZE * len(DOMAINS)
    check(meta['parent'] == VIEW and meta['order'] == ORDER, 'Provenance')
    check(len(set(roles['ids'])) == len(set(roles['groups'])) == n
          and roles['sources'] == list(DOMAINS) * SIZE
          and roles['folds'] == [i % 5 for i in range(SIZE) for _ in DOMAINS], 'Cohort')
    q, lq = [sparse.load_npz(root / (k + '.npz')) for k in ('q', 'lq')]
    d, ld = [sparse.load_npz(corpus / (k + '.npz')) for k in ('d', 'ld')]
    check(q.shape == (n, 32768) and d.shape == (233009, 32768)
          and ld.shape == (d.shape[0], lq.shape[1]) and lq.shape[0] == n, 'Shape')
    return roles, q, d, lq.astype(float), ld


def slate(values, pos):
    check(len(set(pos)) == len(pos) > 0, 'Positive set')
    check(min(pos) >= 0 and max(pos) < len(values), 'Bounds')
    ids = front(values, K + len(pos))
    best = values[ids[:K]]
    tau = max(best.std(), .01 * best.max(), 1.e-6)
    bg = ids[~np.isin(ids, pos)][:K]
    return np.r_[bg, pos], tau


def setup(roles, q, d, lq, ld):
    q = cut(q, 64).astype(float)
    dt, lt = d.T.tocsr(), ld.T.tocsr()
    n = q.shape[0]
    work = visit(q, dt) + visit(lq, lt)
    folds = np.asarray(roles['folds'])
    power = np.empty((n, 2))
    width = K + max(map(len, roles['gold']))
    valid = np.arange(width) < K + np.asarray(list(map(len, roles['gold'])))[:, None]
    doc = np.zeros((5, n, width), dtype=np.int32)
    lex = np.zeros_like(doc, dtype=float)
    frozen = np.zeros_like(lex)
    tau = np.empty((5, n))
    for step in range(2):
        if step:
            alpha = calibration(power, folds, n)
        for i in range(0, n, 16):
            part = slice(i, i + 16)
            x = (q[part] @ dt).toarray()
            y = (lq[part] @ lt).toarray()
            if not step:
                for j, v in enumerate((x, y)):
                    power[part, j] = np.mean(np.partition(v, -10)[:, -10:] ** 2, axis=1)
                continue
            for f in range(5):
                a = alpha[f]
                for offset, row in enumerate(x + a * y):
                    h = i + offset
                    indices, tau[f, h] = slate(row, roles['gold'][h])
                    key = f, h, valid[h]
                    doc[key] = indices
                    lex[key] = a * y[offset, indices]
                    frozen[key] = row[indices]
                    if h < 32:
                        left = d[indices].astype(float) @ q[h].toarray().ravel()
                        right = ld[indices].astype(float) @ lq[h].toarray().ravel()
                        np.testing.assert_allclose(left + a * right, frozen[key], atol=1.e-12, rtol=1.e-12)
            if i + len(x) in (32, 256, n):
                print('Slates verified', i + len(x), flush=True)
    check(np.isfinite(tau).all() and tau.min() > 0. and np.isfinite(frozen).all(), 'Bad score')
    return dict(doc=doc, lex=lex, frozen=frozen, tau=tau, alpha=alpha, power=power,
                valid=valid, work=work, ids=roles['ids'], folds=folds, groups=roles['groups'])


def experiment(out):
    rows = setup(*cohort())
    path = out / 'slates.npz'
    with path.open('xb') as f:
        np.savez(f, **rows)
    summary = dict(n=len(rows['ids']), width=rows['doc'].shape[-1], scale=rows['alpha'].tolist())
    return dict(parent=SOURCE, files={path.name: digest(path)}, summary=summary)


if __name__ == '__main__':
    run('L2.54b-competition', experiment)
