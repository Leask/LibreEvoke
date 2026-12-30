"""Unlabeled, roster-ordered positive FP16 sparse codes."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l15_slates import DATA
from l19_context import WIDTH
from l153_run import identity
from l156_response import stats


def roster():
    src = Path('../banks-v1131')
    meta = json.loads((src / 'results/fit.json').read_text())['scores']
    path = src / 'data/banks.json'
    check(meta['passed'] and digest(path) == meta['inventory'], 'Roster')
    banks = json.loads(path.read_text())['banks']
    check(list(map(len, banks)) == [1024, 1024], 'Banks')
    qs, docs = set(), set()
    for bank in banks:
        for q, row in bank:
            check(len(row) == 8, 'Row')
            qs.add(q)
            docs.update(row)
    check(len(qs) == 2048 and len(docs) == 16384, 'Duplicate')
    return banks


def chunks(text, size):
    for j in range(0, len(text), size):
        lengths = list(map(len, text[j:j + size]))
        yield j + np.argsort(lengths, kind='stable')


def compact(x, limit):
    check(np.isfinite(x.data).all(), 'Invalid')
    y = cut(x, limit)
    y.data = y.data.astype('e').astype('f')
    check(y.has_canonical_format and np.isfinite(y.data).all() and np.all(y.data > 0.), 'Values')
    count = np.diff(y.indptr)
    check(count.min() > 0 and count.max() <= limit, 'Support')
    return y


def replay(path, expected):
    check(digest(path) == expected['sha'], 'Archive')
    with np.load(path, allow_pickle=False) as z:
        x = sparse.csr_matrix((z['v'].astype('f'), z['i'].astype('i'), z['p'].astype('i')),
                              shape=(expected['rows'], WIDTH))
    check(identity(x) == expected['matrix'], 'Matrix')
    return x


def save(mode, key, x, pilot):
    check(x.shape[1] == WIDTH and x.has_canonical_format, 'Dimension')
    path = DATA / (mode + '-' + key + '.npz')
    if pilot is not None:
        prefix = replay(DATA / ('smoke-' + key + '.npz'), pilot)
        check(identity(x[:prefix.shape[0]]) == identity(prefix), 'Pilot drift')
    with path.open('xb') as f:
        np.savez(f, p=x.indptr, i=x.indices.astype('uint16'), v=x.data.astype('e'))
    info = dict(rows=x.shape[0], nnz=x.nnz, matrix=identity(x), sha=digest(path),
                active=int(len(np.unique(x.indices))), shortest=int(np.diff(x.indptr).min()))
    replay(path, info)
    return info


def agreement(a, b):
    check(a.shape == b.shape, 'Unmatched')
    freq, x = stats(a, np.arange(a.shape[0]))
    other, y = stats(b, np.arange(b.shape[0]))
    both = (freq > 0.) & (other > 0.)
    check(both.any(), 'No overlap')
    return dict(shared=int(both.sum()), df_l1=float(abs(freq - other).sum()),
                overlap=float(np.minimum(freq, other).sum() / np.maximum(freq, other).sum()),
                mean_log_gap=float(np.mean(abs(np.log(x[both] / y[both])))))
