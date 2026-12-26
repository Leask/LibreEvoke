"""Frozen teacher inputs for crossed and unrestricted human train pairs."""

from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l15_slates import DATA, OUT, receipt
from l112_data import constraints, device, inputs, pair_inputs, teacher
from l113_split import PARENT, verify


def load():
    verify()
    inv, extra = receipt('inventory'), receipt('extra')
    for name, rec in [('split', inv), ('expand', extra)]:
        check(rec['code'] == digest(Path(__file__).with_name('l113_' + name + '.py')), name)
    check(inv['parent'] == PARENT and extra['inventory'] == digest(OUT / 'inventory.json'), 'Parent')
    check(digest(DATA / 'splits.npz') == inv['sha'], 'Split digest')
    with np.load(DATA / 'splits.npz', allow_pickle=False) as z:
        grouped = dict(z)
    src = inputs()
    fit = pair_inputs(src, 'fit')
    check(np.array_equal(grouped['edges'], fit['e']) and np.array_equal(grouped['g'], fit['g']),
          'Pool drift')
    for key, sha in extra['files'].items():
        check(digest(DATA / key) == sha, key)
    paths = [DATA / k for k in sorted(extra['files']) if k.startswith('block-')]
    docs = sparse.vstack([src[1], *[sparse.load_npz(k) for k in paths]], format='csr')
    lex = sparse.vstack([src[2][1], sparse.load_npz(DATA / 'lexical.npz')], format='csr')
    check(docs.shape[0] == lex.shape[0] == len(grouped['family']), 'Extra count')
    return src, fit, grouped, docs, lex


def broad(src, fit, pairs, docs, lex, dev):
    """Get each distinct judged query/document score once and gather pairs."""
    row = np.searchsorted(fit['ids'], pairs[:, 0])
    check(np.array_equal(fit['ids'][row], pairs[:, 0]), 'Non-FIT supervision')
    check((np.diff(row) >= 0).all(), 'Pair order')
    n = len(row)
    a, b = np.empty((n, 64), 'f'), np.empty(n, 'f')
    limits = np.searchsorted(row, np.arange(len(fit['ids']) + 1))
    for j, qid in enumerate(fit['ids']):
        sl = slice(limits[j], limits[j + 1])
        if sl.start == sl.stop:
            continue
        ids, inverse = np.unique(pairs[sl, 1:].ravel(), return_inverse=True)
        pos, neg = inverse.reshape(-1, 2).T
        terms = docs[ids][:, fit['atoms'][j]].toarray().astype('d') * fit['strength'][j]
        scores = terms.sum(1)
        words = (lex[ids] @ src[2][0][qid].T).toarray().ravel().astype('d')
        gap = scores[pos] - scores[neg] + src[3] * (words[pos] - words[neg])
        pad = 2.e-6 + 1.25 * (scores[pos] + scores[neg]) / 2048
        x = terms[pos] - terms[neg]
        scale = np.linalg.norm(x, axis=1)
        scale[scale == 0.] = 1.
        active = gap + .25 * np.abs(x).sum(1) > pad
        target = pad + .02 * scale
        target = np.where(gap > 0., np.minimum(gap, target), target)
        use = (gap > 0.) | active
        a[sl] = np.where(use[:, None], x / scale[:, None], 0.)
        b[sl] = np.where(use, (target - gap) / scale, 0.)
    check(np.isfinite(a).all() and np.isfinite(b).all(), 'Invalid pair')
    return device(a, dev), device(b, dev), torch.as_tensor(row, device=dev)


def solve(linear, which, count):
    a, b, rows = linear
    pick = torch.as_tensor(np.flatnonzero(which), device=a.device)
    unique, compressed = torch.unique(rows[pick], return_inverse=True)
    check(len(unique) > 0, 'Empty pool')
    value, err = teacher((a[pick], b[pick], compressed))
    out = a.new_zeros((count, a.shape[1]))
    out[unique] = value
    return out.cpu().numpy().astype('d'), err


def teachers(src, fit, db, docs, lex, dev):
    return dict(cross=constraints(fit, dev), broad=broad(src, fit, db['pairs'], docs, lex, dev))
