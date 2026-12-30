"""L2.88c: rebuild only the exposed FIT rows from immutable artifacts."""

import json

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_fiqa_run import ROOT, parent
from l2_projection_budget import KEYS, budget
from l2_projection_fit import TAP
from l2_projection_link import SOURCE as ARCHIVE, check_folds, replay
from l2_projection_match import RETRIEVAL
from l2_projection_reduce import fingerprint
from l2_reference_rows import fit_rows
from l2_teacher_panel import SOURCE

ENCODER = 'b4650afa9ab7e570fe2a19a5f0f93916d21a049076111e5e1e5ca21f0cefa6d6'
LEXICAL = 'bc84d0992b6e1ac41b165ddf4e0614ddb9d1b40a14be6097f3cc597e3407275b'
SLICE = '73ac009f1d2a126908fc9a153b95eb93a661d0957052ea20b086d579897c5149'
N, M = 531, 297265
SEED = 28201


def metadata(name, pin):
    """Verify catalog and lock; hash only consumed document artifacts later."""
    root = ROOT / 'results' / name
    receipt = root / 'receipt.json'
    check(not (root / 'failure.json').exists() and digest(receipt) == pin
          and json.loads((root / 'done.json').read_bytes())['receipt'] == pin, 'Metadata')
    record = json.loads(receipt.read_bytes())
    check(record['run'] == name and digest(root / 'lock.json') == record['lock'], 'Lock')
    return root, record


def read_matrix(root, record, name):
    path = root / name
    check(digest(path) == record['files'][name], 'Document artifact')
    return sparse.load_npz(path).astype('f4')


def documents():
    enc, meta = metadata('j6612', ENCODER)
    check(meta['parent'] == SOURCE, 'Corpus')
    pieces, n = [], 0
    for key in sorted(meta['files']):
        if key.startswith('document-') and key.endswith('.npz'):
            check(key == f'document-{n:06d}.npz', 'Document order')
            block = read_matrix(enc, meta, key)
            check(block.shape[1] == KEYS, 'Document width')
            pieces.append(block)
            n += block.shape[0]
    check(n == M, 'Missing documents')
    doc = sparse.vstack(pieces, format='csr')
    width = np.diff(doc.indptr)
    check((width.min(), width.max(), doc.nnz, (width < 192).sum()) == (121, 192, 57072513, 151),
          'Document population')
    return doc


def queries(ids):
    tap, _ = parent('p7501', TAP)
    with np.load(tap / 'tokens.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['qid'], ids)
        keys, weights = z['keys'], z['weights']
    check(keys.shape == weights.shape == (N, 64) and (np.diff(keys, axis=1) > 0).all(), 'Q64')
    q = sparse.csr_matrix((weights.ravel(), keys.ravel(), np.arange(N + 1) * 64), shape=(N, KEYS))
    lex, info = metadata('j6613', LEXICAL)
    alpha = info['summary']['alpha']
    check(info['parent'] == ENCODER and info['summary']['training_questions'] == 979
          and alpha == 0.0009079402016867726, 'Lexical calibration')
    b = fit_rows(lex / 'lq.npz', ids, 979)
    check(fingerprint([ids, b.indptr, b.indices, b.data]) == SLICE, 'FIT bytes')
    return sparse.hstack([q, b.astype(float) * alpha], format='csr', dtype='f4').astype(float)


def index_for(q):
    folder, source = metadata('j6613', LEXICAL)
    index = sparse.hstack([documents(), read_matrix(folder, source, 'ld.npz')], format='csc', dtype='f4')
    index.sort_indices()
    check(index.shape == (M, q.shape[1]), 'Index width')
    for mat in (index, q):
        check(mat.has_canonical_format and np.isfinite(mat.data).all() and mat.data.min() > 0., 'Support')
    return index


def gold(data):
    owner, y = data['owner'], data['grade']
    ids = data['docid'][data['take']]
    check(len(owner) == len(ids) == 3991 and len(set(ids)) == 3530
          and ids.min() >= 0 and ids.max() < M, 'Judgments')
    truth, pairs = [], 0
    for i in range(N):
        flag = owner == i
        labels = y[flag]
        check(set(labels) == {0, 1} and len(set(ids[flag])) == len(labels), 'Judged FIT')
        pairs += int(labels.sum() * (len(labels) - labels.sum()))
        truth.append((ids[flag], 1 + 2 * labels, np.zeros(len(labels), bool)))
    check(pairs == 5113, 'Strict pairs')
    return truth


def controls(q, index, sides):
    prev, _ = parent('p7503', RETRIEVAL)
    latest, meta = parent('w8505', ARCHIVE)
    check(meta['origin'] == RETRIEVAL and meta['index'] == LEXICAL and meta['bootstrap_seed'] == SEED,
          'Reference ancestry')
    visits, work = budget(q, index)
    draws = np.random.default_rng(SEED).integers(243, size=(4096, 243))
    mask = q.indices < KEYS
    rows, expected = {'Hybrid': q}, {}
    with np.load(prev / 'retrieval.npz', allow_pickle=False) as a, np.load(
            latest / 'retrieval.npz', allow_pickle=False) as b:
        fold, group = a['fold'], a['group']
        check(len(fold) == N and set(group) == set(range(243)), 'FIT components')
        check_folds(fold, group, sides)
        for k in ('fold', 'group'):
            np.testing.assert_array_equal(a[k], b[k])
        for saved in (a['work_Token'], b['work']):
            np.testing.assert_array_equal(visits, saved)
        replay(b, meta, group, draws)
        for key, keep in [('Semantic', mask), ('Lexical', ~mask)]:
            v = q.copy()
            v.data[~keep] = 0.
            v.eliminate_zeros()
            rows[key] = v
        for key, archive in [('Token', a), ('Band', b)]:
            v = q.copy()
            v.data[mask] *= 1. + archive['shift_' + key].ravel()
            check(np.isfinite(v.data).all() and v.data.min() > 0., 'Shift')
            np.testing.assert_allclose(v.sum(1), q.sum(1), rtol=0., atol=1.e-12)
            np.testing.assert_array_equal(budget(v, index)[0], visits)
            rows[key] = v
        for key in rows:
            expected[key] = (b if key == 'Band' else a)[key][:, :4]
            if key in a and key in b:
                np.testing.assert_allclose(a[key][:, :4], b[key], rtol=0., atol=1.e-12)
    return rows, expected, group, fold, draws, visits, work
