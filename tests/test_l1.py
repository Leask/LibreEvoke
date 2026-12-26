"""Offline L1 guards; no access to research payloads or GPU required."""

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from l1_encode import batches, shard  # noqa: E402
from l1_rank import (ALPHAS, aggregate, calibrate, fit_rms, rank_sparse,
                     select)  # noqa: E402
from ng85_data import DOMAINS  # noqa: E402
import l1_rank  # noqa: E402


def test_length_budget():
    lens = np.asarray([3, 2, 9, 6, 3, 2, 1])
    groups = list(batches(lens, 6))
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(lens)))
    for group in groups:
        assert len(group) == 1 or max(lens[group]) * len(group) <= 6
    with pytest.raises(ValueError):
        list(batches(np.array([5, 8193]), 2048))


def test_shard_order_seal_and_corruption(tmp_path):
    def length(texts, _):
        return np.array([len(text) for text in texts])

    def encode(texts, _):
        return np.asarray([[int(v), 0] for v in texts], dtype=np.float32)

    inputs = ['1', '512', '3', '45', '8']
    stats = shard(tmp_path, 'query', 0, inputs, (encode, length, None), 3)
    result = tmp_path / stats['file']
    np.testing.assert_array_equal(sparse.load_npz(result).toarray()[:, 0],
                                  [1, 512, 3, 45, 8])
    assert shard(tmp_path, 'query', 0, inputs, None, 3) == stats
    result.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='damaged'):
        shard(tmp_path, 'query', 0, inputs, None, 3)


def test_train_selection_and_tie():
    assert select([[[.2, .4]] * len(ALPHAS)])[0] == 0

    def callback(i):
        assert i == 0
        return np.array([0., 1.]), np.array([1., 0.]), 1, 1

    questions = [{'positives': [0]}, {'positives': [1]}]
    alpha, _ = calibrate([0], callback, questions)
    assert alpha == .5


def test_rms_ignores_validation_rows_and_duplicate_fit_candidates():
    matrix = sparse.csr_matrix([[3., 4.], [90., 40.]])
    questions = [dict(split='fit', document_ids=[0], positives=[0]),
                 dict(split='validation', document_ids=[1], positives=[1])]
    rms, n = fit_rms(matrix, questions)
    np.testing.assert_array_equal(rms, [3., 4.])
    assert n == 1


def test_full_background_rank_and_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(l1_rank, 'N', 3)
    docs = sparse.csr_matrix(np.array([[1, 0], [1, 1], [0, 1]], np.float32))
    q = sparse.csr_matrix(np.array([[1, 0], [0, 1]], np.float32))
    questions = [dict(split='fit', query_id='fit', subset='nq',
                      document_ids=[0, 1], positives=[0]),
                 dict(split='validation', query_id='val', subset='nq',
                      document_ids=None, positives=[1])]
    stats, result = rank_sparse(tmp_path, questions, [0], [1], docs, q,
                                (docs.tocsc(), q), True)
    assert stats['alpha'] == 0
    assert result['calibrated'][0]['work'] == 2
    assert result['fixed'][0]['work'] == 4
    assert result['fixed'][0]['union'] == 2
    assert result['semantic'][0]['ndcg10'] == 1.
    assert stats['selected_max_error'] == 0.


def test_reject_unpaired_summary():
    with pytest.raises(ValueError):
        aggregate([], [dict(subset=d) for d in DOMAINS], list(range(4)))


def test_restore_row_identity_and_reject_aliases():
    from l1_delta import restore

    for wrap in (np.asarray, sparse.csr_matrix):
        src = wrap([[1, 0], [0, 2], [3, 0]])
        delta = wrap([[2, 2], [1, 1]])
        result = restore(src, [2, 0], delta)
        if sparse.issparse(result):
            result = result.toarray()
        np.testing.assert_array_equal(result, [[1, 1], [0, 2], [2, 2]])
        with pytest.raises(ValueError):
            restore(src, [1, 1], delta)


def test_prefix_and_original_sha_are_both_required():
    import hashlib
    from l1_original import verify_text

    full = 'apple pie'
    row = dict(text='apple', visible_characters=5, source_characters=9,
               original_text_sha256=hashlib.sha256(full.encode()).hexdigest())
    assert verify_text(row, full, 'text')
    with pytest.raises(ValueError):
        verify_text(row, 'apple nut', 'text')
    with pytest.raises(ValueError):
        verify_text(dict(row, text='other'), full, 'text')


def test_lexical_parity_checks_exact_top100_even_for_one_ulp(tmp_path):
    import json
    from l1_original import verify_lexical
    from ng88_math import ranked

    x = np.ones((2, 1), dtype=np.float32)
    doc = sparse.csr_matrix(x)
    q = sparse.csr_matrix([[np.float32(1.)]], dtype=np.float32)
    path = tmp_path / 'ranks.jsonl'
    path.write_text(json.dumps(dict(query_id='q', bm25=ranked(x[:, 0], [0]))))
    labels = [dict(query_id='q', split='validation', positives=[0])]
    updated = doc.copy()
    updated.data[0] = np.nextafter(np.float32(1), np.float32(2))
    report = verify_lexical((doc, q), (updated, q), path, labels)
    assert report['exact_ranks'] == 1
    updated.data = updated.data[::-1].copy()
    with pytest.raises(ValueError, match='rank drift'):
        verify_lexical((doc, q), (updated, q), path, labels)
    with pytest.raises(ValueError, match='support drift'):
        verify_lexical((doc, q), (sparse.csr_matrix(doc.shape), q), path, labels)
    with pytest.raises(ValueError, match='float32 drift'):
        verify_lexical((doc, q), (doc * 2, q), path, labels)


def test_positive_movements_reconcile():
    from l1_review import benefit, coverage
    from ng88_math import ranked

    values = np.arange(105, 0, -1, dtype=float)
    moved = values.copy()
    moved[[0, 1, 100, 8]] = moved[[100, 8, 1, 0]]
    before, after = (ranked(v, [0, 1, 100]) for v in (values, moved))
    delta = benefit(before, after)
    assert delta['entered'] == delta['left'] == 1
    assert delta['found100'] == delta['lost100'] == 1
    assert delta['reordered'] < 0
    assert coverage([before, after])['cub1000_micro'] == 1


def test_delta_shard_order_and_identity():
    from l1_delta import expected_parts

    items = [dict(file='query-000000.npy', rows=2048),
             dict(file='query-002048.npy', rows=1)]
    expected_parts('dense', 'query', 2049, items)
    for bad in (items[::-1], items[:1], items * 2, items[:1] * 2):
        with pytest.raises(ValueError, match='order or size'):
            expected_parts('dense', 'query', 2049, bad)
    with pytest.raises(ValueError, match='order or size'):
        expected_parts('sparseup', 'query', 2049, items)
    with pytest.raises(ValueError, match='order or size'):
        expected_parts('dense', 'document', 2049, items)


def test_fit_source_binding(tmp_path):
    from l1_encode import digest, write_json
    from l1_panel import sealed_fit

    output = tmp_path / 'sparseup/full'
    output.mkdir(parents=True)
    receipt = tmp_path / 'complete.json'
    write_json(receipt, dict(encoder=1))
    write_json(output / 'identity.json', dict(profile='full', encoder=digest(receipt)))
    path = output / 'fit.json'
    write_json(path, dict(alpha=.1, ids=[0, 1]))
    write_json(output / 'complete.json', dict(fit_sha256=digest(path)))
    assert sealed_fit(tmp_path, path, [0, 1])['alpha'] == .1
    with pytest.raises(ValueError, match='sealed selection'):
        sealed_fit(tmp_path, path, [1, 0])
    write_json(receipt, dict(encoder=2))
    with pytest.raises(ValueError, match='wrong SPARSEUP'):
        sealed_fit(tmp_path, path, [0, 1])


def test_work_head_uses_train_not_validation():
    from l1_cost import concentration

    docs = sparse.csr_matrix([[1, 1, 0], [1, 0, 1], [1, 1, 0]])
    queries = sparse.csr_matrix([[0, 1, 0], [0, 1, 1], [1, 0, 1]])
    x = concentration(docs, queries, [0, 1], [2])
    assert x['work'] == 4
    assert x['top_df']['validation'] == .75
    assert x['top_train_work']['train'] == .8
    assert x['top_train_work']['validation'] == 0.
    assert x['top_train_work']['postings'] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match='overlapping'):
        concentration(docs, queries, [1, 2], [2])


def test_query_exposure_uses_complete_question():
    from l1_overlap import matches

    result = matches(['same', '  Same  ', 'same prefix', 'same', 'same!'], {'same'})
    assert result == dict(total=5, exact=2, normalized_only=1, unmatched=2)


def test_exposure_report_keeps_only_declared_positions():
    from l1_overlap import summarize

    values = [dict(ndcg10=v, recall100=1.) for v in (1., 0., .5)]
    assert summarize({'a': values}, []) == {'n': 0}
    report = summarize({'a': values}, [0, 2])
    assert report['n'] == 2
    assert report['metrics']['a'] == {'ndcg10': .75, 'recall100': 1.}
