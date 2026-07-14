from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'prepare_m1910_latent_terms_bmp_surface.py'
SPEC = importlib.util.spec_from_file_location('prepare_m1910', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_bm25_document_impacts_match_scalar_formula() -> None:
    raw = sparse.csr_matrix(
        np.asarray(
            [
                [2.0, 0.0, 1.0],
                [0.0, 3.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    impacts, stats = MODULE.bm25_document_impacts(raw, k1=8.0, b=0.7)
    document_count = 2
    df0 = 1
    idf0 = np.log1p((document_count - df0 + 0.5) / (df0 + 0.5))
    avgdl = (3.0 + 4.0) / 2.0
    norm0 = 1.0 - 0.7 + 0.7 * 3.0 / avgdl
    expected = idf0 * 2.0 * 9.0 / (2.0 + 8.0 * norm0)
    assert np.isclose(impacts[0, 0], expected)
    assert np.isclose(stats['average_length'], avgdl)
    assert np.isclose(stats['max_df_ratio'], 1.0)


def test_compiled_dot_matches_latent_bm25_sum() -> None:
    raw_documents = sparse.csr_matrix(
        np.asarray(
            [
                [2.0, 0.0],
                [1.0, 4.0],
                [0.0, 2.0],
            ],
            dtype=np.float32,
        )
    )
    query = sparse.csr_matrix(np.asarray([[3.0, 2.0]], dtype=np.float32))
    impacts, _stats = MODULE.bm25_document_impacts(
        raw_documents,
        k1=8.0,
        b=0.7,
    )
    compiled = (impacts @ query.T).toarray().reshape(-1)

    lengths = np.asarray(raw_documents.sum(axis=1)).reshape(-1)
    avgdl = float(lengths.mean())
    dfs = np.diff(raw_documents.tocsc().indptr)
    expected = []
    for row_index in range(raw_documents.shape[0]):
        score = 0.0
        for term in range(raw_documents.shape[1]):
            tf = float(raw_documents[row_index, term])
            if tf == 0.0:
                continue
            idf = np.log1p(
                (raw_documents.shape[0] - dfs[term] + 0.5)
                / (dfs[term] + 0.5)
            )
            norm = 1.0 - 0.7 + 0.7 * lengths[row_index] / avgdl
            score += float(query[0, term]) * idf * tf * 9.0 / (
                tf + 8.0 * norm
            )
        expected.append(score)
    assert np.allclose(compiled, expected)


def test_prune_high_df_uses_global_df_then_applies_to_both_sides() -> None:
    columns = 100
    documents = sparse.lil_matrix((4, columns), dtype=np.float32)
    documents[:, 7] = 1.0
    documents[:2, 3] = 2.0
    queries = sparse.lil_matrix((2, columns), dtype=np.float32)
    queries[:, 7] = 4.0
    queries[:, 3] = 5.0
    pruned_documents, pruned_queries, removed = MODULE.prune_high_df(
        documents.tocsr(),
        queries.tocsr(),
        fraction=0.01,
    )
    assert removed.tolist() == [7]
    assert pruned_documents[:, 7].nnz == 0
    assert pruned_queries[:, 7].nnz == 0
    assert pruned_documents[:, 3].nnz == 2
    assert pruned_queries[:, 3].nnz == 2


def test_canonicalize_text_rows_strips_only_matching_beir_prefix() -> None:
    rows = [
        MODULE.TextRow(
            row_id='beir15:fiqa:q:123',
            text='prefixed',
        ),
        MODULE.TextRow(row_id='456', text='plain'),
    ]
    canonical = MODULE.canonicalize_text_rows(
        rows,
        dataset='fiqa',
        kind='q',
    )
    assert [row.row_id for row in canonical] == ['123', '456']
