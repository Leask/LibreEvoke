from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'research_sae_m1640_splade_engine_control',
    SCRIPTS / 'research_sae_m1640_splade_engine_control.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(2, 3)


def test_exact_block_query_matches_full_sparse_topk() -> None:
    documents = sparse.csr_matrix(
        np.asarray(
            [
                [10.0, 0.0],
                [9.0, 0.0],
                [0.0, 10.0],
                [0.0, 9.0],
                [8.0, 0.0],
                [7.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    query = sparse.csr_matrix(np.asarray([[1.0, 0.0]], dtype=np.float32))
    scores = MODULE.sparse_dot_scores(documents, query)
    row_ids = tuple(f'd{index}' for index in range(documents.shape[0]))
    metadata = MODULE.build_block_metadata(
        documents.tocsc(),
        block_size=2,
    )
    expected = MODULE.ranking_ids(row_ids, scores, limit=3)
    actual, cost, opened = MODULE.exact_block_query(
        row_ids,
        documents.tocsc(),
        metadata,
        query,
        scores,
        top_k=3,
        block_size=2,
    )
    assert actual == expected
    assert cost['skip_block_ratio'] > 0.0
    assert len(opened) == cost['documents_finalized']


def test_exact_block_query_preserves_zero_score_ties() -> None:
    documents = sparse.csr_matrix(np.eye(4, dtype=np.float32))
    query = sparse.csr_matrix((1, 4), dtype=np.float32)
    scores = np.zeros(4, dtype=np.float32)
    row_ids = ('d3', 'd1', 'd2', 'd0')
    metadata = MODULE.build_block_metadata(
        documents.tocsc(),
        block_size=2,
    )
    expected = MODULE.ranking_ids(row_ids, scores, limit=2)
    actual, _cost, _opened = MODULE.exact_block_query(
        row_ids,
        documents.tocsc(),
        metadata,
        query,
        scores,
        top_k=2,
        block_size=2,
    )
    assert actual == expected


def test_sparse_stats_reports_df_and_nonzero_shape() -> None:
    matrix = sparse.csr_matrix(
        np.asarray(
            [[1.0, 0.0], [2.0, 3.0]],
            dtype=np.float32,
        )
    )
    surface = MODULE.SparseSurface(row_ids=('a', 'b'), matrix=matrix)
    stats = MODULE.sparse_stats(surface)
    assert stats['mean_nonzero'] == 1.5
    assert stats['max_df_ratio'] == 1.0


def test_fixed_overlap_uses_requested_depth() -> None:
    assert MODULE.fixed_overlap(['a'], ['a', 'b'], 2) == 0.5


def test_canonical_rows_strip_only_expected_prefix() -> None:
    rows = [
        MODULE.TextRow('beir15:fiqa:d:123', 'first'),
        MODULE.TextRow('other:123', 'second'),
    ]
    actual = MODULE.canonical_rows(rows, dataset='fiqa', kind='d')
    assert [row.row_id for row in actual] == ['123', 'other:123']


def test_cache_manifest_tracks_optional_checkpoint(tmp_path) -> None:
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}', encoding='utf-8')
    (model / 'model.safetensors').write_bytes(b'model')
    input_path = tmp_path / 'input.jsonl'
    input_path.write_text('{}\n', encoding='utf-8')
    qrels = tmp_path / 'qrels.json'
    qrels.write_text('{}', encoding='utf-8')
    checkpoint = tmp_path / 'checkpoint.pt'
    checkpoint.write_bytes(b'checkpoint')
    manifest = MODULE.cache_manifest(
        input_path=input_path,
        qrels_path=qrels,
        model_path=model,
        checkpoint=checkpoint,
        kind='documents',
        max_length=256,
    )
    assert manifest['checkpoint']['size'] == len(b'checkpoint')


def test_load_checkpoint_payload_accepts_partial_state() -> None:
    model = TinyModel()
    original_bias = model.projection.bias.detach().clone()
    replacement = torch.full_like(model.projection.weight, 2.0)

    kind = MODULE.load_checkpoint_payload(
        model,
        {'trainable_state_dict': {'projection.weight': replacement}},
        Path('partial.pt'),
    )

    assert kind == 'partial'
    torch.testing.assert_close(model.projection.weight, replacement)
    torch.testing.assert_close(model.projection.bias, original_bias)


def test_load_checkpoint_payload_rejects_unknown_partial_key() -> None:
    with pytest.raises(ValueError, match='unexpected keys'):
        MODULE.load_checkpoint_payload(
            TinyModel(),
            {'trainable_state_dict': {'unknown.weight': torch.ones(1)}},
            Path('partial.pt'),
        )
