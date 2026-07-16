from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
SCRIPT = SCRIPTS / 'summarize_m1963_m190_bmp_full15.py'
SPEC = importlib.util.spec_from_file_location('m1963_summary', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_query_ids_digest_matches_product_identity() -> None:
    expected = hashlib.sha256(b'a\0b\0').hexdigest()

    assert MODULE.query_ids_digest(('a', 'b')) == expected
    assert MODULE.query_ids_digest(('b', 'a')) == expected


def test_load_msmarco_provenance_requires_recovered_artifact(
    tmp_path: Path,
) -> None:
    path = tmp_path / 'validation.json'
    payload = {
        'schema': MODULE.MSMARCO_VALIDATION_SCHEMA,
        'dataset': 'msmarco',
        'decision': 'accept_recovered_historical_artifact',
        'checks': {
            key: True
            for key in MODULE.MSMARCO_REQUIRED_CHECKS
        },
        'provenance': {
            'artifact_class': MODULE.MSMARCO_ARTIFACT_CLASS,
            'cross_hardware_rematerialization': False,
            'postgres_halfvec_export': False,
        },
        'documents': {
            'rows': 8_841_823,
            'sha256': MODULE.MSMARCO_DOCUMENTS_SHA256,
        },
        'queries': {'sha256': MODULE.MSMARCO_QUERIES_SHA256},
        'qrels': {
            'signature': {'sha256': MODULE.MSMARCO_QRELS_SHA256},
        },
    }
    path.write_text(json.dumps(payload), encoding='utf-8')

    result = MODULE.load_msmarco_provenance(path)

    assert result['artifact_class'] == MODULE.MSMARCO_ARTIFACT_CLASS
    assert result['cross_hardware_rematerialization'] is False
    assert result['postgres_halfvec_export'] is False
    assert result['document_rows'] == 8_841_823

    payload['provenance']['postgres_halfvec_export'] = True
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='halfvec'):
        MODULE.load_msmarco_provenance(path)


def test_parse_datasets_rejects_unknown_or_duplicate_rows() -> None:
    with pytest.raises(ValueError, match='unknown datasets'):
        MODULE.parse_datasets('fiqa,unknown')
    with pytest.raises(ValueError, match='unique'):
        MODULE.parse_datasets('fiqa,fiqa')


def test_quality_decision_requires_complete_and_dense_retention() -> None:
    assert MODULE.quality_matrix_decision(
        complete=False,
        recall_retention=1.0,
        map_retention=1.0,
        principal_wins_vs_p2=4,
    ) == 'await_full15'
    assert MODULE.quality_matrix_decision(
        complete=True,
        recall_retention=0.89,
        map_retention=1.0,
        principal_wins_vs_p2=4,
    ) == 'reject_m190_quality_fallback'
    assert MODULE.quality_matrix_decision(
        complete=True,
        recall_retention=0.95,
        map_retention=0.95,
        principal_wins_vs_p2=0,
    ) == 'retain_as_training_evidence_stop_optimization'
    assert MODULE.quality_matrix_decision(
        complete=True,
        recall_retention=0.95,
        map_retention=0.95,
        principal_wins_vs_p2=1,
    ) == 'retain_m190_self_trained_fallback'


def test_product_decision_keeps_quality_and_engine_separate() -> None:
    assert MODULE.product_matrix_decision(
        complete=False,
        engine_pass=False,
        quality_decision='await_full15',
    ) == 'await_full15'
    assert MODULE.product_matrix_decision(
        complete=True,
        engine_pass=False,
        quality_decision='retain_m190_self_trained_fallback',
    ) == 'hold_repair_native_engine_cost'
    assert MODULE.product_matrix_decision(
        complete=True,
        engine_pass=False,
        quality_decision='retain_as_training_evidence_stop_optimization',
    ) == 'retain_as_training_evidence_stop_optimization'
    assert MODULE.product_matrix_decision(
        complete=True,
        engine_pass=True,
        quality_decision='retain_m190_self_trained_fallback',
    ) == 'retain_m190_self_trained_fallback'


def test_all_engine_gates_must_pass() -> None:
    payload = {
        'gate': {
            'exactness_pass': True,
            'sample_recall_retention_pass': True,
            'bmp_p95_pass': True,
            'bytes_per_document_pass': True,
            'finite_cost_pass': True,
        }
    }
    assert MODULE.all_engine_gates_pass(payload)
    payload['gate']['bmp_p95_pass'] = False
    assert not MODULE.all_engine_gates_pass(payload)
    assert MODULE.quality_gates_pass(payload)
    payload['gate']['exactness_pass'] = False
    assert not MODULE.quality_gates_pass(payload)


def test_comparison_table_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError, match='unknown comparison metric'):
        MODULE.comparison_table([], 'unknown')


def test_pearson_correlation_handles_identity_and_zero_variance() -> None:
    assert MODULE.pearson_correlation([1.0, 2.0], [1.0, 2.0]) == pytest.approx(
        1.0
    )
    assert MODULE.pearson_correlation([1.0, 1.0], [1.0, 2.0]) is None
    with pytest.raises(ValueError, match='equal length'):
        MODULE.pearson_correlation([1.0], [1.0])


def test_quality_attribution_tracks_material_losses_with_lower_cub() -> None:
    rows = [
        {
            'dataset': 'a',
            'deltas': {
                'm190_minus_p2.1': {
                    'candidate_upper_bound': -0.2,
                    'ndcg_at_10': -0.1,
                    'map_at_100': -0.1,
                    'recall_at_100': -0.1,
                    'mrr_at_20': -0.1,
                }
            },
        },
        {
            'dataset': 'b',
            'deltas': {
                'm190_minus_p2.1': {
                    'candidate_upper_bound': 0.2,
                    'ndcg_at_10': 0.1,
                    'map_at_100': 0.1,
                    'recall_at_100': 0.1,
                    'mrr_at_20': 0.1,
                }
            },
        },
    ]

    result = MODULE.quality_attribution(rows)

    assert result['material_map_loss_rows'] == ['a']
    assert result['material_map_loss_rows_with_lower_cub'] == ['a']
    assert result['pearson_cub_delta_vs_principal_delta'][
        'recall_at_100'
    ] == pytest.approx(1.0)
