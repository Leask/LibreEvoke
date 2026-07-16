from __future__ import annotations

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
SPEC = importlib.util.spec_from_file_location(
    'summarize_m1971_compact_dense_fusion',
    SCRIPTS / 'summarize_m1971_compact_dense_fusion.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_summary(path: Path, dataset: str, recall_delta: float) -> None:
    metrics = {
        'ndcg@10': 0.3,
        'map@100': 0.2,
        'recall@100': 0.5,
        'mrr@20': 0.4,
    }
    delta = {
        'ndcg@10': 0.0,
        'map@100': 0.001,
        'recall@100': recall_delta,
        'mrr@20': 0.0,
    }
    payload = {
        'schema': 'm1971_compact_dense_fusion_oracle_v1',
        'dataset': dataset,
        'counts': {'documents': 10, 'queries': 2},
        'candidate_policy': {'candidate_upper_bound': 0.8},
        'source_baselines': {'m190_latent_bm25_w050': metrics},
        'variants': [
            {
                'dimension': 64,
                'quantization': 'int4_row',
                'bytes_per_document_payload': 36,
                'mean_payload_bytes_per_query': 360.0,
                'score_latency_ms': {'p50': 0.1, 'p95': 0.2},
                'fixed_hybrid_plus_compact': [
                    {
                        'dense_weight': 0.5,
                        'protected_head': 20,
                        'metrics': {
                            metric: value + delta[metric]
                            for metric, value in metrics.items()
                        },
                        'delta_vs_fixed_hybrid': delta,
                    }
                ],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding='utf-8')


def test_aggregate_locks_policy_and_computes_macro(tmp_path: Path) -> None:
    first = tmp_path / 'a.json'
    second = tmp_path / 'b.json'
    write_summary(first, 'a', 0.01)
    write_summary(second, 'b', 0.03)
    payload = MODULE.aggregate(
        Namespace(
            summary=[first, second],
            dimension=64,
            quantization='int4_row',
            dense_weight=0.5,
            protected_head=20,
        )
    )
    assert payload['macro']['delta_vs_baseline']['recall@100'] == 0.02
    assert payload['macro']['rows_passing_fixed_policy_gate'] == 2
    assert payload['macro']['total_corpus_payload_bytes'] == 720


def test_row_gate_rejects_recall_loss() -> None:
    assert not MODULE.row_passes(
        {
            'ndcg@10': 0.0,
            'map@100': 0.0,
            'recall@100': -0.0001,
            'mrr@20': 0.0,
        }
    )
