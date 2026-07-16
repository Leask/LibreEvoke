from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'summarize_m1962_m190_bmp.py'
SPEC = importlib.util.spec_from_file_location('m1962_summary', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def payload(*, p95_ms: float = 7.0, recall: float = 0.75) -> dict:
    quality = {
        'ndcg_at_10': 0.4,
        'map_at_100': 0.3,
        'recall_at_100': recall,
        'mrr_at_20': 0.5,
        'candidate_upper_bound': 0.9,
    }
    return {
        'schema': MODULE.INPUT_SCHEMA,
        'surface': {'queries_exceeding_u16': 3},
        'index': {
            'bytes': 1_000,
            'bytes_per_document': 1_200.0,
            'build_seconds': 1.0,
            'load_seconds': 0.1,
        },
        'latency': {
            'bmp': {'p50_ms': 5.0, 'p95_ms': p95_ms},
            'exhaustive': {'p95_ms': 12.0},
            'p95_speedup': 12.0 / p95_ms,
        },
        'quality': {
            'float_sparse_reference': quality | {'recall_at_100': 0.75},
            'official_bmp': quality,
        },
        'exactness': {
            'known_ids_ratio': 1.0,
            'returned_score_match_ratio': 1.0,
            'score_multiset_match_ratio': 1.0,
            'strict_boundary_match_ratio': 1.0,
            'min_returned': 100,
        },
    }


def test_summary_retains_raw_m190_when_all_gates_pass() -> None:
    actual = MODULE.summarize(payload())

    assert actual['decision'] == (
        'retain_raw_m190_skip_representation_df_pruning'
    )
    assert actual['gates']['quantized_recall_pass'] is True


def test_summary_authorizes_fixed_df_test_only_for_cost_failure() -> None:
    actual = MODULE.summarize(payload(p95_ms=30.0))

    assert actual['decision'] == (
        'authorize_one_fixed_m1961_df012_backend_test'
    )


def test_summary_stops_on_quantized_quality_failure() -> None:
    actual = MODULE.summarize(payload(recall=0.70))

    assert actual['decision'] == 'stop_repair_quantization'
