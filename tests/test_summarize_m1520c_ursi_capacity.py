from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'summarize_m1520c_ursi_capacity.py'
SPEC = importlib.util.spec_from_file_location('m1520c_summary', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def surface(*, touch: float, recovery: float) -> dict:
    return {
        'config': {
            'document_k': 96,
            'query_k': 24,
            'vocabulary_size': 32768,
            'semantic_impacts': 'non_negative_v1',
        },
        'index': {
            'max_df_ratio': 0.2,
            'head_1pct_posting_share': 0.3,
            'background_per_document_mean': 0.0,
        },
        'summary': {
            'touch_ratio_mean': touch,
            'touch_ratio_p95': 0.4,
            'residual': {
                'bm25_candidate_upper_bound_micro': 0.7,
                'dense_candidate_upper_bound_micro': 0.8,
                'unified_candidate_upper_bound_micro': 0.79,
                'residual_recovery_micro': recovery,
            },
        },
        'qrels_usage': 'evaluation_only',
    }


def manifest() -> dict:
    return {'qrels_used': False, 'background_token_ratio': 0.2}


def test_dataset_gate_requires_touch_and_residual_recovery() -> None:
    passed = MODULE.evaluate_dataset(
        'nfcorpus',
        surface(touch=0.25, recovery=0.91),
        manifest(),
        manifest(),
    )
    failed = MODULE.evaluate_dataset(
        'fiqa',
        surface(touch=0.31, recovery=0.89),
        manifest(),
        manifest(),
    )

    assert passed['passed'] is True
    assert failed['passed'] is False
    assert failed['checks']['mean_touch_at_most_30pct'] is False
    assert failed['checks']['residual_recovery_at_least_90pct'] is False


def test_report_exposes_stop_decision() -> None:
    payload = {
        'decision': 'stop_source',
        'dataset_passes': 0,
        'required_dataset_passes': 2,
        'datasets': [
            MODULE.evaluate_dataset(
                'fiqa',
                surface(touch=0.4, recovery=0.5),
                manifest(),
                manifest(),
            )
        ],
        'codebook': {
            'fit': {
                'concepts': 32768,
                'semantic_token_ratio': 0.5,
                'fine_empty_clusters': 0,
            }
        },
    }

    report = MODULE.render_report(payload)

    assert 'stop_source' in report
    assert 'mean_touch_at_most_30pct' in report
