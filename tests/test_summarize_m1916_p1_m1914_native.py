from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'summarize_m1916_p1_m1914_native.py'
SPEC = importlib.util.spec_from_file_location('m1916_native_summary', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def native_payload(
    *,
    metric: float,
    query_hash: str = 'same',
    storage: int = 100,
) -> dict:
    summary = {
        name: metric
        for name in MODULE.METRICS
    }
    summary.update({
        'query_count': 2,
        'query_latency_ms': {
            'mean': 1.5,
            'p50': 1.5,
            'p95': 1.95,
            'p99': 1.99,
            'minimum': 1.0,
            'maximum': 2.0,
        },
    })
    return {
        'native_storage': {'total_bytes': storage},
        'query_rows': [
            {'query_id': 'q1', 'query_latency_ms': 1.0},
            {'query_id': 'q2', 'query_latency_ms': 2.0},
        ],
        'query_set': {
            'query_count': 2,
            'query_ids_sha256': query_hash,
        },
        'summary': summary,
    }


def write_result(
    root: Path,
    dataset: str,
    route: str,
    payload: dict,
) -> None:
    path = root / dataset / route / 'summary.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')


def test_summary_authorizes_equal_quality_and_cost(tmp_path: Path) -> None:
    for dataset in ('fiqa', 'scifact'):
        write_result(tmp_path, dataset, 'p1', native_payload(metric=0.5))
        write_result(
            tmp_path,
            dataset,
            'm1914',
            native_payload(metric=0.5, storage=120),
        )
    result = MODULE.build_summary(
        input_root=tmp_path,
        datasets=['fiqa', 'scifact'],
    )
    assert result['decision'] == (
        'authorize_m1914_stage2_retrieval_residual'
    )
    assert result['cost_ratio_m1914_over_p1'] == 1.2


def test_summary_rejects_query_set_mismatch(tmp_path: Path) -> None:
    write_result(tmp_path, 'fiqa', 'p1', native_payload(metric=0.5))
    write_result(
        tmp_path,
        'fiqa',
        'm1914',
        native_payload(metric=0.5, query_hash='different'),
    )
    with pytest.raises(ValueError, match='query-set mismatch'):
        MODULE.build_summary(input_root=tmp_path, datasets=['fiqa'])
