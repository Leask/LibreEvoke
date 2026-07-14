from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'summarize_m1917_tri_parent_native.py'
SPEC = importlib.util.spec_from_file_location('m1917_summary', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def payload(metric: float, storage: int) -> dict:
    return {
        'native_storage': {'total_bytes': storage},
        'query_rows': [
            {'query_id': 'q1', 'query_latency_ms': 1.0},
        ],
        'query_set': {'query_count': 1, 'query_ids_sha256': 'same'},
        'summary': {
            **{name: metric for name in MODULE.METRICS},
            'query_count': 1,
        },
    }


def test_builds_three_route_frontier(tmp_path: Path) -> None:
    for route, metric, storage in (
        ('p1', 0.50, 100),
        ('m1914', 0.51, 90),
        ('opensearch', 0.49, 80),
    ):
        path = tmp_path / 'fiqa' / route / 'summary.json'
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(payload(metric, storage)),
            encoding='utf-8',
        )
    result = MODULE.build_summary(tmp_path, ['fiqa'])
    assert result['decision'] == 'no_single_parent_tri_parent_frontier'
    assert set(result['product_frontier']) == {
        'm1914',
        'opensearch',
    }
