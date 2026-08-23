from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'benchmark_forward_bound_projection.py'
QUERY_SOURCE = (ROOT / 'src' / 'ii42_page_query.c').read_text(
    encoding='utf-8'
)
QUERY_HEADER = (ROOT / 'src' / 'ii42_page_query.h').read_text(
    encoding='utf-8'
)


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        'benchmark_forward_bound_projection',
        SCRIPT,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_forward_bound_oracle_is_bounded_and_read_only() -> None:
    assert 'II42_PAGE_QUERY_FORWARD_BOUND_AUDIT_MAX_BYTES' in QUERY_HEADER
    assert 'estimated_work_bytes' in QUERY_SOURCE
    oracle_source = QUERY_SOURCE.split(
        'ii42_page_query_forward_bound_audit_run(',
        maxsplit=1,
    )[1]
    assert 'store_semantic' not in oracle_source
    assert 'publish_semantic' not in oracle_source


def test_expand_query_preserves_field_namespaces() -> None:
    module = load_script()
    ids, weights = module.expand_query(
        {'atoms': [1, 4], 'weights': [0.5, 0.25]},
        lexical_dims=3,
        semantic_dims=2,
        field_count=2,
    )
    assert ids == [1, 4, 7, 9]
    assert weights == [0.5, 0.5, 0.25, 0.25]


def test_promotion_gate_requires_exactness_and_structural_reduction() -> None:
    module = load_script()
    passing = {
        'posting_fraction': 0.49,
        'row_byte_fraction': 0.48,
        'projected_bound_bytes': 10,
        'competitive_row_bytes': 40,
        'allowed_row_bytes': 100,
        'topk_contained': True,
    }
    assert module.gate_level(passing, 'p025')['promotion_gate'] is True

    failing = dict(passing, posting_fraction=0.51)
    assert module.gate_level(failing, 'p025')['promotion_gate'] is False
    assert module.gate_level(passing, 'p005')['promotion_gate'] is False
