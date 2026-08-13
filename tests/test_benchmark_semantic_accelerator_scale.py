from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location(
    'benchmark_semantic_accelerator_scale',
    ROOT / 'scripts' / 'benchmark_semantic_accelerator_scale.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RecordingCursor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...] | None]] = []

    def execute(
        self,
        query: str,
        params: tuple[Any, ...] | None = None,
    ) -> None:
        self.calls.append((query, params))


def setting_values(cursor: RecordingCursor) -> dict[str, str]:
    return {
        str(params[0]): str(params[1])
        for _query, params in cursor.calls
        if params is not None
    }


def route(name: str) -> Any:
    return next(candidate for candidate in MODULE.ROUTES if candidate.name == name)


def test_term_budget_route_sets_only_requested_error_budget() -> None:
    cursor = RecordingCursor()

    MODULE.configure_route(cursor, route('term_budget0025'))
    values = setting_values(cursor)

    assert values['ii42.test_query_semantic_error_budget_ratio'] == '0.0025'
    assert values['ii42.test_force_semantic_accelerator'] == 'off'
    assert values['ii42.test_query_max_df_ratio'] == '1'
    assert values['ii42.test_query_semantic_work_target_postings'] == '0'


def test_exact_route_resets_approximation_controls() -> None:
    cursor = RecordingCursor()

    MODULE.configure_route(cursor, route('exact'))
    values = setting_values(cursor)

    assert values['ii42.test_query_semantic_error_budget_ratio'] == '0.0'
    assert values['ii42.test_query_semantic_impact_floor_ratio'] == '0'
    assert values['ii42.test_query_semantic_min_support_ratio'] == '0'
    assert values['ii42.test_force_semantic_accelerator'] == 'off'
