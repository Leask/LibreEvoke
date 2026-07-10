from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'evaluate_m1548_native_additive_tail_pg.py'
SPEC = importlib.util.spec_from_file_location('m1548_tail', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_head_protected_order_keeps_dense_head() -> None:
    result = MODULE.head_protected_order(
        ['d1', 'd2', 'd3', 'd4'],
        ['b1', 'd4', 'd2', 'b2', 'd3'],
        preserve_top_k=2,
    )

    assert result == ['d1', 'd2', 'b1', 'd4', 'b2', 'd3']


def test_bm25_tail_order_keeps_dense_head_and_uses_bm25_rank() -> None:
    result = MODULE.bm25_tail_order(
        ['d1', 'd2', 'd3', 'b1'],
        ['d1', 'd2', 'd3'],
        ['b1', 'd3'],
        preserve_top_k=2,
    )

    assert result == ['d1', 'd2', 'b1', 'd3']
