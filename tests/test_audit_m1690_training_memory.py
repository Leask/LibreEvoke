from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1690_training_memory.py'
)
SPEC = importlib.util.spec_from_file_location('m1690_memory', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_memory_gate_requires_finite_and_headroom() -> None:
    passed = MODULE.memory_gate(
        finite_loss=True,
        finite_gradients=True,
        peak_reserved_bytes=80,
        total_bytes=100,
        max_reserved_ratio=0.85,
    )
    assert passed['pass'] is True

    at_limit = MODULE.memory_gate(
        finite_loss=True,
        finite_gradients=True,
        peak_reserved_bytes=85,
        total_bytes=100,
        max_reserved_ratio=0.85,
    )
    assert at_limit['memory_pass'] is False
    assert at_limit['pass'] is False

    nonfinite = MODULE.memory_gate(
        finite_loss=False,
        finite_gradients=True,
        peak_reserved_bytes=10,
        total_bytes=100,
        max_reserved_ratio=0.85,
    )
    assert nonfinite['pass'] is False
