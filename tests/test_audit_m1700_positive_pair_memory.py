from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1700_positive_pair_memory.py'
)
SPEC = importlib.util.spec_from_file_location('m1700_memory', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_positive_infonce_rewards_aligned_diagonal() -> None:
    aligned = torch.eye(3) * 4.0
    aligned_loss, scores = MODULE.positive_infonce(aligned, aligned)
    reversed_loss, _ = MODULE.positive_infonce(aligned, aligned.flip(0))
    assert scores.shape == (3, 3)
    assert aligned_loss < reversed_loss


def test_memory_gate_requires_finite_values_and_headroom() -> None:
    passed = MODULE.memory_gate(
        finite_loss=True,
        finite_gradients=True,
        peak_reserved_bytes=84,
        total_bytes=100,
        max_reserved_ratio=0.85,
    )
    assert passed['pass'] is True
    failed = MODULE.memory_gate(
        finite_loss=True,
        finite_gradients=True,
        peak_reserved_bytes=85,
        total_bytes=100,
        max_reserved_ratio=0.85,
    )
    assert failed['pass'] is False
