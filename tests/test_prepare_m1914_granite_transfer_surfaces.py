from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "prepare_m1914_granite_transfer_surfaces.py"
SPEC = importlib.util.spec_from_file_location("m1914_transfer", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_quality_delta_subtracts_parent() -> None:
    result = MODULE.quality_delta(
        {"recall": 0.6, "ndcg": 0.3},
        {"recall": 0.61, "ndcg": 0.29},
    )
    assert result == pytest.approx({"recall": 0.01, "ndcg": -0.01})


def test_macro_quality_uses_equal_dataset_weight() -> None:
    result = MODULE.macro_quality(
        [{"recall": 0.5, "ndcg": 0.2}, {"recall": 0.7, "ndcg": 0.4}]
    )
    assert result == pytest.approx({"recall": 0.6, "ndcg": 0.3})


def test_macro_quality_rejects_empty_rows() -> None:
    with pytest.raises(ValueError, match="requires rows"):
        MODULE.macro_quality([])
