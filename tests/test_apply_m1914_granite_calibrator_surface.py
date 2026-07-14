from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "apply_m1914_granite_calibrator_surface.py"
SPEC = importlib.util.spec_from_file_location("m1914_apply", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_transform_surface_preserves_support_and_applies_formula() -> None:
    matrix = sparse.csr_matrix(
        ([2.0, 3.0], [1, 4], [0, 2]),
        shape=(1, MODULE.granite.VOCABULARY_SIZE),
        dtype=np.float32,
    )
    scales = np.zeros(MODULE.granite.VOCABULARY_SIZE, dtype=np.float32)
    scales[4] = np.log(2.0)
    transformed = MODULE.transform_surface(
        matrix,
        gamma=2.0,
        term_log_scale=scales,
        global_scale=3.0,
    )
    assert transformed.indices.tolist() == [1, 4]
    assert transformed.indptr.tolist() == [0, 2]
    assert transformed.data.tolist() == pytest.approx([12.0, 27.0 * np.sqrt(2.0)])


def test_transform_surface_rejects_out_of_contract_gamma() -> None:
    matrix = sparse.csr_matrix(
        ([1.0], [1], [0, 1]),
        shape=(1, MODULE.granite.VOCABULARY_SIZE),
        dtype=np.float32,
    )
    scales = np.zeros(MODULE.granite.VOCABULARY_SIZE, dtype=np.float32)
    with pytest.raises(ValueError, match="gamma"):
        MODULE.transform_surface(
            matrix,
            gamma=2.1,
            term_log_scale=scales,
            global_scale=1.0,
        )


def test_transform_surface_rejects_term_scale_outside_contract() -> None:
    matrix = sparse.csr_matrix(
        ([1.0], [1], [0, 1]),
        shape=(1, MODULE.granite.VOCABULARY_SIZE),
        dtype=np.float32,
    )
    scales = np.zeros(MODULE.granite.VOCABULARY_SIZE, dtype=np.float32)
    scales[1] = 1.1
    with pytest.raises(ValueError, match="term scales"):
        MODULE.transform_surface(
            matrix,
            gamma=1.0,
            term_log_scale=scales,
            global_scale=1.0,
        )
