from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import sparse


SCRIPT = Path(__file__).parents[1] / 'scripts/audit_static_index_pruning.py'
SPEC = importlib.util.spec_from_file_location('static_pruning', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def fixture() -> sparse.csr_matrix:
    return sparse.csr_matrix(
        np.asarray(
            [
                [0.0, 6.0, 3.0, 1.0],
                [4.0, 0.0, 2.0, 2.0],
                [1.0, 3.0, 0.0, 2.0],
            ],
            dtype=np.float32,
        )
    )


def test_document_alpha_mass_is_row_local() -> None:
    result = MODULE.prune_rows_alpha_mass(fixture(), 0.75).toarray()

    np.testing.assert_array_equal(
        result,
        np.asarray(
            [
                [0.0, 6.0, 3.0, 0.0],
                [4.0, 0.0, 2.0, 0.0],
                [0.0, 3.0, 0.0, 2.0],
            ],
            dtype=np.float32,
        ),
    )


def test_document_alpha_mass_uses_signed_magnitude() -> None:
    signed = sparse.csr_matrix(
        np.asarray(
            [
                [-7.0, 4.0, 1.0],
            ],
            dtype=np.float32,
        )
    )

    result = MODULE.prune_rows_alpha_mass(signed, 0.75).toarray()

    np.testing.assert_array_equal(
        result,
        np.asarray(
            [
                [-7.0, 4.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )


def test_document_max_ratio_uses_each_document_maximum() -> None:
    result = MODULE.prune_rows_max_ratio(fixture(), 0.5).toarray()

    np.testing.assert_array_equal(
        result,
        np.asarray(
            [
                [0.0, 6.0, 3.0, 0.0],
                [4.0, 0.0, 2.0, 2.0],
                [0.0, 3.0, 0.0, 2.0],
            ],
            dtype=np.float32,
        ),
    )


def test_document_alpha_mass_cap_never_exceeds_baseline_rows() -> None:
    baseline = sparse.csr_matrix(
        np.asarray(
            [
                [0.0, 6.0, 3.0, 0.0],
                [4.0, 0.0, 0.0, 0.0],
                [0.0, 3.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    result = MODULE.prune_rows_alpha_mass_capped(
        fixture(),
        baseline,
        0.90,
    ).toarray()

    np.testing.assert_array_equal(
        result,
        np.asarray(
            [
                [0.0, 6.0, 3.0, 0.0],
                [4.0, 0.0, 0.0, 0.0],
                [0.0, 3.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )


def test_posting_alpha_mass_is_term_local() -> None:
    result = MODULE.prune_postings_alpha_mass(fixture(), 0.75).toarray()

    np.testing.assert_array_equal(
        result,
        np.asarray(
            [
                [0.0, 6.0, 3.0, 0.0],
                [4.0, 0.0, 2.0, 2.0],
                [0.0, 3.0, 0.0, 2.0],
            ],
            dtype=np.float32,
        ),
    )


def test_posting_max_ratio_uses_each_term_maximum() -> None:
    result = MODULE.prune_postings_max_ratio(fixture(), 0.5).toarray()

    np.testing.assert_array_equal(
        result,
        np.asarray(
            [
                [0.0, 6.0, 3.0, 1.0],
                [4.0, 0.0, 2.0, 2.0],
                [0.0, 3.0, 0.0, 2.0],
            ],
            dtype=np.float32,
        ),
    )
