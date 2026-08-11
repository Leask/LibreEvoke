from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy import sparse


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'benchmark_seismic_npz_oracle.py'
)
SPEC = importlib.util.spec_from_file_location(
    'benchmark_seismic_npz_oracle',
    SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_posting_cap_uses_global_retained_mass() -> None:
    documents = sparse.csr_matrix(
        np.asarray(
            [
                [1, 1, 0],
                [1, 0, 1],
                [1, 0, 0],
                [1, 0, 0],
            ],
            dtype=np.float32,
        )
    )

    assert MODULE.posting_cap_for_mass(documents, 0.5) == (1, 0.5)
    assert MODULE.posting_cap_for_mass(documents, 2 / 3) == (2, 2 / 3)
    assert MODULE.posting_cap_for_mass(documents, 1.0) == (4, 1.0)
    assert MODULE.posting_cap_for_mass(documents, 0.5, 3) == (3, 5 / 6)
    assert MODULE.retained_posting_mass(documents, 2) == 2 / 3


def test_empty_posting_surface_has_stable_policy() -> None:
    documents = sparse.csr_matrix((3, 5), dtype=np.float32)

    assert MODULE.posting_cap_for_mass(documents, 0.45) == (1, 1.0)
    assert MODULE.posting_cap_for_mass(documents, 0.45, 1000) == (
        1000,
        1.0,
    )
    assert MODULE.retained_posting_mass(documents, 100) == 1.0


def test_accelerated_terms_cover_smallest_high_df_prefix() -> None:
    documents = sparse.csr_matrix(
        np.asarray(
            [
                [1, 1, 1, 0, 0],
                [1, 0, 1, 0, 1],
                [1, 0, 1, 0, 0],
                [1, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
    )

    selected, frequencies, actual_mass = MODULE.select_accelerated_terms(
        documents,
        0.5,
    )

    assert frequencies.tolist() == [4, 1, 3, 0, 2]
    assert np.flatnonzero(selected).tolist() == [0, 2]
    assert actual_mass == 0.7


def test_residual_offsets_union_exact_posting_lists() -> None:
    documents = sparse.csc_matrix(
        np.asarray(
            [
                [1, 1, 1, 0, 0],
                [1, 0, 1, 0, 1],
                [1, 0, 1, 0, 0],
                [1, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
    )

    assert MODULE.residual_document_offsets(
        documents,
        np.asarray([1, 4]),
    ).tolist() == [0, 1, 3]
    assert MODULE.residual_document_offsets(
        documents,
        np.asarray([], dtype=np.int64),
    ).tolist() == []
