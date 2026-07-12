from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'train_m1670_score_spectrum_branch',
    SCRIPTS / 'train_m1670_score_spectrum_branch.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def candidate_row() -> object:
    return MODULE.CandidateRow(
        source_index=7,
        query='query',
        documents=tuple(f'doc-{index}' for index in range(9)),
        cross_scores=tuple(float(index) for index in range(9)),
    )


def test_select_rows_applies_persisted_candidate_source() -> None:
    rows = [candidate_row()]
    indices = np.asarray([[0, 2, 5, 8]], dtype=np.int64)
    actual = MODULE.select_rows(rows, indices)
    assert actual[0].documents == ('doc-0', 'doc-2', 'doc-5', 'doc-8')
    assert actual[0].cross_scores == (0.0, 2.0, 5.0, 8.0)


def test_select_scores_uses_same_candidate_order() -> None:
    scores = np.asarray([[10.0, 9.0, 8.0, 7.0, 6.0]])
    indices = np.asarray([[0, 2, 3, 4]], dtype=np.int64)
    assert MODULE.select_scores(scores, indices).tolist() == [
        [10.0, 8.0, 7.0, 6.0]
    ]


def test_select_rows_rejects_duplicate_candidates() -> None:
    rows = [candidate_row()]
    indices = np.asarray([[0, 2, 2, 8]], dtype=np.int64)
    try:
        MODULE.select_rows(rows, indices)
    except ValueError as error:
        assert 'unique negatives' in str(error)
    else:
        raise AssertionError('duplicate candidates must fail')
