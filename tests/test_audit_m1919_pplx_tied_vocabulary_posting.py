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
    'audit_m1919_pplx_tied_vocabulary_posting',
    SCRIPTS / 'audit_m1919_pplx_tied_vocabulary_posting.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_sparse_dot_uses_shared_coordinates() -> None:
    actual = MODULE.sparse_dot(
        np.asarray([2, 5], dtype=np.int32),
        np.asarray([3.0, 4.0], dtype=np.float32),
        np.asarray([1, 2], dtype=np.int32),
        np.asarray([9.0, 2.0], dtype=np.float32),
    )
    assert actual == 6.0


def test_posting_cost_reports_corpus_df_and_lexical_fraction() -> None:
    rows = [
        {
            'ids': np.asarray([1, 2], dtype=np.int32),
            'input_ids': {1},
        },
        {
            'ids': np.asarray([1, 3], dtype=np.int32),
            'input_ids': {3},
        },
    ]
    actual = MODULE.posting_cost(rows, 2)
    assert actual['mean_nonzero'] == 2.0
    assert actual['max_df_ratio'] == 1.0
    assert actual['mean_input_token_fraction'] == 0.5


def test_stratified_rows_round_robins_subsets() -> None:
    rows = [
        {'subset': 'b', 'id': 1},
        {'subset': 'b', 'id': 2},
        {'subset': 'a', 'id': 3},
        {'subset': 'a', 'id': 4},
    ]
    actual = MODULE.stratified_rows(rows, 3)
    assert [row['id'] for row in actual] == [3, 1, 4]
