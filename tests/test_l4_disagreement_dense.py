import numpy as np
import pytest

from l4_disagreement_dense import replay
from l4_kp_eval import measure
from l4_score import LEX


def test_audit_replays_both_references_and_stable_ties(tmp_path):
    rows = [dict(positive=[0])]
    dense = np.array([[1., 1., 0.]])
    bm = np.array([[0., 1., 0.]])
    np.save(tmp_path / 'dense.npy', measure(dense, rows))
    np.save(tmp_path / 'dense_bm25.npy', measure(dense + LEX * bm, rows))
    assert replay(tmp_path, rows, dense, bm).tolist() == [[0, 1, 2]]
    with pytest.raises(ValueError, match='drift'):
        replay(tmp_path, rows, dense, -bm)
