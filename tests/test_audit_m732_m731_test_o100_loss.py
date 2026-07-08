import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.audit_m732_m731_test_o100_loss import (  # noqa: E402
    decide,
    membership_delta,
    rank_map,
)


def test_membership_delta_tracks_dense_top100_hits() -> None:
    dense_order = np.arange(120, dtype=np.int64)
    p1_order = np.arange(120, dtype=np.int64)
    candidate_order = np.concatenate([
        np.arange(1, 100, dtype=np.int64),
        np.asarray([101], dtype=np.int64),
        np.asarray([0], dtype=np.int64),
        np.arange(102, 120, dtype=np.int64),
    ])

    lost, gained = membership_delta(
        candidate_order=candidate_order,
        dense_order=dense_order,
        p1_order=p1_order,
    )

    assert lost == {0}
    assert gained == set()


def test_rank_map_is_one_based() -> None:
    ranks = rank_map(np.asarray([4, 2, 9], dtype=np.int64))

    assert ranks == {4: 1, 2: 2, 9: 3}


def test_decide_marks_broad_instability() -> None:
    payload = {
        'rank_summary': {
            'r64': {'loss_queries': 4},
            'r128': {'loss_queries': 1},
        },
    }

    decision = decide(payload)

    assert decision['status'] == 'broad_test_o100_instability'


def test_decide_marks_localized_boundary_churn() -> None:
    payload = {
        'rank_summary': {
            'r64': {'loss_queries': 3},
            'r128': {'loss_queries': 1},
        },
    }

    decision = decide(payload)

    assert decision['status'] == 'localized_boundary_churn'
