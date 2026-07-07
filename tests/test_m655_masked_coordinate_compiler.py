import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.probe_m655_masked_coordinate_compiler import (  # noqa: E402
    MaskEntry,
    MaskProfile,
    filtered_coord_rows,
    global_delta_vector,
    _select_entries,
)


def test_select_entries_prefers_accepted_over_safe() -> None:
    args = argparse.Namespace(
        global_scale=0.01,
        global_scale_cap=0.05,
        mask_dims=2,
        min_mask_count=1,
    )
    counters = {
        'accepted': Counter({(7, 1): 1}),
        'safe': Counter({(3, 1): 10, (7, -1): 5}),
        'candidate': Counter({(9, 1): 20}),
    }
    score_sums = {
        'accepted': Counter({(7, 1): 0.02}),
        'safe': Counter({(3, 1): 1.0, (7, -1): 1.0}),
        'candidate': Counter({(9, 1): 1.0}),
    }

    profile = _select_entries(
        args=args,
        counters=counters,
        score_sums=score_sums,
    )

    assert [entry.dim for entry in profile.entries] == [7, 3]
    assert profile.entries[0].source == 'accepted'
    assert profile.entries[0].direction == 1.0


def test_filtered_coord_rows_requires_frozen_direction() -> None:
    profile = MaskProfile(entries=(
        MaskEntry(dim=2, direction=1.0, global_scale=0.01,
                  score=1.0, source='safe'),
    ), source_counts={'safe': 1})
    rows = [
        {'dim': 2, 'direction': 1.0, 'unit_gain': 1.0},
        {'dim': 2, 'direction': -1.0, 'unit_gain': 2.0},
        {'dim': 3, 'direction': 1.0, 'unit_gain': 3.0},
    ]

    filtered = filtered_coord_rows(coord_rows=rows, profile=profile)

    assert len(filtered) == 1
    assert filtered[0]['dim'] == 2
    assert filtered[0]['direction'] == 1.0


def test_global_delta_vector_uses_signed_scales() -> None:
    profile = MaskProfile(entries=(
        MaskEntry(dim=0, direction=1.0, global_scale=0.01,
                  score=1.0, source='accepted'),
        MaskEntry(dim=2, direction=-1.0, global_scale=0.02,
                  score=1.0, source='safe'),
    ), source_counts={'accepted': 1, 'safe': 1})

    delta = global_delta_vector(profile, width=4)

    np.testing.assert_allclose(delta, np.asarray([0.01, 0.0, -0.02, 0.0]))
