from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from train_m1610_hierarchical_path_source import (  # noqa: E402
    HierarchicalPathIndexer,
    balanced_assignment,
    build_postings,
    path_to_leaf,
)


def test_balanced_assignment_differs_by_at_most_one() -> None:
    scores = torch.randn(19, 4, generator=torch.Generator().manual_seed(1))
    assignment = balanced_assignment(scores)
    counts = torch.bincount(assignment, minlength=4)
    assert int(counts.max() - counts.min()) <= 1


def test_path_to_leaf_uses_base_branching_digits() -> None:
    paths = np.asarray([[0, 0, 0], [1, 2, 3], [3, 3, 3]])
    leaves = path_to_leaf(paths, branching=4)
    assert leaves.tolist() == [0, 27, 63]


def test_beam_contains_greedy_leaf() -> None:
    model = HierarchicalPathIndexer(
        6,
        depth=3,
        branching=3,
        logit_scale=5.0,
    )
    vectors = torch.randn(7, 6, generator=torch.Generator().manual_seed(2))
    greedy_paths = model.greedy_paths(vectors).numpy()
    greedy_leaves = path_to_leaf(greedy_paths, branching=3)
    beam_leaves, beam_scores = model.beam_leaves(vectors, beam_size=5)
    assert beam_leaves.shape == (7, 5)
    assert beam_scores.shape == (7, 5)
    for row, leaf in zip(beam_leaves.tolist(), greedy_leaves.tolist()):
        assert leaf in row


def test_build_postings_preserves_document_membership() -> None:
    leaves = np.asarray([2, 1, 2, 0, 2], dtype=np.int64)
    postings, df = build_postings(leaves, leaf_count=4)
    assert postings[2].tolist() == [0, 2, 4]
    assert df.tolist() == [1, 1, 3, 0]
