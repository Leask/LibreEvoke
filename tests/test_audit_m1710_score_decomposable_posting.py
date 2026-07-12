from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1710_score_decomposable_posting.py'
)
SPEC = importlib.util.spec_from_file_location('m1710_capacity', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_first_level_projection_preserves_axis_aligned_values() -> None:
    grouped = torch.tensor(
        [
            [[2.0, 0.0]],
            [[0.0, 3.0]],
        ]
    )
    codebooks = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    assignments, impacts, residual = MODULE.first_level_projection(
        grouped,
        codebooks,
    )
    assert assignments.tolist() == [[0], [1]]
    assert impacts.tolist() == [[2.0], [3.0]]
    assert torch.allclose(residual, torch.zeros_like(residual))


def test_stable_ranking_uses_document_offset_for_ties() -> None:
    ranking = MODULE.stable_ranking(
        np.asarray([1.0, 1.0, 2.0, 9.0]),
        np.asarray([True, True, True, False]),
        limit=3,
    )
    assert ranking.tolist() == [2, 0, 1]


def test_assignment_df_counts_each_group_independently() -> None:
    assignments = torch.tensor(
        [
            [0, 1],
            [0, 0],
            [1, 1],
        ]
    )
    result = MODULE.assignment_df(assignments, keys=2)
    assert result.tolist() == [[2, 1], [1, 2]]


def test_policy_gate_is_conjunctive() -> None:
    row = {
        'direct': {
            'dense_overlap_at_100': 0.96,
            'dense_overlap_at_256': 0.91,
        },
        'exact_dense_rerank_upper': {
            'dense_overlap_at_100': 0.97,
            'dense_overlap_at_256': 0.92,
        },
        'posting_read_ratio_mean': 0.20,
        'minimum_touched_documents': 256,
    }
    source = {'max_df_ratio': 0.019}
    MODULE.add_policy_cost_and_gate(
        row,
        source=source,
        max_reads=0.30,
        max_df=0.02,
    )
    assert row['gate']['pass']
    row['direct']['dense_overlap_at_100'] = 0.94
    MODULE.add_policy_cost_and_gate(
        row,
        source=source,
        max_reads=0.30,
        max_df=0.02,
    )
    assert not row['gate']['pass']


def test_decision_distinguishes_score_from_access_failure() -> None:
    ceiling = {
        'dense_overlap_at_100': 0.99,
        'dense_overlap_at_256': 0.96,
    }
    row = {
        'name': 'candidate',
        'direct': {
            'dense_overlap_at_100': 0.90,
            'dense_overlap_at_256': 0.85,
        },
        'exact_dense_rerank_upper': {
            'dense_overlap_at_100': 0.96,
            'dense_overlap_at_256': 0.91,
        },
        'posting_read_ratio_mean': 0.20,
        'gate': {'pass': False},
    }
    decision, selected = MODULE.decide([row], ceiling)
    assert decision == 'stop_m1710_score_decomposition'
    assert selected is None
    row['exact_dense_rerank_upper']['dense_overlap_at_100'] = 0.90
    decision, selected = MODULE.decide([row], ceiling)
    assert decision == 'stop_m1710_bounded_access_tradeoff'
    assert selected is None


def test_decision_selects_lowest_cost_passing_policy() -> None:
    ceiling = {
        'dense_overlap_at_100': 0.99,
        'dense_overlap_at_256': 0.96,
    }
    rows = []
    for name, reads in (('high', 0.20), ('low', 0.10)):
        rows.append(
            {
                'name': name,
                'direct': {
                    'dense_overlap_at_100': 0.96,
                    'dense_overlap_at_256': 0.91,
                },
                'exact_dense_rerank_upper': {
                    'dense_overlap_at_100': 0.97,
                    'dense_overlap_at_256': 0.92,
                },
                'posting_read_ratio_mean': reads,
                'gate': {'pass': True},
            }
        )
    decision, selected = MODULE.decide(rows, ceiling)
    assert decision == 'authorize_m1710_official_fiqa_replication'
    assert selected == 'low'
