from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'train_m1723_joint_residual_source.py'
SPEC = importlib.util.spec_from_file_location('m1723_joint', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_rank_probability_uses_fixed_teacher_order() -> None:
    probability, positive = MODULE.rank_probability(
        [4, 2],
        [2, 1, 4, 3],
    )

    assert positive.tolist() == [True, False, True, False]
    assert probability[2] > probability[0] > 0.0
    assert np.isclose(probability.sum(), 1.0)


def test_candidate_surface_changes_only_teacher_target() -> None:
    pool = MODULE.DensePool(
        queries=np.eye(2, dtype=np.float32),
        documents=np.eye(8, 2, dtype=np.float32),
        candidates=np.empty((2, 0), dtype=np.int32),
        dense_top256=np.asarray(
            [[0, 1, 2, 3], [4, 5, 6, 7]],
            dtype=np.int32,
        ),
        query_ids=('q0', 'q1'),
        document_ids=tuple(f'd{value}' for value in range(8)),
    )
    bm25 = MODULE.BM25Surface(
        indices=np.asarray([[0, -1], [4, -1]], dtype=np.int32),
        scores=np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        counts=np.asarray([1, 1], dtype=np.int32),
    )

    surface = MODULE.build_candidate_surface(
        pool,
        bm25,
        candidates=6,
        teacher_documents=3,
        seed=1,
    )

    assert surface.indices.shape == (2, 6)
    assert surface.dense_positive[0].sum() == 3
    assert surface.residual_positive[0].sum() == 3
    covered_offset = surface.indices[0].tolist().index(0)
    assert surface.dense_positive[0, covered_offset]
    assert not surface.residual_positive[0, covered_offset]


def test_candidate_surface_never_overfills_disjoint_targets() -> None:
    documents = 300
    dense = np.arange(256, dtype=np.int32)[None, :]
    pool = MODULE.DensePool(
        queries=np.ones((1, 2), dtype=np.float32),
        documents=np.ones((documents, 2), dtype=np.float32),
        candidates=np.empty((1, 0), dtype=np.int32),
        dense_top256=dense,
        query_ids=('q0',),
        document_ids=tuple(f'd{value}' for value in range(documents)),
    )
    bm25 = MODULE.BM25Surface(
        indices=np.arange(96, dtype=np.int32)[None, :],
        scores=np.ones((1, 96), dtype=np.float32),
        counts=np.asarray([96], dtype=np.int32),
    )

    surface = MODULE.build_candidate_surface(
        pool,
        bm25,
        candidates=128,
        teacher_documents=96,
        seed=2,
    )

    assert surface.indices.shape == (1, 128)
    assert len(set(surface.indices[0].tolist())) == 128


class FakeAssignments:
    def soft_assignments(
        self,
        vectors: torch.Tensor,
        _temperature: float,
    ) -> torch.Tensor:
        return functional.softmax(vectors, dim=-1)


functional = torch.nn.functional


def test_top_probe_assignment_has_hard_forward_and_soft_gradient() -> None:
    vectors = torch.tensor(
        [[[3.0, 2.0, 1.0, 0.0]]],
        requires_grad=True,
    )
    assignment = MODULE.top_probe_assignments(
        FakeAssignments(),
        vectors,
        temperature=1.0,
        probes=2,
    )

    assert torch.count_nonzero(assignment).item() == 2
    assert torch.allclose(assignment.sum(dim=-1), torch.ones((1, 1)))
    (assignment * vectors).sum().backward()
    assert vectors.grad is not None
    assert torch.isfinite(vectors.grad).all()


def test_expected_read_ratio_matches_sum_of_selected_posting_df() -> None:
    query = torch.tensor([[[0.5, 0.5]]])
    documents = torch.tensor(
        [
            [[1.0, 0.0]],
            [[1.0, 0.0]],
            [[0.0, 1.0]],
            [[0.0, 1.0]],
        ]
    )

    ratio = MODULE.expected_query_read_ratio(
        query,
        documents,
        probes=2,
    )

    assert torch.isclose(ratio, torch.tensor(1.0))


def test_read_cost_from_hard_keys_counts_posting_reads() -> None:
    document_keys = np.asarray(
        [
            [[0]],
            [[0]],
            [[1]],
            [[1]],
        ],
        dtype=np.int32,
    )
    query_keys = np.asarray([[[0, 1]]], dtype=np.int32)

    result = MODULE.read_cost_from_keys(
        query_keys,
        document_keys,
        keys_per_group=2,
        probes=2,
    )

    assert np.isclose(result['semantic_posting_read_ratio'], 1.0)
    assert np.isclose(result['max_df_ratio'], 0.5)


def variant(score: float, *, trained: bool = True) -> dict[str, object]:
    base = {
        'unified_overlap_at_100': 0.80,
        'unified_overlap_at_256': 0.70,
        'residual_recovery_at_100': 0.70,
        'residual_recovery_at_256': 0.60,
        'semantic_posting_read_ratio': 0.15,
        'max_df_ratio': 0.01,
    }
    selected = {
        'unified_overlap_at_100': score,
        'unified_overlap_at_256': 0.72,
        'residual_recovery_at_100': 0.73,
        'residual_recovery_at_256': 0.62,
        'semantic_posting_read_ratio': 0.16,
        'max_df_ratio': 0.015,
    }
    return {
        'base': base,
        'selected': selected,
        'selected_trained_checkpoint': trained,
    }


def test_decision_requires_quality_cost_and_control_advantage() -> None:
    residual = variant(0.83)
    dense = variant(0.81)
    dense['selected']['unified_overlap_at_256'] = 0.70
    dense['selected']['residual_recovery_at_100'] = 0.71
    dense['selected']['residual_recovery_at_256'] = 0.605

    decision, gate = MODULE.decide(residual, dense)

    assert decision == 'authorize_m1723b_full_joint_residual_source'
    assert gate['beats_dense_control'] is True

    residual['selected']['max_df_ratio'] = 0.03
    decision, gate = MODULE.decide(residual, dense)
    assert decision == 'hold_joint_source_below_scale_gate'
    assert gate['max_df_pass'] is False
