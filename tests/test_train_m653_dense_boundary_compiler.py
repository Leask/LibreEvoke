import argparse
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.train_m653_dense_boundary_compiler import (  # noqa: E402
    TailListwiseExample,
    TaskData,
    atom_vector,
    dense_boundary_loss,
    gate_decision,
    tail_listwise_loss,
)


def test_atom_vector_recovers_signed_dot_query_dual() -> None:
    row = {
        'atom_ids': [0, 1, 4, 5],
        'atom_metadata': {'emission_mode': 'signed_dot_query_dual'},
        'atom_weights': [0.2, -0.2, -0.3, 0.3],
        'embedding': [0.0, 0.0, 0.0],
    }

    vector = atom_vector(row)

    np.testing.assert_allclose(
        vector,
        np.array([0.2, 0.0, -0.3], dtype=np.float32),
    )


def test_dense_boundary_loss_prefers_dense_boundary_direction() -> None:
    target = torch.tensor([0.1, 0.2])
    good = torch.tensor([0.15, 0.25])
    bad = torch.tensor([-0.15, -0.25])

    good_loss = dense_boundary_loss(
        generated_margin=good,
        margin_scale=1.0,
        target_margin=target,
    )
    bad_loss = dense_boundary_loss(
        generated_margin=bad,
        margin_scale=1.0,
        target_margin=target,
    )

    assert good_loss['pairwise'] < bad_loss['pairwise']
    assert good_loss['fit'] < bad_loss['fit']


def test_gate_rejects_dense_overlap_regression() -> None:
    args = argparse.Namespace(
        active_support_floor=1.0,
        cub_regression_tolerance=0.0,
        overlap_regression_tolerance=0.0,
        recall_regression_tolerance=0.0,
        support_cosine_floor=0.999,
    )
    baseline = {
        'dense_overlap_at_100': 0.95,
        'dense_overlap_at_256': 0.96,
        'recall_at_100': 0.80,
        'recall_at_1000': 0.90,
    }
    candidate = {
        **baseline,
        'active_support_recall': 1.0,
        'dense_overlap_at_100': 0.94,
        'support_cosine': 1.0,
    }

    decision = gate_decision(
        args=args,
        baseline=baseline,
        boundary={'positive_margin_rate': 0.01},
        candidate=candidate,
        selected_epoch=1,
        selected_step=1,
    )

    assert decision['status'] == 'dense_equivalence_gate_failed'
    assert decision['checks']['dense_overlap_100_safe'] is False


def test_tail_listwise_loss_backpropagates_teacher_distribution() -> None:
    args = argparse.Namespace(
        tail_listwise_query_batch_size=1,
        tail_listwise_temperature=0.1,
        tail_listwise_weight=1.0,
    )
    compiler = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        compiler.weight.copy_(torch.eye(3))
    task = TaskData(
        dataset='toy',
        doc_ids=['d1', 'd2'],
        doc_index={'d1': 0, 'd2': 1},
        doc_p1=np.asarray([
            [1.0, 0.0, 0.1],
            [0.0, 1.0, 0.1],
        ], dtype=np.float32),
        doc_root=np.asarray([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float32),
        qrels={},
        query_ids=['q1'],
        query_index={'q1': 0},
        query_p1=np.asarray([[1.0, 1.0, 1.0]], dtype=np.float32),
        query_root=np.asarray([[0.2, 0.1, 0.3]], dtype=np.float32),
    )
    example = TailListwiseExample(
        dataset='toy',
        dense_scores=np.asarray([0.5, 0.1], dtype=np.float32),
        doc_indices=np.asarray([0, 1], dtype=np.int64),
        query_index=0,
        split='train',
    )

    loss = tail_listwise_loss(
        args=args,
        compiler=compiler,
        device=torch.device('cpu'),
        examples=[example],
        rng=np.random.default_rng(1),
        tasks={'toy': task},
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert compiler.weight.grad is not None
