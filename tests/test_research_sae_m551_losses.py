import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from research_sae_m551_dream_lite_posting import baseline_sparse_score_loss
from research_sae_m551_dream_lite_posting import dense_topk_recall_surrogate_loss
from research_sae_m551_dream_lite_posting import DreamLitePostingEncoder
from research_sae_m551_dream_lite_posting import hard_topk_normalize


def test_baseline_sparse_score_loss_is_zero_for_matching_surface() -> None:
    query_rows = torch.tensor(
        [
            [0.8, 0.1, -0.4, 0.2],
            [0.3, -0.7, 0.2, 0.1],
        ],
        dtype=torch.float32,
    )
    doc_rows = torch.tensor(
        [
            [
                [0.7, 0.2, -0.2, 0.1],
                [0.1, -0.9, 0.2, 0.1],
            ],
            [
                [0.3, -0.6, 0.1, 0.4],
                [-0.4, 0.2, 0.6, 0.1],
            ],
        ],
        dtype=torch.float32,
    )
    query_sparse = hard_topk_normalize(query_rows, active_dims=2)
    flat_docs = doc_rows.reshape(4, 4)
    doc_sparse = hard_topk_normalize(flat_docs, active_dims=2).reshape(2, 2, 4)
    baseline_scores = (query_sparse[:, None, :] * doc_sparse).sum(dim=-1)

    loss = baseline_sparse_score_loss(
        scores=baseline_scores,
        query_rows=query_rows,
        doc_rows=doc_rows,
        active_dims=2,
    )

    assert float(loss) < 1.0e-8


def test_baseline_sparse_score_loss_penalizes_drift() -> None:
    query_rows = torch.tensor([[0.8, 0.1, -0.4, 0.2]], dtype=torch.float32)
    doc_rows = torch.tensor(
        [[[0.7, 0.2, -0.2, 0.1], [0.1, -0.9, 0.2, 0.1]]],
        dtype=torch.float32,
    )
    scores = torch.tensor([[-1.0, 1.0]], dtype=torch.float32)

    loss = baseline_sparse_score_loss(
        scores=scores,
        query_rows=query_rows,
        doc_rows=doc_rows,
        active_dims=2,
    )

    assert float(loss) > 1.0


def test_topk_recall_surrogate_penalizes_topk_inversion() -> None:
    class Args:
        topk_recall_k = 2
        topk_recall_scale = 8.0
        topk_recall_weight = 1.0

    targets = torch.tensor([[4.0, 3.0, 1.0, 0.0]], dtype=torch.float32)
    aligned = torch.tensor([[4.0, 3.0, 1.0, 0.0]], dtype=torch.float32)
    inverted = torch.tensor([[0.0, 1.0, 3.0, 4.0]], dtype=torch.float32)

    aligned_loss = dense_topk_recall_surrogate_loss(
        scores=aligned,
        targets=targets,
        args=Args(),
    )
    inverted_loss = dense_topk_recall_surrogate_loss(
        scores=inverted,
        targets=targets,
        args=Args(),
    )

    assert float(aligned_loss) < 1.0e-4
    assert float(inverted_loss) > 10.0


def test_local_soft_packing_eval_uses_hard_active_support() -> None:
    model = DreamLitePostingEncoder(
        input_dims=4,
        hidden_dims=0,
        residual_scale=0.0,
        variant='shared_local_soft_packing',
        active_dims=2,
        coordinate_gain_clip=0.2,
        packing_temperature=0.08,
    )
    rows = torch.tensor(
        [[0.8, 0.1, -0.4, 0.2], [0.3, -0.7, 0.2, 0.1]],
        dtype=torch.float32,
    )

    model.eval()
    projected = model.project_docs(rows)
    non_zero = (projected.abs() > 1.0e-7).sum(dim=1)

    assert non_zero.tolist() == [2, 2]
