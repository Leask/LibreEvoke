#!/usr/bin/env python3

from __future__ import annotations

import argparse
from contextlib import nullcontext
import inspect
import json
import random
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

from diffsae import AdaptiveTopKSAE, DifferentiableSparseRetriever, SparseDotConfig
from diffsae.losses import (
    k_budget_loss,
    multi_positive_cross_entropy_loss,
    reconstruction_loss,
    score_cross_entropy_loss,
    score_kl_distillation_loss,
    topk_recall_loss,
)
from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    evaluate_baselines,
    group_indices,
    load_candidate_bank,
    rank_metrics,
    summarize_bank,
)


DEFAULT_TRAIN_ROOT = Path('/home/huoju/leask/runs/m130-pplx-all-data-candidate-rows')
DEFAULT_EVAL_ROOT = Path('/home/huoju/leask/runs/bm25sae-pplx-all-data-eval-candidate-rows')
DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/bm25sae-pplx16384k96-stageb-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Stage B BM25-aware ranking training for the canonical M130 '
            'bm25sae route.'
        ),
    )
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--init-checkpoint',
        type=Path,
        default=None,
        help=(
            'Optional checkpoint used to initialize the retriever. Omit for '
            'from-scratch Stage-B smoke runs; RLT main runs should pass a '
            'new RLT Stage-A checkpoint, not a legacy Stage-A checkpoint.'
        ),
    )
    parser.add_argument('--run-name', default='bm25sae-pplx16384k96-stageb-v1')
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--n-features', type=int, default=16384)
    parser.add_argument('--feature-k', type=int, default=96)
    parser.add_argument(
        '--query-feature-k',
        type=int,
        default=0,
        help='Optional query-side TopK. Zero uses --feature-k.',
    )
    parser.add_argument(
        '--doc-feature-k',
        type=int,
        default=0,
        help='Optional document-side TopK. Zero uses --feature-k.',
    )
    parser.add_argument(
        '--active-k-schedule',
        choices=['none', 'linear'],
        default='none',
        help=(
            'Optional training-time query/doc active-k schedule applied inside '
            'the SAE encoder forward path.'
        ),
    )
    parser.add_argument('--schedule-query-feature-k-start', type=int, default=0)
    parser.add_argument('--schedule-doc-feature-k-start', type=int, default=0)
    parser.add_argument('--schedule-query-feature-k-end', type=int, default=0)
    parser.add_argument('--schedule-doc-feature-k-end', type=int, default=0)
    parser.add_argument('--active-k-warmup-frac', type=float, default=0.10)
    parser.add_argument('--active-k-anneal-end-frac', type=float, default=0.70)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--st-after', type=int, default=3500)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument(
        '--eval-batch-size',
        type=int,
        default=64,
        help=(
            'Batch size for periodic candidate-surface evaluation. Use 0 to '
            'match --batch-size.'
        ),
    )
    parser.add_argument('--lr', type=float, default=5.0e-5)
    parser.add_argument('--loss-recall', type=float, default=1.0)
    parser.add_argument('--loss-single-ce', type=float, default=0.2)
    parser.add_argument('--loss-multi-ce', type=float, default=0.8)
    parser.add_argument('--loss-teacher-kl', type=float, default=0.25)
    parser.add_argument('--loss-teacher-rank-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-teacher-positive-ce', type=float, default=0.0)
    parser.add_argument('--loss-row-pairwise-preference', type=float, default=0.0)
    parser.add_argument('--loss-complement', type=float, default=0.35)
    parser.add_argument('--loss-final-hard-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-sae-hard-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-final-graded-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-sae-graded-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-final-bm25-noharm', type=float, default=0.0)
    parser.add_argument('--loss-sae-bm25-noharm', type=float, default=0.0)
    parser.add_argument('--loss-reconstruction', type=float, default=0.02)
    parser.add_argument('--loss-k-budget', type=float, default=0.001)
    parser.add_argument('--loss-scale-regularization', type=float, default=0.0)
    parser.add_argument('--loss-high-df-regularization', type=float, default=0.0)
    parser.add_argument('--high-df-regularization-threshold', type=float, default=0.12)
    parser.add_argument('--hard-pairwise-top-negatives', type=int, default=32)
    parser.add_argument('--graded-pairwise-top-negatives', type=int, default=32)
    parser.add_argument('--graded-pairwise-positive-min-grade', type=float, default=2.0)
    parser.add_argument('--graded-pairwise-negative-max-grade', type=float, default=1.0)
    parser.add_argument('--graded-pairwise-margin', type=float, default=0.05)
    parser.add_argument(
        '--graded-pairwise-mode',
        choices=['positive_vs_nonpositive', 'all_gaps'],
        default='positive_vs_nonpositive',
    )
    parser.add_argument('--bm25-noharm-min-positive', type=float, default=0.75)
    parser.add_argument('--bm25-noharm-margin', type=float, default=0.05)
    parser.add_argument('--bm25-noharm-top-negatives', type=int, default=16)
    parser.add_argument('--teacher-rank-positive-k', type=int, default=8)
    parser.add_argument('--teacher-rank-negative-k', type=int, default=32)
    parser.add_argument('--teacher-rank-margin', type=float, default=0.0)
    parser.add_argument('--teacher-positive-k', type=int, default=1)
    parser.add_argument('--teacher-positive-temperature', type=float, default=0.2)
    parser.add_argument('--row-pairwise-margin', type=float, default=0.0)
    parser.add_argument('--loss-old-only-pairwise', type=float, default=0.0)
    parser.add_argument('--old-only-pairwise-margin', type=float, default=0.05)
    parser.add_argument('--old-only-pairwise-multiplier', type=float, default=8.0)
    parser.add_argument(
        '--old-only-aux-root',
        type=Path,
        default=None,
        help=(
            'Optional teacher-v2 candidate root used only for gated old-only '
            'pairwise auxiliary batches. The main CE train root is unchanged.'
        ),
    )
    parser.add_argument(
        '--old-only-aux-candidate-k',
        type=int,
        default=0,
        help='Candidate K for --old-only-aux-root. Zero uses --candidate-k.',
    )
    parser.add_argument(
        '--old-only-aux-batch-size',
        type=int,
        default=0,
        help='Rows sampled from old-only aux root per step. Zero disables aux.',
    )
    parser.add_argument('--old-only-aux-max-rows', type=int, default=0)
    parser.add_argument('--old-only-aux-every', type=int, default=1)
    parser.add_argument(
        '--row-pairwise-rank-weight-mode',
        choices=['none', 'ndcg_gap', 'top_negative'],
        default='none',
    )
    parser.add_argument('--row-pairwise-rank-weight-alpha', type=float, default=0.0)
    parser.add_argument('--row-pairwise-rank-weight-top-k', type=int, default=10)
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument(
        '--teacher-checkpoint',
        type=Path,
        default=None,
        help=(
            'Optional frozen BM25-SAE checkpoint used as the Stage-B '
            'distillation teacher. If omitted, --loss-teacher-kl keeps the '
            'historical dense-score teacher behavior.'
        ),
    )
    parser.add_argument(
        '--teacher-feature-k',
        type=int,
        default=0,
        help='Teacher TopK used for both query/doc when side-specific values are zero.',
    )
    parser.add_argument(
        '--teacher-query-feature-k',
        type=int,
        default=0,
        help='Optional teacher query-side TopK. Zero falls back to --teacher-feature-k.',
    )
    parser.add_argument(
        '--teacher-doc-feature-k',
        type=int,
        default=0,
        help='Optional teacher document-side TopK. Zero falls back to --teacher-feature-k.',
    )
    parser.add_argument('--initial-sae-scale', type=float, default=1.0)
    parser.add_argument('--initial-bm25-scale', type=float, default=1.0)
    parser.add_argument(
        '--freeze-fusion-scales',
        action='store_true',
        help=(
            'Keep the global SAE/BM25 fusion scales fixed at their initial '
            'values. This is useful for loss-ablation runs where learned '
            'fusion calibration would otherwise obscure the representation '
            'training signal.'
        ),
    )
    parser.add_argument('--target-sae-scale', type=float, default=1.0)
    parser.add_argument('--target-bm25-scale', type=float, default=1.0)
    parser.add_argument(
        '--fusion-normalize-sae',
        action='store_true',
        help=(
            'Normalize SAE scores before BM25+SAE fusion. The full-corpus '
            'evaluator min-max normalizes source scores, so this option tests '
            'whether candidate-surface scale learning transfers better when '
            'the training geometry matches evaluation.'
        ),
    )
    parser.add_argument(
        '--fusion-bm25-mode',
        choices=['additive', 'residual', 'excess'],
        default='additive',
        help=(
            'How BM25 contributes to the final BM25+SAE score. residual and '
            'excess keep SAE as the primary ordering signal and use BM25 as a '
            'bounded lexical boost instead of an equal additive source.'
        ),
    )
    parser.add_argument(
        '--primary-loss-score',
        choices=['final', 'semantic'],
        default='final',
        help=(
            'Score surface used by loss_single/loss_multi and explicit '
            'row-pairwise preferences. final preserves historical Q2 '
            'BM25+SAE fusion behavior; semantic trains directly on the SAE '
            'semantic scorer before BM25 fusion.'
        ),
    )
    parser.add_argument(
        '--sae-score-mode',
        choices=['sparse_dot', 'latent_bm25', 'm310_latent_plus_sparse_dot'],
        default='sparse_dot',
        help=(
            'Semantic scorer used before BM25 fusion. sparse_dot preserves '
            'the historical Stage-B behavior; latent_bm25 trains against a '
            'BM25-style latent-term scorer; m310_latent_plus_sparse_dot uses '
            'row-normalized latent BM25 plus row-normalized sparse dot.'
        ),
    )
    parser.add_argument('--m310-latent-score-weight', type=float, default=1.0)
    parser.add_argument('--m310-sparse-dot-weight', type=float, default=0.5)
    parser.add_argument(
        '--sparse-dot-idf-mode',
        choices=['none', 'query', 'symmetric'],
        default='none',
        help=(
            'Optional detached IDF weighting for the sparse_dot branch. '
            'query applies idf^gamma to query activations only; symmetric '
            'applies idf^(gamma/2) to query and document activations.'
        ),
    )
    parser.add_argument('--sparse-dot-idf-gamma', type=float, default=0.0)
    parser.add_argument('--latent-bm25-k1', type=float, default=1.2)
    parser.add_argument('--latent-bm25-b', type=float, default=0.75)
    parser.add_argument('--latent-bm25-idf-gamma', type=float, default=1.0)
    parser.add_argument(
        '--latent-bm25-tf-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='sqrt',
    )
    parser.add_argument(
        '--latent-bm25-query-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='sqrt',
    )
    parser.add_argument(
        '--latent-bm25-length-mode',
        choices=['sum', 'l0'],
        default='sum',
    )
    parser.add_argument(
        '--latent-bm25-idf-path',
        type=Path,
        default=None,
        help=(
            'Optional .pt/.pth/.npy/.json idf vector. If omitted, training '
            'uses a detached batch-local idf estimate from candidate docs.'
        ),
    )
    parser.add_argument(
        '--latent-bm25-idf-source',
        choices=['auto', 'batch_local', 'static', 'ema'],
        default='auto',
        help=(
            'IDF source for latent BM25 training. auto preserves historical '
            'behavior: static path if supplied, otherwise batch-local.'
        ),
    )
    parser.add_argument('--latent-bm25-idf-ema-decay', type=float, default=0.95)
    parser.add_argument('--latent-bm25-idf-snapshot-every', type=int, default=0)
    parser.add_argument('--latent-bm25-high-df-threshold', type=float, default=0.12)
    parser.add_argument(
        '--amp-dtype',
        choices=['none', 'bf16', 'fp16'],
        default='none',
        help='Optional CUDA autocast dtype for faster Stage-B training.',
    )
    parser.add_argument(
        '--matmul-precision',
        choices=['highest', 'high', 'medium'],
        default='highest',
        help='Float32 matmul precision; high/medium enable TF32 on CUDA.',
    )
    parser.add_argument(
        '--optimizer-fused',
        choices=['off', 'auto', 'on'],
        default='off',
        help='Use fused AdamW on CUDA when available.',
    )
    parser.add_argument(
        '--torch-compile',
        choices=['off', 'on'],
        default='off',
        help='Compile the differentiable retriever with torch.compile.',
    )
    parser.add_argument(
        '--torch-compile-mode',
        choices=['default', 'reduce-overhead', 'max-autotune'],
        default='default',
    )
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--eval-every', type=int, default=250)
    parser.add_argument(
        '--no-initial-eval',
        action='store_true',
        help='Skip the expensive step-1 candidate-surface eval.',
    )
    parser.add_argument(
        '--save-checkpoint-steps',
        default='',
        help=(
            'Comma-separated eval steps at which to save additional opt-in '
            'checkpoints, e.g. 3000,6000,9000. Empty by default.'
        ),
    )
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument(
        '--indexed-doc-bank',
        action='store_true',
        help=(
            'Store unique document embeddings plus per-row candidate indices '
            'instead of materializing [rows, candidate_k, dim] on CPU. This '
            'preserves float32 embeddings while avoiding large duplicate CPU '
            'banks for high candidate_k runs.'
        ),
    )
    parser.add_argument(
        '--weighted-row-sampling',
        action='store_true',
        help=(
            'Sample training rows proportional to row_weight from candidate '
            'rows. M150A2 hard-row training uses this to focus on full-corpus '
            'miss categories without changing the default Stage-B path.'
        ),
    )
    parser.add_argument('--selection-hit-k', type=int, default=10)
    parser.add_argument('--selection-hit-weight', type=float, default=1.0)
    parser.add_argument('--selection-mrr-weight', type=float, default=1.0)
    parser.add_argument('--selection-scale-drift-weight', type=float, default=0.0)
    parser.add_argument(
        '--selection-score',
        choices=['final', 'semantic'],
        default='final',
        help=(
            'Candidate-surface score family used for periodic best-checkpoint '
            'selection. final selects on bm25_sae_model; semantic selects on '
            'sae_model. This is a short-train smoke selector, not the '
            'cached-gate promotion gate.'
        ),
    )
    parser.add_argument(
        '--checkpoint-id',
        default='',
        help='Optional stable experiment/checkpoint identifier for Q0 lineage.',
    )
    parser.add_argument(
        '--lineage',
        default='Stage-A + CE Stage-B',
        help='Human-readable Q0 lineage label written to checkpoints/reports.',
    )
    parser.add_argument(
        '--experiment-stage',
        default='Q1-B0',
        help='Stage label for Q0/Q1-A/Q1-B0/Q1-B report grouping.',
    )
    parser.add_argument(
        '--stage-b-rows-label',
        default='',
        help='Short label for the Stage-B row surface used in reports.',
    )
    parser.add_argument(
        '--checkpoint-prefix',
        default='bm25sae_stageb',
        help='Filename prefix for best and step checkpoints.',
    )
    parser.add_argument(
        '--summary-filename',
        default='bm25sae_stageb_summary.json',
        help='Summary JSON filename.',
    )
    parser.add_argument(
        '--checkpoint-stage',
        default='stage_b_bm25_aware_ranking',
        help='Stage string written into checkpoint config.',
    )
    add_aim_args(parser)
    return parser.parse_args()


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    scores = scores.float()
    lo = scores.amin(dim=-1, keepdim=True).detach()
    hi = scores.amax(dim=-1, keepdim=True).detach()
    span = hi - lo
    eps = 1.0e-6
    scaled = (scores - lo) / span.clamp_min(eps)
    return torch.where(span > eps, scaled, torch.zeros_like(scaled))


def positive_weighted_multi_ce(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    scores = scores.float()
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    logits = scores / temperature
    positive_logits = logits.masked_fill(~relevant, torch.finfo(logits.dtype).min)
    row_loss = -(torch.logsumexp(positive_logits, dim=-1) - torch.logsumexp(logits, dim=-1))
    weight = row_weight.to(device=scores.device, dtype=scores.dtype).detach()
    return (row_loss * weight).sum() / weight.sum().clamp_min(1.0)


def hard_negative_pairwise_loss(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    *,
    top_negatives: int,
) -> torch.Tensor:
    """Push qrel positives above the hardest false positives in each row.

    Stage A can preserve the dense neighborhood while still compressing
    top-100 scores. This loss is intentionally ranking-first: it does not
    reduce active atoms or fanout, so Stage C can handle cost compression only
    after the useful ordering has been restored.
    """
    scores = scores.float()
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    negative = ~relevant
    valid = relevant.any(dim=-1) & negative.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_relevant = relevant[valid]
    positive_scores = valid_scores.masked_fill(~valid_relevant, -1.0e9)
    negative_scores = valid_scores.masked_fill(valid_relevant, -1.0e9)
    positive_anchor = torch.logsumexp(positive_scores, dim=-1)
    k = min(max(1, int(top_negatives)), valid_scores.size(-1))
    hard_negative_scores = negative_scores.topk(k=k, dim=-1).values
    return F.softplus(
        hard_negative_scores - positive_anchor.unsqueeze(-1),
    ).mean()


def graded_query_local_pairwise_loss(
    scores: torch.Tensor,
    grades: torch.Tensor,
    *,
    positive_min_grade: float,
    negative_max_grade: float,
    margin: float,
    top_negatives: int,
    mode: str,
) -> torch.Tensor:
    """Order judged documents by qrel grade inside each query row.

    This is intentionally query-local. It ignores unjudged candidates
    (grade < 0) so TREC judged negatives do not become global pseudo-labels
    for unrelated rows.
    """
    scores = scores.float()
    grades = grades.to(device=scores.device, dtype=scores.dtype).detach()
    row_losses: list[torch.Tensor] = []
    for row_scores, row_grades in zip(scores, grades):
        judged = row_grades >= 0.0
        if mode == 'positive_vs_nonpositive':
            high_mask = judged & (row_grades >= float(positive_min_grade))
            low_mask = judged & (row_grades <= float(negative_max_grade))
        elif mode == 'all_gaps':
            high_mask = judged
            low_mask = judged
        else:
            raise ValueError(f'unsupported graded pairwise mode: {mode}')
        if not bool(high_mask.any()) or not bool(low_mask.any()):
            continue

        high_scores = row_scores[high_mask]
        high_grades = row_grades[high_mask]
        low_scores = row_scores[low_mask]
        low_grades = row_grades[low_mask]
        if mode == 'all_gaps':
            valid_pairs = high_grades.unsqueeze(-1) > low_grades.unsqueeze(0)
        else:
            valid_pairs = torch.ones(
                (high_scores.numel(), low_scores.numel()),
                dtype=torch.bool,
                device=scores.device,
            )
        if not bool(valid_pairs.any()):
            continue

        k = min(max(1, int(top_negatives)), int(low_scores.numel()))
        hard_values, hard_idx = low_scores.topk(k=k, dim=0)
        hard_grades = low_grades.gather(dim=0, index=hard_idx)
        pair_mask = valid_pairs.gather(
            dim=1,
            index=hard_idx.unsqueeze(0).expand(valid_pairs.size(0), -1),
        )
        grade_gap = (high_grades.unsqueeze(-1) - hard_grades.unsqueeze(0)).clamp_min(1.0)
        pair_losses = F.softplus(
            hard_values.unsqueeze(0)
            - high_scores.unsqueeze(-1)
            + float(margin) * grade_gap,
        )
        selected = pair_losses[pair_mask]
        if selected.numel() > 0:
            row_losses.append(selected.mean())
    if not row_losses:
        return scores.sum() * 0.0
    return torch.stack(row_losses).mean()


def teacher_rank_pairwise_loss(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    relevant: torch.Tensor,
    *,
    positive_k: int,
    negative_k: int,
    margin: float,
) -> torch.Tensor:
    """Imitate teacher top-vs-low ordering without demoting qrel positives."""
    scores = scores.float()
    teacher_scores = teacher_scores.to(device=scores.device, dtype=scores.dtype).detach()
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    negative = ~relevant
    valid = negative.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_teacher = teacher_scores[valid]
    valid_negative = negative[valid]
    width = valid_scores.size(-1)
    pos_k = min(max(1, int(positive_k)), width)
    min_negative_count = int(valid_negative.sum(dim=-1).min().detach().cpu())
    neg_k = min(max(1, int(negative_k)), max(1, min_negative_count), width)

    positive_idx = valid_teacher.topk(k=pos_k, dim=-1).indices
    negative_teacher = valid_teacher.masked_fill(~valid_negative, float('inf'))
    negative_idx = negative_teacher.topk(
        k=neg_k,
        dim=-1,
        largest=False,
    ).indices

    positive_scores = valid_scores.gather(dim=-1, index=positive_idx)
    negative_scores = valid_scores.gather(dim=-1, index=negative_idx)
    return F.softplus(
        negative_scores.unsqueeze(1)
        - positive_scores.unsqueeze(-1)
        + float(margin),
    ).mean()


def teacher_positive_ce_loss(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    relevant: torch.Tensor,
    *,
    positive_k: int,
    temperature: float,
) -> torch.Tensor:
    """Focus CE on qrel positives that the teacher ranks highest.

    Unlike teacher rank-pairwise, this never treats non-qrel teacher top-k docs
    as positives. It is meant to preserve the teacher's useful positive choice
    while avoiding the false-positive promotion that can hurt fiqa rank quality.
    """
    scores = scores.float()
    teacher_scores = teacher_scores.to(device=scores.device, dtype=scores.dtype).detach()
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    valid = relevant.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_teacher = teacher_scores[valid]
    valid_relevant = relevant[valid]
    width = valid_scores.size(-1)
    k = min(max(1, int(positive_k)), width)
    teacher_positive = valid_teacher.masked_fill(~valid_relevant, float('-inf'))
    selected_values, selected_idx = teacher_positive.topk(k=k, dim=-1)
    selected_mask = torch.zeros_like(valid_relevant, dtype=torch.bool)
    selected_mask.scatter_(dim=-1, index=selected_idx, src=torch.isfinite(selected_values))

    logits = valid_scores / max(float(temperature), 1.0e-6)
    positive_logits = logits.masked_fill(~selected_mask, torch.finfo(logits.dtype).min)
    row_loss = -(
        torch.logsumexp(positive_logits, dim=-1)
        - torch.logsumexp(logits, dim=-1)
    )
    return row_loss.mean()


def explicit_row_pairwise_preference_loss(
    scores: torch.Tensor,
    positive_index: torch.Tensor,
    negative_index: torch.Tensor,
    mask: torch.Tensor,
    *,
    margin: float,
    rank_weight_mode: str,
    rank_weight_alpha: float,
    rank_weight_top_k: int,
) -> torch.Tensor:
    """Apply explicit row-local pair preferences from candidate rows."""
    scores = scores.float()
    width = scores.size(-1)
    positive_index = positive_index.to(device=scores.device, dtype=torch.long)
    negative_index = negative_index.to(device=scores.device, dtype=torch.long)
    mask = mask.to(device=scores.device, dtype=scores.dtype)
    valid = mask > 0.0
    if not bool(valid.any()):
        return scores.sum() * 0.0
    positive_index = positive_index.clamp(0, width - 1)
    negative_index = negative_index.clamp(0, width - 1)
    positive_scores = scores.gather(dim=-1, index=positive_index)
    negative_scores = scores.gather(dim=-1, index=negative_index)
    losses = F.softplus(negative_scores - positive_scores + float(margin))
    denominator = mask.sum().clamp_min(1.0)
    if rank_weight_mode != 'none' and float(rank_weight_alpha) > 0.0:
        with torch.no_grad():
            order = scores.detach().argsort(dim=-1, descending=True)
            current_ranks = torch.empty_like(order)
            rank_values = torch.arange(
                1,
                width + 1,
                device=scores.device,
                dtype=torch.long,
            ).expand_as(order)
            current_ranks.scatter_(dim=-1, index=order, src=rank_values)
            positive_rank = current_ranks.gather(dim=-1, index=positive_index)
            negative_rank = current_ranks.gather(dim=-1, index=negative_index)
            top_k = min(width, max(1, int(rank_weight_top_k)))
            positive_rank_f = positive_rank.to(dtype=scores.dtype)
            negative_rank_f = negative_rank.to(dtype=scores.dtype)
            if rank_weight_mode == 'ndcg_gap':
                top_k_tensor = torch.tensor(
                    float(top_k),
                    device=scores.device,
                    dtype=scores.dtype,
                )
                positive_discount = torch.where(
                    positive_rank_f <= top_k_tensor,
                    1.0 / torch.log2(positive_rank_f + 1.0),
                    torch.zeros_like(positive_rank_f),
                )
                negative_discount = torch.where(
                    negative_rank_f <= top_k_tensor,
                    1.0 / torch.log2(negative_rank_f + 1.0),
                    torch.zeros_like(negative_rank_f),
                )
                boost = (negative_discount - positive_discount).clamp_min(0.0)
            elif rank_weight_mode == 'top_negative':
                boost = (
                    (float(top_k) + 1.0 - negative_rank_f).clamp_min(0.0)
                    / float(top_k)
                )
            else:
                raise ValueError(
                    f'unknown row-pairwise rank weight mode: {rank_weight_mode}',
                )
            mask = mask * (1.0 + float(rank_weight_alpha) * boost)
    return (losses * mask).sum() / denominator


def old_only_pairwise_preference_loss(
    scores: torch.Tensor,
    positive_index: torch.Tensor,
    negative_index: torch.Tensor,
    pair_mask: torch.Tensor,
    old_only_flags: torch.Tensor,
    *,
    margin: float,
    old_only_multiplier: float,
) -> torch.Tensor:
    scores = scores.float()
    width = scores.size(-1)
    positive_index = positive_index.to(device=scores.device, dtype=torch.long)
    negative_index = negative_index.to(device=scores.device, dtype=torch.long)
    pair_mask = pair_mask.to(device=scores.device, dtype=scores.dtype)
    old_only = old_only_flags.to(device=scores.device, dtype=scores.dtype)
    row_weight = old_only * max(0.0, float(old_only_multiplier))
    weights = pair_mask * row_weight.unsqueeze(-1)
    if not bool((weights > 0.0).any()):
        return scores.sum() * 0.0
    positive_index = positive_index.clamp(0, width - 1)
    negative_index = negative_index.clamp(0, width - 1)
    positive_scores = scores.gather(dim=-1, index=positive_index)
    negative_scores = scores.gather(dim=-1, index=negative_index)
    losses = F.softplus(negative_scores - positive_scores + float(margin))
    return (losses * weights).sum() / weights.sum().clamp_min(1.0)


def bm25_noharm_pairwise_loss(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    bm25_scores: torch.Tensor,
    *,
    min_positive_bm25: float,
    margin: float,
    top_negatives: int,
) -> torch.Tensor:
    """Keep BM25-high qrel positives above hard non-relevant candidates."""
    scores = scores.float()
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    bm25_norm = row_minmax(bm25_scores)
    protected = relevant & (bm25_norm >= float(min_positive_bm25))
    negative = ~relevant
    valid = protected.any(dim=-1) & negative.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_protected = protected[valid]
    valid_negative = negative[valid]
    protected_scores = valid_scores.masked_fill(~valid_protected, -1.0e9)
    negative_scores = valid_scores.masked_fill(~valid_negative, -1.0e9)
    protected_anchor = torch.logsumexp(protected_scores, dim=-1)
    k = min(max(1, int(top_negatives)), valid_scores.size(-1))
    hard_negative_scores = negative_scores.topk(k=k, dim=-1).values
    return F.softplus(
        hard_negative_scores + float(margin) - protected_anchor.unsqueeze(-1),
    ).mean()


def final_bm25_sae_scores(
    sae_scores: torch.Tensor,
    bm25_scores: torch.Tensor,
    *,
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    normalize_sae: bool = False,
    bm25_mode: str = 'additive',
) -> torch.Tensor:
    sae_scores = sae_scores.float()
    bm25_scores = bm25_scores.float()
    sae = row_minmax(sae_scores) if normalize_sae else sae_scores
    sae_gate = row_minmax(sae_scores)
    bm25 = row_minmax(bm25_scores)
    if bm25_mode == 'additive':
        bm25_part = bm25
    elif bm25_mode == 'residual':
        # BM25 should fill lexical gaps, not overwrite confident SAE ranking.
        # This keeps high-SAE candidates stable while still allowing BM25-only
        # candidates to enter when SAE has weak evidence.
        bm25_part = bm25 * (1.0 - sae_gate).clamp_min(0.0)
    elif bm25_mode == 'excess':
        # Only reward the part of BM25 evidence that exceeds SAE confidence.
        bm25_part = (bm25 - sae_gate).clamp_min(0.0)
    else:
        raise ValueError(f'unsupported BM25 fusion mode: {bm25_mode}')
    return F.softplus(sae_scale.float()) * sae + F.softplus(bm25_scale.float()) * bm25_part


def resolve_amp_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if name == 'none':
        return None
    if device.type != 'cuda':
        print(
            f'AMP disabled because device is {device.type}, not cuda',
            flush=True,
        )
        return None
    if name == 'bf16':
        return torch.bfloat16
    if name == 'fp16':
        return torch.float16
    raise ValueError(f'unknown amp dtype: {name}')


def configure_matmul_precision(value: str, device: torch.device) -> None:
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision(value)
    if device.type == 'cuda':
        allow_tf32 = value in {'high', 'medium'}
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32


def make_adamw(
    parameters: Iterable[Any],
    *,
    lr: float,
    weight_decay: float,
    fused_policy: str,
    device: torch.device,
) -> torch.optim.Optimizer:
    if fused_policy == 'off':
        return torch.optim.AdamW(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
        )
    use_fused = device.type == 'cuda'
    if fused_policy == 'on' and not use_fused:
        raise ValueError('fused AdamW requires CUDA')
    if use_fused:
        try:
            return torch.optim.AdamW(
                parameters,
                lr=lr,
                weight_decay=weight_decay,
                fused=True,
            )
        except TypeError:
            if fused_policy == 'on':
                raise
        except RuntimeError:
            if fused_policy == 'on':
                raise
    return torch.optim.AdamW(
        parameters,
        lr=lr,
        weight_decay=weight_decay,
    )


def maybe_compile_module(
    module: torch.nn.Module,
    *,
    compile_policy: str,
    compile_mode: str,
    device: torch.device,
) -> torch.nn.Module:
    if compile_policy == 'off':
        return module
    if device.type != 'cuda':
        print(
            f'torch.compile disabled because device is {device.type}, not cuda',
            flush=True,
        )
        return module
    if not hasattr(torch, 'compile'):
        raise RuntimeError('torch.compile is unavailable in this PyTorch build')
    mode_arg = None if compile_mode == 'default' else compile_mode
    return torch.compile(
        module,
        mode=mode_arg,
        fullgraph=False,
        dynamic=False,
    )


def transform_latent_values(
    values: torch.Tensor,
    *,
    transform: str,
) -> torch.Tensor:
    values = values.float().clamp_min(0.0)
    if transform == 'raw':
        return values
    if transform == 'sqrt':
        eps = 1.0e-6
        return values.clamp_min(eps).sqrt() - eps**0.5
    if transform == 'log1p':
        return torch.log1p(values)
    if transform == 'binary':
        return (values > 0.0).to(values.dtype)
    raise ValueError(f'unsupported latent transform: {transform}')


def load_latent_idf(
    path: Path | None,
    *,
    n_features: int,
    device: torch.device,
) -> torch.Tensor | None:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f'missing latent idf vector: {path}')
    suffix = path.suffix.lower()
    if suffix in {'.pt', '.pth'}:
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(payload, dict):
            for key in ('idf', 'latent_idf', 'values'):
                if key in payload:
                    payload = payload[key]
                    break
        tensor = torch.as_tensor(payload, dtype=torch.float32)
    elif suffix == '.npy':
        import numpy as np

        tensor = torch.as_tensor(np.load(path), dtype=torch.float32)
    else:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(payload, dict):
            values = [0.0] * n_features
            for key, value in payload.items():
                atom = int(key)
                if 0 <= atom < n_features:
                    values[atom] = float(value)
            tensor = torch.tensor(values, dtype=torch.float32)
        else:
            tensor = torch.tensor(payload, dtype=torch.float32)
    if int(tensor.numel()) != int(n_features):
        raise ValueError(
            f'latent idf vector length {int(tensor.numel())} '
            f'does not match n_features={int(n_features)}',
        )
    return tensor.to(device)


def batch_local_idf(doc_tf: torch.Tensor) -> torch.Tensor:
    flat_docs = doc_tf.reshape(-1, doc_tf.size(-1))
    doc_count = max(1, int(flat_docs.size(0)))
    df = (flat_docs > 0.0).float().sum(dim=0).detach()
    return torch.log1p((doc_count - df + 0.5) / (df + 0.5).clamp_min(1.0e-8))


def update_latent_idf_ema(
    *,
    doc_z: torch.Tensor,
    df_ema: torch.Tensor | None,
    doc_count_ema: torch.Tensor | None,
    decay: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0.0 <= float(decay) < 1.0:
        raise ValueError('--latent-bm25-idf-ema-decay must be in [0, 1)')
    flat_docs = doc_z.detach().float().reshape(-1, doc_z.size(-1))
    batch_df = (flat_docs > 0.0).float().sum(dim=0)
    batch_doc_count = torch.tensor(
        float(max(1, flat_docs.size(0))),
        dtype=batch_df.dtype,
        device=batch_df.device,
    )
    if df_ema is None or doc_count_ema is None:
        next_df = batch_df
        next_doc_count = batch_doc_count
    else:
        next_df = float(decay) * df_ema + (1.0 - float(decay)) * batch_df
        next_doc_count = (
            float(decay) * doc_count_ema
            + (1.0 - float(decay)) * batch_doc_count
        )
    idf = torch.log1p(
        (next_doc_count - next_df + 0.5)
        / (next_df + 0.5).clamp_min(1.0e-8),
    )
    return next_df.detach(), next_doc_count.detach(), idf.detach()


def training_latent_idf(
    *,
    args: argparse.Namespace,
    static_idf: torch.Tensor | None,
    ema_idf: torch.Tensor | None,
) -> torch.Tensor | None:
    source = str(args.latent_bm25_idf_source)
    if source == 'auto':
        return static_idf
    if source == 'batch_local':
        return None
    if source == 'static':
        if static_idf is None:
            raise ValueError('--latent-bm25-idf-source static requires --latent-bm25-idf-path')
        return static_idf
    if source == 'ema':
        return ema_idf
    raise ValueError(f'unsupported latent BM25 IDF source: {source}')


def write_latent_idf_snapshot(
    *,
    output_dir: Path,
    step: int,
    df: torch.Tensor,
    idf: torch.Tensor,
    doc_count: torch.Tensor,
    high_df_threshold: float,
) -> dict[str, Any]:
    snapshot_dir = output_dir / 'df_idf_snapshots'
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    df_cpu = df.detach().cpu().float()
    idf_cpu = idf.detach().cpu().float()
    doc_count_f = float(doc_count.detach().cpu())
    df_ratio = df_cpu / max(1.0, doc_count_f)
    head_values, head_indices = torch.topk(
        df_ratio,
        k=min(128, int(df_ratio.numel())),
        largest=True,
    )
    crossing = torch.nonzero(
        df_ratio >= float(high_df_threshold),
        as_tuple=False,
    ).flatten()
    payload = {
        'df': df_cpu,
        'doc_count': doc_count_f,
        'high_df_threshold': float(high_df_threshold),
        'idf': idf_cpu,
        'step': int(step),
    }
    tensor_path = snapshot_dir / f'step{int(step):06d}_train_ema.pt'
    torch.save(payload, tensor_path)
    meta = {
        'atoms_crossing_df_threshold': [int(value) for value in crossing.tolist()],
        'df_snapshot_path': str(tensor_path),
        'doc_count': doc_count_f,
        'doc_length_snapshot_path': None,
        'head_atom_list': [
            {'atom': int(atom), 'df_ratio': float(value)}
            for atom, value in zip(head_indices.tolist(), head_values.tolist())
        ],
        'idf_snapshot_path': str(tensor_path),
        'step': int(step),
    }
    write_json(snapshot_dir / f'step{int(step):06d}_train_ema.json', meta)
    return meta


def latent_bm25_scores(
    *,
    query_z: torch.Tensor,
    doc_z: torch.Tensor,
    idf: torch.Tensor | None,
    k1: float,
    b: float,
    idf_gamma: float,
    tf_transform: str,
    query_transform: str,
    length_mode: str,
) -> torch.Tensor:
    if k1 <= 0.0:
        raise ValueError('--latent-bm25-k1 must be positive')
    if not 0.0 <= b <= 1.0:
        raise ValueError('--latent-bm25-b must be in [0, 1]')
    if idf_gamma < 0.0:
        raise ValueError('--latent-bm25-idf-gamma must be non-negative')
    doc_tf = transform_latent_values(doc_z.float(), transform=tf_transform)
    query_impact = transform_latent_values(query_z.float(), transform=query_transform)
    active_idf = idf.to(query_impact.device).float() if idf is not None else batch_local_idf(doc_tf)
    if idf_gamma != 1.0:
        active_idf = active_idf.clamp_min(0.0).pow(float(idf_gamma))
    if length_mode == 'sum':
        doc_length = doc_tf.sum(dim=-1)
    elif length_mode == 'l0':
        doc_length = (doc_tf > 0.0).float().sum(dim=-1)
    else:
        raise ValueError(f'unsupported latent BM25 length mode: {length_mode}')
    avgdl = doc_length.mean().detach().clamp_min(1.0e-8)
    norm = float(k1) * (1.0 - float(b) + float(b) * doc_length / avgdl)
    saturated = (doc_tf * (float(k1) + 1.0)) / (doc_tf + norm.unsqueeze(-1)).clamp_min(1.0e-8)
    weighted_query = query_impact * active_idf.view(1, -1)
    return torch.sum(saturated * weighted_query.unsqueeze(1), dim=-1)


def sparse_dot_idf_scores(
    *,
    query_z: torch.Tensor,
    doc_z: torch.Tensor,
    idf: torch.Tensor | None,
    mode: str,
    gamma: float,
    fallback_scores: torch.Tensor,
    query_active_k: int,
) -> torch.Tensor:
    if mode == 'none' or float(gamma) == 0.0:
        return fallback_scores.float()
    if float(gamma) < 0.0:
        raise ValueError('--sparse-dot-idf-gamma must be non-negative')
    query = query_z.float()
    docs = doc_z.float()
    feature_count = query.size(-1)
    active_k = min(max(1, int(query_active_k)), int(feature_count))
    query_abs_values, query_indices = torch.topk(
        query.abs(),
        k=active_k,
        dim=-1,
        largest=True,
        sorted=False,
    )
    query_values = torch.gather(query, dim=-1, index=query_indices)
    query_values = torch.where(query_abs_values > 0.0, query_values, query_values * 0.0)
    doc_values = torch.gather(
        docs,
        dim=-1,
        index=query_indices.unsqueeze(1).expand(-1, docs.size(1), -1),
    )
    active_idf = idf.detach().to(query.device).float() if idf is not None else batch_local_idf(docs)
    active_idf = active_idf.clamp_min(0.0)
    if mode not in {'query', 'symmetric'}:
        raise ValueError(f'unsupported sparse_dot idf mode: {mode}')
    idf_values = torch.gather(
        active_idf.pow(float(gamma)).view(1, -1).expand(query.size(0), -1),
        dim=-1,
        index=query_indices,
    )
    query_weighted = query_values * idf_values
    doc_weighted = doc_values
    return 20.0 * torch.sum(query_weighted.unsqueeze(1) * doc_weighted, dim=-1)


def semantic_scores(
    out: Any,
    *,
    args: argparse.Namespace,
    latent_idf: torch.Tensor | None,
) -> torch.Tensor:
    sparse_scores = sparse_dot_idf_scores(
        query_z=out.query.z,
        doc_z=out.docs.z,
        idf=latent_idf,
        mode=str(getattr(args, 'sparse_dot_idf_mode', 'none')),
        gamma=float(getattr(args, 'sparse_dot_idf_gamma', 0.0)),
        fallback_scores=out.scores,
        query_active_k=query_feature_k(args),
    )
    if args.sae_score_mode == 'sparse_dot':
        return sparse_scores
    if args.sae_score_mode in {'latent_bm25', 'm310_latent_plus_sparse_dot'}:
        latent_scores = latent_bm25_scores(
            query_z=out.query.z,
            doc_z=out.docs.z,
            idf=latent_idf,
            k1=float(args.latent_bm25_k1),
            b=float(args.latent_bm25_b),
            idf_gamma=float(args.latent_bm25_idf_gamma),
            tf_transform=str(args.latent_bm25_tf_transform),
            query_transform=str(args.latent_bm25_query_transform),
            length_mode=str(args.latent_bm25_length_mode),
        )
        if args.sae_score_mode == 'latent_bm25':
            return latent_scores
        return (
            float(args.m310_latent_score_weight) * row_minmax(latent_scores)
            + float(args.m310_sparse_dot_weight) * row_minmax(sparse_scores)
        )
    raise ValueError(f'unsupported SAE score mode: {args.sae_score_mode}')


def high_df_regularization_loss(
    doc_z: torch.Tensor,
    *,
    threshold: float,
) -> torch.Tensor:
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError('--high-df-regularization-threshold must be in [0, 1]')
    flat_docs = doc_z.float().reshape(-1, doc_z.size(-1))
    soft_presence = torch.tanh(flat_docs.clamp_min(0.0))
    soft_df_ratio = soft_presence.mean(dim=0)
    excess = F.relu(soft_df_ratio - float(threshold))
    return torch.mean(excess.square())


def query_feature_k(args: argparse.Namespace) -> int:
    return int(args.query_feature_k or args.feature_k)


def doc_feature_k(args: argparse.Namespace) -> int:
    return int(args.doc_feature_k or args.feature_k)


def scheduled_feature_k(
    args: argparse.Namespace,
    *,
    step: int,
) -> tuple[int, int]:
    if args.active_k_schedule == 'none':
        return query_feature_k(args), doc_feature_k(args)
    if args.active_k_schedule != 'linear':
        raise ValueError(f'unsupported active-k schedule: {args.active_k_schedule}')
    start_q = int(args.schedule_query_feature_k_start or query_feature_k(args))
    start_d = int(args.schedule_doc_feature_k_start or doc_feature_k(args))
    end_q = int(args.schedule_query_feature_k_end or query_feature_k(args))
    end_d = int(args.schedule_doc_feature_k_end or doc_feature_k(args))
    warmup = float(args.active_k_warmup_frac)
    anneal_end = float(args.active_k_anneal_end_frac)
    if not 0.0 <= warmup <= anneal_end <= 1.0:
        raise ValueError(
            '--active-k-warmup-frac must be <= --active-k-anneal-end-frac '
            'and both must be in [0, 1]',
        )
    progress = step / max(1, int(args.steps))
    if progress <= warmup:
        return start_q, start_d
    if progress >= anneal_end or anneal_end <= warmup:
        return end_q, end_d
    mix = (progress - warmup) / max(1.0e-8, anneal_end - warmup)
    q_k = round(start_q + (end_q - start_q) * mix)
    d_k = round(start_d + (end_d - start_d) * mix)
    return int(q_k), int(d_k)


def teacher_query_feature_k(args: argparse.Namespace) -> int:
    fallback = int(args.teacher_feature_k or query_feature_k(args))
    return int(args.teacher_query_feature_k or fallback)


def teacher_doc_feature_k(args: argparse.Namespace) -> int:
    fallback = int(args.teacher_feature_k or doc_feature_k(args))
    return int(args.teacher_doc_feature_k or fallback)


def make_adaptive_sae(
    *,
    args: argparse.Namespace,
    fixed_k: int,
) -> AdaptiveTopKSAE:
    return AdaptiveTopKSAE(
        d_model=1024,
        n_features=args.n_features,
        fixed_k=fixed_k,
        dynamic_k=False,
        k_max=max(fixed_k + 1, args.n_features),
    )


def load_retriever_state(
    retriever: DifferentiableSparseRetriever,
    payload: dict[str, Any],
    *,
    has_separate_doc_sae: bool,
) -> None:
    model_state = payload['model']
    checkpoint_has_doc_sae = any(
        str(key).startswith('doc_sae.')
        for key in model_state
    )
    if has_separate_doc_sae and not checkpoint_has_doc_sae:
        adapted_state = dict(model_state)
        for key, value in model_state.items():
            if str(key).startswith('query_sae.'):
                adapted_state[f'doc_sae.{str(key)[len("query_sae."):]}'] = value
        missing, unexpected = retriever.load_state_dict(
            adapted_state,
            strict=False,
        )
        if unexpected:
            raise ValueError(
                f'Unexpected checkpoint keys: {sorted(unexpected)[:5]}',
            )
        if missing:
            raise ValueError(
                f'Checkpoint did not populate retriever keys: {sorted(missing)[:5]}',
        )
        return
    retriever.load_state_dict(model_state)


def build_retriever_with_feature_k(
    *,
    args: argparse.Namespace,
    device: torch.device,
    q_k: int,
    d_k: int,
    checkpoint: Path | None,
) -> DifferentiableSparseRetriever:
    if q_k <= 0 or d_k <= 0:
        raise ValueError('query/doc feature k must be positive')
    sae = make_adaptive_sae(args=args, fixed_k=q_k)
    doc_sae = make_adaptive_sae(args=args, fixed_k=d_k) if d_k != q_k else None
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        doc_sae=doc_sae,
        retrieval_k=args.retrieval_k,
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    )
    if checkpoint is not None:
        payload = torch.load(
            checkpoint,
            map_location='cpu',
            weights_only=False,
        )
        load_retriever_state(
            retriever,
            payload,
            has_separate_doc_sae=doc_sae is not None,
        )
    retriever.to(device)
    return retriever


def build_retriever(
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> DifferentiableSparseRetriever:
    return build_retriever_with_feature_k(
        args=args,
        device=device,
        q_k=query_feature_k(args),
        d_k=doc_feature_k(args),
        checkpoint=args.init_checkpoint,
    )


def build_teacher_retriever(
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> DifferentiableSparseRetriever | None:
    if args.teacher_checkpoint is None:
        return None
    teacher = build_retriever_with_feature_k(
        args=args,
        device=device,
        q_k=teacher_query_feature_k(args),
        d_k=teacher_doc_feature_k(args),
        checkpoint=args.teacher_checkpoint,
    )
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher


def retriever_supports_active_k_override(
    retriever: DifferentiableSparseRetriever,
) -> bool:
    target = getattr(retriever, '_orig_mod', retriever)
    cached = getattr(target, '_ii42_supports_active_k_override', None)
    if cached is not None:
        return bool(cached)
    params = inspect.signature(target.forward).parameters
    supported = (
        'query_active_k_override' in params
        and 'doc_active_k_override' in params
    )
    setattr(target, '_ii42_supports_active_k_override', supported)
    return supported


def call_retriever(
    retriever: DifferentiableSparseRetriever,
    *,
    query_emb: torch.Tensor,
    doc_embs: torch.Tensor,
    feature_mode: str,
    retrieval_mode: str,
    tau_features: torch.Tensor | float = 1.0,
    tau_docs: torch.Tensor | float = 1.0,
    query_active_k_override: int | None = None,
    doc_active_k_override: int | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        'query_emb': query_emb,
        'doc_embs': doc_embs,
        'feature_mode': feature_mode,
        'retrieval_mode': retrieval_mode,
        'tau_features': tau_features,
        'tau_docs': tau_docs,
    }
    if retriever_supports_active_k_override(retriever):
        kwargs['query_active_k_override'] = query_active_k_override
        kwargs['doc_active_k_override'] = doc_active_k_override
    return retriever(**kwargs)


def evaluate_model(
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    rows: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    normalize_sae: bool,
    bm25_mode: str,
    args: argparse.Namespace,
    latent_idf: torch.Tensor | None,
    query_active_k_override: int | None = None,
    doc_active_k_override: int | None = None,
) -> dict[str, dict[str, float]]:
    retriever.eval()
    sae_chunks: list[torch.Tensor] = []
    final_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), batch_size):
            batch_rows = rows[start: start + batch_size]
            out = call_retriever(
                retriever,
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
                query_active_k_override=query_active_k_override,
                doc_active_k_override=doc_active_k_override,
            )
            bm25 = bank.bm25_scores[batch_rows].to(device)
            sae_scores = semantic_scores(
                out,
                args=args,
                latent_idf=latent_idf,
            )
            final = final_bm25_sae_scores(
                sae_scores,
                bm25,
                sae_scale=sae_scale,
                bm25_scale=bm25_scale,
                normalize_sae=normalize_sae,
                bm25_mode=bm25_mode,
            )
            sae_chunks.append(sae_scores.detach().cpu())
            final_chunks.append(final.detach().cpu())
    retriever.train()
    labels = bank.labels[rows]
    return {
        'bm25_sae_model': rank_metrics(torch.cat(final_chunks, dim=0), labels),
        'sae_model': rank_metrics(torch.cat(sae_chunks, dim=0), labels),
    }


def evaluate_all_groups(
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    *,
    batch_size: int,
    device: torch.device,
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    normalize_sae: bool,
    bm25_mode: str,
    args: argparse.Namespace,
    latent_idf: torch.Tensor | None,
    query_active_k_override: int | None = None,
    doc_active_k_override: int | None = None,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for group, rows in group_indices(bank).items():
        output[group] = {
            **evaluate_model(
                retriever,
                bank,
                rows,
                batch_size=batch_size,
                device=device,
                sae_scale=sae_scale,
                bm25_scale=bm25_scale,
                normalize_sae=normalize_sae,
                bm25_mode=bm25_mode,
                args=args,
                latent_idf=latent_idf,
                query_active_k_override=query_active_k_override,
                doc_active_k_override=doc_active_k_override,
            ),
            **evaluate_baselines(bank, rows),
            'rows': int(rows.numel()),
        }
    return output


def sample_positions(
    rows: torch.Tensor,
    *,
    batch_size: int,
    bank: CandidateBank,
    weighted: bool,
) -> torch.Tensor:
    if not weighted:
        return rows[torch.randint(0, rows.numel(), (batch_size,))]
    weights = bank.row_weights[rows].float().clamp_min(0.0)
    if float(weights.sum()) <= 0.0:
        return rows[torch.randint(0, rows.numel(), (batch_size,))]
    offsets = torch.multinomial(
        weights,
        num_samples=batch_size,
        replacement=True,
    )
    return rows[offsets]


def selection_metric(
    groups: dict[str, Any],
    *,
    score_family: str,
    hit_k: int,
    hit_weight: float,
    mrr_weight: float,
    scale_drift: float = 0.0,
    scale_drift_weight: float = 0.0,
) -> float:
    if score_family == 'final':
        metric_key = 'bm25_sae_model'
    elif score_family == 'semantic':
        metric_key = 'sae_model'
    else:
        raise ValueError(f'unsupported selection score family: {score_family}')
    metrics = groups['all'][metric_key]
    hit_key = f'hit@{hit_k}'
    mrr_key = f'mrr@{hit_k}'
    if hit_key not in metrics:
        raise KeyError(f'missing selection metric: {hit_key}')
    if mrr_key not in metrics:
        raise KeyError(f'missing selection metric: {mrr_key}')
    return (
        float(hit_weight) * float(metrics[hit_key])
        + float(mrr_weight) * float(metrics[mrr_key])
        - float(scale_drift_weight) * float(scale_drift)
    )


def flatten_numeric_metrics(
    payload: dict[str, Any],
    *,
    prefix: str = '',
) -> dict[str, float]:
    output: dict[str, float] = {}
    for key, value in payload.items():
        name = f'{prefix}/{key}' if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            output[name] = float(value)
        elif isinstance(value, dict):
            output.update(flatten_numeric_metrics(value, prefix=name))
    return output


def read_init_protocol(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    payload = torch.load(path, map_location='cpu', weights_only=False)
    config = payload.get('config') if isinstance(payload, dict) else {}
    q1_protocol = payload.get('q1_protocol') if isinstance(payload, dict) else {}
    manifest = payload.get('manifest') if isinstance(payload, dict) else {}
    protocol = (
        q1_protocol
        if isinstance(q1_protocol, dict)
        else manifest
        if isinstance(manifest, dict)
        else {}
    )
    config = config if isinstance(config, dict) else {}
    pretrain_samples = None
    pretrain_steps = None
    if isinstance(payload, dict):
        pretrain_samples = protocol.get('pretrain_samples') or payload.get(
            'total_examples',
        )
        pretrain_steps = protocol.get('pretrain_steps') or payload.get(
            'global_step',
        )
    return {
        'checkpoint_id': (
            protocol.get('checkpoint_id')
            or config.get('checkpoint_id')
            or config.get('run_name')
        ),
        'lineage': protocol.get('lineage') or config.get('lineage'),
        'pretrain_samples': pretrain_samples,
        'pretrain_steps': pretrain_steps,
        'stage': protocol.get('stage') or config.get('stage'),
        'stage_a_objective': (
            protocol.get('stage_a_objective')
            or config.get('stage_a_objective')
        ),
    }


def stage_b_loss_recipe(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'loss_complement': float(args.loss_complement),
        'loss_final_bm25_noharm': float(args.loss_final_bm25_noharm),
        'loss_final_graded_pairwise': float(args.loss_final_graded_pairwise),
        'loss_final_hard_pairwise': float(args.loss_final_hard_pairwise),
        'loss_k_budget': float(args.loss_k_budget),
        'loss_multi_ce': float(args.loss_multi_ce),
        'loss_old_only_pairwise': float(args.loss_old_only_pairwise),
        'loss_recall': float(args.loss_recall),
        'loss_reconstruction': float(args.loss_reconstruction),
        'loss_row_pairwise_preference': float(args.loss_row_pairwise_preference),
        'loss_sae_bm25_noharm': float(args.loss_sae_bm25_noharm),
        'loss_sae_graded_pairwise': float(args.loss_sae_graded_pairwise),
        'loss_sae_hard_pairwise': float(args.loss_sae_hard_pairwise),
        'loss_single_ce': float(args.loss_single_ce),
        'loss_teacher_kl': float(args.loss_teacher_kl),
        'loss_teacher_positive_ce': float(args.loss_teacher_positive_ce),
        'loss_teacher_rank_pairwise': float(args.loss_teacher_rank_pairwise),
        'old_only_aux_batch_size': int(args.old_only_aux_batch_size),
        'old_only_aux_candidate_k': int(
            args.old_only_aux_candidate_k or args.candidate_k,
        ),
        'old_only_aux_every': int(args.old_only_aux_every),
        'old_only_aux_root': (
            str(args.old_only_aux_root)
            if args.old_only_aux_root is not None
            else None
        ),
        'old_only_pairwise_margin': float(args.old_only_pairwise_margin),
        'old_only_pairwise_multiplier': float(args.old_only_pairwise_multiplier),
        'primary_loss_score': str(args.primary_loss_score),
        'row_pairwise_rank_weight_alpha': float(
            args.row_pairwise_rank_weight_alpha,
        ),
        'row_pairwise_rank_weight_mode': str(args.row_pairwise_rank_weight_mode),
        'row_pairwise_rank_weight_top_k': int(
            args.row_pairwise_rank_weight_top_k,
        ),
    }


def stage_b_scorer_profile(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'bm25_mode': str(args.fusion_bm25_mode),
        'freeze_fusion_scales': bool(args.freeze_fusion_scales),
        'initial_bm25_scale': float(args.initial_bm25_scale),
        'initial_sae_scale': float(args.initial_sae_scale),
        'latent_bm25_b': float(args.latent_bm25_b),
        'latent_bm25_idf_gamma': float(args.latent_bm25_idf_gamma),
        'latent_bm25_k1': float(args.latent_bm25_k1),
        'latent_bm25_length_mode': str(args.latent_bm25_length_mode),
        'latent_bm25_query_transform': str(args.latent_bm25_query_transform),
        'latent_bm25_tf_transform': str(args.latent_bm25_tf_transform),
        'm310_latent_score_weight': float(args.m310_latent_score_weight),
        'm310_sparse_dot_weight': float(args.m310_sparse_dot_weight),
        'normalize_sae': bool(args.fusion_normalize_sae),
        'sae_score_mode': str(args.sae_score_mode),
        'sparse_dot_idf_gamma': float(args.sparse_dot_idf_gamma),
        'sparse_dot_idf_mode': str(args.sparse_dot_idf_mode),
    }


def stage_b_active_k_profile(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'active_k_anneal_end_frac': float(args.active_k_anneal_end_frac),
        'active_k_schedule': str(args.active_k_schedule),
        'active_k_warmup_frac': float(args.active_k_warmup_frac),
        'doc_feature_k': int(doc_feature_k(args)),
        'query_feature_k': int(query_feature_k(args)),
        'schedule_doc_feature_k_end': int(
            args.schedule_doc_feature_k_end or doc_feature_k(args),
        ),
        'schedule_doc_feature_k_start': int(
            args.schedule_doc_feature_k_start or doc_feature_k(args),
        ),
        'schedule_query_feature_k_end': int(
            args.schedule_query_feature_k_end or query_feature_k(args),
        ),
        'schedule_query_feature_k_start': int(
            args.schedule_query_feature_k_start or query_feature_k(args),
        ),
    }


def stage_b_selection_spec(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'hit_k': int(args.selection_hit_k),
        'hit_weight': float(args.selection_hit_weight),
        'mrr_weight': float(args.selection_mrr_weight),
        'scale_drift_weight': float(args.selection_scale_drift_weight),
        'score': str(args.selection_score),
    }


def stage_b_teacher_profile(args: argparse.Namespace) -> dict[str, Any]:
    if args.teacher_checkpoint is None:
        return {
            'source': 'dense_scores',
        }
    return {
        'checkpoint': str(args.teacher_checkpoint),
        'doc_feature_k': int(teacher_doc_feature_k(args)),
        'query_feature_k': int(teacher_query_feature_k(args)),
        'source': 'frozen_bm25sae_checkpoint',
    }


def stage_b_q1_protocol(
    *,
    args: argparse.Namespace,
    train: CandidateBank,
    init_protocol: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_id = str(args.checkpoint_id or args.run_name)
    positives_per_row = (
        float((train.labels > 0.0).float().sum(dim=1).mean().item())
        if train.kept_rows > 0
        else 0.0
    )
    seen_query_doc_pairs = (
        int(args.steps) * int(args.batch_size) * int(args.candidate_k)
    )
    seen_positives = int(round(int(args.steps) * int(args.batch_size) * positives_per_row))
    return {
        'candidate_k': int(args.candidate_k),
        'checkpoint_id': checkpoint_id,
        'directly_comparable_to_simple_c6': int(args.steps) >= 9000,
        'effective_stage_b_steps': int(args.steps),
        'effective_supervised_rows': int(train.kept_rows),
        'eval_root': str(args.eval_root),
        'experiment_stage': str(args.experiment_stage),
        'init_checkpoint': (
            str(args.init_checkpoint)
            if args.init_checkpoint is not None
            else None
        ),
        'init_checkpoint_id': init_protocol.get('checkpoint_id'),
        'init_lineage': init_protocol.get('lineage'),
        'lineage': str(args.lineage),
        'active_k_profile': stage_b_active_k_profile(args),
        'loss_recipe': stage_b_loss_recipe(args),
        'pretrain_samples': init_protocol.get('pretrain_samples'),
        'pretrain_steps': init_protocol.get('pretrain_steps'),
        'scorer_profile': stage_b_scorer_profile(args),
        'selection_metric': stage_b_selection_spec(args),
        'stage': str(args.experiment_stage),
        'stage_a_objective': init_protocol.get('stage_a_objective'),
        'stage_b_rows': str(args.stage_b_rows_label or args.train_root),
        'stage_b_steps': int(args.steps),
        'teacher_profile': stage_b_teacher_profile(args),
        'total_optimizer_updates': int(args.steps),
        'total_seen_positives': seen_positives,
        'total_seen_query_doc_pairs': seen_query_doc_pairs,
        'train_root': str(args.train_root),
        'weighted_row_sampling': bool(args.weighted_row_sampling),
    }


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    retriever: DifferentiableSparseRetriever,
    event: dict[str, Any],
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    train: CandidateBank,
    eval_bank: CandidateBank,
    q1_protocol: dict[str, Any],
) -> dict[str, Any]:
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            'checkpoint_id': str(args.checkpoint_id or args.run_name),
            'd_model': 1024,
            'experiment_stage': str(args.experiment_stage),
            'fusion_bm25_mode': str(args.fusion_bm25_mode),
            'fusion_normalize_sae': bool(args.fusion_normalize_sae),
            'lineage': str(args.lineage),
            'model_family': 'bm25sae',
            'sae_score_mode': str(args.sae_score_mode),
            'score_fusion_bm25_weight': float(F.softplus(bm25_scale).detach().cpu()),
            'score_fusion_sae_weight': float(F.softplus(sae_scale).detach().cpu()),
            'stage': str(args.checkpoint_stage),
            'stage_b_rows_label': str(args.stage_b_rows_label),
        },
    )
    return {
        'best_event': event,
        'config': config,
        'eval_summary': summarize_bank(eval_bank),
        'model': retriever.state_dict(),
        'q1_protocol': q1_protocol,
        'train_summary': summarize_bank(train),
    }


def scale_init(value: float) -> torch.Tensor:
    raw = max(1.0e-6, float(value))
    return torch.tensor(math_log_expm1(raw), dtype=torch.float32)


def math_log_expm1(value: float) -> float:
    return torch.log(torch.expm1(torch.tensor(value))).item()


def parse_checkpoint_steps(raw: str) -> set[int]:
    steps: set[int] = set()
    if not raw:
        return steps
    for chunk in raw.split(','):
        value = chunk.strip()
        if not value:
            continue
        try:
            step = int(value)
        except ValueError as exc:
            raise ValueError(
                f'--save-checkpoint-steps must contain integers: {raw!r}',
            ) from exc
        if step <= 0:
            raise ValueError(
                f'--save-checkpoint-steps must be positive: {raw!r}',
            )
        steps.add(step)
    return steps


def scale_regularization(
    *,
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    target_sae: float,
    target_bm25: float,
) -> torch.Tensor:
    if target_sae <= 0.0 or target_bm25 <= 0.0:
        raise ValueError('target fusion scales must be positive')
    current_sae = F.softplus(sae_scale).clamp_min(1.0e-8)
    current_bm25 = F.softplus(bm25_scale).clamp_min(1.0e-8)
    target_sae_tensor = torch.tensor(
        float(target_sae),
        dtype=current_sae.dtype,
        device=current_sae.device,
    )
    target_bm25_tensor = torch.tensor(
        float(target_bm25),
        dtype=current_bm25.dtype,
        device=current_bm25.device,
    )
    sae_drift = torch.log(current_sae / target_sae_tensor)
    bm25_drift = torch.log(current_bm25 / target_bm25_tensor)
    return sae_drift.square() + bm25_drift.square()


def resolve_device(name: str) -> torch.device:
    requested = name.lower()
    if requested == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    if requested == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    if requested == 'mps' and not torch.backends.mps.is_available():
        return torch.device('cpu')
    return torch.device(name)


def main() -> int:
    args = parse_args()
    if not (
        str(args.run_name).startswith('bm25sae-')
        or str(args.run_name).startswith('ii42-')
    ):
        raise ValueError(
            'M130 mainline run names must start with bm25sae- or ii42-',
        )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.eval_batch_size < 0:
        raise ValueError('--eval-batch-size must be non-negative')
    if args.old_only_aux_batch_size < 0:
        raise ValueError('--old-only-aux-batch-size must be non-negative')
    if args.old_only_aux_every <= 0:
        raise ValueError('--old-only-aux-every must be positive')
    if args.old_only_aux_root is not None:
        if args.old_only_aux_batch_size <= 0:
            raise ValueError(
                '--old-only-aux-batch-size must be positive when '
                '--old-only-aux-root is set',
            )
        if not (args.old_only_aux_root / 'candidate_rows.jsonl').is_file():
            raise ValueError(
                f'missing --old-only-aux-root candidate rows: '
                f'{args.old_only_aux_root / "candidate_rows.jsonl"}',
            )
    if query_feature_k(args) <= 0 or doc_feature_k(args) <= 0:
        raise ValueError('query/doc feature k must be positive')
    if query_feature_k(args) > args.n_features or doc_feature_k(args) > args.n_features:
        raise ValueError('query/doc feature k cannot exceed --n-features')
    for label, value in (
        ('schedule-query-feature-k-start', args.schedule_query_feature_k_start),
        ('schedule-doc-feature-k-start', args.schedule_doc_feature_k_start),
        ('schedule-query-feature-k-end', args.schedule_query_feature_k_end),
        ('schedule-doc-feature-k-end', args.schedule_doc_feature_k_end),
    ):
        if int(value) < 0 or int(value) > args.n_features:
            raise ValueError(f'--{label} must be in [0, --n-features]')
    if args.teacher_checkpoint is not None:
        if not args.teacher_checkpoint.is_file():
            raise ValueError(f'missing --teacher-checkpoint: {args.teacher_checkpoint}')
        if teacher_query_feature_k(args) <= 0 or teacher_doc_feature_k(args) <= 0:
            raise ValueError('teacher query/doc feature k must be positive')
        if (
            teacher_query_feature_k(args) > args.n_features
            or teacher_doc_feature_k(args) > args.n_features
        ):
            raise ValueError('teacher query/doc feature k cannot exceed --n-features')
    device = resolve_device(args.device)
    configure_matmul_precision(str(args.matmul_precision), device)
    amp_dtype = resolve_amp_dtype(str(args.amp_dtype), device)
    amp_enabled = amp_dtype is not None
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=amp_dtype == torch.float16 and device.type == 'cuda',
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train = load_candidate_bank(
        args.train_root,
        name='train',
        candidate_k=args.candidate_k,
        max_rows=args.max_train_rows,
        seed=args.seed,
        materialize_doc_embeddings=not args.indexed_doc_bank,
    )
    eval_bank = load_candidate_bank(
        args.eval_root,
        name='eval',
        candidate_k=args.candidate_k,
        max_rows=args.max_eval_rows,
        seed=args.seed + 1,
        materialize_doc_embeddings=not args.indexed_doc_bank,
    )
    old_only_aux: CandidateBank | None = None
    old_only_aux_rows: torch.Tensor | None = None
    if args.old_only_aux_root is not None:
        old_only_aux = load_candidate_bank(
            args.old_only_aux_root,
            name='old_only_aux',
            candidate_k=int(args.old_only_aux_candidate_k or args.candidate_k),
            max_rows=args.old_only_aux_max_rows,
            seed=args.seed + 2,
            materialize_doc_embeddings=not args.indexed_doc_bank,
        )
        old_only_aux_rows = torch.nonzero(
            old_only_aux.old_only_positive_flags > 0.0,
            as_tuple=False,
        ).flatten()
        if int(old_only_aux_rows.numel()) <= 0:
            raise ValueError(
                f'old-only aux root has no old_only_positive_flag rows: '
                f'{args.old_only_aux_root}',
            )
        if int(old_only_aux.query_embeddings.shape[1]) != int(
            train.query_embeddings.shape[1],
        ):
            raise ValueError('old-only aux/train embedding dimensions differ')
        if int(args.old_only_aux_batch_size) > int(old_only_aux_rows.numel()):
            print(
                'old-only aux batch size exceeds flagged rows; sampling with '
                'replacement',
                flush=True,
            )
    init_protocol = read_init_protocol(args.init_checkpoint)
    q1_protocol = stage_b_q1_protocol(
        args=args,
        train=train,
        init_protocol=init_protocol,
    )
    retriever = build_retriever(args=args, device=device)
    teacher_retriever = build_teacher_retriever(args=args, device=device)
    if (
        args.active_k_schedule != 'none'
        and not retriever_supports_active_k_override(retriever)
    ):
        raise RuntimeError(
            '--active-k-schedule requires a diffsae retriever with active-k '
            'override support; the current diffsae forward signature does not '
            'accept query_active_k_override/doc_active_k_override.',
        )
    train_retriever = maybe_compile_module(
        retriever,
        compile_policy=str(args.torch_compile),
        compile_mode=str(args.torch_compile_mode),
        device=device,
    )
    latent_idf_static = load_latent_idf(
        args.latent_bm25_idf_path,
        n_features=args.n_features,
        device=device,
    )
    latent_df_ema: torch.Tensor | None = None
    latent_doc_count_ema: torch.Tensor | None = None
    latent_idf_ema: torch.Tensor | None = None
    sae_scale = torch.nn.Parameter(scale_init(args.initial_sae_scale).to(device))
    bm25_scale = torch.nn.Parameter(scale_init(args.initial_bm25_scale).to(device))
    retriever_params = list(retriever.parameters())
    optimizer_groups: list[dict[str, Any]] = [{'params': retriever_params}]
    if args.freeze_fusion_scales:
        sae_scale.requires_grad_(False)
        bm25_scale.requires_grad_(False)
    else:
        optimizer_groups.append(
            {'params': [sae_scale, bm25_scale], 'weight_decay': 0.0},
        )
    clip_parameters = [
        parameter
        for group in optimizer_groups
        for parameter in group['params']
        if parameter.requires_grad
    ]
    optimizer = make_adamw(
        optimizer_groups,
        lr=args.lr,
        weight_decay=1.0e-4,
        fused_policy=str(args.optimizer_fused),
        device=device,
    )

    train_rows = torch.arange(train.kept_rows, dtype=torch.long)
    eval_batch_size = args.eval_batch_size or args.batch_size
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    best_path = args.output_dir / f'{args.checkpoint_prefix}_best.pt'
    checkpoint_steps = parse_checkpoint_steps(args.save_checkpoint_steps)
    saved_step_checkpoints: dict[str, str] = {}
    events_path = args.output_dir / 'events.jsonl'
    tracking_run = make_aim_run(
        args=args,
        run_kind='m130_bm25sae_stage_b_train',
        hparams={
            **vars(args),
            'eval_summary': summarize_bank(eval_bank),
            'old_only_aux_summary': (
                summarize_bank(old_only_aux)
                if old_only_aux is not None
                else None
            ),
            'old_only_aux_flagged_rows': (
                int(old_only_aux_rows.numel())
                if old_only_aux_rows is not None
                else 0
            ),
            'q1_protocol': q1_protocol,
            'train_summary': summarize_bank(train),
        },
    )

    try:
        with events_path.open('w', encoding='utf-8') as event_handle:
            for step in range(1, args.steps + 1):
                positions = sample_positions(
                    train_rows,
                    batch_size=args.batch_size,
                    bank=train,
                    weighted=args.weighted_row_sampling,
                )
                current_query_k, current_doc_k = scheduled_feature_k(args, step=step)
                progress = step / max(1, args.steps)
                tau = 0.35 + (1.0 - 0.35) * (1.0 - progress)
                mode = 'soft' if step < args.st_after else 'straight_through'
                query = train.query_embeddings[positions].to(device)
                docs = train.doc_embeddings[positions].to(device)
                labels = train.labels[positions].to(device)
                graded_labels = train.graded_labels[positions].to(device)
                positive = train.positive_index[positions].to(device)
                dense_scores = train.dense_scores[positions].to(device)
                bm25_scores = train.bm25_scores[positions].to(device)
                tau_tensor = torch.tensor(tau, device=device, dtype=query.dtype)
                autocast_context = (
                    torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=amp_enabled,
                    )
                    if amp_enabled
                    else nullcontext()
                )
                with autocast_context:
                    out = call_retriever(
                        train_retriever,
                        query_emb=query,
                        doc_embs=docs,
                        feature_mode=mode,
                        retrieval_mode=mode,
                        tau_features=tau_tensor,
                        tau_docs=tau_tensor,
                        query_active_k_override=current_query_k,
                        doc_active_k_override=current_doc_k,
                    )

                snapshot_meta: dict[str, Any] | None = None
                if args.latent_bm25_idf_source == 'ema':
                    latent_df_ema, latent_doc_count_ema, latent_idf_ema = (
                        update_latent_idf_ema(
                            doc_z=out.docs.z,
                            df_ema=latent_df_ema,
                            doc_count_ema=latent_doc_count_ema,
                            decay=args.latent_bm25_idf_ema_decay,
                        )
                    )
                current_latent_idf = training_latent_idf(
                    args=args,
                    static_idf=latent_idf_static,
                    ema_idf=latent_idf_ema,
                )
                sae_scores = semantic_scores(
                    out,
                    args=args,
                    latent_idf=current_latent_idf,
                ).float()
                labels = labels.float()
                graded_labels = graded_labels.float()
                dense_scores = dense_scores.float()
                bm25_scores = bm25_scores.float()
                zero = sae_scores.sum() * 0.0
                final_scores = final_bm25_sae_scores(
                    sae_scores,
                    bm25_scores,
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=args.fusion_normalize_sae,
                    bm25_mode=args.fusion_bm25_mode,
                )
                if args.primary_loss_score == 'final':
                    primary_loss_scores = final_scores
                elif args.primary_loss_score == 'semantic':
                    primary_loss_scores = sae_scores
                else:
                    raise ValueError(
                        f'unsupported primary loss score: {args.primary_loss_score}',
                    )
                bm25_norm = row_minmax(bm25_scores)
                positive_bm25 = (
                    (bm25_norm * labels).amax(dim=-1).clamp(0.0, 1.0)
                )
                complement_weight = 1.0 - positive_bm25

                if args.loss_reconstruction != 0.0:
                    query_target = query.unsqueeze(0) if query.ndim == 1 else query
                    doc_recon = retriever.doc_sae.reconstruct(
                        out.docs.z.float().reshape(-1, out.docs.z.size(-1)),
                    ).reshape_as(docs.float())
                    query_recon = retriever.query_sae.reconstruct(out.query.z.float())
                    loss_reconstruction = (
                        reconstruction_loss(query_target.float(), query_recon)
                        + reconstruction_loss(docs.float(), doc_recon)
                    )
                else:
                    loss_reconstruction = zero
                if args.loss_recall != 0.0:
                    loss_recall = topk_recall_loss(out.retrieval_mask, labels)
                else:
                    loss_recall = zero
                if args.loss_single_ce != 0.0:
                    loss_single = score_cross_entropy_loss(
                        primary_loss_scores,
                        positive,
                        temperature=args.ce_temperature,
                    )
                else:
                    loss_single = zero
                if args.loss_multi_ce != 0.0:
                    loss_multi = multi_positive_cross_entropy_loss(
                        primary_loss_scores,
                        labels,
                        temperature=args.ce_temperature,
                    )
                else:
                    loss_multi = zero
                needs_teacher_scores = (
                    args.loss_teacher_kl != 0.0
                    or args.loss_teacher_rank_pairwise != 0.0
                    or args.loss_teacher_positive_ce != 0.0
                )
                if needs_teacher_scores:
                    if teacher_retriever is not None:
                        with torch.no_grad():
                            teacher_out = teacher_retriever(
                                query_emb=query,
                                doc_embs=docs,
                                feature_mode='hard',
                                retrieval_mode='hard',
                            )
                            teacher_sae_scores = semantic_scores(
                                teacher_out,
                                args=args,
                                latent_idf=current_latent_idf,
                            ).float()
                            teacher_scores = final_bm25_sae_scores(
                                teacher_sae_scores,
                                bm25_scores,
                                sae_scale=sae_scale,
                                bm25_scale=bm25_scale,
                                normalize_sae=args.fusion_normalize_sae,
                                bm25_mode=args.fusion_bm25_mode,
                            ).detach()
                    else:
                        teacher_scores = dense_scores
                else:
                    teacher_scores = None
                if args.loss_teacher_kl != 0.0:
                    if teacher_scores is None:
                        raise RuntimeError('teacher scores were not computed')
                    loss_teacher = score_kl_distillation_loss(
                        final_scores,
                        teacher_scores,
                        temperature=args.distill_temperature,
                    )
                else:
                    loss_teacher = zero
                if args.loss_teacher_rank_pairwise != 0.0:
                    if teacher_scores is None:
                        raise RuntimeError('teacher scores were not computed')
                    loss_teacher_rank = teacher_rank_pairwise_loss(
                        final_scores,
                        teacher_scores,
                        labels,
                        positive_k=args.teacher_rank_positive_k,
                        negative_k=args.teacher_rank_negative_k,
                        margin=args.teacher_rank_margin,
                    )
                else:
                    loss_teacher_rank = zero
                if args.loss_teacher_positive_ce != 0.0:
                    if teacher_scores is None:
                        raise RuntimeError('teacher scores were not computed')
                    loss_teacher_positive = teacher_positive_ce_loss(
                        final_scores,
                        teacher_scores,
                        labels,
                        positive_k=args.teacher_positive_k,
                        temperature=args.teacher_positive_temperature,
                    )
                else:
                    loss_teacher_positive = zero
                if args.loss_row_pairwise_preference != 0.0:
                    loss_row_pairwise = explicit_row_pairwise_preference_loss(
                        primary_loss_scores,
                        train.teacher_pair_positive_index[positions],
                        train.teacher_pair_negative_index[positions],
                        train.teacher_pair_mask[positions],
                        margin=args.row_pairwise_margin,
                        rank_weight_mode=args.row_pairwise_rank_weight_mode,
                        rank_weight_alpha=args.row_pairwise_rank_weight_alpha,
                        rank_weight_top_k=args.row_pairwise_rank_weight_top_k,
                    )
                else:
                    loss_row_pairwise = zero
                old_only_flags = train.old_only_positive_flags[positions].to(device)
                old_only_pair_mask = (
                    train.teacher_pair_mask[positions].to(device)
                    * old_only_flags.unsqueeze(-1)
                )
                old_only_row_count = old_only_flags.sum()
                old_only_pair_count = old_only_pair_mask.sum()
                if args.loss_old_only_pairwise != 0.0:
                    loss_old_only_pairwise_main = old_only_pairwise_preference_loss(
                        final_scores,
                        train.teacher_pair_positive_index[positions],
                        train.teacher_pair_negative_index[positions],
                        train.teacher_pair_mask[positions],
                        old_only_flags,
                        margin=args.old_only_pairwise_margin,
                        old_only_multiplier=args.old_only_pairwise_multiplier,
                    )
                else:
                    loss_old_only_pairwise_main = zero
                loss_old_only_pairwise_aux = zero
                old_only_aux_row_count = zero
                old_only_aux_pair_count = zero
                if (
                    args.loss_old_only_pairwise != 0.0
                    and old_only_aux is not None
                    and old_only_aux_rows is not None
                    and step % int(args.old_only_aux_every) == 0
                ):
                    aux_positions = sample_positions(
                        old_only_aux_rows,
                        batch_size=int(args.old_only_aux_batch_size),
                        bank=old_only_aux,
                        weighted=False,
                    )
                    aux_query = old_only_aux.query_embeddings[aux_positions].to(device)
                    aux_docs = old_only_aux.doc_embeddings[aux_positions].to(device)
                    aux_bm25 = old_only_aux.bm25_scores[aux_positions].to(device)
                    with autocast_context:
                        aux_out = call_retriever(
                            train_retriever,
                            query_emb=aux_query,
                            doc_embs=aux_docs,
                            feature_mode=mode,
                            retrieval_mode=mode,
                            tau_features=tau_tensor,
                            tau_docs=tau_tensor,
                            query_active_k_override=current_query_k,
                            doc_active_k_override=current_doc_k,
                        )
                    aux_sae_scores = semantic_scores(
                        aux_out,
                        args=args,
                        latent_idf=current_latent_idf,
                    ).float()
                    aux_final_scores = final_bm25_sae_scores(
                        aux_sae_scores,
                        aux_bm25.float(),
                        sae_scale=sae_scale,
                        bm25_scale=bm25_scale,
                        normalize_sae=args.fusion_normalize_sae,
                        bm25_mode=args.fusion_bm25_mode,
                    )
                    aux_old_only_flags = old_only_aux.old_only_positive_flags[
                        aux_positions
                    ].to(device)
                    aux_pair_mask = (
                        old_only_aux.teacher_pair_mask[aux_positions].to(device)
                        * aux_old_only_flags.unsqueeze(-1)
                    )
                    old_only_aux_row_count = aux_old_only_flags.sum()
                    old_only_aux_pair_count = aux_pair_mask.sum()
                    loss_old_only_pairwise_aux = old_only_pairwise_preference_loss(
                        aux_final_scores,
                        old_only_aux.teacher_pair_positive_index[aux_positions],
                        old_only_aux.teacher_pair_negative_index[aux_positions],
                        old_only_aux.teacher_pair_mask[aux_positions],
                        aux_old_only_flags,
                        margin=args.old_only_pairwise_margin,
                        old_only_multiplier=args.old_only_pairwise_multiplier,
                    )
                loss_old_only_pairwise = (
                    loss_old_only_pairwise_main + loss_old_only_pairwise_aux
                )
                old_only_total_row_count = old_only_row_count + old_only_aux_row_count
                old_only_total_pair_count = (
                    old_only_pair_count + old_only_aux_pair_count
                )
                if args.loss_final_hard_pairwise != 0.0:
                    loss_final_hard = hard_negative_pairwise_loss(
                        final_scores,
                        labels,
                        top_negatives=args.hard_pairwise_top_negatives,
                    )
                else:
                    loss_final_hard = zero
                if args.loss_sae_hard_pairwise != 0.0:
                    loss_sae_hard = hard_negative_pairwise_loss(
                        sae_scores,
                        labels,
                        top_negatives=args.hard_pairwise_top_negatives,
                    )
                else:
                    loss_sae_hard = zero
                if args.loss_final_graded_pairwise != 0.0:
                    loss_final_graded = graded_query_local_pairwise_loss(
                        final_scores,
                        graded_labels,
                        positive_min_grade=args.graded_pairwise_positive_min_grade,
                        negative_max_grade=args.graded_pairwise_negative_max_grade,
                        margin=args.graded_pairwise_margin,
                        top_negatives=args.graded_pairwise_top_negatives,
                        mode=str(args.graded_pairwise_mode),
                    )
                else:
                    loss_final_graded = zero
                if args.loss_sae_graded_pairwise != 0.0:
                    loss_sae_graded = graded_query_local_pairwise_loss(
                        sae_scores,
                        graded_labels,
                        positive_min_grade=args.graded_pairwise_positive_min_grade,
                        negative_max_grade=args.graded_pairwise_negative_max_grade,
                        margin=args.graded_pairwise_margin,
                        top_negatives=args.graded_pairwise_top_negatives,
                        mode=str(args.graded_pairwise_mode),
                    )
                else:
                    loss_sae_graded = zero
                if args.loss_final_bm25_noharm != 0.0:
                    loss_final_bm25_noharm = bm25_noharm_pairwise_loss(
                        final_scores,
                        labels,
                        bm25_scores,
                        min_positive_bm25=args.bm25_noharm_min_positive,
                        margin=args.bm25_noharm_margin,
                        top_negatives=args.bm25_noharm_top_negatives,
                    )
                else:
                    loss_final_bm25_noharm = zero
                if args.loss_sae_bm25_noharm != 0.0:
                    loss_sae_bm25_noharm = bm25_noharm_pairwise_loss(
                        sae_scores,
                        labels,
                        bm25_scores,
                        min_positive_bm25=args.bm25_noharm_min_positive,
                        margin=args.bm25_noharm_margin,
                        top_negatives=args.bm25_noharm_top_negatives,
                    )
                else:
                    loss_sae_bm25_noharm = zero
                if args.loss_complement != 0.0:
                    loss_complement = positive_weighted_multi_ce(
                        sae_scores,
                        labels,
                        complement_weight,
                        temperature=args.ce_temperature,
                    )
                else:
                    loss_complement = zero
                if args.loss_k_budget != 0.0:
                    loss_k = (
                        k_budget_loss(
                            out.query.k,
                            target_mean_k=float(query_feature_k(args)),
                        )
                        + k_budget_loss(
                            out.docs.k,
                            target_mean_k=float(doc_feature_k(args)),
                        )
                    )
                else:
                    loss_k = zero
                if args.loss_scale_regularization != 0.0:
                    loss_scale = scale_regularization(
                        sae_scale=sae_scale,
                        bm25_scale=bm25_scale,
                        target_sae=args.target_sae_scale,
                        target_bm25=args.target_bm25_scale,
                    )
                else:
                    loss_scale = zero
                if args.loss_high_df_regularization != 0.0:
                    loss_high_df = high_df_regularization_loss(
                        out.docs.z,
                        threshold=args.high_df_regularization_threshold,
                    )
                else:
                    loss_high_df = zero
                loss = zero
                if args.loss_recall != 0.0:
                    loss = loss + float(args.loss_recall) * loss_recall
                if args.loss_single_ce != 0.0:
                    loss = loss + float(args.loss_single_ce) * loss_single
                if args.loss_multi_ce != 0.0:
                    loss = loss + float(args.loss_multi_ce) * loss_multi
                if args.loss_teacher_kl != 0.0:
                    loss = loss + float(args.loss_teacher_kl) * loss_teacher
                if args.loss_teacher_rank_pairwise != 0.0:
                    loss = (
                        loss
                        + float(args.loss_teacher_rank_pairwise)
                        * loss_teacher_rank
                    )
                if args.loss_teacher_positive_ce != 0.0:
                    loss = (
                        loss
                        + float(args.loss_teacher_positive_ce)
                        * loss_teacher_positive
                    )
                if args.loss_row_pairwise_preference != 0.0:
                    loss = (
                        loss
                        + float(args.loss_row_pairwise_preference)
                        * loss_row_pairwise
                    )
                if args.loss_old_only_pairwise != 0.0:
                    loss = (
                        loss
                        + float(args.loss_old_only_pairwise)
                        * loss_old_only_pairwise
                    )
                if args.loss_complement != 0.0:
                    loss = loss + float(args.loss_complement) * loss_complement
                if args.loss_final_hard_pairwise != 0.0:
                    loss = loss + float(args.loss_final_hard_pairwise) * loss_final_hard
                if args.loss_sae_hard_pairwise != 0.0:
                    loss = loss + float(args.loss_sae_hard_pairwise) * loss_sae_hard
                if args.loss_final_graded_pairwise != 0.0:
                    loss = (
                        loss
                        + float(args.loss_final_graded_pairwise)
                        * loss_final_graded
                    )
                if args.loss_sae_graded_pairwise != 0.0:
                    loss = (
                        loss
                        + float(args.loss_sae_graded_pairwise)
                        * loss_sae_graded
                    )
                if args.loss_final_bm25_noharm != 0.0:
                    loss = loss + float(args.loss_final_bm25_noharm) * loss_final_bm25_noharm
                if args.loss_sae_bm25_noharm != 0.0:
                    loss = loss + float(args.loss_sae_bm25_noharm) * loss_sae_bm25_noharm
                if args.loss_reconstruction != 0.0:
                    loss = loss + float(args.loss_reconstruction) * loss_reconstruction
                if args.loss_k_budget != 0.0:
                    loss = loss + float(args.loss_k_budget) * loss_k
                if args.loss_scale_regularization != 0.0:
                    loss = loss + float(args.loss_scale_regularization) * loss_scale
                if args.loss_high_df_regularization != 0.0:
                    loss = (
                        loss
                        + float(args.loss_high_df_regularization) * loss_high_df
                    )
                if not bool(torch.isfinite(loss.detach()).cpu()):
                    diagnostics = {
                        'step': step,
                        'loss': float(loss.detach().cpu()),
                        'sae_scores_finite': bool(
                            torch.isfinite(sae_scores.detach()).all().cpu(),
                        ),
                        'final_scores_finite': bool(
                            torch.isfinite(final_scores.detach()).all().cpu(),
                        ),
                        'loss_multi_ce': float(loss_multi.detach().cpu()),
                        'loss_teacher_rank_pairwise': float(
                            loss_teacher_rank.detach().cpu(),
                        ),
                        'loss_teacher_positive_ce': float(
                            loss_teacher_positive.detach().cpu(),
                        ),
                        'loss_row_pairwise_preference': float(
                            loss_row_pairwise.detach().cpu(),
                        ),
                        'loss_old_only_pairwise': float(
                            loss_old_only_pairwise.detach().cpu(),
                        ),
                        'loss_old_only_pairwise_aux': float(
                            loss_old_only_pairwise_aux.detach().cpu(),
                        ),
                        'loss_old_only_pairwise_main': float(
                            loss_old_only_pairwise_main.detach().cpu(),
                        ),
                        'loss_final_hard_pairwise': float(
                            loss_final_hard.detach().cpu(),
                        ),
                        'loss_high_df_regularization': float(
                            loss_high_df.detach().cpu(),
                        ),
                        'loss_sae_hard_pairwise': float(
                            loss_sae_hard.detach().cpu(),
                        ),
                        'loss_final_graded_pairwise': float(
                            loss_final_graded.detach().cpu(),
                        ),
                        'loss_sae_graded_pairwise': float(
                            loss_sae_graded.detach().cpu(),
                        ),
                        'loss_final_bm25_noharm': float(
                            loss_final_bm25_noharm.detach().cpu(),
                        ),
                        'loss_sae_bm25_noharm': float(
                            loss_sae_bm25_noharm.detach().cpu(),
                        ),
                    }
                    raise FloatingPointError(
                        'non-finite Stage-B loss: '
                        + json.dumps(diagnostics, sort_keys=True),
                    )
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        clip_parameters,
                        1.0,
                        error_if_nonfinite=True,
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        clip_parameters,
                        1.0,
                        error_if_nonfinite=True,
                    )
                    optimizer.step()

                should_eval = (
                    (step == 1 and not args.no_initial_eval)
                    or step == args.steps
                    or (args.eval_every > 0 and step % args.eval_every == 0)
                )
                if not should_eval:
                    continue
                eval_groups = evaluate_all_groups(
                    retriever,
                    eval_bank,
                    batch_size=eval_batch_size,
                    device=device,
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=args.fusion_normalize_sae,
                    bm25_mode=args.fusion_bm25_mode,
                    args=args,
                    latent_idf=current_latent_idf,
                    query_active_k_override=current_query_k,
                    doc_active_k_override=current_doc_k,
                )
                train_groups = evaluate_all_groups(
                    retriever,
                    train,
                    batch_size=eval_batch_size,
                    device=device,
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=args.fusion_normalize_sae,
                    bm25_mode=args.fusion_bm25_mode,
                    args=args,
                    latent_idf=current_latent_idf,
                    query_active_k_override=current_query_k,
                    doc_active_k_override=current_doc_k,
                )
                metric = selection_metric(
                    eval_groups,
                    score_family=str(args.selection_score),
                    hit_k=args.selection_hit_k,
                    hit_weight=args.selection_hit_weight,
                    mrr_weight=args.selection_mrr_weight,
                    scale_drift=float(loss_scale.detach().cpu()),
                    scale_drift_weight=args.selection_scale_drift_weight,
                )
                event = {
                    'amp_dtype': str(args.amp_dtype),
                    'checkpoint_id': str(args.checkpoint_id or args.run_name),
                    'elapsed_seconds': time.perf_counter() - started,
                    'event': 'eval',
                    'experiment_stage': str(args.experiment_stage),
                    'lineage': str(args.lineage),
                    'loss': float(loss.detach().cpu()),
                    'loss_complement': float(loss_complement.detach().cpu()),
                    'loss_final_bm25_noharm': float(
                        loss_final_bm25_noharm.detach().cpu(),
                    ),
                    'loss_final_graded_pairwise': float(
                        loss_final_graded.detach().cpu(),
                    ),
                    'loss_final_hard_pairwise': float(
                        loss_final_hard.detach().cpu(),
                    ),
                    'loss_k_budget': float(loss_k.detach().cpu()),
                    'loss_high_df_regularization': float(
                        loss_high_df.detach().cpu(),
                    ),
                    'loss_multi_ce': float(loss_multi.detach().cpu()),
                    'loss_recall': float(loss_recall.detach().cpu()),
                    'loss_reconstruction': float(loss_reconstruction.detach().cpu()),
                    'loss_row_pairwise_preference': float(
                        loss_row_pairwise.detach().cpu(),
                    ),
                    'loss_old_only_pairwise': float(
                        loss_old_only_pairwise.detach().cpu(),
                    ),
                    'loss_old_only_pairwise_aux': float(
                        loss_old_only_pairwise_aux.detach().cpu(),
                    ),
                    'loss_old_only_pairwise_main': float(
                        loss_old_only_pairwise_main.detach().cpu(),
                    ),
                    'loss_scale_regularization': float(loss_scale.detach().cpu()),
                    'loss_sae_bm25_noharm': float(
                        loss_sae_bm25_noharm.detach().cpu(),
                    ),
                    'loss_sae_graded_pairwise': float(
                        loss_sae_graded.detach().cpu(),
                    ),
                    'loss_sae_hard_pairwise': float(
                        loss_sae_hard.detach().cpu(),
                    ),
                    'loss_single_ce': float(loss_single.detach().cpu()),
                    'loss_teacher_kl': float(loss_teacher.detach().cpu()),
                    'loss_teacher_positive_ce': float(
                        loss_teacher_positive.detach().cpu(),
                    ),
                    'loss_teacher_rank_pairwise': float(
                        loss_teacher_rank.detach().cpu(),
                    ),
                    'mode': mode,
                    'optimizer_fused': str(args.optimizer_fused),
                    'active_k_schedule': str(args.active_k_schedule),
                    'current_doc_feature_k': int(current_doc_k),
                    'current_query_feature_k': int(current_query_k),
                    'old_only_aux_pair_count': float(
                        old_only_aux_pair_count.detach().cpu(),
                    ),
                    'old_only_aux_row_count': float(
                        old_only_aux_row_count.detach().cpu(),
                    ),
                    'old_only_main_pair_count': float(
                        old_only_pair_count.detach().cpu(),
                    ),
                    'old_only_main_row_count': float(
                        old_only_row_count.detach().cpu(),
                    ),
                    'old_only_pair_count': float(
                        old_only_total_pair_count.detach().cpu(),
                    ),
                    'old_only_row_count': float(
                        old_only_total_row_count.detach().cpu(),
                    ),
                    'primary_loss_score': str(args.primary_loss_score),
                    'sae_score_mode': str(args.sae_score_mode),
                    'scale_bm25': float(F.softplus(bm25_scale).detach().cpu()),
                    'scale_sae': float(F.softplus(sae_scale).detach().cpu()),
                    'selection_score': str(args.selection_score),
                    'selection_metric': float(metric),
                    'step': step,
                    'tau': tau,
                    'teacher_source': (
                        'checkpoint'
                        if teacher_retriever is not None
                        else 'dense_scores'
                    ),
                    'torch_compile': str(args.torch_compile),
                    'eval': eval_groups,
                    'train': {'all': train_groups['all']},
                }
                if (
                    args.latent_bm25_idf_source == 'ema'
                    and latent_df_ema is not None
                    and latent_doc_count_ema is not None
                    and latent_idf_ema is not None
                    and (
                        step in checkpoint_steps
                        or step == args.steps
                        or (
                            int(args.latent_bm25_idf_snapshot_every) > 0
                            and step % int(args.latent_bm25_idf_snapshot_every) == 0
                        )
                    )
                ):
                    snapshot_meta = write_latent_idf_snapshot(
                        output_dir=args.output_dir,
                        step=step,
                        df=latent_df_ema,
                        idf=latent_idf_ema,
                        doc_count=latent_doc_count_ema,
                        high_df_threshold=args.latent_bm25_high_df_threshold,
                    )
                    event['latent_idf_snapshot'] = snapshot_meta
                event_handle.write(json.dumps(event, sort_keys=True) + '\n')
                event_handle.flush()
                print(json.dumps(event, sort_keys=True), flush=True)
                track_aim_metrics(
                    tracking_run,
                    flatten_numeric_metrics(event),
                    step=step,
                    context={'stage': 'stage_b'},
                )
                if step in checkpoint_steps:
                    step_path = args.output_dir / f'{args.checkpoint_prefix}_step{step}.pt'
                    torch.save(
                        checkpoint_payload(
                            args=args,
                            retriever=retriever,
                            event=event,
                            sae_scale=sae_scale,
                            bm25_scale=bm25_scale,
                            train=train,
                            eval_bank=eval_bank,
                            q1_protocol=q1_protocol,
                        ),
                        step_path,
                    )
                    saved_step_checkpoints[str(step)] = str(step_path)
                if metric > best_metric:
                    best_metric = float(metric)
                    best_event = event
                    torch.save(
                        checkpoint_payload(
                            args=args,
                            retriever=retriever,
                            event=event,
                            sae_scale=sae_scale,
                            bm25_scale=bm25_scale,
                            train=train,
                            eval_bank=eval_bank,
                            q1_protocol=q1_protocol,
                        ),
                        best_path,
                    )
    finally:
        close_aim_run(tracking_run)

    summary = {
        'amp_dtype': str(args.amp_dtype),
        'best_event': best_event,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'checkpoint_id': str(args.checkpoint_id or args.run_name),
        'elapsed_seconds': time.perf_counter() - started,
        'experiment_stage': str(args.experiment_stage),
        'lineage': str(args.lineage),
        'manifest': q1_protocol,
        'optimizer_fused': str(args.optimizer_fused),
        'q1_protocol': q1_protocol,
        'run_name': args.run_name,
        'saved_step_checkpoints': saved_step_checkpoints,
        'sae_score_mode': str(args.sae_score_mode),
        'stage_b_rows_label': str(args.stage_b_rows_label),
        'torch_compile': str(args.torch_compile),
    }
    write_json(args.output_dir / str(args.summary_filename), summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
