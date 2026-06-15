#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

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
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--run-name', default='bm25sae-pplx16384k96-stageb-v1')
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--n-features', type=int, default=16384)
    parser.add_argument('--feature-k', type=int, default=96)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--st-after', type=int, default=3500)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--lr', type=float, default=5.0e-5)
    parser.add_argument('--loss-recall', type=float, default=1.0)
    parser.add_argument('--loss-single-ce', type=float, default=0.2)
    parser.add_argument('--loss-multi-ce', type=float, default=0.8)
    parser.add_argument('--loss-teacher-kl', type=float, default=0.25)
    parser.add_argument('--loss-complement', type=float, default=0.35)
    parser.add_argument('--loss-final-hard-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-sae-hard-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-row-weighted-admission', type=float, default=0.0)
    parser.add_argument('--loss-bm25-false-positive', type=float, default=0.0)
    parser.add_argument('--loss-sae-lost-preservation', type=float, default=0.0)
    parser.add_argument('--loss-coverage-boundary', type=float, default=0.0)
    parser.add_argument('--coverage-boundary-k', type=int, default=20)
    parser.add_argument('--coverage-boundary-margin', type=float, default=0.03)
    parser.add_argument(
        '--admission-row-categories',
        default='',
        help='Comma-separated row_category allowlist for admission CE loss.',
    )
    parser.add_argument(
        '--coverage-row-categories',
        default='',
        help='Comma-separated row_category allowlist for coverage loss.',
    )
    parser.add_argument(
        '--soft-topk-row-categories',
        default='',
        help='Comma-separated row_category allowlist for soft topK loss.',
    )
    parser.add_argument(
        '--source-ranking-row-categories',
        default='',
        help='Comma-separated row_category allowlist for source ranking loss.',
    )
    parser.add_argument(
        '--head-score-row-categories',
        default='',
        help='Comma-separated row_category allowlist for head distillation.',
    )
    parser.add_argument(
        '--background-row-categories',
        default='',
        help='Comma-separated row_category allowlist for background demotion.',
    )
    parser.add_argument(
        '--sae-lost-row-categories',
        default='',
        help='Comma-separated row_category allowlist for SAE-lost preservation.',
    )
    parser.add_argument('--loss-source-ranking-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-soft-topk-utility', type=float, default=0.0)
    parser.add_argument('--soft-topk-utility-k', type=int, default=20)
    parser.add_argument('--soft-topk-rank-temperature', type=float, default=0.08)
    parser.add_argument('--soft-topk-cutoff-temperature', type=float, default=2.0)
    parser.add_argument('--soft-topk-ndcg-weight', type=float, default=0.7)
    parser.add_argument('--soft-topk-recall-weight', type=float, default=0.3)
    parser.add_argument(
        '--ranking-negative-source',
        choices=['bm25', 'dense', 'sae', 'bm25_sae', 'source_union', 'all'],
        default='source_union',
        help=(
            'Non-qrel hard-negative source for direct final-ranking loss. '
            'source_union uses BM25, dense, SAE, and BM25+SAE source heads.'
        ),
    )
    parser.add_argument('--ranking-negative-top-k', type=int, default=100)
    parser.add_argument('--ranking-negative-margin', type=float, default=0.03)
    parser.add_argument('--loss-head-score-distill', type=float, default=0.0)
    parser.add_argument(
        '--head-score-source',
        choices=['dense', 'bm25_sae', 'sae'],
        default='dense',
        help=(
            'Teacher surface used by the head-preserving score distillation '
            'loss. dense means the BM25+dense/dense teacher scores stored in '
            'candidate rows; bm25_sae and sae preserve the current sparse '
            'source head.'
        ),
    )
    parser.add_argument('--head-score-top-k', type=int, default=20)
    parser.add_argument('--head-score-temperature', type=float, default=1.0)
    parser.add_argument(
        '--loss-background-false-positive-margin',
        type=float,
        default=0.0,
    )
    parser.add_argument(
        '--background-negative-source',
        choices=['bm25', 'sae', 'bm25_sae', 'bm25_or_sae'],
        default='bm25_or_sae',
        help=(
            'Which full-corpus source marks non-qrel background negatives for '
            'the margin loss. Dense-head documents are protected so this does '
            'not fight the semantic teacher.'
        ),
    )
    parser.add_argument('--background-false-positive-top-k', type=int, default=100)
    parser.add_argument('--background-false-positive-margin', type=float, default=0.05)
    parser.add_argument('--loss-reconstruction', type=float, default=0.02)
    parser.add_argument('--loss-k-budget', type=float, default=0.001)
    parser.add_argument('--loss-scale-regularization', type=float, default=0.0)
    parser.add_argument('--hard-pairwise-top-negatives', type=int, default=32)
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument('--initial-sae-scale', type=float, default=1.0)
    parser.add_argument('--initial-bm25-scale', type=float, default=1.0)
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
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--eval-every', type=int, default=250)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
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
        '--separate-query-doc-sae',
        action='store_true',
        help=(
            'Clone the checkpoint SAE into independent query/doc modules. '
            'This is used by late Stage-C calibration runs that should adjust '
            'query behavior without changing document index geometry.'
        ),
    )
    parser.add_argument(
        '--freeze-doc-sae',
        action='store_true',
        help=(
            'Freeze the document SAE parameters. Requires a separate doc SAE '
            'module, so --separate-query-doc-sae is enabled implicitly.'
        ),
    )
    parser.add_argument(
        '--freeze-retriever',
        action='store_true',
        help=(
            'Freeze all SAE parameters and train only the BM25/SAE fusion '
            'scales. This isolates pure calibration from representation '
            'updates.'
        ),
    )
    add_aim_args(parser)
    return parser.parse_args()


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    lo = scores.amin(dim=-1, keepdim=True)
    hi = scores.amax(dim=-1, keepdim=True)
    return (scores - lo) / (hi - lo).clamp_min(1.0e-8)


def positive_weighted_multi_ce(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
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


def masked_hard_negative_pairwise_loss(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    negative_mask: torch.Tensor,
    *,
    top_negatives: int,
) -> torch.Tensor:
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    negative_mask = negative_mask.to(dtype=torch.bool, device=scores.device)
    negative_mask = negative_mask & ~relevant
    valid = relevant.any(dim=-1) & negative_mask.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_relevant = relevant[valid]
    valid_negative_mask = negative_mask[valid]
    positive_scores = valid_scores.masked_fill(~valid_relevant, -1.0e9)
    negative_scores = valid_scores.masked_fill(~valid_negative_mask, -1.0e9)
    positive_anchor = torch.logsumexp(positive_scores, dim=-1)
    k = min(max(1, int(top_negatives)), valid_scores.size(-1))
    hard_negative_scores = negative_scores.topk(k=k, dim=-1).values
    return F.softplus(
        hard_negative_scores - positive_anchor.unsqueeze(-1),
    ).mean()


def weighted_masked_pairwise_margin_loss(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    negative_mask: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    top_negatives: int,
    margin: float,
) -> torch.Tensor:
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    negative_mask = negative_mask.to(dtype=torch.bool, device=scores.device)
    negative_mask = negative_mask & ~relevant
    valid = relevant.any(dim=-1) & negative_mask.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_relevant = relevant[valid]
    valid_negative_mask = negative_mask[valid]
    valid_weight = row_weight[valid].to(device=scores.device, dtype=scores.dtype)
    positive_scores = valid_scores.masked_fill(~valid_relevant, -1.0e9)
    negative_scores = valid_scores.masked_fill(~valid_negative_mask, -1.0e9)
    positive_anchor = torch.logsumexp(positive_scores, dim=-1)
    k = min(max(1, int(top_negatives)), valid_scores.size(-1))
    hard_negative_scores = negative_scores.topk(k=k, dim=-1).values
    row_loss = F.softplus(
        hard_negative_scores - positive_anchor.unsqueeze(-1) + float(margin),
    ).mean(dim=-1)
    weight = valid_weight.clamp_min(0.0).detach()
    if float(weight.sum()) <= 0.0:
        return row_loss.mean()
    return (row_loss * weight).sum() / weight.sum().clamp_min(1.0)


def weighted_coverage_boundary_loss(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    top_k: int,
    margin: float,
) -> torch.Tensor:
    """Push at least one qrel positive above the topK non-qrel boundary.

    This is the most direct candidate-surface proxy for final admission:
    if the best positive cannot clear the topK false-positive boundary, no
    downstream fusion calibration can recover it.
    """
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    valid = relevant.any(dim=-1) & (~relevant).any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_relevant = relevant[valid]
    valid_weight = row_weight[valid].to(device=scores.device, dtype=scores.dtype)
    positive_scores = valid_scores.masked_fill(~valid_relevant, -1.0e9)
    negative_scores = valid_scores.masked_fill(valid_relevant, -1.0e9)
    positive_anchor = positive_scores.max(dim=-1).values
    k = min(max(1, int(top_k)), valid_scores.size(-1))
    boundary = negative_scores.topk(k=k, dim=-1).values[:, -1]
    row_loss = F.softplus(boundary - positive_anchor + float(margin))
    weight = valid_weight.clamp_min(0.0).detach()
    if float(weight.sum()) <= 0.0:
        return row_loss.mean()
    return (row_loss * weight).sum() / weight.sum().clamp_min(1.0)


def soft_topk_utility_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    top_k: int,
    rank_temperature: float,
    cutoff_temperature: float,
    ndcg_weight: float,
    recall_weight: float,
) -> torch.Tensor:
    """Differentiable proxy for final topK admission and rank utility.

    Boundary losses only ask a positive to beat one hard cutoff. This loss uses
    soft ranks so a model is rewarded for both admitting qrel positives and
    moving them toward the top of the result list.
    """
    labels = labels.to(device=scores.device, dtype=scores.dtype).clamp_min(0.0)
    valid = labels.sum(dim=-1) > 0.0
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_labels = labels[valid]
    valid_weight = row_weight[valid].to(device=scores.device, dtype=scores.dtype)
    rank_temp = max(1.0e-6, float(rank_temperature))
    cutoff_temp = max(1.0e-6, float(cutoff_temperature))
    diff = (valid_scores.unsqueeze(1) - valid_scores.unsqueeze(2)) / rank_temp
    soft_rank = 1.0 + torch.sigmoid(diff).sum(dim=-1) - 0.5
    cutoff = torch.sigmoid((float(top_k) + 0.5 - soft_rank) / cutoff_temp)
    discount = 1.0 / torch.log2(soft_rank + 1.0)
    dcg = (valid_labels * cutoff * discount).sum(dim=-1)
    recall = (valid_labels * cutoff).sum(dim=-1) / valid_labels.sum(
        dim=-1,
    ).clamp_min(1.0e-6)

    sorted_labels = torch.sort(valid_labels, dim=-1, descending=True).values
    positions = torch.arange(
        1,
        valid_labels.size(-1) + 1,
        device=scores.device,
        dtype=scores.dtype,
    )
    ideal_discount = 1.0 / torch.log2(positions + 1.0)
    ideal_mask = (positions <= int(top_k)).to(dtype=scores.dtype)
    ideal_dcg = (sorted_labels * ideal_discount * ideal_mask).sum(dim=-1)
    ndcg = dcg / ideal_dcg.clamp_min(1.0e-6)

    total_weight = max(1.0e-6, float(ndcg_weight) + float(recall_weight))
    utility = (
        float(ndcg_weight) * ndcg
        + float(recall_weight) * recall
    ) / total_weight
    row_loss = 1.0 - utility
    weight = valid_weight.clamp_min(0.0).detach()
    if float(weight.sum()) <= 0.0:
        return row_loss.mean()
    return (row_loss * weight).sum() / weight.sum().clamp_min(1.0)


def head_score_distillation_loss(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    teacher_ranks: torch.Tensor,
    *,
    top_k: int,
    temperature: float,
    row_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    head_mask = (teacher_ranks > 0) & (teacher_ranks <= int(top_k))
    valid = head_mask.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    temp = max(1.0e-6, float(temperature))
    masked_scores = scores[valid].masked_fill(~head_mask[valid], -1.0e9)
    masked_teacher = teacher_scores[valid].masked_fill(
        ~head_mask[valid],
        -1.0e9,
    )
    log_probs = torch.log_softmax(masked_scores / temp, dim=-1)
    target_probs = torch.softmax(masked_teacher / temp, dim=-1)
    log_target = torch.log(target_probs.clamp_min(1.0e-12))
    row_loss = (target_probs * (log_target - log_probs)).sum(dim=-1)
    if row_weight is None:
        return row_loss.mean()
    weight = row_weight[valid].to(device=scores.device, dtype=scores.dtype)
    weight = weight.clamp_min(0.0).detach()
    if float(weight.sum()) <= 0.0:
        return scores.sum() * 0.0
    return (row_loss * weight).sum() / weight.sum().clamp_min(1.0)


def source_scores_and_ranks(
    *,
    source: str,
    dense_scores: torch.Tensor,
    bm25_sae_scores: torch.Tensor,
    sae_scores: torch.Tensor,
    dense_ranks: torch.Tensor,
    bm25_sae_ranks: torch.Tensor,
    sae_ranks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if source == 'dense':
        return dense_scores, dense_ranks
    if source == 'bm25_sae':
        return bm25_sae_scores, bm25_sae_ranks
    if source == 'sae':
        return sae_scores, sae_ranks
    raise ValueError(f'unsupported head score source: {source}')


def background_false_positive_mask(
    *,
    source: str,
    labels: torch.Tensor,
    bm25_ranks: torch.Tensor,
    dense_ranks: torch.Tensor,
    sae_ranks: torch.Tensor,
    bm25_sae_ranks: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    def in_head(ranks: torch.Tensor) -> torch.Tensor:
        return (ranks > 0) & (ranks <= int(top_k))

    if source == 'bm25':
        candidate = in_head(bm25_ranks)
    elif source == 'sae':
        candidate = in_head(sae_ranks)
    elif source == 'bm25_sae':
        candidate = in_head(bm25_sae_ranks)
    elif source == 'bm25_or_sae':
        candidate = in_head(bm25_ranks) | in_head(sae_ranks) | in_head(bm25_sae_ranks)
    else:
        raise ValueError(f'unsupported background source: {source}')

    # Dense-head items may be unjudged but semantically valuable. Protecting
    # them keeps this loss focused on BM25/SAE background heat rather than
    # fighting the dense teacher.
    dense_head = in_head(dense_ranks)
    return candidate & ~dense_head & (labels <= 0.0)


def source_ranking_negative_mask(
    *,
    source: str,
    labels: torch.Tensor,
    bm25_ranks: torch.Tensor,
    dense_ranks: torch.Tensor,
    sae_ranks: torch.Tensor,
    bm25_sae_ranks: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    def in_head(ranks: torch.Tensor) -> torch.Tensor:
        return (ranks > 0) & (ranks <= int(top_k))

    if source == 'bm25':
        candidate = in_head(bm25_ranks)
    elif source == 'dense':
        candidate = in_head(dense_ranks)
    elif source == 'sae':
        candidate = in_head(sae_ranks)
    elif source == 'bm25_sae':
        candidate = in_head(bm25_sae_ranks)
    elif source == 'source_union':
        candidate = (
            in_head(bm25_ranks)
            | in_head(dense_ranks)
            | in_head(sae_ranks)
            | in_head(bm25_sae_ranks)
        )
    elif source == 'all':
        candidate = torch.ones_like(labels, dtype=torch.bool)
    else:
        raise ValueError(f'unsupported ranking negative source: {source}')
    return candidate & (labels <= 0.0)


def safe_positive_weighted_multi_ce(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    if scores.numel() == 0:
        return scores.sum() * 0.0
    return positive_weighted_multi_ce(
        scores,
        relevant,
        row_weight,
        temperature=temperature,
    )


def parse_category_allowlist(value: str) -> set[str] | None:
    items = {item.strip() for item in str(value or '').split(',') if item.strip()}
    return items or None


def category_id_allowlist(
    categories: set[str] | None,
    mapping: dict[str, int],
) -> torch.Tensor | None:
    if categories is None:
        return None
    ids = sorted(mapping[name] for name in categories if name in mapping)
    return torch.tensor(ids, dtype=torch.long)


def category_masked_weight(
    row_weight: torch.Tensor,
    category_ids: torch.Tensor,
    allowed_ids: torch.Tensor | None,
) -> torch.Tensor:
    if allowed_ids is None:
        return row_weight
    if allowed_ids.numel() == 0:
        return row_weight * 0.0
    allowed = allowed_ids.to(device=category_ids.device)
    mask = (category_ids.unsqueeze(-1) == allowed.unsqueeze(0)).any(dim=-1)
    return row_weight * mask.to(dtype=row_weight.dtype)


def final_bm25_sae_scores(
    sae_scores: torch.Tensor,
    bm25_scores: torch.Tensor,
    *,
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    normalize_sae: bool = False,
    bm25_mode: str = 'additive',
) -> torch.Tensor:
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
    return F.softplus(sae_scale) * sae + F.softplus(bm25_scale) * bm25_part


def build_retriever(
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> DifferentiableSparseRetriever:
    def make_sae() -> AdaptiveTopKSAE:
        return AdaptiveTopKSAE(
            d_model=1024,
            n_features=args.n_features,
            fixed_k=args.feature_k,
            dynamic_k=False,
            k_max=max(args.feature_k + 1, args.n_features),
        )

    sae = AdaptiveTopKSAE(
        d_model=1024,
        n_features=args.n_features,
        fixed_k=args.feature_k,
        dynamic_k=False,
        k_max=max(args.feature_k + 1, args.n_features),
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        retrieval_k=args.retrieval_k,
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    )
    payload = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
    retriever.load_state_dict(payload['model'])
    if args.separate_query_doc_sae or args.freeze_doc_sae:
        query_sae = make_sae()
        doc_sae = make_sae()
        source_state = retriever.query_sae.state_dict()
        query_sae.load_state_dict(source_state)
        doc_sae.load_state_dict(source_state)
        retriever = DifferentiableSparseRetriever(
            query_sae=query_sae,
            doc_sae=doc_sae,
            retrieval_k=int(args.retrieval_k),
            scoring=SparseDotConfig(normalize=True, score_scale=20.0),
        )
    if args.freeze_doc_sae:
        # Keep document sparse codes stable so the continuation only learns
        # query-side admission/ranking behavior and fusion scale.
        retriever.doc_sae.requires_grad_(False)
    retriever.to(device)
    return retriever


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
) -> dict[str, dict[str, float]]:
    retriever.eval()
    sae_chunks: list[torch.Tensor] = []
    final_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), batch_size):
            batch_rows = rows[start: start + batch_size]
            out = retriever(
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            bm25 = bank.bm25_scores[batch_rows].to(device)
            final = final_bm25_sae_scores(
                out.scores,
                bm25,
                sae_scale=sae_scale,
                bm25_scale=bm25_scale,
                normalize_sae=normalize_sae,
                bm25_mode=bm25_mode,
            )
            sae_chunks.append(out.scores.detach().cpu())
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
    hit_k: int,
    hit_weight: float,
    mrr_weight: float,
    scale_drift: float = 0.0,
    scale_drift_weight: float = 0.0,
) -> float:
    metrics = groups['all']['bm25_sae_model']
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


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    retriever: DifferentiableSparseRetriever,
    event: dict[str, Any],
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    train: CandidateBank,
    eval_bank: CandidateBank,
) -> dict[str, Any]:
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            'd_model': 1024,
            'fusion_bm25_mode': str(args.fusion_bm25_mode),
            'fusion_normalize_sae': bool(args.fusion_normalize_sae),
            'model_family': 'bm25sae',
            'score_fusion_bm25_weight': float(F.softplus(bm25_scale).detach().cpu()),
            'score_fusion_sae_weight': float(F.softplus(sae_scale).detach().cpu()),
            'stage': 'stage_b_bm25_aware_ranking',
        },
    )
    return {
        'best_event': event,
        'config': config,
        'eval_summary': summarize_bank(eval_bank),
        'model': retriever.state_dict(),
        'train_summary': summarize_bank(train),
    }


def scale_init(value: float) -> torch.Tensor:
    raw = max(1.0e-6, float(value))
    return torch.tensor(math_log_expm1(raw), dtype=torch.float32)


def math_log_expm1(value: float) -> float:
    return torch.log(torch.expm1(torch.tensor(value))).item()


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
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train = load_candidate_bank(
        args.train_root,
        name='train',
        candidate_k=args.candidate_k,
        max_rows=args.max_train_rows,
        seed=args.seed,
    )
    eval_bank = load_candidate_bank(
        args.eval_root,
        name='eval',
        candidate_k=args.candidate_k,
        max_rows=args.max_eval_rows,
        seed=args.seed + 1,
    )
    retriever = build_retriever(args=args, device=device)
    if args.freeze_retriever:
        retriever.requires_grad_(False)
    sae_scale = torch.nn.Parameter(scale_init(args.initial_sae_scale).to(device))
    bm25_scale = torch.nn.Parameter(scale_init(args.initial_bm25_scale).to(device))
    trainable_retriever_params = [
        param for param in retriever.parameters() if param.requires_grad
    ]
    param_groups: list[dict[str, Any]] = []
    if trainable_retriever_params:
        param_groups.append({'params': trainable_retriever_params})
    param_groups.append({'params': [sae_scale, bm25_scale], 'weight_decay': 0.0})
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=1.0e-4)

    train_rows = torch.arange(train.kept_rows, dtype=torch.long)
    category_names = sorted(set(train.row_categories))
    category_to_id = {name: index for index, name in enumerate(category_names)}
    train_category_ids = torch.tensor(
        [category_to_id[name] for name in train.row_categories],
        dtype=torch.long,
    )
    admission_category_ids = category_id_allowlist(
        parse_category_allowlist(args.admission_row_categories),
        category_to_id,
    )
    coverage_category_ids = category_id_allowlist(
        parse_category_allowlist(args.coverage_row_categories),
        category_to_id,
    )
    soft_topk_category_ids = category_id_allowlist(
        parse_category_allowlist(args.soft_topk_row_categories),
        category_to_id,
    )
    source_ranking_category_ids = category_id_allowlist(
        parse_category_allowlist(args.source_ranking_row_categories),
        category_to_id,
    )
    head_score_category_ids = category_id_allowlist(
        parse_category_allowlist(args.head_score_row_categories),
        category_to_id,
    )
    background_category_ids = category_id_allowlist(
        parse_category_allowlist(args.background_row_categories),
        category_to_id,
    )
    sae_lost_category_ids = category_id_allowlist(
        parse_category_allowlist(args.sae_lost_row_categories),
        category_to_id,
    )
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    best_path = args.output_dir / 'bm25sae_stageb_best.pt'
    events_path = args.output_dir / 'events.jsonl'
    tracking_run = make_aim_run(
        args=args,
        run_kind='m130_bm25sae_stage_b_train',
        hparams={
            **vars(args),
            'eval_summary': summarize_bank(eval_bank),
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
                progress = step / max(1, args.steps)
                tau = 0.35 + (1.0 - 0.35) * (1.0 - progress)
                mode = 'soft' if step < args.st_after else 'straight_through'
                query = train.query_embeddings[positions].to(device)
                docs = train.doc_embeddings[positions].to(device)
                labels = train.labels[positions].to(device)
                positive = train.positive_index[positions].to(device)
                dense_scores = train.dense_scores[positions].to(device)
                bm25_scores = train.bm25_scores[positions].to(device)
                bm25_sae_source_scores = train.bm25_sae_scores[positions].to(device)
                sae_source_scores = train.sae_source_scores[positions].to(device)
                row_weight = train.row_weights[positions].to(device)
                bm25_ranks = train.bm25_ranks[positions].to(device)
                dense_ranks = train.dense_ranks[positions].to(device)
                sae_ranks = train.sae_ranks[positions].to(device)
                bm25_sae_ranks = train.bm25_sae_ranks[positions].to(device)
                category_ids = train_category_ids[positions].to(device)
                admission_weight = category_masked_weight(
                    row_weight,
                    category_ids,
                    admission_category_ids,
                )
                coverage_weight = category_masked_weight(
                    row_weight,
                    category_ids,
                    coverage_category_ids,
                )
                soft_topk_weight = category_masked_weight(
                    row_weight,
                    category_ids,
                    soft_topk_category_ids,
                )
                source_ranking_weight = category_masked_weight(
                    row_weight,
                    category_ids,
                    source_ranking_category_ids,
                )
                head_score_weight = (
                    None
                    if head_score_category_ids is None
                    else category_masked_weight(
                        row_weight,
                        category_ids,
                        head_score_category_ids,
                    )
                )
                background_weight = category_masked_weight(
                    row_weight,
                    category_ids,
                    background_category_ids,
                )
                sae_lost_weight = category_masked_weight(
                    row_weight,
                    category_ids,
                    sae_lost_category_ids,
                )
                out = retriever(
                    query_emb=query,
                    doc_embs=docs,
                    feature_mode=mode,
                    retrieval_mode=mode,
                    tau_features=tau,
                    tau_docs=tau,
                )
                final_scores = final_bm25_sae_scores(
                    out.scores,
                    bm25_scores,
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=args.fusion_normalize_sae,
                    bm25_mode=args.fusion_bm25_mode,
                )
                bm25_norm = row_minmax(bm25_scores)
                positive_bm25 = (bm25_norm * labels).amax(dim=-1).clamp(0.0, 1.0)
                complement_weight = 1.0 - positive_bm25

                query_target = query.unsqueeze(0) if query.ndim == 1 else query
                doc_recon = retriever.doc_sae.reconstruct(
                    out.docs.z.reshape(-1, out.docs.z.size(-1)),
                ).reshape_as(docs)
                query_recon = retriever.query_sae.reconstruct(out.query.z)
                loss_reconstruction = (
                    reconstruction_loss(query_target, query_recon)
                    + reconstruction_loss(docs, doc_recon)
                )
                loss_recall = topk_recall_loss(out.retrieval_mask, labels)
                loss_single = score_cross_entropy_loss(
                    final_scores,
                    positive,
                    temperature=args.ce_temperature,
                )
                loss_multi = multi_positive_cross_entropy_loss(
                    final_scores,
                    labels,
                    temperature=args.ce_temperature,
                )
                loss_row_weighted_admission = positive_weighted_multi_ce(
                    final_scores,
                    labels,
                    admission_weight,
                    temperature=args.ce_temperature,
                )
                loss_teacher = score_kl_distillation_loss(
                    final_scores,
                    dense_scores,
                    temperature=args.distill_temperature,
                )
                bm25_false_positive_mask = (bm25_ranks > 0) & (labels <= 0.0)
                loss_bm25_false_positive = masked_hard_negative_pairwise_loss(
                    final_scores,
                    labels,
                    bm25_false_positive_mask,
                    top_negatives=args.hard_pairwise_top_negatives,
                )
                head_teacher_scores, head_teacher_ranks = source_scores_and_ranks(
                    source=args.head_score_source,
                    dense_scores=dense_scores,
                    bm25_sae_scores=bm25_sae_source_scores,
                    sae_scores=sae_source_scores,
                    dense_ranks=dense_ranks,
                    bm25_sae_ranks=bm25_sae_ranks,
                    sae_ranks=sae_ranks,
                )
                loss_head_score = head_score_distillation_loss(
                    final_scores,
                    head_teacher_scores,
                    head_teacher_ranks,
                    top_k=args.head_score_top_k,
                    temperature=args.head_score_temperature,
                    row_weight=head_score_weight,
                )
                background_mask = background_false_positive_mask(
                    source=args.background_negative_source,
                    labels=labels,
                    bm25_ranks=bm25_ranks,
                    dense_ranks=dense_ranks,
                    sae_ranks=sae_ranks,
                    bm25_sae_ranks=bm25_sae_ranks,
                    top_k=args.background_false_positive_top_k,
                )
                loss_background_false_positive = (
                    weighted_masked_pairwise_margin_loss(
                        final_scores,
                        labels,
                        background_mask,
                        background_weight,
                        top_negatives=args.hard_pairwise_top_negatives,
                        margin=args.background_false_positive_margin,
                    )
                )
                loss_coverage_boundary = weighted_coverage_boundary_loss(
                    final_scores,
                    labels,
                    coverage_weight,
                    top_k=args.coverage_boundary_k,
                    margin=args.coverage_boundary_margin,
                )
                loss_soft_topk_utility = soft_topk_utility_loss(
                    final_scores,
                    labels,
                    soft_topk_weight,
                    top_k=args.soft_topk_utility_k,
                    rank_temperature=args.soft_topk_rank_temperature,
                    cutoff_temperature=args.soft_topk_cutoff_temperature,
                    ndcg_weight=args.soft_topk_ndcg_weight,
                    recall_weight=args.soft_topk_recall_weight,
                )
                ranking_negative_mask = source_ranking_negative_mask(
                    source=args.ranking_negative_source,
                    labels=labels,
                    bm25_ranks=bm25_ranks,
                    dense_ranks=dense_ranks,
                    sae_ranks=sae_ranks,
                    bm25_sae_ranks=bm25_sae_ranks,
                    top_k=args.ranking_negative_top_k,
                )
                loss_source_ranking = weighted_masked_pairwise_margin_loss(
                    final_scores,
                    labels,
                    ranking_negative_mask,
                    source_ranking_weight,
                    top_negatives=args.hard_pairwise_top_negatives,
                    margin=args.ranking_negative_margin,
                )
                sae_lost_rows = (
                    ((sae_ranks > 0) & (bm25_sae_ranks <= 0) & (labels > 0.0))
                    .any(dim=-1)
                )
                loss_sae_lost = safe_positive_weighted_multi_ce(
                    final_scores[sae_lost_rows],
                    labels[sae_lost_rows],
                    sae_lost_weight[sae_lost_rows],
                    temperature=args.ce_temperature,
                )
                loss_final_hard = hard_negative_pairwise_loss(
                    final_scores,
                    labels,
                    top_negatives=args.hard_pairwise_top_negatives,
                )
                loss_sae_hard = hard_negative_pairwise_loss(
                    out.scores,
                    labels,
                    top_negatives=args.hard_pairwise_top_negatives,
                )
                loss_complement = positive_weighted_multi_ce(
                    out.scores,
                    labels,
                    complement_weight,
                    temperature=args.ce_temperature,
                )
                loss_k = (
                    k_budget_loss(out.query.k, target_mean_k=float(args.feature_k))
                    + k_budget_loss(out.docs.k, target_mean_k=float(args.feature_k))
                )
                loss_scale = scale_regularization(
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    target_sae=args.target_sae_scale,
                    target_bm25=args.target_bm25_scale,
                )
                loss = (
                    args.loss_recall * loss_recall
                    + args.loss_single_ce * loss_single
                    + args.loss_multi_ce * loss_multi
                    + args.loss_row_weighted_admission
                    * loss_row_weighted_admission
                    + args.loss_teacher_kl * loss_teacher
                    + args.loss_complement * loss_complement
                    + args.loss_bm25_false_positive * loss_bm25_false_positive
                    + args.loss_coverage_boundary * loss_coverage_boundary
                    + args.loss_soft_topk_utility * loss_soft_topk_utility
                    + args.loss_source_ranking_pairwise * loss_source_ranking
                    + args.loss_head_score_distill * loss_head_score
                    + args.loss_background_false_positive_margin
                    * loss_background_false_positive
                    + args.loss_sae_lost_preservation * loss_sae_lost
                    + args.loss_final_hard_pairwise * loss_final_hard
                    + args.loss_sae_hard_pairwise * loss_sae_hard
                    + args.loss_reconstruction * loss_reconstruction
                    + args.loss_k_budget * loss_k
                    + args.loss_scale_regularization * loss_scale
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if trainable_retriever_params:
                    torch.nn.utils.clip_grad_norm_(trainable_retriever_params, 1.0)
                optimizer.step()

                should_eval = (
                    step == 1
                    or step == args.steps
                    or (args.eval_every > 0 and step % args.eval_every == 0)
                )
                if not should_eval:
                    continue
                eval_groups = evaluate_all_groups(
                    retriever,
                    eval_bank,
                    batch_size=args.batch_size,
                    device=device,
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=args.fusion_normalize_sae,
                    bm25_mode=args.fusion_bm25_mode,
                )
                train_groups = evaluate_all_groups(
                    retriever,
                    train,
                    batch_size=args.batch_size,
                    device=device,
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=args.fusion_normalize_sae,
                    bm25_mode=args.fusion_bm25_mode,
                )
                metric = selection_metric(
                    eval_groups,
                    hit_k=args.selection_hit_k,
                    hit_weight=args.selection_hit_weight,
                    mrr_weight=args.selection_mrr_weight,
                    scale_drift=float(loss_scale.detach().cpu()),
                    scale_drift_weight=args.selection_scale_drift_weight,
                )
                event = {
                    'elapsed_seconds': time.perf_counter() - started,
                    'event': 'eval',
                    'loss': float(loss.detach().cpu()),
                    'loss_complement': float(loss_complement.detach().cpu()),
                    'loss_final_hard_pairwise': float(
                        loss_final_hard.detach().cpu(),
                    ),
                    'loss_k_budget': float(loss_k.detach().cpu()),
                    'loss_multi_ce': float(loss_multi.detach().cpu()),
                    'loss_recall': float(loss_recall.detach().cpu()),
                    'loss_reconstruction': float(loss_reconstruction.detach().cpu()),
                    'loss_bm25_false_positive': float(
                        loss_bm25_false_positive.detach().cpu(),
                    ),
                    'loss_coverage_boundary': float(
                        loss_coverage_boundary.detach().cpu(),
                    ),
                    'loss_background_false_positive_margin': float(
                        loss_background_false_positive.detach().cpu(),
                    ),
                    'loss_head_score_distill': float(
                        loss_head_score.detach().cpu(),
                    ),
                    'loss_row_weighted_admission': float(
                        loss_row_weighted_admission.detach().cpu(),
                    ),
                    'loss_scale_regularization': float(loss_scale.detach().cpu()),
                    'loss_sae_lost_preservation': float(
                        loss_sae_lost.detach().cpu(),
                    ),
                    'loss_sae_hard_pairwise': float(
                        loss_sae_hard.detach().cpu(),
                    ),
                    'loss_single_ce': float(loss_single.detach().cpu()),
                    'loss_source_ranking_pairwise': float(
                        loss_source_ranking.detach().cpu(),
                    ),
                    'loss_soft_topk_utility': float(
                        loss_soft_topk_utility.detach().cpu(),
                    ),
                    'loss_teacher_kl': float(loss_teacher.detach().cpu()),
                    'mode': mode,
                    'scale_bm25': float(F.softplus(bm25_scale).detach().cpu()),
                    'scale_sae': float(F.softplus(sae_scale).detach().cpu()),
                    'selection_metric': float(metric),
                    'step': step,
                    'tau': tau,
                    'eval': eval_groups,
                    'train': {'all': train_groups['all']},
                }
                event_handle.write(json.dumps(event, sort_keys=True) + '\n')
                event_handle.flush()
                print(json.dumps(event, sort_keys=True), flush=True)
                track_aim_metrics(
                    tracking_run,
                    flatten_numeric_metrics(event),
                    step=step,
                    context={'stage': 'stage_b'},
                )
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
                        ),
                        best_path,
                    )
    finally:
        close_aim_run(tracking_run)

    summary = {
        'best_event': best_event,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'elapsed_seconds': time.perf_counter() - started,
        'run_name': args.run_name,
    }
    write_json(args.output_dir / 'bm25sae_stageb_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
