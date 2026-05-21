#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    ensure_dir,
    qrels_from_queries,
    tokenize,
    write_json,
    write_latent_records,
)
from research_sae_m29_query_ranking_train import (
    DEFAULT_DATASETS,
    DEFAULT_DATA_ROOT,
    DEFAULT_PREFIX_CACHE,
    DatasetContext,
    build_context,
    build_examples,
    candidate_matrix,
    current_student_rankings,
    format_weight,
    freeze_for_query_training,
    latent_df_cost,
    parse_float_csv,
    target_vector,
    token_ids,
    trace_candidate_counts,
)
from research_sae_m30_query_calibration_train import (
    METRIC_KEYS,
    bm25_concentration,
    metric_row,
    source_collapses,
)
from research_sae_text_atom_eval_checkpoint import load_checkpoint
from research_sae_text_atom_train import (
    TextAtomCollator,
    TextAtomDataset,
    TextAtomEncoder,
    TextAtomExample,
)
from research_sae_unified_sparse_eval import Rankings, scan_query


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    REPO_ROOT / 'results/sae/m29/query-ranking-arm-a/query_ranking_text_atom_student.pt'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m31/joint-final-ranking'
HARD_BUCKET_STOPWORDS = {
    'a', 'about', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'can',
    'could', 'did', 'do', 'does', 'for', 'from', 'has', 'have', 'how',
    'in', 'is', 'it', 'known', 'of', 'on', 'or', 'should', 'that', 'the',
    'to', 'was', 'were', 'what', 'when', 'where', 'which', 'who', 'why',
    'will', 'with', 'would',
}


@dataclass(frozen=True)
class QueryJointOutputs:
    latents: list[LatentRecord]
    bm25_scales: dict[str, float]
    sae_scales: dict[str, float]
    residuals: dict[str, float]


@dataclass(frozen=True)
class HardBucketStats:
    weight: float
    buckets: tuple[str, ...]
    content_mean_df: float
    content_high_df_share: float
    qrel_count: int
    teacher_advantage: float


class JointWeightHead(nn.Module):
    def __init__(self, *, feature_dim: int = 5, hidden_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(features)
        bm25_scale = 0.50 + 1.25 * torch.sigmoid(raw[:, 0])
        sae_scale = 0.05 + 1.45 * torch.sigmoid(raw[:, 1])
        residual = torch.sigmoid(raw[:, 2])
        return bm25_scale, sae_scale, residual


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M31 joint final-ranking query-side trainer.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        '--train-data-root',
        type=Path,
        default=None,
        help=(
            'Optional training artifact root. Defaults to --data-root for '
            'backward-compatible M31 runs.'
        ),
    )
    parser.add_argument(
        '--eval-data-root',
        type=Path,
        default=None,
        help=(
            'Optional evaluation artifact root. Use this with M32 clean splits '
            'to keep train and held-out evaluation surfaces separate.'
        ),
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--train-datasets', nargs='+', default=None)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        '--train-query-limit-per-dataset',
        type=int,
        default=0,
        help=(
            'Optional per-dataset training query cap. This is useful for M60 '
            'source-balanced smoke runs where raw qrel-pair counts would let '
            'one source dominate the update stream.'
        ),
    )
    parser.add_argument(
        '--model-encoder-mode',
        default='',
        help=(
            'Optional encoder-mode override for capacity experiments. Use with '
            '--partial-checkpoint-load when changing architecture.'
        ),
    )
    parser.add_argument('--model-transformer-layers', type=int, default=0)
    parser.add_argument('--model-transformer-heads', type=int, default=0)
    parser.add_argument('--model-dropout', type=float, default=-1.0)
    parser.add_argument(
        '--partial-checkpoint-load',
        action='store_true',
        help=(
            'Load only checkpoint tensors whose names and shapes match the '
            'possibly overridden model. This keeps vocab and compatible heads '
            'while initializing new capacity from scratch.'
        ),
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--prefix-cache-root', type=Path, default=DEFAULT_PREFIX_CACHE)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--base-bm25-scale', type=float, default=1.0)
    parser.add_argument('--base-sae-scale', type=float, default=0.75)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--student-sae-weight', type=float, default=0.75)
    parser.add_argument('--student-sae-weight-grid', default='0.25,0.5,0.75,1.0')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-candidates', type=int, default=220)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--head-learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--teacher-temperature', type=float, default=0.15)
    parser.add_argument('--student-temperature', type=float, default=0.15)
    parser.add_argument('--qrel-margin', type=float, default=0.25)
    parser.add_argument('--teacher-near-tie-margin', type=float, default=0.10)
    parser.add_argument('--bm25-preserve-margin', type=float, default=0.20)
    parser.add_argument('--bm25-preserve-threshold', type=float, default=0.25)
    parser.add_argument('--teacher-loss-weight', type=float, default=1.0)
    parser.add_argument('--qrel-loss-weight', type=float, default=0.20)
    parser.add_argument('--bm25-preserve-weight', type=float, default=0.70)
    parser.add_argument('--fanout-loss-weight', type=float, default=0.02)
    parser.add_argument(
        '--topk-fanout-loss-weight',
        type=float,
        default=0.0,
        help=(
            'Opt-in M41 regularizer on the atoms that will actually be exported '
            'in the top-k query latent payload.'
        ),
    )
    parser.add_argument('--topk-fanout-active-dims', type=int, default=0)
    parser.add_argument('--broad-topk-fanout-multiplier', type=float, default=1.0)
    parser.add_argument('--ordinary-topk-fanout-multiplier', type=float, default=1.0)
    parser.add_argument(
        '--atom-utility-loss-weight',
        type=float,
        default=0.0,
        help=(
            'Opt-in M42 loss that allocates query atom support toward '
            'ranking-useful atoms after posting-fanout discount.'
        ),
    )
    parser.add_argument('--atom-utility-top-dims', type=int, default=96)
    parser.add_argument('--atom-utility-fanout-power', type=float, default=1.0)
    parser.add_argument('--atom-utility-qrel-mix', type=float, default=0.25)
    parser.add_argument('--atom-utility-teacher-prior', type=float, default=0.02)
    parser.add_argument('--atom-utility-temperature', type=float, default=0.15)
    parser.add_argument('--atom-utility-support-temperature', type=float, default=0.75)
    parser.add_argument('--broad-atom-utility-multiplier', type=float, default=1.0)
    parser.add_argument('--ordinary-atom-utility-multiplier', type=float, default=1.0)
    parser.add_argument(
        '--atom-utility-restrict-teacher-dims',
        action='store_true',
        help=(
            'Restrict M42 utility targets to canonical teacher query atoms. '
            'This is safer while the direct text-to-atoms model is not closed.'
        ),
    )
    parser.add_argument(
        '--export-active-dims',
        type=int,
        default=0,
        help=(
            'Opt-in M43 physical query payload size. Defaults to the checkpoint '
            'student_active_dims, preserving prior behavior.'
        ),
    )
    parser.add_argument(
        '--export-pool-active-dims',
        type=int,
        default=0,
        help=(
            'Optional support-logit pool size before M43 fanout-aware payload '
            'selection. Defaults to checkpoint student_active_dims.'
        ),
    )
    parser.add_argument(
        '--export-fanout-power',
        type=float,
        default=0.0,
        help=(
            'M43 export score uses value / df^power when --export-active-dims '
            'is smaller than the support-logit pool.'
        ),
    )
    parser.add_argument(
        '--train-exported-query-scoring',
        action='store_true',
        help=(
            'Opt-in M44 training mode: compute ranking scores from the same '
            'pool -> export query atom subset used by runtime evaluation.'
        ),
    )
    parser.add_argument('--support-aux-weight', type=float, default=0.02)
    parser.add_argument('--value-aux-weight', type=float, default=0.05)
    parser.add_argument('--scale-prior-weight', type=float, default=0.02)
    parser.add_argument(
        '--calibration-feature-mode',
        choices=('base', 'lexical_df'),
        default='base',
        help=(
            'Opt-in M40 calibration feature set. lexical_df adds runtime-safe '
            'BM25-posting DF features to the learned scale head.'
        ),
    )
    parser.add_argument(
        '--broad-scale-guard-weight',
        type=float,
        default=0.0,
        help=(
            'Opt-in M40 loss that nudges calibrated broad-query SAE scale '
            'toward --broad-sae-scale-target.'
        ),
    )
    parser.add_argument('--broad-sae-scale-target', type=float, default=0.25)
    parser.add_argument(
        '--enable-df-gate',
        action='store_true',
        help=(
            'Emit an evaluation-only M40 source that uses low SAE weight for '
            'broad high-DF queries and high SAE weight otherwise.'
        ),
    )
    parser.add_argument('--df-gate-low-sae-weight', type=float, default=0.25)
    parser.add_argument('--df-gate-high-sae-weight', type=float, default=0.50)
    parser.add_argument('--df-gate-content-mean-df-threshold', type=float, default=0.10)
    parser.add_argument('--df-gate-content-high-share-threshold', type=float, default=0.25)
    parser.add_argument(
        '--content-high-df-feature-threshold',
        type=float,
        default=0.10,
        help=(
            'M43 separates lexical feature construction from the runtime gate. '
            'M40/M42 metadata used 0.10 here even when the gate threshold was '
            'swept to 0.12 or 0.15.'
        ),
    )
    parser.add_argument(
        '--hard-bucket-weight-mode',
        choices=(
            'off',
            'many_positive',
            'broad_many',
            'broad_semantic',
            'many_or_broad_semantic',
            'broad_many_or_semantic',
        ),
        default='off',
        help=(
            'Opt-in M38 training sample reweighting. Defaults to off so older '
            'M31/M32/M36 runs remain exactly comparable.'
        ),
    )
    parser.add_argument(
        '--hard-bucket-weight',
        type=float,
        default=1.0,
        help='Multiplier applied to ranking losses for matched hard buckets.',
    )
    parser.add_argument(
        '--hard-bucket-high-df-threshold',
        type=float,
        default=0.10,
        help='Content-token document-frequency threshold for broad queries.',
    )
    parser.add_argument(
        '--hard-bucket-many-positive-threshold',
        type=int,
        default=100,
        help='Qrel-positive count threshold for many-positive queries.',
    )
    parser.add_argument(
        '--hard-bucket-teacher-advantage-threshold',
        type=float,
        default=0.10,
        help='Candidate AP teacher-minus-BM25 threshold for semantic-heavy queries.',
    )
    parser.add_argument('--freeze-query-encoder', action='store_true')
    parser.add_argument('--collapse-aware-selection', action='store_true')
    parser.add_argument('--train-query-limit', type=int, default=0)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--seed', type=int, default=43)
    add_aim_args(parser)
    return parser.parse_args()


def static_features(
    *,
    query_text: str,
    bm25_scores: Sequence[float],
) -> tuple[float, float]:
    query_len = min(1.0, len(query_text.split()) / 64.0)
    return query_len, bm25_concentration(bm25_scores)


def calibration_feature_dim(args: argparse.Namespace) -> int:
    if args.calibration_feature_mode == 'lexical_df':
        return 7
    return 5


def content_tokens(text: str) -> list[str]:
    return [
        token
        for token in tokenize(text)
        if token not in HARD_BUCKET_STOPWORDS
        and not token.isdigit()
        and len(token) > 1
    ]


def build_doc_token_df(
    context: DatasetContext,
) -> tuple[dict[str, int], int]:
    # Reuse the already-built BM25 postings as the lexical DF source. Retokenizing
    # every training document makes M38 startup unnecessarily expensive and does
    # not change the broad-query bucket semantics.
    df: dict[str, int] = {}
    for key, rows in context.bm25_postings.items():
        kind, token = key
        if kind != 'bm25' or token in HARD_BUCKET_STOPWORDS:
            continue
        if token.isdigit() or len(token) <= 1:
            continue
        df[token] = len(rows)
    return df, len(context.documents)


def lexical_df_features(
    *,
    query_text: str,
    doc_df: dict[str, int],
    doc_count: int,
    high_df_threshold: float,
) -> tuple[float, float]:
    tokens = content_tokens(query_text)
    if not tokens or doc_count <= 0:
        return 0.0, 0.0
    fractions = [doc_df.get(token, 0) / doc_count for token in tokens]
    return (
        statistics.fmean(fractions),
        sum(1 for value in fractions if value >= high_df_threshold)
        / len(fractions),
    )


def sae_df_fraction_tensor(
    *,
    context: DatasetContext,
    latent_dims: int,
    device: torch.device,
) -> torch.Tensor:
    values = torch.zeros(latent_dims, dtype=torch.float32, device=device)
    doc_count = max(1, len(context.documents))
    for key, rows in context.teacher_postings.items():
        if key[0] != 'sae':
            continue
        dim = int(key[1])
        if 0 <= dim < latent_dims:
            values[dim] = len(rows) / doc_count
    return values


def is_broad_df_query(
    *,
    content_mean_df: float,
    content_high_df_share: float,
    args: argparse.Namespace,
) -> bool:
    return (
        content_mean_df >= args.df_gate_content_mean_df_threshold
        or content_high_df_share >= args.df_gate_content_high_share_threshold
    )


def candidate_average_precision(
    *,
    scores: Sequence[float],
    qrel_mask: Sequence[float],
    qrel_gains: Sequence[float],
) -> float:
    positives = {
        index
        for index, is_positive in enumerate(qrel_mask)
        if is_positive > 0.0
    }
    if not positives:
        return 0.0
    ranked = sorted(
        range(len(scores)),
        key=lambda index: (float(scores[index]), float(qrel_gains[index])),
        reverse=True,
    )
    hits = 0
    total_precision = 0.0
    for rank, index in enumerate(ranked, start=1):
        if index not in positives:
            continue
        hits += 1
        total_precision += hits / rank
    return total_precision / max(1, len(positives))


def hard_bucket_matches(
    *,
    buckets: set[str],
    mode: str,
) -> bool:
    broad = 'broad_high_df' in buckets
    many = 'many_positive' in buckets
    semantic = 'semantic_teacher_advantage' in buckets
    if mode == 'off':
        return False
    if mode == 'many_positive':
        return many
    if mode == 'broad_many':
        return broad and many
    if mode == 'broad_semantic':
        return broad and semantic
    if mode == 'many_or_broad_semantic':
        return many or (broad and semantic)
    if mode == 'broad_many_or_semantic':
        return (broad and many) or semantic
    raise ValueError(f'unsupported hard-bucket mode: {mode}')


def hard_bucket_stats(
    *,
    example: Any,
    doc_df: dict[str, int],
    doc_count: int,
    args: argparse.Namespace,
) -> HardBucketStats:
    tokens = content_tokens(example.query_text)
    if tokens and doc_count > 0:
        fractions = [doc_df.get(token, 0) / doc_count for token in tokens]
        content_mean_df = statistics.fmean(fractions)
        content_high_df_share = (
            sum(
                1
                for value in fractions
                if value >= args.hard_bucket_high_df_threshold
            )
            / len(fractions)
        )
    else:
        content_mean_df = 0.0
        content_high_df_share = 0.0
    qrel_count = sum(1 for value in example.qrel_mask if value > 0.0)
    teacher_ap = candidate_average_precision(
        scores=example.teacher_scores,
        qrel_mask=example.qrel_mask,
        qrel_gains=example.qrel_gains,
    )
    bm25_ap = candidate_average_precision(
        scores=example.bm25_scores,
        qrel_mask=example.qrel_mask,
        qrel_gains=example.qrel_gains,
    )
    teacher_advantage = teacher_ap - bm25_ap
    buckets: set[str] = set()
    if (
        content_mean_df >= args.hard_bucket_high_df_threshold
        or content_high_df_share >= 0.25
    ):
        buckets.add('broad_high_df')
    if qrel_count >= args.hard_bucket_many_positive_threshold:
        buckets.add('many_positive')
    if teacher_advantage >= args.hard_bucket_teacher_advantage_threshold:
        buckets.add('semantic_teacher_advantage')
    matched = hard_bucket_matches(buckets=buckets, mode=args.hard_bucket_weight_mode)
    weight = args.hard_bucket_weight if matched else 1.0
    if args.hard_bucket_weight <= 1.0:
        weight = 1.0
    return HardBucketStats(
        weight=weight,
        buckets=tuple(sorted(buckets)),
        content_mean_df=content_mean_df,
        content_high_df_share=content_high_df_share,
        qrel_count=qrel_count,
        teacher_advantage=teacher_advantage,
    )


def hard_bucket_summary(
    stats: Sequence[HardBucketStats],
) -> dict[str, Any]:
    counter: Counter[str] = Counter()
    for row in stats:
        counter.update(row.buckets)
    weighted = [row for row in stats if row.weight > 1.0]
    return {
        'examples': len(stats),
        'weighted_examples': len(weighted),
        'weighted_fraction': len(weighted) / max(1, len(stats)),
        'mean_weight': statistics.fmean(row.weight for row in stats)
        if stats else 1.0,
        'max_weight': max((row.weight for row in stats), default=1.0),
        'bucket_counts': dict(sorted(counter.items())),
        'weighted_bucket_counts': dict(
            sorted(
                Counter(
                    bucket
                    for row in weighted
                    for bucket in row.buckets
                ).items()
            )
        ),
    }


def mean_training_metric(values: Sequence[Any]) -> float:
    if not values:
        return 0.0
    first = values[0]
    if isinstance(first, torch.Tensor):
        stacked = torch.stack([value.reshape(()) for value in values])
        return float(stacked.mean().detach().cpu())
    return statistics.fmean(float(value) for value in values)


def selected_topk_fanout_loss(
    *,
    support_logits: torch.Tensor,
    query_soft: torch.Tensor,
    df_cost: torch.Tensor,
    active_dims: int,
) -> torch.Tensor:
    k = min(active_dims, support_logits.shape[1])
    if k <= 0:
        return torch.zeros((), dtype=torch.float32, device=support_logits.device)
    # M41 regularizes the atoms that will actually enter the exported query
    # payload. The top-k selection itself is discrete, but gradients still flow
    # through the selected activations/values and discourage high-fanout atoms.
    _scores, indices = torch.topk(support_logits, k=k, dim=1)
    selected_soft = torch.gather(query_soft, dim=1, index=indices).clamp_min(0.0)
    selected_df = torch.gather(df_cost, dim=0, index=indices.squeeze(0))
    mass = torch.sum(selected_soft).clamp_min(1.0e-6)
    return torch.sum(selected_soft * selected_df.unsqueeze(0)) / mass


def export_payload_pairs(
    *,
    support_logits: torch.Tensor,
    value_pred: torch.Tensor,
    df_fraction: torch.Tensor,
    pool_dims: int,
    export_dims: int,
    fanout_power: float,
) -> list[tuple[int, float]]:
    pool_k = min(pool_dims, support_logits.shape[1])
    if pool_k <= 0:
        return []
    _scores, indices = torch.topk(support_logits, k=pool_k, dim=1)
    values = torch.gather(value_pred, dim=1, index=indices)
    rows = []
    for dim, weight in zip(indices.cpu().tolist()[0], values.cpu().tolist()[0]):
        weight = float(weight)
        if weight <= 0.0:
            continue
        df = max(float(df_fraction[int(dim)].detach().cpu()), 1.0e-6)
        export_score = weight / (df ** fanout_power)
        rows.append((export_score, int(dim), weight))
    if export_dims > 0 and len(rows) > export_dims:
        rows.sort(key=lambda item: (-item[0], item[1]))
        rows = rows[:export_dims]
    return sorted((dim, weight) for _score, dim, weight in rows)


def exported_query_soft_tensor(
    *,
    support_logits: torch.Tensor,
    query_soft: torch.Tensor,
    df_fraction: torch.Tensor,
    pool_dims: int,
    export_dims: int,
    fanout_power: float,
) -> torch.Tensor:
    pool_k = min(pool_dims, support_logits.shape[1])
    if pool_k <= 0:
        return query_soft
    _scores, pool_indices = torch.topk(support_logits, k=pool_k, dim=1)
    pool_soft = torch.gather(query_soft, dim=1, index=pool_indices)
    if export_dims <= 0 or export_dims >= pool_k:
        selected_indices = pool_indices
        selected_soft = pool_soft
    else:
        pool_df = torch.gather(df_fraction, dim=0, index=pool_indices.squeeze(0))
        export_scores = pool_soft.squeeze(0) / pool_df.clamp_min(1.0e-6).pow(
            fanout_power
        )
        _export_scores, selected_positions = torch.topk(
            export_scores,
            k=min(export_dims, export_scores.numel()),
            dim=0,
        )
        selected_indices = torch.gather(
            pool_indices,
            dim=1,
            index=selected_positions.unsqueeze(0),
        )
        selected_soft = torch.gather(
            pool_soft,
            dim=1,
            index=selected_positions.unsqueeze(0),
        )
    output = torch.zeros_like(query_soft)
    output.scatter_(1, selected_indices, selected_soft)
    return output


def atom_utility_alignment_loss(
    *,
    support_logits: torch.Tensor,
    docs: torch.Tensor,
    teacher_scores: torch.Tensor,
    qrel_mask: torch.Tensor,
    qrel_gains: torch.Tensor,
    teacher_dims: Sequence[int],
    teacher_weights: Sequence[float],
    df_cost: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    zero = torch.zeros((), dtype=torch.float32, device=support_logits.device)
    if args.atom_utility_top_dims <= 0 or docs.shape[0] == 0:
        return zero, zero
    doc_target = torch.softmax(
        teacher_scores / max(args.atom_utility_temperature, 1.0e-6),
        dim=0,
    )
    if args.atom_utility_qrel_mix > 0.0 and torch.any(qrel_mask):
        qrel_values = qrel_gains * qrel_mask.float()
        qrel_dist = qrel_values / qrel_values.sum().clamp_min(1.0e-6)
        mix = min(1.0, max(0.0, args.atom_utility_qrel_mix))
        doc_target = (1.0 - mix) * doc_target + mix * qrel_dist
    background = torch.full_like(doc_target, 1.0 / max(1, doc_target.numel()))
    centered = doc_target - background
    # Estimate each atom's marginal value on this candidate set, then discount
    # it by posting fanout. This approximates "ranking contribution per read".
    raw_utility = torch.mv(docs.transpose(0, 1), centered).clamp_min(0.0)
    teacher_prior = torch.zeros_like(raw_utility)
    if teacher_dims:
        index = torch.tensor(
            teacher_dims,
            dtype=torch.long,
            device=support_logits.device,
        )
        weights = torch.tensor(
            teacher_weights,
            dtype=torch.float32,
            device=support_logits.device,
        ).clamp_min(0.0)
        teacher_prior.scatter_add_(0, index, weights)
    if args.atom_utility_restrict_teacher_dims:
        raw_utility = raw_utility * (teacher_prior > 0.0).float()
    fanout_discount = df_cost.clamp_min(1.0e-6).pow(
        args.atom_utility_fanout_power
    )
    utility = (
        raw_utility + args.atom_utility_teacher_prior * teacher_prior
    ) / fanout_discount
    utility = utility.clamp_min(0.0)
    if not torch.any(utility > 0.0):
        return zero, zero
    k = min(args.atom_utility_top_dims, utility.shape[0])
    values, indices = torch.topk(utility, k=k)
    positive = values > 0.0
    if not torch.any(positive):
        return zero, zero
    values = values[positive]
    indices = indices[positive]
    target = torch.zeros_like(utility)
    target.scatter_(0, indices, values)
    target = target / target.sum().clamp_min(1.0e-6)
    log_probs = torch.log_softmax(
        support_logits.squeeze(0)
        / max(args.atom_utility_support_temperature, 1.0e-6),
        dim=0,
    )
    loss = -torch.sum(target.detach() * log_probs)
    target_fanout = torch.sum(target.detach() * df_cost)
    return loss, target_fanout


def joint_features(
    *,
    query_soft: torch.Tensor,
    query_len: float,
    bm25_conc: float,
    content_mean_df: float,
    content_high_df_share: float,
    df_cost: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    row = query_soft.squeeze(0).clamp_min(0.0)
    mass = row.sum().clamp_min(1.0e-6)
    probs = row / mass
    positive_probs = probs[probs > 0.0]
    if positive_probs.numel() > 0:
        entropy = -torch.sum(positive_probs * torch.log(positive_probs))
    else:
        entropy = torch.zeros((), dtype=torch.float32, device=row.device)
    entropy = entropy / math.log(max(2, row.numel()))
    top_mass = torch.max(probs)
    fanout = torch.sum(probs * df_cost)
    features = [
        torch.tensor(query_len, dtype=torch.float32, device=row.device),
        torch.tensor(bm25_conc, dtype=torch.float32, device=row.device),
        entropy,
        top_mass,
        fanout,
    ]
    if args.calibration_feature_mode == 'lexical_df':
        # These are runtime-safe: a production sparse index can derive them
        # from BM25 posting lengths for the query tokens.
        features.extend(
            [
                torch.tensor(
                    content_mean_df,
                    dtype=torch.float32,
                    device=row.device,
                ),
                torch.tensor(
                    content_high_df_share,
                    dtype=torch.float32,
                    device=row.device,
                ),
            ]
        )
    return torch.stack(features).unsqueeze(0)


def train_model(
    *,
    model: TextAtomEncoder,
    head: JointWeightHead,
    vocab: dict[str, int],
    contexts: dict[str, DatasetContext],
    examples: list[Any],
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
    aim_run: Any | None = None,
) -> dict[str, Any]:
    device = torch.device(args.device)
    latent_dims = int(checkpoint_config['latent_dims'])
    max_tokens = int(checkpoint_config['max_tokens'])
    feature_mode = str(checkpoint_config['feature_mode'])
    active_dims = int(checkpoint_config['student_active_dims'])
    if args.topk_fanout_active_dims > 0:
        active_dims = min(active_dims, args.topk_fanout_active_dims)
    export_pool_dims = int(checkpoint_config['student_active_dims'])
    if args.export_pool_active_dims > 0:
        export_pool_dims = min(latent_dims, args.export_pool_active_dims)
    export_dims = export_pool_dims
    if args.export_active_dims > 0:
        export_dims = min(export_pool_dims, args.export_active_dims)
    if args.freeze_query_encoder:
        for parameter in model.parameters():
            parameter.requires_grad = False
    else:
        freeze_for_query_training(model)
    model_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {'params': model_params, 'lr': args.learning_rate},
            {'params': list(head.parameters()), 'lr': args.head_learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    bce = nn.BCEWithLogitsLoss()
    df_cost_by_dataset = {
        name: latent_df_cost(context.doc_latents, latent_dims=latent_dims).to(device)
        for name, context in contexts.items()
    }
    df_fraction_by_dataset = {
        name: sae_df_fraction_tensor(
            context=context,
            latent_dims=latent_dims,
            device=device,
        )
        for name, context in contexts.items()
    }
    doc_token_df_by_dataset = {
        name: build_doc_token_df(context)
        for name, context in contexts.items()
    }
    hard_stats_by_key: dict[tuple[str, str], HardBucketStats] = {}
    hard_stats_rows: list[HardBucketStats] = []
    for example in examples:
        doc_df, doc_count = doc_token_df_by_dataset[example.dataset]
        stats = hard_bucket_stats(
            example=example,
            doc_df=doc_df,
            doc_count=doc_count,
            args=args,
        )
        hard_stats_by_key[(example.dataset, example.query_id)] = stats
        hard_stats_rows.append(stats)
    hard_training_summary = hard_bucket_summary(hard_stats_rows)
    rng = random.Random(args.seed)
    epoch_rows: list[dict[str, float]] = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        totals: dict[str, list[Any]] = {
            'loss': [],
            'teacher': [],
            'qrel': [],
            'bm25_preserve': [],
            'fanout': [],
            'topk_fanout': [],
            'atom_utility': [],
            'atom_utility_target_fanout': [],
            'broad_scale_guard': [],
            'example_weight': [],
        }
        for example in examples:
            optimizer.zero_grad(set_to_none=True)
            context = contexts[example.dataset]
            ids = token_ids(
                text=example.query_text,
                vocab=vocab,
                max_tokens=max_tokens,
                feature_mode=feature_mode,
            ).to(device)
            kinds = torch.ones((1,), dtype=torch.long, device=device)
            support_logits, values = model(ids, kinds)
            query_soft = torch.sigmoid(support_logits) * values
            ranking_query_soft = query_soft
            if args.train_exported_query_scoring:
                # M44 aligns training with the physical payload path: ranking
                # supervision sees only the atoms that runtime would export.
                ranking_query_soft = exported_query_soft_tensor(
                    support_logits=support_logits,
                    query_soft=query_soft,
                    df_fraction=df_fraction_by_dataset[example.dataset],
                    pool_dims=export_pool_dims,
                    export_dims=export_dims,
                    fanout_power=args.export_fanout_power,
                )
            docs = candidate_matrix(
                example=example,
                context=context,
                latent_dims=latent_dims,
                device=device,
            )
            sae_scores = torch.matmul(docs, ranking_query_soft.squeeze(0))
            bm25_scores = torch.tensor(
                example.bm25_scores,
                dtype=torch.float32,
                device=device,
            )
            stats = hard_stats_by_key[(example.dataset, example.query_id)]
            query_len, bm25_conc = static_features(
                query_text=example.query_text,
                bm25_scores=example.bm25_scores,
            )
            features = joint_features(
                query_soft=ranking_query_soft,
                query_len=query_len,
                bm25_conc=bm25_conc,
                content_mean_df=stats.content_mean_df,
                content_high_df_share=stats.content_high_df_share,
                df_cost=df_cost_by_dataset[example.dataset],
                args=args,
            )
            bm25_scale, sae_scale, residual_gate = head(features)
            student_scores = bm25_scale[0] * bm25_scores + sae_scale[0] * sae_scores
            teacher_scores = torch.tensor(
                example.teacher_scores,
                dtype=torch.float32,
                device=device,
            )
            target = torch.softmax(
                teacher_scores / max(args.teacher_temperature, 1.0e-6),
                dim=0,
            )
            log_probs = torch.log_softmax(
                student_scores / max(args.student_temperature, 1.0e-6),
                dim=0,
            )
            teacher_loss = -torch.sum(target * log_probs)
            qrel_mask = torch.tensor(
                example.qrel_mask,
                dtype=torch.bool,
                device=device,
            )
            qrel_gains = torch.tensor(
                example.qrel_gains,
                dtype=torch.float32,
                device=device,
            )
            if torch.any(qrel_mask) and torch.any(~qrel_mask):
                pos = student_scores[qrel_mask].view(-1, 1)
                neg = student_scores[~qrel_mask].view(1, -1)
                teacher_pos = teacher_scores[qrel_mask].view(-1, 1)
                teacher_neg = teacher_scores[~qrel_mask].view(1, -1)
                near_tie = (
                    teacher_neg - teacher_pos
                ) <= args.teacher_near_tie_margin
                pairwise = torch.nn.functional.softplus(
                    args.qrel_margin - (pos - neg)
                )
                gains = qrel_gains[qrel_mask].view(-1, 1).clamp_min(1.0e-3)
                qrel_loss = (
                    residual_gate[0]
                    * torch.sum(pairwise * near_tie.float() * gains)
                    / torch.sum(near_tie.float() * gains).clamp_min(1.0)
                )
                guard_pos = qrel_mask & (bm25_scores >= args.bm25_preserve_threshold)
                if torch.any(guard_pos):
                    gpos = student_scores[guard_pos].view(-1, 1)
                    gneg = student_scores[~qrel_mask].view(1, -1)
                    gbm25 = bm25_scores[guard_pos].view(-1, 1).clamp_min(1.0e-3)
                    preserve = torch.nn.functional.softplus(
                        args.bm25_preserve_margin - (gpos - gneg)
                    )
                    bm25_preserve_loss = torch.sum(preserve * gbm25) / gbm25.sum()
                else:
                    bm25_preserve_loss = torch.zeros(
                        (),
                        dtype=torch.float32,
                        device=device,
                    )
            else:
                qrel_loss = torch.zeros((), dtype=torch.float32, device=device)
                bm25_preserve_loss = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=device,
                )
            mass = torch.sum(ranking_query_soft).clamp_min(1.0e-6)
            fanout_loss = (
                torch.sum(
                    ranking_query_soft.squeeze(0)
                    * df_cost_by_dataset[example.dataset]
                )
                / mass
            )
            topk_fanout_loss = selected_topk_fanout_loss(
                support_logits=support_logits,
                query_soft=query_soft,
                df_cost=df_cost_by_dataset[example.dataset],
                active_dims=active_dims,
            )
            if is_broad_df_query(
                content_mean_df=stats.content_mean_df,
                content_high_df_share=stats.content_high_df_share,
                args=args,
            ):
                topk_fanout_loss = (
                    topk_fanout_loss * args.broad_topk_fanout_multiplier
                )
            else:
                topk_fanout_loss = (
                    topk_fanout_loss * args.ordinary_topk_fanout_multiplier
                )
            atom_utility_loss, atom_utility_target_fanout = (
                atom_utility_alignment_loss(
                    support_logits=support_logits,
                    docs=docs,
                    teacher_scores=teacher_scores,
                    qrel_mask=qrel_mask,
                    qrel_gains=qrel_gains,
                    teacher_dims=example.teacher_dims,
                    teacher_weights=example.teacher_weights,
                    df_cost=df_cost_by_dataset[example.dataset],
                    args=args,
                )
            )
            if is_broad_df_query(
                content_mean_df=stats.content_mean_df,
                content_high_df_share=stats.content_high_df_share,
                args=args,
            ):
                atom_utility_loss = (
                    atom_utility_loss * args.broad_atom_utility_multiplier
                )
            else:
                atom_utility_loss = (
                    atom_utility_loss * args.ordinary_atom_utility_multiplier
                )
            support_target, value_target = target_vector(
                dims=example.teacher_dims,
                weights=example.teacher_weights,
                latent_dims=latent_dims,
                device=device,
            )
            support_loss = bce(support_logits, support_target)
            if example.teacher_dims:
                index = torch.tensor(
                    example.teacher_dims,
                    dtype=torch.long,
                    device=device,
                ).unsqueeze(0)
                value_loss = torch.mean(
                    (
                        torch.gather(values, dim=1, index=index)
                        - torch.gather(value_target, dim=1, index=index)
                    ) ** 2
                )
            else:
                value_loss = torch.zeros((), dtype=torch.float32, device=device)
            scale_prior = (
                (bm25_scale[0] - args.base_bm25_scale) ** 2
                + (sae_scale[0] - args.base_sae_scale) ** 2
            )
            if (
                args.broad_scale_guard_weight > 0.0
                and is_broad_df_query(
                    content_mean_df=stats.content_mean_df,
                    content_high_df_share=stats.content_high_df_share,
                    args=args,
                )
            ):
                broad_scale_guard = (
                    sae_scale[0] - args.broad_sae_scale_target
                ) ** 2
            else:
                broad_scale_guard = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=device,
                )
            example_weight = torch.tensor(
                stats.weight,
                dtype=torch.float32,
                device=device,
            )
            ranking_loss = (
                args.teacher_loss_weight * teacher_loss
                + args.qrel_loss_weight * qrel_loss
                + args.bm25_preserve_weight * bm25_preserve_loss
            )
            # M38 only reweights ranking supervision. Fanout, support/value
            # imitation, and scale prior stay unweighted so hard buckets do
            # not buy quality by widening the physical query footprint.
            regularization_loss = (
                args.fanout_loss_weight * fanout_loss
                + args.topk_fanout_loss_weight * topk_fanout_loss
                + args.atom_utility_loss_weight * atom_utility_loss
                + args.support_aux_weight * support_loss
                + args.value_aux_weight * value_loss
                + args.scale_prior_weight * scale_prior
                + args.broad_scale_guard_weight * broad_scale_guard
            )
            loss = example_weight * ranking_loss + regularization_loss
            loss.backward()
            params = model_params + list(head.parameters())
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            totals['loss'].append(loss.detach())
            totals['teacher'].append(teacher_loss.detach())
            totals['qrel'].append(qrel_loss.detach())
            totals['bm25_preserve'].append(bm25_preserve_loss.detach())
            totals['fanout'].append(fanout_loss.detach())
            totals['topk_fanout'].append(topk_fanout_loss.detach())
            totals['atom_utility'].append(atom_utility_loss.detach())
            totals['atom_utility_target_fanout'].append(
                atom_utility_target_fanout.detach()
            )
            totals['broad_scale_guard'].append(broad_scale_guard.detach())
            totals['example_weight'].append(stats.weight)
        row = {
            'epoch': float(epoch + 1),
            **{key: mean_training_metric(values) for key, values in totals.items()},
        }
        epoch_rows.append(row)
        print(
            f'epoch {epoch + 1}/{args.epochs} loss={row["loss"]:.6f} '
            f'teacher={row["teacher"]:.6f} qrel={row["qrel"]:.6f} '
            f'bm25_preserve={row["bm25_preserve"]:.6f} '
            f'fanout={row["fanout"]:.6f} '
            f'topk_fanout={row["topk_fanout"]:.6f} '
            f'atom_utility={row["atom_utility"]:.6f} '
            f'weight={row["example_weight"]:.3f}',
            flush=True,
        )
        track_aim_metrics(
            aim_run,
            row,
            step=epoch + 1,
            context={'phase': 'train'},
        )
    return {
        'elapsed_seconds': time.perf_counter() - started,
        'examples': len(examples),
        'hard_bucket_summary': hard_training_summary,
        'epochs': epoch_rows,
        'final_loss': epoch_rows[-1]['loss'] if epoch_rows else None,
    }


def encode_outputs(
    *,
    model: TextAtomEncoder,
    head: JointWeightHead,
    vocab: dict[str, int],
    context: DatasetContext,
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> QueryJointOutputs:
    device = torch.device(args.device)
    max_tokens = int(checkpoint_config['max_tokens'])
    feature_mode = str(checkpoint_config['feature_mode'])
    latent_dims = int(checkpoint_config['latent_dims'])
    active_dims = int(checkpoint_config['student_active_dims'])
    pool_dims = active_dims
    if args.export_pool_active_dims > 0:
        pool_dims = min(latent_dims, args.export_pool_active_dims)
    export_dims = pool_dims
    if args.export_active_dims > 0:
        export_dims = min(pool_dims, args.export_active_dims)
    examples = [
        TextAtomExample(
            record_id=row.record_id,
            text=row.text,
            kind=1,
            dimensions=[],
            weights=[],
        )
        for row in context.queries
    ]
    dataset = TextAtomDataset(
        examples,
        vocab=vocab,
        max_tokens=max_tokens,
        feature_mode=feature_mode,
    )
    collator = TextAtomCollator(dataset)
    df_cost = latent_df_cost(context.doc_latents, latent_dims=latent_dims).to(device)
    df_fraction = sae_df_fraction_tensor(
        context=context,
        latent_dims=latent_dims,
        device=device,
    )
    doc_df, doc_count = build_doc_token_df(context)
    latents: list[LatentRecord] = []
    bm25_scales: dict[str, float] = {}
    sae_scales: dict[str, float] = {}
    residuals: dict[str, float] = {}
    model.eval()
    head.eval()
    with torch.no_grad():
        for example in examples:
            batch = collator([example])
            token_tensor = batch['token_ids'].to(device)
            kinds = batch['kinds'].to(device)
            support_logits, value_pred = model(token_tensor, kinds)
            query_soft = torch.sigmoid(support_logits) * value_pred
            bm25_rows = context.bm25_rankings.get(example.record_id, [])
            bm25_scores = [score for _doc_id, score in bm25_rows]
            query_len, bm25_conc = static_features(
                query_text=example.text,
                bm25_scores=bm25_scores,
            )
            content_mean_df, content_high_df_share = lexical_df_features(
                query_text=example.text,
                doc_df=doc_df,
                doc_count=doc_count,
                high_df_threshold=args.content_high_df_feature_threshold,
            )
            features = joint_features(
                query_soft=query_soft,
                query_len=query_len,
                bm25_conc=bm25_conc,
                content_mean_df=content_mean_df,
                content_high_df_share=content_high_df_share,
                df_cost=df_cost,
                args=args,
            )
            bm25_scale, sae_scale, residual = head(features)
            pairs = export_payload_pairs(
                support_logits=support_logits,
                value_pred=value_pred,
                df_fraction=df_fraction,
                pool_dims=pool_dims,
                export_dims=export_dims,
                fanout_power=args.export_fanout_power,
            )
            weights = [weight for _dim, weight in pairs]
            bm25 = float(bm25_scale[0].cpu())
            sae = float(sae_scale[0].cpu())
            res = float(residual[0].cpu())
            latents.append(
                LatentRecord(
                    record_id=example.record_id,
                    dimensions=[dim for dim, _weight in pairs],
                    weights=weights,
                    norm=math.sqrt(sum(weight * weight for weight in weights)),
                    metadata={
                        'source': 'm31_joint_final_ranking',
                        'bm25_scale': bm25,
                        'sae_scale': sae,
                        'residual_gate': res,
                        'content_mean_df': content_mean_df,
                        'content_high_df_share': content_high_df_share,
                        'export_pool_active_dims': pool_dims,
                        'export_active_dims': export_dims,
                        'export_fanout_power': args.export_fanout_power,
                    },
                )
            )
            bm25_scales[example.record_id] = bm25
            sae_scales[example.record_id] = sae
            residuals[example.record_id] = res
    return QueryJointOutputs(
        latents=latents,
        bm25_scales=bm25_scales,
        sae_scales=sae_scales,
        residuals=residuals,
    )


def scaled_rankings(
    *,
    context: DatasetContext,
    outputs: QueryJointOutputs,
    args: argparse.Namespace,
) -> Rankings:
    latents_by_id = {row.record_id: row for row in outputs.latents}
    rankings: Rankings = {}
    for query in context.queries:
        latent = latents_by_id.get(query.record_id)
        if latent is None:
            continue
        rankings[query.record_id] = scan_query(
            documents=context.documents,
            query=query,
            query_latent=latent,
            postings=context.teacher_postings,
            combos=(('bm25', 'sae'),),
            weights={
                'bm25': outputs.bm25_scales.get(query.record_id, args.base_bm25_scale),
                'sae': outputs.sae_scales.get(query.record_id, args.base_sae_scale),
            },
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
        )['bm25+sae']
    return rankings


def df_gated_rankings(
    *,
    context: DatasetContext,
    outputs: QueryJointOutputs,
    args: argparse.Namespace,
) -> Rankings:
    latents_by_id = {row.record_id: row for row in outputs.latents}
    rankings: Rankings = {}
    for query in context.queries:
        latent = latents_by_id.get(query.record_id)
        if latent is None:
            continue
        metadata = latent.metadata or {}
        mean_df = float(metadata.get('content_mean_df') or 0.0)
        high_share = float(metadata.get('content_high_df_share') or 0.0)
        sae_weight = (
            args.df_gate_low_sae_weight
            if is_broad_df_query(
                content_mean_df=mean_df,
                content_high_df_share=high_share,
                args=args,
            )
            else args.df_gate_high_sae_weight
        )
        rankings[query.record_id] = scan_query(
            documents=context.documents,
            query=query,
            query_latent=latent,
            postings=context.teacher_postings,
            combos=(('bm25', 'sae'),),
            weights={'bm25': args.base_bm25_scale, 'sae': sae_weight},
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
        )['bm25+sae']
    return rankings


def evaluate(
    *,
    model: TextAtomEncoder,
    head: JointWeightHead,
    vocab: dict[str, int],
    contexts: dict[str, DatasetContext],
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    physical_results: dict[str, dict[str, dict[str, float]]] = {}
    for dataset, context in contexts.items():
        outputs = encode_outputs(
            model=model,
            head=head,
            vocab=vocab,
            context=context,
            checkpoint_config=checkpoint_config,
            args=args,
        )
        output_dir = args.output_dir / dataset
        ensure_dir(output_dir)
        write_latent_records(output_dir / 'm31_query_latents.jsonl', outputs.latents)
        rankings: dict[str, Rankings] = {
            'bm25': context.bm25_rankings,
            'teacher_fixed_doc': context.teacher_rankings,
            'm31_calibrated': scaled_rankings(
                context=context,
                outputs=outputs,
                args=args,
            ),
        }
        if args.enable_df_gate:
            rankings['m31_df_gate'] = df_gated_rankings(
                context=context,
                outputs=outputs,
                args=args,
            )
        physical: dict[str, dict[str, float]] = {}
        sae_postings = {
            key: value
            for key, value in context.teacher_postings.items()
            if key[0] == 'sae'
        }
        for weight in parse_float_csv(args.student_sae_weight_grid):
            name = f'm31_fixed_w{format_weight(weight)}'
            rankings[name] = {}
            latents_by_id = {row.record_id: row for row in outputs.latents}
            for query in context.queries:
                rankings[name][query.record_id] = scan_query(
                    documents=context.documents,
                    query=query,
                    query_latent=latents_by_id[query.record_id],
                    postings=context.teacher_postings,
                    combos=(('bm25', 'sae'),),
                    weights={'bm25': args.base_bm25_scale, 'sae': weight},
                    final_k=args.top_k,
                    bm25_mode=args.bm25_mode,
                )['bm25+sae']
            physical[name] = trace_candidate_counts(
                queries=context.queries,
                query_latents=outputs.latents,
                bm25_postings=context.bm25_postings,
                sae_postings=sae_postings,
            )
        physical['m31_calibrated'] = trace_candidate_counts(
            queries=context.queries,
            query_latents=outputs.latents,
            bm25_postings=context.bm25_postings,
            sae_postings=sae_postings,
        )
        if args.enable_df_gate:
            physical['m31_df_gate'] = trace_candidate_counts(
                queries=context.queries,
                query_latents=outputs.latents,
                bm25_postings=context.bm25_postings,
                sae_postings=sae_postings,
            )
        physical['teacher_fixed_doc'] = trace_candidate_counts(
            queries=context.queries,
            query_latents=context.query_latents,
            bm25_postings=context.bm25_postings,
            sae_postings=sae_postings,
        )
        current = current_student_rankings(context=context, args=args)
        if current is not None:
            rankings['m29_checkpoint'] = current
        metrics = {
            source: metric_row(rows, context.queries, context.quality_qrels)
            for source, rows in rankings.items()
        }
        results[dataset] = {
            'dataset': dataset,
            'stats': {
                'documents': len(context.documents),
                'queries': len(context.queries),
                'qrel_pairs': sum(
                    len(qrel) for qrel in context.quality_qrels.values()
                ),
            },
            'metrics': metrics,
            'physical': physical,
            'scale_summary': {
                'bm25_mean': statistics.fmean(outputs.bm25_scales.values()),
                'bm25_min': min(outputs.bm25_scales.values()),
                'bm25_max': max(outputs.bm25_scales.values()),
                'sae_mean': statistics.fmean(outputs.sae_scales.values()),
                'sae_min': min(outputs.sae_scales.values()),
                'sae_max': max(outputs.sae_scales.values()),
            },
        }
        physical_results[dataset] = physical
    sources = sorted({s for r in results.values() for s in r['metrics']})
    means = {
        source: {
            metric: statistics.fmean(
                r['metrics'][source][metric]
                for r in results.values()
                if source in r['metrics']
            )
            for metric in METRIC_KEYS
        }
        for source in sources
    }
    physical_means = {
        source: {
            key: statistics.fmean(
                r[source][key]
                for r in physical_results.values()
                if source in r
            )
            for key in ['candidate_docs', 'bm25_postings', 'sae_postings']
        }
        for source in sorted({s for r in physical_results.values() for s in r})
    }
    return {
        'results': results,
        'means': means,
        'physical_means': physical_means,
    }


def lodo_rows(source: str, results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for heldout, result in results.items():
        remaining = [
            other['metrics'][source]
            for name, other in results.items()
            if name != heldout and source in other['metrics']
        ]
        train_side_mean = {
            metric: statistics.fmean(row[metric] for row in remaining)
            for metric in METRIC_KEYS
        } if remaining else {}
        rows.append(
            {
                'heldout': heldout,
                'heldout_metrics': result['metrics'][source],
                'train_side_mean': train_side_mean,
            }
        )
    return rows


def decide(
    *,
    means: dict[str, dict[str, float]],
    results: dict[str, Any],
    collapse_aware: bool,
) -> dict[str, Any]:
    teacher = means['teacher_fixed_doc']
    candidates = [
        source
        for source in means
        if source.startswith('m31_')
    ]

    def score(source: str) -> tuple[float, float, float]:
        row = means[source]
        collapses = source_collapses(source=source, results=results)
        quality = row['ndcg@10'] + row['map@100'] + 0.25 * row['mrr@20']
        if collapse_aware:
            quality -= 0.10 * len(collapses)
            if collapses:
                quality += min(c['delta_vs_teacher'] for c in collapses)
        return quality, row['ndcg@10'], row['map@100']

    best_source = max(candidates, key=score)
    best = means[best_source]
    gap = {metric: best[metric] - teacher[metric] for metric in METRIC_KEYS}
    collapses = source_collapses(source=best_source, results=results)
    pass_gate = (
        gap['recall@100'] >= -0.010
        and gap['mrr@20'] >= -0.015
        and gap['ndcg@10'] >= -0.025
        and gap['map@100'] >= -0.025
        and not collapses
    )
    return {
        'decision': 'm31_query_side_pass' if pass_gate else 'm31_failed_gate',
        'best_source': best_source,
        'gap_to_teacher': gap,
        'dataset_collapses': collapses,
        'lodo': lodo_rows(best_source, results),
    }


def save_checkpoint(
    *,
    model: TextAtomEncoder,
    head: JointWeightHead,
    vocab: dict[str, int],
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    ensure_dir(args.output_dir)
    torch.save(
        {
            'config': checkpoint_config,
            'vocab': vocab,
            'state_dict': model.state_dict(),
            'm31_joint_weight_head_state': head.state_dict(),
            'm31': {
                'mode': 'joint_final_ranking_query_side',
                'teacher_run': args.teacher_run,
                'source_checkpoint': str(args.checkpoint),
                'freeze_query_encoder': args.freeze_query_encoder,
                'hard_bucket_weight_mode': args.hard_bucket_weight_mode,
                'hard_bucket_weight': args.hard_bucket_weight,
                'calibration_feature_mode': args.calibration_feature_mode,
                'calibration_feature_dim': calibration_feature_dim(args),
                'enable_df_gate': args.enable_df_gate,
                'content_high_df_feature_threshold': (
                    args.content_high_df_feature_threshold
                ),
                'topk_fanout_loss_weight': args.topk_fanout_loss_weight,
                'topk_fanout_active_dims': args.topk_fanout_active_dims,
                'broad_topk_fanout_multiplier': args.broad_topk_fanout_multiplier,
                'ordinary_topk_fanout_multiplier': (
                    args.ordinary_topk_fanout_multiplier
                ),
                'atom_utility_loss_weight': args.atom_utility_loss_weight,
                'atom_utility_top_dims': args.atom_utility_top_dims,
                'atom_utility_fanout_power': args.atom_utility_fanout_power,
                'atom_utility_qrel_mix': args.atom_utility_qrel_mix,
                'atom_utility_teacher_prior': args.atom_utility_teacher_prior,
                'atom_utility_temperature': args.atom_utility_temperature,
                'atom_utility_support_temperature': (
                    args.atom_utility_support_temperature
                ),
                'broad_atom_utility_multiplier': (
                    args.broad_atom_utility_multiplier
                ),
                'ordinary_atom_utility_multiplier': (
                    args.ordinary_atom_utility_multiplier
                ),
                'atom_utility_restrict_teacher_dims': (
                    args.atom_utility_restrict_teacher_dims
                ),
                'export_active_dims': args.export_active_dims,
                'export_pool_active_dims': args.export_pool_active_dims,
                'export_fanout_power': args.export_fanout_power,
                'train_exported_query_scoring': args.train_exported_query_scoring,
            },
        },
        args.output_dir / 'm31_joint_final_ranking_student.pt',
    )


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M31 Joint Final-Ranking Query-Side Training',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `decision`: `{payload['decision']['decision']}`",
        f"- `best_source`: `{payload['decision']['best_source']}`",
        f"- `freeze_query_encoder`: `{payload['config']['freeze_query_encoder']}`",
        '',
        '## Data Scope',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| Train datasets | {payload['train_data_scope']['datasets']} |",
        f"| Train documents | {payload['train_data_scope']['documents']} |",
        f"| Train queries | {payload['train_data_scope']['queries']} |",
        f"| Train qrel pairs | {payload['train_data_scope']['qrel_pairs']} |",
        f"| Eval datasets | {payload['eval_data_scope']['datasets']} |",
        f"| Eval documents | {payload['eval_data_scope']['documents']} |",
        f"| Eval queries | {payload['eval_data_scope']['queries']} |",
        f"| Eval qrel pairs | {payload['eval_data_scope']['qrel_pairs']} |",
        '',
        '## Hard-Bucket Reweighting',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| Mode | `{payload['config']['hard_bucket_weight_mode']}` |",
        f"| Weight | {payload['config']['hard_bucket_weight']:.2f} |",
        f"| Weighted examples | "
        f"{payload['training']['hard_bucket_summary']['weighted_examples']} |",
        f"| Weighted fraction | "
        f"{payload['training']['hard_bucket_summary']['weighted_fraction']:.4f} |",
        f"| Mean example weight | "
        f"{payload['training']['hard_bucket_summary']['mean_weight']:.4f} |",
        '',
        '## Payload Allocation',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| Export active dims | {payload['config']['export_active_dims']} |",
        f"| Export pool active dims | "
        f"{payload['config']['export_pool_active_dims']} |",
        f"| Export fanout power | "
        f"{payload['config']['export_fanout_power']:.2f} |",
        f"| Content high-DF feature threshold | "
        f"{payload['config']['content_high_df_feature_threshold']:.2f} |",
        '',
        '## Full15 Mean Quality',
        '',
        '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(payload['means'].items()):
        lines.append(
            f'| `{source}` | {row["recall@100"]:.4f} | '
            f'{row["mrr@20"]:.4f} | {row["ndcg@10"]:.4f} | '
            f'{row["map@100"]:.4f} |'
        )
    lines.extend(
        [
            '',
            '## Physical Cost',
            '',
            '| Source | Candidate docs | BM25 postings | SAE postings |',
            '| --- | ---: | ---: | ---: |',
        ]
    )
    for source, row in sorted(payload['physical_means'].items()):
        lines.append(
            f'| `{source}` | {row["candidate_docs"]:.1f} | '
            f'{row["bm25_postings"]:.1f} | {row["sae_postings"]:.1f} |'
        )
    lines.extend(
        [
            '',
            '## Collapse Table',
            '',
            '| Dataset | Metric | Delta vs teacher | Candidate | Teacher |',
            '| --- | --- | ---: | ---: | ---: |',
        ]
    )
    for row in payload['decision']['dataset_collapses']:
        lines.append(
            f'| `{row["dataset"]}` | `{row["metric"]}` | '
            f'{row["delta_vs_teacher"]:.4f} | {row["candidate"]:.4f} | '
            f'{row["teacher"]:.4f} |'
        )
    lines.extend(
        [
            '',
            '## LODO Sensitivity',
            '',
            '| Heldout | Recall@100 | NDCG@10 | MAP@100 |',
            '| --- | ---: | ---: | ---: |',
        ]
    )
    for row in payload['decision']['lodo']:
        metrics = row['heldout_metrics']
        lines.append(
            f'| `{row["heldout"]}` | {metrics["recall@100"]:.4f} | '
            f'{metrics["ndcg@10"]:.4f} | {metrics["map@100"]:.4f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def data_scope(contexts: dict[str, DatasetContext]) -> dict[str, int]:
    return {
        'datasets': len(contexts),
        'documents': sum(len(context.documents) for context in contexts.values()),
        'queries': sum(len(context.queries) for context in contexts.values()),
        'qrel_pairs': sum(
            len(qrel)
            for context in contexts.values()
            for qrel in context.quality_qrels.values()
        ),
    }


def args_with_data_root(args: argparse.Namespace, data_root: Path) -> argparse.Namespace:
    values = vars(args).copy()
    values['data_root'] = data_root
    return argparse.Namespace(**values)


def progress(message: str) -> None:
    print(f'[m31] {message}', flush=True)


def apply_model_overrides(
    config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    output = dict(config)
    if args.model_encoder_mode:
        output['encoder_mode'] = args.model_encoder_mode
    if args.model_transformer_layers > 0:
        output['transformer_layers'] = args.model_transformer_layers
    if args.model_transformer_heads > 0:
        output['transformer_heads'] = args.model_transformer_heads
    if args.model_dropout >= 0.0:
        output['dropout'] = args.model_dropout
    return output


def load_model_for_training(
    *,
    checkpoint_path: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[TextAtomEncoder, dict[str, int], dict[str, Any], dict[str, Any]]:
    has_overrides = bool(
        args.model_encoder_mode
        or args.model_transformer_layers > 0
        or args.model_transformer_heads > 0
        or args.model_dropout >= 0.0
    )
    if not has_overrides and not args.partial_checkpoint_load:
        model, vocab, config = load_checkpoint(checkpoint_path, device=device)
        return model, vocab, config, {
            'mode': 'strict',
            'loaded_tensors': None,
            'skipped_tensors': None,
        }

    payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    base_config = dict(payload['config'])
    config = apply_model_overrides(base_config, args)
    model = TextAtomEncoder(
        vocab_size=int(config['vocab_size']),
        hidden_dim=int(config['hidden_dim']),
        latent_dims=int(config['latent_dims']),
        value_scale=float(config['value_scale']),
        encoder_mode=str(config['encoder_mode']),
        transformer_layers=int(config.get('transformer_layers', 1)),
        transformer_heads=int(config.get('transformer_heads', 4)),
        dropout=float(config.get('dropout', 0.1)),
        max_tokens=int(config['max_tokens']),
    ).to(device)
    state = payload['state_dict']
    if not args.partial_checkpoint_load:
        model.load_state_dict(state)
        return model, payload['vocab'], config, {
            'mode': 'strict_with_overrides',
            'loaded_tensors': len(state),
            'skipped_tensors': 0,
        }

    current = model.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and tuple(current[key].shape) == tuple(value.shape)
    }
    skipped = sorted(set(state) - set(compatible))
    model.load_state_dict(compatible, strict=False)
    return model, payload['vocab'], config, {
        'mode': 'partial',
        'base_encoder_mode': base_config.get('encoder_mode'),
        'effective_encoder_mode': config.get('encoder_mode'),
        'loaded_tensors': len(compatible),
        'skipped_tensors': len(skipped),
        'skipped_tensor_sample': skipped[:20],
    }


def load_weight_head_for_training(
    *,
    checkpoint_path: Path,
    head: JointWeightHead,
    device: torch.device,
) -> dict[str, Any]:
    payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    state = payload.get('m31_joint_weight_head_state')
    if state is None:
        return {'mode': 'fresh', 'reason': 'checkpoint_has_no_m31_head'}
    try:
        head.load_state_dict(state)
    except RuntimeError as exc:
        return {
            'mode': 'fresh',
            'reason': 'shape_mismatch',
            'error': str(exc),
        }
    return {'mode': 'loaded', 'tensors': len(state)}


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    ensure_dir(args.output_dir)
    args.qrel_target_boost = 0.0
    args.query_input_prefix = ''
    args.query_style_prefixes = False
    args.bm25_weight = args.base_bm25_scale
    device = torch.device(args.device)
    model, vocab, checkpoint_config, checkpoint_load = load_model_for_training(
        checkpoint_path=args.checkpoint,
        args=args,
        device=device,
    )
    head = JointWeightHead(feature_dim=calibration_feature_dim(args)).to(device)
    head_load = load_weight_head_for_training(
        checkpoint_path=args.checkpoint,
        head=head,
        device=device,
    )
    train_data_root = args.train_data_root or args.data_root
    eval_data_root = args.eval_data_root or args.data_root
    train_args = args_with_data_root(args, train_data_root)
    eval_args = args_with_data_root(args, eval_data_root)
    train_args.context_query_limit_per_dataset = args.train_query_limit_per_dataset
    eval_args.context_query_limit_per_dataset = 0
    train_datasets = args.train_datasets or args.datasets
    progress(f'loading {len(train_datasets)} train contexts')
    train_contexts = {}
    for dataset in train_datasets:
        started = time.perf_counter()
        train_contexts[dataset] = build_context(dataset=dataset, args=train_args)
        context = train_contexts[dataset]
        progress(
            f'train context {dataset}: docs={len(context.documents)} '
            f'queries={len(context.queries)} '
            f'elapsed={time.perf_counter() - started:.1f}s'
        )
    progress(f'loading {len(args.datasets)} eval contexts')
    eval_contexts = {}
    for dataset in args.datasets:
        started = time.perf_counter()
        eval_contexts[dataset] = build_context(dataset=dataset, args=eval_args)
        context = eval_contexts[dataset]
        progress(
            f'eval context {dataset}: docs={len(context.documents)} '
            f'queries={len(context.queries)} '
            f'elapsed={time.perf_counter() - started:.1f}s'
        )
    examples: list[Any] = []
    for dataset in train_datasets:
        started = time.perf_counter()
        current = current_student_rankings(
            context=train_contexts[dataset],
            args=train_args,
        )
        rows = build_examples(
            context=train_contexts[dataset],
            current_student=current,
            args=train_args,
        )
        if args.train_query_limit_per_dataset > 0:
            dataset_rng = random.Random(args.seed + sum(ord(ch) for ch in dataset))
            dataset_rng.shuffle(rows)
            rows = rows[: args.train_query_limit_per_dataset]
        examples.extend(rows)
        progress(
            f'examples {dataset}: rows={len(rows)} '
            f'elapsed={time.perf_counter() - started:.1f}s'
        )
    if args.train_query_limit > 0:
        examples = examples[: args.train_query_limit]
    progress(f'training examples={len(examples)}')
    aim_run = make_aim_run(
        args=args,
        run_kind='m31_joint_final_ranking_train',
        hparams={
            'datasets': args.datasets,
            'train_datasets': train_datasets,
            'train_data_root': str(train_data_root),
            'eval_data_root': str(eval_data_root),
            'examples': len(examples),
            'train_query_limit_per_dataset': args.train_query_limit_per_dataset,
            'epochs': args.epochs,
            'checkpoint': str(args.checkpoint),
        },
    )
    training = train_model(
        model=model,
        head=head,
        vocab=vocab,
        contexts=train_contexts,
        examples=examples,
        checkpoint_config=checkpoint_config,
        args=args,
        aim_run=aim_run,
    )
    save_checkpoint(
        model=model,
        head=head,
        vocab=vocab,
        checkpoint_config=checkpoint_config,
        args=args,
    )
    evaluation = evaluate(
        model=model,
        head=head,
        vocab=vocab,
        contexts=eval_contexts,
        checkpoint_config=checkpoint_config,
        args=eval_args,
    )
    decision = decide(
        means=evaluation['means'],
        results=evaluation['results'],
        collapse_aware=args.collapse_aware_selection,
    )
    if aim_run is not None:
        best_source = decision.get('best_source')
        if best_source and best_source in evaluation['means']:
            track_aim_metrics(
                aim_run,
                {
                    f'eval_{key}': value
                    for key, value in evaluation['means'][best_source].items()
                },
                step=args.epochs,
                context={'phase': 'eval', 'source': best_source},
            )
        if best_source and best_source in evaluation['physical_means']:
            track_aim_metrics(
                aim_run,
                {
                    f'physical_{key}': value
                    for key, value in evaluation['physical_means'][best_source].items()
                },
                step=args.epochs,
                context={'phase': 'eval', 'source': best_source},
            )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'datasets': args.datasets,
            'train_datasets': train_datasets,
            'train_data_root': str(train_data_root),
            'eval_data_root': str(eval_data_root),
            'teacher_run': args.teacher_run,
            'checkpoint': str(args.checkpoint),
            'checkpoint_load': checkpoint_load,
            'head_load': head_load,
            'model_encoder_mode': checkpoint_config.get('encoder_mode'),
            'model_transformer_layers': checkpoint_config.get('transformer_layers'),
            'model_transformer_heads': checkpoint_config.get('transformer_heads'),
            'freeze_query_encoder': args.freeze_query_encoder,
            'collapse_aware_selection': args.collapse_aware_selection,
            'epochs': args.epochs,
            'train_query_limit_per_dataset': args.train_query_limit_per_dataset,
            'bm25_preserve_weight': args.bm25_preserve_weight,
            'qrel_loss_weight': args.qrel_loss_weight,
            'fanout_loss_weight': args.fanout_loss_weight,
            'topk_fanout_loss_weight': args.topk_fanout_loss_weight,
            'topk_fanout_active_dims': args.topk_fanout_active_dims,
            'broad_topk_fanout_multiplier': args.broad_topk_fanout_multiplier,
            'ordinary_topk_fanout_multiplier': (
                args.ordinary_topk_fanout_multiplier
            ),
            'atom_utility_loss_weight': args.atom_utility_loss_weight,
            'atom_utility_top_dims': args.atom_utility_top_dims,
            'atom_utility_fanout_power': args.atom_utility_fanout_power,
            'atom_utility_qrel_mix': args.atom_utility_qrel_mix,
            'atom_utility_teacher_prior': args.atom_utility_teacher_prior,
            'atom_utility_temperature': args.atom_utility_temperature,
            'atom_utility_support_temperature': (
                args.atom_utility_support_temperature
            ),
            'broad_atom_utility_multiplier': args.broad_atom_utility_multiplier,
            'ordinary_atom_utility_multiplier': (
                args.ordinary_atom_utility_multiplier
            ),
            'atom_utility_restrict_teacher_dims': (
                args.atom_utility_restrict_teacher_dims
            ),
            'export_active_dims': args.export_active_dims,
            'export_pool_active_dims': args.export_pool_active_dims,
            'export_fanout_power': args.export_fanout_power,
            'train_exported_query_scoring': args.train_exported_query_scoring,
            'calibration_feature_mode': args.calibration_feature_mode,
            'calibration_feature_dim': calibration_feature_dim(args),
            'broad_scale_guard_weight': args.broad_scale_guard_weight,
            'broad_sae_scale_target': args.broad_sae_scale_target,
            'enable_df_gate': args.enable_df_gate,
            'df_gate_low_sae_weight': args.df_gate_low_sae_weight,
            'df_gate_high_sae_weight': args.df_gate_high_sae_weight,
            'df_gate_content_mean_df_threshold': (
                args.df_gate_content_mean_df_threshold
            ),
                'df_gate_content_high_share_threshold': (
                    args.df_gate_content_high_share_threshold
                ),
                'content_high_df_feature_threshold': (
                    args.content_high_df_feature_threshold
                ),
                'hard_bucket_weight_mode': args.hard_bucket_weight_mode,
            'hard_bucket_weight': args.hard_bucket_weight,
            'hard_bucket_high_df_threshold': args.hard_bucket_high_df_threshold,
            'hard_bucket_many_positive_threshold': (
                args.hard_bucket_many_positive_threshold
            ),
            'hard_bucket_teacher_advantage_threshold': (
                args.hard_bucket_teacher_advantage_threshold
            ),
        },
        'data_scope': data_scope(eval_contexts),
        'train_data_scope': data_scope(train_contexts),
        'eval_data_scope': data_scope(eval_contexts),
        'training': training,
        'decision': decision,
        'means': evaluation['means'],
        'physical_means': evaluation['physical_means'],
        'results': evaluation['results'],
    }
    write_json(args.output_dir / 'm31_joint_final_ranking_train.json', payload)
    render_markdown(payload, args.output_dir / 'm31_joint_final_ranking_train.md')
    if aim_run is not None:
        aim_run['output_dir'] = str(args.output_dir)
        aim_run['decision'] = decision
        aim_run['final_loss'] = training.get('final_loss')
    close_aim_run(aim_run)
    print(f'wrote M31 joint final-ranking -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
