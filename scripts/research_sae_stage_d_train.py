#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import random
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from diffsae import AdaptiveTopKSAE, DifferentiableSparseRetriever, SparseDotConfig
from diffsae.losses import topk_recall_loss


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_common import write_json  # noqa: E402
from research_sae_m109_diffsae_aligned_train import rank_metrics  # noqa: E402


DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/ii42-m160a-stage-d-d1-v1')


@dataclass
class StageDBank:
    name: str
    query_embeddings: torch.Tensor
    doc_embeddings: torch.Tensor
    labels: torch.Tensor
    bm25_scores: torch.Tensor
    sae_base_scores: torch.Tensor
    base_sae_ranks: torch.Tensor
    boundary_negatives: torch.Tensor
    atom_margin_negatives: torch.Tensor
    rank80_150_negatives: torch.Tensor
    rank101_150_negatives: torch.Tensor
    rank80_192_negatives: torch.Tensor
    buckets: list[str]
    fragile_rows: torch.Tensor
    row_weights: torch.Tensor
    row_ids: list[str]
    query_ids: list[str]
    kept_rows: int
    dropped_rows: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Stage-D shared SAE fine-tune on SAE-C7 candidate rows.',
    )
    parser.add_argument('--train-root', type=Path, required=True)
    parser.add_argument('--eval-root', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--run-name', default='ii42-m160a-stage-d-d1-v1')
    parser.add_argument('--candidate-k', type=int, default=192)
    parser.add_argument('--n-features', type=int, default=16384)
    parser.add_argument('--feature-k', type=int, default=96)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--steps', type=int, default=9000)
    parser.add_argument('--st-after', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--eval-batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=5.0e-5)
    parser.add_argument('--loss-sae-ce', type=float, default=1.0)
    parser.add_argument('--loss-boundary', type=float, default=0.0)
    parser.add_argument('--loss-recall', type=float, default=0.2)
    parser.add_argument('--loss-atom-margin', type=float, default=0.0)
    parser.add_argument('--loss-noharm', type=float, default=0.2)
    parser.add_argument('--loss-base-rank-distill-good', type=float, default=0.0)
    parser.add_argument('--loss-pos-retention', type=float, default=0.0)
    parser.add_argument('--loss-intruder-no-increase', type=float, default=0.0)
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--boundary-margin', type=float, default=0.05)
    parser.add_argument('--atom-margin', type=float, default=0.05)
    parser.add_argument('--noharm-margin', type=float, default=0.05)
    parser.add_argument('--base-rank-distill-margin', type=float, default=0.0)
    parser.add_argument('--pos-retention-margin', type=float, default=0.0)
    parser.add_argument('--intruder-no-increase-tolerance', type=float, default=0.02)
    parser.add_argument('--compressible-1000-weight', type=float, default=0.4)
    parser.add_argument('--initial-sae-scale', type=float, default=1.0)
    parser.add_argument('--initial-bm25-scale', type=float, default=0.45)
    parser.add_argument('--seed', type=int, default=20260609)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--save-checkpoint-steps', default='1000,3000,6000,9000')
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument(
        '--fragile-query-ids',
        type=Path,
        default=None,
        help=(
            'Optional text/JSON/Stage-D taxonomy file used to mark fragile '
            'already-good rows for Stage-D3 noharm.'
        ),
    )
    parser.add_argument(
        '--fragile-query-id',
        action='append',
        default=[],
        help='Additional query id to mark as fragile. May be repeated.',
    )
    parser.add_argument(
        '--fragile-query-ids-mode',
        choices=['plain', 'stable_lost', 'lost_good', 'both'],
        default='both',
    )
    parser.add_argument(
        '--fragile-auto-boundary-good',
        action='store_true',
        help=(
            'Also mark already_good rows as fragile when their best positive '
            'D0 SAE rank is inside --fragile-base-rank-min/max.'
        ),
    )
    parser.add_argument('--fragile-base-rank-min', type=int, default=80)
    parser.add_argument('--fragile-base-rank-max', type=int, default=100)
    parser.add_argument(
        '--boundary-negatives',
        choices=['rank1_100', 'rank80_150', 'rank101_150', 'rank80_192'],
        default='rank1_100',
    )
    parser.add_argument(
        '--noharm-negatives',
        choices=['rank1_100', 'rank80_150', 'rank101_150', 'rank80_192'],
        default='rank1_100',
    )
    parser.add_argument(
        '--base-rank-distill-negatives',
        choices=['rank1_100', 'rank80_150', 'rank101_150', 'rank80_192'],
        default='rank1_100',
    )
    parser.add_argument(
        '--intruder-no-increase-negatives',
        choices=['rank1_100', 'rank80_150', 'rank101_150', 'rank80_192'],
        default='rank80_150',
    )
    parser.add_argument(
        '--noharm-row-mode',
        choices=['already_good', 'fragile_already_good', 'fragile_or_already_good'],
        default='already_good',
    )
    parser.add_argument(
        '--base-rank-distill-row-mode',
        choices=['already_good', 'fragile_already_good', 'fragile_or_already_good'],
        default='already_good',
    )
    parser.add_argument(
        '--pos-retention-row-mode',
        choices=['already_good', 'fragile_already_good', 'fragile_or_already_good'],
        default='fragile_already_good',
    )
    parser.add_argument(
        '--intruder-no-increase-row-mode',
        choices=['already_good', 'fragile_already_good', 'fragile_or_already_good'],
        default='fragile_already_good',
    )
    parser.add_argument(
        '--sampling-mode',
        choices=['uniform', 'stage_d', 'stage_d1', 'stage_d3', 'stage_d3_safe'],
        default='stage_d',
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_fragile_query_ids(
    path: Path | None,
    *,
    mode: str,
    explicit_ids: Sequence[str],
) -> set[str]:
    output = {str(query_id) for query_id in explicit_ids if str(query_id)}
    if path is None:
        return output
    if not path.exists():
        raise FileNotFoundError(f'fragile query id file not found: {path}')

    text = path.read_text(encoding='utf-8').strip()
    if not text:
        return output

    if mode == 'plain':
        for line in text.splitlines():
            value = line.strip()
            if value and not value.startswith('#'):
                output.add(value)
        return output

    payload = json.loads(text)
    if mode in {'stable_lost', 'both'}:
        for item in payload.get('stable_lost_queries') or []:
            if isinstance(item, (list, tuple)) and item:
                output.add(str(item[0]))
            elif isinstance(item, dict) and item.get('query_id'):
                output.add(str(item['query_id']))
    if mode in {'lost_good', 'both'}:
        for run in (payload.get('runs') or {}).values():
            for row in run.get('lost_good_rows') or []:
                query_id = row.get('query_id')
                if query_id:
                    output.add(str(query_id))
    return output


def load_embedding_map(path: Path, ids: set[str]) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            row_id = str(row['id'])
            if row_id not in ids:
                continue
            embedding = row.get('embedding')
            if embedding:
                output[row_id] = torch.tensor(embedding, dtype=torch.float32)
    return output


def load_bank(
    root: Path,
    *,
    name: str,
    candidate_k: int,
    max_rows: int,
    seed: int,
    fragile_query_ids: set[str],
    fragile_auto_boundary_good: bool,
    fragile_base_rank_min: int,
    fragile_base_rank_max: int,
) -> StageDBank:
    raw_rows = read_jsonl(root / 'candidate_rows.jsonl')
    rng = random.Random(seed)
    rng.shuffle(raw_rows)
    if max_rows > 0:
        raw_rows = raw_rows[:max_rows]

    query_ids = {str(row['query_id']) for row in raw_rows}
    doc_ids = {
        str(doc_id)
        for row in raw_rows
        for doc_id in row.get('candidate_doc_ids', ())[:candidate_k]
    }
    query_by_id = load_embedding_map(root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(root / 'documents.jsonl', doc_ids)

    query_embeddings: list[torch.Tensor] = []
    doc_embeddings: list[torch.Tensor] = []
    labels: list[list[float]] = []
    bm25_scores: list[list[float]] = []
    sae_base_scores: list[list[float]] = []
    base_sae_ranks: list[list[int]] = []
    boundary_negatives: list[list[float]] = []
    atom_margin_negatives: list[list[float]] = []
    rank80_150_negatives: list[list[float]] = []
    rank101_150_negatives: list[list[float]] = []
    rank80_192_negatives: list[list[float]] = []
    buckets: list[str] = []
    fragile_rows: list[bool] = []
    row_weights: list[float] = []
    row_ids: list[str] = []
    kept_query_ids: list[str] = []
    dropped = {
        'no_positive': 0,
        'short_candidates': 0,
        'missing_query_embedding': 0,
        'missing_doc_embedding': 0,
        'rank_length_mismatch': 0,
    }

    for row in raw_rows:
        row_doc_ids = [str(doc_id) for doc_id in row.get('candidate_doc_ids', ())]
        if len(row_doc_ids) < candidate_k:
            dropped['short_candidates'] += 1
            continue
        row_doc_ids = row_doc_ids[:candidate_k]
        row_labels = [float(value) for value in row.get('labels', ())[:candidate_k]]
        if len(row_labels) < candidate_k or not any(value > 0.0 for value in row_labels):
            dropped['no_positive'] += 1
            continue
        ranks = [int(value) for value in row.get('sae_base_ranks', ())[:candidate_k]]
        if len(ranks) < candidate_k:
            dropped['rank_length_mismatch'] += 1
            continue
        query_id = str(row['query_id'])
        query_embedding = query_by_id.get(query_id)
        if query_embedding is None:
            dropped['missing_query_embedding'] += 1
            continue
        missing = [doc_id for doc_id in row_doc_ids if doc_id not in doc_by_id]
        if missing:
            dropped['missing_doc_embedding'] += 1
            continue

        query_embeddings.append(query_embedding)
        doc_embeddings.append(torch.stack([doc_by_id[doc_id] for doc_id in row_doc_ids]))
        labels.append(row_labels)
        bm25_scores.append(
            [float(value) for value in row.get('bm25_scores', [0.0] * candidate_k)[:candidate_k]],
        )
        sae_base_scores.append(
            [
                float(value)
                for value in row.get('sae_base_scores', [0.0] * candidate_k)[:candidate_k]
            ],
        )
        base_sae_ranks.append(ranks)
        boundary_negatives.append(
            [
                1.0 if label <= 0.0 and 1 <= rank <= 100 else 0.0
                for label, rank in zip(row_labels, ranks)
            ],
        )
        atom_margin_negatives.append(
            [
                1.0 if label <= 0.0 and 1 <= rank <= 100 else 0.0
                for label, rank in zip(row_labels, ranks)
            ],
        )
        rank80_150_negatives.append(
            [
                1.0 if label <= 0.0 and 80 <= rank <= 150 else 0.0
                for label, rank in zip(row_labels, ranks)
            ],
        )
        rank101_150_negatives.append(
            [
                1.0 if label <= 0.0 and 101 <= rank <= 150 else 0.0
                for label, rank in zip(row_labels, ranks)
            ],
        )
        rank80_192_negatives.append(
            [
                1.0 if label <= 0.0 and 80 <= rank <= candidate_k else 0.0
                for label, rank in zip(row_labels, ranks)
            ],
        )
        bucket = str(row.get('row_category') or 'unknown')
        positive_ranks = [
            rank for label, rank in zip(row_labels, ranks)
            if label > 0.0 and rank > 0
        ]
        best_positive_rank = min(positive_ranks) if positive_ranks else None
        auto_fragile = (
            fragile_auto_boundary_good
            and bucket == 'already_good'
            and best_positive_rank is not None
            and fragile_base_rank_min <= best_positive_rank <= fragile_base_rank_max
        )
        buckets.append(bucket)
        fragile_rows.append(query_id in fragile_query_ids or auto_fragile)
        row_weights.append(max(0.0, float(row.get('row_weight') or 1.0)))
        row_ids.append(str(row.get('id') or len(row_ids)))
        kept_query_ids.append(query_id)

    if not query_embeddings:
        raise ValueError(f'no usable Stage-D rows loaded from {root}')

    return StageDBank(
        name=name,
        query_embeddings=torch.stack(query_embeddings),
        doc_embeddings=torch.stack(doc_embeddings),
        labels=torch.tensor(labels, dtype=torch.float32),
        bm25_scores=torch.tensor(bm25_scores, dtype=torch.float32),
        sae_base_scores=torch.tensor(sae_base_scores, dtype=torch.float32),
        base_sae_ranks=torch.tensor(base_sae_ranks, dtype=torch.long),
        boundary_negatives=torch.tensor(boundary_negatives, dtype=torch.float32),
        atom_margin_negatives=torch.tensor(atom_margin_negatives, dtype=torch.float32),
        rank80_150_negatives=torch.tensor(rank80_150_negatives, dtype=torch.float32),
        rank101_150_negatives=torch.tensor(rank101_150_negatives, dtype=torch.float32),
        rank80_192_negatives=torch.tensor(rank80_192_negatives, dtype=torch.float32),
        buckets=buckets,
        fragile_rows=torch.tensor(fragile_rows, dtype=torch.bool),
        row_weights=torch.tensor(row_weights, dtype=torch.float32),
        row_ids=row_ids,
        query_ids=kept_query_ids,
        kept_rows=len(row_ids),
        dropped_rows=dropped,
    )


def summarize_bank(bank: StageDBank) -> dict[str, Any]:
    return {
        'bucket_counts': dict(Counter(bank.buckets)),
        'candidate_k': int(bank.labels.shape[1]),
        'd_model': int(bank.query_embeddings.shape[1]),
        'dropped_rows': bank.dropped_rows,
        'fragile_rows': int(bank.fragile_rows.sum().item()),
        'kept_rows': bank.kept_rows,
        'row_weight_max': float(bank.row_weights.max()),
        'row_weight_mean': float(bank.row_weights.mean()),
        'row_weight_min': float(bank.row_weights.min()),
    }


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def build_retriever(
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> DifferentiableSparseRetriever:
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
    retriever.to(device)
    return retriever


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    lo = scores.amin(dim=-1, keepdim=True)
    hi = scores.amax(dim=-1, keepdim=True)
    return (scores - lo) / (hi - lo).clamp_min(1.0e-8)


def fused_scores(
    sae_scores: torch.Tensor,
    bm25_scores: torch.Tensor,
    *,
    sae_weight: float,
    bm25_weight: float,
) -> torch.Tensor:
    return float(sae_weight) * row_minmax(sae_scores) + float(bm25_weight) * row_minmax(
        bm25_scores,
    )


def stage_d_multi_ce(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    relevant = labels.to(dtype=torch.bool, device=scores.device)
    logits = scores / temperature
    pos_logits = logits.masked_fill(~relevant, torch.finfo(logits.dtype).min)
    return -(torch.logsumexp(pos_logits, dim=-1) - torch.logsumexp(logits, dim=-1)).mean()


def weighted_pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    neg_mask: torch.Tensor,
    row_mask: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    labels = labels.to(dtype=torch.bool, device=scores.device)
    neg_mask = neg_mask.to(dtype=torch.bool, device=scores.device)
    row_mask = row_mask.to(dtype=torch.bool, device=scores.device)
    valid = row_mask & labels.any(dim=-1) & neg_mask.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_labels = labels[valid]
    valid_neg = neg_mask[valid]
    pos_anchor = torch.logsumexp(
        valid_scores.masked_fill(~valid_labels, -1.0e9),
        dim=-1,
    )
    neg_scores = valid_scores.masked_fill(~valid_neg, -1.0e9)
    pair_loss = F.softplus(float(margin) - (pos_anchor.unsqueeze(-1) - neg_scores))
    pair_loss = pair_loss * valid_neg.float()
    row_loss = pair_loss.sum(dim=-1) / valid_neg.float().sum(dim=-1).clamp_min(1.0)
    weights = row_weight[valid].to(device=scores.device, dtype=scores.dtype)
    return (row_loss * weights).sum() / weights.sum().clamp_min(1.0)


def base_margin_preservation_loss(
    scores: torch.Tensor,
    base_scores: torch.Tensor,
    labels: torch.Tensor,
    neg_mask: torch.Tensor,
    row_mask: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    labels = labels.to(dtype=torch.bool, device=scores.device)
    neg_mask = neg_mask.to(dtype=torch.bool, device=scores.device)
    row_mask = row_mask.to(dtype=torch.bool, device=scores.device)
    base_scores = base_scores.to(device=scores.device, dtype=scores.dtype)
    valid = row_mask & labels.any(dim=-1) & neg_mask.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_base = base_scores[valid]
    valid_labels = labels[valid]
    valid_neg = neg_mask[valid]

    base_pos = torch.logsumexp(
        valid_base.masked_fill(~valid_labels, -1.0e9),
        dim=-1,
    )
    new_pos = torch.logsumexp(
        valid_scores.masked_fill(~valid_labels, -1.0e9),
        dim=-1,
    )
    base_neg = valid_base.masked_fill(~valid_neg, -1.0e9)
    new_neg = valid_scores.masked_fill(~valid_neg, -1.0e9)
    base_margin = base_pos.unsqueeze(-1) - base_neg
    new_margin = new_pos.unsqueeze(-1) - new_neg
    pair_loss = F.relu(base_margin - new_margin + float(margin)) * valid_neg.float()
    row_loss = pair_loss.sum(dim=-1) / valid_neg.float().sum(dim=-1).clamp_min(1.0)
    weights = row_weight[valid].to(device=scores.device, dtype=scores.dtype)
    return (row_loss * weights).sum() / weights.sum().clamp_min(1.0)


def positive_retention_loss(
    scores: torch.Tensor,
    base_scores: torch.Tensor,
    labels: torch.Tensor,
    row_mask: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    labels = labels.to(dtype=torch.bool, device=scores.device)
    row_mask = row_mask.to(dtype=torch.bool, device=scores.device)
    base_scores = base_scores.to(device=scores.device, dtype=scores.dtype)
    valid = row_mask & labels.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_base = base_scores[valid]
    valid_labels = labels[valid]
    base_pos = torch.logsumexp(
        valid_base.masked_fill(~valid_labels, -1.0e9),
        dim=-1,
    )
    new_pos = torch.logsumexp(
        valid_scores.masked_fill(~valid_labels, -1.0e9),
        dim=-1,
    )
    row_loss = F.relu(base_pos - new_pos + float(margin))
    weights = row_weight[valid].to(device=scores.device, dtype=scores.dtype)
    return (row_loss * weights).sum() / weights.sum().clamp_min(1.0)


def intruder_no_increase_loss(
    scores: torch.Tensor,
    base_scores: torch.Tensor,
    neg_mask: torch.Tensor,
    row_mask: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    tolerance: float,
) -> torch.Tensor:
    neg_mask = neg_mask.to(dtype=torch.bool, device=scores.device)
    row_mask = row_mask.to(dtype=torch.bool, device=scores.device)
    base_scores = base_scores.to(device=scores.device, dtype=scores.dtype)
    valid = row_mask & neg_mask.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_base = base_scores[valid]
    valid_neg = neg_mask[valid]
    per_doc = F.relu(valid_scores - valid_base - float(tolerance)) * valid_neg.float()
    row_loss = per_doc.sum(dim=-1) / valid_neg.float().sum(dim=-1).clamp_min(1.0)
    weights = row_weight[valid].to(device=scores.device, dtype=scores.dtype)
    return (row_loss * weights).sum() / weights.sum().clamp_min(1.0)


def bucket_tensor(bank: StageDBank, wanted: set[str]) -> torch.Tensor:
    return torch.tensor([bucket in wanted for bucket in bank.buckets], dtype=torch.bool)


def boundary_bucket_weights(bank: StageDBank, args: argparse.Namespace) -> torch.Tensor:
    weights = []
    for bucket in bank.buckets:
        if bucket in {'compressible_200', 'compressible_500'}:
            weights.append(1.0)
        elif bucket == 'compressible_1000':
            weights.append(float(args.compressible_1000_weight))
        else:
            weights.append(0.0)
    return torch.tensor(weights, dtype=torch.float32)


def negative_mask(bank: StageDBank, name: str) -> torch.Tensor:
    if name == 'rank1_100':
        return bank.boundary_negatives
    if name == 'rank80_150':
        return bank.rank80_150_negatives
    if name == 'rank101_150':
        return bank.rank101_150_negatives
    if name == 'rank80_192':
        return bank.rank80_192_negatives
    raise ValueError(f'unknown negative mask: {name}')


def row_mode_mask(
    *,
    already_good_row: torch.Tensor,
    fragile_row: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode == 'already_good':
        return already_good_row
    if mode == 'fragile_already_good':
        return already_good_row & fragile_row
    if mode == 'fragile_or_already_good':
        return already_good_row | fragile_row
    raise ValueError(f'unknown row mode: {mode}')


def sample_positions(
    bank: StageDBank,
    *,
    batch_size: int,
    rng: random.Random,
    mode: str,
) -> torch.Tensor:
    if mode == 'uniform':
        return torch.randint(0, bank.kept_rows, (batch_size,), dtype=torch.long)

    by_bucket: dict[str, list[int]] = {}
    for index, bucket in enumerate(bank.buckets):
        by_bucket.setdefault(bucket, []).append(index)
    all_rows = list(range(bank.kept_rows))
    fragile_already_good = [
        index for index in all_rows
        if bank.buckets[index] == 'already_good' and bool(bank.fragile_rows[index])
    ]
    regular_already_good = [
        index for index in all_rows
        if bank.buckets[index] == 'already_good' and not bool(bank.fragile_rows[index])
    ]
    boundary_rows = [
        index for index in all_rows
        if bool(bank.rank80_150_negatives[index].sum() > 0)
    ]
    compressible_200_500 = (
        by_bucket.get('compressible_200', [])
        + by_bucket.get('compressible_500', [])
    )

    positions: list[int] = []
    for _ in range(batch_size):
        draw = rng.random()
        if mode == 'stage_d3':
            if draw < 0.40:
                group = compressible_200_500 or all_rows
            elif draw < 0.70:
                group = fragile_already_good or by_bucket.get('already_good') or all_rows
            elif draw < 0.90:
                group = boundary_rows or all_rows
            elif draw < 0.95:
                group = by_bucket.get('absent_1000') or all_rows
            else:
                group = regular_already_good or by_bucket.get('already_good') or all_rows
        elif mode == 'stage_d3_safe':
            if draw < 0.50:
                group = compressible_200_500 or all_rows
            elif draw < 0.85:
                group = fragile_already_good or by_bucket.get('already_good') or all_rows
            elif draw < 0.95:
                group = boundary_rows or all_rows
            else:
                group = regular_already_good or by_bucket.get('already_good') or all_rows
        elif mode == 'stage_d1':
            if draw < 0.40:
                sub = rng.random()
                if sub < 0.45:
                    group = by_bucket.get('compressible_200') or all_rows
                elif sub < 0.85:
                    group = by_bucket.get('compressible_500') or all_rows
                else:
                    group = by_bucket.get('compressible_1000') or all_rows
            elif draw < 0.75:
                group = by_bucket.get('already_good') or all_rows
            elif draw < 0.95:
                group = [
                    index for index in all_rows
                    if bool(bank.boundary_negatives[index].sum() > 0)
                ] or all_rows
            else:
                group = by_bucket.get('absent_1000') or all_rows
        elif draw < 0.50:
            sub = rng.random()
            if sub < 0.40:
                group = by_bucket.get('compressible_200') or all_rows
            elif sub < 0.80:
                group = by_bucket.get('compressible_500') or all_rows
            else:
                group = by_bucket.get('compressible_1000') or all_rows
        elif draw < 0.75:
            group = [
                index for index in all_rows
                if bool(bank.boundary_negatives[index].sum() > 0)
            ] or all_rows
        elif draw < 0.95:
            group = by_bucket.get('already_good') or all_rows
        else:
            group = by_bucket.get('absent_1000') or all_rows
        positions.append(rng.choice(group))
    return torch.tensor(positions, dtype=torch.long)


def evaluate_model(
    retriever: DifferentiableSparseRetriever,
    bank: StageDBank,
    rows: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    sae_weight: float,
    bm25_weight: float,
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
            final = fused_scores(
                out.scores,
                bm25,
                sae_weight=sae_weight,
                bm25_weight=bm25_weight,
            )
            sae_chunks.append(out.scores.detach().cpu())
            final_chunks.append(final.detach().cpu())
    retriever.train()
    labels = bank.labels[rows]
    return {
        'bm25_sae_model': rank_metrics(torch.cat(final_chunks, dim=0), labels, ks=(1, 5, 10, 20, 100)),
        'sae_model': rank_metrics(torch.cat(sae_chunks, dim=0), labels, ks=(1, 5, 10, 20, 100)),
    }


def evaluate_groups(
    retriever: DifferentiableSparseRetriever,
    bank: StageDBank,
    *,
    batch_size: int,
    device: torch.device,
    sae_weight: float,
    bm25_weight: float,
) -> dict[str, Any]:
    groups: dict[str, list[int]] = {'all': list(range(bank.kept_rows))}
    for index, bucket in enumerate(bank.buckets):
        groups.setdefault(f'bucket:{bucket}', []).append(index)
    output = {}
    for name, indices in groups.items():
        rows = torch.tensor(indices, dtype=torch.long)
        output[name] = {
            **evaluate_model(
                retriever,
                bank,
                rows,
                batch_size=batch_size,
                device=device,
                sae_weight=sae_weight,
                bm25_weight=bm25_weight,
            ),
            'rows': len(indices),
        }
    return output


def selection_metric(groups: dict[str, Any]) -> float:
    metrics = groups['all']['sae_model']
    return float(metrics.get('hit@20', 0.0)) + float(metrics.get('mrr@20', 0.0))


def parse_checkpoint_steps(raw: str) -> set[int]:
    steps = set()
    for part in raw.split(','):
        value = part.strip()
        if value:
            steps.add(int(value))
    return steps


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    retriever: DifferentiableSparseRetriever,
    event: dict[str, Any],
    train: StageDBank,
    eval_bank: StageDBank,
) -> dict[str, Any]:
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            'd_model': 1024,
            'fusion_bm25_mode': 'additive',
            'fusion_normalize_sae': True,
            'model_family': 'bm25sae',
            'score_fusion_bm25_weight': float(args.initial_bm25_scale),
            'score_fusion_sae_weight': float(args.initial_sae_scale),
            'stage': 'stage_d_shared_sae',
        },
    )
    return {
        'best_event': event,
        'config': config,
        'eval_summary': summarize_bank(eval_bank),
        'model': retriever.state_dict(),
        'train_summary': summarize_bank(train),
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rng = random.Random(args.seed)
    fragile_query_ids = load_fragile_query_ids(
        args.fragile_query_ids,
        mode=args.fragile_query_ids_mode,
        explicit_ids=args.fragile_query_id,
    )

    eval_root = args.eval_root or args.train_root
    train = load_bank(
        args.train_root,
        name='train',
        candidate_k=args.candidate_k,
        max_rows=args.max_train_rows,
        seed=args.seed,
        fragile_query_ids=fragile_query_ids,
        fragile_auto_boundary_good=args.fragile_auto_boundary_good,
        fragile_base_rank_min=args.fragile_base_rank_min,
        fragile_base_rank_max=args.fragile_base_rank_max,
    )
    eval_bank = load_bank(
        eval_root,
        name='eval',
        candidate_k=args.candidate_k,
        max_rows=args.max_eval_rows,
        seed=args.seed + 1,
        fragile_query_ids=fragile_query_ids,
        fragile_auto_boundary_good=args.fragile_auto_boundary_good,
        fragile_base_rank_min=args.fragile_base_rank_min,
        fragile_base_rank_max=args.fragile_base_rank_max,
    )
    retriever = build_retriever(args=args, device=device)
    optimizer = torch.optim.AdamW(
        retriever.parameters(),
        lr=args.lr,
        weight_decay=1.0e-4,
    )

    checkpoint_steps = parse_checkpoint_steps(args.save_checkpoint_steps)
    saved_step_checkpoints: dict[str, str] = {}
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    best_path = args.output_dir / 'bm25sae_stageb_best.pt'
    events_path = args.output_dir / 'events.jsonl'

    train_boundary_bucket_weight = boundary_bucket_weights(train, args)
    train_boundary_negatives = negative_mask(train, args.boundary_negatives)
    train_noharm_negatives = negative_mask(train, args.noharm_negatives)
    train_base_distill_negatives = negative_mask(
        train,
        args.base_rank_distill_negatives,
    )
    train_intruder_no_increase_negatives = negative_mask(
        train,
        args.intruder_no_increase_negatives,
    )
    eval_batch_size = args.eval_batch_size or args.batch_size

    with events_path.open('w', encoding='utf-8') as event_handle:
        for step in range(1, args.steps + 1):
            positions = sample_positions(
                train,
                batch_size=args.batch_size,
                rng=rng,
                mode=args.sampling_mode,
            )
            progress = step / max(1, args.steps)
            tau = 0.35 + (1.0 - 0.35) * (1.0 - progress)
            mode = 'soft' if step < args.st_after else 'straight_through'
            query = train.query_embeddings[positions].to(device)
            docs = train.doc_embeddings[positions].to(device)
            labels = train.labels[positions].to(device)
            base_scores = train.sae_base_scores[positions].to(device)
            boundary_neg = train_boundary_negatives[positions].to(device)
            noharm_neg = train_noharm_negatives[positions].to(device)
            base_distill_neg = train_base_distill_negatives[positions].to(device)
            intruder_no_increase_neg = train_intruder_no_increase_negatives[positions].to(device)
            atom_neg = train.atom_margin_negatives[positions].to(device)
            row_weight = train.row_weights[positions].to(device)
            boundary_row_weight = train_boundary_bucket_weight[positions].to(device)
            fragile_row = train.fragile_rows[positions].to(device)
            buckets = [train.buckets[int(index)] for index in positions.tolist()]
            compressible_row = torch.tensor(
                [
                    bucket in {'compressible_200', 'compressible_500', 'compressible_1000'}
                    for bucket in buckets
                ],
                dtype=torch.bool,
                device=device,
            )
            already_good_row = torch.tensor(
                [bucket == 'already_good' for bucket in buckets],
                dtype=torch.bool,
                device=device,
            )
            noharm_row = row_mode_mask(
                already_good_row=already_good_row,
                fragile_row=fragile_row,
                mode=args.noharm_row_mode,
            )
            base_distill_row = row_mode_mask(
                already_good_row=already_good_row,
                fragile_row=fragile_row,
                mode=args.base_rank_distill_row_mode,
            )
            pos_retention_row = row_mode_mask(
                already_good_row=already_good_row,
                fragile_row=fragile_row,
                mode=args.pos_retention_row_mode,
            )
            intruder_no_increase_row = row_mode_mask(
                already_good_row=already_good_row,
                fragile_row=fragile_row,
                mode=args.intruder_no_increase_row_mode,
            )

            out = retriever(
                query_emb=query,
                doc_embs=docs,
                feature_mode=mode,
                retrieval_mode=mode,
                tau_features=tau,
                tau_docs=tau,
            )
            loss_sae_ce = stage_d_multi_ce(
                out.scores,
                labels,
                temperature=args.ce_temperature,
            )
            loss_recall = topk_recall_loss(out.retrieval_mask, labels)
            loss_boundary = weighted_pairwise_loss(
                out.scores,
                labels,
                boundary_neg,
                compressible_row,
                boundary_row_weight,
                margin=args.boundary_margin,
            )
            q_norm = F.normalize(out.query.z, dim=-1, eps=1.0e-8)
            d_norm = F.normalize(out.docs.z, dim=-1, eps=1.0e-8)
            shared_contrib = (q_norm.unsqueeze(1) * d_norm).sum(dim=-1)
            loss_atom = weighted_pairwise_loss(
                shared_contrib,
                labels,
                atom_neg,
                compressible_row,
                boundary_row_weight,
                margin=args.atom_margin,
            )
            loss_noharm = weighted_pairwise_loss(
                out.scores,
                labels,
                noharm_neg,
                noharm_row,
                row_weight,
                margin=args.noharm_margin,
            )
            loss_base_distill = base_margin_preservation_loss(
                out.scores,
                base_scores,
                labels,
                base_distill_neg,
                base_distill_row,
                row_weight,
                margin=args.base_rank_distill_margin,
            )
            loss_pos_retention = positive_retention_loss(
                out.scores,
                base_scores,
                labels,
                pos_retention_row,
                row_weight,
                margin=args.pos_retention_margin,
            )
            loss_intruder_no_increase = intruder_no_increase_loss(
                out.scores,
                base_scores,
                intruder_no_increase_neg,
                intruder_no_increase_row,
                row_weight,
                tolerance=args.intruder_no_increase_tolerance,
            )
            loss = (
                args.loss_sae_ce * loss_sae_ce
                + args.loss_boundary * loss_boundary
                + args.loss_recall * loss_recall
                + args.loss_atom_margin * loss_atom
                + args.loss_noharm * loss_noharm
                + args.loss_base_rank_distill_good * loss_base_distill
                + args.loss_pos_retention * loss_pos_retention
                + args.loss_intruder_no_increase * loss_intruder_no_increase
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(retriever.parameters(), 1.0)
            optimizer.step()

            should_eval = (
                step == 1
                or step == args.steps
                or (args.eval_every > 0 and step % args.eval_every == 0)
            )
            if not should_eval:
                continue
            eval_groups = evaluate_groups(
                retriever,
                eval_bank,
                batch_size=eval_batch_size,
                device=device,
                sae_weight=args.initial_sae_scale,
                bm25_weight=args.initial_bm25_scale,
            )
            train_groups = evaluate_groups(
                retriever,
                train,
                batch_size=eval_batch_size,
                device=device,
                sae_weight=args.initial_sae_scale,
                bm25_weight=args.initial_bm25_scale,
            )
            metric = selection_metric(eval_groups)
            event = {
                'elapsed_seconds': time.perf_counter() - started,
                'event': 'eval',
                'loss': float(loss.detach().cpu()),
                'loss_atom_margin': float(loss_atom.detach().cpu()),
                'loss_base_rank_distill_good': float(loss_base_distill.detach().cpu()),
                'loss_boundary': float(loss_boundary.detach().cpu()),
                'loss_intruder_no_increase': float(
                    loss_intruder_no_increase.detach().cpu(),
                ),
                'loss_noharm': float(loss_noharm.detach().cpu()),
                'loss_pos_retention': float(loss_pos_retention.detach().cpu()),
                'loss_recall': float(loss_recall.detach().cpu()),
                'loss_sae_ce': float(loss_sae_ce.detach().cpu()),
                'mode': mode,
                'sampled_fragile_rows': int(fragile_row.sum().detach().cpu().item()),
                'sampled_intruder_no_increase_rows': int(
                    intruder_no_increase_row.sum().detach().cpu().item(),
                ),
                'sampled_noharm_rows': int(noharm_row.sum().detach().cpu().item()),
                'sampled_pos_retention_rows': int(
                    pos_retention_row.sum().detach().cpu().item(),
                ),
                'selection_metric': float(metric),
                'step': step,
                'tau': tau,
                'eval': eval_groups,
                'train': {'all': train_groups['all']},
            }
            event_handle.write(json.dumps(event, sort_keys=True) + '\n')
            event_handle.flush()
            print(json.dumps(event, sort_keys=True), flush=True)

            if step in checkpoint_steps:
                step_path = args.output_dir / f'bm25sae_stageb_step{step}.pt'
                torch.save(
                    checkpoint_payload(
                        args=args,
                        retriever=retriever,
                        event=event,
                        train=train,
                        eval_bank=eval_bank,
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
                        train=train,
                        eval_bank=eval_bank,
                    ),
                    best_path,
                )

    summary = {
        'best_event': best_event,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'elapsed_seconds': time.perf_counter() - started,
        'run_name': args.run_name,
        'saved_step_checkpoints': saved_step_checkpoints,
        'train_summary': summarize_bank(train),
        'eval_summary': summarize_bank(eval_bank),
    }
    write_json(args.output_dir / 'bm25sae_stageb_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
