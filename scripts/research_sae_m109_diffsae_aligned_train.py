#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from diffsae import (
    AdaptiveTopKSAE,
    DifferentiableSparseRetriever,
    RetrievalTrainingWeights,
    SparseDotConfig,
    retrieval_training_step,
)
from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import write_json


DEFAULT_TRAIN_ROOT = Path(
    '/home/huoju/leask/runs/m107-m81-fulltrain-m96-materialized'
    '/m21_payload_root/m107_m81_fulltrain',
)
DEFAULT_EVAL_ROOT = Path(
    '/home/huoju/leask/runs/m97-stage-a-validation-v2'
    '/m21_payload_root/m97_stage_a_eval',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m109-diffsae-aligned-train-v0',
)


@dataclass
class IndexedDocEmbeddingRows:
    unique_embeddings: torch.Tensor
    row_doc_indices: torch.Tensor

    def __getitem__(self, index: Any) -> torch.Tensor:
        return self.unique_embeddings[self.row_doc_indices[index]]


@dataclass
class CandidateBank:
    name: str
    query_embeddings: torch.Tensor
    doc_embeddings: Any
    labels: torch.Tensor
    graded_labels: torch.Tensor
    dense_scores: torch.Tensor
    bm25_scores: torch.Tensor
    positive_index: torch.Tensor
    splits: list[str]
    source_families: list[str]
    row_categories: list[str]
    label_sources: list[str]
    positive_position_buckets: list[str]
    action_semantics: list[str]
    row_weights: torch.Tensor
    row_ids: list[str]
    query_ids: list[str]
    base_first_positive_rank: torch.Tensor
    teacher_first_positive_rank: torch.Tensor
    preserve_flags: torch.Tensor
    rescue_flags: torch.Tensor
    teacher_conflict_flags: torch.Tensor
    teacher_pair_positive_index: torch.Tensor
    teacher_pair_negative_index: torch.Tensor
    teacher_pair_mask: torch.Tensor
    old_only_positive_flags: torch.Tensor
    bridge_heavy_flags: torch.Tensor
    bridge_score_loss_ratios: torch.Tensor
    positive_at_zero: int
    kept_rows: int
    dropped_rows: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Train a DiffSAE-style aligned sparse retriever on the cleaned '
            'ii42_sae candidate surfaces.'
        ),
    )
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--init-checkpoint', type=Path, default=None)
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--n-features', type=int, default=4096)
    parser.add_argument('--feature-k', type=int, default=64)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--st-after', type=int, default=1600)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1.0e-4)
    parser.add_argument('--loss-recall', type=float, default=1.0)
    parser.add_argument('--loss-single-ce', type=float, default=0.2)
    parser.add_argument('--loss-multi-ce', type=float, default=0.7)
    parser.add_argument('--loss-teacher-kl', type=float, default=0.2)
    parser.add_argument('--loss-reconstruction', type=float, default=0.02)
    parser.add_argument('--loss-k-budget', type=float, default=0.001)
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=1090)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--eval-every', type=int, default=250)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    add_aim_args(parser)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_jsonl_prefix(path: Path, max_rows: int) -> list[dict[str, Any]]:
    if max_rows <= 0:
        return read_jsonl(path)
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= max_rows:
                break
    return rows


def load_embedding_map(path: Path, ids: set[str]) -> dict[str, torch.Tensor]:
    if not ids:
        return {}
    output: dict[str, torch.Tensor] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            row_id = str(row['id'])
            if row_id not in ids:
                continue
            embedding = row.get('embedding')
            if not embedding:
                continue
            output[row_id] = torch.tensor(embedding, dtype=torch.float32)
            if len(output) >= len(ids):
                break
    return output


def first_positive(labels: Sequence[float]) -> int | None:
    for index, value in enumerate(labels):
        if float(value) > 0.0:
            return index
    return None


def first_positive_rank_by_score(
    labels: Sequence[float],
    scores: Sequence[float],
) -> int | None:
    ranked = sorted(range(len(scores)), key=lambda index: float(scores[index]), reverse=True)
    for rank, index in enumerate(ranked, start=1):
        if index < len(labels) and float(labels[index]) > 0.0:
            return rank
    return None


def positive_position_bucket_from_rank(rank: int | None) -> str:
    if rank is None:
        return 'none'
    if rank <= 1:
        return 'positive@0'
    if rank <= 5:
        return 'positive@1-4'
    if rank <= 10:
        return 'positive@5-9'
    if rank <= 20:
        return 'positive@10-19'
    return 'positive@20+'


def optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_action_semantics(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower().replace('-', '_').replace(' ', '_')
    aliases = {
        'noop': 'preserve',
        'no_op': 'preserve',
        'base_teacher_agree_noop': 'preserve',
        'move': 'rescue',
        'teacher_rescue': 'rescue',
        'teacher_base_conflict': 'teacher_conflict',
        'conflict': 'teacher_conflict',
        'ambiguous': 'unknown',
    }
    text = aliases.get(text, text)
    if text in {
        'preserve',
        'rescue',
        'reorder_within_topk',
        'teacher_conflict',
        'unknown',
    }:
        return text
    return None


def row_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {'1', 'true', 'yes'}:
        return True
    if text in {'0', 'false', 'no'}:
        return False
    return None


def derive_action_semantics(
    *,
    row: dict[str, Any],
    labels: Sequence[float],
    dense_scores: Sequence[float],
    positive_index: int,
) -> tuple[str, int | None, int | None]:
    base_rank = (
        optional_int(row.get('registry_base_first_positive_rank'))
        or optional_int(row.get('base_first_positive_rank'))
        or int(positive_index) + 1
    )
    teacher_rank = (
        optional_int(row.get('registry_teacher_first_positive_rank'))
        or optional_int(row.get('teacher_first_positive_rank'))
        or first_positive_rank_by_score(labels, dense_scores)
    )
    explicit = normalize_action_semantics(
        row.get('action_semantics')
        or row.get('registry_action_semantics')
        or row.get('teacher_vs_base_action')
        or row.get('row_action_semantics'),
    )
    if explicit is not None:
        return explicit, base_rank, teacher_rank

    teacher_top_is_positive = row_bool(row.get('teacher_top_is_qrel_positive'))
    if teacher_top_is_positive is None and dense_scores:
        top_index = max(range(len(dense_scores)), key=lambda index: float(dense_scores[index]))
        teacher_top_is_positive = top_index < len(labels) and float(labels[top_index]) > 0.0

    if teacher_top_is_positive is False or teacher_rank is None:
        return 'teacher_conflict', base_rank, teacher_rank
    if base_rank == 1 and teacher_rank == 1:
        return 'preserve', base_rank, teacher_rank
    if teacher_rank < base_rank:
        return 'rescue', base_rank, teacher_rank
    if base_rank <= 3 and teacher_rank <= 3:
        return 'reorder_within_topk', base_rank, teacher_rank
    return 'unknown', base_rank, teacher_rank


def load_candidate_bank(
    root: Path,
    *,
    name: str,
    candidate_k: int,
    max_rows: int,
    seed: int,
    materialize_doc_embeddings: bool = True,
) -> CandidateBank:
    raw_rows = read_jsonl_prefix(root / 'candidate_rows.jsonl', max_rows)
    rng = random.Random(seed)
    rng.shuffle(raw_rows)

    query_ids = {str(row['query_id']) for row in raw_rows}
    doc_ids = {
        str(doc_id)
        for row in raw_rows
        for doc_id in row.get('candidate_doc_ids', ())
    }
    query_by_id = load_embedding_map(root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(root / 'documents.jsonl', doc_ids)
    doc_index_by_id: dict[str, int] = {}
    unique_doc_embeddings: list[torch.Tensor] = []
    if not materialize_doc_embeddings:
        for doc_id, embedding in doc_by_id.items():
            doc_index_by_id[doc_id] = len(unique_doc_embeddings)
            unique_doc_embeddings.append(embedding)

    query_embeddings: list[torch.Tensor] = []
    doc_embeddings: list[torch.Tensor] = []
    row_doc_indices: list[list[int]] = []
    labels: list[list[float]] = []
    graded_labels: list[list[float]] = []
    dense_scores: list[list[float]] = []
    bm25_scores: list[list[float]] = []
    positive_indices: list[int] = []
    splits: list[str] = []
    source_families: list[str] = []
    row_categories: list[str] = []
    label_sources: list[str] = []
    positive_position_buckets: list[str] = []
    action_semantics: list[str] = []
    row_weights: list[float] = []
    row_ids: list[str] = []
    kept_query_ids: list[str] = []
    base_first_positive_ranks: list[int] = []
    teacher_first_positive_ranks: list[int] = []
    preserve_flags: list[float] = []
    rescue_flags: list[float] = []
    teacher_conflict_flags: list[float] = []
    teacher_pair_positive_indices: list[list[int]] = []
    teacher_pair_negative_indices: list[list[int]] = []
    old_only_positive_flags: list[float] = []
    bridge_heavy_flags: list[float] = []
    bridge_score_loss_ratios: list[float] = []
    positive_at_zero = 0
    dropped = {
        'no_positive': 0,
        'short_candidates': 0,
        'missing_query_embedding': 0,
        'missing_doc_embedding': 0,
        'positive_truncated': 0,
        'score_length_mismatch': 0,
    }

    for row in raw_rows:
        row_labels = [float(value) for value in row.get('labels', ())]
        raw_graded_labels = row.get('graded_labels') or row.get('qrel_grades')
        row_graded_labels = (
            [float(value) for value in raw_graded_labels]
            if isinstance(raw_graded_labels, list)
            and len(raw_graded_labels) >= candidate_k
            else row_labels
        )
        positive = first_positive(row_labels)
        if positive is None:
            dropped['no_positive'] += 1
            continue
        if len(row.get('candidate_doc_ids', ())) < candidate_k:
            dropped['short_candidates'] += 1
            continue
        if positive >= candidate_k:
            dropped['positive_truncated'] += 1
            continue
        dense = row.get('dense_scores') or []
        bm25 = row.get('bm25_scores') or []
        if len(dense) < candidate_k or len(bm25) < candidate_k:
            dropped['score_length_mismatch'] += 1
            continue
        query_id = str(row['query_id'])
        query_embedding = query_by_id.get(query_id)
        if query_embedding is None:
            dropped['missing_query_embedding'] += 1
            continue
        doc_ids_k = [
            str(doc_id)
            for doc_id in row.get('candidate_doc_ids', ())[:candidate_k]
        ]
        missing = [doc_id for doc_id in doc_ids_k if doc_id not in doc_by_id]
        if missing:
            dropped['missing_doc_embedding'] += 1
            continue

        query_embeddings.append(query_embedding)
        if materialize_doc_embeddings:
            doc_embeddings.append(
                torch.stack([doc_by_id[doc_id] for doc_id in doc_ids_k]),
            )
        else:
            row_doc_indices.append([doc_index_by_id[doc_id] for doc_id in doc_ids_k])
        labels.append(row_labels[:candidate_k])
        graded_labels.append(row_graded_labels[:candidate_k])
        dense_scores.append([float(value) for value in dense[:candidate_k]])
        bm25_scores.append([float(value) for value in bm25[:candidate_k]])
        positive_indices.append(int(positive))
        if int(positive) == 0:
            positive_at_zero += 1
        splits.append(str(row.get('split') or 'unknown'))
        source_families.append(str(row.get('source_family') or 'unknown'))
        row_categories.append(str(row.get('row_category') or 'unknown'))
        label_sources.append(
            str(row.get('label_source') or row.get('registry_label_source') or 'unknown'),
        )
        position_bucket = (
            row.get('positive_position_bucket')
            or row.get('registry_positive_position_bucket')
            or positive_position_bucket_from_rank(int(positive) + 1)
        )
        positive_position_buckets.append(str(position_bucket))
        action, base_rank, teacher_rank = derive_action_semantics(
            row=row,
            labels=row_labels[:candidate_k],
            dense_scores=[float(value) for value in dense[:candidate_k]],
            positive_index=int(positive),
        )
        action_semantics.append(action)
        base_first_positive_ranks.append(int(base_rank or 0))
        teacher_first_positive_ranks.append(int(teacher_rank or 0))
        preserve_flags.append(1.0 if action == 'preserve' else 0.0)
        rescue_flags.append(1.0 if action == 'rescue' else 0.0)
        teacher_conflict_flags.append(1.0 if action == 'teacher_conflict' else 0.0)
        row_weights.append(max(0.0, float(row.get('row_weight') or 1.0)))
        row_ids.append(str(row.get('id') or len(row_ids)))
        kept_query_ids.append(query_id)
        pair_positive: list[int] = []
        pair_negative: list[int] = []
        for preference in row.get('old_teacher_pairwise_preferences') or []:
            if not isinstance(preference, dict):
                continue
            try:
                positive_index = int(preference['positive_index'])
                negative_index = int(preference['negative_index'])
            except (KeyError, TypeError, ValueError):
                continue
            if (
                0 <= positive_index < candidate_k
                and 0 <= negative_index < candidate_k
                and positive_index != negative_index
            ):
                pair_positive.append(positive_index)
                pair_negative.append(negative_index)
        teacher_pair_positive_indices.append(pair_positive)
        teacher_pair_negative_indices.append(pair_negative)
        old_only_positive_flags.append(
            1.0 if bool(row.get('old_only_positive_flag')) else 0.0,
        )
        bridge_heavy_flags.append(
            1.0 if bool(row.get('bridge_heavy_slice')) else 0.0,
        )
        try:
            bridge_score_loss_ratios.append(
                max(0.0, float(row.get('bridge_score_loss_ratio') or 0.0)),
            )
        except (TypeError, ValueError):
            bridge_score_loss_ratios.append(0.0)

    if not query_embeddings:
        raise ValueError(f'no usable candidate rows loaded from {root}')
    max_pairs = max(
        1,
        max((len(row) for row in teacher_pair_positive_indices), default=0),
    )
    pair_positive_tensor: list[list[int]] = []
    pair_negative_tensor: list[list[int]] = []
    pair_mask_tensor: list[list[float]] = []
    for positives, negatives in zip(
        teacher_pair_positive_indices,
        teacher_pair_negative_indices,
    ):
        valid_count = min(len(positives), max_pairs)
        pair_positive_tensor.append(
            positives[:valid_count] + [0] * (max_pairs - valid_count),
        )
        pair_negative_tensor.append(
            negatives[:valid_count] + [0] * (max_pairs - valid_count),
        )
        pair_mask_tensor.append(
            [1.0] * valid_count + [0.0] * (max_pairs - valid_count),
        )

    if materialize_doc_embeddings:
        doc_embedding_store: Any = torch.stack(doc_embeddings)
    else:
        doc_embedding_store = IndexedDocEmbeddingRows(
            unique_embeddings=torch.stack(unique_doc_embeddings),
            row_doc_indices=torch.tensor(row_doc_indices, dtype=torch.long),
        )

    return CandidateBank(
        name=name,
        query_embeddings=torch.stack(query_embeddings),
        doc_embeddings=doc_embedding_store,
        labels=torch.tensor(labels, dtype=torch.float32),
        graded_labels=torch.tensor(graded_labels, dtype=torch.float32),
        dense_scores=torch.tensor(dense_scores, dtype=torch.float32),
        bm25_scores=torch.tensor(bm25_scores, dtype=torch.float32),
        positive_index=torch.tensor(positive_indices, dtype=torch.long),
        splits=splits,
        source_families=source_families,
        row_categories=row_categories,
        label_sources=label_sources,
        positive_position_buckets=positive_position_buckets,
        action_semantics=action_semantics,
        row_weights=torch.tensor(row_weights, dtype=torch.float32),
        row_ids=row_ids,
        query_ids=kept_query_ids,
        base_first_positive_rank=torch.tensor(
            base_first_positive_ranks,
            dtype=torch.long,
        ),
        teacher_first_positive_rank=torch.tensor(
            teacher_first_positive_ranks,
            dtype=torch.long,
        ),
        preserve_flags=torch.tensor(preserve_flags, dtype=torch.float32),
        rescue_flags=torch.tensor(rescue_flags, dtype=torch.float32),
        teacher_conflict_flags=torch.tensor(
            teacher_conflict_flags,
            dtype=torch.float32,
        ),
        teacher_pair_positive_index=torch.tensor(
            pair_positive_tensor,
            dtype=torch.long,
        ),
        teacher_pair_negative_index=torch.tensor(
            pair_negative_tensor,
            dtype=torch.long,
        ),
        teacher_pair_mask=torch.tensor(pair_mask_tensor, dtype=torch.float32),
        old_only_positive_flags=torch.tensor(
            old_only_positive_flags,
            dtype=torch.float32,
        ),
        bridge_heavy_flags=torch.tensor(bridge_heavy_flags, dtype=torch.float32),
        bridge_score_loss_ratios=torch.tensor(
            bridge_score_loss_ratios,
            dtype=torch.float32,
        ),
        positive_at_zero=positive_at_zero,
        kept_rows=len(row_ids),
        dropped_rows=dropped,
    )


def rank_metrics(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    ks: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, float]:
    order = scores.float().argsort(dim=-1, descending=True)
    sorted_relevant = labels.gather(1, order)
    total = max(1, int(labels.shape[0]))
    metrics: dict[str, float] = {}
    for k in ks:
        use_k = min(k, labels.shape[1])
        metrics[f'hit@{k}'] = float(
            (sorted_relevant[:, :use_k].sum(dim=-1) > 0.0).float().mean(),
        )
    for k in (10, 20):
        use_k = min(k, labels.shape[1])
        window = sorted_relevant[:, :use_k] > 0.0
        first = window.float().argmax(dim=-1)
        has_hit = window.sum(dim=-1) > 0
        metrics[f'mrr@{k}'] = float(
            ((1.0 / (first.float() + 1.0)) * has_hit.float()).sum() / total,
        )
    return metrics


def split_indices(bank: CandidateBank, wanted: str) -> torch.Tensor:
    values = [
        index for index, split in enumerate(bank.splits)
        if split == wanted
    ]
    return torch.tensor(values, dtype=torch.long)


def group_indices(bank: CandidateBank) -> dict[str, torch.Tensor]:
    groups: dict[str, list[int]] = {'all': list(range(bank.kept_rows))}
    for index, split in enumerate(bank.splits):
        groups.setdefault(f'split:{split}', []).append(index)
    for index, family in enumerate(bank.source_families):
        groups.setdefault(f'family:{family}', []).append(index)
    for index, category in enumerate(bank.row_categories):
        groups.setdefault(f'category:{category}', []).append(index)
    for index, label_source in enumerate(bank.label_sources):
        groups.setdefault(f'label_source:{label_source}', []).append(index)
    for index, bucket in enumerate(bank.positive_position_buckets):
        groups.setdefault(f'positive_position:{bucket}', []).append(index)
    for index, action in enumerate(bank.action_semantics):
        groups.setdefault(f'action:{action}', []).append(index)
    return {
        key: torch.tensor(value, dtype=torch.long)
        for key, value in groups.items()
        if value
    }


def evaluate_model(
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    rows: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    retriever.eval()
    score_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), batch_size):
            batch_rows = rows[start: start + batch_size]
            out = retriever(
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            score_chunks.append(out.scores.detach().cpu())
    retriever.train()
    return rank_metrics(
        torch.cat(score_chunks, dim=0),
        bank.labels[rows],
    )


def evaluate_baselines(
    bank: CandidateBank,
    rows: torch.Tensor,
) -> dict[str, dict[str, float]]:
    labels = bank.labels[rows]
    return {
        'dense': rank_metrics(bank.dense_scores[rows], labels),
        'bm25': rank_metrics(bank.bm25_scores[rows], labels),
        'row_order_leak_check': rank_metrics(
            -torch.arange(
                bank.labels.shape[1],
                dtype=torch.float32,
            ).unsqueeze(0).expand(rows.numel(), -1),
            labels,
        ),
    }


def evaluate_all_groups(
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for group, rows in group_indices(bank).items():
        output[group] = {
            'model': evaluate_model(
                retriever,
                bank,
                rows,
                batch_size=batch_size,
                device=device,
            ),
            **evaluate_baselines(bank, rows),
            'rows': int(rows.numel()),
        }
    return output


def summarize_bank(bank: CandidateBank) -> dict[str, Any]:
    split_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    label_source_counts: dict[str, int] = {}
    positive_position_counts: dict[str, int] = {}
    action_counts: dict[str, int] = {}
    for split in bank.splits:
        split_counts[split] = split_counts.get(split, 0) + 1
    for family in bank.source_families:
        family_counts[family] = family_counts.get(family, 0) + 1
    for category in bank.row_categories:
        category_counts[category] = category_counts.get(category, 0) + 1
    for label_source in bank.label_sources:
        label_source_counts[label_source] = label_source_counts.get(label_source, 0) + 1
    for bucket in bank.positive_position_buckets:
        positive_position_counts[bucket] = positive_position_counts.get(bucket, 0) + 1
    for action in bank.action_semantics:
        action_counts[action] = action_counts.get(action, 0) + 1
    return {
        'candidate_k': int(bank.labels.shape[1]),
        'd_model': int(bank.query_embeddings.shape[1]),
        'dropped_rows': bank.dropped_rows,
        'kept_rows': bank.kept_rows,
        'positive_at_zero': bank.positive_at_zero,
        'positive_at_zero_rate': bank.positive_at_zero / max(1, bank.kept_rows),
        'row_weight_max': float(bank.row_weights.max()),
        'row_weight_mean': float(bank.row_weights.mean()),
        'row_weight_min': float(bank.row_weights.min()),
        'teacher_pair_count_mean': float(bank.teacher_pair_mask.sum(dim=1).mean()),
        'teacher_pair_count_max': float(bank.teacher_pair_mask.sum(dim=1).max()),
        'old_only_positive_rate': float(bank.old_only_positive_flags.mean()),
        'bridge_heavy_rate': float(bank.bridge_heavy_flags.mean()),
        'bridge_score_loss_ratio_mean': float(
            bank.bridge_score_loss_ratios.mean(),
        ),
        'preserve_rate': float(bank.preserve_flags.mean()),
        'rescue_rate': float(bank.rescue_flags.mean()),
        'teacher_conflict_rate': float(bank.teacher_conflict_flags.mean()),
        'base_first_positive_rank_mean': float(
            bank.base_first_positive_rank.float().mean(),
        ),
        'teacher_first_positive_rank_mean': float(
            bank.teacher_first_positive_rank.float().mean(),
        ),
        'action_semantics_counts': action_counts,
        'label_source_counts': label_source_counts,
        'positive_position_bucket_counts': positive_position_counts,
        'row_category_counts': category_counts,
        'source_family_counts': family_counts,
        'split_counts': split_counts,
    }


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


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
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
    if int(train.query_embeddings.shape[1]) != int(eval_bank.query_embeddings.shape[1]):
        raise ValueError('train/eval embedding dimensions differ')

    sae = AdaptiveTopKSAE(
        d_model=int(train.query_embeddings.shape[1]),
        n_features=args.n_features,
        fixed_k=args.feature_k,
        dynamic_k=False,
        k_max=max(args.feature_k + 1, args.n_features),
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        retrieval_k=args.retrieval_k,
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    ).to(device)
    if args.init_checkpoint is not None:
        payload = torch.load(
            args.init_checkpoint,
            map_location='cpu',
            weights_only=False,
        )
        retriever.load_state_dict(payload['model'])
    optimizer = torch.optim.AdamW(
        retriever.parameters(),
        lr=args.lr,
        weight_decay=1.0e-4,
    )
    weights = RetrievalTrainingWeights(
        recall=args.loss_recall,
        single_positive_ce=args.loss_single_ce,
        multi_positive_ce=args.loss_multi_ce,
        teacher_kl=args.loss_teacher_kl,
        reconstruction=args.loss_reconstruction,
        k_budget=args.loss_k_budget,
    )

    train_rows = torch.arange(train.kept_rows, dtype=torch.long)
    eval_rows = torch.arange(eval_bank.kept_rows, dtype=torch.long)
    best_metric = -1.0
    best_payload: dict[str, Any] | None = None
    best_path = args.output_dir / 'm109_diffsae_aligned_best.pt'
    events_path = args.output_dir / 'events.jsonl'
    tracking_run = make_aim_run(
        args=args,
        run_kind='m109_diffsae_aligned_train',
        hparams={
            **vars(args),
            'train_summary': summarize_bank(train),
            'eval_summary': summarize_bank(eval_bank),
        },
    )

    initial = {
        'event': 'initial',
        'elapsed_seconds': time.perf_counter() - started,
        'eval': evaluate_all_groups(
            retriever,
            eval_bank,
            batch_size=args.batch_size,
            device=device,
        ),
        'train': evaluate_all_groups(
            retriever,
            train,
            batch_size=args.batch_size,
            device=device,
        ),
    }
    with events_path.open('w', encoding='utf-8') as handle:
        handle.write(json.dumps(initial, sort_keys=True) + '\n')
    print(json.dumps(initial, sort_keys=True), flush=True)
    track_aim_metrics(
        tracking_run,
        flatten_numeric_metrics(initial),
        step=0,
        context={'event': 'initial'},
    )

    last_loss = 0.0
    try:
        for step in range(1, args.steps + 1):
            positions = train_rows[
                torch.randint(0, train_rows.numel(), (args.batch_size,))
            ]
            progress = step / max(1, args.steps)
            tau = 0.35 + (1.0 - 0.35) * (1.0 - progress)
            mode = 'soft' if step < args.st_after else 'straight_through'
            out = retrieval_training_step(
                retriever,
                query_emb=train.query_embeddings[positions].to(device),
                doc_embs=train.doc_embeddings[positions].to(device),
                relevant=train.labels[positions].to(device),
                positive_index=train.positive_index[positions].to(device),
                teacher_scores=train.dense_scores[positions].to(device),
                tau_features=tau,
                tau_docs=tau,
                feature_mode=mode,
                retrieval_mode=mode,
                weights=weights,
                target_mean_feature_k=float(args.feature_k),
                ce_temperature=args.ce_temperature,
                distill_temperature=args.distill_temperature,
            )
            optimizer.zero_grad(set_to_none=True)
            out['loss'].backward()
            torch.nn.utils.clip_grad_norm_(retriever.parameters(), 1.0)
            optimizer.step()
            last_loss = float(out['loss'].detach().cpu())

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
            )
            train_group = {
                'all': {
                    'model': evaluate_model(
                        retriever,
                        train,
                        train_rows,
                        batch_size=args.batch_size,
                        device=device,
                    ),
                    **evaluate_baselines(train, train_rows),
                    'rows': int(train_rows.numel()),
                },
            }
            metric = (
                eval_groups['all']['model']['mrr@10']
                + eval_groups['all']['model']['hit@10']
            )
            event = {
                'elapsed_seconds': time.perf_counter() - started,
                'event': 'eval',
                'last_loss': last_loss,
                'mode': mode,
                'step': step,
                'tau': tau,
                'eval': eval_groups,
                'train': train_group,
            }
            with events_path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(event, sort_keys=True) + '\n')
            print(json.dumps(event, sort_keys=True), flush=True)
            track_aim_metrics(
                tracking_run,
                flatten_numeric_metrics(event),
                step=step,
                context={'event': 'eval'},
            )
            if metric > best_metric:
                best_metric = float(metric)
                best_payload = event
                torch.save(
                    {
                        'config': vars(args),
                        'model': retriever.state_dict(),
                        'best_event': event,
                        'train_summary': summarize_bank(train),
                        'eval_summary': summarize_bank(eval_bank),
                    },
                    best_path,
                )
    finally:
        close_aim_run(tracking_run)

    final_payload = {
        'best': best_payload,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'elapsed_seconds': time.perf_counter() - started,
        'eval_summary': summarize_bank(eval_bank),
        'last_loss': last_loss,
        'train_summary': summarize_bank(train),
    }
    write_json(args.output_dir / 'm109_diffsae_aligned_summary.json', final_payload)
    print(json.dumps(final_payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
