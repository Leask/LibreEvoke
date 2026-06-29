#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import torch

from research_sae_m109_diffsae_aligned_train import load_candidate_bank
from research_sae_m130_bm25sae_stage_b_train import (
    build_retriever_with_feature_k,
    call_retriever,
    configure_matmul_precision,
    load_latent_idf,
    final_bm25_sae_scores,
    resolve_device,
    scale_init,
    semantic_scores,
)
from research_sae_q2_eval_checkpoint_groups import (
    checkpoint_args,
    checkpoint_latent_idf_snapshot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a QA recall-memory candidate root from train rows.',
    )
    parser.add_argument('--base-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--teacher-checkpoint', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--max-memory-rows', type=int, default=12000)
    parser.add_argument(
        '--min-teacher-positive-rank',
        type=int,
        default=0,
        help=(
            'Only select rows whose best positive rank under the teacher is at '
            'least this 1-based rank. Zero disables the filter.'
        ),
    )
    parser.add_argument(
        '--max-teacher-positive-rank',
        type=int,
        default=0,
        help=(
            'Only select rows whose best positive rank under the teacher is at '
            'most this 1-based rank. Zero disables the filter.'
        ),
    )
    parser.add_argument(
        '--require-teacher-miss-boundary',
        action='store_true',
        help='Only select rows where the teacher misses hit@boundary-k.',
    )
    parser.add_argument(
        '--max-memory-rows-per-family',
        type=int,
        default=0,
        help='Optional cap applied to selected memory rows per source_family.',
    )
    parser.add_argument('--max-pairs-per-row', type=int, default=4)
    parser.add_argument('--boundary-k', type=int, default=100)
    parser.add_argument(
        '--secondary-boundary-k',
        type=int,
        default=50,
        help='Optional extra boundary negative rank. Zero disables it.',
    )
    parser.add_argument('--max-teacher-margin', type=float, default=8.0)
    parser.add_argument(
        '--include-teacher-misses',
        action='store_true',
        help='Also select rows where the teacher misses hit@boundary-k.',
    )
    parser.add_argument('--memory-row-weight', type=float, default=3.0)
    parser.add_argument('--seed', type=int, default=42625)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--matmul-precision', default='high')
    parser.add_argument('--indexed-doc-bank', action='store_true')
    parser.add_argument('--latent-idf-snapshot', type=Path, default=None)
    parser.add_argument('--override-m310-latent-weight', type=float, default=None)
    parser.add_argument('--override-m310-sparse-dot-weight', type=float, default=None)
    parser.add_argument('--override-score-fusion-sae-weight', type=float, default=None)
    parser.add_argument('--override-score-fusion-bm25-weight', type=float, default=None)
    parser.add_argument('--score-family', choices=('sae', 'final'), default='sae')
    parser.add_argument('--note', default='')
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def first_positive_index(labels: list[Any]) -> int | None:
    for index, value in enumerate(labels):
        try:
            if float(value) > 0.0:
                return index
        except (TypeError, ValueError):
            continue
    return None


def positive_indices(labels: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(labels > 0.0, as_tuple=False).flatten()


def negative_boundary_indices(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    boundary_k: int,
    secondary_boundary_k: int,
    max_pairs: int,
) -> list[int]:
    negative_scores = scores.masked_fill(labels > 0.0, float('-inf'))
    order = torch.argsort(negative_scores, descending=True)
    indices: list[int] = []
    for rank in (
        boundary_k,
        boundary_k - 1,
        boundary_k - 2,
        secondary_boundary_k,
        secondary_boundary_k - 1,
    ):
        if rank <= 0 or rank > int(order.numel()):
            continue
        candidate = int(order[rank - 1].item())
        if not torch.isfinite(negative_scores[candidate]):
            continue
        if candidate not in indices:
            indices.append(candidate)
        if len(indices) >= max_pairs:
            break
    return indices


def score_bank(
    *,
    args: argparse.Namespace,
    bank: Any,
    checkpoint: Path,
    device: torch.device,
) -> torch.Tensor:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = dict(payload.get('config') or {})
    ckpt_args = checkpoint_args(
        config,
        latent_weight=args.override_m310_latent_weight,
        sparse_dot_weight=args.override_m310_sparse_dot_weight,
    )
    retriever = build_retriever_with_feature_k(
        args=ckpt_args,
        device=device,
        q_k=int(ckpt_args.query_feature_k),
        d_k=int(ckpt_args.doc_feature_k),
        checkpoint=checkpoint,
    )
    retriever.eval()
    latent_idf_snapshot = checkpoint_latent_idf_snapshot(
        payload,
        args.latent_idf_snapshot,
    )
    latent_idf = load_latent_idf(
        latent_idf_snapshot,
        n_features=int(ckpt_args.n_features),
        device=device,
    )
    sae_scale_weight = (
        float(args.override_score_fusion_sae_weight)
        if args.override_score_fusion_sae_weight is not None
        else float(config.get('score_fusion_sae_weight', 1.0))
    )
    bm25_scale_weight = (
        float(args.override_score_fusion_bm25_weight)
        if args.override_score_fusion_bm25_weight is not None
        else float(config.get('score_fusion_bm25_weight', 1.0e-6))
    )
    sae_scale = scale_init(sae_scale_weight).to(device)
    bm25_scale = scale_init(bm25_scale_weight).to(device)
    score_chunks: list[torch.Tensor] = []
    rows = torch.arange(bank.kept_rows, dtype=torch.long)
    with torch.no_grad():
        for start in range(0, int(rows.numel()), int(args.eval_batch_size)):
            batch_rows = rows[start: start + int(args.eval_batch_size)]
            out = call_retriever(
                retriever,
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
                query_active_k_override=int(ckpt_args.query_feature_k),
                doc_active_k_override=int(ckpt_args.doc_feature_k),
            )
            sae_scores = semantic_scores(
                out,
                args=ckpt_args,
                latent_idf=latent_idf,
            )
            if str(args.score_family) == 'final':
                scores = final_bm25_sae_scores(
                    sae_scores,
                    bank.bm25_scores[batch_rows].to(device),
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=bool(config.get('fusion_normalize_sae', False)),
                    bm25_mode=str(config.get('fusion_bm25_mode', 'additive')),
                )
            else:
                scores = sae_scores
            score_chunks.append(scores.detach().cpu())
    return torch.cat(score_chunks, dim=0)


def build_memory_rows(
    *,
    args: argparse.Namespace,
    raw_by_id: dict[str, dict[str, Any]],
    bank: Any,
    scores: torch.Tensor,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    boundary_k = min(max(1, int(args.boundary_k)), int(bank.labels.shape[1]))
    secondary_boundary_k = int(args.secondary_boundary_k)
    max_pairs = max(1, int(args.max_pairs_per_row))
    candidates: list[dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    rank_bucket_counts: Counter[str] = Counter()
    for row_index, row_id in enumerate(bank.row_ids):
        labels = bank.labels[row_index]
        pos = positive_indices(labels)
        if int(pos.numel()) == 0:
            continue
        row_scores = scores[row_index]
        pos_scores = row_scores[pos]
        best_pos_offset = int(torch.argmax(pos_scores).item())
        positive_index = int(pos[best_pos_offset].item())
        score_order = torch.argsort(row_scores, descending=True)
        sorted_relevant = labels.gather(0, score_order)
        hit_positions = torch.nonzero(
            sorted_relevant > 0.0,
            as_tuple=False,
        ).flatten()
        if int(hit_positions.numel()) == 0:
            continue
        teacher_positive_rank = int(hit_positions[0].item()) + 1
        teacher_hit = teacher_positive_rank <= boundary_k
        if not teacher_hit and not bool(args.include_teacher_misses):
            continue
        if bool(args.require_teacher_miss_boundary) and teacher_hit:
            continue
        if (
            int(args.min_teacher_positive_rank) > 0
            and teacher_positive_rank < int(args.min_teacher_positive_rank)
        ):
            continue
        if (
            int(args.max_teacher_positive_rank) > 0
            and teacher_positive_rank > int(args.max_teacher_positive_rank)
        ):
            continue
        negative_scores = row_scores.masked_fill(labels > 0.0, float('-inf'))
        boundary_score = negative_scores.topk(k=boundary_k).values[-1]
        margin = float((row_scores[positive_index] - boundary_score).item())
        if margin > float(args.max_teacher_margin):
            continue
        neg_indices = negative_boundary_indices(
            row_scores,
            labels,
            boundary_k=boundary_k,
            secondary_boundary_k=int(args.secondary_boundary_k),
            max_pairs=max_pairs,
        )
        if not neg_indices:
            continue
        raw = raw_by_id.get(row_id)
        if raw is None:
            continue
        family = str(raw.get('source_family') or 'unknown')
        if teacher_positive_rank > boundary_k:
            rank_bucket = f'>{boundary_k}'
        elif secondary_boundary_k > 0 and teacher_positive_rank > secondary_boundary_k:
            rank_bucket = f'{secondary_boundary_k + 1}-{boundary_k}'
        elif teacher_positive_rank > 20:
            rank_bucket = '21-50'
        else:
            rank_bucket = '<=20'
        candidates.append({
            'family': family,
            'margin': margin,
            'negative_indices': neg_indices,
            'positive_index': positive_index,
            'row': raw,
            'row_index': row_index,
            'row_id': row_id,
            'teacher_hit_boundary': teacher_hit,
            'teacher_hit_secondary_boundary': (
                teacher_positive_rank <= secondary_boundary_k
                if secondary_boundary_k > 0
                else None
            ),
            'teacher_positive_rank': teacher_positive_rank,
        })
        family_counts[family] += 1
        rank_bucket_counts[rank_bucket] += 1

    candidates.sort(key=lambda item: (float(item['margin']), str(item['row_id'])))
    candidate_rows_before_cap = len(candidates)
    source_family_candidates_before_cap = dict(sorted(family_counts.items()))
    rank_buckets_before_cap = dict(sorted(rank_bucket_counts.items()))
    selected_candidates: list[dict[str, Any]] = []
    selected_family_counts: Counter[str] = Counter()
    selected_rank_bucket_counts: Counter[str] = Counter()
    family_cap = int(args.max_memory_rows_per_family)
    max_memory_rows = int(args.max_memory_rows)
    for item in candidates:
        family = str(item['family'])
        if family_cap > 0 and selected_family_counts[family] >= family_cap:
            continue
        selected_candidates.append(item)
        selected_family_counts[family] += 1
        rank = int(item['teacher_positive_rank'])
        if rank > boundary_k:
            selected_rank_bucket_counts[f'>{boundary_k}'] += 1
        elif secondary_boundary_k > 0 and rank > secondary_boundary_k:
            selected_rank_bucket_counts[f'{secondary_boundary_k + 1}-{boundary_k}'] += 1
        elif rank > 20:
            selected_rank_bucket_counts['21-50'] += 1
        else:
            selected_rank_bucket_counts['<=20'] += 1
        if max_memory_rows > 0 and len(selected_candidates) >= max_memory_rows:
            break
    candidates = selected_candidates
    if int(args.max_memory_rows) > 0:
        candidates = candidates[: int(args.max_memory_rows)]
    memory_rows: list[dict[str, Any]] = []
    for memory_index, item in enumerate(candidates):
        row = dict(item['row'])
        original_id = str(row.get('id') or item['row_id'])
        row['id'] = f'recall_memory:{memory_index}:{original_id}'
        row['recall_memory_duplicate_of'] = original_id
        row['recall_memory_teacher_checkpoint'] = str(args.teacher_checkpoint)
        row['recall_memory_teacher_margin_top100'] = float(item['margin'])
        row['recall_memory_teacher_hit_top100'] = bool(
            item['teacher_hit_boundary'],
        )
        row['recall_memory_teacher_positive_rank'] = int(
            item['teacher_positive_rank'],
        )
        if item['teacher_hit_secondary_boundary'] is not None:
            row['recall_memory_teacher_hit_secondary_boundary'] = bool(
                item['teacher_hit_secondary_boundary'],
            )
        if not bool(item['teacher_hit_boundary']):
            row['recall_memory_selection_reason'] = f'teacher_miss_top{boundary_k}'
        elif (
            secondary_boundary_k > 0
            and not bool(item['teacher_hit_secondary_boundary'])
        ):
            row['recall_memory_selection_reason'] = (
                f'teacher_miss_top{secondary_boundary_k}'
            )
        else:
            row['recall_memory_selection_reason'] = 'near_boundary'
        row['recall_memory_positive_index'] = int(item['positive_index'])
        row['recall_memory_negative_indices'] = [
            int(value) for value in item['negative_indices']
        ]
        row['old_teacher_pairwise_preferences'] = [
            {
                'positive_index': int(item['positive_index']),
                'negative_index': int(negative_index),
                'source': 'recall_memory_teacher_boundary',
            }
            for negative_index in item['negative_indices']
        ]
        row['mix_component'] = 'recall_memory_replay'
        row['row_category'] = (
            str(row.get('row_category') or 'unknown') + ':recall_memory'
        )
        try:
            base_weight = float(row.get('row_weight') or 1.0)
        except (TypeError, ValueError):
            base_weight = 1.0
        row['row_weight'] = max(base_weight, float(args.memory_row_weight))
        memory_rows.append(row)
    return memory_rows, {
        'candidate_memory_rows_before_cap': candidate_rows_before_cap,
        'rank_bucket_candidates_before_cap': rank_buckets_before_cap,
        'rank_bucket_memory_rows': dict(sorted(selected_rank_bucket_counts.items())),
        'source_family_candidates_before_cap': source_family_candidates_before_cap,
        'source_family_memory_rows': dict(sorted(selected_family_counts.items())),
    }


def copy_sidecar_files(base_root: Path, output_root: Path) -> None:
    for name in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
        src = base_root / name
        if src.exists():
            shutil.copy2(src, output_root / name)


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    configure_matmul_precision(str(args.matmul_precision), device)
    raw_rows = read_jsonl(args.base_root / 'candidate_rows.jsonl')
    raw_by_id = {
        str(row.get('id') or index): row
        for index, row in enumerate(raw_rows)
    }
    bank = load_candidate_bank(
        args.base_root,
        name='recall_memory_base',
        candidate_k=int(args.candidate_k),
        max_rows=0,
        seed=int(args.seed),
        materialize_doc_embeddings=not bool(args.indexed_doc_bank),
        row_sampling='prefix',
    )
    scores = score_bank(
        args=args,
        bank=bank,
        checkpoint=args.teacher_checkpoint,
        device=device,
    )
    memory_rows, memory_summary = build_memory_rows(
        args=args,
        raw_by_id=raw_by_id,
        bank=bank,
        scores=scores,
    )
    output_rows = [*raw_rows, *memory_rows]
    rng = random.Random(int(args.seed) + 917)
    rng.shuffle(output_rows)

    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / 'candidate_rows.jsonl').open('w', encoding='utf-8') as handle:
        for row in output_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    copy_sidecar_files(args.base_root, args.output_root)

    summary = {
        'base_root': str(args.base_root),
        'base_rows': len(raw_rows),
        'boundary_k': int(args.boundary_k),
        'candidate_k': int(args.candidate_k),
        'max_memory_rows': int(args.max_memory_rows),
        'max_memory_rows_per_family': int(args.max_memory_rows_per_family),
        'max_pairs_per_row': int(args.max_pairs_per_row),
        'max_teacher_margin': float(args.max_teacher_margin),
        'memory_row_weight': float(args.memory_row_weight),
        'min_teacher_positive_rank': int(args.min_teacher_positive_rank),
        'max_teacher_positive_rank': int(args.max_teacher_positive_rank),
        'require_teacher_miss_boundary': bool(args.require_teacher_miss_boundary),
        'include_teacher_misses': bool(args.include_teacher_misses),
        'memory_rows': len(memory_rows),
        'note': str(args.note),
        'output_root': str(args.output_root),
        'rows': len(output_rows),
        'score_family': str(args.score_family),
        'secondary_boundary_k': int(args.secondary_boundary_k),
        'seed': int(args.seed),
        'teacher_checkpoint': str(args.teacher_checkpoint),
        **memory_summary,
    }
    write_json(args.output_root / 'recall_memory_summary.json', summary)
    (args.output_root / 'TRAINING_DATA_DO_NOT_DELETE.md').write_text(
        '\n'.join(
            [
                '# QA Recall Memory Candidate Root: Do Not Delete',
                '',
                'This directory contains derived QA training data for II-42',
                'recall-memory anti-forgetting experiments.',
                '',
                f'- Output root: {args.output_root}',
                f'- Base root: {args.base_root}',
                f'- Teacher checkpoint: {args.teacher_checkpoint}',
                f'- Base rows: {len(raw_rows)}',
                f'- Memory duplicate rows: {len(memory_rows)}',
                f'- Total rows: {len(output_rows)}',
                '',
                'Do not delete unless dependent runs and reports are retired.',
                '',
            ],
        ),
        encoding='utf-8',
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
