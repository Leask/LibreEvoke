#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import time
from typing import Any, Iterable, Sequence

import torch

from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    load_retriever,
    resolve_torch_device,
    sparse_df_counter,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_INPUT_ROOT = RUNS_ROOT / 'ii42-rlt-sae-q1-m323-old-teacher-candidate100-v1'
DEFAULT_OUTPUT_ROOT = RUNS_ROOT / 'ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1'
DEFAULT_A11_CHECKPOINT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m323-a11-oldteacher-a6p50-stagea-v1'
    / 'bm25sae_stagea_latest.pt'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Materialize old-teacher v2 candidate rows with current A11 scores, '
            'old-preference pairwise targets, old-only positives, and raw/filtered '
            'shared-atom bridge diagnostics.'
        ),
    )
    parser.add_argument('--input-root', type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--a11-checkpoint', type=Path, default=DEFAULT_A11_CHECKPOINT)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--query-batch-size', type=int, default=512)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--query-active-k', type=int, default=32)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--macro-df-ratio', type=float, default=0.12)
    parser.add_argument('--old-good-rank', type=int, default=20)
    parser.add_argument('--a11-late-rank', type=int, default=20)
    parser.add_argument('--pairwise-negatives', type=int, default=16)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m330_teacher_v2] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.symlink(source, target)
    except OSError:
        shutil.copyfile(source, target)


def dataset_from_query_id(query_id: str) -> str:
    parts = str(query_id).split(':')
    if len(parts) >= 3 and parts[0] == 'beir15':
        return parts[1]
    return 'unknown'


def load_embedding_map(path: Path, wanted: set[str]) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for row in iter_jsonl(path):
        row_id = str(row.get('id'))
        if row_id not in wanted:
            continue
        embedding = row.get('embedding')
        if not embedding:
            continue
        output[row_id] = torch.tensor(
            [float(value) for value in embedding],
            dtype=torch.float32,
        )
        if len(output) >= len(wanted):
            break
    return output


def first_positive(labels: Sequence[float]) -> int | None:
    for index, value in enumerate(labels):
        if float(value) > 0.0:
            return index
    return None


def positive_indices(labels: Sequence[float]) -> list[int]:
    return [index for index, value in enumerate(labels) if float(value) > 0.0]


def rank_best_positive(scores: Sequence[float], labels: Sequence[float]) -> int | None:
    positives = positive_indices(labels)
    if not positives:
        return None
    order = sorted(
        range(len(scores)),
        key=lambda index: (float(scores[index]), -index),
        reverse=True,
    )
    rank_by_index = {index: rank for rank, index in enumerate(order, start=1)}
    return min(rank_by_index[index] for index in positives if index in rank_by_index)


def best_positive_index_by_score(
    scores: Sequence[float],
    labels: Sequence[float],
) -> int | None:
    positives = positive_indices(labels)
    if not positives:
        return None
    return max(positives, key=lambda index: (float(scores[index]), -index))


def positive_margin(scores: Sequence[float], labels: Sequence[float]) -> float | None:
    positives = positive_indices(labels)
    if not positives:
        return None
    positive_score = max(float(scores[index]) for index in positives)
    positive_set = set(positives)
    negative_scores = [
        float(score) for index, score in enumerate(scores)
        if index not in positive_set
    ]
    if not negative_scores:
        return None
    return positive_score - max(negative_scores)


def minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(float(value) for value in values)
    hi = max(float(value) for value in values)
    span = hi - lo
    if span <= 1.0e-12:
        return [0.0 for _value in values]
    return [(float(value) - lo) / span for value in values]


def row_is_usable(row: dict[str, Any], *, candidate_k: int) -> bool:
    labels = [float(value) for value in row.get('labels', ())]
    positive = first_positive(labels)
    if positive is None or positive >= candidate_k:
        return False
    if len(row.get('candidate_doc_ids', ())) < candidate_k:
        return False
    if len(row.get('old_teacher_scores') or []) < candidate_k:
        return False
    if len(row.get('base_dense_scores') or []) < candidate_k:
        return False
    return True


def score_rows_with_checkpoint(
    rows: list[dict[str, Any]],
    *,
    query_by_id: dict[str, torch.Tensor],
    doc_by_id: dict[str, torch.Tensor],
    retriever: Any,
    candidate_k: int,
    batch_size: int,
    device: torch.device,
) -> list[list[float] | None]:
    scores_by_row: list[list[float] | None] = [None for _row in rows]
    batch_payload: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    def flush_batch() -> None:
        if not batch_payload:
            return
        query = torch.stack([item[1] for item in batch_payload]).to(device)
        docs = torch.stack([item[2] for item in batch_payload]).to(device)
        with torch.no_grad():
            scored = retriever(
                query_emb=query,
                doc_embs=docs,
                feature_mode='hard',
                retrieval_mode='hard',
            ).scores.detach().cpu()
        for (row_index, _query, _docs), scores_tensor in zip(batch_payload, scored):
            scores_by_row[row_index] = [float(value) for value in scores_tensor.tolist()]
        batch_payload.clear()

    for row_index, row in enumerate(rows):
        query_id = str(row['query_id'])
        query_embedding = query_by_id.get(query_id)
        if query_embedding is None:
            continue
        doc_ids = [str(value) for value in row.get('candidate_doc_ids', ())[:candidate_k]]
        if any(doc_id not in doc_by_id for doc_id in doc_ids):
            continue
        docs = torch.stack([doc_by_id[doc_id] for doc_id in doc_ids])
        batch_payload.append((row_index, query_embedding, docs))
        if len(batch_payload) >= batch_size:
            flush_batch()
    flush_batch()
    return scores_by_row


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(vector.indices.tolist(), vector.values.tolist())
    }


def shared_pair_stats(
    query_vector: Any | None,
    doc_vector: Any | None,
    *,
    idf: dict[int, float],
    macro_atoms: set[int],
) -> dict[str, Any]:
    if query_vector is None or doc_vector is None:
        return {
            'shared_atom_count': 0.0,
            'shared_atom_score_sum': 0.0,
            'shared_atom_idf_weighted_sum': 0.0,
            'shared_macro_atom_count': 0.0,
            'shared_micro_atom_count': 0.0,
            'top_atoms': [],
        }
    query = sparse_to_dict(query_vector)
    doc = sparse_to_dict(doc_vector)
    if len(query) > len(doc):
        query, doc = doc, query
    count = 0
    score_sum = 0.0
    idf_weighted_sum = 0.0
    macro_count = 0
    top_atoms: list[tuple[int, float]] = []
    for atom, query_value in query.items():
        doc_value = doc.get(atom)
        if doc_value is None:
            continue
        contribution = float(query_value) * float(doc_value)
        count += 1
        score_sum += contribution
        idf_weighted_sum += contribution * float(idf.get(atom, 0.0))
        if atom in macro_atoms:
            macro_count += 1
        top_atoms.append((int(atom), abs(contribution)))
    top_atoms.sort(key=lambda item: (-item[1], item[0]))
    return {
        'shared_atom_count': float(count),
        'shared_atom_score_sum': float(score_sum),
        'shared_atom_idf_weighted_sum': float(idf_weighted_sum),
        'shared_macro_atom_count': float(macro_count),
        'shared_micro_atom_count': float(count - macro_count),
        'top_atoms': [
            {'atom': int(atom), 'abs_contribution': float(score)}
            for atom, score in top_atoms[:10]
        ],
    }


def build_idf(doc_df: Counter[int], *, doc_count: int) -> dict[int, float]:
    return {
        int(atom): float(
            math.log1p((doc_count - count + 0.5) / max(1.0e-9, count + 0.5)),
        )
        for atom, count in doc_df.items()
    }


def atom_set_by_df_ratio(
    doc_df: Counter[int],
    *,
    doc_count: int,
    max_df_ratio: float | None,
) -> set[int] | None:
    if max_df_ratio is None or max_df_ratio >= 1.0:
        return None
    threshold = int(max_df_ratio * max(1, doc_count))
    return {int(atom) for atom, count in doc_df.items() if count <= threshold}


def encode_sparse_maps(
    *,
    retriever: Any,
    query_by_id: dict[str, torch.Tensor],
    doc_by_id: dict[str, torch.Tensor],
    query_batch_size: int,
    doc_batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    query_ids = sorted(query_by_id)
    doc_ids = sorted(doc_by_id)
    log(f'encoding query sparse vectors: {len(query_ids)}')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        torch.stack([query_by_id[query_id] for query_id in query_ids]),
        scoring=scoring,
        mode='hard',
        batch_size=query_batch_size,
        device=device,
    )
    log(f'encoding doc sparse vectors: {len(doc_ids)}')
    doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        torch.stack([doc_by_id[doc_id] for doc_id in doc_ids]),
        scoring=scoring,
        mode='hard',
        batch_size=doc_batch_size,
        device=device,
    )
    return dict(zip(query_ids, query_vectors)), dict(zip(doc_ids, doc_vectors))


def quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def stats(values: Sequence[float]) -> dict[str, Any]:
    return {
        'count': len(values),
        'mean': statistics.fmean(values) if values else None,
        'p10': quantile(values, 0.10),
        'p50': quantile(values, 0.50),
        'p90': quantile(values, 0.90),
    }


def build_pairwise_preferences(
    *,
    row: dict[str, Any],
    labels: Sequence[float],
    old_scores: Sequence[float],
    a11_scores: Sequence[float],
    base_scores: Sequence[float],
    max_negatives: int,
) -> list[dict[str, Any]]:
    if max_negatives <= 0:
        return []
    positives = positive_indices(labels)
    positive_set = set(positives)
    negatives = [index for index in range(len(labels)) if index not in positive_set]
    negatives.sort(key=lambda index: (float(old_scores[index]), -index), reverse=True)
    positives.sort(key=lambda index: (float(old_scores[index]), -index), reverse=True)
    doc_ids = [str(value) for value in row.get('candidate_doc_ids', ())]
    preferences: list[dict[str, Any]] = []
    for positive_index in positives:
        for negative_index in negatives:
            old_margin = float(old_scores[positive_index]) - float(old_scores[negative_index])
            if old_margin <= 0.0:
                continue
            preferences.append(
                {
                    'positive_index': int(positive_index),
                    'negative_index': int(negative_index),
                    'positive_doc_id': doc_ids[positive_index],
                    'negative_doc_id': doc_ids[negative_index],
                    'old_teacher_margin': old_margin,
                    'new_or_a11_margin': (
                        float(a11_scores[positive_index])
                        - float(a11_scores[negative_index])
                    ),
                    'base_dense_margin': (
                        float(base_scores[positive_index])
                        - float(base_scores[negative_index])
                    ),
                },
            )
            if len(preferences) >= max_negatives:
                return preferences
    return preferences


def enrich_rows(
    rows: list[dict[str, Any]],
    *,
    a11_scores_by_row: Sequence[list[float] | None],
    raw_query_vectors: dict[str, Any],
    raw_doc_vectors: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_doc_vector_list = list(raw_doc_vectors.values())
    raw_doc_df = sparse_df_counter(raw_doc_vector_list)
    raw_idf = build_idf(raw_doc_df, doc_count=len(raw_doc_vector_list))
    raw_macro_threshold = int(args.macro_df_ratio * max(1, len(raw_doc_vector_list)))
    raw_macro_atoms = {
        int(atom) for atom, count in raw_doc_df.items()
        if count > raw_macro_threshold
    }

    filtered_doc_vector_list = clip_sparse_vectors(
        raw_doc_vector_list,
        active_k=args.doc_active_k,
    )
    doc_ids = list(raw_doc_vectors.keys())
    filtered_doc_vectors = dict(zip(doc_ids, filtered_doc_vector_list))
    filtered_doc_df = sparse_df_counter(filtered_doc_vector_list)
    filtered_idf = build_idf(filtered_doc_df, doc_count=len(filtered_doc_vector_list))
    filtered_macro_threshold = int(args.macro_df_ratio * max(1, len(filtered_doc_vector_list)))
    filtered_macro_atoms = {
        int(atom) for atom, count in filtered_doc_df.items()
        if count > filtered_macro_threshold
    }
    allowed_query_atoms = atom_set_by_df_ratio(
        filtered_doc_df,
        doc_count=len(filtered_doc_vector_list),
        max_df_ratio=args.max_df_ratio,
    )
    filtered_query_vectors = {
        query_id: vector
        for query_id, vector in zip(
            raw_query_vectors.keys(),
            clip_sparse_vectors(
                list(raw_query_vectors.values()),
                active_k=args.query_active_k,
                allowed=allowed_query_atoms,
            ),
        )
    }

    enriched: list[dict[str, Any]] = []
    dropped_missing_scores = 0
    old_ranks: list[float] = []
    a11_ranks: list[float] = []
    base_ranks: list[float] = []
    old_margins: list[float] = []
    a11_margins: list[float] = []
    base_margins: list[float] = []
    pair_counts: list[float] = []
    raw_scores: list[float] = []
    filtered_scores: list[float] = []
    old_only_count = 0
    bridge_heavy_count = 0
    dataset_counts: Counter[str] = Counter()
    old_only_by_dataset: Counter[str] = Counter()
    bridge_heavy_by_dataset: Counter[str] = Counter()

    for row, a11_scores in zip(rows, a11_scores_by_row):
        if a11_scores is None:
            dropped_missing_scores += 1
            continue
        new_row = dict(row)
        new_row['candidate_doc_ids'] = [
            str(value) for value in row.get('candidate_doc_ids', ())[:args.candidate_k]
        ]
        labels = [float(value) for value in row.get('labels', ())[:args.candidate_k]]
        old_scores = [
            float(value) for value in row.get('old_teacher_scores', ())[:args.candidate_k]
        ]
        base_scores = [
            float(value) for value in row.get('base_dense_scores', ())[:args.candidate_k]
        ]
        a11_scores = [float(value) for value in a11_scores[:args.candidate_k]]

        old_rank = rank_best_positive(old_scores, labels)
        a11_rank = rank_best_positive(a11_scores, labels)
        base_rank = rank_best_positive(base_scores, labels)
        old_margin = positive_margin(old_scores, labels)
        a11_margin = positive_margin(a11_scores, labels)
        base_margin = positive_margin(base_scores, labels)
        best_positive = best_positive_index_by_score(old_scores, labels)
        positive_doc_id = (
            new_row['candidate_doc_ids'][best_positive]
            if best_positive is not None else None
        )

        raw_bridge = shared_pair_stats(
            raw_query_vectors.get(str(row['query_id'])),
            raw_doc_vectors.get(str(positive_doc_id)) if positive_doc_id else None,
            idf=raw_idf,
            macro_atoms=raw_macro_atoms,
        )
        filtered_bridge = shared_pair_stats(
            filtered_query_vectors.get(str(row['query_id'])),
            filtered_doc_vectors.get(str(positive_doc_id)) if positive_doc_id else None,
            idf=filtered_idf,
            macro_atoms=filtered_macro_atoms,
        )
        raw_score = float(raw_bridge['shared_atom_score_sum'])
        filtered_score = float(filtered_bridge['shared_atom_score_sum'])
        loss = raw_score - filtered_score
        loss_ratio = loss / max(1.0e-9, abs(raw_score)) if raw_score else 0.0

        old_only = bool(
            old_rank is not None
            and a11_rank is not None
            and old_rank <= args.old_good_rank
            and a11_rank > args.a11_late_rank
        )
        dataset = dataset_from_query_id(str(row.get('query_id', '')))
        bridge_heavy = bool(
            old_only
            or (
                dataset in {'fiqa', 'nfcorpus'}
                and raw_score > 0.0
                and loss_ratio >= 0.25
            )
            or float(raw_bridge['shared_macro_atom_count']) >= 2.0
        )

        preferences = build_pairwise_preferences(
            row=new_row,
            labels=labels,
            old_scores=old_scores,
            a11_scores=a11_scores,
            base_scores=base_scores,
            max_negatives=args.pairwise_negatives,
        )

        new_row['teacher_v2_schema_version'] = 1
        new_row['new_or_a11_scores'] = a11_scores
        new_row['new_or_a11_scores_minmax'] = minmax(a11_scores)
        new_row['new_or_a11_score_source'] = 'a11_checkpoint_sparse_dot_hard'
        new_row['new_or_a11_best_positive_rank'] = int(a11_rank) if a11_rank is not None else None
        new_row['new_or_a11_positive_margin'] = a11_margin
        new_row['base_dense_best_positive_rank'] = int(base_rank) if base_rank is not None else None
        new_row['base_dense_positive_margin'] = base_margin
        new_row['old_teacher_best_positive_rank'] = int(old_rank) if old_rank is not None else None
        new_row['old_teacher_positive_margin'] = old_margin
        new_row['old_teacher_pairwise_preferences'] = preferences
        new_row['old_only_positive_flag'] = old_only
        new_row['bridge_heavy_slice'] = bridge_heavy
        new_row['bridge_positive_doc_id'] = positive_doc_id
        new_row['bridge_positive_index'] = int(best_positive) if best_positive is not None else None
        new_row['raw_shared_atom_bridge_stats'] = raw_bridge
        new_row['filtered_shared_atom_bridge_stats'] = filtered_bridge
        new_row['bridge_score_loss'] = float(loss)
        new_row['bridge_score_loss_ratio'] = float(loss_ratio)

        enriched.append(new_row)
        dataset_counts[dataset] += 1
        if old_rank is not None:
            old_ranks.append(float(old_rank))
        if a11_rank is not None:
            a11_ranks.append(float(a11_rank))
        if base_rank is not None:
            base_ranks.append(float(base_rank))
        if old_margin is not None:
            old_margins.append(float(old_margin))
        if a11_margin is not None:
            a11_margins.append(float(a11_margin))
        if base_margin is not None:
            base_margins.append(float(base_margin))
        pair_counts.append(float(len(preferences)))
        raw_scores.append(raw_score)
        filtered_scores.append(filtered_score)
        if old_only:
            old_only_count += 1
            old_only_by_dataset[dataset] += 1
        if bridge_heavy:
            bridge_heavy_count += 1
            bridge_heavy_by_dataset[dataset] += 1

    summary = {
        'kept_rows': len(enriched),
        'dropped_missing_a11_scores': dropped_missing_scores,
        'dataset_counts': dict(dataset_counts),
        'old_only_positive_count': old_only_count,
        'old_only_positive_rate': old_only_count / max(1, len(enriched)),
        'bridge_heavy_slice_count': bridge_heavy_count,
        'bridge_heavy_slice_rate': bridge_heavy_count / max(1, len(enriched)),
        'old_only_positive_by_dataset': dict(old_only_by_dataset),
        'bridge_heavy_slice_by_dataset': dict(bridge_heavy_by_dataset),
        'old_rank_stats': stats(old_ranks),
        'new_or_a11_rank_stats': stats(a11_ranks),
        'base_dense_rank_stats': stats(base_ranks),
        'old_margin_stats': stats(old_margins),
        'new_or_a11_margin_stats': stats(a11_margins),
        'base_dense_margin_stats': stats(base_margins),
        'pairwise_preference_count_stats': stats(pair_counts),
        'raw_bridge_score_stats': stats(raw_scores),
        'filtered_bridge_score_stats': stats(filtered_scores),
        'raw_doc_atoms': len(raw_doc_df),
        'filtered_doc_atoms': len(filtered_doc_df),
        'raw_macro_atoms': len(raw_macro_atoms),
        'filtered_macro_atoms': len(filtered_macro_atoms),
        'allowed_query_atoms': len(allowed_query_atoms or []),
    }
    return enriched, summary


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    if args.batch_size <= 0:
        raise ValueError('--batch-size must be positive')
    if args.query_batch_size <= 0 or args.doc_batch_size <= 0:
        raise ValueError('sparse vector batch sizes must be positive')
    if args.output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f'output root exists: {args.output_root}')
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    log(f'loading rows from {args.input_root}')
    raw_rows = read_jsonl(args.input_root / 'candidate_rows.jsonl')
    if args.max_rows > 0:
        raw_rows = raw_rows[:args.max_rows]
    usable_rows = [
        row for row in raw_rows
        if row_is_usable(row, candidate_k=args.candidate_k)
    ]
    log(f'usable rows: {len(usable_rows)} / {len(raw_rows)}')

    query_ids = {str(row['query_id']) for row in usable_rows}
    doc_ids = {
        str(doc_id)
        for row in usable_rows
        for doc_id in row.get('candidate_doc_ids', ())[:args.candidate_k]
    }
    log(f'loading embeddings: queries={len(query_ids)} docs={len(doc_ids)}')
    query_by_id = load_embedding_map(args.input_root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(args.input_root / 'documents.jsonl', doc_ids)
    rows_with_embeddings = [
        row for row in usable_rows
        if str(row['query_id']) in query_by_id
        and all(
            str(doc_id) in doc_by_id
            for doc_id in row.get('candidate_doc_ids', ())[:args.candidate_k]
        )
    ]
    log(
        'rows after embedding filter: '
        f'{len(rows_with_embeddings)} / {len(usable_rows)}',
    )

    filtered_query_ids = {str(row['query_id']) for row in rows_with_embeddings}
    filtered_doc_ids = {
        str(doc_id)
        for row in rows_with_embeddings
        for doc_id in row.get('candidate_doc_ids', ())[:args.candidate_k]
    }
    query_by_id = {key: value for key, value in query_by_id.items() if key in filtered_query_ids}
    doc_by_id = {key: value for key, value in doc_by_id.items() if key in filtered_doc_ids}

    device = resolve_torch_device(args.device)
    log(f'loading A11 checkpoint: {args.a11_checkpoint}')
    retriever = load_retriever(args.a11_checkpoint, device=device)
    log('scoring rows with A11 checkpoint')
    a11_scores_by_row = score_rows_with_checkpoint(
        rows_with_embeddings,
        query_by_id=query_by_id,
        doc_by_id=doc_by_id,
        retriever=retriever,
        candidate_k=args.candidate_k,
        batch_size=args.batch_size,
        device=device,
    )
    raw_query_vectors, raw_doc_vectors = encode_sparse_maps(
        retriever=retriever,
        query_by_id=query_by_id,
        doc_by_id=doc_by_id,
        query_batch_size=args.query_batch_size,
        doc_batch_size=args.doc_batch_size,
        device=device,
    )
    output_rows, enrich_summary = enrich_rows(
        rows_with_embeddings,
        a11_scores_by_row=a11_scores_by_row,
        raw_query_vectors=raw_query_vectors,
        raw_doc_vectors=raw_doc_vectors,
        args=args,
    )

    rows_path = args.output_root / 'candidate_rows.jsonl'
    log(f'writing rows: {rows_path}')
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in output_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    link_or_copy(args.input_root / 'queries.jsonl', args.output_root / 'queries.jsonl')
    link_or_copy(args.input_root / 'documents.jsonl', args.output_root / 'documents.jsonl')

    summary = {
        'artifact': 'm330_teacher_v2_rows',
        'teacher_v2_schema_version': 1,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.perf_counter() - started,
        'input_root': str(args.input_root),
        'output_root': str(args.output_root),
        'a11_checkpoint': str(args.a11_checkpoint),
        'candidate_k': int(args.candidate_k),
        'max_rows': int(args.max_rows),
        'raw_rows': len(raw_rows),
        'usable_rows_before_embedding_filter': len(usable_rows),
        'rows_after_embedding_filter': len(rows_with_embeddings),
        'query_embeddings_loaded': len(query_by_id),
        'doc_embeddings_loaded': len(doc_by_id),
        'query_active_k': int(args.query_active_k),
        'doc_active_k': int(args.doc_active_k),
        'max_df_ratio': float(args.max_df_ratio),
        'macro_df_ratio': float(args.macro_df_ratio),
        'old_good_rank': int(args.old_good_rank),
        'a11_late_rank': int(args.a11_late_rank),
        'pairwise_negatives': int(args.pairwise_negatives),
        'bridge_heavy_definition': (
            'old_only OR dataset in {fiqa,nfcorpus} with >=25% raw-to-filtered '
            'shared-score loss OR raw shared macro atom count >= 2'
        ),
        **enrich_summary,
    }
    for name in (
        'm330_teacher_v2_rows_summary.json',
        'm323_old_teacher_candidate_rows_summary.json',
    ):
        with (args.output_root / name).open('w', encoding='utf-8') as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write('\n')
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
