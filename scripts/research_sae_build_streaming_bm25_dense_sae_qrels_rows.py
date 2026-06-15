#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
from pathlib import Path
import random
from typing import Any, Sequence

import torch

from research_sae_build_streaming_bm25_dense_qrels_rows import (
    add_rank_scores,
    append_unique,
    ranking_ids,
    read_jsonl,
    read_qrels,
    rrf_fusion,
    score_map,
    stream_rankings,
    two_way_minmax_fusion,
    update_heap,
    write_filtered_jsonl_lenient,
)
from research_sae_build_streaming_dense_qrels_rows import load_selected_queries
from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    load_retriever,
    minmax_bm25_sae_fusion,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build Stage-B rows with BM25, dense, SAE, qrels, and explicit '
            'lost-by-fusion source diagnostics. This is the correctness-first '
            'M160 continuation builder: it refuses legacy 768-d inputs, emits '
            'nonzero BM25 and SAE source scores, and keeps test qrels out of '
            'train rows by construction.'
        ),
    )
    parser.add_argument('--beir-root', type=Path, required=True)
    parser.add_argument('--materialized-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--bm25-use-embedded-documents',
        action='store_true',
        help=(
            'Score BM25 from documents.jsonl instead of documents.input.jsonl. '
            'Strict Stage-B rows need every candidate to have an embedding; '
            'using the larger input-only BM25 surface can introduce documents '
            'that cannot be trained and must later be dropped.'
        ),
    )
    parser.add_argument('--qrel-split', action='append', required=True)
    parser.add_argument('--sae-checkpoint', type=Path, required=True)
    parser.add_argument(
        '--selected-query-ids',
        type=Path,
        default=None,
        help=(
            'Optional newline-delimited query ids to score. This is used by '
            'the sharded Stage-B builder so every shard owns an explicit query '
            'set and the collector can verify exact coverage before merging.'
        ),
    )
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--candidate-k', type=int, default=192)
    parser.add_argument('--dense-top-k', type=int, default=500)
    parser.add_argument('--bm25-top-k', type=int, default=500)
    parser.add_argument('--sae-top-k', type=int, default=500)
    parser.add_argument('--source-top-k', type=int, default=500)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--query-batch-size', type=int, default=128)
    parser.add_argument('--sae-doc-batch-size', type=int, default=4096)
    parser.add_argument('--sae-doc-active-k', type=int, default=64)
    parser.add_argument('--sae-query-active-k', type=int, default=80)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--expected-features', type=int, default=16384)
    parser.add_argument('--seed', type=int, default=1609)
    parser.add_argument('--split', default='train')
    parser.add_argument(
        '--query-selection-mode',
        choices=('sorted', 'random'),
        default='sorted',
        help='How to pick qrel queries before full-corpus scoring.',
    )
    parser.add_argument(
        '--query-pool-size',
        type=int,
        default=0,
        help=(
            'Score this many queries, then keep max-queries rows by hard-row '
            'priority. Use 0 to score only max-queries.'
        ),
    )
    parser.add_argument(
        '--source-family',
        default='ii42_m160_streaming_bm25_dense_sae',
    )
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--bm25-max-df-ratio', type=float, default=0.30)
    parser.add_argument('--teacher-dense-weight', type=float, default=1.0)
    parser.add_argument('--teacher-fusion-rank-weight', type=float, default=0.35)
    parser.add_argument('--teacher-bm25-rank-weight', type=float, default=0.15)
    parser.add_argument('--teacher-sae-rank-weight', type=float, default=0.25)
    parser.add_argument('--row-weight-default', type=float, default=1.0)
    parser.add_argument('--row-weight-bm25-sae-hit', type=float, default=1.25)
    parser.add_argument('--row-weight-bm25-hit', type=float, default=1.25)
    parser.add_argument('--row-weight-dense-hit', type=float, default=3.0)
    parser.add_argument('--row-weight-sae-lost', type=float, default=4.0)
    parser.add_argument('--row-weight-bm25-lost', type=float, default=3.0)
    parser.add_argument('--row-weight-dense-gap', type=float, default=4.5)
    parser.add_argument('--row-weight-rank-regression', type=float, default=4.0)
    parser.add_argument('--row-weight-bm25-false-positive', type=float, default=5.0)
    parser.add_argument('--row-weight-score-low', type=float, default=2.5)
    parser.add_argument('--row-weight-not-retrieved', type=float, default=3.0)
    parser.add_argument('--rank-regression-anchor-top-k', type=int, default=50)
    parser.add_argument('--rank-regression-margin', type=int, default=12)
    return parser.parse_args()


HARD_CATEGORY_PRIORITY = {
    'dense_only_representation_gap': 0,
    'bm25_dense_hit_sae_gap': 1,
    'sae_positive_lost_by_fusion': 2,
    'bm25_positive_lost_by_fusion': 3,
    'bm25_sae_rank_regression': 4,
    'high_bm25_false_positive': 5,
    'not_retrieved_by_controls': 6,
    'bm25_sae_hit': 7,
}


def select_qrels_for_surface(
    qrels: dict[str, dict[str, float]],
    *,
    max_queries: int,
    query_pool_size: int,
    mode: str,
    rng: random.Random,
) -> dict[str, dict[str, float]]:
    if max_queries <= 0:
        limit = query_pool_size if query_pool_size > 0 else len(qrels)
    else:
        limit = max(max_queries, query_pool_size)
    if limit <= 0 or len(qrels) <= limit:
        return dict(sorted(qrels.items()))
    selected = sorted(qrels)
    if mode == 'random':
        rng.shuffle(selected)
    elif mode != 'sorted':
        raise ValueError(f'unsupported query selection mode: {mode}')
    selected = selected[:limit]
    return {query_id: qrels[query_id] for query_id in sorted(selected)}


def read_selected_query_ids(path: Path) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            query_id = line.strip()
            if not query_id:
                continue
            if query_id in seen:
                raise ValueError(f'duplicate selected query id: {query_id}')
            seen.add(query_id)
            output.append(query_id)
    if not output:
        raise ValueError(f'selected query file is empty: {path}')
    return output


def validate_qrel_docs_are_materialized(
    *,
    documents_path: Path,
    qrels: dict[str, dict[str, float]],
    report_path: Path,
) -> None:
    required_docs = {
        str(doc_id)
        for values in qrels.values()
        for doc_id in values
    }
    if not required_docs:
        raise ValueError('qrels contain no positive documents')
    found_docs: set[str] = set()
    for row in read_jsonl(documents_path):
        row_id = str(row.get('id'))
        if row_id in required_docs:
            found_docs.add(row_id)
            if len(found_docs) >= len(required_docs):
                break
    missing_docs = required_docs - found_docs
    if not missing_docs:
        return
    missing_by_query: dict[str, list[str]] = {}
    for query_id, values in qrels.items():
        missing = sorted(str(doc_id) for doc_id in values if doc_id in missing_docs)
        if missing:
            missing_by_query[query_id] = missing
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        report_path,
        {
            'documents_path': str(documents_path),
            'missing_doc_count': len(missing_docs),
            'missing_doc_sample': sorted(missing_docs)[:50],
            'missing_query_count': len(missing_by_query),
            'missing_query_sample': dict(
                list(sorted(missing_by_query.items()))[:20],
            ),
            'required_doc_count': len(required_docs),
        },
    )
    sample = ', '.join(sorted(missing_docs)[:5])
    raise ValueError(
        'qrels reference documents missing from materialized corpus: '
        f'{sample}; report={report_path}',
    )


def keep_hard_rows(
    rows: Sequence[dict[str, Any]],
    *,
    max_rows: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if max_rows <= 0 or len(rows) <= max_rows:
        return list(rows)
    indexed = [(rng.random(), row) for row in rows]
    # Use a random tie breaker inside each category so hard-pool selection
    # does not repeatedly keep the lowest lexical query ids.
    indexed.sort(
        key=lambda item: (
            HARD_CATEGORY_PRIORITY.get(str(item[1].get('row_category')), 99),
            item[0],
        ),
    )
    return [row for _tie_breaker, row in indexed[:max_rows]]


def validate_checkpoint(
    checkpoint: Path,
    *,
    expected_dim: int,
    expected_features: int,
) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = payload.get('model') or payload
    if not isinstance(state, dict):
        raise ValueError(f'checkpoint has no model state: {checkpoint}')
    encoder_weight = state.get('query_sae.encoder.weight')
    if not isinstance(encoder_weight, torch.Tensor) or encoder_weight.ndim != 2:
        raise ValueError(f'cannot infer query encoder shape: {checkpoint}')
    features, dim = int(encoder_weight.shape[0]), int(encoder_weight.shape[1])
    if dim != expected_dim:
        raise ValueError(
            f'checkpoint d_model mismatch: {dim} != {expected_dim}',
        )
    if features != expected_features:
        raise ValueError(
            f'checkpoint n_features mismatch: {features} != '
            f'{expected_features}',
        )
    config = payload.get('config') if isinstance(payload, dict) else None
    return {
        'checkpoint': str(checkpoint),
        'config': config if isinstance(config, dict) else {},
        'd_model': dim,
        'n_features': features,
    }


def validate_tensor_dim(
    name: str,
    tensor: torch.Tensor,
    *,
    expected_dim: int,
) -> None:
    if tensor.ndim != 2:
        raise ValueError(f'{name} embeddings must be 2D, got {tensor.shape}')
    if int(tensor.shape[1]) != expected_dim:
        raise ValueError(
            f'{name} embedding dim mismatch: {tensor.shape[1]} != '
            f'{expected_dim}',
        )


def clip_vector_list(
    vectors: Sequence[Any],
    *,
    active_k: int,
) -> list[Any]:
    if active_k <= 0:
        return list(vectors)
    return clip_sparse_vectors(vectors, active_k=active_k)


def build_query_feature_index(
    query_vectors: Sequence[Any],
) -> dict[int, list[tuple[int, float]]]:
    output: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for query_index, vector in enumerate(query_vectors):
        indices = vector.indices.detach().cpu().tolist()
        values = vector.values.detach().cpu().tolist()
        for feature, value in zip(indices, values):
            output[int(feature)].append((query_index, float(value)))
    return output


def stream_sae_rankings(
    *,
    documents_path: Path,
    query_embeddings: torch.Tensor,
    checkpoint: Path,
    top_k: int,
    doc_batch_size: int,
    query_active_k: int,
    doc_active_k: int,
    device: torch.device,
) -> tuple[list[list[tuple[str, float]]], dict[str, Any]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    retriever = load_retriever(checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=max(1, min(512, int(query_embeddings.size(0)))),
        device=device,
    )
    query_vectors = clip_vector_list(query_vectors, active_k=query_active_k)
    query_by_feature = build_query_feature_index(query_vectors)
    heaps: list[list[tuple[float, str]]] = [
        [] for _index in range(query_embeddings.size(0))
    ]
    doc_ids: list[str] = []
    doc_embeddings: list[torch.Tensor] = []
    docs_seen = 0
    postings_touched = 0
    accumulator_entries = 0

    def flush_docs() -> None:
        nonlocal doc_ids, doc_embeddings, postings_touched
        nonlocal accumulator_entries
        if not doc_embeddings:
            return
        vectors = encode_sparse_vectors(
            retriever.query_sae,
            torch.stack(doc_embeddings),
            scoring=scoring,
            mode='hard',
            batch_size=doc_batch_size,
            device=device,
        )
        vectors = clip_vector_list(vectors, active_k=doc_active_k)
        for doc_id, vector in zip(doc_ids, vectors):
            scores: dict[int, float] = defaultdict(float)
            indices = vector.indices.detach().cpu().tolist()
            values = vector.values.detach().cpu().tolist()
            for feature, doc_value in zip(indices, values):
                query_postings = query_by_feature.get(int(feature), ())
                postings_touched += len(query_postings)
                for query_index, query_value in query_postings:
                    scores[query_index] += float(query_value) * float(doc_value)
            accumulator_entries += len(scores)
            for query_index, raw_score in scores.items():
                update_heap(
                    heaps[query_index],
                    score=float(scoring.score_scale) * float(raw_score),
                    doc_id=doc_id,
                    top_k=top_k,
                )
        doc_ids = []
        doc_embeddings = []

    for row in read_jsonl(documents_path):
        embedding = row.get('embedding')
        if isinstance(embedding, list):
            if len(embedding) != query_embeddings.size(1):
                raise ValueError(
                    'document embedding dim mismatch for '
                    f'{row.get("id")}: {len(embedding)} != '
                    f'{query_embeddings.size(1)}',
                )
            doc_ids.append(str(row['id']))
            doc_embeddings.append(torch.tensor(embedding, dtype=torch.float32))
        docs_seen += 1
        if len(doc_embeddings) >= doc_batch_size:
            flush_docs()
        if docs_seen % 500000 == 0:
            print(f'[m160_sae_rows] SAE docs={docs_seen}', flush=True)
    flush_docs()

    rankings = [
        [(doc_id, score) for score, doc_id in sorted(heap, reverse=True)]
        for heap in heaps
    ]
    return rankings, {
        'sae_accumulator_entries': accumulator_entries,
        'sae_doc_active_k': doc_active_k,
        'sae_docs_seen': docs_seen,
        'sae_postings_touched': postings_touched,
        'sae_query_active_k': query_active_k,
        'sae_top_k': top_k,
    }


def rank_map(ranking: Sequence[tuple[str, float]]) -> dict[str, int]:
    return {doc_id: index for index, (doc_id, _score) in enumerate(ranking, 1)}


def best_relevant_rank(
    relevant: set[str],
    ranking: Sequence[tuple[str, float]],
) -> int | None:
    ranks = [
        index
        for index, (doc_id, _score) in enumerate(ranking, 1)
        if doc_id in relevant
    ]
    if not ranks:
        return None
    return min(ranks)


def row_category(
    *,
    relevant: set[str],
    dense: Sequence[tuple[str, float]],
    bm25: Sequence[tuple[str, float]],
    sae: Sequence[tuple[str, float]],
    bm25_dense: Sequence[tuple[str, float]],
    bm25_sae: Sequence[tuple[str, float]],
    top_k: int,
    rank_regression_anchor_top_k: int,
    rank_regression_margin: int,
) -> str:
    dense_set = {doc_id for doc_id, _score in dense[:top_k]}
    bm25_set = {doc_id for doc_id, _score in bm25[:top_k]}
    sae_set = {doc_id for doc_id, _score in sae[:top_k]}
    bm25_dense_set = {doc_id for doc_id, _score in bm25_dense[:top_k]}
    bm25_sae_set = {doc_id for doc_id, _score in bm25_sae[:top_k]}
    if relevant & bm25_sae_set:
        bm25_sae_rank = best_relevant_rank(relevant, bm25_sae)
        dense_rank = best_relevant_rank(relevant, dense)
        sae_rank = best_relevant_rank(relevant, sae)
        anchor_ranks = [
            rank for rank in (dense_rank, sae_rank) if rank is not None
        ]
        anchor_rank = min(anchor_ranks) if anchor_ranks else None
        if (
            bm25_sae_rank is not None
            and anchor_rank is not None
            and anchor_rank <= rank_regression_anchor_top_k
            and bm25_sae_rank > anchor_rank + rank_regression_margin
        ):
            return 'bm25_sae_rank_regression'
        return 'bm25_sae_hit'
    if relevant & sae_set:
        return 'sae_positive_lost_by_fusion'
    if relevant & bm25_set:
        return 'bm25_positive_lost_by_fusion'
    if relevant & dense_set:
        return 'dense_only_representation_gap'
    if relevant & bm25_dense_set:
        return 'bm25_dense_hit_sae_gap'
    if bm25_set and not (relevant & bm25_set):
        return 'high_bm25_false_positive'
    return 'not_retrieved_by_controls'


def category_weight(
    *,
    category: str,
    args: argparse.Namespace,
) -> float:
    if category == 'bm25_sae_hit':
        return float(args.row_weight_bm25_sae_hit)
    if category == 'sae_positive_lost_by_fusion':
        return float(args.row_weight_sae_lost)
    if category == 'bm25_positive_lost_by_fusion':
        return float(args.row_weight_bm25_lost)
    if category in {'dense_only_representation_gap', 'bm25_dense_hit_sae_gap'}:
        return float(args.row_weight_dense_gap)
    if category == 'bm25_sae_rank_regression':
        return float(args.row_weight_rank_regression)
    if category == 'high_bm25_false_positive':
        return float(args.row_weight_bm25_false_positive)
    if category == 'not_retrieved_by_controls':
        return float(args.row_weight_not_retrieved)
    return float(args.row_weight_default)


def build_candidate_row(
    *,
    query_id: str,
    relevant: Sequence[str],
    dense: Sequence[tuple[str, float]],
    bm25: Sequence[tuple[str, float]],
    sae: Sequence[tuple[str, float]],
    bm25_dense: Sequence[tuple[str, float]],
    bm25_dense_rrf: Sequence[tuple[str, float]],
    bm25_sae: Sequence[tuple[str, float]],
    bm25_sae_rrf: Sequence[tuple[str, float]],
    args: argparse.Namespace,
    rng: random.Random,
) -> dict[str, Any]:
    relevant_set = set(relevant)
    category = row_category(
        relevant=relevant_set,
        dense=dense,
        bm25=bm25,
        sae=sae,
        bm25_dense=bm25_dense,
        bm25_sae=bm25_sae,
        top_k=args.source_top_k,
        rank_regression_anchor_top_k=args.rank_regression_anchor_top_k,
        rank_regression_margin=args.rank_regression_margin,
    )

    ordered: list[str] = []
    seen: set[str] = set()
    for doc_id in relevant:
        append_unique(ordered, str(doc_id), seen)
    source_lists = [
        ranking_ids(bm25, top_k=args.source_top_k),
        ranking_ids(sae, top_k=args.source_top_k),
        ranking_ids(dense, top_k=args.source_top_k),
        ranking_ids(bm25_sae, top_k=args.source_top_k),
        ranking_ids(bm25_dense, top_k=args.source_top_k),
        ranking_ids(bm25_sae_rrf, top_k=args.source_top_k),
        ranking_ids(bm25_dense_rrf, top_k=args.source_top_k),
    ]
    for rank in range(args.source_top_k):
        for values in source_lists:
            if rank < len(values):
                append_unique(ordered, values[rank], seen)
        if len(ordered) >= args.candidate_k * 8:
            break

    positives = [doc_id for doc_id in ordered if doc_id in relevant_set]
    negatives = [doc_id for doc_id in ordered if doc_id not in relevant_set]
    retained = (positives + negatives)[:args.candidate_k]
    rng.shuffle(retained)
    if not any(doc_id in relevant_set for doc_id in retained):
        raise ValueError(f'candidate row lost positives: {query_id}')

    dense_raw = score_map(dense)
    bm25_raw = score_map(bm25)
    sae_raw = score_map(sae)
    bm25_dense_raw = score_map(bm25_dense)
    bm25_sae_raw = score_map(bm25_sae)
    ranks = {
        'bm25': rank_map(bm25),
        'dense': rank_map(dense),
        'sae': rank_map(sae),
        'bm25_dense': rank_map(bm25_dense),
        'bm25_sae': rank_map(bm25_sae),
    }

    teacher_scores: dict[str, float] = {}
    for doc_id, score in dense_raw.items():
        teacher_scores[doc_id] = args.teacher_dense_weight * score
    add_rank_scores(
        teacher_scores,
        bm25_dense,
        weight=args.teacher_fusion_rank_weight,
        top_k=args.source_top_k,
    )
    add_rank_scores(
        teacher_scores,
        bm25,
        weight=args.teacher_bm25_rank_weight,
        top_k=args.source_top_k,
    )
    add_rank_scores(
        teacher_scores,
        sae,
        weight=args.teacher_sae_rank_weight,
        top_k=args.source_top_k,
    )

    def rank_array(name: str) -> list[int]:
        source = ranks[name]
        return [int(source.get(doc_id, 0)) for doc_id in retained]

    return {
        'bm25_dense_scores': [
            bm25_dense_raw.get(doc_id, 0.0) for doc_id in retained
        ],
        'bm25_dense_ranks': rank_array('bm25_dense'),
        'bm25_ranks': rank_array('bm25'),
        'bm25_sae_scores': [
            bm25_sae_raw.get(doc_id, 0.0) for doc_id in retained
        ],
        'bm25_sae_ranks': rank_array('bm25_sae'),
        'bm25_scores': [bm25_raw.get(doc_id, 0.0) for doc_id in retained],
        'candidate_doc_ids': retained,
        'dense_ranks': rank_array('dense'),
        'dense_raw_scores': [dense_raw.get(doc_id, 0.0) for doc_id in retained],
        'dense_scores': [
            teacher_scores.get(doc_id, 0.0) for doc_id in retained
        ],
        'id': f'm160-bm25-dense-sae:{args.split}:{query_id}',
        'labels': [1.0 if doc_id in relevant_set else 0.0 for doc_id in retained],
        'query_id': query_id,
        'row_category': category,
        'row_weight': category_weight(category=category, args=args),
        'sae_ranks': rank_array('sae'),
        'sae_source_scores': [sae_raw.get(doc_id, 0.0) for doc_id in retained],
        'source_family': args.source_family,
        'split': args.split,
    }


def drop_rows_with_missing_docs(
    rows: Sequence[dict[str, Any]],
    *,
    missing_docs: set[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    kept: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for row in rows:
        candidate_docs = {str(doc_id) for doc_id in row['candidate_doc_ids']}
        if candidate_docs & missing_docs:
            dropped[str(row.get('row_category') or 'unknown')] += 1
            continue
        kept.append(row)
    return kept, dropped


def validate_score_surface(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    bm25_nonzero = 0
    dense_nonzero = 0
    sae_nonzero = 0
    bm25_sae_ranked = 0
    for row in rows:
        bm25_nonzero += sum(
            1 for value in row['bm25_scores'] if abs(float(value)) > 0.0
        )
        dense_nonzero += sum(
            1 for value in row['dense_scores'] if abs(float(value)) > 0.0
        )
        sae_nonzero += sum(
            1 for value in row['sae_source_scores'] if abs(float(value)) > 0.0
        )
        bm25_sae_ranked += sum(1 for value in row['bm25_sae_ranks'] if value > 0)
    if bm25_nonzero == 0:
        raise ValueError('all BM25 scores are zero')
    if dense_nonzero == 0:
        raise ValueError('all dense teacher scores are zero')
    if sae_nonzero == 0:
        raise ValueError('all SAE source scores are zero')
    if bm25_sae_ranked == 0:
        raise ValueError('all BM25+SAE source ranks are zero')
    return {
        'bm25_nonzero_scores': bm25_nonzero,
        'bm25_sae_ranked_candidates': bm25_sae_ranked,
        'dense_nonzero_scores': dense_nonzero,
        'sae_nonzero_scores': sae_nonzero,
    }


def main() -> int:
    args = parse_args()
    if args.split == 'train' and 'test' in set(args.qrel_split):
        raise ValueError('refusing to use test qrels for train rows')
    rng = random.Random(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    checkpoint_info = validate_checkpoint(
        args.sae_checkpoint,
        expected_dim=args.expected_dim,
        expected_features=args.expected_features,
    )

    dataset_root = args.materialized_root / args.dataset
    documents_path = dataset_root / 'documents.jsonl'
    bm25_documents_path = documents_path
    if not args.bm25_use_embedded_documents:
        bm25_documents_path = dataset_root / 'documents.input.jsonl'
    if not bm25_documents_path.exists():
        bm25_documents_path = documents_path
    queries_path = dataset_root / 'queries.jsonl'
    if not documents_path.exists():
        raise FileNotFoundError(documents_path)
    if not queries_path.exists():
        raise FileNotFoundError(queries_path)

    all_qrels = read_qrels(
        beir_root=args.beir_root,
        dataset=args.dataset,
        splits=args.qrel_split,
    )
    selected_query_ids: list[str] | None = None
    if args.selected_query_ids is not None:
        selected_query_ids = read_selected_query_ids(args.selected_query_ids)
        missing = [query_id for query_id in selected_query_ids
                   if query_id not in all_qrels]
        if missing:
            sample = ', '.join(missing[:5])
            raise ValueError(
                'selected query ids are missing from qrels: '
                f'{sample}',
            )
        qrels = {
            query_id: all_qrels[query_id]
            for query_id in selected_query_ids
        }
    else:
        qrels = select_qrels_for_surface(
            all_qrels,
            max_queries=args.max_queries,
            query_pool_size=args.query_pool_size,
            mode=args.query_selection_mode,
            rng=rng,
        )
    query_ids, query_texts, query_embeddings = load_selected_queries(
        queries_path,
        set(qrels),
    )
    validate_tensor_dim(
        'query',
        query_embeddings,
        expected_dim=args.expected_dim,
    )
    qrels = {query_id: qrels[query_id] for query_id in query_ids}
    args.output_root.mkdir(parents=True, exist_ok=True)
    validate_qrel_docs_are_materialized(
        documents_path=documents_path,
        qrels=qrels,
        report_path=args.output_root / 'missing_qrel_docs.json',
    )
    print(
        '[m160_sae_rows] selected '
        f'dataset={args.dataset} queries={len(query_ids)} '
        f'qrels={sum(len(values) for values in qrels.values())}',
        flush=True,
    )

    dense_rankings, bm25_rankings, diagnostics = stream_rankings(
        documents_path=documents_path,
        bm25_documents_path=bm25_documents_path,
        query_embeddings=query_embeddings,
        query_texts=query_texts,
        dense_top_k=args.dense_top_k,
        bm25_top_k=args.bm25_top_k,
        doc_batch_size=args.doc_batch_size,
        query_batch_size=args.query_batch_size,
        device=device,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        bm25_max_df_ratio=args.bm25_max_df_ratio,
    )
    sae_rankings, sae_diagnostics = stream_sae_rankings(
        documents_path=documents_path,
        query_embeddings=query_embeddings,
        checkpoint=args.sae_checkpoint,
        top_k=args.sae_top_k,
        doc_batch_size=args.sae_doc_batch_size,
        query_active_k=args.sae_query_active_k,
        doc_active_k=args.sae_doc_active_k,
        device=device,
    )

    wanted_docs: set[str] = set()
    categories: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    rankings_path = args.output_root / 'streaming_bm25_dense_sae_rankings.jsonl'
    with rankings_path.open('w', encoding='utf-8') as rankings_output:
        for query_id, dense, bm25, sae in zip(
            query_ids,
            dense_rankings,
            bm25_rankings,
            sae_rankings,
        ):
            relevant = sorted(qrels[query_id])
            bm25_dense = two_way_minmax_fusion(
                dense,
                bm25,
                top_k=args.source_top_k,
            )
            bm25_dense_rrf = rrf_fusion(
                [dense, bm25],
                top_k=args.source_top_k,
            )
            bm25_sae = minmax_bm25_sae_fusion(
                sae,
                bm25,
                weight_sae=1.0,
                weight_bm25=1.0,
                mode='residual',
                top_k=args.source_top_k,
            )
            bm25_sae_rrf = rrf_fusion(
                [sae, bm25],
                top_k=args.source_top_k,
            )
            ranking_row = {
                'query_id': query_id,
                'relevant': relevant,
                'bm25': bm25,
                'dense': dense,
                'sae': sae,
                'bm25_dense_rrf': bm25_dense_rrf,
                'bm25_dense_score_fusion': bm25_dense,
                'bm25_sae_rrf': bm25_sae_rrf,
                'bm25_sae_score_fusion': bm25_sae,
            }
            rankings_output.write(json.dumps(ranking_row, sort_keys=True) + '\n')
            row = build_candidate_row(
                query_id=query_id,
                relevant=relevant,
                dense=dense,
                bm25=bm25,
                sae=sae,
                bm25_dense=bm25_dense,
                bm25_dense_rrf=bm25_dense_rrf,
                bm25_sae=bm25_sae,
                bm25_sae_rrf=bm25_sae_rrf,
                args=args,
                rng=rng,
            )
            rows.append(row)
            categories[str(row['row_category'])] += 1
            wanted_docs.update(str(doc_id) for doc_id in row['candidate_doc_ids'])

    rows_before_hard_filter = len(rows)
    rows = keep_hard_rows(rows, max_rows=args.max_queries, rng=rng)
    categories = Counter(str(row['row_category']) for row in rows)
    wanted_docs = {
        str(doc_id)
        for row in rows
        for doc_id in row['candidate_doc_ids']
    }

    written_docs, missing_docs = write_filtered_jsonl_lenient(
        input_path=documents_path,
        output_path=args.output_root / 'documents.jsonl',
        wanted_ids=wanted_docs,
    )
    dropped_missing_categories: Counter[str] = Counter()
    dropped_missing_docs = 0
    if missing_docs:
        missing_by_query: dict[str, list[str]] = {}
        for row in rows:
            missing = [
                str(doc_id)
                for doc_id in row['candidate_doc_ids']
                if str(doc_id) in missing_docs
            ]
            if missing:
                missing_by_query[str(row['query_id'])] = sorted(missing)
        write_json(
            args.output_root / 'missing_candidate_docs.json',
            {
                'documents_path': str(documents_path),
                'missing_doc_count': len(missing_docs),
                'missing_doc_sample': sorted(missing_docs)[:50],
                'missing_query_count': len(missing_by_query),
                'missing_query_sample': dict(
                    list(sorted(missing_by_query.items()))[:20],
                ),
            },
        )
        sample = ', '.join(sorted(missing_docs)[:5])
        raise ValueError(
            'candidate rows reference missing materialized docs: '
            f'{sample}; report={args.output_root / "missing_candidate_docs.json"}',
        )
    kept_query_ids = {str(row['query_id']) for row in rows}
    qrels = {
        query_id: relevant
        for query_id, relevant in qrels.items()
        if query_id in kept_query_ids
    }
    score_surface = validate_score_surface(rows)

    with (args.output_root / 'candidate_rows.jsonl').open(
        'w',
        encoding='utf-8',
    ) as rows_output:
        for row in rows:
            rows_output.write(json.dumps(row, sort_keys=True) + '\n')

    _written_queries, missing_queries = write_filtered_jsonl_lenient(
        input_path=queries_path,
        output_path=args.output_root / 'queries.jsonl',
        wanted_ids=kept_query_ids,
    )
    if missing_queries:
        sample = ', '.join(sorted(missing_queries)[:5])
        raise ValueError(f'missing filtered queries: {sample}')
    write_json(args.output_root / 'quality_qrels.json', qrels)
    summary = {
        **diagnostics,
        **sae_diagnostics,
        **score_surface,
        'candidate_k': args.candidate_k,
        'checkpoint': checkpoint_info,
        'dataset': args.dataset,
        'dense_top_k': args.dense_top_k,
        'documents': written_docs,
        'dropped_missing_doc_categories': dict(
            sorted(dropped_missing_categories.items()),
        ),
        'dropped_missing_doc_ids': dropped_missing_docs,
        'dropped_missing_doc_rows': sum(dropped_missing_categories.values()),
        'materialized_root': str(dataset_root),
        'output_root': str(args.output_root),
        'query_pool_size': args.query_pool_size,
        'query_selection_mode': args.query_selection_mode,
        'qrel_splits': list(args.qrel_split),
        'qrels': sum(len(values) for values in qrels.values()),
        'queries': len(query_ids),
        'rows_before_hard_filter': rows_before_hard_filter,
        'row_category_counts': dict(sorted(categories.items())),
        'rows': len(rows),
        'sae_checkpoint': str(args.sae_checkpoint),
        'selected_query_ids': str(args.selected_query_ids)
        if args.selected_query_ids is not None else None,
        'selected_query_ids_count': len(selected_query_ids)
        if selected_query_ids is not None else 0,
        'source_family': args.source_family,
        'source_top_k': args.source_top_k,
        'split': args.split,
    }
    write_json(args.output_root / 'm160_bm25_dense_sae_rows_summary.json', summary)
    write_json(args.output_root / 'm130_candidate_rows_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
