#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_common import write_json  # noqa: E402
from research_sae_m110_full_corpus_index_eval import (  # noqa: E402
    build_sparse_index,
    clip_sparse_vectors,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
    search_sparse_index,
    sparse_df_counter,
)


DEFAULT_CORPUS_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows',
)
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/'
    'ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/'
    'bm25sae_stageb_best.pt',
)
DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/ii42-m160a-stage-d-c7-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Mine Stage-D SAE-C7 candidate rows from SAE@1000.',
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--candidate-k', type=int, default=192)
    parser.add_argument('--positive-cap', type=int, default=64)
    parser.add_argument('--deep-negative-cap', type=int, default=64)
    parser.add_argument('--boundary-start', type=int, default=80)
    parser.add_argument('--boundary-end', type=int, default=150)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20260609)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
    )
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[stage_d_c7] {message}', flush=True)


def dump_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def first_positive_rank(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
) -> int | None:
    for rank, (doc_id, _) in enumerate(ranking, start=1):
        if doc_id in relevant:
            return rank
    return None


def bucket_for_rank(rank: int | None) -> str:
    if rank is None:
        return 'absent_1000'
    if rank <= 100:
        return 'already_good'
    if rank <= 200:
        return 'compressible_200'
    if rank <= 500:
        return 'compressible_500'
    if rank <= 1000:
        return 'compressible_1000'
    return 'absent_1000'


def row_weight(bucket: str) -> float:
    return {
        'already_good': 0.40,
        'compressible_200': 1.00,
        'compressible_500': 1.00,
        'compressible_1000': 0.40,
        'absent_1000': 0.10,
    }.get(bucket, 0.25)


def deep_window(bucket: str) -> tuple[int, int]:
    if bucket == 'compressible_200':
        return (101, 200)
    if bucket == 'compressible_500':
        return (201, 500)
    if bucket == 'compressible_1000':
        return (501, 1000)
    return (101, 1000)


def append_candidate(
    selected: list[str],
    sources: dict[str, set[str]],
    doc_id: str,
    source: str,
    *,
    candidate_k: int,
) -> bool:
    if doc_id not in sources:
        if len(selected) >= candidate_k:
            return False
        selected.append(doc_id)
        sources[doc_id] = set()
    sources[doc_id].add(source)
    return True


def select_candidates(
    *,
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
    candidate_k: int,
    positive_cap: int,
    deep_negative_cap: int,
    boundary_start: int,
    boundary_end: int,
) -> tuple[list[str], dict[str, set[str]], dict[str, int], dict[str, float], str]:
    rank_by_doc = {doc_id: rank for rank, (doc_id, _) in enumerate(ranking, start=1)}
    score_by_doc = {doc_id: score for doc_id, score in ranking}
    first_rank = first_positive_rank(ranking, relevant)
    bucket = bucket_for_rank(first_rank)

    selected: list[str] = []
    sources: dict[str, set[str]] = {}

    positive_docs = sorted(
        relevant,
        key=lambda doc_id: (rank_by_doc.get(doc_id, 1_000_000), doc_id),
    )
    for doc_id in positive_docs[:positive_cap]:
        source = 'positive_in_sae1000' if doc_id in rank_by_doc else 'positive_forced'
        append_candidate(
            selected,
            sources,
            doc_id,
            source,
            candidate_k=candidate_k,
        )

    for rank, (doc_id, _) in enumerate(ranking[:100], start=1):
        if doc_id not in relevant:
            append_candidate(
                selected,
                sources,
                doc_id,
                'top100_false_positive',
                candidate_k=candidate_k,
            )

    for rank, (doc_id, _) in enumerate(ranking, start=1):
        if rank < boundary_start or rank > boundary_end:
            continue
        if doc_id not in relevant:
            append_candidate(
                selected,
                sources,
                doc_id,
                'boundary_negative',
                candidate_k=candidate_k,
            )

    deep_start, deep_end = deep_window(bucket)
    deep_added = 0
    for rank, (doc_id, _) in enumerate(ranking, start=1):
        if rank < deep_start or rank > deep_end:
            continue
        if doc_id in relevant:
            continue
        if append_candidate(
            selected,
            sources,
            doc_id,
            'same_bucket_deep_negative',
            candidate_k=candidate_k,
        ):
            deep_added += 1
        if deep_added >= deep_negative_cap:
            break

    for doc_id, _ in ranking:
        if doc_id in relevant:
            continue
        if not append_candidate(
            selected,
            sources,
            doc_id,
            'sae_fill_negative',
            candidate_k=candidate_k,
        ):
            break

    rank_out = {doc_id: rank_by_doc.get(doc_id, 0) for doc_id in selected}
    score_out = {doc_id: score_by_doc.get(doc_id, 0.0) for doc_id in selected}
    return selected, sources, rank_out, score_out, bucket


def main() -> int:
    args = parse_args()
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    if args.top_k < 1000:
        raise ValueError('Stage-D mining expects --top-k >= 1000')
    random.seed(args.seed)
    started = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_root.mkdir(parents=True, exist_ok=True)

    log(f'loading qrels from {args.corpus_root}')
    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    log('reading documents and queries')
    doc_rows_all = read_jsonl(args.corpus_root / 'documents.jsonl')
    query_rows_all = read_jsonl(args.corpus_root / 'queries.jsonl')
    doc_row_by_id = {str(row['id']): row for row in doc_rows_all}
    query_row_by_id = {str(row['id']): row for row in query_rows_all}

    doc_ids, _, doc_embeddings = load_embeddings(doc_rows_all)
    query_ids, _, query_embeddings, relevant_sets = load_queries(query_rows_all, qrels)
    embed_doc_set = set(doc_ids)
    keep = [
        index for index, relevant in enumerate(relevant_sets)
        if relevant & embed_doc_set
    ]
    if args.max_queries > 0:
        rng = random.Random(args.seed)
        rng.shuffle(keep)
        keep = sorted(keep[:args.max_queries])
    query_ids = [query_ids[index] for index in keep]
    query_embeddings = query_embeddings[keep]
    relevant_sets = [relevant_sets[index] & embed_doc_set for index in keep]
    log(f'evaluable train queries={len(query_ids)} docs={len(doc_ids)}')

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log(f'loading checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)

    log('encoding document sparse vectors')
    doc_vectors = encode_sparse_vectors(
        retriever.query_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    if args.doc_active_k > 0:
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=args.doc_active_k)

    allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        max_df = int(args.max_df_ratio * max(1, len(doc_vectors)))
        doc_df = sparse_df_counter(doc_vectors)
        allowed_query_atoms = {
            atom for atom, count in doc_df.items()
            if count <= max_df
        }
        log(
            'query atom allow-list '
            f'atoms={len(allowed_query_atoms)} max_df={max_df}',
        )

    log('building sparse index')
    sparse_index, backend_name = build_sparse_index(
        backend=args.sparse_index_backend,
        vectors=doc_vectors,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    log(f'sparse backend={backend_name}')

    log('encoding query sparse vectors')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    if args.query_active_k > 0 or allowed_query_atoms is not None:
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=args.query_active_k,
            allowed=allowed_query_atoms,
        )

    log('searching SAE@1000')
    rankings, stats = search_sparse_index(
        sparse_index=sparse_index,
        backend_name=backend_name,
        query_vectors=query_vectors,
        top_k=args.top_k,
        batch_size=args.sparse_search_batch_size,
    )

    candidate_rows: list[dict[str, Any]] = []
    selected_query_rows: list[dict[str, Any]] = []
    selected_doc_ids: set[str] = set()
    bucket_counts: Counter[str] = Counter()
    forced_positive_rows = 0
    truncated_positive_rows = 0
    short_rows = 0

    for index, (query_id, relevant, ranking) in enumerate(
        zip(query_ids, relevant_sets, rankings),
    ):
        selected, sources, ranks, scores, bucket = select_candidates(
            ranking=ranking,
            relevant=relevant,
            candidate_k=args.candidate_k,
            positive_cap=args.positive_cap,
            deep_negative_cap=args.deep_negative_cap,
            boundary_start=args.boundary_start,
            boundary_end=args.boundary_end,
        )
        if len(selected) < args.candidate_k:
            short_rows += 1
            continue
        positives_in_row = [doc_id for doc_id in selected if doc_id in relevant]
        if not positives_in_row:
            continue
        if any('positive_forced' in sources[doc_id] for doc_id in positives_in_row):
            forced_positive_rows += 1
        if len(relevant) > len(positives_in_row):
            truncated_positive_rows += 1
        labels = [1.0 if doc_id in relevant else 0.0 for doc_id in selected]
        bucket_counts[bucket] += 1
        selected_query_rows.append(query_row_by_id[query_id])
        selected_doc_ids.update(selected)
        candidate_rows.append(
            {
                'bm25_scores': [0.0 for _ in selected],
                'candidate_doc_ids': selected,
                'candidate_sources': [
                    sorted(sources[doc_id]) for doc_id in selected
                ],
                'dense_scores': [0.0 for _ in selected],
                'id': f'stage-d-c7:{query_id}',
                'labels': labels,
                'query_id': query_id,
                'row_category': bucket,
                'row_weight': row_weight(bucket),
                'sae_base_ranks': [ranks[doc_id] for doc_id in selected],
                'sae_base_scores': [scores[doc_id] for doc_id in selected],
                'source_family': 'stage_d_c7_sae1000',
                'split': 'train',
            },
        )

    log('writing candidate rows')
    dump_jsonl(args.output_root / 'candidate_rows.jsonl', candidate_rows)
    dump_jsonl(args.output_root / 'queries.jsonl', selected_query_rows)
    dump_jsonl(
        args.output_root / 'documents.jsonl',
        [doc_row_by_id[doc_id] for doc_id in sorted(selected_doc_ids)],
    )
    (args.output_root / 'quality_qrels.json').write_text(
        json.dumps(
            {
                query_id: qrels[query_id]
                for query_id in sorted({row['query_id'] for row in candidate_rows})
            },
            sort_keys=True,
        ),
        encoding='utf-8',
    )

    summary = {
        'bucket_counts': dict(bucket_counts),
        'candidate_k': args.candidate_k,
        'checkpoint': str(args.checkpoint),
        'corpus_root': str(args.corpus_root),
        'elapsed_seconds': time.perf_counter() - started,
        'forced_positive_rows': forced_positive_rows,
        'max_queries': args.max_queries,
        'output_root': str(args.output_root),
        'schema_version': 'stage_d_c7_v1',
        'search_stats': {
            'accumulator_entries_mean': (
                sum(float(row.get('accumulator_entries', 0.0)) for row in stats)
                / max(1, len(stats))
            ),
            'postings_touched_mean': (
                sum(float(row.get('postings_touched', 0.0)) for row in stats)
                / max(1, len(stats))
            ),
            'sparse_backend': backend_name,
        },
        'selected_docs': len(selected_doc_ids),
        'short_rows': short_rows,
        'top_k': args.top_k,
        'train_rows': len(candidate_rows),
        'truncated_positive_rows': truncated_positive_rows,
    }
    write_json(args.output_root / 'stage_d_c7_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
