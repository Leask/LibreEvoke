#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from array import array
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from rankstage_l_common import dataset_from_id, split_for_query, stable_bucket, write_json
from research_sae_m110_full_corpus_index_eval import (
    build_sparse_index,
    clip_sparse_vectors,
    load_embeddings,
    load_retriever,
    read_jsonl,
    resolve_torch_device,
    search_sparse_index,
)


DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/'
    'bm25sae_stagea_step4000.pt'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build teacher-synthetic RankStage-L2 candidate rows from frozen '
            'SAE/atom retrieval output. Rows are unlabeled by qrels; Qwen '
            'teacher scores should be added later and converted with '
            '--teacher-pseudo-labels.'
        ),
    )
    parser.add_argument('--embedding-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--retrieval-top-k', type=int, default=20)
    parser.add_argument('--split', choices=('train', 'validation', 'test', 'all'), default='train')
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--source-family', default='rankstage_l2_sae_teacher_synthetic')
    parser.add_argument('--row-weight', type=float, default=1.0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument(
        '--stream-docs',
        action='store_true',
        help=(
            'Build the document sparse index from documents.jsonl in chunks. '
            'This avoids materializing the full document JSONL and dense '
            'embedding tensor in memory.'
        ),
    )
    parser.add_argument('--doc-stream-chunk-size', type=int, default=32768)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument(
        '--sparse-index-backend',
        choices=('auto', 'python', 'production'),
        default='auto',
    )
    parser.add_argument('--encode-doc-feature-k', type=int, default=0)
    parser.add_argument('--encode-query-feature-k', type=int, default=0)
    parser.add_argument('--doc-active-k', type=int, default=0)
    parser.add_argument('--query-active-k', type=int, default=0)
    parser.add_argument('--max-df-ratio', type=float, default=1.0)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[sae_synthetic_root] {message}', flush=True)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
            count += 1
    return count


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def symlink_or_replace(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def selected_query_rows(
    rows: Sequence[dict[str, Any]],
    *,
    split: str,
    max_queries: int,
) -> list[dict[str, Any]]:
    selected = [
        row for row in rows
        if row.get('embedding')
        and (split == 'all' or split_for_query(str(row.get('id') or '')) == split)
    ]
    selected.sort(key=lambda row: (stable_bucket(str(row.get('id') or '')), str(row.get('id') or '')))
    if max_queries > 0:
        selected = selected[:max_queries]
    return selected


def selected_query_rows_from_file(
    path: Path,
    *,
    split: str,
    max_queries: int,
) -> list[dict[str, Any]]:
    selected = [
        row for row in iter_jsonl(path)
        if row.get('embedding')
        and (split == 'all' or split_for_query(str(row.get('id') or '')) == split)
    ]
    selected.sort(key=lambda row: (stable_bucket(str(row.get('id') or '')), str(row.get('id') or '')))
    if max_queries > 0:
        selected = selected[:max_queries]
    return selected


def sparse_df_counter(vectors: Sequence[Any]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for vector in vectors:
        for atom in set(int(value) for value in vector.indices.cpu().tolist()):
            counts[atom] += 1
    return counts


def _append_streamed_vectors_to_feature_arrays(
    *,
    vectors: Sequence[Any],
    doc_ids: Sequence[str],
    all_doc_ids: list[str],
    feature_doc_ids: list[array],
    feature_values: list[array],
    doc_df: Counter[int] | None,
) -> int:
    if len(vectors) != len(doc_ids):
        raise ValueError('streamed doc id/vector length mismatch')

    postings = 0
    for doc_id, vector in zip(doc_ids, vectors):
        if len(all_doc_ids) >= (2**31 - 1):
            raise ValueError('production sparse index supports at most int32 doc ordinals')
        ordinal = len(all_doc_ids)
        all_doc_ids.append(doc_id)

        indices = vector.indices.detach().cpu().to(torch.long).tolist()
        values = vector.values.detach().cpu().to(torch.float32).tolist()
        if len(indices) != len(values):
            raise ValueError('sparse vector index/value length mismatch')

        if doc_df is not None:
            for feature in {int(item) for item in indices}:
                doc_df[feature] += 1

        for feature, value in zip(indices, values):
            feature_int = int(feature)
            if feature_int < 0:
                continue
            while feature_int >= len(feature_doc_ids):
                feature_doc_ids.append(array('i'))
                feature_values.append(array('f'))
            feature_doc_ids[feature_int].append(ordinal)
            feature_values[feature_int].append(float(value))
            postings += 1
    return postings


def build_streaming_sparse_index(
    *,
    document_path: Path,
    retriever: Any,
    scoring: Any,
    device: torch.device,
    doc_batch_size: int,
    doc_stream_chunk_size: int,
    doc_active_k: int,
    max_df_ratio: float,
) -> tuple[Any, str, list[str], set[int] | None, dict[str, Any]]:
    from diffsae.index import ProductionSparseInvertedIndex, encode_sparse_vectors

    if doc_stream_chunk_size <= 0:
        raise ValueError('--doc-stream-chunk-size must be positive')

    all_doc_ids: list[str] = []
    feature_doc_ids: list[array] = []
    feature_values: list[array] = []
    doc_df: Counter[int] | None = Counter() if max_df_ratio < 1.0 else None
    chunk_doc_ids: list[str] = []
    chunk_embeddings: list[Any] = []
    document_rows = 0
    skipped_without_embedding = 0
    posting_count = 0
    encode_started = time.perf_counter()

    def flush_chunk() -> None:
        nonlocal posting_count
        if not chunk_doc_ids:
            return
        chunk_started = time.perf_counter()
        embeddings = torch.tensor(chunk_embeddings, dtype=torch.float32)
        vectors = encode_sparse_vectors(
            retriever.doc_sae,
            embeddings,
            scoring=scoring,
            mode='hard',
            batch_size=doc_batch_size,
            device=device,
        )
        if doc_active_k > 0:
            vectors = clip_sparse_vectors(vectors, active_k=doc_active_k)
        posting_count += _append_streamed_vectors_to_feature_arrays(
            vectors=vectors,
            doc_ids=chunk_doc_ids,
            all_doc_ids=all_doc_ids,
            feature_doc_ids=feature_doc_ids,
            feature_values=feature_values,
            doc_df=doc_df,
        )
        log(
            'streamed docs='
            f'{len(all_doc_ids)} rows={document_rows} '
            f'postings={posting_count} '
            f'chunk_seconds={time.perf_counter() - chunk_started:.1f}'
        )
        chunk_doc_ids.clear()
        chunk_embeddings.clear()

    for row in iter_jsonl(document_path):
        document_rows += 1
        embedding = row.get('embedding')
        if not embedding:
            skipped_without_embedding += 1
            continue
        chunk_doc_ids.append(str(row['id']))
        chunk_embeddings.append(embedding)
        if len(chunk_doc_ids) >= doc_stream_chunk_size:
            flush_chunk()
    flush_chunk()

    if not all_doc_ids:
        raise ValueError('no document embeddings loaded')

    allowed_query_atoms = None
    if doc_df is not None:
        max_df = int(float(max_df_ratio) * max(1, len(all_doc_ids)))
        log(f'building query atom allow-list max_df={max_df}')
        allowed_query_atoms = {atom for atom, count in doc_df.items() if count <= max_df}

    flatten_started = time.perf_counter()
    log(
        'flattening streamed sparse index '
        f'features={len(feature_doc_ids)} postings={posting_count}'
    )
    feature_offsets = array('q', [0])
    posting_doc_ids = array('i')
    posting_values = array('f')
    for feature_index in range(len(feature_doc_ids)):
        posting_doc_ids.extend(feature_doc_ids[feature_index])
        posting_values.extend(feature_values[feature_index])
        feature_offsets.append(len(posting_doc_ids))
        feature_doc_ids[feature_index] = array('i')
        feature_values[feature_index] = array('f')

    sparse_index = ProductionSparseInvertedIndex(
        feature_offsets=feature_offsets,
        posting_doc_ids=posting_doc_ids,
        posting_values=posting_values,
        scoring=scoring,
        doc_ids=all_doc_ids,
    )
    summary = {
        'stream_docs': True,
        'document_rows_read': document_rows,
        'documents_loaded': len(all_doc_ids),
        'documents_skipped_without_embedding': skipped_without_embedding,
        'doc_stream_chunk_size': doc_stream_chunk_size,
        'doc_batch_size': doc_batch_size,
        'doc_active_k': doc_active_k,
        'feature_count': len(feature_offsets) - 1,
        'posting_count': int(posting_count),
        'encode_seconds': time.perf_counter() - encode_started,
        'flatten_seconds': time.perf_counter() - flatten_started,
    }
    return sparse_index, 'production', all_doc_ids, allowed_query_atoms, summary


def candidate_rows_from_rankings(
    *,
    query_ids: Sequence[str],
    rankings: Sequence[Sequence[tuple[str, float]]],
    candidate_k: int,
    source_family: str,
    row_weight: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    short_samples: list[dict[str, Any]] = []
    for query_id, ranking in zip(query_ids, rankings):
        trimmed = list(ranking[:candidate_k])
        if len(trimmed) < candidate_k:
            counts['short_rankings'] += 1
            if len(short_samples) < 20:
                short_samples.append({'query_id': query_id, 'ranking_len': len(trimmed)})
            continue
        candidates = [str(doc_id) for doc_id, _score in trimmed]
        retrieval_scores = [float(score) for _doc_id, score in trimmed]
        dataset = dataset_from_id(query_id)
        row_split = split_for_query(query_id)
        output.append({
            # Kept for compatibility with existing CandidateBank loaders.
            # These values are SAE retrieval scores, not lexical BM25 scores.
            'bm25_scores': retrieval_scores,
            'candidate_doc_ids': candidates,
            'dataset': dataset,
            'dense_scores': retrieval_scores,
            'graded_labels': [0.0] * candidate_k,
            'id': f'rankstage-l2-sae-synthetic:{row_split}:{query_id}',
            'labels': [0.0] * candidate_k,
            'query_id': query_id,
            'row_category': 'sae_teacher_synthetic_unlabeled',
            'row_weight': float(row_weight),
            'source_family': source_family,
            'source_retrieval': 'm6e_sae',
            'source_retrieval_scores': retrieval_scores,
            'split': row_split,
        })
        counts['rows'] += 1
        counts[f'rows:{row_split}'] += 1
        counts[f'rows_dataset:{dataset}'] += 1
    return output, {
        'counts': dict(sorted(counts.items())),
        'short_ranking_samples': short_samples,
    }


def main() -> int:
    args = parse_args()
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    if args.retrieval_top_k < args.candidate_k:
        raise ValueError('--retrieval-top-k must be >= --candidate-k')
    if args.max_queries < 0:
        raise ValueError('--max-queries must be non-negative')
    if args.doc_batch_size <= 0:
        raise ValueError('--doc-batch-size must be positive')
    if args.query_batch_size <= 0:
        raise ValueError('--query-batch-size must be positive')
    if args.sparse_search_batch_size <= 0:
        raise ValueError('--sparse-search-batch-size must be positive')
    if args.max_df_ratio <= 0.0 or args.max_df_ratio > 1.0:
        raise ValueError('--max-df-ratio must be in (0, 1]')
    if args.stream_docs and args.sparse_index_backend == 'python':
        raise ValueError('--stream-docs requires auto or production sparse backend')

    started = dt.datetime.now(dt.timezone.utc)
    device = resolve_torch_device(str(args.device))
    args.output_root.mkdir(parents=True, exist_ok=True)

    log('reading query rows')
    query_rows = selected_query_rows_from_file(
        args.embedding_root / 'queries.jsonl',
        split=str(args.split),
        max_queries=int(args.max_queries),
    )
    if not query_rows:
        raise ValueError(f'no query rows selected from {args.embedding_root}')
    log(f'selected queries={len(query_rows)} split={args.split}')
    query_ids, _query_texts, query_embeddings = load_embeddings(query_rows)

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log(f'loading retriever checkpoint {args.checkpoint}')
    retriever = load_retriever(
        args.checkpoint,
        device=device,
        query_feature_k_override=args.encode_query_feature_k or None,
        doc_feature_k_override=args.encode_doc_feature_k or None,
    )
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)

    if args.stream_docs:
        log(f'streaming documents from {args.embedding_root}')
        (
            sparse_index,
            backend_name,
            doc_ids,
            allowed_query_atoms,
            doc_build_summary,
        ) = build_streaming_sparse_index(
            document_path=args.embedding_root / 'documents.jsonl',
            retriever=retriever,
            scoring=scoring,
            device=device,
            doc_batch_size=int(args.doc_batch_size),
            doc_stream_chunk_size=int(args.doc_stream_chunk_size),
            doc_active_k=int(args.doc_active_k),
            max_df_ratio=float(args.max_df_ratio),
        )
        log(f'sparse backend={backend_name}')
    else:
        log(f'reading documents from {args.embedding_root}')
        doc_rows = read_jsonl(args.embedding_root / 'documents.jsonl')
        log('loading document embeddings')
        doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)

        log('encoding document sparse vectors')
        doc_vectors = encode_sparse_vectors(
            retriever.doc_sae,
            doc_embeddings,
            scoring=scoring,
            mode='hard',
            batch_size=int(args.doc_batch_size),
            device=device,
        )
        if args.doc_active_k > 0:
            log(f'clipping document sparse vectors k={args.doc_active_k}')
            doc_vectors = clip_sparse_vectors(doc_vectors, active_k=int(args.doc_active_k))

        allowed_query_atoms = None
        if args.max_df_ratio < 1.0:
            max_df = int(float(args.max_df_ratio) * max(1, len(doc_vectors)))
            log(f'building query atom allow-list max_df={max_df}')
            doc_df = sparse_df_counter(doc_vectors)
            allowed_query_atoms = {atom for atom, count in doc_df.items() if count <= max_df}

        log('building sparse inverted index')
        sparse_index, backend_name = build_sparse_index(
            backend=str(args.sparse_index_backend),
            vectors=doc_vectors,
            scoring=scoring,
            doc_ids=doc_ids,
        )
        doc_build_summary = {
            'stream_docs': False,
            'document_rows_read': len(doc_rows),
            'documents_loaded': len(doc_ids),
            'doc_batch_size': int(args.doc_batch_size),
            'doc_active_k': int(args.doc_active_k),
        }
        log(f'sparse backend={backend_name}')

    log('encoding query sparse vectors')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=int(args.query_batch_size),
        device=device,
    )
    if args.query_active_k > 0:
        log(f'clipping query sparse vectors k={args.query_active_k}')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=int(args.query_active_k),
            allowed=allowed_query_atoms,
        )
    elif allowed_query_atoms is not None:
        log('filtering query sparse vectors by DF allow-list')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=0,
            allowed=allowed_query_atoms,
        )

    log('searching sparse index')
    rankings, stats = search_sparse_index(
        sparse_index=sparse_index,
        backend_name=backend_name,
        query_vectors=query_vectors,
        top_k=int(args.retrieval_top_k),
        batch_size=int(args.sparse_search_batch_size),
    )

    rows, build_summary = candidate_rows_from_rankings(
        query_ids=query_ids,
        rankings=rankings,
        candidate_k=int(args.candidate_k),
        source_family=str(args.source_family),
        row_weight=float(args.row_weight),
    )
    row_count = write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)
    symlink_or_replace(args.embedding_root / 'queries.jsonl', args.output_root / 'queries.jsonl')
    symlink_or_replace(args.embedding_root / 'documents.jsonl', args.output_root / 'documents.jsonl')
    if (args.embedding_root / 'quality_qrels.json').is_file():
        symlink_or_replace(
            args.embedding_root / 'quality_qrels.json',
            args.output_root / 'quality_qrels.json',
        )

    summary = {
        'schema_version': 1,
        'kind': 'rankstage_l2_sae_synthetic_candidate_root',
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'started_at': started.isoformat(),
        'elapsed_seconds': (
            dt.datetime.now(dt.timezone.utc) - started
        ).total_seconds(),
        'checkpoint': str(args.checkpoint),
        'embedding_root': str(args.embedding_root),
        'output_root': str(args.output_root),
        'candidate_rows': row_count,
        'candidate_k': int(args.candidate_k),
        'retrieval_top_k': int(args.retrieval_top_k),
        'split': str(args.split),
        'max_queries': int(args.max_queries),
        'source_family': str(args.source_family),
        'row_weight': float(args.row_weight),
        'source_retrieval': 'm6e_sae',
        'selected_queries': len(query_ids),
        'documents': len(doc_ids),
        'sparse_backend': backend_name,
        'document_index': doc_build_summary,
        'mean_postings_touched': (
            float(sum(item.get('postings_touched', 0.0) for item in stats) / len(stats))
            if stats else 0.0
        ),
        'build': build_summary,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    write_json(args.output_root / 'm130_candidate_rows_summary.json', summary)
    write_json(args.output_root / 'manifest.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
