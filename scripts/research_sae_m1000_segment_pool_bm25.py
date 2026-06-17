#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Sequence
from urllib import error
from urllib import request

import torch

from research_sae_common import write_json
from research_sae_m1000_sae_bm25_atoms import (
    average,
    bm25_idf,
    bm25_impact,
    canonical_doc_id,
    canonical_query_id,
    df_diagnostics,
    evaluate,
    filter_query_vectors,
    iter_doc_batches,
    load_qrels,
    load_queries,
    resolve_device,
    threshold_label,
    update_heap,
)
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    load_retriever,
)
from research_sae_m307_build_posting_surface import (
    sparse_to_pairs,
    validate_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1000.2 smoke: segment-level SAE atom pooling followed by '
            'BM25-over-atoms retrieval.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--qrels-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--segment-cache', type=Path, required=True)
    parser.add_argument(
        '--query-segment-cache',
        type=Path,
        default=None,
        help=(
            'Optional query segment embedding cache. When provided, the '
            'runner also evaluates query-side segment-pooled atom vectors.'
        ),
    )
    parser.add_argument('--embedding-endpoint', default='')
    parser.add_argument('--embedding-model', default='')
    parser.add_argument('--embedding-device', default='cuda')
    parser.add_argument(
        '--reuse-segment-cache-only',
        action='store_true',
        help='Do not create missing segment embeddings; fail if cache is absent.',
    )
    parser.add_argument(
        '--reuse-query-segment-cache-only',
        action='store_true',
        help='Do not create missing query segment embeddings.',
    )
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--expected-features', type=int, default=16384)
    parser.add_argument('--segment-words', type=int, default=96)
    parser.add_argument('--segment-stride', type=int, default=96)
    parser.add_argument('--max-segments-per-doc', type=int, default=8)
    parser.add_argument('--query-segment-words', type=int, default=8)
    parser.add_argument('--query-segment-stride', type=int, default=4)
    parser.add_argument('--max-query-segments', type=int, default=8)
    parser.add_argument('--embed-batch-size', type=int, default=64)
    parser.add_argument('--embed-timeout', type=float, default=120.0)
    parser.add_argument('--embed-retries', type=int, default=3)
    parser.add_argument('--segment-active-k', type=int, default=16)
    parser.add_argument('--query-segment-active-k', type=int, default=16)
    parser.add_argument(
        '--query-pool-active-k',
        type=int,
        action='append',
        default=[],
        help=(
            'Post-pool active query atoms for query-side segment pooling. '
            'If omitted, only global query vectors are evaluated.'
        ),
    )
    parser.add_argument(
        '--mixed-query-segment-weight',
        type=float,
        action='append',
        default=[],
        help=(
            'Optional weights for global-query plus query-segment expansion. '
            'Each value evaluates global atoms plus weight * segment atoms.'
        ),
    )
    parser.add_argument(
        '--mixed-query-active-k',
        type=int,
        action='append',
        default=[],
        help='Post-combination active atom budgets for mixed query vectors.',
    )
    parser.add_argument(
        '--post-pool-active-k',
        type=int,
        action='append',
        required=True,
    )
    parser.add_argument(
        '--query-active-k',
        type=int,
        action='append',
        required=True,
    )
    parser.add_argument(
        '--df-max-ratio',
        type=float,
        action='append',
        default=[],
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--query-batch-size', type=int, default=512)
    parser.add_argument('--segment-encode-batch-size', type=int, default=1024)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1000_segment_pool] {message}', flush=True)


def float_label(value: float) -> str:
    return f'{value:g}'.replace('.', 'p').replace('-', 'm')


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def split_segments(
    text: str,
    *,
    segment_words: int,
    segment_stride: int,
    max_segments: int,
) -> list[str]:
    words = text.split()
    if not words:
        return ['']
    if len(words) <= segment_words:
        return [' '.join(words)]
    segments: list[str] = []
    stride = max(1, segment_stride)
    for start in range(0, len(words), stride):
        segment = words[start:start + segment_words]
        if not segment:
            continue
        segments.append(' '.join(segment))
        if len(segments) >= max_segments:
            break
        if start + segment_words >= len(words):
            break
    return segments


def read_existing_cache(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    keys: set[tuple[str, int]] = set()
    for row in read_jsonl(path):
        keys.add((str(row['doc_id']), int(row['segment_index'])))
    return keys


def cache_inventory(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows = 0
    doc_ids: set[str] = set()
    for row in read_jsonl(path):
        rows += 1
        doc_ids.add(str(row['doc_id']))
    return {
        'documents': len(doc_ids),
        'segments': rows,
        'cache_path': str(path),
        'reused_only': True,
    }


def query_cache_inventory(
    path: Path,
    *,
    query_ids: Sequence[str],
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows = 0
    cached_query_ids: set[str] = set()
    for row in read_jsonl(path):
        rows += 1
        cached_query_ids.add(str(row['doc_id']))
    missing = sorted(set(query_ids) - cached_query_ids)
    if missing:
        raise ValueError(f'missing query segment cache rows: {missing[:10]}')
    return {
        'queries': len(cached_query_ids),
        'segments': rows,
        'cache_path': str(path),
        'reused_only': True,
    }


def embed_text_batch(
    endpoint: str,
    texts: Sequence[str],
    *,
    timeout: float,
    retries: int,
) -> list[list[float]]:
    payload = json.dumps({
        'inputs': list(texts),
        'normalize': False,
    }).encode('utf-8')
    req = request.Request(
        endpoint,
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with request.urlopen(req, timeout=timeout) as response:
                data = json.loads(response.read().decode('utf-8'))
            if not isinstance(data, list):
                raise ValueError(f'unexpected embedding response: {type(data)}')
            if len(data) != len(texts):
                raise ValueError(
                    f'embedding count mismatch: {len(data)} != {len(texts)}'
                )
            return [[float(value) for value in vector] for vector in data]
        except (error.URLError, TimeoutError, ValueError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f'embedding request failed: {last_error}')


def load_sentence_transformer(model_name: str, *, device: str) -> Any:
    extra_site = os.environ.get('M1000_EXTRA_SITE_PATH')
    if extra_site and extra_site not in sys.path:
        # Append, do not prepend: torch is imported before this function and
        # must continue to come from the NVIDIA container or active venv.
        sys.path.append(extra_site)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            'sentence-transformers is required when --embedding-model is used.'
        ) from exc
    return SentenceTransformer(
        model_name,
        trust_remote_code=True,
        device=device,
    )


def embed_text_batch_local(
    model: Any,
    texts: Sequence[str],
    *,
    batch_size: int,
) -> list[list[float]]:
    embeddings = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    return [
        [float(value) for value in vector]
        for vector in embeddings
    ]


def ensure_segment_cache(
    *,
    documents_path: Path,
    cache_path: Path,
    endpoint: str,
    embedding_model: str,
    embedding_device: str,
    expected_dim: int,
    segment_words: int,
    segment_stride: int,
    max_segments_per_doc: int,
    batch_size: int,
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    if not endpoint and not embedding_model:
        raise ValueError(
            'Either --embedding-endpoint or --embedding-model is required.'
        )
    local_model = None
    if embedding_model:
        log(f'loading embedding model {embedding_model}')
        local_model = load_sentence_transformer(
            embedding_model,
            device=embedding_device,
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_existing_cache(cache_path)
    pending: list[tuple[str, int, str]] = []
    docs_seen = 0
    segments_seen = len(existing)
    with cache_path.open('a', encoding='utf-8') as out:
        for row in read_jsonl(documents_path):
            doc_id = str(row['id'])
            docs_seen += 1
            segments = split_segments(
                str(row.get('text') or ''),
                segment_words=segment_words,
                segment_stride=segment_stride,
                max_segments=max_segments_per_doc,
            )
            for segment_index, segment in enumerate(segments):
                key = (doc_id, segment_index)
                if key in existing:
                    continue
                pending.append((doc_id, segment_index, segment))
                if len(pending) >= batch_size:
                    write_segment_batch(
                        out,
                        endpoint=endpoint,
                        local_model=local_model,
                        pending=pending,
                        expected_dim=expected_dim,
                        batch_size=batch_size,
                        timeout=timeout,
                        retries=retries,
                    )
                    segments_seen += len(pending)
                    pending.clear()
            if docs_seen % 1000 == 0:
                log(f'cache docs={docs_seen} cached_segments={segments_seen}')
        if pending:
            write_segment_batch(
                out,
                endpoint=endpoint,
                local_model=local_model,
                pending=pending,
                expected_dim=expected_dim,
                batch_size=batch_size,
                timeout=timeout,
                retries=retries,
            )
            segments_seen += len(pending)
    if local_model is not None:
        del local_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {
        'documents': docs_seen,
        'segments': segments_seen,
        'cache_path': str(cache_path),
    }


def ensure_query_segment_cache(
    *,
    queries_path: Path,
    qrels: dict[str, dict[str, float]],
    dataset: str,
    cache_path: Path,
    endpoint: str,
    embedding_model: str,
    embedding_device: str,
    expected_dim: int,
    segment_words: int,
    segment_stride: int,
    max_segments_per_query: int,
    batch_size: int,
    timeout: float,
    retries: int,
) -> dict[str, Any]:
    wanted = set(qrels)
    if not endpoint and not embedding_model:
        raise ValueError(
            'Either --embedding-endpoint or --embedding-model is required.'
        )
    local_model = None
    if embedding_model:
        log(f'loading query embedding model {embedding_model}')
        local_model = load_sentence_transformer(
            embedding_model,
            device=embedding_device,
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_existing_cache(cache_path)
    pending: list[tuple[str, int, str]] = []
    queries_seen = 0
    segments_seen = len(existing)
    matched_queries: set[str] = set()
    with cache_path.open('a', encoding='utf-8') as out:
        for row in read_jsonl(queries_path):
            query_id = canonical_query_id(dataset, str(row.get('id')))
            if query_id not in wanted:
                continue
            queries_seen += 1
            matched_queries.add(query_id)
            segments = split_segments(
                str(row.get('text') or ''),
                segment_words=segment_words,
                segment_stride=segment_stride,
                max_segments=max_segments_per_query,
            )
            for segment_index, segment in enumerate(segments):
                key = (query_id, segment_index)
                if key in existing:
                    continue
                pending.append((query_id, segment_index, segment))
                if len(pending) >= batch_size:
                    write_segment_batch(
                        out,
                        endpoint=endpoint,
                        local_model=local_model,
                        pending=pending,
                        expected_dim=expected_dim,
                        batch_size=batch_size,
                        timeout=timeout,
                        retries=retries,
                    )
                    segments_seen += len(pending)
                    pending.clear()
        if pending:
            write_segment_batch(
                out,
                endpoint=endpoint,
                local_model=local_model,
                pending=pending,
                expected_dim=expected_dim,
                batch_size=batch_size,
                timeout=timeout,
                retries=retries,
            )
            segments_seen += len(pending)
    if local_model is not None:
        del local_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    missing = sorted(wanted - matched_queries)
    if missing:
        raise ValueError(f'missing query texts: {missing[:10]}')
    return {
        'queries': queries_seen,
        'segments': segments_seen,
        'cache_path': str(cache_path),
    }


def write_segment_batch(
    out: Any,
    *,
    endpoint: str,
    local_model: Any | None,
    pending: Sequence[tuple[str, int, str]],
    expected_dim: int,
    batch_size: int,
    timeout: float,
    retries: int,
) -> None:
    texts = [text for _doc_id, _segment_index, text in pending]
    if local_model is not None:
        embeddings = embed_text_batch_local(
            local_model,
            texts,
            batch_size=batch_size,
        )
    else:
        embeddings = embed_text_batch(
            endpoint,
            texts,
            timeout=timeout,
            retries=retries,
        )
    for (doc_id, segment_index, text), embedding in zip(pending, embeddings):
        if len(embedding) != expected_dim:
            raise ValueError(
                f'bad embedding dimension for {doc_id}/{segment_index}: '
                f'{len(embedding)} != {expected_dim}'
            )
        out.write(json.dumps({
            'doc_id': doc_id,
            'segment_index': segment_index,
            'text': text,
            'embedding': embedding,
        }, separators=(',', ':')) + '\n')
    out.flush()


def encode_segment_rows(
    *,
    sae: Any,
    rows: Sequence[dict[str, Any]],
    active_k: int,
    batch_size: int,
    device: torch.device,
) -> list[list[tuple[int, float]]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    matrix = torch.tensor(
        [row['embedding'] for row in rows],
        dtype=torch.float32,
    )
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    vectors = encode_sparse_vectors(
        sae,
        matrix,
        scoring=scoring,
        mode='hard',
        batch_size=batch_size,
        device=device,
    )
    vectors = clip_sparse_vectors(vectors, active_k=active_k)
    return [sparse_to_pairs(vector) for vector in vectors]


def pooled_doc_vectors(
    *,
    retriever: Any,
    cache_path: Path,
    segment_active_k: int,
    post_pool_active_k: int,
    batch_size: int,
    device: torch.device,
) -> tuple[list[str], list[list[tuple[int, float]]]]:
    doc_sae = retriever.doc_sae or retriever.query_sae
    pooled: dict[str, Counter[int]] = defaultdict(Counter)
    batch: list[dict[str, Any]] = []
    rows_seen = 0
    for row in read_jsonl(cache_path):
        batch.append(row)
        if len(batch) >= batch_size:
            add_encoded_batch(
                pooled,
                sae=doc_sae,
                rows=batch,
                segment_active_k=segment_active_k,
                batch_size=batch_size,
                device=device,
            )
            rows_seen += len(batch)
            batch.clear()
            if rows_seen % 10000 == 0:
                log(f'encoded segment rows={rows_seen}')
    if batch:
        add_encoded_batch(
            pooled,
            sae=doc_sae,
            rows=batch,
            segment_active_k=segment_active_k,
            batch_size=batch_size,
            device=device,
        )
        rows_seen += len(batch)
    doc_ids = sorted(pooled)
    doc_vectors = [
        sorted(
            pooled[doc_id].items(),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )[:post_pool_active_k]
        for doc_id in doc_ids
    ]
    return doc_ids, [
        [(int(atom), float(value)) for atom, value in vector]
        for vector in doc_vectors
    ]


def pooled_query_vectors(
    *,
    retriever: Any,
    cache_path: Path,
    query_ids: Sequence[str],
    dataset: str,
    segment_active_k: int,
    post_pool_active_k: int,
    batch_size: int,
    device: torch.device,
) -> list[list[tuple[int, float]]]:
    pooled: dict[str, Counter[int]] = defaultdict(Counter)
    batch: list[dict[str, Any]] = []
    for row in read_jsonl(cache_path):
        row = dict(row)
        row['doc_id'] = canonical_query_id(dataset, str(row['doc_id']))
        batch.append(row)
        if len(batch) >= batch_size:
            add_encoded_batch(
                pooled,
                sae=retriever.query_sae,
                rows=batch,
                segment_active_k=segment_active_k,
                batch_size=batch_size,
                device=device,
            )
            batch.clear()
    if batch:
        add_encoded_batch(
            pooled,
            sae=retriever.query_sae,
            rows=batch,
            segment_active_k=segment_active_k,
            batch_size=batch_size,
            device=device,
        )
    missing = [query_id for query_id in query_ids if query_id not in pooled]
    if missing:
        raise ValueError(f'missing query segment vectors: {missing[:10]}')
    vectors: list[list[tuple[int, float]]] = []
    for query_id in query_ids:
        vector = sorted(
            pooled[query_id].items(),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )[:post_pool_active_k]
        vectors.append([(int(atom), float(value)) for atom, value in vector])
    return vectors


def combine_query_vectors(
    global_vectors: Sequence[Sequence[tuple[int, float]]],
    segment_vectors: Sequence[Sequence[tuple[int, float]]],
    *,
    segment_weight: float,
    active_k: int,
) -> list[list[tuple[int, float]]]:
    if len(global_vectors) != len(segment_vectors):
        raise ValueError(
            f'query vector count mismatch: '
            f'{len(global_vectors)} != {len(segment_vectors)}'
        )
    combined: list[list[tuple[int, float]]] = []
    for global_vector, segment_vector in zip(global_vectors, segment_vectors):
        counter: Counter[int] = Counter()
        for atom, value in global_vector:
            counter[int(atom)] += float(value)
        for atom, value in segment_vector:
            counter[int(atom)] += segment_weight * float(value)
        vector = sorted(
            counter.items(),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )[:active_k]
        combined.append([(int(atom), float(value)) for atom, value in vector])
    return combined


def add_encoded_batch(
    pooled: dict[str, Counter[int]],
    *,
    sae: Any,
    rows: Sequence[dict[str, Any]],
    segment_active_k: int,
    batch_size: int,
    device: torch.device,
) -> None:
    vectors = encode_segment_rows(
        sae=sae,
        rows=rows,
        active_k=segment_active_k,
        batch_size=batch_size,
        device=device,
    )
    for row, vector in zip(rows, vectors):
        counter = pooled[str(row['doc_id'])]
        for atom, value in vector:
            if value > 0.0:
                counter[int(atom)] += float(value)


def build_index(
    doc_ids: Sequence[str],
    doc_vectors: Sequence[Sequence[tuple[int, float]]],
) -> dict[str, Any]:
    df: Counter[int] = Counter()
    doc_lens: list[float] = []
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for doc_index, vector in enumerate(doc_vectors):
        df.update(atom for atom, _value in vector)
        doc_lens.append(sum(max(0.0, value) for _atom, value in vector))
        for atom, value in vector:
            if value > 0.0:
                postings[int(atom)].append((doc_index, float(value)))
    return {
        'doc_ids': list(doc_ids),
        'doc_vectors': doc_vectors,
        'df': df,
        'doc_lens': doc_lens,
        'avgdl': sum(doc_lens) / max(1, len(doc_lens)),
        'postings': postings,
    }


def encode_queries(
    *,
    retriever: Any,
    query_embeddings: torch.Tensor,
    active_k: int,
    batch_size: int,
    device: torch.device,
) -> list[list[tuple[int, float]]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=batch_size,
        device=device,
    )
    vectors = clip_sparse_vectors(vectors, active_k=active_k)
    return [sparse_to_pairs(vector) for vector in vectors]


def allowed_atoms(
    df: Counter[int],
    *,
    doc_count: int,
    df_max_ratio: float,
) -> set[int] | None:
    if df_max_ratio <= 0.0:
        return None
    return {
        int(atom)
        for atom, count in df.items()
        if float(count) / max(1.0, float(doc_count)) <= df_max_ratio
    }


def dot_rankings(
    *,
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    index: dict[str, Any],
    top_k: int,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    doc_ids = index['doc_ids']
    rankings: list[list[tuple[str, float]]] = []
    touched_counts: list[int] = []
    for query_vector in query_vectors:
        scores: dict[int, float] = defaultdict(float)
        for atom, query_value in query_vector:
            for doc_index, doc_value in index['postings'].get(int(atom), []):
                scores[doc_index] += float(query_value) * float(doc_value)
        rankings.append(heap_rank(scores, doc_ids=doc_ids, top_k=top_k))
        touched_counts.append(len(scores))
    return rankings, {'avg_touched_docs': average(touched_counts)}


def bm25_rankings(
    *,
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    index: dict[str, Any],
    top_k: int,
    k1: float,
    b: float,
    query_weighted: bool,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    doc_ids = index['doc_ids']
    doc_count = len(doc_ids)
    rankings: list[list[tuple[str, float]]] = []
    touched_counts: list[int] = []
    posting_counts: list[int] = []
    for query_vector in query_vectors:
        max_q = max((abs(value) for _atom, value in query_vector), default=1.0)
        scores: dict[int, float] = defaultdict(float)
        postings_touched = 0
        for atom, query_value in query_vector:
            idf = bm25_idf(int(index['df'].get(int(atom), 0)), doc_count)
            query_factor = abs(float(query_value)) / max(1.0e-8, max_q)
            if not query_weighted:
                query_factor = 1.0
            for doc_index, doc_tf in index['postings'].get(int(atom), []):
                postings_touched += 1
                scores[doc_index] += query_factor * bm25_impact(
                    tf=max(0.0, float(doc_tf)),
                    doc_len=max(0.0, float(index['doc_lens'][doc_index])),
                    avgdl=float(index['avgdl']),
                    idf=idf,
                    k1=k1,
                    b=b,
                )
        rankings.append(heap_rank(scores, doc_ids=doc_ids, top_k=top_k))
        touched_counts.append(len(scores))
        posting_counts.append(postings_touched)
    return rankings, {
        'avg_touched_docs': average(touched_counts),
        'avg_postings_touched': average(posting_counts),
    }


def heap_rank(
    scores: dict[int, float],
    *,
    doc_ids: Sequence[str],
    top_k: int,
) -> list[tuple[str, float]]:
    heap: list[tuple[float, str]] = []
    for doc_index, score in scores.items():
        update_heap(heap, score=score, doc_id=doc_ids[doc_index], top_k=top_k)
    return [(doc_id, score) for score, doc_id in sorted(heap, reverse=True)]


def main() -> int:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    validate_checkpoint(
        args.checkpoint,
        expected_dim=args.expected_dim,
        expected_features=args.expected_features,
    )
    cache_info = ensure_segment_cache(
        documents_path=args.dataset_root / 'documents.jsonl',
        cache_path=args.segment_cache,
        endpoint=args.embedding_endpoint,
        embedding_model=args.embedding_model,
        embedding_device=args.embedding_device,
        expected_dim=args.expected_dim,
        segment_words=args.segment_words,
        segment_stride=args.segment_stride,
        max_segments_per_doc=args.max_segments_per_doc,
        batch_size=args.embed_batch_size,
        timeout=args.embed_timeout,
        retries=args.embed_retries,
    ) if not args.reuse_segment_cache_only else cache_inventory(
        args.segment_cache,
    )
    device = resolve_device(args.device)
    retriever = load_retriever(args.checkpoint, device=device)
    qrels = load_qrels(args.qrels_path, dataset=args.dataset)
    query_ids, query_embeddings = load_queries(
        args.dataset_root / 'queries.jsonl',
        dataset=args.dataset,
        qrels=qrels,
        expected_dim=args.expected_dim,
    )
    query_cache_info = None
    if args.query_segment_cache is not None and args.query_pool_active_k:
        query_cache_info = query_cache_inventory(
            args.query_segment_cache,
            query_ids=query_ids,
        ) if args.reuse_query_segment_cache_only else ensure_query_segment_cache(
            queries_path=args.dataset_root / 'queries.jsonl',
            qrels=qrels,
            dataset=args.dataset,
            cache_path=args.query_segment_cache,
            endpoint=args.embedding_endpoint,
            embedding_model=args.embedding_model,
            embedding_device=args.embedding_device,
            expected_dim=args.expected_dim,
            segment_words=args.query_segment_words,
            segment_stride=args.query_segment_stride,
            max_segments_per_query=args.max_query_segments,
            batch_size=args.embed_batch_size,
            timeout=args.embed_timeout,
            retries=args.embed_retries,
        )
    df_max_ratios = args.df_max_ratio or [0.0]
    results: dict[str, Any] = {}
    for post_pool_active_k in args.post_pool_active_k:
        log(f'pool post_pool_active_k={post_pool_active_k}')
        doc_ids, doc_vectors = pooled_doc_vectors(
            retriever=retriever,
            cache_path=args.segment_cache,
            segment_active_k=args.segment_active_k,
            post_pool_active_k=post_pool_active_k,
            batch_size=args.segment_encode_batch_size,
            device=device,
        )
        index = build_index(doc_ids, doc_vectors)
        diag = df_diagnostics(index['df'], doc_count=len(doc_ids))
        global_query_sets: list[tuple[int, list[list[tuple[int, float]]]]] = []
        segment_query_sets: list[tuple[int, list[list[tuple[int, float]]]]] = []
        query_vector_sets: list[tuple[str, int, list[list[tuple[int, float]]]]] = []
        for query_active_k in args.query_active_k:
            global_vectors = encode_queries(
                retriever=retriever,
                query_embeddings=query_embeddings,
                active_k=query_active_k,
                batch_size=args.query_batch_size,
                device=device,
            )
            global_query_sets.append((query_active_k, global_vectors))
            query_vector_sets.append(('global', query_active_k, global_vectors))
        if args.query_segment_cache is not None:
            for query_pool_active_k in args.query_pool_active_k:
                segment_vectors = pooled_query_vectors(
                    retriever=retriever,
                    cache_path=args.query_segment_cache,
                    query_ids=query_ids,
                    dataset=args.dataset,
                    segment_active_k=args.query_segment_active_k,
                    post_pool_active_k=query_pool_active_k,
                    batch_size=args.segment_encode_batch_size,
                    device=device,
                )
                segment_query_sets.append((query_pool_active_k, segment_vectors))
                query_vector_sets.append((
                    'segment',
                    query_pool_active_k,
                    segment_vectors,
                ))
        mixed_active_budgets = args.mixed_query_active_k or args.query_active_k
        for global_active_k, global_vectors in global_query_sets:
            for segment_active_k, segment_vectors in segment_query_sets:
                for segment_weight in args.mixed_query_segment_weight:
                    for mixed_active_k in mixed_active_budgets:
                        query_vector_sets.append((
                            (
                                f'mixedg{global_active_k}s{segment_active_k}'
                                f'w{float_label(segment_weight)}'
                            ),
                            mixed_active_k,
                            combine_query_vectors(
                                global_vectors,
                                segment_vectors,
                                segment_weight=segment_weight,
                                active_k=mixed_active_k,
                            ),
                        ))
        for query_source, query_active_k, query_vectors in query_vector_sets:
            for df_max_ratio in df_max_ratios:
                atoms = allowed_atoms(
                    index['df'],
                    doc_count=len(doc_ids),
                    df_max_ratio=df_max_ratio,
                )
                filtered_query_vectors = filter_query_vectors(
                    query_vectors,
                    allowed_atoms=atoms,
                )
                for source in ('dot', 'bm25_binary_query', 'bm25_query_weighted'):
                    if source == 'dot':
                        rankings, cost = dot_rankings(
                            query_vectors=filtered_query_vectors,
                            index=index,
                            top_k=args.top_k,
                        )
                    else:
                        rankings, cost = bm25_rankings(
                            query_vectors=filtered_query_vectors,
                            index=index,
                            top_k=args.top_k,
                            k1=args.bm25_k1,
                            b=args.bm25_b,
                            query_weighted=(source == 'bm25_query_weighted'),
                        )
                    metrics = evaluate(
                        rankings=rankings,
                        query_ids=query_ids,
                        qrels=qrels,
                    )
                    key = (
                        f'seg{args.segment_active_k}_post{post_pool_active_k}_'
                        f'{query_source}q{query_active_k}_'
                        f'{threshold_label(df_max_ratio)}_'
                        f'{source}'
                    )
                    results[key] = {
                        'segment_active_k': args.segment_active_k,
                        'post_pool_active_k': post_pool_active_k,
                        'query_source': query_source,
                        'query_active_k': query_active_k,
                        'df_max_ratio': df_max_ratio,
                        'source': source,
                        'metrics': metrics,
                        'cost': cost,
                        'df_diagnostics': diag,
                    }
                    log(
                        f'{key} '
                        f"recall@100={metrics['recall@100']:.6f} "
                        f"mrr@20={metrics['mrr@20']:.6f} "
                        f"ndcg@10={metrics['ndcg@10']:.6f} "
                        f"map@100={metrics['map@100']:.6f} "
                        f"touched={cost.get('avg_touched_docs', 0.0):.1f}",
                    )
    write_json(args.output_json, {
        'config': {
            'dataset': args.dataset,
            'dataset_root': str(args.dataset_root),
            'qrels_path': str(args.qrels_path),
            'checkpoint': str(args.checkpoint),
            'segment_cache': str(args.segment_cache),
            'embedding_endpoint': args.embedding_endpoint,
            'embedding_model': args.embedding_model,
            'cache_info': cache_info,
            'query_cache_info': query_cache_info,
            'expected_dim': args.expected_dim,
            'expected_features': args.expected_features,
            'segment_words': args.segment_words,
            'segment_stride': args.segment_stride,
            'max_segments_per_doc': args.max_segments_per_doc,
            'query_segment_cache': (
                str(args.query_segment_cache)
                if args.query_segment_cache is not None
                else None
            ),
            'query_segment_words': args.query_segment_words,
            'query_segment_stride': args.query_segment_stride,
            'max_query_segments': args.max_query_segments,
            'segment_active_k': args.segment_active_k,
            'query_segment_active_k': args.query_segment_active_k,
            'post_pool_active_k': args.post_pool_active_k,
            'query_active_k': args.query_active_k,
            'query_pool_active_k': args.query_pool_active_k,
            'mixed_query_segment_weight': args.mixed_query_segment_weight,
            'mixed_query_active_k': args.mixed_query_active_k,
            'df_max_ratio': df_max_ratios,
            'top_k': args.top_k,
            'bm25_k1': args.bm25_k1,
            'bm25_b': args.bm25_b,
            'device': str(device),
        },
        'query_count': len(query_ids),
        'results': results,
    })
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
