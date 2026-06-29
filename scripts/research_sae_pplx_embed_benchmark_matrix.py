#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any


def parse_ints(value: str) -> list[int]:
    return [int(part) for part in value.replace(',', ' ').split() if part]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark PPLX SentenceTransformer embedding parameters.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-id', default='perplexity-ai/pplx-embed-v1-0.6B')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--doc-sample-rows', type=int, default=1024)
    parser.add_argument('--query-sample-rows', type=int, default=2048)
    parser.add_argument('--max-seq-lengths', default='256 384 512')
    parser.add_argument('--max-text-chars-list', default='3000 4500 6000')
    parser.add_argument('--doc-batches', default='32 48 64 96 128')
    parser.add_argument('--query-batches', default='128 256 384 512 768')
    parser.add_argument('--buffer-sizes', default='2048 4096 8192')
    parser.add_argument(
        '--weighted-doc-rows',
        type=int,
        default=387_615,
        help='Expected full document rows for weighted common-config selection.',
    )
    parser.add_argument(
        '--weighted-query-rows',
        type=int,
        default=59_438,
        help='Expected full query rows for weighted common-config selection.',
    )
    return parser.parse_args()


def read_texts(path: Path, *, limit: int, max_chars: int) -> list[str]:
    texts: list[str] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get('text') or '')
            if max_chars > 0:
                text = text[:max_chars]
            texts.append(text)
            if len(texts) >= limit:
                break
    if not texts:
        raise RuntimeError(f'no texts loaded from {path}')
    return texts


def encode_in_buffers(
    *,
    model: Any,
    texts: list[str],
    batch_size: int,
    buffer_size: int,
    normalize: bool,
) -> int:
    rows = 0
    buffer_size = max(batch_size, buffer_size)
    for start in range(0, len(texts), buffer_size):
        chunk = texts[start : start + buffer_size]
        embeddings = model.encode(
            chunk,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        rows += len(embeddings)
    return rows


def bench_one(
    *,
    model: Any,
    torch: Any,
    source: str,
    path: Path,
    sample_rows: int,
    max_seq_length: int,
    max_text_chars: int,
    batch_size: int,
    buffer_size: int,
) -> dict[str, Any]:
    model.max_seq_length = int(max_seq_length)
    texts = read_texts(path, limit=sample_rows, max_chars=max_text_chars)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    ok = True
    error = None
    rows = 0
    try:
        rows = encode_in_buffers(
            model=model,
            texts=texts,
            batch_size=batch_size,
            buffer_size=buffer_size,
            normalize=False,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 - benchmark must report OOM/failures.
        ok = False
        error = repr(exc)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elapsed = max(time.monotonic() - started, 1e-9)
    peak_mb = None
    if torch.cuda.is_available():
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    return {
        'batch_size': int(batch_size),
        'buffer_size': int(buffer_size),
        'elapsed_s': round(elapsed, 3),
        'error': error,
        'max_seq_length': int(max_seq_length),
        'max_text_chars': int(max_text_chars),
        'ok': bool(ok),
        'peak_cuda_allocated_mb': peak_mb,
        'rows': int(rows),
        'rows_per_s': round(rows / elapsed, 3) if ok else 0.0,
        'sample_rows': int(len(texts)),
        'source': source,
    }


def best_by_key(results: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    best: dict[tuple[int, int], dict[str, Any]] = {}
    for row in results:
        if not row.get('ok'):
            continue
        key = (int(row['max_seq_length']), int(row['max_text_chars']))
        current = best.get(key)
        if current is None or float(row['rows_per_s']) > float(current['rows_per_s']):
            best[key] = row
    return best


def choose_recommendation(
    *,
    doc_results: list[dict[str, Any]],
    query_results: list[dict[str, Any]],
    weighted_doc_rows: int,
    weighted_query_rows: int,
) -> dict[str, Any]:
    best_doc = best_by_key(doc_results)
    best_query = best_by_key(query_results)
    candidates: list[dict[str, Any]] = []
    for key in sorted(set(best_doc) & set(best_query)):
        doc = best_doc[key]
        query = best_query[key]
        doc_seconds = weighted_doc_rows / max(float(doc['rows_per_s']), 1e-9)
        query_seconds = weighted_query_rows / max(float(query['rows_per_s']), 1e-9)
        candidates.append(
            {
                'doc': doc,
                'estimated_doc_seconds': round(doc_seconds, 1),
                'estimated_query_seconds': round(query_seconds, 1),
                'estimated_total_seconds': round(doc_seconds + query_seconds, 1),
                'max_seq_length': key[0],
                'max_text_chars': key[1],
                'query': query,
            },
        )
    if not candidates:
        raise RuntimeError('no successful common benchmark config')
    candidates.sort(key=lambda row: (row['estimated_total_seconds'], row['max_seq_length']))
    return candidates[0]


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from sentence_transformers import SentenceTransformer
    import torch

    model = SentenceTransformer(
        args.model_id,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )

    max_seq_lengths = parse_ints(args.max_seq_lengths)
    max_text_chars_list = parse_ints(args.max_text_chars_list)
    doc_batches = parse_ints(args.doc_batches)
    query_batches = parse_ints(args.query_batches)
    buffer_sizes = parse_ints(args.buffer_sizes)

    results: list[dict[str, Any]] = []
    results_path = args.output_dir / 'benchmark_results.jsonl'
    with results_path.open('w', encoding='utf-8') as handle:
        for max_seq in max_seq_lengths:
            for max_chars in max_text_chars_list:
                for batch_size in doc_batches:
                    for buffer_size in buffer_sizes:
                        row = bench_one(
                            model=model,
                            torch=torch,
                            source='documents',
                            path=args.documents,
                            sample_rows=args.doc_sample_rows,
                            max_seq_length=max_seq,
                            max_text_chars=max_chars,
                            batch_size=batch_size,
                            buffer_size=buffer_size,
                        )
                        results.append(row)
                        handle.write(json.dumps(row, sort_keys=True) + '\n')
                        handle.flush()
                        print(json.dumps(row, sort_keys=True), flush=True)
                for batch_size in query_batches:
                    for buffer_size in buffer_sizes:
                        row = bench_one(
                            model=model,
                            torch=torch,
                            source='queries',
                            path=args.queries,
                            sample_rows=args.query_sample_rows,
                            max_seq_length=max_seq,
                            max_text_chars=max_chars,
                            batch_size=batch_size,
                            buffer_size=buffer_size,
                        )
                        results.append(row)
                        handle.write(json.dumps(row, sort_keys=True) + '\n')
                        handle.flush()
                        print(json.dumps(row, sort_keys=True), flush=True)

    doc_results = [row for row in results if row['source'] == 'documents']
    query_results = [row for row in results if row['source'] == 'queries']
    recommendation = choose_recommendation(
        doc_results=doc_results,
        query_results=query_results,
        weighted_doc_rows=int(args.weighted_doc_rows),
        weighted_query_rows=int(args.weighted_query_rows),
    )
    summary = {
        'documents': str(args.documents),
        'doc_sample_rows': int(args.doc_sample_rows),
        'model_id': args.model_id,
        'queries': str(args.queries),
        'query_sample_rows': int(args.query_sample_rows),
        'recommendation': recommendation,
        'results_path': str(results_path),
        'weighted_doc_rows': int(args.weighted_doc_rows),
        'weighted_query_rows': int(args.weighted_query_rows),
    }
    (args.output_dir / 'benchmark_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
