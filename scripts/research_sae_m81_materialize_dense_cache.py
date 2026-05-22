#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from research_sae_common import ensure_dir, write_json
from research_sae_m80_sparse_preservation import choose_device, load_dense_student


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m81'
    / 'large-stage-a-v0'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m81/dense-cache-v0'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Materialize M81 dense vectors into mmap-friendly arrays.',
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--documents-path', type=Path, default=None)
    parser.add_argument('--queries-path', type=Path, default=None)
    parser.add_argument('--dense-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--encode-batch-size', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-documents', type=int, default=0)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--skip-documents', action='store_true')
    parser.add_argument('--skip-queries', action='store_true')
    return parser.parse_args()


def iter_text_rows(path: Path, *, limit: int) -> Iterable[dict[str, Any]]:
    count = 0
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_id = row.get('id', row.get('record_id'))
            text = str(row.get('text') or '')
            if row_id is None or not text:
                continue
            yield {
                'id': str(row_id),
                'text': text,
                'split': str(row.get('split') or ''),
                'source': str(row.get('source') or ''),
                'source_family': str(row.get('source_family') or ''),
                'kind': str(row.get('kind') or ''),
            }
            count += 1
            if limit > 0 and count >= limit:
                break


def count_rows(path: Path, *, limit: int) -> int:
    return sum(1 for _ in iter_text_rows(path, limit=limit))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


@torch.no_grad()
def materialize_split(
    *,
    label: str,
    path: Path,
    output_dir: Path,
    limit: int,
    prefix: str,
    model: torch.nn.Module,
    vector_dim: int,
    batch_size: int,
) -> dict[str, Any]:
    row_count = count_rows(path, limit=limit)
    ids_path = output_dir / f'{label}.ids.jsonl'
    vectors_path = output_dir / f'{label}.vectors.npy'
    vectors = np.lib.format.open_memmap(
        vectors_path,
        mode='w+',
        dtype=np.float32,
        shape=(row_count, vector_dim),
    )
    ids: list[dict[str, Any]] = []
    rows_buffer: list[dict[str, Any]] = []
    index = 0

    def flush() -> None:
        nonlocal index, rows_buffer
        if not rows_buffer:
            return
        texts = [prefix + row['text'] for row in rows_buffer]
        batch = model(texts).detach().cpu().numpy().astype(np.float32)
        end = index + len(rows_buffer)
        vectors[index:end] = batch
        for offset, row in enumerate(rows_buffer):
            ids.append(
                {
                    'offset': index + offset,
                    'id': row['id'],
                    'split': row['split'],
                    'source': row['source'],
                    'source_family': row['source_family'],
                    'kind': row['kind'],
                }
            )
        index = end
        rows_buffer = []

    for row in iter_text_rows(path, limit=limit):
        rows_buffer.append(row)
        if len(rows_buffer) >= batch_size:
            flush()
    flush()
    vectors.flush()
    write_jsonl(ids_path, ids)
    return {
        'label': label,
        'input_path': str(path),
        'ids_path': str(ids_path),
        'vectors_path': str(vectors_path),
        'rows': row_count,
        'vector_dim': vector_dim,
    }


def main() -> int:
    args = parse_args()
    if args.skip_documents and args.skip_queries:
        raise ValueError('cannot skip both documents and queries')
    ensure_dir(args.output_dir)
    documents_path = (
        args.documents_path
        if args.documents_path is not None
        else args.corpus_dir / 'documents.jsonl'
    )
    queries_path = (
        args.queries_path
        if args.queries_path is not None
        else args.corpus_dir / 'queries.jsonl'
    )
    device = choose_device(args.device)
    model, dense_args = load_dense_student(args.dense_checkpoint, device=device)
    model.eval()
    vector_dim = int(dense_args.output_dim)
    batch_size = (
        int(args.encode_batch_size)
        if args.encode_batch_size > 0
        else int(dense_args.encode_batch_size)
    )
    started = time.perf_counter()
    splits = []
    if not args.skip_documents:
        splits.append(
            materialize_split(
                label='documents',
                path=documents_path,
                output_dir=args.output_dir,
                limit=args.max_documents,
                prefix=str(dense_args.document_prefix),
                model=model,
                vector_dim=vector_dim,
                batch_size=batch_size,
            )
        )
    if not args.skip_queries:
        splits.append(
            materialize_split(
                label='queries',
                path=queries_path,
                output_dir=args.output_dir,
                limit=args.max_queries,
                prefix=str(dense_args.query_prefix),
                model=model,
                vector_dim=vector_dim,
                batch_size=batch_size,
            )
        )
    manifest = {
        'status': 'm81_dense_cache',
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'corpus_dir': str(args.corpus_dir),
        'documents_path': str(documents_path),
        'queries_path': str(queries_path),
        'dense_checkpoint': str(args.dense_checkpoint),
        'output_dir': str(args.output_dir),
        'device': str(device),
        'batch_size': batch_size,
        'splits': splits,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    write_json(args.output_dir / 'manifest.json', manifest)
    print(f'wrote M81 dense cache -> {args.output_dir}')
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
