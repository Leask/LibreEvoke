#!/usr/bin/env python3
"""Export qrels-free M1549 tail targets over frozen dense-root embeddings."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import psycopg
from psycopg import sql

from audit_m1550_unified_score_representability import (
    QueryCase,
    build_cases,
    fetch_dataset_info,
    load_qrels,
    load_queries,
    qident,
)


SCHEMA = 'm1552_frozen_residual_dataset_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='ii42_beir15')
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dense-k', type=int, default=256)
    parser.add_argument('--lexical-reserve', type=int, default=16)
    parser.add_argument('--preserve-top-k', type=int, default=99)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=100)
    parser.add_argument('--fetch-chunk-size', type=int, default=2_000)
    parser.add_argument('--uncompressed', action='store_true')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_embedding(raw: str, *, expected_dims: int | None = None) -> np.ndarray:
    value = raw.strip()
    if not value.startswith('[') or not value.endswith(']'):
        raise ValueError('expected PostgreSQL vector text')
    embedding = np.fromstring(value[1:-1], sep=',', dtype=np.float32)
    if expected_dims is not None and len(embedding) != expected_dims:
        raise ValueError(
            f'expected {expected_dims} embedding dims, got {len(embedding)}'
        )
    return embedding


def chunks(values: Sequence[str], size: int) -> Sequence[Sequence[str]]:
    return [values[offset:offset + size] for offset in range(0, len(values), size)]


def fetch_doc_embeddings(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    doc_table: str,
    doc_ids: Sequence[str],
    chunk_size: int,
) -> dict[str, np.ndarray]:
    result = {}
    for batch in chunks(doc_ids, chunk_size):
        rows = conn.execute(
            sql.SQL("""
                SELECT doc_id, embedding::text
                FROM {}.{}
                WHERE doc_id = ANY(%s::text[])
            """).format(qident(schema), qident(doc_table)),
            (list(batch),),
        ).fetchall()
        for doc_id, embedding in rows:
            result[str(doc_id)] = parse_embedding(str(embedding))
    missing = sorted(set(doc_ids) - set(result))
    if missing:
        raise ValueError(f'{doc_table}: missing embeddings: {missing[:3]}')
    return result


def case_positions(case: QueryCase) -> tuple[np.ndarray, np.ndarray, int]:
    position = {
        doc_id: index for index, doc_id in enumerate(case.candidates)
    }
    dense = np.asarray(
        [position[doc_id] for doc_id in case.dense],
        dtype=np.int16,
    )
    teacher = np.asarray(
        [position[doc_id] for doc_id in case.teacher],
        dtype=np.int16,
    )
    return dense, teacher, int(teacher[99])


def write_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    cases: Sequence[QueryCase],
) -> dict[str, Any]:
    info = fetch_dataset_info(conn, schema=args.schema, dataset=dataset)
    doc_table = str(info['table_name'])
    queries = load_queries(conn, schema=args.schema, dataset=dataset, limit=0)
    query_by_id = {str(row['query_id']): row for row in queries}
    query_ids = [case.query_id for case in cases]
    unique_doc_ids = sorted({
        doc_id for case in cases for doc_id in case.candidates
    })
    doc_embedding_by_id = fetch_doc_embeddings(
        conn,
        schema=args.schema,
        doc_table=doc_table,
        doc_ids=unique_doc_ids,
        chunk_size=args.fetch_chunk_size,
    )
    dimensions = len(next(iter(doc_embedding_by_id.values())))
    doc_index = {doc_id: index for index, doc_id in enumerate(unique_doc_ids)}
    candidate_count = max(len(case.candidates) for case in cases)
    dense_count = max(len(case.dense) for case in cases)

    candidate_doc_indices = np.full(
        (len(cases), candidate_count),
        -1,
        dtype=np.int32,
    )
    dense_positions = np.full(
        (len(cases), dense_count),
        -1,
        dtype=np.int16,
    )
    teacher_order_positions = np.full(
        (len(cases), candidate_count),
        -1,
        dtype=np.int16,
    )
    teacher_target_positions = np.empty(len(cases), dtype=np.int16)
    candidate_counts = np.empty(len(cases), dtype=np.int16)
    for row_index, case in enumerate(cases):
        candidate_counts[row_index] = len(case.candidates)
        candidate_doc_indices[row_index, :len(case.candidates)] = [
            doc_index[doc_id] for doc_id in case.candidates
        ]
        dense, teacher, target = case_positions(case)
        dense_positions[row_index, :len(dense)] = dense
        teacher_order_positions[row_index, :len(teacher)] = teacher
        teacher_target_positions[row_index] = target

    query_embeddings = np.stack([
        parse_embedding(
            str(query_by_id[query_id]['embedding']),
            expected_dims=dimensions,
        )
        for query_id in query_ids
    ]).astype(np.float16)
    doc_embeddings = np.stack([
        doc_embedding_by_id[doc_id] for doc_id in unique_doc_ids
    ]).astype(np.float16)

    dataset_dir = args.output_dir / dataset
    dataset_dir.mkdir(parents=True)
    array_path = dataset_dir / 'residual_teacher.npz'
    writer = np.savez if args.uncompressed else np.savez_compressed
    writer(
        array_path,
        candidate_counts=candidate_counts,
        candidate_doc_indices=candidate_doc_indices,
        dense_positions=dense_positions,
        doc_embeddings=doc_embeddings,
        doc_ids=np.asarray(unique_doc_ids),
        query_embeddings=query_embeddings,
        query_ids=np.asarray(query_ids),
        teacher_order_positions=teacher_order_positions,
        teacher_target_positions=teacher_target_positions,
    )
    qrels = load_qrels(conn, schema=args.schema, dataset=dataset)
    selected_qrels = {query_id: qrels[query_id] for query_id in query_ids}
    qrels_path = dataset_dir / 'evaluation_qrels.json'
    qrels_path.write_text(
        json.dumps(selected_qrels, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    sha256 = hashlib.sha256(array_path.read_bytes()).hexdigest()
    return {
        'array_path': str(array_path),
        'array_sha256': sha256,
        'array_size': array_path.stat().st_size,
        'candidate_count_max': candidate_count,
        'dataset': dataset,
        'dense_count_max': dense_count,
        'dimensions': dimensions,
        'document_count': len(unique_doc_ids),
        'qrels_path': str(qrels_path),
        'query_count': len(cases),
    }


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.fetch_chunk_size <= 0:
        raise ValueError('--fetch-chunk-size must be positive')
    args.output_dir.mkdir(parents=True)
    started = time.monotonic()
    rows = []
    with psycopg.connect(args.dsn) as conn:
        conn.prepare_threshold = None
        conn.execute('SELECT set_config(%s, %s, false)', ('statement_timeout', '0'))
        for dataset in parse_csv(args.datasets):
            cases = build_cases(conn, args=args, dataset=dataset)
            rows.append(write_dataset(
                conn,
                args=args,
                dataset=dataset,
                cases=cases,
            ))
            print(
                f"[m1552-export] {dataset} queries={len(cases)} "
                f"docs={rows[-1]['document_count']} "
                f"bytes={rows[-1]['array_size']}",
                flush=True,
            )
    payload = {
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'datasets': rows,
        'elapsed_seconds': time.monotonic() - started,
        'qrels_usage': 'evaluation_only_sidecar_not_training_arrays',
        'schema': SCHEMA,
        'teacher': {
            'candidate_source': 'dense_top256_plus_16_unique_bm25',
            'preserve_top_k': args.preserve_top_k,
            'target': 'm1549_rank100_document',
        },
    }
    (args.output_dir / 'manifest.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
