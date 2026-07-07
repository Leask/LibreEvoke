#!/usr/bin/env python3
"""Build dense rankings aligned to a P1 atom/root JSONL export.

The native matrix runner accepts a ``dense_rankings.jsonl`` file for
``dense_overlap_at_100``.  That reference must be generated from the same
root embeddings as the P1 atom export; otherwise overlap becomes a comparison
against a different dense surface rather than a dense-equivalence gate.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


DEFAULT_DOCUMENTS_FILE = 'documents.p1_atoms.jsonl'
DEFAULT_QUERIES_FILE = 'queries.p1_atoms.jsonl'


@dataclass(frozen=True)
class DatasetResult:
    dataset: str
    document_count: int
    elapsed_s: float
    output_path: str
    query_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build aligned dense rankings from P1 atom JSONL roots.',
    )
    parser.add_argument('--atom-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='',
        help='Comma-separated dataset list. Defaults to discovered dirs.',
    )
    parser.add_argument('--documents-file', default=DEFAULT_DOCUMENTS_FILE)
    parser.add_argument('--queries-file', default=DEFAULT_QUERIES_FILE)
    parser.add_argument('--embedding-field', default='embedding')
    parser.add_argument('--id-field', default='id')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--manifest-name', default='aligned_dense_rankings_manifest.json')
    parser.add_argument(
        '--include-scores',
        action='store_true',
        help='Also write raw dense scores aligned with doc_ids.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m608-aligned-dense] {message}', flush=True)


def validate_args(args: argparse.Namespace) -> None:
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.doc_batch_size <= 0:
        raise ValueError('--doc-batch-size must be positive')


def parse_datasets(atom_root: Path, raw_datasets: str) -> list[str]:
    if raw_datasets.strip():
        return [
            item.strip()
            for item in raw_datasets.split(',')
            if item.strip()
        ]
    datasets = []
    for child in sorted(atom_root.iterdir()):
        if not child.is_dir():
            continue
        if (child / DEFAULT_DOCUMENTS_FILE).exists() and (
            child / DEFAULT_QUERIES_FILE
        ).exists():
            datasets.append(child.name)
    if not datasets:
        raise ValueError(f'no datasets discovered under {atom_root}')
    return datasets


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def row_id(row: dict[str, Any], *, id_field: str, path: Path) -> str:
    value = row.get(id_field)
    if value is None:
        raise ValueError(f'{path}: row missing id field {id_field!r}')
    return str(value)


def row_embedding(
    row: dict[str, Any],
    *,
    embedding_field: str,
    path: Path,
    row_identifier: str,
) -> list[float]:
    value = row.get(embedding_field)
    if not isinstance(value, list) or not value:
        raise ValueError(
            f'{path}: row {row_identifier!r} missing non-empty '
            f'{embedding_field!r}',
        )
    return [float(item) for item in value]


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return matrix / norms


def load_queries(
    path: Path,
    *,
    embedding_field: str,
    id_field: str,
) -> tuple[list[str], np.ndarray]:
    query_ids = []
    embeddings = []
    for row in iter_jsonl(path):
        identifier = row_id(row, id_field=id_field, path=path)
        query_ids.append(identifier)
        embeddings.append(
            row_embedding(
                row,
                embedding_field=embedding_field,
                path=path,
                row_identifier=identifier,
            ),
        )
    if not embeddings:
        raise ValueError(f'{path}: no query rows')
    matrix = normalize_matrix(np.asarray(embeddings, dtype=np.float32))
    return query_ids, matrix


def iter_document_batches(
    path: Path,
    *,
    batch_size: int,
    embedding_field: str,
    id_field: str,
) -> Iterable[tuple[list[str], np.ndarray]]:
    doc_ids = []
    embeddings = []
    for row in iter_jsonl(path):
        identifier = row_id(row, id_field=id_field, path=path)
        doc_ids.append(identifier)
        embeddings.append(
            row_embedding(
                row,
                embedding_field=embedding_field,
                path=path,
                row_identifier=identifier,
            ),
        )
        if len(doc_ids) >= batch_size:
            matrix = normalize_matrix(np.asarray(embeddings, dtype=np.float32))
            yield doc_ids, matrix
            doc_ids = []
            embeddings = []
    if doc_ids:
        matrix = normalize_matrix(np.asarray(embeddings, dtype=np.float32))
        yield doc_ids, matrix


def update_top_docs(
    *,
    top_doc_ids: list[list[str]],
    top_scores: list[np.ndarray],
    batch_doc_ids: list[str],
    batch_scores: np.ndarray,
    top_k: int,
) -> None:
    for query_index, scores in enumerate(batch_scores):
        if len(top_doc_ids[query_index]) == 0:
            merged_ids = batch_doc_ids
            merged_scores = scores
        else:
            merged_ids = top_doc_ids[query_index] + batch_doc_ids
            merged_scores = np.concatenate([top_scores[query_index], scores])

        limit = min(top_k, len(merged_ids))
        order = np.argsort(-merged_scores, kind='mergesort')[:limit]
        top_doc_ids[query_index] = [merged_ids[int(index)] for index in order]
        top_scores[query_index] = merged_scores[order].astype(
            np.float32,
            copy=True,
        )


def build_dataset_rankings(
    *,
    atom_root: Path,
    output_root: Path,
    dataset: str,
    documents_file: str,
    queries_file: str,
    embedding_field: str,
    id_field: str,
    top_k: int,
    doc_batch_size: int,
    include_scores: bool,
) -> DatasetResult:
    started = time.monotonic()
    dataset_dir = atom_root / dataset
    document_path = dataset_dir / documents_file
    query_path = dataset_dir / queries_file
    if not document_path.exists():
        raise FileNotFoundError(document_path)
    if not query_path.exists():
        raise FileNotFoundError(query_path)

    query_ids, query_matrix = load_queries(
        query_path,
        embedding_field=embedding_field,
        id_field=id_field,
    )
    top_doc_ids = [[] for _ in query_ids]
    top_scores = [
        np.asarray([], dtype=np.float32)
        for _ in query_ids
    ]
    document_count = 0

    for batch_doc_ids, document_matrix in iter_document_batches(
        document_path,
        batch_size=doc_batch_size,
        embedding_field=embedding_field,
        id_field=id_field,
    ):
        scores = query_matrix @ document_matrix.T
        update_top_docs(
            top_doc_ids=top_doc_ids,
            top_scores=top_scores,
            batch_doc_ids=batch_doc_ids,
            batch_scores=scores,
            top_k=top_k,
        )
        document_count += len(batch_doc_ids)

    output_dir = output_root / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'dense_rankings.jsonl'
    with output_path.open('w', encoding='utf-8') as handle:
        for query_id, doc_ids, scores in zip(
            query_ids,
            top_doc_ids,
            top_scores,
            strict=True,
        ):
            row = {
                'query_id': query_id,
                'doc_ids': doc_ids,
            }
            if include_scores:
                row['scores'] = [
                    float(score)
                    for score in scores[:len(doc_ids)]
                ]
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                ) + '\n',
            )

    return DatasetResult(
        dataset=dataset,
        document_count=document_count,
        elapsed_s=time.monotonic() - started,
        output_path=str(output_path),
        query_count=len(query_ids),
    )


def write_manifest(
    *,
    args: argparse.Namespace,
    datasets: list[str],
    results: list[DatasetResult],
) -> None:
    manifest_path = args.output_root / args.manifest_name
    manifest = {
        'atom_root': str(args.atom_root),
        'datasets': datasets,
        'documents_file': args.documents_file,
        'embedding_field': args.embedding_field,
        'id_field': args.id_field,
        'queries_file': args.queries_file,
        'results': [result.__dict__ for result in results],
        'include_scores': args.include_scores,
        'top_k': args.top_k,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    datasets = parse_datasets(args.atom_root, args.datasets)
    args.output_root.mkdir(parents=True, exist_ok=True)

    results = []
    for dataset in datasets:
        log(f'{dataset}: build aligned dense rankings')
        result = build_dataset_rankings(
            atom_root=args.atom_root,
            output_root=args.output_root,
            dataset=dataset,
            documents_file=args.documents_file,
            queries_file=args.queries_file,
            embedding_field=args.embedding_field,
            id_field=args.id_field,
            top_k=args.top_k,
            doc_batch_size=args.doc_batch_size,
            include_scores=args.include_scores,
        )
        results.append(result)
        log(
            f'{dataset}: wrote {result.query_count} queries over '
            f'{result.document_count} docs in {result.elapsed_s:.1f}s',
        )

    write_manifest(args=args, datasets=datasets, results=results)


if __name__ == '__main__':
    main()
