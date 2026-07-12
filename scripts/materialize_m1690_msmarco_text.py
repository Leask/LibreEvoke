#!/usr/bin/env python3
"""Materialize pinned MS MARCO identifiers for M1690 training surfaces."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


SCHEMA_NAME = 'm1690_msmarco_text_materialization_v1'


@dataclass(frozen=True)
class SourceRow:
    source_index: int
    query_id: str
    document_ids: tuple[str, ...]
    scores: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-data-dir', type=Path, required=True)
    parser.add_argument('--query-parquet', type=Path, required=True)
    parser.add_argument('--corpus-parquet', type=Path, required=True)
    parser.add_argument('--split-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--surface', choices=('smoke', 's2'), default='smoke')
    parser.add_argument('--write-batch-size', type=int, default=128)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def transform_str(value: str) -> str:
    """Apply the exact encoding repair from the author-provided script."""
    try:
        return value.encode('latin1').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value


def parquet_rows(
    paths: Sequence[Path],
    *,
    columns: Sequence[str],
) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - runtime environment check
        raise RuntimeError('pyarrow is required to materialize text') from exc

    for path in paths:
        parquet_file = parquet.ParquetFile(path)
        for batch in parquet_file.iter_batches(
            batch_size=2_048,
            columns=list(columns),
        ):
            values = batch.to_pydict()
            for offset in range(batch.num_rows):
                yield {name: values[name][offset] for name in columns}


def load_selected_source_rows(
    paths: Sequence[Path],
    selected_indices: set[int],
) -> dict[int, SourceRow]:
    selected: dict[int, SourceRow] = {}
    for source_index, row in enumerate(
        parquet_rows(paths, columns=('query', 'docs', 'scores'))
    ):
        if source_index not in selected_indices:
            continue
        documents = tuple(str(value) for value in row['docs'])
        scores = tuple(float(value) for value in row['scores'])
        if len(documents) != len(scores):
            raise ValueError(f'candidate length mismatch at row {source_index}')
        selected[source_index] = SourceRow(
            source_index=source_index,
            query_id=str(row['query']),
            document_ids=documents,
            scores=scores,
        )
    missing = selected_indices.difference(selected)
    if missing:
        preview = sorted(missing)[:10]
        raise ValueError(f'missing source rows: {preview}')
    return selected


def load_text_lookup(
    path: Path,
    required_ids: set[str],
    *,
    repair_encoding: bool,
) -> dict[str, str]:
    output: dict[str, str] = {}
    for row in parquet_rows([path], columns=('_id', 'text')):
        row_id = str(row['_id'])
        if row_id not in required_ids:
            continue
        text = '' if row['text'] is None else str(row['text'])
        output[row_id] = transform_str(text) if repair_encoding else text
    missing = required_ids.difference(output)
    if missing:
        preview = sorted(missing)[:10]
        raise ValueError(f'missing text identifiers: {preview}')
    return output


def build_materialized_record(
    row: SourceRow,
    query_lookup: Mapping[str, str],
    document_lookup: Mapping[str, str],
) -> dict[str, Any]:
    return {
        'source_index': row.source_index,
        'query_id': row.query_id,
        'query': query_lookup[row.query_id],
        'doc_ids': list(row.document_ids),
        'docs': [document_lookup[row_id] for row_id in row.document_ids],
        'scores': list(row.scores),
    }


def write_split(
    path: Path,
    row_indices: Sequence[int],
    source_rows: Mapping[int, SourceRow],
    query_lookup: Mapping[str, str],
    document_lookup: Mapping[str, str],
    *,
    batch_size: int,
) -> dict[str, Any]:
    try:
        import pyarrow as arrow
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - runtime environment check
        raise RuntimeError('pyarrow is required to write materialized data') from exc

    schema = arrow.schema(
        [
            ('source_index', arrow.int64()),
            ('query_id', arrow.string()),
            ('query', arrow.string()),
            ('doc_ids', arrow.list_(arrow.string())),
            ('docs', arrow.list_(arrow.string())),
            ('scores', arrow.list_(arrow.float64())),
        ]
    )
    candidate_total = 0
    query_digest = hashlib.sha256()
    writer = parquet.ParquetWriter(path, schema=schema, compression='zstd')
    try:
        for offset in range(0, len(row_indices), batch_size):
            batch_indices = row_indices[offset:offset + batch_size]
            records = [
                build_materialized_record(
                    source_rows[row_id],
                    query_lookup,
                    document_lookup,
                )
                for row_id in batch_indices
            ]
            candidate_total += sum(len(record['docs']) for record in records)
            for record in records:
                query_digest.update(record['query_id'].encode('utf-8'))
            writer.write_table(arrow.Table.from_pylist(records, schema=schema))
    finally:
        writer.close()
    return {
        'path': str(path),
        'rows': len(row_indices),
        'candidates': candidate_total,
        'query_id_digest': query_digest.hexdigest(),
        'size': path.stat().st_size,
        'sha256': sha256_file(path),
    }


def main() -> None:
    args = parse_args()
    if args.write_batch_size <= 0:
        raise ValueError('write batch size must be positive')
    if (args.output_dir / 'summary.json').exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.split_manifest.read_text(encoding='utf-8'))
    prefix = 'smoke_' if args.surface == 'smoke' else ''
    train_indices = [int(value) for value in manifest[f'{prefix}train_rows']]
    validation_indices = [
        int(value) for value in manifest[f'{prefix}validation_rows']
    ]
    selected_indices = set(train_indices).union(validation_indices)
    source_paths = sorted(args.source_data_dir.glob('data/*.parquet'))
    if not source_paths:
        source_paths = sorted(args.source_data_dir.glob('*.parquet'))
    source_rows = load_selected_source_rows(source_paths, selected_indices)

    required_query_ids = {row.query_id for row in source_rows.values()}
    required_document_ids = {
        document_id
        for row in source_rows.values()
        for document_id in row.document_ids
    }
    print(
        f'[m1690-materialize] surface={args.surface} rows={len(source_rows)} '
        f'unique_docs={len(required_document_ids)}',
        flush=True,
    )
    query_lookup = load_text_lookup(
        args.query_parquet,
        required_query_ids,
        repair_encoding=False,
    )
    document_lookup = load_text_lookup(
        args.corpus_parquet,
        required_document_ids,
        repair_encoding=True,
    )

    train = write_split(
        args.output_dir / 'train.parquet',
        train_indices,
        source_rows,
        query_lookup,
        document_lookup,
        batch_size=args.write_batch_size,
    )
    validation = write_split(
        args.output_dir / 'validation.parquet',
        validation_indices,
        source_rows,
        query_lookup,
        document_lookup,
        batch_size=args.write_batch_size,
    )
    train_query_ids = {source_rows[index].query_id for index in train_indices}
    validation_query_ids = {
        source_rows[index].query_id for index in validation_indices
    }
    checks = {
        'all_source_rows_resolved': len(source_rows) == len(selected_indices),
        'all_query_ids_resolved': len(query_lookup) == len(required_query_ids),
        'all_document_ids_resolved': (
            len(document_lookup) == len(required_document_ids)
        ),
        'query_disjoint': not train_query_ids.intersection(validation_query_ids),
        'train_candidates_complete': train['candidates'] == 100 * len(train_indices),
        'validation_candidates_complete': (
            validation['candidates'] == 100 * len(validation_indices)
        ),
    }
    payload = {
        'schema': SCHEMA_NAME,
        'surface': args.surface,
        'source_files': [
            {
                'path': str(path),
                'size': path.stat().st_size,
                'sha256': sha256_file(path),
            }
            for path in source_paths
        ],
        'text_files': {
            'queries': {
                'path': str(args.query_parquet),
                'size': args.query_parquet.stat().st_size,
                'sha256': sha256_file(args.query_parquet),
            },
            'corpus': {
                'path': str(args.corpus_parquet),
                'size': args.corpus_parquet.stat().st_size,
                'sha256': sha256_file(args.corpus_parquet),
            },
        },
        'required_queries': len(required_query_ids),
        'required_documents': len(required_document_ids),
        'outputs': {
            'train': train,
            'validation': validation,
        },
        'gate': {
            'checks': checks,
            'authorize_teacher_observability': all(checks.values()),
        },
    }
    summary_path = args.output_dir / 'summary.json'
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    decision = (
        'authorize_teacher_observability'
        if payload['gate']['authorize_teacher_observability']
        else 'stop'
    )
    print(f'[m1690-materialize] decision={decision}', flush=True)
    print(f'[m1690-materialize] wrote {summary_path}', flush=True)


if __name__ == '__main__':
    main()
