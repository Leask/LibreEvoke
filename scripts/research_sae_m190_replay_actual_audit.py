#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Iterable


DATASETS = (
    'nfcorpus',
    'scifact',
    'arguana',
    'scidocs',
    'fiqa',
    'trec-covid',
    'webis-touche2020',
    'cqadupstack',
    'quora',
    'nq',
    'dbpedia-entity',
    'hotpotqa',
    'fever',
    'climate-fever',
    'msmarco',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit the BEIR15-only M190 replay-actual corpus root.',
    )
    parser.add_argument(
        '--root',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/'
            'ii42-m190-replay-actual-beir15-pplx1024',
        ),
    )
    parser.add_argument(
        '--beir-root',
        type=Path,
        default=Path('/home/huoju/leask/data/beir_official'),
    )
    parser.add_argument('--output-json', type=Path, default=None)
    parser.add_argument('--manifest-root', type=Path, default=None)
    parser.add_argument('--write-list-files', action='store_true')
    parser.add_argument('--query-repeat', type=int, default=2)
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--dimension-sample-rows', type=int, default=2)
    parser.add_argument('--fail-on-error', action='store_true', default=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def line_count(path: Path) -> int:
    output = subprocess.check_output(
        ['wc', '-l', str(path)],
        text=True,
    )
    return int(output.strip().split()[0])


def qrel_query_ids(dataset_root: Path, split: str) -> set[str]:
    path = dataset_root / 'qrels' / f'{split}.tsv'
    if not path.exists():
        return set()
    query_ids: set[str] = set()
    with path.open(encoding='utf-8') as handle:
        header = handle.readline().strip().split('\t')
        if header[:3] != ['query-id', 'corpus-id', 'score']:
            raise ValueError(f'invalid qrels header: {path}')
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) >= 3:
                query_ids.add(parts[0])
    return query_ids


def sample_embedding_dims(path: Path, *, sample_rows: int) -> list[int]:
    dims: list[int] = []
    for row in read_jsonl(path):
        embedding = row.get('embedding')
        if embedding is None:
            embedding = row.get('vector')
        dims.append(len(embedding or []))
        if len(dims) >= sample_rows:
            break
    return dims


def audit_dataset(
    *,
    root: Path,
    beir_root: Path,
    dataset: str,
    expected_dim: int,
    dimension_sample_rows: int,
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    dataset_root = root / dataset
    official_root = beir_root / dataset
    files = {
        'summary': dataset_root / 'm150_prepare_summary.json',
        'documents_input': dataset_root / 'documents.input.jsonl',
        'documents': dataset_root / 'documents.jsonl',
        'queries_input': dataset_root / 'queries.input.jsonl',
        'queries': dataset_root / 'queries.jsonl',
        'done': dataset_root / '.materialized_done',
    }
    for label, path in files.items():
        if label == 'done':
            if not path.exists():
                failures.append(f'missing marker: {path}')
            continue
        if not path.is_file():
            failures.append(f'missing file: {path}')

    if failures:
        return {'dataset': dataset, 'failures': failures}, failures

    summary = json.loads(files['summary'].read_text(encoding='utf-8'))
    expected_docs = int(summary.get('documents', -1))
    expected_queries = int(summary.get('queries', -1))
    counts = {
        'documents_input': line_count(files['documents_input']),
        'documents': line_count(files['documents']),
        'queries_input': line_count(files['queries_input']),
        'queries': line_count(files['queries']),
    }
    if counts['documents_input'] != expected_docs:
        failures.append(
            'documents.input line count mismatch: '
            f'{counts["documents_input"]} != {expected_docs}',
        )
    if counts['documents'] != expected_docs:
        failures.append(
            'documents line count mismatch: '
            f'{counts["documents"]} != {expected_docs}',
        )
    if counts['queries_input'] != expected_queries:
        failures.append(
            'queries.input line count mismatch: '
            f'{counts["queries_input"]} != {expected_queries}',
        )
    if counts['queries'] != expected_queries:
        failures.append(
            'queries line count mismatch: '
            f'{counts["queries"]} != {expected_queries}',
        )

    doc_dims = sample_embedding_dims(
        files['documents'],
        sample_rows=dimension_sample_rows,
    )
    query_dims = sample_embedding_dims(
        files['queries'],
        sample_rows=dimension_sample_rows,
    )
    bad_dims = [
        dim
        for dim in [*doc_dims, *query_dims]
        if dim != expected_dim
    ]
    if bad_dims:
        failures.append(f'embedding dim mismatch samples: {bad_dims}')

    train_ids = qrel_query_ids(official_root, 'train')
    dev_ids = qrel_query_ids(official_root, 'dev')
    test_ids = qrel_query_ids(official_root, 'test')
    safe_ids = train_ids | dev_ids
    official_query_ids: set[str] = set()
    source_counts: dict[str, int] = {}
    for row in read_jsonl(files['queries_input']):
        metadata = row.get('metadata') or {}
        source = str(metadata.get('m150_source'))
        source_counts[source] = source_counts.get(source, 0) + 1
        if source == 'beir15_train_dev_query':
            official_query_ids.add(str(metadata.get('raw_id')))

    test_overlap = len(official_query_ids & test_ids)
    unsafe_official = len(official_query_ids - safe_ids)
    if test_overlap:
        failures.append(f'test query overlap: {test_overlap}')
    if unsafe_official:
        failures.append(f'unsafe official query ids: {unsafe_official}')
    if summary.get('test_qrels_used_for_training') is not False:
        failures.append('summary test_qrels_used_for_training is not false')

    row = {
        'dataset': dataset,
        'documents': expected_docs,
        'queries': expected_queries,
        'safe_train_dev_query_ids': int(
            summary.get('safe_train_dev_query_ids', 0),
        ),
        'source_counts': source_counts,
        'line_counts': counts,
        'doc_dim_samples': doc_dims,
        'query_dim_samples': query_dims,
        'test_query_overlap': test_overlap,
        'unsafe_official_query_ids': unsafe_official,
        'failures': failures,
    }
    return row, failures


def write_list_files(
    *,
    root: Path,
    manifest_root: Path,
    rows: list[dict[str, Any]],
) -> None:
    manifest_root.mkdir(parents=True, exist_ok=True)
    documents = manifest_root / 'documents.files'
    queries = manifest_root / 'queries.files'
    with documents.open('w', encoding='utf-8') as doc_handle:
        with queries.open('w', encoding='utf-8') as query_handle:
            for row in rows:
                dataset = row['dataset']
                doc_handle.write(str(root / dataset / 'documents.jsonl') + '\n')
                query_handle.write(str(root / dataset / 'queries.jsonl') + '\n')


def main() -> int:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for dataset in DATASETS:
        row, dataset_failures = audit_dataset(
            root=args.root,
            beir_root=args.beir_root,
            dataset=dataset,
            expected_dim=args.expected_dim,
            dimension_sample_rows=args.dimension_sample_rows,
        )
        rows.append(row)
        for failure in dataset_failures:
            failures.append({'dataset': dataset, 'failure': failure})

    total_documents = sum(int(row.get('documents', 0)) for row in rows)
    total_queries = sum(int(row.get('queries', 0)) for row in rows)
    result = {
        'root': str(args.root),
        'beir_root': str(args.beir_root),
        'dataset_count': len(rows),
        'total_documents': total_documents,
        'total_queries': total_queries,
        'query_repeat': args.query_repeat,
        'expected_records_per_epoch': (
            total_documents + args.query_repeat * total_queries
        ),
        'embedding_dim_expected': args.expected_dim,
        'failures': failures,
        'rows': rows,
    }
    if args.write_list_files:
        if args.manifest_root is None:
            raise ValueError('--manifest-root is required with --write-list-files')
        write_list_files(
            root=args.root,
            manifest_root=args.manifest_root,
            rows=rows,
        )
        result['documents_list'] = str(args.manifest_root / 'documents.files')
        result['queries_list'] = str(args.manifest_root / 'queries.files')

    payload = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload, encoding='utf-8')
    print(payload, end='')
    if failures and args.fail_on_error:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
