#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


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

REQUIRED_NEUTRAL_SOURCES = ('wikipedia', 'arxiv', 'pubmed')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build the strict M160A Stage-A manifest. The manifest combines '
            'official BEIR PPLX rows with source-labelled neutral PPLX rows '
            'and records per-source repeats explicitly.'
        ),
    )
    parser.add_argument(
        '--m150-beir-root',
        type=Path,
        default=Path('/home/huoju/leask/runs/m150-beir-full-pplx'),
    )
    parser.add_argument(
        '--beir-root',
        type=Path,
        default=Path('/home/huoju/leask/data/beir_official'),
        help='Official BEIR root used to exclude held-out test query text.',
    )
    parser.add_argument(
        '--external-pplx-root',
        type=Path,
        default=Path('/home/huoju/leask/runs/m130-pplx-all-data-corpus'),
    )
    parser.add_argument(
        '--external-split-root',
        type=Path,
        default=Path('/home/huoju/leask/runs/m160a-pplx-source-splits'),
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=Path('/home/huoju/leask/runs/m160a-broad-neutral-manifest'),
    )
    parser.add_argument('--beir-repeat', type=int, default=1)
    parser.add_argument('--beir-query-repeat', type=int, default=None)
    parser.add_argument('--wikipedia-repeat', type=int, default=16)
    parser.add_argument('--arxiv-repeat', type=int, default=16)
    parser.add_argument('--pubmed-repeat', type=int, default=16)
    parser.add_argument('--external-beir-repeat', type=int, default=4)
    parser.add_argument('--wikipedia-query-repeat', type=int, default=None)
    parser.add_argument('--arxiv-query-repeat', type=int, default=None)
    parser.add_argument('--pubmed-query-repeat', type=int, default=None)
    parser.add_argument('--external-beir-query-repeat', type=int, default=None)
    parser.add_argument('--query-repeat', type=int, default=2)
    parser.add_argument('--min-neutral-docs', type=int, default=190_000)
    parser.add_argument('--min-neutral-queries', type=int, default=45_000)
    parser.add_argument(
        '--exclude-test-query-text',
        action='store_true',
        help=(
            'Write filtered BEIR query JSONL files that exclude query ids from '
            'qrels/test.tsv. Documents remain full-corpus representation data.'
        ),
    )
    parser.add_argument('--force-split', action='store_true')
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def source_from_row(row: dict[str, Any]) -> str:
    metadata = row.get('metadata') or {}
    for key in ('m52_source', 'source', 'source_dataset', 'dataset'):
        value = metadata.get(key)
        if value:
            return str(value)
    value = row.get('source') or row.get('source_family')
    return str(value or 'unknown')


def embedding_dim(path: Path) -> int:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            embedding = row.get('embedding')
            return len(embedding or [])
    return 0


def count_jsonl(path: Path) -> int:
    count = 0
    with path.open(encoding='utf-8') as handle:
        for _ in handle:
            count += 1
    return count


def read_qrel_query_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    query_ids: set[str] = set()
    with path.open(encoding='utf-8') as handle:
        for line_index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            if line_index == 0 and line.lower().startswith('query-id'):
                continue
            query_ids.add(line.split('\t', 1)[0])
    return query_ids


def filter_queries(
    *,
    input_path: Path,
    output_path: Path,
    excluded_query_ids: set[str],
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    dropped = 0
    dims: Counter[int] = Counter()
    with input_path.open(encoding='utf-8') as source:
        with output_path.open('w', encoding='utf-8') as target:
            for line in source:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row_id = str(row.get('id'))
                if row_id in excluded_query_ids:
                    dropped += 1
                    continue
                target.write(json.dumps(row, sort_keys=True) + '\n')
                kept += 1
                dims[len(row.get('embedding') or [])] += 1
    return {
        'dropped_test_queries': dropped,
        'embedding_dims': {str(key): value for key, value in sorted(dims.items())},
        'kept_queries': kept,
        'output_path': str(output_path),
    }


def split_external_kind(
    *,
    input_path: Path,
    output_root: Path,
    kind: str,
    force: bool,
) -> dict[str, Any]:
    summary_path = output_root / f'{kind}.summary.json'
    if summary_path.exists() and not force:
        summary = read_json(summary_path)
        if all(
            (output_root / f'{kind}.{source}.jsonl').is_file()
            for source in summary['counts']
        ):
            return summary

    output_root.mkdir(parents=True, exist_ok=True)
    handles: dict[str, Any] = {}
    counts: Counter[str] = Counter()
    dims: Counter[int] = Counter()
    try:
        with input_path.open(encoding='utf-8') as source_handle:
            for line in source_handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                source = source_from_row(row)
                if source not in handles:
                    path = output_root / f'{kind}.{source}.jsonl'
                    handles[source] = path.open('w', encoding='utf-8')
                handles[source].write(
                    json.dumps(row, sort_keys=True) + '\n',
                )
                counts[source] += 1
                dims[len(row.get('embedding') or [])] += 1
    finally:
        for handle in handles.values():
            handle.close()

    summary = {
        'counts': dict(sorted(counts.items())),
        'embedding_dims': {str(key): value for key, value in sorted(dims.items())},
        'input_path': str(input_path),
        'kind': kind,
        'output_root': str(output_root),
    }
    write_json(summary_path, summary)
    return summary


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f'missing {label}: {path}')


def beir_specs(args: argparse.Namespace) -> tuple[list[dict[str, Any]], int, int]:
    specs: list[dict[str, Any]] = []
    doc_total = 0
    query_total = 0
    for dataset in DATASETS:
        root = args.m150_beir_root / dataset
        require_file(root / '.materialized_done', f'{dataset} marker')
        docs_path = root / 'documents.jsonl'
        queries_path = root / 'queries.jsonl'
        summary_path = root / 'm150_prepare_summary.json'
        require_file(docs_path, f'{dataset} documents')
        require_file(queries_path, f'{dataset} queries')
        require_file(summary_path, f'{dataset} summary')
        summary = read_json(summary_path)
        docs = int(summary['documents'])
        queries = int(summary['queries'])
        doc_total += docs
        query_total += queries
        specs.append(
            {
                'dataset': dataset,
                'documents': docs,
                'documents_path': str(docs_path),
                'queries': queries,
                'queries_path': str(queries_path),
            },
        )
    return specs, doc_total, query_total


def repeat_for_source(
    args: argparse.Namespace,
    source: str,
    *,
    kind: str,
) -> int:
    if kind == 'queries':
        if source == 'wikipedia' and args.wikipedia_query_repeat is not None:
            return args.wikipedia_query_repeat
        if source == 'arxiv' and args.arxiv_query_repeat is not None:
            return args.arxiv_query_repeat
        if source == 'pubmed' and args.pubmed_query_repeat is not None:
            return args.pubmed_query_repeat
        if (
            source == 'beir15_non_heldout_corpus'
            and args.external_beir_query_repeat is not None
        ):
            return args.external_beir_query_repeat
    if source == 'wikipedia':
        return args.wikipedia_repeat
    if source == 'arxiv':
        return args.arxiv_repeat
    if source == 'pubmed':
        return args.pubmed_repeat
    if source == 'beir15_non_heldout_corpus':
        return args.external_beir_repeat
    return 1


def validate_external(
    *,
    args: argparse.Namespace,
    doc_summary: dict[str, Any],
    query_summary: dict[str, Any],
) -> None:
    doc_counts = doc_summary['counts']
    query_counts = query_summary['counts']
    for source in REQUIRED_NEUTRAL_SOURCES:
        docs = int(doc_counts.get(source, 0))
        queries = int(query_counts.get(source, 0))
        if docs < args.min_neutral_docs:
            raise ValueError(
                f'{source} has {docs} docs, below {args.min_neutral_docs}',
            )
        if queries < args.min_neutral_queries:
            raise ValueError(
                f'{source} has {queries} queries, below '
                f'{args.min_neutral_queries}',
            )
    for summary in (doc_summary, query_summary):
        dims = {int(key) for key in summary.get('embedding_dims', {})}
        if dims != {1024}:
            raise ValueError(f'expected 1024-dim PPLX embeddings, got {dims}')


def write_manifest(args: argparse.Namespace) -> dict[str, Any]:
    beir, beir_docs, beir_queries = beir_specs(args)
    doc_summary = split_external_kind(
        input_path=args.external_pplx_root / 'documents.jsonl',
        output_root=args.external_split_root,
        kind='documents',
        force=args.force_split,
    )
    query_summary = split_external_kind(
        input_path=args.external_pplx_root / 'queries.jsonl',
        output_root=args.external_split_root,
        kind='queries',
        force=args.force_split,
    )
    validate_external(args=args, doc_summary=doc_summary, query_summary=query_summary)

    args.output_root.mkdir(parents=True, exist_ok=True)
    documents_list = args.output_root / 'documents.files'
    queries_list = args.output_root / 'queries.files'
    doc_records = 0
    query_records = 0
    doc_specs: list[dict[str, Any]] = []
    query_specs: list[dict[str, Any]] = []

    with documents_list.open('w', encoding='utf-8') as docs_handle:
        for row in beir:
            path = row['documents_path']
            label = f'beir:{row["dataset"]}'
            repeat = args.beir_repeat
            docs_handle.write(f'{path}\t{label}\t{repeat}\t{row["documents"]}\n')
            rows = int(row['documents']) * repeat
            doc_records += rows
            doc_specs.append(
                {
                    'label': label,
                    'path': path,
                    'repeat': repeat,
                    'rows_after_repeat': rows,
                    'unique_rows': int(row['documents']),
                },
            )
        for source, count in sorted(doc_summary['counts'].items()):
            repeat = repeat_for_source(args, source, kind='documents')
            if repeat < 1:
                continue
            path = args.external_split_root / f'documents.{source}.jsonl'
            label = f'neutral:{source}'
            docs_handle.write(f'{path}\t{label}\t{repeat}\t{count}\n')
            rows = int(count) * repeat
            doc_records += rows
            doc_specs.append(
                {
                    'label': label,
                    'path': str(path),
                    'repeat': repeat,
                    'rows_after_repeat': rows,
                    'unique_rows': int(count),
                },
            )

    with queries_list.open('w', encoding='utf-8') as queries_handle:
        for row in beir:
            path = row['queries_path']
            queries = int(row['queries'])
            filter_report: dict[str, Any] | None = None
            if args.exclude_test_query_text:
                dataset = str(row['dataset'])
                excluded = read_qrel_query_ids(
                    args.beir_root / dataset / 'qrels' / 'test.tsv',
                )
                filtered_path = (
                    args.output_root
                    / 'beir_non_test_queries'
                    / f'{dataset}.queries.jsonl'
                )
                filter_report = filter_queries(
                    input_path=Path(path),
                    output_path=filtered_path,
                    excluded_query_ids=excluded,
                )
                path = str(filtered_path)
                queries = int(filter_report['kept_queries'])
            label = f'beir_query:{row["dataset"]}'
            repeat = (
                args.beir_repeat
                if args.beir_query_repeat is None
                else args.beir_query_repeat
            )
            queries_handle.write(f'{path}\t{label}\t{repeat}\t{queries}\n')
            rows = queries * repeat
            query_records += rows
            spec = {
                'label': label,
                'path': path,
                'repeat': repeat,
                'rows_after_repeat_before_query_repeat': rows,
                'unique_rows': queries,
            }
            if filter_report is not None:
                spec['test_query_filter'] = filter_report
            query_specs.append(spec)
        for source, count in sorted(query_summary['counts'].items()):
            repeat = repeat_for_source(args, source, kind='queries')
            if repeat < 1:
                continue
            path = args.external_split_root / f'queries.{source}.jsonl'
            label = f'neutral_query:{source}'
            queries_handle.write(f'{path}\t{label}\t{repeat}\t{count}\n')
            rows = int(count) * repeat
            query_records += rows
            query_specs.append(
                {
                    'label': label,
                    'path': str(path),
                    'repeat': repeat,
                    'rows_after_repeat_before_query_repeat': rows,
                    'unique_rows': int(count),
                },
            )

    expected_records = doc_records + query_records * args.query_repeat
    summary = {
        'beir_docs': beir_docs,
        'beir_queries': beir_queries,
        'documents_list': str(documents_list),
        'documents_specs': doc_specs,
        'external_doc_summary': doc_summary,
        'external_query_summary': query_summary,
        'expected_records_per_epoch': expected_records,
        'query_records_before_query_repeat': query_records,
        'query_repeat': args.query_repeat,
        'queries_list': str(queries_list),
        'queries_specs': query_specs,
        'repeated_document_records_per_epoch': doc_records,
    }
    write_json(args.output_root / 'manifest_summary.json', summary)
    return summary


def main() -> int:
    summary = write_manifest(parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
