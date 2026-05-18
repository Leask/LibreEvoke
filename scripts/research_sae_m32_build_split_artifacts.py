#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from research_sae_common import ensure_dir, write_json, write_jsonl
from research_sae_m29_query_ranking_train import DEFAULT_DATASETS
from research_sae_text_atom_train import DEFAULT_DATA_ROOT


DEFAULT_OFFICIAL_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_dataset_cache' / 'beir_official'
)
DEFAULT_OUTPUT_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_m32_splits'
)
TRAIN_SPLITS = ('train', 'dev')
TEST_SPLITS = ('test',)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build clean M32 train/eval split artifacts from BEIR.',
    )
    parser.add_argument('--official-root', type=Path, default=DEFAULT_OFFICIAL_ROOT)
    parser.add_argument('--current-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--max-docs', type=int, default=20_000)
    parser.add_argument('--max-train-queries', type=int, default=300)
    parser.add_argument('--max-test-queries', type=int, default=300)
    parser.add_argument('--seed', type=int, default=53)
    parser.add_argument(
        '--skip-test-artifacts',
        action='store_true',
        help='Only build train split artifacts and regression-current metadata.',
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_qrels(path: Path) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    if not path.exists():
        return qrels
    with path.open('r', encoding='utf-8') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        for row in reader:
            query_id = str(row.get('query-id') or row.get('query_id'))
            doc_id = str(row.get('corpus-id') or row.get('corpus_id'))
            score = float(row.get('score') or 0.0)
            if score <= 0.0:
                continue
            current = qrels.setdefault(query_id, {}).get(doc_id)
            if current is None or score > current:
                qrels[query_id][doc_id] = score
    return qrels


def merge_qrels(
    split_qrels: dict[str, dict[str, dict[str, float]]],
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    merged: dict[str, dict[str, float]] = {}
    split_by_query: dict[str, str] = {}
    for split, qrels in split_qrels.items():
        for query_id, docs in qrels.items():
            split_by_query.setdefault(query_id, split)
            target = merged.setdefault(query_id, {})
            for doc_id, score in docs.items():
                current = target.get(doc_id)
                if current is None or score > current:
                    target[doc_id] = score
    return merged, split_by_query


def combine_doc(row: dict[str, Any]) -> str:
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or '').strip()
    if title and text:
        return f'{title}\n{text}'
    return title or text


def load_query_rows(path: Path, query_ids: set[str]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not query_ids:
        return rows
    for row in iter_jsonl(path):
        query_id = str(row.get('_id'))
        if query_id in query_ids:
            rows[query_id] = row
    return rows


def sample_query_ids(
    qrels: dict[str, dict[str, float]],
    *,
    exclude_ids: set[str],
    limit: int,
    seed: int,
) -> list[str]:
    candidates = sorted(
        query_id
        for query_id, docs in qrels.items()
        if query_id not in exclude_ids and docs
    )
    if limit <= 0 or len(candidates) <= limit:
        return candidates
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return sorted(candidates[:limit])


def select_docs_streaming(
    *,
    corpus_path: Path,
    required_ids: set[str],
    limit: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    optional_limit = max(0, limit - len(required_ids))
    required_rows: dict[str, dict[str, Any]] = {}
    optional_rows: list[dict[str, Any]] = []
    optional_seen = 0
    rng = random.Random(seed)
    for row in iter_jsonl(corpus_path):
        doc_id = str(row.get('_id'))
        if doc_id in required_ids:
            required_rows[doc_id] = row
            continue
        if optional_limit <= 0:
            continue
        optional_seen += 1
        if len(optional_rows) < optional_limit:
            optional_rows.append(row)
            continue
        replacement = rng.randrange(optional_seen)
        if replacement < optional_limit:
            optional_rows[replacement] = row
    selected = list(required_rows.values()) + optional_rows
    selected.sort(key=lambda row: str(row.get('_id')))
    missing_required = sorted(required_ids - set(required_rows))
    return selected, {
        'required_docs': len(required_ids),
        'required_found': len(required_rows),
        'required_missing': len(missing_required),
        'required_missing_sample': missing_required[:20],
        'optional_seen': optional_seen,
        'optional_selected': len(optional_rows),
        'selected_docs': len(selected),
    }


def write_artifact(
    *,
    dataset: str,
    source_root: Path,
    output_dir: Path,
    query_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
    split_by_query: dict[str, str],
    max_docs: int,
    seed: int,
    artifact_kind: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = source_root / dataset / 'corpus.jsonl'
    queries_path = source_root / dataset / 'queries.jsonl'
    if not corpus_path.exists():
        raise FileNotFoundError(f'Missing corpus: {corpus_path}')
    if not queries_path.exists():
        raise FileNotFoundError(f'Missing queries: {queries_path}')

    selected_qrels = {
        query_id: qrels[query_id]
        for query_id in query_ids
        if query_id in qrels
    }
    required_doc_ids = {
        doc_id
        for docs in selected_qrels.values()
        for doc_id in docs
    }
    docs, doc_stats = select_docs_streaming(
        corpus_path=corpus_path,
        required_ids=required_doc_ids,
        limit=max_docs,
        seed=seed,
    )
    selected_doc_ids = {str(row.get('_id')) for row in docs}
    filtered_qrels: dict[str, dict[str, float]] = {}
    kept_query_ids: list[str] = []
    for query_id in query_ids:
        filtered = {
            doc_id: score
            for doc_id, score in selected_qrels.get(query_id, {}).items()
            if doc_id in selected_doc_ids
        }
        if not filtered:
            continue
        filtered_qrels[query_id] = filtered
        kept_query_ids.append(query_id)
    query_rows_by_id = load_query_rows(queries_path, set(kept_query_ids))
    missing_queries = sorted(set(kept_query_ids) - set(query_rows_by_id))
    query_records = []
    for query_id in kept_query_ids:
        row = query_rows_by_id.get(query_id)
        if row is None:
            continue
        query_records.append(
            {
                'id': query_id,
                'text': str(row.get('text') or ''),
                'embedding': [],
                'relevant_ids': sorted(filtered_qrels[query_id]),
                'metadata': {
                    'dataset': dataset,
                    'artifact_kind': artifact_kind,
                    'source_split': split_by_query.get(query_id),
                },
            }
        )
    doc_records = [
        {
            'id': str(row.get('_id')),
            'text': combine_doc(row),
            'embedding': [],
            'relevant_ids': [],
            'metadata': {
                'dataset': dataset,
                'artifact_kind': artifact_kind,
            },
        }
        for row in docs
    ]
    ensure_dir(output_dir)
    write_jsonl(output_dir / 'documents.jsonl', doc_records)
    write_jsonl(output_dir / 'queries.jsonl', query_records)
    write_json(output_dir / 'quality_qrels.json', filtered_qrels)
    write_jsonl(
        output_dir / 'qrels.jsonl',
        (
            {
                'query_id': query_id,
                'relevant_ids': sorted(filtered_qrels[query_id]),
            }
            for query_id in sorted(filtered_qrels)
        ),
    )
    manifest = {
        'dataset': dataset,
        'artifact_kind': artifact_kind,
        'source_root': str(source_root),
        'output_dir': str(output_dir),
        'max_docs': max_docs,
        'seed': seed,
        'documents': len(doc_records),
        'queries_requested': len(query_ids),
        'queries': len(query_records),
        'qrel_pairs': sum(len(docs) for docs in filtered_qrels.values()),
        'query_missing': len(missing_queries),
        'query_missing_sample': missing_queries[:20],
        'doc_selection': doc_stats,
        'elapsed_seconds': time.perf_counter() - started,
        'paths': {
            'documents': str(output_dir / 'documents.jsonl'),
            'queries': str(output_dir / 'queries.jsonl'),
            'quality_qrels': str(output_dir / 'quality_qrels.json'),
            'qrels': str(output_dir / 'qrels.jsonl'),
        },
    }
    write_json(output_dir / 'manifest.json', manifest)
    return manifest


def current_regression_summary(current_root: Path, dataset: str) -> dict[str, Any]:
    dataset_dir = current_root / dataset
    docs_path = dataset_dir / 'documents.jsonl'
    queries_path = dataset_dir / 'queries.jsonl'
    qrels_path = dataset_dir / 'quality_qrels.json'
    qrels = json.loads(qrels_path.read_text(encoding='utf-8'))
    return {
        'dataset': dataset,
        'source_dir': str(dataset_dir),
        'documents': sum(1 for _ in docs_path.open('r', encoding='utf-8')),
        'queries': sum(1 for _ in queries_path.open('r', encoding='utf-8')),
        'qrel_pairs': sum(len(row) for row in qrels.values()),
        'query_ids': sorted(qrels),
    }


def build_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_seed = args.seed + sum(ord(ch) for ch in dataset)
    official_dir = args.official_root / dataset
    qrels_by_split = {
        split: read_qrels(official_dir / 'qrels' / f'{split}.tsv')
        for split in (*TRAIN_SPLITS, *TEST_SPLITS)
    }
    train_qrels, train_split_by_query = merge_qrels(
        {split: qrels_by_split[split] for split in TRAIN_SPLITS}
    )
    test_qrels, test_split_by_query = merge_qrels(
        {split: qrels_by_split[split] for split in TEST_SPLITS}
    )
    current = current_regression_summary(args.current_root, dataset)
    excluded_train_ids = set(current['query_ids']) | set(test_qrels)
    train_ids = sample_query_ids(
        train_qrels,
        exclude_ids=excluded_train_ids,
        limit=args.max_train_queries,
        seed=dataset_seed,
    )
    test_ids = sample_query_ids(
        test_qrels,
        exclude_ids=set(),
        limit=args.max_test_queries,
        seed=dataset_seed + 17,
    )
    result: dict[str, Any] = {
        'dataset': dataset,
        'official_dir': str(official_dir),
        'available_qrel_queries': {
            split: len(qrels_by_split[split])
            for split in qrels_by_split
        },
        'current_regression': {
            key: value
            for key, value in current.items()
            if key != 'query_ids'
        },
        'train_query_candidates': len(train_qrels),
        'train_query_excluded': len(excluded_train_ids & set(train_qrels)),
        'train_query_selected': len(train_ids),
        'test_query_selected': len(test_ids),
        'train_leakage_with_current_or_test': bool(set(train_ids) & excluded_train_ids),
    }
    if train_ids:
        print(f'[{dataset}] build train queries={len(train_ids)}', flush=True)
        result['train'] = write_artifact(
            dataset=dataset,
            source_root=args.official_root,
            output_dir=args.output_root / 'm32-train-20k-q300' / dataset,
            query_ids=train_ids,
            qrels=train_qrels,
            split_by_query=train_split_by_query,
            max_docs=args.max_docs,
            seed=dataset_seed,
            artifact_kind='m32-train',
        )
    else:
        result['train'] = None
    if not args.skip_test_artifacts and test_ids:
        print(f'[{dataset}] build official test queries={len(test_ids)}', flush=True)
        result['official_test'] = write_artifact(
            dataset=dataset,
            source_root=args.official_root,
            output_dir=args.output_root / 'm32-test-official' / dataset,
            query_ids=test_ids,
            qrels=test_qrels,
            split_by_query=test_split_by_query,
            max_docs=args.max_docs,
            seed=dataset_seed + 1,
            artifact_kind='m32-official-test',
        )
    else:
        result['official_test'] = None
    return result


def totals(rows: dict[str, dict[str, Any]], key: str) -> dict[str, int]:
    output = {'datasets': 0, 'documents': 0, 'queries': 0, 'qrel_pairs': 0}
    for row in rows.values():
        item = row.get(key)
        if not item:
            continue
        output['datasets'] += 1
        output['documents'] += int(item.get('documents') or 0)
        output['queries'] += int(item.get('queries') or 0)
        output['qrel_pairs'] += int(item.get('qrel_pairs') or 0)
    return output


def render_summary(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M32 Split Artifact Build',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `output_root`: `{payload['output_root']}`",
        f"- `max_docs`: `{payload['config']['max_docs']}`",
        f"- `max_train_queries`: `{payload['config']['max_train_queries']}`",
        f"- `max_test_queries`: `{payload['config']['max_test_queries']}`",
        '',
        '## Totals',
        '',
        '| Artifact | Datasets | Docs | Queries | Qrel pairs |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['totals'].items():
        lines.append(
            f'| `{name}` | {row["datasets"]} | {row["documents"]} | '
            f'{row["queries"]} | {row["qrel_pairs"]} |'
        )
    lines.extend(
        [
            '',
            '## Dataset Summary',
            '',
            '| Dataset | Train selected | Train docs | Test selected | Test docs | Leakage |',
            '| --- | ---: | ---: | ---: | ---: | --- |',
        ]
    )
    for dataset, row in payload['datasets'].items():
        train = row.get('train') or {}
        test = row.get('official_test') or {}
        lines.append(
            f'| `{dataset}` | {row["train_query_selected"]} | '
            f'{train.get("documents", 0)} | {row["test_query_selected"]} | '
            f'{test.get("documents", 0)} | '
            f'`{row["train_leakage_with_current_or_test"]}` |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_root)
    started = time.perf_counter()
    results = {
        dataset: build_dataset(dataset, args)
        for dataset in args.datasets
    }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'official_root': str(args.official_root),
        'current_root': str(args.current_root),
        'output_root': str(args.output_root),
        'config': {
            'datasets': args.datasets,
            'max_docs': args.max_docs,
            'max_train_queries': args.max_train_queries,
            'max_test_queries': args.max_test_queries,
            'seed': args.seed,
            'skip_test_artifacts': args.skip_test_artifacts,
        },
        'datasets': results,
        'totals': {
            'train': totals(results, 'train'),
            'official_test': totals(results, 'official_test'),
        },
        'elapsed_seconds': time.perf_counter() - started,
    }
    write_json(args.output_root / 'm32_split_manifest.json', payload)
    render_summary(payload, args.output_root / 'summary.md')
    print(f'wrote M32 split artifacts -> {args.output_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
