#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare leakage-safe QA missing-family split roots from '
            'materialized BEIR PPLX data. Test qrels are never used as '
            'training labels; target datasets without official train/dev '
            'qrels can use document-derived synthetic queries only.'
        ),
    )
    parser.add_argument('--materialized-root', type=Path, required=True)
    parser.add_argument('--beir-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--train-frac', type=float, default=0.80)
    parser.add_argument('--dev-frac', type=float, default=0.20)
    parser.add_argument('--seed', type=int, default=42625)
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=512)
    parser.add_argument('--max-dev-queries-per-dataset', type=int, default=128)
    parser.add_argument('--include-official-train-dev', action='store_true')
    parser.add_argument(
        '--allow-partial',
        action='store_true',
        help='Allow materialized datasets without .materialized_done.',
    )
    return parser.parse_args()


@dataclass(frozen=True)
class Example:
    dataset: str
    query_id: str
    query: dict[str, Any]
    qrels: dict[str, float]
    source: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def symlink_force(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def read_qrels_tsv(
    path: Path,
    *,
    dataset: str,
) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    if not path.exists():
        return qrels
    with path.open(encoding='utf-8') as handle:
        header = handle.readline().rstrip('\n').split('\t')
        if header[:3] != ['query-id', 'corpus-id', 'score']:
            raise ValueError(f'invalid qrels header in {path}: {header}')
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            raw_query_id, raw_doc_id, raw_score = parts[:3]
            score = float(raw_score)
            if score <= 0.0:
                continue
            query_id = f'beir15:{dataset}:q:{raw_query_id}'
            doc_id = f'beir15:{dataset}:d:{raw_doc_id}'
            current = qrels.setdefault(query_id, {}).get(doc_id)
            if current is None or score > current:
                qrels[query_id][doc_id] = score
    return qrels


def load_materialized_queries(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row['id']): row for row in read_jsonl(path)}


def synthetic_examples(
    *,
    dataset: str,
    queries: dict[str, dict[str, Any]],
) -> list[Example]:
    rows: list[Example] = []
    for query_id, row in queries.items():
        metadata = row.get('metadata') or {}
        if metadata.get('m150_source') != 'beir15_synthetic_query':
            continue
        source_doc_id = str(metadata.get('source_doc_id') or '')
        if not source_doc_id:
            continue
        rows.append(
            Example(
                dataset=dataset,
                query_id=query_id,
                query=row,
                qrels={source_doc_id: 1.0},
                source='synthetic_source_doc',
            ),
        )
    return rows


def official_examples(
    *,
    dataset: str,
    beir_root: Path,
    queries: dict[str, dict[str, Any]],
    split: str,
) -> list[Example]:
    path = beir_root / dataset / 'qrels' / f'{split}.tsv'
    qrels = read_qrels_tsv(path, dataset=dataset)
    rows: list[Example] = []
    for query_id, values in sorted(qrels.items()):
        query = queries.get(query_id)
        if query is None:
            continue
        rows.append(
            Example(
                dataset=dataset,
                query_id=query_id,
                query=query,
                qrels=values,
                source=f'official_{split}_qrels',
            ),
        )
    return rows


def sample_examples(
    values: list[Example],
    *,
    limit: int,
    seed: int,
) -> list[Example]:
    if limit <= 0 or len(values) <= limit:
        return list(values)
    rng = random.Random(seed)
    indices = list(range(len(values)))
    rng.shuffle(indices)
    return [values[index] for index in sorted(indices[:limit])]


def split_synthetic(
    values: list[Example],
    *,
    train_frac: float,
    dev_frac: float,
    seed: int,
) -> dict[str, list[Example]]:
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f'--train-frac must be in (0,1), got {train_frac}')
    if not 0.0 <= dev_frac < 1.0:
        raise ValueError(f'--dev-frac must be in [0,1), got {dev_frac}')
    shuffled = sorted(values, key=lambda item: item.query_id)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    total = len(shuffled)
    train_n = int(total * train_frac)
    dev_n = int(total * dev_frac)
    if total and train_n <= 0:
        train_n = 1
    if total - train_n > 0 and dev_n <= 0:
        dev_n = 1
    if train_n + dev_n > total:
        dev_n = max(0, total - train_n)
    return {
        'train': shuffled[:train_n],
        'dev': shuffled[train_n: train_n + dev_n],
        'unused': shuffled[train_n + dev_n:],
    }


def merged_qrels(rows: Iterable[Example]) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for row in rows:
        output[row.query_id] = dict(sorted(row.qrels.items()))
    return dict(sorted(output.items()))


def qrel_doc_ids(rows: Iterable[Example]) -> set[str]:
    return {
        str(doc_id)
        for row in rows
        for doc_id in row.qrels
    }


def write_split_root(
    *,
    split_root: Path,
    documents_path: Path,
    rows: list[Example],
    split: str,
    dataset: str,
    source_counts: dict[str, int],
    test_query_overlap_count: int,
) -> dict[str, Any]:
    split_root.mkdir(parents=True, exist_ok=True)
    symlink_force(documents_path, split_root / 'documents.jsonl')
    query_count = write_jsonl(split_root / 'queries.jsonl', (row.query for row in rows))
    qrels = merged_qrels(rows)
    write_json(split_root / 'quality_qrels.json', qrels)
    manifest = {
        'dataset': dataset,
        'documents_path': str(documents_path),
        'generated_at': utc_now(),
        'qrel_pairs': sum(len(values) for values in qrels.values()),
        'qrel_positive_doc_ids': len(qrel_doc_ids(rows)),
        'queries': query_count,
        'source_counts': source_counts,
        'split': split,
        'split_root': str(split_root),
        'test_qrels_used_for_training': False,
        'test_query_overlap_count': test_query_overlap_count,
    }
    write_json(split_root / 'split_manifest.json', manifest)
    (split_root / 'TRAINING_DATA_DO_NOT_DELETE.md').write_text(
        '\n'.join(
            [
                '# QA Leakage-Safe Missing-Family Split',
                '',
                f'Dataset: {dataset}',
                f'Split: {split}',
                f'Root: {split_root}',
                '',
                'This split is generated training/evaluation data for QA',
                'leakage-safe missing-family smoke experiments. BEIR test',
                'qrels are not used as training labels in this root.',
                '',
                'Do not delete while dependent runs, reports, and manifests',
                'are active.',
                '',
            ],
        ),
        encoding='utf-8',
    )
    return manifest


def dataset_qrel_splits(beir_root: Path, dataset: str) -> list[str]:
    qrels_dir = beir_root / dataset / 'qrels'
    if not qrels_dir.exists():
        return []
    return sorted(path.stem for path in qrels_dir.glob('*.tsv'))


def prefixed_test_query_ids(beir_root: Path, dataset: str) -> set[str]:
    qrels = read_qrels_tsv(beir_root / dataset / 'qrels' / 'test.tsv', dataset=dataset)
    return set(qrels)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / 'TRAINING_DATA_DO_NOT_DELETE.md').write_text(
        '# QA Leakage-Safe Missing-Family Data\n\n'
        'This directory contains generated split roots for QA no-harm '
        'experiments. BEIR test qrels are reserved for evaluation only and '
        'are not used as training labels here.\n',
        encoding='utf-8',
    )

    manifests: dict[str, Any] = {}
    overlap_report: dict[str, Any] = {}
    all_train_queries: set[str] = set()
    all_dev_queries: set[str] = set()

    for dataset in args.datasets:
        materialized = args.materialized_root / dataset
        documents_path = materialized / 'documents.jsonl'
        queries_path = materialized / 'queries.jsonl'
        done_path = materialized / '.materialized_done'
        for path in (documents_path, queries_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f'{dataset}: missing materialized file {path}')
        if not args.allow_partial and not done_path.exists():
            raise FileNotFoundError(f'{dataset}: missing completion marker {done_path}')

        queries = load_materialized_queries(queries_path)
        synthetic = synthetic_examples(dataset=dataset, queries=queries)
        synthetic_split = split_synthetic(
            synthetic,
            train_frac=float(args.train_frac),
            dev_frac=float(args.dev_frac),
            seed=int(args.seed) + sum(ord(ch) for ch in dataset),
        )
        train_rows = list(synthetic_split['train'])
        dev_rows = list(synthetic_split['dev'])

        if args.include_official_train_dev:
            train_rows.extend(
                official_examples(
                    dataset=dataset,
                    beir_root=args.beir_root,
                    queries=queries,
                    split='train',
                ),
            )
            dev_rows.extend(
                official_examples(
                    dataset=dataset,
                    beir_root=args.beir_root,
                    queries=queries,
                    split='dev',
                ),
            )

        train_rows = sample_examples(
            train_rows,
            limit=int(args.max_train_queries_per_dataset),
            seed=int(args.seed) + 101 + sum(ord(ch) for ch in dataset),
        )
        dev_rows = sample_examples(
            dev_rows,
            limit=int(args.max_dev_queries_per_dataset),
            seed=int(args.seed) + 202 + sum(ord(ch) for ch in dataset),
        )
        if not train_rows:
            raise ValueError(f'{dataset}: no leakage-safe train rows')
        if not dev_rows:
            raise ValueError(f'{dataset}: no leakage-safe dev rows')

        test_query_ids = prefixed_test_query_ids(args.beir_root, dataset)
        split_roots: dict[str, Any] = {}
        for split, rows in (('train', train_rows), ('dev', dev_rows)):
            source_counts = dict(
                sorted(Counter(row.source for row in rows).items()),
            )
            test_overlap = len({row.query_id for row in rows} & test_query_ids)
            split_root = args.output_root / 'splits' / dataset / split
            split_roots[split] = write_split_root(
                split_root=split_root,
                documents_path=documents_path,
                rows=rows,
                split=split,
                dataset=dataset,
                source_counts=source_counts,
                test_query_overlap_count=test_overlap,
            )
            if split == 'train':
                all_train_queries.update(row.query_id for row in rows)
            else:
                all_dev_queries.update(row.query_id for row in rows)

        manifests[dataset] = {
            'dataset': dataset,
            'materialized_root': str(materialized),
            'materialized_done': done_path.exists(),
            'qrel_splits_available': dataset_qrel_splits(args.beir_root, dataset),
            'safe_query_rows_materialized': len(queries),
            'synthetic_queries_available': len(synthetic),
            'synthetic_unused_queries': len(synthetic_split['unused']),
            'splits': split_roots,
            'test_qrels_used_for_training': False,
        }
        overlap_report[dataset] = {
            'dev_train_query_overlap_count': len(
                {row.query_id for row in train_rows}
                & {row.query_id for row in dev_rows},
            ),
            'train_test_query_overlap_count': len(
                {row.query_id for row in train_rows} & test_query_ids,
            ),
            'dev_test_query_overlap_count': len(
                {row.query_id for row in dev_rows} & test_query_ids,
            ),
        }

    summary = {
        'beir_root': str(args.beir_root),
        'datasets': list(args.datasets),
        'generated_at': utc_now(),
        'include_official_train_dev': bool(args.include_official_train_dev),
        'materialized_root': str(args.materialized_root),
        'max_dev_queries_per_dataset': int(args.max_dev_queries_per_dataset),
        'max_train_queries_per_dataset': int(args.max_train_queries_per_dataset),
        'output_root': str(args.output_root),
        'seed': int(args.seed),
        'train_dev_query_overlap_count': len(all_train_queries & all_dev_queries),
        'test_qrels_used_for_training': False,
        'datasets_detail': manifests,
        'overlap_report': overlap_report,
    }
    write_json(args.output_root / 'leakage_safe_split_summary.json', summary)
    write_json(args.output_root / 'leakage_audit.json', overlap_report)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
