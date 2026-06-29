#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Iterable, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build QA source-doc candidate rows from leakage-safe synthetic '
            'query/source-doc qrels. Negatives are sampled from source-doc '
            'positives in the same dataset, so the builder avoids full-corpus '
            'ranking while preserving a dataset-local supervised contrast.'
        ),
    )
    parser.add_argument('--split-root', type=Path, required=True)
    parser.add_argument(
        '--negative-root',
        action='append',
        type=Path,
        required=True,
        help='Root(s) whose quality_qrels positives form the negative pool.',
    )
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42625)
    parser.add_argument(
        '--source-family',
        default='',
        help='Override source_family; default is qa_medium_source_doc:<dataset>:<split>.',
    )
    parser.add_argument(
        '--row-category',
        default='synthetic_source_doc_infamily_negatives',
    )
    parser.add_argument(
        '--fallback-document-negatives',
        action='store_true',
        help=(
            'If same-family source-doc positives cannot fill candidate-k, '
            'augment the negative pool with document ids from split-root '
            'documents.jsonl. This preserves fixed-size rows for tiny '
            'datasets without using test qrels.'
        ),
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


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


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    raw = read_json(path)
    output: dict[str, dict[str, float]] = {}
    for query_id, values in raw.items():
        positives = {
            str(doc_id): float(score)
            for doc_id, score in values.items()
            if float(score) > 0.0
        }
        if positives:
            output[str(query_id)] = dict(sorted(positives.items()))
    return dict(sorted(output.items()))


def positive_doc_ids(qrels: dict[str, dict[str, float]]) -> set[str]:
    return {
        str(doc_id)
        for values in qrels.values()
        for doc_id, score in values.items()
        if float(score) > 0.0
    }


def sample_query_ids(
    query_ids: Sequence[str],
    *,
    limit: int,
    seed: int,
) -> list[str]:
    values = list(query_ids)
    if limit <= 0 or len(values) <= limit:
        return values
    rng = random.Random(seed)
    rng.shuffle(values)
    return sorted(values[:limit])


def compact_jsonl_by_id(
    *,
    source_path: Path,
    output_path: Path,
    wanted_ids: set[str],
) -> tuple[int, int]:
    remaining = set(wanted_ids)
    scanned = 0
    written = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as output:
        for row in read_jsonl(source_path):
            scanned += 1
            row_id = str(row['id'])
            if row_id not in remaining:
                continue
            output.write(json.dumps(row, sort_keys=True) + '\n')
            remaining.remove(row_id)
            written += 1
            if not remaining:
                break
    if remaining:
        sample = ', '.join(sorted(remaining)[:5])
        raise ValueError(
            f'missing {len(remaining)} ids in {source_path}; sample={sample}',
        )
    return written, scanned


def build_rows(
    *,
    qrels: dict[str, dict[str, float]],
    query_ids: Sequence[str],
    negative_pool: Sequence[str],
    candidate_k: int,
    dataset: str,
    split: str,
    source_family: str,
    row_category: str,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    skipped = Counter()
    candidate_counts = Counter()

    for row_index, query_id in enumerate(query_ids):
        positives = sorted(qrels.get(query_id, {}))
        if not positives:
            skipped['no_positive'] += 1
            continue
        retained_positives = positives[:candidate_k]
        positive_set = set(retained_positives)
        negatives = [doc_id for doc_id in negative_pool if doc_id not in positive_set]
        needed = candidate_k - len(retained_positives)
        if needed <= 0:
            candidates = list(retained_positives[:candidate_k])
        elif len(negatives) < needed:
            skipped['short_negative_pool'] += 1
            continue
        else:
            sampled = rng.sample(negatives, needed)
            candidates = retained_positives + sampled
        rng.shuffle(candidates)
        labels = [1.0 if doc_id in positive_set else 0.0 for doc_id in candidates]
        if not any(labels):
            skipped['no_positive_after_shuffle'] += 1
            continue
        candidate_counts[len(candidates)] += 1
        rows.append(
            {
                'bm25_scores': [0.0] * len(candidates),
                'candidate_doc_ids': candidates,
                'dense_scores': [0.0] * len(candidates),
                'id': f'qa-medium-source-doc:{split}:{dataset}:{row_index:08d}',
                'labels': labels,
                'query_id': query_id,
                'row_category': row_category,
                'row_weight': 1.0,
                'source_family': source_family,
                'split': split,
            },
        )

    stats = {
        'candidate_counts': dict(sorted(candidate_counts.items())),
        'skipped': dict(sorted(skipped.items())),
    }
    return rows, stats


def write_marker(path: Path, *, dataset: str, split: str, output_root: Path) -> None:
    path.write_text(
        '\n'.join(
            [
                '# QA Medium Source-Doc Candidate Root',
                '',
                f'Dataset: {dataset}',
                f'Split: {split}',
                f'Root: {output_root}',
                '',
                'This is generated training/evaluation data for II-42 QA',
                'medium mixed from-zero experiments. It contains synthetic',
                'query/source-doc labels and sampled same-family negatives.',
                '',
                'Do not delete while dependent training runs, reports, or',
                'manifests are active.',
                '',
            ],
        ),
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    if args.candidate_k <= 1:
        raise ValueError('--candidate-k must be > 1')

    split_qrels = load_qrels(args.split_root / 'quality_qrels.json')
    selected_query_ids = sample_query_ids(
        sorted(split_qrels),
        limit=int(args.max_rows),
        seed=int(args.seed) + 13,
    )
    selected_qrels = {
        query_id: split_qrels[query_id]
        for query_id in selected_query_ids
    }

    negative_ids: set[str] = set()
    negative_roots = list(args.negative_root)
    for root in negative_roots:
        negative_ids.update(positive_doc_ids(load_qrels(root / 'quality_qrels.json')))
    fallback_document_negative_docs = 0
    if args.fallback_document_negatives and len(negative_ids) < int(args.candidate_k):
        before = len(negative_ids)
        for doc in read_jsonl(args.split_root / 'documents.jsonl'):
            negative_ids.add(str(doc['id']))
        fallback_document_negative_docs = len(negative_ids) - before
    negative_pool = sorted(negative_ids)
    source_family = (
        str(args.source_family)
        if args.source_family
        else f'qa_medium_source_doc:{args.dataset}:{args.split}'
    )

    rows, row_stats = build_rows(
        qrels=selected_qrels,
        query_ids=selected_query_ids,
        negative_pool=negative_pool,
        candidate_k=int(args.candidate_k),
        dataset=str(args.dataset),
        split=str(args.split),
        source_family=source_family,
        row_category=str(args.row_category),
        seed=int(args.seed) + 29,
    )
    if not rows:
        raise ValueError(
            f'{args.dataset}/{args.split}: no candidate rows built; stats={row_stats}',
        )

    used_query_ids = {str(row['query_id']) for row in rows}
    used_doc_ids = {
        str(doc_id)
        for row in rows
        for doc_id in row.get('candidate_doc_ids', ())
    }
    filtered_qrels = {
        query_id: {
            doc_id: score
            for doc_id, score in values.items()
            if doc_id in used_doc_ids
        }
        for query_id, values in selected_qrels.items()
        if query_id in used_query_ids
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)
    query_count, query_scanned = compact_jsonl_by_id(
        source_path=args.split_root / 'queries.jsonl',
        output_path=args.output_root / 'queries.jsonl',
        wanted_ids=used_query_ids,
    )
    doc_count, doc_scanned = compact_jsonl_by_id(
        source_path=args.split_root / 'documents.jsonl',
        output_path=args.output_root / 'documents.jsonl',
        wanted_ids=used_doc_ids,
    )
    write_json(args.output_root / 'quality_qrels.json', filtered_qrels)
    write_marker(
        args.output_root / 'TRAINING_DATA_DO_NOT_DELETE.md',
        dataset=str(args.dataset),
        split=str(args.split),
        output_root=args.output_root,
    )

    summary = {
        'candidate_k': int(args.candidate_k),
        'dataset': str(args.dataset),
        'doc_embeddings': doc_count,
        'doc_source_rows_scanned': doc_scanned,
        'fallback_document_negative_docs': fallback_document_negative_docs,
        'fallback_document_negatives': bool(args.fallback_document_negatives),
        'generated_at': utc_now(),
        'negative_pool_docs': len(negative_pool),
        'negative_roots': [str(root) for root in negative_roots],
        'output_root': str(args.output_root),
        'qrel_pairs': sum(len(values) for values in filtered_qrels.values()),
        'queries': query_count,
        'query_source_rows_scanned': query_scanned,
        'raw_split_queries': len(split_qrels),
        'row_category': str(args.row_category),
        'rows': len(rows),
        'seed': int(args.seed),
        'selected_queries': len(selected_query_ids),
        'source_family': source_family,
        'split': str(args.split),
        **row_stats,
    }
    write_json(args.output_root / 'source_doc_candidate_rows_summary.json', summary)
    write_json(args.output_root / 'm130_candidate_rows_summary.json', summary)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
