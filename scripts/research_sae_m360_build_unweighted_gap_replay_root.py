#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable, Sequence


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_BASE_ROOT = (
    RUNS_ROOT / 'ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows'
)
DEFAULT_GAP_ROOT = RUNS_ROOT / 'ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows'
DEFAULT_OUTPUT_ROOT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m360-c6-plus-fiqa-gap-repeat12-v1-candidate-rows'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build an unweighted physical replay root by appending repeated '
            'M347 fiqa-gap rows to the original C6 train root.'
        ),
    )
    parser.add_argument('--base-root', type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--gap-category', default='fiqa_q96_gap')
    parser.add_argument('--gap-repeat-count', type=int, default=12)
    parser.add_argument('--gap-row-weight', type=float, default=1.0)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def read_records_for_ids(
    paths: Sequence[Path],
    wanted: set[str],
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    if not wanted:
        return output
    for path in paths:
        if not path.is_file():
            continue
        for row in iter_jsonl(path):
            row_id = str(row.get('id'))
            if row_id not in wanted or row_id in output:
                continue
            if not row.get('embedding'):
                continue
            output[row_id] = row
            if len(output) >= len(wanted):
                return output
    return output


def dataset_from_query_id(query_id: str) -> str:
    parts = str(query_id).split(':')
    if len(parts) >= 3 and parts[0] == 'beir15':
        return parts[1]
    return 'unknown'


def row_category(row: dict[str, Any]) -> str:
    return str(row.get('row_category') or 'unknown')


def row_weight(row: dict[str, Any]) -> float:
    try:
        return max(0.0, float(row.get('row_weight') or 1.0))
    except (TypeError, ValueError):
        return 1.0


def quality_qrels_from_rows(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    for row in rows:
        query_id = str(row['query_id'])
        docs = [str(doc_id) for doc_id in row.get('candidate_doc_ids') or []]
        labels = [float(value) for value in row.get('labels') or []]
        target = qrels.setdefault(query_id, {})
        for doc_id, label in zip(docs, labels):
            if label <= 0.0:
                continue
            current = target.get(doc_id)
            if current is None or label > current:
                target[doc_id] = label
    return {query_id: values for query_id, values in qrels.items() if values}


def main() -> int:
    args = parse_args()
    if args.gap_repeat_count < 1:
        raise ValueError('--gap-repeat-count must be >= 1')
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(
            f'output exists: {args.output_root}; pass --overwrite to replace',
        )
    args.output_root.mkdir(parents=True, exist_ok=True)

    base_rows = list(iter_jsonl(args.base_root / 'candidate_rows.jsonl'))
    source_gap_rows = [
        row
        for row in iter_jsonl(args.gap_root / 'candidate_rows.jsonl')
        if row_category(row) == str(args.gap_category)
    ]
    if not base_rows:
        raise RuntimeError(f'no base rows loaded from {args.base_root}')
    if not source_gap_rows:
        raise RuntimeError(
            f'no gap rows with category {args.gap_category} loaded from {args.gap_root}',
        )

    gap_rows: list[dict[str, Any]] = []
    for repeat_index in range(args.gap_repeat_count):
        for row in source_gap_rows:
            new_row = dict(row)
            old_id = str(new_row.get('id') or new_row.get('query_id') or len(gap_rows))
            new_row['id'] = f'm360-fiqa-gap-r{repeat_index + 1}:{old_id}'
            old_source = str(new_row.get('source_family') or args.gap_root.name)
            new_row['source_family'] = f'm360_unweighted_replay:{old_source}'
            new_row['row_weight'] = float(args.gap_row_weight)
            new_row['split'] = 'train'
            new_row['replay_repeat_index'] = repeat_index
            new_row['replay_repeat_count'] = int(args.gap_repeat_count)
            gap_rows.append(new_row)

    rows = base_rows + gap_rows
    wanted_queries = {str(row['query_id']) for row in rows}
    wanted_docs = {
        str(doc_id)
        for row in rows
        for doc_id in row.get('candidate_doc_ids') or []
    }
    query_records = read_records_for_ids(
        [
            args.base_root / 'queries.jsonl',
            args.gap_root / 'queries.jsonl',
        ],
        wanted_queries,
    )
    doc_records = read_records_for_ids(
        [
            args.base_root / 'documents.jsonl',
            args.gap_root / 'documents.jsonl',
        ],
        wanted_docs,
    )
    missing_queries = sorted(wanted_queries - set(query_records))
    missing_docs = sorted(wanted_docs - set(doc_records))
    if missing_queries or missing_docs:
        write_json(
            args.output_root / 'm360_missing_embeddings.json',
            {
                'missing_doc_count': len(missing_docs),
                'missing_doc_ids_sample': missing_docs[:100],
                'missing_query_count': len(missing_queries),
                'missing_query_ids_sample': missing_queries[:100],
            },
        )
        raise RuntimeError(
            f'missing embeddings: queries={len(missing_queries)} docs={len(missing_docs)}',
        )

    write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)
    write_jsonl(
        args.output_root / 'queries.jsonl',
        [query_records[query_id] for query_id in sorted(wanted_queries)],
    )
    write_jsonl(
        args.output_root / 'documents.jsonl',
        [doc_records[doc_id] for doc_id in sorted(wanted_docs)],
    )
    write_json(args.output_root / 'quality_qrels.json', quality_qrels_from_rows(rows))

    base_weight_sum = sum(row_weight(row) for row in base_rows)
    gap_weight_sum = sum(row_weight(row) for row in gap_rows)
    category_counts = Counter(row_category(row) for row in rows)
    dataset_counts = Counter(dataset_from_query_id(str(row['query_id'])) for row in rows)
    summary = {
        'base_root': str(args.base_root),
        'base_rows': len(base_rows),
        'base_weight_sum': base_weight_sum,
        'candidate_k_min': min(len(row.get('candidate_doc_ids') or []) for row in rows),
        'category_counts': dict(sorted(category_counts.items())),
        'dataset_counts': dict(sorted(dataset_counts.items())),
        'doc_count': len(wanted_docs),
        'gap_category': str(args.gap_category),
        'gap_repeat_count': int(args.gap_repeat_count),
        'gap_root': str(args.gap_root),
        'gap_row_share': len(gap_rows) / max(len(rows), 1),
        'gap_row_weight': float(args.gap_row_weight),
        'gap_rows': len(gap_rows),
        'gap_source_rows': len(source_gap_rows),
        'gap_weight_sum': gap_weight_sum,
        'output_root': str(args.output_root),
        'query_count': len(wanted_queries),
        'row_count': len(rows),
        'total_weight_sum': base_weight_sum + gap_weight_sum,
    }
    write_json(args.output_root / 'm360_unweighted_gap_replay_root_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
