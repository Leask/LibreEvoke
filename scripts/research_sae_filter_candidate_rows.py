#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Filter an existing BM25+SAE candidate-row root into a clean '
            'training or validation surface.'
        ),
    )
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--include-split', action='append', default=[])
    parser.add_argument('--exclude-source-family', action='append', default=[])
    parser.add_argument('--min-candidates', type=int, default=1)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument(
        '--copy-corpus',
        action='store_true',
        help=(
            'Copy only referenced documents and queries. The default symlinks '
            'the source corpus files so large embedding corpora are not '
            'duplicated.'
        ),
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def symlink_or_replace(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def positive_qrels(row: dict[str, Any]) -> dict[str, float]:
    output: dict[str, float] = {}
    docs = [str(value) for value in row.get('candidate_doc_ids') or []]
    labels = [float(value) for value in row.get('labels') or []]
    for doc_id, label in zip(docs, labels):
        if label <= 0.0:
            continue
        output[doc_id] = max(output.get(doc_id, 0.0), label)
    return output


def row_allowed(
    row: dict[str, Any],
    *,
    include_splits: set[str],
    excluded_families: set[str],
    min_candidates: int,
) -> bool:
    if include_splits and str(row.get('split') or '') not in include_splits:
        return False
    if str(row.get('source_family') or '') in excluded_families:
        return False
    if len(row.get('candidate_doc_ids') or []) < min_candidates:
        return False
    return bool(positive_qrels(row))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def write_filtered_jsonl(
    *,
    source_path: Path,
    output_path: Path,
    wanted_ids: set[str],
) -> int:
    written = 0
    with output_path.open('w', encoding='utf-8') as output:
        for row in read_jsonl(source_path):
            if str(row['id']) not in wanted_ids:
                continue
            output.write(json.dumps(row, sort_keys=True) + '\n')
            written += 1
    if written != len(wanted_ids):
        raise ValueError(
            f'{source_path.name} missing {len(wanted_ids) - written} ids',
        )
    return written


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    include_splits = {str(value) for value in args.include_split}
    excluded_families = {str(value) for value in args.exclude_source_family}

    rows: list[dict[str, Any]] = []
    qrels: dict[str, dict[str, float]] = {}
    doc_ids: set[str] = set()
    query_ids: set[str] = set()
    source_families: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    dropped = {
        'filtered': 0,
        'max_rows': 0,
    }

    for row in read_jsonl(args.source_root / 'candidate_rows.jsonl'):
        if not row_allowed(
            row,
            include_splits=include_splits,
            excluded_families=excluded_families,
            min_candidates=args.min_candidates,
        ):
            dropped['filtered'] += 1
            continue
        if args.max_rows > 0 and len(rows) >= args.max_rows:
            dropped['max_rows'] += 1
            continue

        rows.append(row)
        query_id = str(row['query_id'])
        query_ids.add(query_id)
        docs = [str(value) for value in row.get('candidate_doc_ids') or []]
        doc_ids.update(docs)
        qrels[query_id] = positive_qrels(row)
        family = str(row.get('source_family') or 'unknown')
        split = str(row.get('split') or 'unknown')
        source_families[family] = source_families.get(family, 0) + 1
        split_counts[split] = split_counts.get(split, 0) + 1

    if not rows:
        raise ValueError('no candidate rows survived filtering')

    row_count = write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)
    if args.copy_corpus:
        documents = write_filtered_jsonl(
            source_path=args.source_root / 'documents.jsonl',
            output_path=args.output_root / 'documents.jsonl',
            wanted_ids=doc_ids,
        )
        queries = write_filtered_jsonl(
            source_path=args.source_root / 'queries.jsonl',
            output_path=args.output_root / 'queries.jsonl',
            wanted_ids=query_ids,
        )
        corpus_mode = 'copy_filtered'
    else:
        symlink_or_replace(
            args.source_root / 'documents.jsonl',
            args.output_root / 'documents.jsonl',
        )
        symlink_or_replace(
            args.source_root / 'queries.jsonl',
            args.output_root / 'queries.jsonl',
        )
        documents = 0
        queries = 0
        corpus_mode = 'symlink_source'

    (args.output_root / 'quality_qrels.json').write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    summary = {
        'candidate_rows': row_count,
        'corpus_mode': corpus_mode,
        'documents': documents,
        'dropped': dropped,
        'excluded_source_families': sorted(excluded_families),
        'include_splits': sorted(include_splits),
        'min_candidates': int(args.min_candidates),
        'output_root': str(args.output_root),
        'qrel_pairs': sum(len(values) for values in qrels.values()),
        'qrel_queries': len(qrels),
        'queries': queries,
        'referenced_documents': len(doc_ids),
        'referenced_queries': len(query_ids),
        'source_family_counts': dict(sorted(source_families.items())),
        'source_root': str(args.source_root),
        'split_counts': dict(sorted(split_counts.items())),
    }
    (args.output_root / 'candidate_row_filter_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
