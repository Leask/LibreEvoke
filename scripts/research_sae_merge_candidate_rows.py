#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Merge candidate-row roots into one training surface.',
    )
    parser.add_argument('--input-root', action='append', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--source-prefix', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument(
        '--write-filtered-corpus',
        action='store_true',
        help=(
            'Write documents/queries/quality_qrels from the input roots, '
            'filtered to ids used by merged rows. The default preserves the '
            'legacy symlink-to-corpus-root behavior.'
        ),
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_filtered_jsonl(
    *,
    input_roots: list[Path],
    output_path: Path,
    source_name: str,
    wanted_ids: set[str],
) -> int:
    seen: set[str] = set()
    with output_path.open('w', encoding='utf-8') as output:
        for root in input_roots:
            source_path = root / source_name
            for row in read_jsonl(source_path):
                row_id = str(row['id'])
                if row_id in seen or row_id not in wanted_ids:
                    continue
                output.write(json.dumps(row, sort_keys=True) + '\n')
                seen.add(row_id)
    missing = wanted_ids - seen
    if missing:
        sample = ', '.join(sorted(missing)[:5])
        raise ValueError(f'missing ids in {source_name}: {sample}')
    return len(seen)


def write_filtered_qrels(
    *,
    input_roots: list[Path],
    output_path: Path,
    wanted_queries: set[str],
    wanted_docs: set[str],
) -> int:
    merged: dict[str, dict[str, float]] = {}
    for root in input_roots:
        qrels_path = root / 'quality_qrels.json'
        if not qrels_path.is_file():
            continue
        payload = json.loads(qrels_path.read_text(encoding='utf-8'))
        for query_id, values in payload.items():
            query_id = str(query_id)
            if query_id not in wanted_queries:
                continue
            target = merged.setdefault(query_id, {})
            for doc_id, score in values.items():
                doc_id = str(doc_id)
                if doc_id not in wanted_docs:
                    continue
                score_value = float(score)
                current = target.get(doc_id)
                if current is None or score_value > current:
                    target[doc_id] = score_value
    output_path.write_text(
        json.dumps(merged, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return sum(len(values) for values in merged.values())


def symlink_or_replace(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    input_roots = list(args.input_root)
    rows = 0
    queries: set[str] = set()
    docs: set[str] = set()
    labels = 0
    output_rows = args.output_root / 'candidate_rows.jsonl'
    with output_rows.open('w', encoding='utf-8') as output:
        for root in input_roots:
            input_rows = root / 'candidate_rows.jsonl'
            with input_rows.open(encoding='utf-8') as handle:
                for line in handle:
                    row = json.loads(line)
                    source = row.get('source_family') or root.name
                    row['source_family'] = f'{args.source_prefix}:{source}'
                    output.write(json.dumps(row, sort_keys=True) + '\n')
                    rows += 1
                    queries.add(str(row.get('query_id')))
                    docs.update(
                        str(doc_id)
                        for doc_id in row.get('candidate_doc_ids', ())
                    )
                    labels += sum(1 for item in row.get('labels', []) if item)

    if args.write_filtered_corpus:
        written_docs = write_filtered_jsonl(
            input_roots=input_roots,
            output_path=args.output_root / 'documents.jsonl',
            source_name='documents.jsonl',
            wanted_ids=docs,
        )
        written_queries = write_filtered_jsonl(
            input_roots=input_roots,
            output_path=args.output_root / 'queries.jsonl',
            source_name='queries.jsonl',
            wanted_ids=queries,
        )
        written_qrels = write_filtered_qrels(
            input_roots=input_roots,
            output_path=args.output_root / 'quality_qrels.json',
            wanted_queries=queries,
            wanted_docs=docs,
        )
    else:
        for name in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
            symlink_or_replace(args.corpus_root / name, args.output_root / name)
        written_docs = 0
        written_queries = 0
        written_qrels = 0

    summary = {
        'corpus_root': str(args.corpus_root),
        'documents': written_docs,
        'input_roots': [str(root) for root in input_roots],
        'label_count': labels,
        'qrels': written_qrels,
        'queries': len(queries),
        'query_embeddings': written_queries,
        'rows': rows,
        'source_prefix': args.source_prefix,
        'split': args.split,
        'write_filtered_corpus': args.write_filtered_corpus,
    }
    summary_path = args.output_root / 'm130_candidate_rows_summary.json'
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
