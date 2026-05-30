#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Merge candidate-row roots into one training surface.',
    )
    parser.add_argument('--input-root', action='append', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--source-prefix', required=True)
    parser.add_argument('--split', required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = 0
    queries: set[str] = set()
    labels = 0
    output_rows = args.output_root / 'candidate_rows.jsonl'
    with output_rows.open('w', encoding='utf-8') as output:
        for root in args.input_root:
            input_rows = root / 'candidate_rows.jsonl'
            with input_rows.open(encoding='utf-8') as handle:
                for line in handle:
                    row = json.loads(line)
                    source = row.get('source_family') or root.name
                    row['source_family'] = f'{args.source_prefix}:{source}'
                    output.write(json.dumps(row, sort_keys=True) + '\n')
                    rows += 1
                    queries.add(str(row.get('query_id')))
                    labels += sum(1 for item in row.get('labels', []) if item)

    for name in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
        link_path = args.output_root / name
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(args.corpus_root / name)

    summary = {
        'corpus_root': str(args.corpus_root),
        'input_roots': [str(root) for root in args.input_root],
        'label_count': labels,
        'queries': len(queries),
        'rows': rows,
        'source_prefix': args.source_prefix,
        'split': args.split,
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
