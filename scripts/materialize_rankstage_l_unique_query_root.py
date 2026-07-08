#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from rankstage_l_common import read_jsonl, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Materialize a RankStage-L candidate root with one row per query_id.'
    )
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument(
        '--duplicate-policy',
        choices=('first',),
        default='first',
        help='first keeps the first row for each query_id without inspecting labels.',
    )
    return parser.parse_args()


def link_or_copy_metadata(input_root: Path, output_root: Path) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for name in (
        'documents.jsonl',
        'queries.jsonl',
        'quality_qrels.json',
        'candidate_metadata.jsonl',
        'manifest.json',
        'm130_candidate_rows_summary.json',
    ):
        source = input_root / name
        target = output_root / name
        if not source.exists() and not source.is_symlink():
            records[name] = {'source': str(source), 'linked': False, 'reason': 'missing'}
            continue
        if target.exists() or target.is_symlink():
            target.unlink()
        rel_source = os.path.relpath(source, start=output_root)
        target.symlink_to(rel_source)
        records[name] = {
            'source': str(source),
            'target': str(target),
            'linked': True,
        }
    return records


def main() -> int:
    args = parse_args()
    input_rows = args.input_root / 'candidate_rows.jsonl'
    if not input_rows.is_file():
        raise FileNotFoundError(input_rows)
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_rows = args.output_root / 'candidate_rows.jsonl'

    seen: set[str] = set()
    counts: Counter[str] = Counter()
    depth_counts: Counter[int] = Counter()
    duplicate_samples: list[dict[str, Any]] = []

    with output_rows.open('w', encoding='utf-8') as handle:
        for row_index, row in enumerate(read_jsonl(input_rows), start=1):
            counts['input_rows'] += 1
            query_id = str(row.get('query_id') or '')
            if not query_id:
                counts['missing_query_id_rows'] += 1
                continue
            if query_id in seen:
                counts['duplicate_rows_dropped'] += 1
                if len(duplicate_samples) < 20:
                    duplicate_samples.append({
                        'row_index': row_index,
                        'query_id': query_id,
                        'source_family': row.get('source_family'),
                    })
                continue
            seen.add(query_id)
            output = dict(row)
            output['rankstage_l_unique_query_root'] = {
                'label': args.label,
                'source_root': str(args.input_root),
                'source_row_index': row_index,
                'duplicate_policy': args.duplicate_policy,
            }
            handle.write(json.dumps(output, ensure_ascii=False, sort_keys=True) + '\n')
            counts['output_rows'] += 1
            depth_counts[len(row.get('candidate_doc_ids') or [])] += 1

    links = link_or_copy_metadata(args.input_root, args.output_root)
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'input_root': str(args.input_root),
        'output_root': str(args.output_root),
        'input_candidate_rows': str(input_rows),
        'output_candidate_rows': str(output_rows),
        'duplicate_policy': args.duplicate_policy,
        'counts': dict(counts),
        'candidate_depth_distribution': dict(sorted(depth_counts.items())),
        'duplicate_samples': duplicate_samples,
        'linked_metadata': links,
    }
    write_json(args.output_root / 'rankstage_l_unique_query_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
