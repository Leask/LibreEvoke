#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build balanced family-heldout folds from B8 query manifest.',
    )
    parser.add_argument('--query-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--folds', type=int, default=5)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_tsv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(str(row.get(column, '')) for column in columns) + '\n')


def main() -> int:
    args = parse_args()
    folds = int(args.folds)
    if folds <= 1:
        raise ValueError('--folds must be > 1')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    with args.query_manifest.open(encoding='utf-8') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames is None:
            raise ValueError(f'empty manifest: {args.query_manifest}')
        for row in reader:
            rows.append(dict(row))

    family_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        family_counts[(row['surface'], row['budget'])][row['family_audit_only']] += 1

    assignments: dict[tuple[str, str, str], int] = {}
    assignment_rows: list[dict[str, Any]] = []
    fold_counts: dict[tuple[str, str], list[int]] = {}
    for key, counts in sorted(family_counts.items()):
        surface, budget = key
        loads = [0 for _ in range(folds)]
        for family, queries in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            fold = min(range(folds), key=lambda idx: (loads[idx], idx))
            loads[fold] += queries
            assignments[(surface, budget, family)] = fold
            assignment_rows.append(
                {
                    'surface': surface,
                    'budget': budget,
                    'family_audit_only': family,
                    'queries': queries,
                    'family_balanced_fold5': fold,
                },
            )
        fold_counts[key] = loads

    output_manifest = args.output_dir / 'b8_query_split_manifest_balanced.tsv'
    fieldnames = list(rows[0].keys()) + [
        'family_balanced_fold5',
        'family_balanced_fold_split',
    ]
    with output_manifest.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(fieldnames) + '\n')
        for row in rows:
            fold = assignments[(row['surface'], row['budget'], row['family_audit_only'])]
            output = {
                **row,
                'family_balanced_fold5': fold,
                'family_balanced_fold_split': f'fold{fold}',
            }
            handle.write('\t'.join(str(output.get(column, '')) for column in fieldnames) + '\n')

    write_tsv(
        args.output_dir / 'b8_family_balanced_fold_assignment.tsv',
        assignment_rows,
        [
            'surface',
            'budget',
            'family_audit_only',
            'queries',
            'family_balanced_fold5',
        ],
    )

    summary = {
        'folds': folds,
        'input_manifest': str(args.query_manifest),
        'output_manifest': str(output_manifest),
        'assignment_tsv': str(args.output_dir / 'b8_family_balanced_fold_assignment.tsv'),
        'fold_counts': {
            f'{surface}:{budget}:fold{fold}': count
            for (surface, budget), loads in sorted(fold_counts.items())
            for fold, count in enumerate(loads)
        },
        'queries': len(rows),
        'schema_version': 1,
    }
    summary_path = args.output_dir / 'b8_balanced_split_summary.json'
    write_json(summary_path, summary)
    md_lines = [
        '# QA M7 Stage2 B8 Balanced Split Manifest',
        '',
        f'input = `{args.query_manifest}`',
        f'output = `{output_manifest}`',
        '',
        '| key | queries |',
        '| --- | ---: |',
    ]
    for key, value in sorted(summary['fold_counts'].items()):
        md_lines.append(f'| {key} | {value} |')
    (args.output_dir / 'b8_balanced_split_summary.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'manifest': str(output_manifest),
                'queries': len(rows),
                'summary': str(summary_path),
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
