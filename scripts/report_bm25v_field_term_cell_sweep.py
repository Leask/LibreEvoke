#!/usr/bin/env python3
"""Generate a report for BM25v field/term stored-cell sweeps."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO_ROOT / 'docs' / 'performance' / 'data' / 'diagnostics'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate BM25v stored-cell sweep report.',
    )
    parser.add_argument(
        '--input',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-field-term-cell-sweep-q100-current.json',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Field_Term_Cell_Sweep_Report.md',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return 'n/a'
    return f'{float(value):.{digits}f}'


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return '\n'.join(lines)


def config_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[float, str]:
    _key, row = item
    runtime = row.get('runtime') or {}
    return float(runtime.get('candidate_count') or 1e30), _key


def config_rows(data: dict[str, Any]) -> list[list[str]]:
    source_runtime = data['summary']['source_union'].get('runtime') or {}
    source_candidates = source_runtime.get('candidate_count')
    rows: list[list[str]] = []
    for key, row in sorted(
        data['summary']['configs'].items(),
        key=config_sort_key,
    ):
        runtime = row.get('runtime') or {}
        directory = row.get('directory') or {}
        rows.append([
            key,
            fmt(row['present_qrels'].get('recall@100')),
            fmt(row.get('overlap_vs_exact_hybrid')),
            fmt(runtime.get('candidate_count')),
            fmt(source_candidates),
            fmt(row.get('candidate_to_source_union_ratio')),
            fmt(runtime.get('opened_shards')),
            fmt(runtime.get('opened_cells')),
            fmt(runtime.get('skipped_cells')),
            fmt(directory.get('actual_shard_count')),
            fmt(directory.get('stored_cell_count')),
            fmt(directory.get('largest_shard_size')),
            fmt(directory.get('largest_cell_size')),
            fmt(directory.get('stored_cell_metadata_bytes')),
            'yes' if row.get('promotion_candidate') else 'no',
        ])
    return rows


def dataset_rows(data: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    best = data.get('best_config') or {}
    best_key = best.get('key')
    for dataset, result in data['results'].items():
        source_runtime = result['source_union'].get('runtime') or {}
        best_row = (
            result['configs'].get(best_key, {}).get('summary', {})
            if best_key
            else {}
        )
        best_runtime = best_row.get('runtime') or {}
        rows.append([
            dataset,
            result['corpus_mode'],
            str(result['documents']),
            str(result['queries']),
            fmt(result['source_union']['present_qrels'].get('recall@100')),
            fmt(source_runtime.get('candidate_count')),
            best_key or 'n/a',
            fmt(best_row.get('present_qrels', {}).get('recall@100')),
            fmt(best_row.get('overlap_vs_exact_hybrid')),
            fmt(best_runtime.get('candidate_count')),
        ])
    return rows


def render_report(data: dict[str, Any]) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    source = data['summary']['source_union']
    source_runtime = source.get('runtime') or {}
    best = data.get('best_config') or {}
    best_summary = best.get('summary') or {}
    best_runtime = best_summary.get('runtime') or {}
    best_directory = best_summary.get('directory') or {}
    promotion = (
        best_summary.get('promotion_candidate') and
        best_summary.get('candidate_to_source_union_ratio') is not None
    )
    if promotion:
        decision = 'promote-candidate'
        reason = (
            'the best stored-cell configuration keeps exact overlap and '
            'reduces materialization below the source-union promotion gate.'
        )
    else:
        decision = 'hold'
        reason = (
            'stored-cell configurations keep correctness but do not reduce '
            'materialization enough to replace source-union.'
        )

    return f"""# BM25v Field/Term Stored-Cell Sweep Report

Generated at: `{now}`

## Run Configuration

| Field | Value |
| --- | --- |
| DSN | `{data['dsn']}` |
| Schema | `{data['schema']}` |
| Model | `{data['model']}` |
| Datasets | `{', '.join(data['datasets'])}` |
| Docs limit | `{data['docs_limit']}` |
| Query limit | `{data['query_limit']}` |
| Field/term shards | `{data['field_term_shards']}` |
| Cell target sizes | `{data['field_term_cell_target_sizes']}` |
| Cell max per shard | `{data['field_term_cell_max_per_shard']}` |
| Cell refinement iterations | `{data['field_term_cell_refinement_iterations']}` |

## Decision

Status: `{decision}`

Reason: {reason}

Source-union recall@100 is `{fmt(source['present_qrels'].get('recall@100'))}`
with `{fmt(source_runtime.get('candidate_count'))}` candidates.

Best stored-cell config is `{best.get('key', 'n/a')}` with recall@100
`{fmt(best_summary.get('present_qrels', {}).get('recall@100'))}`, overlap
`{fmt(best_summary.get('overlap_vs_exact_hybrid'))}`, and
`{fmt(best_runtime.get('candidate_count'))}` scored rows.

Best directory shape: `{fmt(best_directory.get('actual_shard_count'))}` shards,
`{fmt(best_directory.get('stored_cell_count'))}` cells, largest shard
`{fmt(best_directory.get('largest_shard_size'))}`, largest cell
`{fmt(best_directory.get('largest_cell_size'))}`.

## Config Ranking

{markdown_table(
    [
        'Config',
        'Recall@100',
        'Overlap',
        'Candidates',
        'Source candidates',
        'Ratio',
        'Opened shards',
        'Opened cells',
        'Skipped cells',
        'Shards',
        'Cells',
        'Largest shard',
        'Largest cell',
        'Cell bytes',
        'Promote',
    ],
    config_rows(data),
)}

## Dataset Breakdown For Best Config

{markdown_table(
    [
        'Dataset',
        'Mode',
        'Docs',
        'Queries',
        'Source recall',
        'Source candidates',
        'Best config',
        'Best recall',
        'Best overlap',
        'Best candidates',
    ],
    dataset_rows(data),
)}

## Interpretation

- This sweep keeps source-union as the V0 productization fallback.
- Stored-cell frontier is only promotion-eligible when it keeps exact fused
  overlap while reducing scored rows below the source-union candidate gate.
- If this report remains `hold`, the next step should move away from simple
  cell splitting and toward tighter stored bounds or a fused-score-density
  allocator.
"""


def main() -> None:
    args = parse_args()
    data = load_json(args.input)
    args.output.write_text(render_report(data), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
