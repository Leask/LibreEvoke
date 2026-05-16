#!/usr/bin/env python3
"""Generate a full main-matrix versus BM25v comparison report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO_ROOT / 'docs' / 'performance' / 'data' / 'diagnostics'
METRICS = ('ndcg@10', 'map@100', 'recall@100', 'precision@10')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate main full matrix versus BM25v comparison.',
    )
    parser.add_argument(
        '--main-input',
        type=Path,
        default=DIAGNOSTICS / 'pg18-beir-quality-matrix-current-2026-05-06.json',
    )
    parser.add_argument(
        '--bm25v-input',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-phase4-pg-15x5k-q100-current.json',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Main_Full_Matrix_Comparison.md',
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


def label_main_path(path: str) -> str:
    return {
        'upstream_bm25s': 'main upstream bm25s',
        'psql_bm25s_ids': 'main psql_bm25s ids',
        'psql_bm25s_text': 'main psql_bm25s text',
        'pg_search': 'main pg_search',
        'vchord_bm25': 'main vchord_bm25',
    }.get(path, path)


def label_bm25v_variant(variant: str) -> str:
    labels = {
        'main_bm25s_lexical': 'BM25v fixture lexical baseline',
        'bm25v_exact_fused': 'BM25v exact fused oracle',
    }
    if variant.startswith('bm25v_integrated_tail_'):
        ratio = variant.removeprefix('bm25v_integrated_tail_')
        return f'BM25v integrated graph tail {ratio}'
    return labels.get(variant, variant)


def main_full_rows(main_data: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for dataset, result in main_data['results'].items():
        stats = result.get('stats', {})
        for path in main_data['paths']:
            path_result = result.get(path, {})
            metrics = path_result.get('metrics')
            if metrics is None:
                rows.append([
                    dataset,
                    str(stats.get('documents', 'n/a')),
                    str(stats.get('evaluated_queries', 'n/a')),
                    label_main_path(path),
                    'error',
                    'n/a',
                    'n/a',
                    'n/a',
                    'n/a',
                ])
                continue
            rows.append([
                dataset,
                str(stats.get('documents', 'n/a')),
                str(stats.get('evaluated_queries', 'n/a')),
                label_main_path(path),
                'main full corpus',
                fmt(metrics.get('recall@100')),
                fmt(metrics.get('ndcg@10')),
                fmt(metrics.get('map@100')),
                fmt(metrics.get('precision@10')),
            ])
    return rows


def bm25v_rows(bm25v_data: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for dataset, result in bm25v_data['results'].items():
        for variant, values in result['variants'].items():
            metrics = values['present_qrels']
            rows.append([
                dataset,
                str(result.get('documents', 'n/a')),
                str(result.get('queries', 'n/a')),
                label_bm25v_variant(variant),
                'BM25v qrels-aware fixture',
                fmt(metrics.get('recall@100')),
                fmt(metrics.get('ndcg@10')),
                fmt(metrics.get('map@100')),
                fmt(metrics.get('precision@10')),
            ])
    return rows


def overlapping_delta_rows(
    main_data: dict[str, Any],
    bm25v_data: dict[str, Any],
) -> list[list[str]]:
    rows: list[list[str]] = []
    overlap = sorted(
        set(main_data['results']) & set(bm25v_data['results'])
    )
    for dataset in overlap:
        main_result = main_data['results'][dataset]
        main_metrics = main_result['psql_bm25s_text']['metrics']
        bm25v_variants = bm25v_data['results'][dataset]['variants']
        bm25v_metrics = (
            bm25v_variants['bm25v_integrated_tail_0.10']['present_qrels']
        )
        rows.append([
            dataset,
            fmt(main_metrics['recall@100']),
            fmt(bm25v_metrics['recall@100']),
            fmt(bm25v_metrics['recall@100'] - main_metrics['recall@100']),
            fmt(main_metrics['ndcg@10']),
            fmt(bm25v_metrics['ndcg@10']),
            fmt(bm25v_metrics['ndcg@10'] - main_metrics['ndcg@10']),
            fmt(main_metrics['map@100']),
            fmt(bm25v_metrics['map@100']),
            fmt(bm25v_metrics['map@100'] - main_metrics['map@100']),
        ])
    return rows


def fixture_delta_rows(bm25v_data: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for dataset, result in bm25v_data['results'].items():
        variants = result['variants']
        lexical = variants['main_bm25s_lexical']['present_qrels']
        exact = variants['bm25v_exact_fused']['present_qrels']
        integrated = variants['bm25v_integrated_tail_0.10']['present_qrels']
        rows.append([
            dataset,
            str(result.get('documents', 'n/a')),
            str(result.get('queries', 'n/a')),
            fmt(lexical['recall@100']),
            fmt(exact['recall@100']),
            fmt(integrated['recall@100']),
            fmt(integrated['recall@100'] - lexical['recall@100']),
            fmt(lexical['ndcg@10']),
            fmt(integrated['ndcg@10']),
            fmt(integrated['ndcg@10'] - lexical['ndcg@10']),
        ])
    return rows


def summary_rows(bm25v_data: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for variant, values in bm25v_data['summary'].items():
        metrics = values['present_qrels']
        rows.append([
            label_bm25v_variant(variant),
            fmt(metrics['recall@100']),
            fmt(metrics['ndcg@10']),
            fmt(metrics['map@100']),
            fmt(metrics['precision@10']),
        ])
    return rows


def coverage_rows(
    main_data: dict[str, Any],
    bm25v_data: dict[str, Any],
) -> list[list[str]]:
    bm25v_datasets = set(bm25v_data['results'])
    rows: list[list[str]] = []
    for dataset, result in main_data['results'].items():
        rows.append([
            dataset,
            str(result.get('stats', {}).get('documents', 'n/a')),
            str(result.get('stats', {}).get('evaluated_queries', 'n/a')),
            'yes' if dataset in bm25v_datasets else 'no',
        ])
    return rows


def render_report(
    main_data: dict[str, Any],
    bm25v_data: dict[str, Any],
) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    return f"""# BM25v vs Current Main Full Quality Matrix

Generated at: `{now}`

## Scope

This is the full current-main quality matrix aligned with the current `bm25v`
branch results that are actually comparable today.

Important distinction:

- current main matrix is the existing PG18 BEIR matrix over the full local BEIR
  corpora: 15 datasets x 5 engines;
- BM25v matrix covers qrels-aware PostgreSQL-exported Snowflake fixtures:
  15 datasets, up to 5k docs per dataset, and up to 100 qrels-bearing queries
  per dataset;
- main full-corpus versus BM25v fixture rows are directional references, not a
  strict apples-to-apples full-corpus replacement;
- the strict comparison in this report is the within-fixture delta between
  `BM25v fixture lexical baseline` and `BM25v integrated graph tail 0.10`.

## Coverage

{markdown_table(
    ['Dataset', 'main docs', 'main eval queries', 'BM25v covered'],
    coverage_rows(main_data, bm25v_data),
)}

## Current Main Full Matrix

{markdown_table(
    [
        'Dataset',
        'Docs',
        'Eval queries',
        'Path',
        'Corpus',
        'Recall@100',
        'NDCG@10',
        'MAP@100',
        'P@10',
    ],
    main_full_rows(main_data),
)}

## Current BM25v Matrix

{markdown_table(
    [
        'Dataset',
        'Docs',
        'Eval queries',
        'Variant',
        'Corpus',
        'Recall@100',
        'NDCG@10',
        'MAP@100',
        'P@10',
    ],
    bm25v_rows(bm25v_data),
)}

## BM25v Fixture Macro Summary

{markdown_table(
    ['Variant', 'Recall@100', 'NDCG@10', 'MAP@100', 'P@10'],
    summary_rows(bm25v_data),
)}

## Strict Within-Fixture Delta

This is the apples-to-apples BM25v quality signal. Both columns use the same
qrels-aware Snowflake fixture window.

{markdown_table(
    [
        'Dataset',
        'Docs',
        'Eval queries',
        'Fixture lexical recall',
        'BM25v exact recall',
        'BM25v integrated recall',
        'Integrated recall delta',
        'Fixture lexical NDCG',
        'BM25v integrated NDCG',
        'Integrated NDCG delta',
    ],
    fixture_delta_rows(bm25v_data),
)}

## Directional Main Full-Corpus Overlay

Delta uses current main `psql_bm25s_text` versus BM25v integrated graph
tail `0.10`. This table is useful for orientation, but it is not a strict
apples-to-apples comparison because the corpora differ.

{markdown_table(
    [
        'Dataset',
        'main recall',
        'BM25v recall',
        'delta recall',
        'main NDCG',
        'BM25v NDCG',
        'delta NDCG',
        'main MAP',
        'BM25v MAP',
        'delta MAP',
    ],
    overlapping_delta_rows(main_data, bm25v_data),
)}

## Interpretation

This report is the honest state of comparability:

- main has a complete 15-dataset lexical quality matrix;
- BM25v now has qrels-aware Snowflake evidence across all 15 datasets in a
  bounded PostgreSQL-exported fixture window;
- the within-fixture table is the correctness-quality signal to use when
  deciding whether BM25v improves lexical BM25s on the same candidate universe;
- the main overlay remains directional until BM25v has a product-shaped
  full-corpus PostgreSQL evaluator.

The next required step is the readiness gate: run BM25v directly against the
local `bm25v_snowflake_full` PostgreSQL store and record the same metrics
without relying on persistent fixture export as the benchmark boundary.

## Evidence Artifacts

- `docs/performance/data/diagnostics/pg18-beir-quality-matrix-current-2026-05-06.json`
- `docs/performance/data/diagnostics/bm25v-phase4-pg-15x5k-q100-current.json`
- `scripts/report_bm25v_main_full_matrix_comparison.py`
"""


def main() -> None:
    args = parse_args()
    main_data = load_json(args.main_input)
    bm25v_data = load_json(args.bm25v_input)
    args.output.write_text(
        render_report(main_data, bm25v_data),
        encoding='utf-8',
    )
    print(args.output)


if __name__ == '__main__':
    main()
