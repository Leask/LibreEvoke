#!/usr/bin/env python3
"""Generate the BM25v milestone-2 phase-4 recall report."""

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
        description='Generate BM25v phase-4 recall matrix report.',
    )
    parser.add_argument(
        '--primary-input',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-phase4-recall-matrix-2k-snowflake.json',
    )
    parser.add_argument(
        '--scale-input',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-phase4-recall-matrix-5k-scidocs-bge.json',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Milestone2_Phase4_Report.md',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return 'n/a'
    return f'{float(value):.{digits}f}'


def fmt_runtime(value: Any) -> str:
    if value is None:
        return 'n/a'
    return f'{float(value):.3f}'


def label_variant(variant: str) -> str:
    labels = {
        'main_bm25s_lexical': 'main-style BM25 lexical',
        'bm25v_exact_fused': 'BM25v exact fused oracle',
    }
    if variant.startswith('bm25v_integrated_tail_'):
        ratio = variant.removeprefix('bm25v_integrated_tail_')
        return f'BM25v integrated graph tail {ratio}'
    return labels.get(variant, variant)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return '\n'.join(lines)


def variant_table(data: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for variant, values in data['summary'].items():
        runtime = values.get('runtime', {})
        rows.append([
            label_variant(variant),
            fmt(values['present_qrels']['recall@100']),
            fmt(values['present_qrels']['ndcg@10']),
            fmt(values['present_qrels']['map@100']),
            fmt(values['present_qrels']['precision@10']),
            fmt(values['full_qrels']['recall@100']),
            fmt(values['overlap_vs_exact_hybrid']),
            fmt_runtime(runtime.get('candidate_count')),
            fmt_runtime(runtime.get('traversal_ms')),
        ])
    return markdown_table(
        [
            'Variant',
            'present recall@100',
            'present nDCG@10',
            'present MAP@100',
            'present P@10',
            'full recall@100',
            'overlap vs exact',
            'candidates',
            'traversal ms',
        ],
        rows,
    )


def dataset_recall_table(data: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    variants = [
        'main_bm25s_lexical',
        'bm25v_exact_fused',
        'bm25v_integrated_tail_0.00',
        'bm25v_integrated_tail_0.10',
        'bm25v_integrated_tail_0.20',
    ]
    for dataset, result in data['results'].items():
        for variant in variants:
            if variant not in result['variants']:
                continue
            values = result['variants'][variant]
            rows.append([
                dataset,
                label_variant(variant),
                fmt(values['present_qrels']['recall@100']),
                fmt(values['present_qrels']['ndcg@10']),
                fmt(values['overlap_vs_exact_hybrid']),
            ])
    return markdown_table(
        [
            'Dataset',
            'Variant',
            'present recall@100',
            'present nDCG@10',
            'overlap vs exact',
        ],
        rows,
    )


def delta_line(data: dict[str, Any]) -> str:
    main = data['summary']['main_bm25s_lexical']['present_qrels']
    exact = data['summary']['bm25v_exact_fused']['present_qrels']
    return (
        f"`recall@100 +{exact['recall@100'] - main['recall@100']:.6f}`, "
        f"`nDCG@10 +{exact['ndcg@10'] - main['ndcg@10']:.6f}`, "
        f"`MAP@100 +{exact['map@100'] - main['map@100']:.6f}`, "
        f"`P@10 +{exact['precision@10'] - main['precision@10']:.6f}`"
    )


def render_report(primary: dict[str, Any], scale: dict[str, Any]) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    return f"""# BM25v Milestone 2 Phase 4 Report

Generated at: `{now}`

## Scope

Phase 4 adds a main-equivalent relevance matrix for BM25v. The metric formulas
match the existing PG18 quality matrix:

- `nDCG@10`;
- `MAP@100`;
- `recall@100`;
- `precision@10`.

The baseline is a main-style BM25 lexical oracle over the same fixture. The
candidate paths are:

- BM25v exact fused oracle;
- integrated graph + rabitq8 entry source + mutable-tail repair at 0%, 10%,
  and 20% tail.

This report evaluates correctness and recall first. Query-path timings in this
Python harness are diagnostic only; they are not PostgreSQL AM performance
numbers.

## Primary Matrix: 2k Snowflake

Fixture root: `{primary['fixture_root']}`

Datasets: `{', '.join(primary['datasets'])}`

Model: `{primary['model']}`

Docs per dataset: `{primary['docs_limit']}`

Queries per dataset: `{primary['query_limit']}`

Tail ratios: `{', '.join(str(value) for value in primary['tail_ratios'])}`

{variant_table(primary)}

Primary delta versus main-style lexical: {delta_line(primary)}.

### Dataset Breakdown

{dataset_recall_table(primary)}

## Scale Probe: 5k SciDocs BGE-M3

Fixture root: `{scale['fixture_root']}`

Datasets: `{', '.join(scale['datasets'])}`

Model: `{scale['model']}`

Docs per dataset: `{scale['docs_limit']}`

Queries per dataset: `{scale['query_limit']}`

{variant_table(scale)}

Scale delta versus main-style lexical: {delta_line(scale)}.

## Findings

The primary 2k Snowflake matrix is the cleanest standard baseline because all
four datasets use qrels-aware fixtures. BM25v exact fused improves mean
`recall@100` from
`{fmt(primary['summary']['main_bm25s_lexical']['present_qrels']['recall@100'])}`
to
`{fmt(primary['summary']['bm25v_exact_fused']['present_qrels']['recall@100'])}`.

The integrated graph path matches the exact fused qrels metrics at 0%, 10%,
and 20% tail. Its mean top-100 overlap versus exact fused is
`{fmt(primary['summary']['bm25v_integrated_tail_0.10']['overlap_vs_exact_hybrid'])}`
at 10% tail. That supports the Phase 3 conclusion that mutable-tail repair is
not hurting recall on the current qrels-aware fixtures.

The 5k SciDocs+BGE-M3 probe repeats the same pattern at larger scale:
BM25v exact fused improves `recall@100` from
`{fmt(scale['summary']['main_bm25s_lexical']['present_qrels']['recall@100'])}`
to
`{fmt(scale['summary']['bm25v_exact_fused']['present_qrels']['recall@100'])}`,
and integrated graph tail 0/10/20% keeps the same qrels metrics with overlap
`{fmt(scale['summary']['bm25v_integrated_tail_0.10']['overlap_vs_exact_hybrid'])}`.

## Caveats

- The main baseline here is a lexical oracle using the same fixture and qrels
  formulas, not a live PostgreSQL SQL benchmark run.
- The primary matrix uses Snowflake 256-dimensional qrels-aware fixtures; the
  5k probe uses the existing SciDocs BGE-M3 fixture because 5k Snowflake
  fixtures are not currently present.
- The vector entry source is rabitq8-style int8 code scan in the Python
  harness. Product scale should replace the local scan with VectorChord
  `vchordrq` or a graph-native ANN source.
- Tail repair currently rewrites a full compact segment in the harness. The
  product design still needs an append-only mutable-tail section.

## Phase 4 Decision

Proceed with broader 5k/10k validation once qrels-aware Snowflake fixtures are
available. The current data is strong enough to keep the integrated graph as
the main M2 productization candidate.

## Evidence Artifacts

- `scripts/benchmark_bm25v_phase4_recall_matrix.py`
- `docs/performance/data/diagnostics/bm25v-phase4-recall-matrix-2k-snowflake.json`
- `docs/performance/data/diagnostics/bm25v-phase4-recall-matrix-5k-scidocs-bge.json`
"""


def main() -> None:
    args = parse_args()
    primary = load_json(args.primary_input)
    scale = load_json(args.scale_input)
    args.output.write_text(render_report(primary, scale), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
