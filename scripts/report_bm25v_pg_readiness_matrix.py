#!/usr/bin/env python3
"""Generate the BM25v PostgreSQL readiness-gate report."""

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
        description='Generate BM25v PostgreSQL readiness matrix report.',
    )
    parser.add_argument(
        '--input',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-pg-readiness-q100-current.json',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Readiness_Gate_Report.md',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return 'n/a'
    return f'{float(value):.{digits}f}'


def delta(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return None
    return float(left) - float(right)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return '\n'.join(lines)


def label_variant(variant: str) -> str:
    labels = {
        'main_bm25s_lexical': 'PG window lexical baseline',
        'bm25v_exact_fused': 'BM25v exact fused oracle',
        'bm25v_source_union_exact': 'BM25v source-union exact gate',
        'bm25v_field_term_frontier': (
            'BM25v field/term fused-frontier diagnostic'
        ),
        'bm25v_field_term_stored_bound_frontier': (
            'BM25v field/term stored-bound frontier'
        ),
        'bm25v_field_term_stored_cell_frontier': (
            'BM25v field/term stored-cell frontier'
        ),
        'bm25v_field_term_query_active_frontier': (
            'BM25v field/term query-active frontier'
        ),
        'bm25v_field_term_multiball_frontier': (
            'BM25v field/term multiball frontier'
        ),
        'bm25v_field_term_sparse_lexical_upper_frontier': (
            'BM25v field/term sparse-lexical frontier'
        ),
        'bm25v_field_term_density_allocator': (
            'BM25v field/term density allocator'
        ),
    }
    if variant.startswith('bm25v_integrated_tail_'):
        ratio = variant.removeprefix('bm25v_integrated_tail_')
        return f'BM25v integrated tail {ratio}'
    return labels.get(variant, variant)


def summary_rows(data: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for variant, values in data['summary'].items():
        metrics = values['present_qrels']
        rows.append([
            label_variant(variant),
            str(values.get('datasets', 'n/a')),
            fmt(metrics.get('recall@100')),
            fmt(metrics.get('ndcg@10')),
            fmt(metrics.get('map@100')),
            fmt(metrics.get('precision@10')),
            fmt(values.get('overlap_vs_exact_hybrid')),
        ])
    return rows


def runtime_rows(data: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for variant, values in data['summary'].items():
        runtime = values.get('runtime')
        if not isinstance(runtime, dict):
            continue
        rows.append([
            label_variant(variant),
            fmt(runtime.get('candidate_count')),
            fmt(runtime.get('scored_rows')),
            fmt(runtime.get('elapsed_ms')),
            fmt(runtime.get('traversal_ms')),
            fmt(runtime.get('opened_shards')),
            fmt(runtime.get('skipped_shards')),
            fmt(runtime.get('opened_cells')),
            fmt(runtime.get('skipped_cells')),
            fmt(runtime.get('upper_bound_rows')),
            fmt(runtime.get('bm25_upper_source_bytes')),
            fmt(runtime.get('lexical_bound_bytes')),
            fmt(runtime.get('vector_bound_work')),
            fmt(runtime.get('opened_microballs')),
            fmt(runtime.get('skipped_microballs')),
            fmt(runtime.get('widen_steps')),
            fmt(runtime.get('miss_before_widen')),
            fmt(runtime.get('expansions')),
            fmt(runtime.get('final_multiplier')),
        ])
    return rows


def dataset_rows(data: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for dataset, result in data['results'].items():
        variants = result['variants']
        lexical = variants['main_bm25s_lexical']['present_qrels']
        exact = variants['bm25v_exact_fused']['present_qrels']
        source_union = variants.get('bm25v_source_union_exact', {})
        source_union_metrics = source_union.get('present_qrels', {})
        field_term = variants.get('bm25v_field_term_frontier', {})
        field_term_metrics = field_term.get('present_qrels', {})
        stored_bound = variants.get(
            'bm25v_field_term_stored_bound_frontier',
            {},
        )
        stored_bound_metrics = stored_bound.get('present_qrels', {})
        stored_cell = variants.get(
            'bm25v_field_term_stored_cell_frontier',
            {},
        )
        stored_cell_metrics = stored_cell.get('present_qrels', {})
        integrated_key = 'bm25v_integrated_tail_0.10'
        if integrated_key not in variants:
            integrated_key = next(
                (
                    key for key in sorted(variants)
                    if key.startswith('bm25v_integrated_tail_')
                ),
                '',
            )
        integrated = variants.get(integrated_key, {})
        integrated_metrics = integrated.get('present_qrels', {})
        rows.append([
            dataset,
            result['corpus_mode'],
            str(result['stored_documents']),
            str(result['documents']),
            str(result['queries']),
            fmt(lexical['recall@100']),
            fmt(exact['recall@100']),
            fmt(source_union_metrics.get('recall@100')),
            fmt(source_union.get('overlap_vs_exact_hybrid')),
            fmt(field_term_metrics.get('recall@100')),
            fmt(field_term.get('overlap_vs_exact_hybrid')),
            fmt(stored_bound_metrics.get('recall@100')),
            fmt(stored_bound.get('overlap_vs_exact_hybrid')),
            fmt(stored_cell_metrics.get('recall@100')),
            fmt(stored_cell.get('overlap_vs_exact_hybrid')),
            fmt(integrated_metrics.get('recall@100')),
            fmt(integrated.get('overlap_vs_exact_hybrid')),
            fmt(delta(
                source_union_metrics.get('recall@100'),
                lexical['recall@100'],
            )),
            fmt(delta(
                source_union_metrics.get('ndcg@10'),
                lexical['ndcg@10'],
            )),
        ])
    return rows


def gate_status(data: dict[str, Any]) -> tuple[str, str]:
    lexical = data['summary']['main_bm25s_lexical']['present_qrels']
    gate_variant = 'bm25v_source_union_exact'
    if gate_variant not in data['summary']:
        gate_variant = 'bm25v_integrated_tail_0.10'
    gate = data['summary'][gate_variant]
    gate_metrics = gate['present_qrels']
    overlap = gate.get(
        'overlap_vs_exact_hybrid',
    )
    recall_delta = gate_metrics['recall@100'] - lexical['recall@100']
    if overlap is not None and float(overlap) >= 0.999999 and recall_delta > 0:
        return (
            'pass',
            (
                'quality improves over lexical and the source-union exact gate '
                'matches exact fused output.'
            ),
        )
    if recall_delta > 0:
        return (
            'partial',
            (
                'quality improves over lexical, but the readiness gate does '
                'not yet match exact fused at the hard parity threshold.'
            ),
        )
    return (
        'fail',
        'BM25v readiness output did not improve over lexical on the macro gate.',
    )


def field_term_promotion_status(data: dict[str, Any]) -> tuple[str, str]:
    summary = data['summary']
    frontier_variants = [
        'bm25v_field_term_density_allocator',
        'bm25v_field_term_multiball_frontier',
        'bm25v_field_term_query_active_frontier',
        'bm25v_field_term_sparse_lexical_upper_frontier',
        'bm25v_field_term_stored_cell_frontier',
        'bm25v_field_term_stored_bound_frontier',
    ]
    available = [
        variant for variant in frontier_variants
        if variant in summary
    ]
    if not available:
        return 'missing', 'the field/term frontier diagnostic was not run.'
    source = summary.get('bm25v_source_union_exact')
    if not source:
        return 'hold', 'source-union gate data is missing.'

    source_metrics = source['present_qrels']
    source_runtime = source.get('runtime') or {}
    source_candidates = source_runtime.get('candidate_count')

    best_variant = None
    best_candidates = float('inf')
    best_overlap_ok = False
    best_recall_ok = False
    for variant in available:
        field_term = summary[variant]
        field_metrics = field_term['present_qrels']
        field_runtime = field_term.get('runtime') or {}
        overlap = field_term.get('overlap_vs_exact_hybrid')
        recall_ok = (
            field_metrics.get('recall@100') is not None and
            source_metrics.get('recall@100') is not None and
            float(field_metrics['recall@100']) + 1e-12 >=
            float(source_metrics['recall@100'])
        )
        overlap_ok = overlap is not None and float(overlap) >= 0.999999
        field_candidates = field_runtime.get('candidate_count')
        if field_candidates is None:
            continue
        candidate_value = float(field_candidates)
        if overlap_ok and recall_ok and candidate_value < best_candidates:
            best_variant = variant
            best_candidates = candidate_value
            best_overlap_ok = overlap_ok
            best_recall_ok = recall_ok

    if (
        best_variant is not None and
        source_candidates is not None and
        best_candidates <= 0.90 * float(source_candidates)
    ):
        return (
            'promote-candidate',
            (
                f'{label_variant(best_variant)} matches exact fused output '
                'and reduces candidate materialization versus source-union.'
            ),
        )
    if best_variant is not None and best_overlap_ok and best_recall_ok:
        return (
            'hold',
            (
                f'{label_variant(best_variant)} is the strongest correct '
                'field/term diagnostic, but it does not yet reduce '
                'materialization enough to replace source-union.'
            ),
        )
    return (
        'hold',
        (
            f'{label_variant(frontier_variant)} is not yet a safe default '
            'candidate; keep it as a diagnostic storage-layout line.'
        ),
    )


def render_report(data: dict[str, Any]) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    status, status_reason = gate_status(data)
    frontier_status, frontier_reason = field_term_promotion_status(data)
    refinement_iterations = data.get(
        'field_term_cell_refinement_iterations',
        'n/a',
    )
    artifact_path = data.get(
        'artifact_path',
        'docs/performance/data/diagnostics/bm25v-pg-readiness-q100-current.json',
    )
    return f"""# BM25v PostgreSQL Readiness Gate Report

Generated at: `{now}`

## Scope

This report is the integration-readiness gate before BM25v public SQL/API
productization. It reads qrels-aware query/document windows directly from the
local PostgreSQL full store instead of relying on a persistent exported
fixture as the benchmark boundary.

This is still not the final PostgreSQL AM benchmark. Large datasets use a
bounded qrels-aware document window, while datasets whose stored corpus is at
or below `full_corpus_max_docs` are evaluated as true full-corpus windows.

## Run Configuration

| Field | Value |
| --- | --- |
| DSN | `{data['dsn']}` |
| Schema | `{data['schema']}` |
| Model | `{data['model']}` |
| Datasets | `{', '.join(data['datasets'])}` |
| Docs limit | `{data['docs_limit']}` |
| Query limit | `{data['query_limit']}` |
| Full-corpus max docs | `{data['full_corpus_max_docs']}` |
| Source-union initial multiplier | `{data.get('source_union_initial_multiplier', 'n/a')}` |
| Source-union max multiplier | `{data.get('source_union_max_multiplier', 'n/a')}` |
| Source-union growth | `{data.get('source_union_growth', 'n/a')}` |
| Field/term shards | `{data.get('field_term_shards', 'n/a')}` |
| Field/term cell target size | `{data.get('field_term_cell_target_size', 'n/a')}` |
| Field/term cell max per shard | `{data.get('field_term_cell_max_per_shard', 'n/a')}` |
| Field/term cell refinement iterations | `{refinement_iterations}` |
| Field/term microballs per cell | `{data.get('field_term_microballs_per_cell', 'n/a')}` |
| Field/term sparse lexical top N | `{data.get('field_term_sparse_lexical_top_n', 'n/a')}` |
| Field/term density train fraction | `{data.get('field_term_density_train_fraction', 'n/a')}` |
| Tail ratios | `{', '.join(str(value) for value in data['tail_ratios'])}` |

## Gate Decision

Status: `{status}`

Reason: {status_reason}

Field/term frontier status: `{frontier_status}`

Field/term frontier reason: {frontier_reason}

The gate is intentionally strict. A `partial` result is enough to keep
engineering the PostgreSQL-owned path, but it is not enough to start public API
productization.

## Macro Summary

{markdown_table(
    [
        'Variant',
        'Datasets',
        'Recall@100',
        'NDCG@10',
        'MAP@100',
        'P@10',
        'Overlap vs exact',
    ],
    summary_rows(data),
)}

## Runtime Summary

{markdown_table(
    [
        'Variant',
        'Candidates',
        'Scored rows',
        'Elapsed ms',
        'Traversal ms',
        'Opened shards',
        'Skipped shards',
        'Opened cells',
        'Skipped cells',
        'Upper rows',
        'BM25 upper bytes',
        'Lexical bytes',
        'Vector bound work',
        'Opened microballs',
        'Skipped microballs',
        'Widen steps',
        'Miss before widen',
        'Expansions',
        'Final multiplier',
    ],
    runtime_rows(data),
)}

## Dataset Breakdown

{markdown_table(
    [
        'Dataset',
        'Mode',
        'Stored docs',
        'Eval docs',
        'Eval queries',
        'Lexical recall',
        'Exact recall',
        'Source-union recall',
        'Source-union overlap',
        'Field/term recall',
        'Field/term overlap',
        'Stored-bound recall',
        'Stored-bound overlap',
        'Stored-cell recall',
        'Stored-cell overlap',
        'Integrated recall',
        'Integrated overlap',
        'Recall delta',
        'NDCG delta',
    ],
    dataset_rows(data),
)}

## Interpretation

- The strict comparison here is within the same PostgreSQL-read window:
  lexical baseline versus BM25v exact/source-union/integrated fused.
- `BM25v source-union exact gate` is the default readiness signal. It uses
  exact BM25/vector source orders, grows the source-union candidate set until
  exact fused top-k is covered, and exact-reranks the union. This checks the
  accepted source-union contract without confusing it with the older graph
  integrated diagnostic path.
- `BM25v field/term fused-frontier diagnostic` is the next architecture line.
  It opens disjoint field/term-family shards with an exact fused upper-bound
  oracle in this harness. That makes correctness measurable now, but it is not
  a product executor until the same bounds are backed by generation-owned
  vector and lexical metadata.
- `BM25v field/term stored-bound frontier` is the first generation-owned
  bound diagnostic. It uses per-shard BM25 term upper maps plus vector
  centroid/radius bounds for frontier ordering, and only uses exact row scores
  after a shard is opened.
- `BM25v field/term stored-cell frontier` is the tighter stored-bound
  diagnostic. It splits each field/term shard into deterministic vector cells
  with their own lexical upper maps and centroid/radius bounds, then opens
  cells instead of whole shards before exact rerank.
- `BM25v field/term query-active frontier` measures whether only query-matched
  field/term roots can cover exact fused top-k before widening to residual
  cells. Widening is diagnostic-only and records missed exact rows before the
  fallback.
- `BM25v field/term multiball frontier` splits stored cells into smaller
  deterministic vector microballs and keeps exact rerank as the only scoring
  truth.
- `BM25v field/term sparse-lexical frontier` tests compressed top-N lexical
  upper summaries with conservative fallback upper bounds.
- `BM25v field/term density allocator` is a held-out diagnostic that uses a
  query-prefix density profile to test whether generation-time shard ownership
  should track fused score density instead of only field/term families.
- `BM25v integrated tail` variants remain in the matrix as diagnostics for
  the mutable-tail graph path, but they are not the productization gate.
- If the source-union gate overlap is below `1.0`, the next engineering task
  is to connect the accepted `BM25VU5` compact-proof/source-union path more
  directly or fix the source-order contract before public API work.
- This report should be updated before BM25v public API design starts. If the
  q100 gate is stable, the next gate is the same script with
  `--query-limit 300`.

## Evidence Artifact

- `{artifact_path}`
"""


def main() -> None:
    args = parse_args()
    data = load_json(args.input)
    data.setdefault('artifact_path', display_path(args.input))
    args.output.write_text(render_report(data), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
