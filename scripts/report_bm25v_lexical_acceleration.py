#!/usr/bin/env python3
"""Summarize the BM25VR2 lexical-acceleration baseline gate."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any


DEFAULT_Q100 = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-source-union-v0-wrapper-parity-q100-current.json'
)
DEFAULT_Q300 = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-source-union-v0-wrapper-parity-q300-current.json'
)
DEFAULT_OUTPUT = Path('BM25v_BM25VR2_Lexical_Acceleration_Report.md')
DEFAULT_SUMMARY = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-bm25vr2-lexical-acceleration-current.json'
)
DEFAULT_C_DIAG = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-lexical-row-c-diag-current.json'
)
DEFAULT_SOURCE_ORDER_SMOKE = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-source-union-v0-wrapper-parity-rw1-prune-smoke-current.json'
)

LEXICAL_METRICS = (
    'bm25_source_ms',
    'bm25_source_count',
    'bm25_order_count',
    'bm25_candidate_count',
    'bm25_touched_rows',
    'bm25_probe_score_evaluations',
    'bm25_discarded_probe_score_evaluations',
    'score_source_lexical_metadata_ms',
    'score_source_lexical_lookup_ms',
    'score_source_lexical_decode_ms',
    'score_source_lexical_dense_build_ms',
    'score_source_lexical_decode_alloc_ms',
    'score_source_lexical_decode_payload_copy_ms',
    'score_source_lexical_decode_posting_lists',
    'score_source_lexical_decode_postings',
    'score_source_lexical_decode_payload_bytes',
    'bm25_bound_skippable_probes',
    'bm25_bound_skippable_score_evaluations',
    'bm25_bound_tail_rows',
    'bm25_bound_cheap_safe_rows',
    'bm25_bound_cheap_threat_rows',
    'bm25_bound_vector_safe_rows',
    'bm25_bound_exact_safe_rows',
    'bm25_bound_exact_threat_rows',
    'bm25_bound_vector_upper_cache_hits',
    'bm25_bound_vector_upper_cache_misses',
    'bm25_bound_vector_upper_contiguous_ranges',
    'bm25_bound_vector_upper_prefetch_ms',
    'bm25_bound_vector_upper_prefetch_batches',
    'bm25_bound_vector_upper_prefetch_rows',
    'bm25_bound_vector_upper_prefetch_range_reads',
    'source_union_probe_bound_checked_rows',
    'source_union_probe_bound_skipped_rows',
    'source_union_probe_bound_ms',
    'score_source_lexical_block_upper_source_order_checked_rows',
    'score_source_lexical_block_upper_source_order_pruned_rows',
    'union_candidate_count',
    'exact_rerank_count',
    'exact_score_evaluations',
    'vector_source_ms',
)

DERIVED_METRICS = (
    'lexical_decode_payload_mib',
    'lexical_payload_bytes_per_posting',
    'bm25_touched_ratio',
    'bm25_order_ratio',
    'bm25_source_share',
    'bound_safe_rows',
    'bound_threat_rows',
    'bound_probe_skip_ratio',
    'source_order_prune_ratio',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render the BM25VR2 lexical acceleration baseline report.',
    )
    parser.add_argument('--q100', type=Path, default=DEFAULT_Q100)
    parser.add_argument('--q300', type=Path, default=DEFAULT_Q300)
    parser.add_argument('--c-diag', type=Path, default=DEFAULT_C_DIAG)
    parser.add_argument(
        '--source-order-smoke',
        type=Path,
        default=DEFAULT_SOURCE_ORDER_SMOKE,
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--summary-output', type=Path, default=DEFAULT_SUMMARY)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'expected JSON object: {path}')
    return payload


def number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        result = float(value)
        if math.isfinite(result):
            return result
    return None


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


def median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    raw_index = (len(ordered) - 1) * percent
    lower = math.floor(raw_index)
    upper = math.ceil(raw_index)
    if lower == upper:
        return float(ordered[lower])
    fraction = raw_index - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def fmt(value: Any, digits: int = 3) -> str:
    numeric = number(value)
    if numeric is None:
        return 'n/a'
    return f'{numeric:.{digits}f}'


def get_metric(summary: dict[str, Any], key: str) -> float | None:
    value = number(summary.get(key))
    if value is not None:
        return value
    # Some PostgreSQL column aliases are truncated at NAMEDATALEN. Use a
    # strict prefix fallback only for long diagnostic keys.
    if len(key) < 56:
        return None
    prefix = key[:56]
    matches = [
        number(value)
        for name, value in summary.items()
        if name.startswith(prefix) and number(value) is not None
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def source_summary(row: dict[str, Any]) -> dict[str, Any]:
    source = row.get('c_source_union') or {}
    if not isinstance(source, dict):
        return {}
    summary = source.get('source_summary') or {}
    if not isinstance(summary, dict):
        return {}
    return summary


def row_metric(row: dict[str, Any], key: str) -> float | None:
    return get_metric(source_summary(row), key)


def divide(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0.0:
        return None
    return numerator / denominator


def derived_metric(row: dict[str, Any], key: str) -> float | None:
    docs_limit = number((row.get('parameters') or {}).get('docs_limit'))
    bm25_source_count = row_metric(row, 'bm25_source_count')
    postings = row_metric(row, 'score_source_lexical_decode_postings')
    payload_bytes = row_metric(row, 'score_source_lexical_decode_payload_bytes')
    bm25_ms = row_metric(row, 'bm25_source_ms')
    vector_ms = row_metric(row, 'vector_source_ms')
    order_count = row_metric(row, 'bm25_order_count')
    touched_rows = row_metric(row, 'bm25_touched_rows')
    if docs_limit is None:
        docs_limit = bm25_source_count
    if key == 'lexical_decode_payload_mib':
        return divide(payload_bytes, 1024.0 * 1024.0)
    if key == 'lexical_payload_bytes_per_posting':
        return divide(payload_bytes, postings)
    if key == 'bm25_touched_ratio':
        return divide(touched_rows, docs_limit)
    if key == 'bm25_order_ratio':
        return divide(order_count, docs_limit)
    if key == 'bm25_source_share':
        source_total = None
        if bm25_ms is not None and vector_ms is not None:
            source_total = bm25_ms + vector_ms
        return divide(bm25_ms, source_total)
    if key == 'bound_safe_rows':
        values = [
            row_metric(row, 'bm25_bound_cheap_safe_rows'),
            row_metric(row, 'bm25_bound_vector_safe_rows'),
            row_metric(row, 'bm25_bound_exact_safe_rows'),
        ]
        if any(value is None for value in values):
            return None
        return float(sum(value or 0.0 for value in values))
    if key == 'bound_threat_rows':
        values = [
            row_metric(row, 'bm25_bound_cheap_threat_rows'),
            row_metric(row, 'bm25_bound_exact_threat_rows'),
        ]
        if any(value is None for value in values):
            return None
        return float(sum(value or 0.0 for value in values))
    if key == 'bound_probe_skip_ratio':
        skipped = row_metric(row, 'source_union_probe_bound_skipped_rows')
        checked = row_metric(row, 'source_union_probe_bound_checked_rows')
        return divide(skipped, checked)
    if key == 'source_order_prune_ratio':
        pruned = row_metric(
            row,
            'score_source_lexical_block_upper_source_order_pruned_rows',
        )
        checked = row_metric(
            row,
            'score_source_lexical_block_upper_source_order_checked_rows',
        )
        return divide(pruned, checked)
    raise KeyError(key)


def metric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for row in rows:
        value = (
            derived_metric(row, key)
            if key in DERIVED_METRICS
            else row_metric(row, key)
        )
        if value is not None:
            values.append(value)
    return values


def stats(values: list[float]) -> dict[str, float | None]:
    return {
        'mean': mean(values),
        'median': median(values),
        'p95': percentile(values, 0.95),
        'max': max(values) if values else None,
        'count': float(len(values)),
    }


def gate_summary(payload: dict[str, Any]) -> dict[str, Any]:
    results = payload.get('results')
    if not isinstance(results, list):
        raise ValueError('parity payload is missing results')
    parameters = payload.get('parameters') or {}
    if not isinstance(parameters, dict):
        parameters = {}
    enriched_rows = []
    for row in results:
        if not isinstance(row, dict):
            continue
        row_copy = dict(row)
        row_copy['parameters'] = parameters
        enriched_rows.append(row_copy)

    all_metric_names = LEXICAL_METRICS + DERIVED_METRICS
    metrics = {
        key: stats(metric_values(enriched_rows, key))
        for key in all_metric_names
    }

    dataset_rows = {}
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in enriched_rows:
        dataset = str(row.get('dataset') or 'unknown')
        by_dataset.setdefault(dataset, []).append(row)
    for dataset, rows in sorted(by_dataset.items()):
        dataset_rows[dataset] = {
            'queries': len(rows),
            'mean_bm25_source_ms': mean(metric_values(rows, 'bm25_source_ms')),
            'p95_bm25_source_ms': percentile(
                metric_values(rows, 'bm25_source_ms'),
                0.95,
            ),
            'mean_bm25_touched_rows': mean(
                metric_values(rows, 'bm25_touched_rows')
            ),
            'mean_bm25_touched_ratio': mean(
                metric_values(rows, 'bm25_touched_ratio')
            ),
            'mean_decode_postings': mean(
                metric_values(rows, 'score_source_lexical_decode_postings')
            ),
            'mean_decode_payload_mib': mean(
                metric_values(rows, 'lexical_decode_payload_mib')
            ),
            'mean_decode_ms': mean(
                metric_values(rows, 'score_source_lexical_decode_ms')
            ),
            'mean_dense_build_ms': mean(
                metric_values(rows, 'score_source_lexical_dense_build_ms')
            ),
            'mean_source_order_pruned_rows': mean(metric_values(
                rows,
                'score_source_lexical_block_upper_source_order_pruned_rows',
            )),
            'mean_source_order_prune_ratio': mean(
                metric_values(rows, 'source_order_prune_ratio')
            ),
            'mean_union_candidates': mean(
                metric_values(rows, 'union_candidate_count')
            ),
            'mean_bound_safe_rows': mean(metric_values(rows, 'bound_safe_rows')),
            'mean_bound_threat_rows': mean(
                metric_values(rows, 'bound_threat_rows')
            ),
        }

    summary = payload.get('summary') or {}
    if not isinstance(summary, dict):
        summary = {}
    return {
        'summary': summary,
        'parameters': parameters,
        'metrics': metrics,
        'datasets': dataset_rows,
    }


def render_gate_metrics(name: str, gate: dict[str, Any]) -> str:
    summary = gate['summary']
    metrics = gate['metrics']
    rows = [
        f'| {name} queries | `{summary.get("completed_queries")}` |',
        f'| {name} failures | `{summary.get("failure_count")}` |',
        (
            f'| {name} C/exact set overlap | '
            f'`{fmt(summary.get("mean_overlap_c_vs_exact"), 6)}` |'
        ),
        (
            f'| {name} mean C union candidates | '
            f'`{fmt(summary.get("mean_c_union_candidate_count"), 3)}` |'
        ),
        (
            f'| {name} mean BM25 source ms | '
            f'`{fmt(metrics["bm25_source_ms"]["mean"], 3)}` |'
        ),
        (
            f'| {name} p95 BM25 source ms | '
            f'`{fmt(metrics["bm25_source_ms"]["p95"], 3)}` |'
        ),
        (
            f'| {name} mean BM25 touched rows | '
            f'`{fmt(metrics["bm25_touched_rows"]["mean"], 1)}` |'
        ),
        (
            f'| {name} mean touched ratio | '
            f'`{fmt(metrics["bm25_touched_ratio"]["mean"], 4)}` |'
        ),
        (
            f'| {name} mean decoded postings | '
            f'`{fmt(metrics["score_source_lexical_decode_postings"]["mean"], 1)}` |'
        ),
        (
            f'| {name} mean decode payload MiB | '
            f'`{fmt(metrics["lexical_decode_payload_mib"]["mean"], 3)}` |'
        ),
        (
            f'| {name} mean lexical decode ms | '
            f'`{fmt(metrics["score_source_lexical_decode_ms"]["mean"], 3)}` |'
        ),
        (
            f'| {name} mean dense build ms | '
            f'`{fmt(metrics["score_source_lexical_dense_build_ms"]["mean"], 3)}` |'
        ),
        (
            f'| {name} mean bound safe rows | '
            f'`{fmt(metrics["bound_safe_rows"]["mean"], 1)}` |'
        ),
        (
            f'| {name} mean bound threat rows | '
            f'`{fmt(metrics["bound_threat_rows"]["mean"], 1)}` |'
        ),
        (
            f'| {name} mean source-order pruned rows | '
            f'`{fmt(metrics["score_source_lexical_block_upper_source_order_pruned_rows"]["mean"], 1)}` |'
        ),
        (
            f'| {name} mean source-order prune ratio | '
            f'`{fmt(metrics["source_order_prune_ratio"]["mean"], 4)}` |'
        ),
    ]
    return '\n'.join(rows)


def render_dataset_table(gate: dict[str, Any], limit: int = 15) -> str:
    datasets = sorted(
        gate['datasets'].items(),
        key=lambda item: item[1]['mean_decode_postings'] or 0.0,
        reverse=True,
    )
    lines = [
        '| Dataset | Queries | BM25 ms | Touched rows | Touched ratio | '
        'Decoded postings | Decode MiB | Decode ms | Dense ms | '
        'Source-order pruned | Prune ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for dataset, row in datasets[:limit]:
        lines.append(
            f'| `{dataset}` | `{row["queries"]}` | '
            f'`{fmt(row["mean_bm25_source_ms"])}` | '
            f'`{fmt(row["mean_bm25_touched_rows"], 1)}` | '
            f'`{fmt(row["mean_bm25_touched_ratio"], 4)}` | '
            f'`{fmt(row["mean_decode_postings"], 1)}` | '
            f'`{fmt(row["mean_decode_payload_mib"])}` | '
            f'`{fmt(row["mean_decode_ms"])}` | '
            f'`{fmt(row["mean_dense_build_ms"])}` | '
            f'`{fmt(row["mean_source_order_pruned_rows"], 1)}` | '
            f'`{fmt(row["mean_source_order_prune_ratio"], 4)}` |'
        )
    return '\n'.join(lines)


def render_c_diag_section(payload: dict[str, Any] | None) -> str:
    if payload is None:
        return (
            'No standalone C lexical-row diagnostic artifact was available for '
            'this report.'
        )
    config = payload.get('config') or {}
    quality = payload.get('quality') or {}
    block_upper = payload.get('block_upper') or {}
    timing = payload.get('timing') or {}
    source_counts = block_upper.get('source_counts') or {}
    if isinstance(source_counts, dict):
        source_summary = ', '.join(
            f'{name}={count}'
            for name, count in sorted(source_counts.items())
        )
    else:
        source_summary = 'n/a'
    return '\n'.join([
        (
            'The standalone `bm25v_lexical_row_diag.c` reader now accepts an '
            'optional `block_rows` argument. It reads generation-owned '
            '`BM25RW1` block-upper metadata when available, and falls back to '
            'computed bounds for older segments or non-matching block sizes.'
        ),
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f'| Fixture docs | `{config.get("docs")}` |',
        f'| Query count | `{quality.get("query_count")}` |',
        f'| k | `{config.get("k")}` |',
        f'| Block rows | `{config.get("block_rows")}` |',
        f'| Block upper source counts | `{source_summary}` |',
        f'| Top-k mismatches | `{quality.get("mismatch_count")}` |',
        (
            f'| Block bound violations | '
            f'`{quality.get("block_bound_violation_count")}` |'
        ),
        (
            f'| Max score absolute error | '
            f'`{fmt(quality.get("max_score_abs_error"), 9)}` |'
        ),
        (
            f'| Mean C process ms | '
            f'`{fmt(timing.get("mean_c_process_ms"), 3)}` |'
        ),
        (
            f'| Mean matched postings | '
            f'`{fmt(block_upper.get("mean_matched_postings"), 1)}` |'
        ),
        (
            f'| Mean block refs | '
            f'`{fmt(block_upper.get("mean_block_refs"), 1)}` |'
        ),
        (
            f'| Mean skippable blocks | '
            f'`{fmt(block_upper.get("mean_skippable_blocks"), 1)}` |'
        ),
        (
            f'| Mean skippable rows | '
            f'`{fmt(block_upper.get("mean_skippable_rows"), 1)}` |'
        ),
        '',
        (
            'Interpretation: the bound is safe on the fixture, and small '
            'blocks expose some lexical-only skip headroom. This checkpoint '
            'moves the diagnostic bound source into generation-owned metadata; '
            'the PostgreSQL source-union diagnostic now also reads `BM25RW1` '
            'and uses query-active block-upper metadata for certified '
            'source-order pruning. Final ranking still comes from exact '
            'rerank.'
        ),
    ])


def render_source_order_smoke_section(payload: dict[str, Any] | None) -> str:
    if payload is None:
        return (
            'No PostgreSQL source-order pruning smoke artifact was available '
            'for this report.'
        )
    gate = gate_summary(payload)
    summary = gate['summary']
    metrics = gate['metrics']
    return '\n'.join([
        (
            'The PostgreSQL source-union wrapper smoke validates the new '
            '`BM25RW1` source-order pruning counters on a small scifact '
            'fixture. It is a schema/correctness smoke, not a replacement for '
            'the full q100/q300 gate.'
        ),
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f'| Completed queries | `{summary.get("completed_queries")}` |',
        f'| Failures | `{summary.get("failure_count")}` |',
        (
            f'| C/exact set overlap | '
            f'`{fmt(summary.get("mean_overlap_c_vs_exact"), 6)}` |'
        ),
        (
            f'| Mean checked rows | '
            f'`{fmt(metrics["score_source_lexical_block_upper_source_order_checked_rows"]["mean"], 1)}` |'
        ),
        (
            f'| Mean pruned rows | '
            f'`{fmt(metrics["score_source_lexical_block_upper_source_order_pruned_rows"]["mean"], 1)}` |'
        ),
        (
            f'| Mean prune ratio | '
            f'`{fmt(metrics["source_order_prune_ratio"]["mean"], 4)}` |'
        ),
    ])


def render_report(
    q100: dict[str, Any],
    q300: dict[str, Any],
    c_diag: dict[str, Any] | None,
    source_order_smoke: dict[str, Any] | None,
    summary_output: Path,
) -> str:
    q300_metrics = q300['metrics']
    touch_ratio = q300_metrics['bm25_touched_ratio']['mean']
    decode_postings = q300_metrics[
        'score_source_lexical_decode_postings'
    ]['mean']
    c_diag_section = render_c_diag_section(c_diag)
    smoke_section = render_source_order_smoke_section(source_order_smoke)
    return f"""# BM25VR2 Lexical Acceleration Report

Generated at: `{datetime.now(timezone.utc).isoformat()}`

## Decision

BM25VR2 lexical acceleration is now in the baseline-gate stage.

The current product-shaped BM25v wrapper remains correctness-safe: q100 and
q300 both preserve exact fused top-k set parity. The lexical source is also now
measured separately enough to justify the next C-level increment.

The key observation is that BM25VR2 still starts from a full query-postings
decode plus dense-score build. On q300 it touches
`{fmt(touch_ratio, 4)}` of the 5k evaluation window on average and decodes
about `{fmt(decode_postings, 1)}` postings per query. `BM25RW1` now provides the
first certified source-order pruning step, but the deeper remaining target is
to avoid posting decode and dense-score materialization before source-order
heap construction.

## Wrapper Correctness And Lexical Work

| Metric | Value |
| --- | ---: |
{render_gate_metrics('q100', q100)}
{render_gate_metrics('q300', q300)}

## Dataset Pressure Ranking

The table ranks q300 datasets by decoded lexical postings per query.

{render_dataset_table(q300)}

## Standalone C Block-Upper Diagnostic

{c_diag_section}

## PostgreSQL Source-Order Pruning Smoke

{smoke_section}

## Current BM25VR2 Shape

- `BM25VR2` already provides generation-owned lexical row/postings metadata.
- The wrapper uses `BM25VP1` and `BM25VR2` through `source_aware_verify`.
- Final ranking remains exact fused rerank, so BM25VR2 acceleration must only
  prune work that is certified below the current top-k threshold.
- Existing BM25-bound counters report verification work after candidate
  materialization. `BM25RW1` now adds source-order pruning telemetry, but it
  still runs after postings have been decoded into the dense lexical row source.

## Phase 6 Next C Increment

The standalone C diagnostic and PostgreSQL source-union diagnostic now have a
generation-owned block metadata source, and the source-union path uses it as a
certified source-order pruning input. The next implementation should move the
same bound shape earlier into the lexical decode/source construction path:

1. Use block upper values only as certified pruning metadata; exact rerank
   remains the only scoring truth.
2. Record telemetry for blocks opened, blocks skipped, postings decoded, dense
   rows materialized, source-order pruned rows, and lexical-source latency.
3. Run q100 wrapper parity first. Only run q300 after q100 remains exact.

This report still does not mark Phase 6 complete. It locks the source-order
pruning checkpoint and identifies deeper decode-time pruning as the next
integration point.

## Acceptance Boundary

| Requirement | Status |
| --- | --- |
| q100/q300 exact top-k set parity | Done in current wrapper artifacts. |
| Lexical telemetry baseline | Done in this report and machine summary. |
| Block-max/WAND C diagnostic | Started with standalone `BM25VR2` block-upper telemetry. |
| Generation-owned block metadata | Done for standalone and PostgreSQL source-union diagnostics through `BM25RW1`. |
| Safe source-order pruning | Started with `BM25RW1` certified block upper metadata. |
| Safe pruning before dense materialization | Not started. |
| BM25 main benchmark regression | Required only after C/SQL/AM changes. |

Machine-readable summary: `{summary_output}`
"""


def main() -> int:
    args = parse_args()
    q100_payload = read_json(args.q100)
    q300_payload = read_json(args.q300)
    c_diag_payload = read_json(args.c_diag) if args.c_diag.exists() else None
    source_order_smoke_payload = (
        read_json(args.source_order_smoke)
        if args.source_order_smoke.exists()
        else None
    )
    q100 = gate_summary(q100_payload)
    q300 = gate_summary(q300_payload)
    summary = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'q100': q100,
        'q300': q300,
        'c_diag': c_diag_payload,
        'source_order_smoke': source_order_smoke_payload,
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    report = render_report(
        q100,
        q300,
        c_diag_payload,
        source_order_smoke_payload,
        args.summary_output,
    )
    args.output.write_text(report, encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
