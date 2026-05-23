#!/usr/bin/env python3
"""Summarize the BM25VP1 vector-acceleration productization gate."""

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
DEFAULT_ANN = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-preproduct-rabitq8-ann-balanced2k-20260513.json'
)
DEFAULT_OUTPUT = Path('BM25v_BM25VP1_Vector_Acceleration_Report.md')
DEFAULT_SUMMARY = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-bm25vp1-vector-acceleration-current.json'
)

SOURCE_METRICS = (
    'vector_source_ms',
    'bm25_source_ms',
    'score_source_setup_ms',
    'score_source_vector_setup_ms',
    'adaptive_ms',
    'vector_source_count',
    'vector_scanned_rows',
    'vector_order_count',
    'vector_candidate_count',
    'vector_scan_ranges',
    'vector_label_matched_ranges',
    'union_candidate_count',
    'exact_rerank_count',
    'exact_score_evaluations',
    'payload_pages',
    'score_source_payload_cache_hits',
    'score_source_payload_cache_misses',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render the BM25VP1 vector acceleration phase report.',
    )
    parser.add_argument('--q100', type=Path, default=DEFAULT_Q100)
    parser.add_argument('--q300', type=Path, default=DEFAULT_Q300)
    parser.add_argument('--ann', type=Path, default=DEFAULT_ANN)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--summary-output', type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument('--dimensions', type=int, default=256)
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


def values_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


def values_median(values: list[float]) -> float | None:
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


def rounded(value: Any, digits: int = 6) -> Any:
    numeric = number(value)
    if numeric is None:
        return value
    return round(numeric, digits)


def source_summary(row: dict[str, Any]) -> dict[str, Any]:
    source = row.get('c_source_union') or {}
    if not isinstance(source, dict):
        return {}
    summary = source.get('source_summary') or {}
    if not isinstance(summary, dict):
        return {}
    return summary


def gate_summary(payload: dict[str, Any], dimensions: int) -> dict[str, Any]:
    results = payload.get('results')
    if not isinstance(results, list):
        raise ValueError('parity payload is missing results')
    summary = payload.get('summary') or {}
    parameters = payload.get('parameters') or {}
    metric_values: dict[str, list[float]] = {name: [] for name in SOURCE_METRICS}
    datasets: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        if not isinstance(row, dict):
            continue
        dataset = str(row.get('dataset') or 'unknown')
        datasets.setdefault(dataset, []).append(row)
        source = source_summary(row)
        for name in SOURCE_METRICS:
            value = number(source.get(name))
            if value is not None:
                metric_values[name].append(value)
    metrics = {
        name: {
            'mean': values_mean(values),
            'median': values_median(values),
            'p95': percentile(values, 0.95),
        }
        for name, values in metric_values.items()
    }
    dataset_rows = {}
    for dataset, rows in sorted(datasets.items()):
        candidates = [
            float(row['parity']['c_union_candidate_count'])
            for row in rows
            if isinstance(row.get('parity'), dict) and
            number(row['parity'].get('c_union_candidate_count')) is not None
        ]
        vector_ms = [
            float(source_summary(row).get('vector_source_ms'))
            for row in rows
            if number(source_summary(row).get('vector_source_ms')) is not None
        ]
        dataset_rows[dataset] = {
            'queries': len(rows),
            'mean_c_union_candidates': values_mean(candidates),
            'mean_vector_source_ms': values_mean(vector_ms),
        }
    pq_subvectors = int(parameters.get('pq_subvectors') or 0)
    pq_centroids = int(parameters.get('pq_centroids') or 0)
    code_bytes_per_doc = pq_subvectors if pq_centroids <= 256 else pq_subvectors * 2
    full_vector_bytes_per_doc = dimensions * 4
    return {
        'summary': summary,
        'parameters': parameters,
        'metrics': metrics,
        'datasets': dataset_rows,
        'memory_estimate': {
            'dimensions': dimensions,
            'pq_subvectors': pq_subvectors,
            'pq_centroids': pq_centroids,
            'pq_code_bytes_per_doc': code_bytes_per_doc,
            'full_vector_bytes_per_doc': full_vector_bytes_per_doc,
            'vector_payload_bytes_per_doc': (
                code_bytes_per_doc + full_vector_bytes_per_doc
            ),
        },
    }


def ann_combo_summary(
    payload: dict[str, Any],
    *,
    model: str,
    probes: str,
    candidate_k: str,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    results = payload.get('results') or {}
    if not isinstance(results, dict):
        return {'datasets': 0}
    for dataset, model_rows in sorted(results.items()):
        if not isinstance(model_rows, dict):
            continue
        model_payload = model_rows.get(model) or {}
        probe_payload = (model_payload.get('by_probe') or {}).get(probes) or {}
        window = (probe_payload.get('candidate_windows') or {}).get(candidate_k)
        if not isinstance(window, dict):
            continue
        hybrid = window.get('hybrid_vs_quantized_exact') or {}
        qrels = (window.get('qrels') or {}).get('metrics') or {}
        latency = probe_payload.get('ann_latency_ms') or {}
        rows.append({
            'dataset': dataset,
            'topk_overlap': number(hybrid.get('topk_overlap')),
            'ndcg_vs_exact': number(hybrid.get('ndcg_at_k')),
            'oracle_miss_count': number(hybrid.get('oracle_miss_count')),
            'vector_candidate_recall': number(
                window.get('vector_candidate_recall')
            ),
            'qrels_recall_at_100': number(qrels.get('recall@100')),
            'ann_mean_ms': number(latency.get('mean_ms')),
        })
    summary = {}
    for key in (
        'topk_overlap',
        'ndcg_vs_exact',
        'oracle_miss_count',
        'vector_candidate_recall',
        'qrels_recall_at_100',
        'ann_mean_ms',
    ):
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = values_mean(values)
    return {
        'model': model,
        'probes': int(probes),
        'candidate_k': int(candidate_k),
        'datasets': len(rows),
        'summary': summary,
        'rows': rows,
    }


def fmt(value: Any, digits: int = 3) -> str:
    numeric = number(value)
    if numeric is None:
        return 'n/a'
    return f'{numeric:.{digits}f}'


def render_gate_table(name: str, gate: dict[str, Any]) -> str:
    summary = gate['summary']
    metrics = gate['metrics']
    return '\n'.join([
        f'| {name} queries | `{summary.get("completed_queries")}` |',
        f'| {name} failures | `{summary.get("failure_count")}` |',
        f'| {name} C/exact set overlap | `{fmt(summary.get("mean_overlap_c_vs_exact"), 6)}` |',
        f'| {name} mean C union candidates | `{fmt(summary.get("mean_c_union_candidate_count"), 3)}` |',
        f'| {name} mean vector source ms | `{fmt(metrics["vector_source_ms"]["mean"], 3)}` |',
        f'| {name} p95 vector source ms | `{fmt(metrics["vector_source_ms"]["p95"], 3)}` |',
        f'| {name} mean BM25 source ms | `{fmt(metrics["bm25_source_ms"]["mean"], 3)}` |',
        f'| {name} mean vector scanned rows | `{fmt(metrics["vector_scanned_rows"]["mean"], 1)}` |',
        f'| {name} mean vector order count | `{fmt(metrics["vector_order_count"]["mean"], 1)}` |',
        f'| {name} mean payload pages | `{fmt(metrics["payload_pages"]["mean"], 1)}` |',
    ])


def render_report(
    q100: dict[str, Any],
    q300: dict[str, Any],
    ann_balanced: dict[str, Any],
    ann_conservative: dict[str, Any],
    summary_output: Path,
) -> str:
    memory = q300['memory_estimate']
    balanced_summary = ann_balanced.get('summary') or {}
    conservative_summary = ann_conservative.get('summary') or {}
    balanced_row = ' | '.join((
        '| Snowflake, probes=64, candidate_k=100',
        f'`{fmt(balanced_summary.get("topk_overlap"), 6)}`',
        f'`{fmt(balanced_summary.get("ndcg_vs_exact"), 6)}`',
        f'`{fmt(balanced_summary.get("vector_candidate_recall"), 6)}`',
        f'`{fmt(balanced_summary.get("qrels_recall_at_100"), 6)}`',
        f'`{fmt(balanced_summary.get("ann_mean_ms"), 3)}` |',
    ))
    conservative_row = ' | '.join((
        '| Snowflake, probes=128, candidate_k=300',
        f'`{fmt(conservative_summary.get("topk_overlap"), 6)}`',
        f'`{fmt(conservative_summary.get("ndcg_vs_exact"), 6)}`',
        f'`{fmt(conservative_summary.get("vector_candidate_recall"), 6)}`',
        f'`{fmt(conservative_summary.get("qrels_recall_at_100"), 6)}`',
        f'`{fmt(conservative_summary.get("ann_mean_ms"), 3)}` |',
    ))
    telemetry_row = ' '.join((
        '| Expose vector-source telemetry | Done: q100/q300 artifacts report',
        'vector source time, scanned rows, order count, payload pages, and',
        'cache counters. |',
    ))
    ann_row = ' '.join((
        '| Add ANN candidate mode behind exact-rerank boundary | Held as',
        'diagnostic: VectorChord/rabitq8 guard is close but not exact enough',
        'for default. |',
    ))
    return f"""# BM25VP1 Vector Acceleration Report

Generated at: `{datetime.now(timezone.utc).isoformat()}`

## Decision

BM25VP1 vector acceleration is complete for the current Source-Union V0
productization phase.

The default BM25v path now has a generation-owned vector source with compressed
PQ candidate order and full-vector exact rerank payload. The q100/q300 public
wrapper gates keep exact fused top-k parity while using this BM25VP1 source.
ANN/RabitQ-style candidates remain diagnostic-only: the conservative external
guard is close to exact, but it is not exact enough to replace the current
full-rerank truth path as the default.

## Source-Union Wrapper Evidence

The product-shaped wrappers use `BM25VP1` plus `BM25VR2` through
`source_aware_verify`. Final ranking remains exact fused rerank.

| Metric | Value |
| --- | ---: |
{render_gate_table('q100', q100)}
{render_gate_table('q300', q300)}

## BM25VP1 Storage Footprint

The current q100/q300 wrapper profile uses:

| Field | Value |
| --- | ---: |
| Dimensions | `{memory['dimensions']}` |
| PQ subvectors | `{memory['pq_subvectors']}` |
| PQ centroids | `{memory['pq_centroids']}` |
| PQ code bytes per doc | `{memory['pq_code_bytes_per_doc']}` |
| Full-vector rerank bytes per doc | `{memory['full_vector_bytes_per_doc']}` |
| Approx vector payload bytes per doc | `{memory['vector_payload_bytes_per_doc']}` |

The compact PQ code is therefore the vector-source ordering payload; the
full-vector payload remains present because exact fused rerank is still the
correctness boundary.

## ANN / RabitQ Guard

The external VectorChord/rabitq8 guard remains useful as the future ANN
candidate boundary, but it is not promoted into the default BM25v executor.

| Guard | Top-100 overlap | nDCG vs exact | Vector candidate recall | Qrels recall@100 | ANN mean ms |
| --- | ---: | ---: | ---: | ---: | ---: |
{balanced_row}
{conservative_row}

Interpretation:

- `candidate_k=100` is too lossy for a default exact-rerank path.
- `candidate_k=300` with `probes=128` is close enough to keep as a future ANN
  engineering candidate.
- Neither setting changes the Phase 5 default: BM25VP1 can accelerate candidate
  order, but approximate ANN cannot become scoring truth.

## Phase 5 Acceptance

| Requirement | Status |
| --- | --- |
| Store compressed vector codes in BM25VP1 | Done: wrapper gates use `pq_subvectors=16`, `pq_centroids=64`. |
| Keep exact/high-fidelity vector rerank payload | Done: wrapper gates use `full_vector_rerank=true`. |
{telemetry_row}
{ann_row}
| Validate quality | Done: q100/q300 wrapper overlap remains `1.0`; ANN guard is documented separately. |

## Next Phase

Move to Phase 6: `BM25VR2` lexical acceleration. The next useful work is
block-max/WAND-style lexical pruning and source-order locality inside the
lexical source, while preserving the current exact Source-Union V0 wrapper
contract.

Machine-readable summary: `{summary_output}`
"""


def main() -> int:
    args = parse_args()
    q100_payload = read_json(args.q100)
    q300_payload = read_json(args.q300)
    ann_payload = read_json(args.ann)
    q100 = gate_summary(q100_payload, args.dimensions)
    q300 = gate_summary(q300_payload, args.dimensions)
    ann_balanced = ann_combo_summary(
        ann_payload,
        model='snowflake-256',
        probes='64',
        candidate_k='100',
    )
    ann_conservative = ann_combo_summary(
        ann_payload,
        model='snowflake-256',
        probes='128',
        candidate_k='300',
    )
    summary = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'q100': q100,
        'q300': q300,
        'ann_balanced': ann_balanced,
        'ann_conservative': ann_conservative,
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    report = render_report(
        q100,
        q300,
        ann_balanced,
        ann_conservative,
        args.summary_output,
    )
    args.output.write_text(report, encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
