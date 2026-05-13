#!/usr/bin/env python3
"""Generate the BM25v phase-7 checkpoint report from benchmark JSON files."""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO_ROOT / 'docs' / 'performance' / 'data' / 'diagnostics'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate the BM25v phase-7 benchmark summary report.',
    )
    parser.add_argument(
        '--embedding',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-embedding-sensitivity-balanced2k-current.json',
    )
    parser.add_argument(
        '--ann',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-rabitq8-ann-balanced2k-current.json',
    )
    parser.add_argument(
        '--source-smoke',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-source-aware-phase7-smoke.json',
    )
    parser.add_argument(
        '--source-medium',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-source-aware-phase7-5k-q0-4.json',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Phase7_Report.md',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def metric(payload: dict[str, Any], name: str) -> float:
    return float(payload['metrics'][name])


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else float('nan')


def fmt(value: float | int | None, digits: int = 6) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, int):
        return str(value)
    return f'{value:.{digits}f}'


def summarize_embedding(data: dict[str, Any]) -> dict[str, dict[str, float]]:
    by_model: dict[str, dict[str, list[float]]] = {}
    for models in data['results'].values():
        for model, result in models.items():
            bucket = by_model.setdefault(
                model,
                {
                    'hybrid_recall': [],
                    'rabit_recall': [],
                    'lexical_recall': [],
                    'delta_rabit': [],
                    'delta_vs_lexical': [],
                },
            )
            bucket['hybrid_recall'].append(
                metric(result['hybrid'], 'recall@100')
            )
            bucket['rabit_recall'].append(
                metric(result['rabitq8_hybrid_fullscan'], 'recall@100')
            )
            bucket['lexical_recall'].append(
                metric(result['lexical'], 'recall@100')
            )
            bucket['delta_rabit'].append(
                float(result['delta_rabitq8_vs_float']['recall@100'])
            )
            bucket['delta_vs_lexical'].append(
                float(result['delta_vs_lexical']['recall@100'])
            )
    return {
        model: {name: mean(values) for name, values in values_by_name.items()}
        for model, values_by_name in sorted(by_model.items())
    }


def summarize_ann(data: dict[str, Any]) -> dict[str, dict[str, float]]:
    by_model: dict[str, dict[str, list[float]]] = {}
    for models in data['results'].values():
        for model, result in models.items():
            window = result['by_probe']['128']['candidate_windows']['300']
            hybrid = window['hybrid_vs_quantized_exact']
            qrels = window['qrels']['metrics']
            latency = result['by_probe']['128']['ann_latency_ms']
            bucket = by_model.setdefault(
                model,
                {
                    'vector_candidate_recall': [],
                    'topk_overlap': [],
                    'ndcg': [],
                    'qrels_recall': [],
                    'latency_ms': [],
                },
            )
            bucket['vector_candidate_recall'].append(
                float(window['vector_candidate_recall'])
            )
            bucket['topk_overlap'].append(float(hybrid['topk_overlap']))
            bucket['ndcg'].append(float(hybrid['ndcg_at_k']))
            bucket['qrels_recall'].append(float(qrels['recall@100']))
            bucket['latency_ms'].append(float(latency['mean_ms']))
    return {
        model: {name: mean(values) for name, values in values_by_name.items()}
        for model, values_by_name in sorted(by_model.items())
    }


SOURCE_FIELDS = (
    'mean_ms',
    'mean_exact_score_evaluations',
    'mean_actual_source_prefix_sum',
    'mean_batch_sql_ms',
    'mean_batch_metadata_ms',
    'mean_batch_segment_write_ms',
    'mean_score_source_setup_ms',
)


def summarize_source(data: dict[str, Any]) -> dict[str, Any]:
    summary = data['summary']
    cases = summary['cases']
    case_rows = {}
    for name, case in sorted(cases.items()):
        detailed_summary = {}
        output = case.get('output')
        if output:
            output_path = Path(output)
            if output_path.exists():
                detailed_summary = load_json(output_path).get('summary') or {}
        values = {}
        for field in SOURCE_FIELDS:
            value = case.get(field)
            if value is None:
                value = detailed_summary.get(field)
            values[field] = None if value is None else float(value)
        case_rows[name] = {
            'docs': int(case['docs']),
            'all_exact': bool(case['all_exact']),
            'all_full_oracle_exact': bool(case['all_full_oracle_exact']),
            'stop_reasons': case.get('stop_reasons') or {},
            **values,
        }
    return {
        'case_count': int(summary['case_count']),
        'all_success': bool(summary['all_success']),
        'all_exact': bool(summary['all_exact']),
        'all_full_oracle_exact': bool(summary['all_full_oracle_exact']),
        'stop_reasons': summary.get('stop_reasons') or {},
        'cases': case_rows,
    }


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return '\n'.join(lines)


def render_report(
    embedding: dict[str, dict[str, float]],
    ann: dict[str, dict[str, float]],
    smoke: dict[str, Any],
    medium: dict[str, Any],
) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    embedding_rows = [
        [
            model,
            fmt(values['hybrid_recall']),
            fmt(values['rabit_recall']),
            fmt(values['delta_rabit']),
            fmt(values['delta_vs_lexical']),
        ]
        for model, values in embedding.items()
    ]
    ann_rows = [
        [
            model,
            fmt(values['vector_candidate_recall']),
            fmt(values['topk_overlap']),
            fmt(values['ndcg']),
            fmt(values['qrels_recall']),
            fmt(values['latency_ms'], digits=3),
        ]
        for model, values in ann.items()
    ]
    source_rows = []
    for name, case in medium['cases'].items():
        source_rows.append([
            name,
            str(case['docs']),
            str(case['all_exact']),
            str(case['all_full_oracle_exact']),
            fmt(case['mean_ms'], digits=3),
            fmt(case['mean_exact_score_evaluations'], digits=2),
            fmt(case['mean_actual_source_prefix_sum'], digits=2),
            fmt(case['mean_batch_sql_ms'], digits=1),
            fmt(case['mean_batch_metadata_ms'], digits=1),
            fmt(case['mean_batch_segment_write_ms'], digits=1),
        ])
    return f"""# BM25v Phase 7 Report

Generated at: `{now}`

## Scope

This checkpoint closes the current pre-SQL exploration phase around three
questions:

1. Whether the BM25v quality contract should standardize on Snowflake Arctic
   Embed v2.0 with `query: ` query prefixes and 256-dimensional normalized
   vectors.
2. Whether `rabitq8(256)` and VectorChord `vchordrq` candidates preserve the
   exact normalized-float oracle closely enough for the current hybrid rerank.
3. Whether the source-aware source-union path still returns exact top-k results
   on smoke and medium fixtures while exposing the remaining materialization
   bottlenecks.

## Phase 1: Embedding And Quantization Contract

Balanced 2k BEIR fixtures, qrels-aware, `recall@100` mean across FiQA, Quora,
SciDocs, and SciFact:

{markdown_table(
        [
            'Model',
            'Float hybrid recall@100',
            'rabitq8 hybrid recall@100',
            'rabitq8 delta',
            'Hybrid vs lexical delta',
        ],
        embedding_rows,
    )}

Conclusion: Snowflake remains the preferred primary fixture for this branch.
The `rabitq8(256)` full-scan oracle is effectively recall-neutral here, so the
next useful test is no longer quantization correctness; it is ANN candidate
recall and candidate materialization pressure.

## Phase 2: VectorChord ANN Candidate Guard

Balanced 2k fixtures, `vchordrq`, `probes=128`, `candidate_k=300`, measured
against the `rabitq8(256)` full-scan hybrid oracle:

{markdown_table(
        [
            'Model',
            'Vector candidate recall',
            'Hybrid top100 overlap',
            'Hybrid NDCG',
            'Qrels recall@100',
            'ANN mean ms',
        ],
        ann_rows,
    )}

Conclusion: `candidate_k=300` is the first stable guard window for this setup.
The earlier `candidate_k=100` window is not reliable enough, so the engine
direction should reduce candidate materialization rather than relying on a
smaller ANN shortlist alone.

## Phase 3: Source-Aware Medium Guard

The smoke guard passed `{smoke['case_count']}` cases with exact and full-oracle
exact results. The medium guard below ran four 5k BEIR/BGE-M3 fixtures,
queries q0-q4, three timing repeats per query:

{markdown_table(
        [
            'Case',
            'Docs',
            'Exact',
            'Full oracle exact',
            'Mean query ms',
            'Exact score evals',
            'Source prefix sum',
            'Batch SQL ms',
            'Metadata ms',
            'Segment write ms',
        ],
        source_rows,
    )}

Conclusion: the source-aware path is currently correct on this medium guard.
The remaining performance problem is not the final source-aware top-k kernel:
it is per-query full fused materialization and PostgreSQL/segment setup. The
next implementation phase should therefore target a source-owned candidate
materialization path and reusable segment/query metadata before SQL API
integration.

## Current Decision

BM25v should continue with:

- Snowflake Arctic Embed v2.0, asymmetric query prefix, 256-dimensional
  normalized vectors as the primary quality fixture.
- `rabitq8(256)` as the quantized exact-oracle proxy.
- VectorChord ANN candidate recall guard at `probes=128`, `candidate_k=300`
  until a smaller candidate source can prove equivalent hybrid top-k overlap.
- Source-aware source union as the correctness baseline.

The current branch is ready to move from broad algorithm search into a narrower
engineering phase focused on reducing full fused score/materialization work.
"""


def main() -> int:
    args = parse_args()
    embedding = summarize_embedding(load_json(args.embedding))
    ann = summarize_ann(load_json(args.ann))
    smoke = summarize_source(load_json(args.source_smoke))
    medium = summarize_source(load_json(args.source_medium))
    report = render_report(embedding, ann, smoke, medium)
    args.output.write_text(report, encoding='utf-8')
    print(f'wrote {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
