#!/usr/bin/env python3
"""M1208 top3 posting-delta scale frontier.

M1207 showed that richer qrels-free observability does not close the damage
veto gap.  M1208 changes proposal shape instead: evaluate a small frontier of
BM25-top3 delta scales to determine whether CUB harm at scale 0.10 is
over-amplification or structural.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1187_context_candidate_delta_replay import ContextVariant
from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1190_qrels_free_risk_feature_gate import docs_and_rows_for_variant
from audit_m676_generated_posting_delta_feasibility import DeltaVariant
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows
from audit_m676_generated_posting_delta_feasibility import top_overlap
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1208_top3_scale_frontier_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate fixed top3 delta scale frontier.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--scales', default='0.025,0.05,0.075,0.10,0.125')
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def parse_floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(',') if item.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def variants(scales: list[float]) -> dict[str, ContextVariant]:
    out = {
        'top1_s0.10': ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=0.10,
                name='append8_s0.10_shared1',
                shared_boost=1.0,
            ),
            name='bm25_top_docs1_append8_s0.10_shared1',
            proposal_doc_count=1,
            proposal_source='bm25_top',
        ),
    }
    for scale in scales:
        key = f'top3_s{scale:.3f}'.rstrip('0').rstrip('.')
        out[key] = ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=scale,
                name=f'append8_s{scale:.3f}_shared1',
                shared_boost=1.0,
            ),
            name=f'bm25_top_docs3_append8_s{scale:.3f}_shared1',
            proposal_doc_count=3,
            proposal_source='bm25_top',
        )
    return out


def query_row(
    *,
    docs: list[str],
    metrics: dict[str, float],
    query_id: str,
    top95_overlap: float,
) -> dict[str, Any]:
    return {
        'event_count': 0,
        'gate_take': 1.0,
        'metrics': metrics,
        'query_id': query_id,
        'target_hit_at_100': 0.0,
        'top95_overlap': top95_overlap,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_query_rows(rows)
    summary['gate_take_rate'] = mean([
        float(row.get('gate_take', 0.0)) for row in rows
    ])
    return summary


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    variant_map: dict[str, ContextVariant],
) -> dict[str, Any]:
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=list(variant_map.values()),
    )
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    rows_by_source = {
        'baseline': [],
        **{name: [] for name in variant_map},
    }
    for query_id, context in prepared['contexts'].items():
        baseline_docs = context['baseline_docs']
        baseline_metrics = metrics_for_query(
            baseline_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        rows_by_source['baseline'].append(query_row(
            docs=baseline_docs,
            metrics=baseline_metrics,
            query_id=query_id,
            top95_overlap=1.0,
        ))
        for name, variant in variant_map.items():
            docs, _rows, _query = docs_and_rows_for_variant(
                conn,
                args=args,
                context=context,
                doc_atoms=doc_atoms,
                doc_ord_map_table=doc_ord_map_table,
                variant=variant,
            )
            if not docs:
                docs = baseline_docs
            metrics = metrics_for_query(
                docs,
                context['qrels'],
                candidate_k=args.candidate_k,
            )
            rows_by_source[name].append(query_row(
                docs=docs,
                metrics=metrics,
                query_id=query_id,
                top95_overlap=top_overlap(baseline_docs, docs, 95),
            ))
    baseline = summarize(rows_by_source['baseline'])
    sources = {}
    for name, rows in rows_by_source.items():
        if name == 'baseline':
            continue
        summary = summarize(rows)
        delta = metric_delta(baseline, summary)
        sources[name] = {
            'delta_vs_baseline': delta,
            'negative_metric_count': sum(
                1 for value in delta.values() if value < 0.0
            ),
            'score': score_delta(delta),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'dataset': dataset,
        'query_count': baseline['query_count'],
        'sources': sources,
    }


def aggregate(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(row['query_count'] for row in dataset_rows)
    names = sorted(dataset_rows[0]['sources'])
    baseline = {
        key: sum(
            row['baseline'][key] * row['query_count']
            for row in dataset_rows
        ) / total
        for key in METRIC_KEYS
    }
    baseline['query_count'] = total
    sources = {}
    for name in names:
        summary = {
            key: sum(
                row['sources'][name]['summary'][key] * row['query_count']
                for row in dataset_rows
            ) / total
            for key in METRIC_KEYS
        }
        summary['mean_top95_overlap'] = sum(
            row['sources'][name]['summary']['mean_top95_overlap']
            * row['query_count']
            for row in dataset_rows
        ) / total
        summary['query_count'] = total
        delta = metric_delta(baseline, summary)
        sources[name] = {
            'delta_vs_baseline': delta,
            'negative_metric_count': sum(
                1 for value in delta.values() if value < 0.0
            ),
            'score': score_delta(delta),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'sources': sources,
    }


def score_delta(values: dict[str, float]) -> float:
    score = (
        5.0 * values['recall_at_100']
        + 3.0 * values['map_at_100']
        + 2.0 * values['ndcg_at_10']
        + 2.0 * values['mrr_at_20']
        + values['candidate_upper_bound']
    )
    if values['candidate_upper_bound'] < 0.0:
        score -= 25.0 * abs(values['candidate_upper_bound'])
    return score


def fmt_delta(values: dict[str, float]) -> str:
    return (
        f'{values["recall_at_100"]:+.6f} | '
        f'{values["map_at_100"]:+.6f} | '
        f'{values["ndcg_at_10"]:+.6f} | '
        f'{values["mrr_at_20"]:+.6f} | '
        f'{values["candidate_upper_bound"]:+.6f}'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    )
    lines = [
        '# M1208 Top3 Scale Frontier',
        '',
        'M1208 evaluates fixed BM25-top3 posting-delta scales to test whether',
        'the CUB harm at scale 0.10 is over-amplification or structural.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | NegMetrics | Top95 | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        lines.append(
            f'| `{name}` | {row["negative_metric_count"]} | '
            f'{row["summary"].get("mean_top95_overlap", 1.0):.6f} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpretation(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    safe = [
        (name, row) for name, row in payload['surface']['sources'].items()
        if row['negative_metric_count'] == 0
    ]
    if not safe:
        return (
            'No fixed scale keeps all macro metrics non-negative.  The CUB harm '
            'is structural for this proposal family.'
        )
    best_safe = max(safe, key=lambda item: item[1]['score'])
    aggressive = payload['surface']['sources'].get('top3_s0.1')
    if aggressive and best_safe[1]['score'] > aggressive['score']:
        return (
            f'`{best_safe[0]}` beats the old top3 scale while keeping all macro '
            'metrics non-negative.  Promote it to the next damage-veto source.'
        )
    return (
        f'`{best_safe[0]}` is the best safe fixed scale, but it does not beat '
        'the old high-gain frontier.  Use it as a safety anchor, not a final '
        'breakthrough.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    variant_map = variants(parse_floats(args.scales))
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                variant_map=variant_map,
            ))
    output_json = args.output_json or (
        args.output_root / 'm1208_top3_scale_frontier.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1208_top3_scale_frontier.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1208_top3_scale_frontier_v1',
        'surface': aggregate(dataset_rows),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'surface': payload['surface'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
