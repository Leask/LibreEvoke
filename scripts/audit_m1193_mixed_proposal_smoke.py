#!/usr/bin/env python3
"""M1193 mixed BM25 top/tail proposal smoke.

M1192 showed that the M1191 gate is useful but limited by proposal shape.
M1193 tests one new proposal family before adding more learned gates:

* existing aggressive: BM25 top3
* existing conservative: BM25 top1
* new mixed: BM25 top2 + BM25 tail1

All variants use the same append8 scale0.10 posting delta and native replay.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1187_context_candidate_delta_replay import ContextVariant
from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m676_generated_posting_delta_feasibility import DeltaVariant
from audit_m676_generated_posting_delta_feasibility import generated_query
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows
from audit_m676_generated_posting_delta_feasibility import top_overlap
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1193_mixed_proposal_smoke_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay fixed mixed BM25 top/tail proposal deltas.',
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


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def proposal_variants() -> list[ContextVariant]:
    delta = DeltaVariant(
        append_count=8,
        delta_scale=0.10,
        name='append8_s0.1_shared1',
        shared_boost=1.0,
    )
    return [
        ContextVariant(
            delta=delta,
            name='bm25_top_docs3_append8_s0.1_shared1',
            proposal_doc_count=3,
            proposal_source='bm25_top',
        ),
        ContextVariant(
            delta=delta,
            name='bm25_top_docs1_append8_s0.1_shared1',
            proposal_doc_count=1,
            proposal_source='bm25_top',
        ),
        ContextVariant(
            delta=delta,
            name='bm25_tail_docs1_append8_s0.1_shared1',
            proposal_doc_count=1,
            proposal_source='bm25_tail',
        ),
    ]


def query_docs_from_doc_ids(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    context: dict[str, Any],
    doc_atoms: dict[str, Any],
    doc_ord_map_table: str,
    doc_ids: list[str],
    variant: ContextVariant,
) -> list[str]:
    proposal_atoms = [
        doc_atoms[doc_id]
        for doc_id in doc_ids
        if doc_id in doc_atoms
    ]
    if not proposal_atoms:
        return context['baseline_docs']
    delta_query = generated_query(
        max_query_atoms=args.max_query_atoms,
        positive_doc_atoms=proposal_atoms,
        query=context['query'],
        variant=variant.delta,
    )
    feature_rows = query_native_hybrid_feature_rows(
        conn,
        args=context['eval_args'],
        doc_ord_map_table=doc_ord_map_table,
        query=delta_query,
    )
    return [str(row['doc_id']) for row in baseline_order(feature_rows)]


def row_for_docs(
    *,
    baseline_docs: list[str],
    candidate_docs: list[str],
    candidate_k: int,
    gate_take: float,
    qrels: dict[str, float],
    query_id: str,
) -> dict[str, Any]:
    return {
        'event_count': 0,
        'gate_take': gate_take,
        'metrics': metrics_for_query(
            candidate_docs,
            qrels,
            candidate_k=candidate_k,
        ),
        'query_id': query_id,
        'target_hit_at_100': 0.0,
        'top95_overlap': top_overlap(baseline_docs, candidate_docs, 95),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_query_rows(rows)
    summary['gate_take_rate'] = mean([
        float(row.get('gate_take', 0.0))
        for row in rows
    ])
    return summary


def metric_utility(metrics: dict[str, float]) -> float:
    return (
        5.0 * metrics['recall_at_100']
        + 3.0 * metrics['map_at_100']
        + 2.0 * metrics['ndcg_at_10']
        + 2.0 * metrics['mrr_at_20']
        + metrics['candidate_upper_bound']
    )


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    variants: list[ContextVariant],
) -> dict[str, Any]:
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=variants,
    )
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    counters = Counter(prepared['counters'])
    delta_variant = variants[0]
    rows = {
        'baseline': [],
        'top3': [],
        'top1': [],
        'mixed_top2_tail1': [],
        'oracle_mixed_pair': [],
    }
    for query_id, context in prepared['contexts'].items():
        baseline_docs = context['baseline_docs']
        qrels = context['qrels']
        top_docs = context['proposal_docs']['bm25_top']
        tail_docs = context['proposal_docs']['bm25_tail']
        top3_docs = query_docs_from_doc_ids(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            doc_ids=top_docs[:3],
            variant=delta_variant,
        )
        top1_docs = query_docs_from_doc_ids(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            doc_ids=top_docs[:1],
            variant=delta_variant,
        )
        mixed_docs = query_docs_from_doc_ids(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            doc_ids=top_docs[:2] + tail_docs[:1],
            variant=delta_variant,
        )
        rows['baseline'].append(row_for_docs(
            baseline_docs=baseline_docs,
            candidate_docs=baseline_docs,
            candidate_k=args.candidate_k,
            gate_take=0.0,
            qrels=qrels,
            query_id=query_id,
        ))
        rows['top3'].append(row_for_docs(
            baseline_docs=baseline_docs,
            candidate_docs=top3_docs,
            candidate_k=args.candidate_k,
            gate_take=1.0,
            qrels=qrels,
            query_id=query_id,
        ))
        rows['top1'].append(row_for_docs(
            baseline_docs=baseline_docs,
            candidate_docs=top1_docs,
            candidate_k=args.candidate_k,
            gate_take=1.0,
            qrels=qrels,
            query_id=query_id,
        ))
        rows['mixed_top2_tail1'].append(row_for_docs(
            baseline_docs=baseline_docs,
            candidate_docs=mixed_docs,
            candidate_k=args.candidate_k,
            gate_take=1.0,
            qrels=qrels,
            query_id=query_id,
        ))
        top1_metrics = rows['top1'][-1]['metrics']
        mixed_metrics = rows['mixed_top2_tail1'][-1]['metrics']
        chosen_docs = mixed_docs if (
            metric_utility(mixed_metrics) >= metric_utility(top1_metrics)
        ) else top1_docs
        rows['oracle_mixed_pair'].append(row_for_docs(
            baseline_docs=baseline_docs,
            candidate_docs=chosen_docs,
            candidate_k=args.candidate_k,
            gate_take=1.0 if chosen_docs is mixed_docs else 0.0,
            qrels=qrels,
            query_id=query_id,
        ))
    baseline = summarize_rows(rows['baseline'])
    variants_out = []
    for source in ('top3', 'top1', 'mixed_top2_tail1', 'oracle_mixed_pair'):
        summary = summarize_rows(rows[source])
        variants_out.append({
            'delta_vs_baseline': metric_delta(baseline, summary),
            'summary': summary,
            'variant': source,
        })
    return {
        'baseline': baseline,
        'counters': dict(counters),
        'dataset': dataset,
        'variants': variants_out,
    }


def aggregate_surface(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_queries = sum(int(row['baseline']['query_count']) for row in dataset_rows)
    baseline = {}
    for key in METRIC_KEYS:
        baseline[key] = sum(
            row['baseline'][key] * int(row['baseline']['query_count'])
            for row in dataset_rows
        ) / total_queries
    baseline['gate_take_rate'] = 0.0
    baseline['mean_top95_overlap'] = 1.0
    baseline['query_count'] = total_queries
    variants = []
    names = [row['variant'] for row in dataset_rows[0]['variants']]
    for name in names:
        matched = []
        for dataset_row in dataset_rows:
            matched.extend([
                row for row in dataset_row['variants']
                if row['variant'] == name
            ])
        summary = {}
        for key in METRIC_KEYS:
            summary[key] = sum(
                row['summary'][key] * int(row['summary']['query_count'])
                for row in matched
            ) / total_queries
        for key in ('gate_take_rate', 'mean_top95_overlap'):
            summary[key] = sum(
                row['summary'].get(key, 0.0 if key == 'gate_take_rate' else 1.0)
                * int(row['summary']['query_count'])
                for row in matched
            ) / total_queries
        summary['query_count'] = total_queries
        variants.append({
            'delta_vs_baseline': metric_delta(baseline, summary),
            'score': score_delta(metric_delta(baseline, summary)),
            'summary': summary,
            'variant': name,
        })
    variants.sort(key=lambda row: row['score'], reverse=True)
    return {
        'baseline': baseline,
        'variants': variants,
    }


def score_delta(delta: dict[str, float]) -> float:
    return (
        5.0 * delta['recall_at_100']
        + 3.0 * delta['map_at_100']
        + 2.0 * delta['ndcg_at_10']
        + 2.0 * delta['mrr_at_20']
        + delta['candidate_upper_bound']
    )


def metric_cells(delta: dict[str, float]) -> str:
    return (
        f'{delta["recall_at_100"]:+.6f} | '
        f'{delta["map_at_100"]:+.6f} | '
        f'{delta["ndcg_at_10"]:+.6f} | '
        f'{delta["mrr_at_20"]:+.6f} | '
        f'{delta["candidate_upper_bound"]:+.6f}'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1193 Mixed Proposal Smoke',
        '',
        'M1193 tests one new proposal family before adding another learned gate:',
        '`BM25 top2 + BM25 tail1` against existing `top3` and `top1`.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Take | Top95 | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['surface']['variants']:
        summary = row['summary']
        delta = row['delta_vs_baseline']
        lines.append(
            f'| `{row["variant"]}` | '
            f'{summary.get("gate_take_rate", 0.0):.6f} | '
            f'{summary.get("mean_top95_overlap", 1.0):.6f} | '
            f'{metric_cells(delta)} | {row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| Dataset | Variant | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset_row in payload['dataset_rows']:
        for row in dataset_row['variants']:
            lines.append(
                f'| `{dataset_row["dataset"]}` | `{row["variant"]}` | '
                f'{metric_cells(row["delta_vs_baseline"])} |'
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    by_name = {row['variant']: row for row in payload['surface']['variants']}
    mixed = by_name['mixed_top2_tail1']['delta_vs_baseline']
    top3 = by_name['top3']['delta_vs_baseline']
    if (
        mixed['candidate_upper_bound'] >= 0.0
        and mixed['map_at_100'] >= top3['map_at_100']
        and mixed['ndcg_at_10'] >= top3['ndcg_at_10']
    ):
        return (
            'Mixed top2+tail1 improves the fixed proposal frontier.  Use it as '
            'the next aggressive candidate under the M1191 damage-veto gate.'
        )
    return (
        'Mixed top2+tail1 does not improve the fixed proposal frontier.  Do not '
        'add it to the learned gate yet; try a different proposal source.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    variants = proposal_variants()
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                variants=variants,
            ))
    surface = aggregate_surface(dataset_rows)
    output_json = args.output_json or (
        args.output_root / 'm1193_mixed_proposal_smoke.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1193_mixed_proposal_smoke.md'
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
        'schema': 'm1193_mixed_proposal_smoke_v1',
        'surface': surface,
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'variants': payload['surface']['variants'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
