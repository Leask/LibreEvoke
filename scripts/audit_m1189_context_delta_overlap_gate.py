#!/usr/bin/env python3
"""M1189 qrels-free overlap gate for context-candidate posting deltas.

M1188 found two useful qrels-free BM25-top query-side posting deltas:

* docs3 append8 scale 0.10: larger ranking gains, tiny CUB regression.
* docs1 append8 scale 0.10: smaller gains, all-positive macro metrics.

M1189 tests whether a deployable qrels-free safety gate can keep most of the
aggressive gain while falling back when the mutated query perturbs the baseline
head too much.  The gate uses only baseline-vs-mutated top-k overlap, so it can
run at query time without qrels or dataset labels.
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
from audit_m1187_context_candidate_delta_replay import sorted_rows_for_source
from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m676_generated_posting_delta_feasibility import DeltaVariant
from audit_m676_generated_posting_delta_feasibility import generated_query
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows
from audit_m676_generated_posting_delta_feasibility import top_overlap
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import m670_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1189_context_delta_overlap_gate_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay qrels-free overlap gates for M1188 deltas.',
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
    parser.add_argument('--gate-top-k', type=int, default=95)
    parser.add_argument('--gate-thresholds', default='0.95,0.97,0.98,0.99')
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
    parsed = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not parsed:
        raise ValueError('expected at least one float')
    return parsed


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def built_in_variants() -> dict[str, ContextVariant]:
    delta = DeltaVariant(
        append_count=8,
        delta_scale=0.10,
        name='append8_s0.1_shared1',
        shared_boost=1.0,
    )
    return {
        'aggressive': ContextVariant(
            delta=delta,
            name='bm25_top_docs3_append8_s0.1_shared1',
            proposal_doc_count=3,
            proposal_source='bm25_top',
        ),
        'conservative': ContextVariant(
            delta=delta,
            name='bm25_top_docs1_append8_s0.1_shared1',
            proposal_doc_count=1,
            proposal_source='bm25_top',
        ),
    }


def docs_for_variant(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    context: dict[str, Any],
    doc_atoms: dict[str, Any],
    doc_ord_map_table: str,
    variant: ContextVariant,
) -> list[str]:
    proposal_doc_ids = context['proposal_docs'][variant.proposal_source][
        :variant.proposal_doc_count
    ]
    proposal_atoms = [
        doc_atoms[doc_id]
        for doc_id in proposal_doc_ids
        if doc_id in doc_atoms
    ]
    if not proposal_atoms:
        return []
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


def query_row(
    *,
    baseline_docs: list[str],
    candidate_docs: list[str],
    candidate_k: int,
    gate_take: float = 0.0,
    gate_top_k: int,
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
        'top95_overlap': top_overlap(
            baseline_docs,
            candidate_docs,
            gate_top_k,
        ),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_query_rows(rows)
    summary['gate_take_rate'] = mean([
        float(row.get('gate_take', 0.0))
        for row in rows
    ])
    return summary


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    gate_thresholds: list[float],
    variants: dict[str, ContextVariant],
) -> dict[str, Any]:
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=list(variants.values()),
    )
    contexts = prepared['contexts']
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    counters = Counter(prepared['counters'])
    rows: dict[str, list[dict[str, Any]]] = {
        'baseline': [],
        'm674': [],
        'aggressive': [],
        'conservative': [],
    }
    for threshold in gate_thresholds:
        rows[f'gated_aggressive_to_conservative_t{threshold:g}'] = []
        rows[f'gated_aggressive_to_baseline_t{threshold:g}'] = []

    for query_id, context in contexts.items():
        baseline_docs = context['baseline_docs']
        qrels = context['qrels']
        rows['baseline'].append(query_row(
            baseline_docs=baseline_docs,
            candidate_docs=baseline_docs,
            candidate_k=args.candidate_k,
            gate_top_k=args.gate_top_k,
            qrels=qrels,
            query_id=query_id,
        ))
        rows['m674'].append(query_row(
            baseline_docs=baseline_docs,
            candidate_docs=context['m674_docs'],
            candidate_k=args.candidate_k,
            gate_top_k=args.gate_top_k,
            qrels=qrels,
            query_id=query_id,
        ))
        aggressive_docs = docs_for_variant(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            variant=variants['aggressive'],
        )
        conservative_docs = docs_for_variant(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            variant=variants['conservative'],
        )
        if not aggressive_docs:
            counters['aggressive_missing_atoms'] += 1
            aggressive_docs = baseline_docs
        if not conservative_docs:
            counters['conservative_missing_atoms'] += 1
            conservative_docs = baseline_docs

        aggressive_overlap = top_overlap(
            baseline_docs,
            aggressive_docs,
            args.gate_top_k,
        )
        rows['aggressive'].append(query_row(
            baseline_docs=baseline_docs,
            candidate_docs=aggressive_docs,
            candidate_k=args.candidate_k,
            gate_take=1.0,
            gate_top_k=args.gate_top_k,
            qrels=qrels,
            query_id=query_id,
        ))
        rows['conservative'].append(query_row(
            baseline_docs=baseline_docs,
            candidate_docs=conservative_docs,
            candidate_k=args.candidate_k,
            gate_take=1.0,
            gate_top_k=args.gate_top_k,
            qrels=qrels,
            query_id=query_id,
        ))
        for threshold in gate_thresholds:
            take = aggressive_overlap >= threshold
            selected_docs = aggressive_docs if take else conservative_docs
            rows[f'gated_aggressive_to_conservative_t{threshold:g}'].append(
                query_row(
                    baseline_docs=baseline_docs,
                    candidate_docs=selected_docs,
                    candidate_k=args.candidate_k,
                    gate_take=1.0 if take else 0.0,
                    gate_top_k=args.gate_top_k,
                    qrels=qrels,
                    query_id=query_id,
                ),
            )
            selected_docs = aggressive_docs if take else baseline_docs
            rows[f'gated_aggressive_to_baseline_t{threshold:g}'].append(
                query_row(
                    baseline_docs=baseline_docs,
                    candidate_docs=selected_docs,
                    candidate_k=args.candidate_k,
                    gate_take=1.0 if take else 0.0,
                    gate_top_k=args.gate_top_k,
                    qrels=qrels,
                    query_id=query_id,
                ),
            )

    summaries = {
        name: summarize_rows(source_rows)
        for name, source_rows in rows.items()
    }
    baseline = summaries['baseline']
    variants_out = []
    for name in summaries:
        if name == 'baseline':
            continue
        variants_out.append({
            'delta_vs_baseline': metric_delta(baseline, summaries[name]),
            'summary': summaries[name],
            'variant': name,
        })
    return {
        'baseline': baseline,
        'counters': dict(counters),
        'dataset': dataset,
        'variants': variants_out,
    }


def aggregate_surface(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_queries = sum(int(row['baseline']['query_count']) for row in dataset_rows)
    if total_queries == 0:
        return {}
    variant_names = [
        row['variant']
        for row in dataset_rows[0].get('variants', [])
    ]

    def weighted_summary(source: str) -> dict[str, Any]:
        def source_summary(row: dict[str, Any]) -> dict[str, Any]:
            if source == 'baseline':
                return row['baseline']
            matched = [
                item for item in row['variants']
                if item['variant'] == source
            ]
            return matched[0]['summary']

        summary: dict[str, Any] = {}
        for key in METRIC_KEYS:
            summary[key] = sum(
                float(source_summary(row)[key])
                * int(source_summary(row)['query_count'])
                for row in dataset_rows
            ) / total_queries
        for key in ('mean_top95_overlap', 'gate_take_rate'):
            summary[key] = sum(
                float(source_summary(row).get(key, 0.0 if key == 'gate_take_rate'
                            else 1.0))
                * int(source_summary(row)['query_count'])
                for row in dataset_rows
            ) / total_queries
        summary['query_count'] = total_queries
        summary['target_hit_at_100'] = 0.0
        return summary

    baseline = weighted_summary('baseline')
    variants = []
    for name in variant_names:
        summary = weighted_summary(name)
        variants.append({
            'delta_vs_baseline': metric_delta(baseline, summary),
            'summary': summary,
            'variant': name,
        })
    return {
        'baseline': baseline,
        'variants': variants,
    }


def variant_score(row: dict[str, Any]) -> float:
    delta = row['delta_vs_baseline']
    summary = row['summary']
    return (
        5.0 * delta['recall_at_100']
        + 3.0 * delta['map_at_100']
        + 2.0 * delta['ndcg_at_10']
        + 2.0 * delta['mrr_at_20']
        + delta['candidate_upper_bound']
        - 0.25 * max(0.0, 0.98 - summary.get('mean_top95_overlap', 1.0))
    )


def sorted_variants(surface: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [{**row, 'score': variant_score(row)}
            for row in surface.get('variants', [])]
    rows.sort(key=lambda row: row['score'], reverse=True)
    return rows


def metric_row(source: str, summary: dict[str, Any]) -> str:
    return (
        f'| `{source}` | {int(summary["query_count"])} | '
        f'{summary["recall_at_100"]:.6f} | '
        f'{summary["map_at_100"]:.6f} | '
        f'{summary["ndcg_at_10"]:.6f} | '
        f'{summary["mrr_at_20"]:.6f} | '
        f'{summary["candidate_upper_bound"]:.6f} | '
        f'{summary.get("mean_top95_overlap", 1.0):.6f} | '
        f'{summary.get("gate_take_rate", 0.0):.6f} |'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    surface = payload['surface']
    ranked = sorted_variants(surface)
    lines = [
        '# M1189 Context Delta Overlap Gate',
        '',
        'M1189 tests a qrels-free safety gate for the M1188 BM25-top posting',
        'delta.  The gate accepts aggressive docs3 deltas only when the',
        'mutated top-k still overlaps enough with the baseline top-k.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- gate_top_k: `{payload["config"]["gate_top_k"]}`',
        f'- gate_thresholds: `{payload["config"]["gate_thresholds"]}`',
        '',
        '## Surface Summary',
        '',
        '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | TopK overlap | Take rate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        metric_row('baseline', surface['baseline']),
    ]
    for row in ranked:
        lines.append(metric_row(row['variant'], row['summary']))
    lines.extend([
        '',
        '## Variant Deltas',
        '',
        '| Variant | dRecall | dMAP | dNDCG | dMRR | dCUB | TopK | Take | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in ranked:
        delta = row['delta_vs_baseline']
        summary = row['summary']
        lines.append(
            f'| `{row["variant"]}` | '
            f'{delta["recall_at_100"]:.6f} | '
            f'{delta["map_at_100"]:.6f} | '
            f'{delta["ndcg_at_10"]:.6f} | '
            f'{delta["mrr_at_20"]:.6f} | '
            f'{delta["candidate_upper_bound"]:.6f} | '
            f'{summary.get("mean_top95_overlap", 1.0):.6f} | '
            f'{summary.get("gate_take_rate", 0.0):.6f} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Per-Dataset Deltas',
        '',
        '| Dataset | Variant | dRecall | dMAP | dNDCG | dMRR | dCUB | Take |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset_row in payload['dataset_rows']:
        for row in dataset_row['variants']:
            if row['variant'] not in {
                'aggressive',
                'conservative',
                ranked[0]['variant'] if ranked else '',
            }:
                continue
            delta = row['delta_vs_baseline']
            summary = row['summary']
            lines.append(
                f'| `{dataset_row["dataset"]}` | `{row["variant"]}` | '
                f'{delta["recall_at_100"]:.6f} | '
                f'{delta["map_at_100"]:.6f} | '
                f'{delta["ndcg_at_10"]:.6f} | '
                f'{delta["mrr_at_20"]:.6f} | '
                f'{delta["candidate_upper_bound"]:.6f} | '
                f'{summary.get("gate_take_rate", 0.0):.6f} |'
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
    ranked = sorted_variants(payload['surface'])
    if not ranked:
        return 'No variants were evaluated.'
    top = ranked[0]
    delta = top['delta_vs_baseline']
    if (
        top['variant'].startswith('gated_')
        and delta['map_at_100'] > 0.0
        and delta['ndcg_at_10'] > 0.0
        and delta['mrr_at_20'] > 0.0
        and delta['candidate_upper_bound'] >= 0.0
    ):
        return (
            'A qrels-free overlap gate preserves positive ranking movement '
            'without CUB regression.  This is a viable next compiler-control '
            'feature and should be expanded with row-level harm analysis.'
        )
    if top['variant'] == 'aggressive':
        return (
            'The ungated aggressive delta is still the strongest score, so '
            'simple top-k overlap is not yet the right safety control.  Keep '
            'the M1188 signal, but search for a richer qrels-free risk gate.'
        )
    return (
        'The overlap gate mainly collapses to a conservative fallback.  This '
        'reduces risk but does not recover enough of the aggressive gain.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    gate_thresholds = parse_floats(args.gate_thresholds)
    variants = built_in_variants()
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                gate_thresholds=gate_thresholds,
                variants=variants,
            ))
    surface = aggregate_surface(dataset_rows)
    output_json = args.output_json or (
        args.output_root / 'm1189_context_delta_overlap_gate.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1189_context_delta_overlap_gate.md'
    )
    payload = {
        'config': {
            'gate_thresholds': args.gate_thresholds,
            'gate_top_k': args.gate_top_k,
            'preserve_top_k': args.preserve_top_k,
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1189_context_delta_overlap_gate_v1',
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
        'best': sorted_variants(payload['surface'])[:5],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
