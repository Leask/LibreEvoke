#!/usr/bin/env python3
"""M1188 full shared15 replay for M1187 context-candidate deltas."""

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
from audit_m1187_context_candidate_delta_replay import aggregate_surface
from audit_m1187_context_candidate_delta_replay import build_context_variants
from audit_m1187_context_candidate_delta_replay import sorted_rows_for_source
from audit_m676_generated_posting_delta_feasibility import generated_query
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import query_map_for_dataset
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows
from audit_m676_generated_posting_delta_feasibility import top_overlap
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import m670_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1188_context_delta_full_shared15_v1',
)
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Full shared15 replay for context-candidate deltas.',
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
    parser.add_argument('--append-counts', default='8')
    parser.add_argument('--delta-scales', default='0.10')
    parser.add_argument('--shared-boosts', default='1.0')
    parser.add_argument('--proposal-sources', default='bm25_top,bm25_tail')
    parser.add_argument('--proposal-doc-counts', default='3')
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def build_dataset_contexts(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    variants: list[ContextVariant],
) -> dict[str, Any]:
    if not hasattr(args, 'k'):
        args.k = args.candidate_k
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = query_map_for_dataset(args, dataset)
    qrels = load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    query_ids = [query_id for query_id in queries if query_id in qrels]
    if args.limit_queries > 0:
        query_ids = query_ids[:args.limit_queries]
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    max_doc_count = max(variant.proposal_doc_count for variant in variants)
    sources = sorted({variant.proposal_source for variant in variants})
    contexts = {}
    doc_ids_to_load: set[str] = set()
    counters: Counter[str] = Counter()

    for query_id in query_ids:
        query = queries[query_id]
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
        baseline_docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        m674_docs = [
            str(row['doc_id'])
            for row in m670_order(feature_rows, preserve_top_k=args.preserve_top_k)
        ]
        proposal_docs = {}
        for source in sources:
            rows = sorted_rows_for_source(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
                source=source,
            )
            docs = [str(row['doc_id']) for row in rows[:max_doc_count]]
            proposal_docs[source] = docs
            doc_ids_to_load.update(docs)
        contexts[query_id] = {
            'baseline_docs': baseline_docs,
            'eval_args': eval_args,
            'm674_docs': m674_docs,
            'proposal_docs': proposal_docs,
            'qrels': qrels[query_id],
            'query': query,
        }
        counters['query_with_qrels'] += 1

    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    return {
        'contexts': contexts,
        'counters': dict(counters),
        'doc_atoms': doc_atoms,
        'doc_ord_map_table': doc_ord_map_table,
    }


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
    contexts = prepared['contexts']
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    baseline_rows = []
    m674_rows = []
    variant_rows = {variant.name: [] for variant in variants}
    counters = Counter(prepared['counters'])

    for query_id, context in contexts.items():
        baseline_docs = context['baseline_docs']
        baseline_rows.append({
            'event_count': 0,
            'metrics': metrics_for_query(
                baseline_docs,
                context['qrels'],
                candidate_k=args.candidate_k,
            ),
            'query_id': query_id,
            'target_hit_at_100': 0.0,
        })
        m674_rows.append({
            'event_count': 0,
            'metrics': metrics_for_query(
                context['m674_docs'],
                context['qrels'],
                candidate_k=args.candidate_k,
            ),
            'query_id': query_id,
            'target_hit_at_100': 0.0,
            'top95_overlap': top_overlap(
                baseline_docs,
                context['m674_docs'],
                args.preserve_top_k,
            ),
        })
        for variant in variants:
            proposal_doc_ids = context['proposal_docs'][variant.proposal_source][
                :variant.proposal_doc_count
            ]
            proposal_atoms = [
                doc_atoms[doc_id]
                for doc_id in proposal_doc_ids
                if doc_id in doc_atoms
            ]
            if not proposal_atoms:
                counters[f'{variant.proposal_source}_missing_atoms'] += 1
                continue
            delta_query = generated_query(
                max_query_atoms=args.max_query_atoms,
                positive_doc_atoms=proposal_atoms,
                query=context['query'],
                variant=variant.delta,
            )
            variant_feature_rows = query_native_hybrid_feature_rows(
                conn,
                args=context['eval_args'],
                doc_ord_map_table=doc_ord_map_table,
                query=delta_query,
            )
            variant_docs = [
                str(row['doc_id'])
                for row in baseline_order(variant_feature_rows)
            ]
            variant_rows[variant.name].append({
                'event_count': 0,
                'metrics': metrics_for_query(
                    variant_docs,
                    context['qrels'],
                    candidate_k=args.candidate_k,
                ),
                'query_id': query_id,
                'target_hit_at_100': 0.0,
                'top95_overlap': top_overlap(
                    baseline_docs,
                    variant_docs,
                    args.preserve_top_k,
                ),
            })

    baseline_summary = summarize_query_rows(baseline_rows)
    m674_summary = summarize_query_rows(m674_rows)
    variant_summaries = []
    for variant in variants:
        summary = summarize_query_rows(variant_rows[variant.name])
        variant_summaries.append({
            'delta_vs_baseline': metric_delta(baseline_summary, summary),
            'delta_vs_m674': metric_delta(m674_summary, summary),
            'summary': summary,
            'variant': variant.name,
        })
    return {
        'baseline': baseline_summary,
        'counters': dict(counters),
        'dataset': dataset,
        'm674': {
            'delta_vs_baseline': metric_delta(baseline_summary, m674_summary),
            'summary': m674_summary,
        },
        'variants': variant_summaries,
    }


def best_variants(surface: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in surface.get('variants', []):
        summary = row['summary']
        delta = row['delta_vs_baseline']
        score = (
            5.0 * delta['recall_at_100']
            + 3.0 * delta['map_at_100']
            + 2.0 * delta['ndcg_at_10']
            + 2.0 * delta['mrr_at_20']
            + delta['candidate_upper_bound']
            - 0.25 * max(0.0, 0.98 - summary['mean_top95_overlap'])
        )
        rows.append({**row, 'score': score})
    rows.sort(key=lambda item: item['score'], reverse=True)
    return rows


def metric_row(source: str, summary: dict[str, Any]) -> str:
    return (
        f'| `{source}` | {int(summary["query_count"])} | '
        f'{summary["recall_at_100"]:.6f} | '
        f'{summary["map_at_100"]:.6f} | '
        f'{summary["ndcg_at_10"]:.6f} | '
        f'{summary["mrr_at_20"]:.6f} | '
        f'{summary["candidate_upper_bound"]:.6f} | '
        f'{summary.get("mean_top95_overlap", 1.0):.6f} |'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    surface = payload['surface']
    best = best_variants(surface)
    lines = [
        '# M1188 Context Delta Full Shared15 Replay',
        '',
        'M1188 applies the best qrels-free M1187 context-candidate atom delta',
        'policies to all shared15 qrels queries, not only M675 event queries.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- preserve_top_k: `{payload["config"]["preserve_top_k"]}`',
        f'- proposal_sources: `{payload["config"]["proposal_sources"]}`',
        '',
        '## Surface Summary',
        '',
        '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 overlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        metric_row('baseline', surface['baseline']),
        metric_row('m674', surface['m674']['summary']),
    ]
    for row in best[:2]:
        lines.append(metric_row(row['variant'], row['summary']))
    lines.extend([
        '',
        '## Variant Deltas',
        '',
        '| Variant | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in best:
        delta = row['delta_vs_baseline']
        summary = row['summary']
        lines.append(
            f'| `{row["variant"]}` | '
            f'{delta["recall_at_100"]:.6f} | '
            f'{delta["map_at_100"]:.6f} | '
            f'{delta["ndcg_at_10"]:.6f} | '
            f'{delta["mrr_at_20"]:.6f} | '
            f'{delta["candidate_upper_bound"]:.6f} | '
            f'{summary["mean_top95_overlap"]:.6f} | '
            f'{row["score"]:.6f} |'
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
    best = best_variants(payload['surface'])
    if not best:
        return 'No variant was evaluated.'
    top = best[0]
    delta = top['delta_vs_baseline']
    if (
        delta['recall_at_100'] > 0.0
        and delta['map_at_100'] >= 0.0
        and delta['ndcg_at_10'] >= 0.0
        and delta['mrr_at_20'] >= 0.0
        and delta['candidate_upper_bound'] >= 0.0
    ):
        return (
            'The qrels-free context-candidate delta survives full-query '
            'shared15 regression.  Next step: per-dataset audit and a guarded '
            'source-selection policy, then compare against dense/BM25/P1 on '
            'the standard matrix.'
        )
    return (
        'The event-query signal does not survive full-query shared15 regression '
        'without metric tradeoffs.  Do not scale; improve proposal selection.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    variants = build_context_variants(args)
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
        args.output_root / 'm1188_context_delta_full_shared15.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1188_context_delta_full_shared15.md'
    )
    payload = {
        'config': {
            'append_counts': args.append_counts,
            'delta_scales': args.delta_scales,
            'preserve_top_k': args.preserve_top_k,
            'proposal_doc_counts': args.proposal_doc_counts,
            'proposal_sources': args.proposal_sources,
            'shared_boosts': args.shared_boosts,
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1188_context_delta_full_shared15_v1',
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
        'best': best_variants(payload['surface']),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
