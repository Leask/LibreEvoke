#!/usr/bin/env python3
"""Evaluate M679 selector on the full native shared15 query surface."""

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

from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import aggregate_surface
from audit_m676_generated_posting_delta_feasibility import load_teacher_events
from audit_m676_generated_posting_delta_feasibility import mean
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import parse_csv
from audit_m676_generated_posting_delta_feasibility import top_overlap
from audit_m678_candidate_aware_query_expansion import ExpansionVariant
from audit_m678_candidate_aware_query_expansion import expanded_query
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import m670_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from evaluate_p1_native_atoms_pg import parse_query_atoms
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m677_bounded_atom_boost_compiler import split_teacher_events
from train_m679_candidate_aware_expansion_selector import DEFAULT_TEACHER_EVENTS
from train_m679_candidate_aware_expansion_selector import candidate_pool
from train_m679_candidate_aware_expansion_selector import collect_training_rows
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m679_candidate_aware_expansion_selector import query_map_for_dataset
from train_m679_candidate_aware_expansion_selector import selected_docs_by_model
from train_m679_candidate_aware_expansion_selector import train_selector


DEFAULT_OUTPUT_ROOT = Path('runs/m680_candidate_selector_full_shared15_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate M679 selector on full shared15 native queries.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--teacher-events', type=Path, default=DEFAULT_TEACHER_EVENTS)
    parser.add_argument('--query-atoms-root', type=Path, default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--split-buckets', type=int, default=5)
    parser.add_argument('--holdout-bucket', type=int, default=0)
    parser.add_argument('--pool-size', type=int, default=20)
    parser.add_argument('--selected-count', type=int, default=3)
    parser.add_argument('--doc-atom-head', type=int, default=8)
    parser.add_argument('--expansion-scale', type=float, default=0.05)
    parser.add_argument('--shared-boost', type=float, default=1.15)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def query_rows_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        key: mean([float(row['metrics'][key]) for row in rows])
        for key in METRIC_KEYS
    }
    summary['event_count'] = 0
    summary['mean_top95_overlap'] = mean([
        float(row.get('top95_overlap', 1.0))
        for row in rows
    ])
    summary['query_count'] = len(rows)
    summary['target_hit_at_100'] = 0.0
    return summary


def metric_row(source: str, summary: dict[str, Any]) -> str:
    return (
        f"| `{source}` | "
        f"{int(summary['query_count'])} | "
        f"{summary['recall_at_100']:.6f} | "
        f"{summary['map_at_100']:.6f} | "
        f"{summary['ndcg_at_10']:.6f} | "
        f"{summary['mrr_at_20']:.6f} | "
        f"{summary['candidate_upper_bound']:.6f} | "
        f"{summary.get('mean_top95_overlap', 1.0):.6f} |"
    )


def query_result_row(
    *,
    baseline_docs: list[str],
    candidate_k: int,
    docs: list[str],
    overlap_k: int | None,
    qrels: dict[str, float],
    query_id: str,
) -> dict[str, Any]:
    return {
        'metrics': metrics_for_query(docs, qrels, candidate_k=candidate_k),
        'query_id': query_id,
        'top95_overlap': (
            top_overlap(baseline_docs, docs, overlap_k)
            if overlap_k is not None else 1.0
        ),
    }


def query_ids_for_dataset(
    *,
    limit_queries: int,
    qrels: dict[str, dict[str, float]],
    queries: dict[str, QueryAtoms],
) -> list[str]:
    query_ids = sorted(query_id for query_id in qrels if query_id in queries)
    if limit_queries > 0:
        query_ids = query_ids[:limit_queries]
    return query_ids


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    model: Any,
    variant: ExpansionVariant,
) -> dict[str, Any]:
    ensure_eval_compat_args(args)
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = query_map_for_dataset(args, dataset)
    qrels = load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    query_ids = query_ids_for_dataset(
        limit_queries=args.limit_queries,
        qrels=qrels,
        queries=queries,
    )
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    baseline_rows = []
    m674_rows = []
    bm25_reference_rows = []
    selector_rows = []
    pools_by_query = {}
    doc_ids_to_load: set[str] = set()

    for query_id in query_ids:
        query = queries[query_id]
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
        pool = candidate_pool(
            feature_rows,
            pool_size=args.pool_size,
            preserve_top_k=args.preserve_top_k,
        )
        pools_by_query[query_id] = (query, feature_rows, pool)
        doc_ids_to_load.update(str(row['doc_id']) for row in pool)

    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )

    for query_id, (query, feature_rows, pool) in pools_by_query.items():
        baseline_docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        m674_docs = [
            str(row['doc_id'])
            for row in m670_order(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
            )
        ]
        bm25_selected = [str(row['doc_id']) for row in pool[:args.selected_count]]
        selector_selected = selected_docs_by_model(
            args=args,
            doc_atoms=doc_atoms,
            model=model,
            pool=pool,
            query=query,
        )
        baseline_rows.append(query_result_row(
            baseline_docs=baseline_docs,
            candidate_k=args.candidate_k,
            docs=baseline_docs,
            overlap_k=None,
            qrels=qrels[query_id],
            query_id=query_id,
        ))
        m674_rows.append(query_result_row(
            baseline_docs=baseline_docs,
            candidate_k=args.candidate_k,
            docs=m674_docs,
            overlap_k=args.preserve_top_k,
            qrels=qrels[query_id],
            query_id=query_id,
        ))
        for target_rows, selected in (
            (bm25_reference_rows, bm25_selected),
            (selector_rows, selector_selected),
        ):
            selected_atoms = [
                doc_atoms[doc_id] for doc_id in selected
                if doc_id in doc_atoms
            ]
            delta_query = expanded_query(
                doc_atoms=selected_atoms,
                max_query_atoms=args.max_query_atoms,
                query=query,
                variant=variant,
            )
            delta_rows = query_native_hybrid_feature_rows(
                conn,
                args=eval_args,
                doc_ord_map_table=doc_ord_map_table,
                query=delta_query,
            )
            delta_docs = [str(row['doc_id']) for row in baseline_order(delta_rows)]
            target_rows.append(query_result_row(
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                docs=delta_docs,
                overlap_k=args.preserve_top_k,
                qrels=qrels[query_id],
                query_id=query_id,
            ))

    baseline_summary = query_rows_summary(baseline_rows)
    m674_summary = query_rows_summary(m674_rows)
    bm25_summary = query_rows_summary(bm25_reference_rows)
    selector_summary = query_rows_summary(selector_rows)
    return {
        'baseline': baseline_summary,
        'counters': {
            'loaded_doc_atoms': len(doc_atoms),
            'query_count': len(query_ids),
        },
        'dataset': dataset,
        'm674': {
            'delta_vs_baseline': metric_delta(baseline_summary, m674_summary),
            'summary': m674_summary,
        },
        'variants': [
            {
                'delta_vs_baseline': metric_delta(baseline_summary, bm25_summary),
                'delta_vs_m674': metric_delta(m674_summary, bm25_summary),
                'summary': bm25_summary,
                'variant': 'm678_bm25_reference',
            },
            {
                'delta_vs_baseline': metric_delta(
                    baseline_summary,
                    selector_summary,
                ),
                'delta_vs_m674': metric_delta(m674_summary, selector_summary),
                'summary': selector_summary,
                'variant': 'm679_selector',
            },
        ],
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    surface = payload['surface']
    variants = {row['variant']: row for row in surface.get('variants', [])}
    lines = [
        '# M680 Candidate Selector Full Shared15 Regression',
        '',
        (
            'M680 evaluates the M679 candidate-aware selector on the full '
            'native shared15 qrels query surface, not just M675 event queries.'
        ),
        '',
        '## Macro Summary',
        '',
        '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | '
        'Candidate UB | Top95 overlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        metric_row('baseline', surface['baseline']),
        metric_row('m674', surface['m674']['summary']),
    ]
    for name in ('m678_bm25_reference', 'm679_selector'):
        if name in variants:
            lines.append(metric_row(name, variants[name]['summary']))
    lines.extend([
        '',
        '## Per-Dataset Delta vs Baseline',
        '',
        '| Dataset | Source | Queries | dRecall@100 | dMAP@100 | dNDCG@10 | '
        'dMRR@20 | dCUB | Top95 overlap |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset_row in payload['dataset_rows']:
        dataset = dataset_row['dataset']
        for source in ('m674',):
            summary = dataset_row[source]['summary']
            delta = dataset_row[source]['delta_vs_baseline']
            lines.append(delta_row(dataset, source, summary, delta))
        for row in dataset_row['variants']:
            lines.append(delta_row(
                dataset,
                row['variant'],
                row['summary'],
                row['delta_vs_baseline'],
            ))
    lines.extend([
        '',
        '## Train Signal',
        '',
        f"- Candidate rows: `{payload['train_stats']['candidate_rows']}`",
        f"- Positive rows: `{payload['train_stats']['positive_rows']}`",
        f"- Positive share: `{payload['train_stats']['positive_share']:.6f}`",
        '',
        '## Decision',
        '',
        interpretation(payload),
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def delta_row(
    dataset: str,
    source: str,
    summary: dict[str, Any],
    delta: dict[str, Any],
) -> str:
    return (
        f"| `{dataset}` | `{source}` | "
        f"{int(summary['query_count'])} | "
        f"{delta['recall_at_100']:.6f} | "
        f"{delta['map_at_100']:.6f} | "
        f"{delta['ndcg_at_10']:.6f} | "
        f"{delta['mrr_at_20']:.6f} | "
        f"{delta['candidate_upper_bound']:.6f} | "
        f"{summary.get('mean_top95_overlap', 1.0):.6f} |"
    )


def interpretation(payload: dict[str, Any]) -> str:
    variants = {
        row['variant']: row
        for row in payload['surface'].get('variants', [])
    }
    selector = variants.get('m679_selector')
    reference = variants.get('m678_bm25_reference')
    if not selector or not reference:
        return 'Missing selector or reference rows; M680 is incomplete.'
    selector_delta = selector['delta_vs_baseline']
    reference_delta = reference['delta_vs_baseline']
    if selector['summary']['mean_top95_overlap'] < 0.95:
        return (
            'Reject M679 for full-query promotion: the selector disturbs the '
            'preserved top95 head too much on full shared15.'
        )
    if (
        selector_delta['recall_at_100'] <= reference_delta['recall_at_100']
        or selector_delta['map_at_100'] <= reference_delta['map_at_100']
    ):
        return (
            'Do not promote M679 yet. It does not beat the BM25 top-k reference '
            'on full-query Recall and MAP together. Broaden teacher construction '
            'before increasing model depth.'
        )
    if selector_delta['recall_at_100'] <= 0.0:
        return (
            'Reject M679 for full-query promotion: Recall does not improve over '
            'the baseline.'
        )
    return (
        'M679 clears the full-query reference gate. The next stage should train '
        'a deeper retrieval-constrained generated-posting compiler using this '
        'selector as a teacher feature, then rerun full native shared15.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    teacher = load_teacher_events(args.teacher_events)
    datasets = set(parse_csv(args.datasets))
    teacher = {
        dataset: by_query
        for dataset, by_query in teacher.items()
        if dataset in datasets
    }
    train_events, _ = split_teacher_events(
        teacher,
        holdout_bucket=args.holdout_bucket,
        split_buckets=args.split_buckets,
    )
    variant = ExpansionVariant(
        candidate_count=args.selected_count,
        doc_atom_head=args.doc_atom_head,
        expansion_scale=args.expansion_scale,
        name='m680_selector_expansion',
        shared_boost=args.shared_boost,
    )
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        train_rows, train_counters = collect_training_rows(
            conn,
            args=args,
            train_events=train_events,
        )
        model, train_stats = train_selector(train_rows)
        train_stats['counters'] = train_counters
        for dataset in parse_csv(args.datasets):
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                model=model,
                variant=variant,
            ))
    surface = aggregate_surface(dataset_rows)
    output_json = args.output_json or args.output_root / 'm680_summary.json'
    output_md = args.output_md or args.output_root / 'm680_report.md'
    payload = {
        'config': {
            'doc_atom_head': args.doc_atom_head,
            'expansion_scale': args.expansion_scale,
            'holdout_bucket': args.holdout_bucket,
            'pool_size': args.pool_size,
            'selected_count': args.selected_count,
            'shared_boost': args.shared_boost,
            'split_buckets': args.split_buckets,
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'model': {
            'bias': model.bias,
            'means': model.means,
            'scales': model.scales,
            'weights': model.weights,
        },
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm680_candidate_selector_full_shared15_v1',
        'surface': surface,
        'train_stats': train_stats,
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
        'query_count': payload['surface'].get('baseline', {}).get(
            'query_count',
            0,
        ),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
