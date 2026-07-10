#!/usr/bin/env python3
"""M1187 qrels-free context-candidate generated posting replay.

M676 proved that oracle qrels-positive document atoms can move M675 event
queries in the native scorer.  M1187 removes the oracle document choice: it
selects proposal documents from retrieval context only, then appends/boosts
their atoms and replays the mutated query through the native DB path.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import DeltaVariant
from audit_m676_generated_posting_delta_feasibility import generated_query
from audit_m676_generated_posting_delta_feasibility import load_teacher_events
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import query_map_for_dataset
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows
from audit_m676_generated_posting_delta_feasibility import target_hit_share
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


DEFAULT_TEACHER_EVENTS = Path(
    'runs/m675_retrieval_posting_teacher_v1/m675_teacher_events.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1187_context_candidate_delta_replay_v1',
)
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


@dataclass(frozen=True)
class ContextVariant:
    delta: DeltaVariant
    name: str
    proposal_doc_count: int
    proposal_source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay qrels-free context-candidate posting deltas.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--teacher-events', type=Path, default=DEFAULT_TEACHER_EVENTS)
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
    parser.add_argument('--delta-scales', default='0.05,0.10')
    parser.add_argument('--shared-boosts', default='1.0')
    parser.add_argument('--proposal-sources',
                        default='bm25_tail,bm25_top,p1_tail,fused_tail')
    parser.add_argument('--proposal-doc-counts', default='1,3')
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def parse_ints(value: str) -> list[int]:
    parsed = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not parsed:
        raise ValueError('expected at least one integer')
    return parsed


def parse_floats(value: str) -> list[float]:
    parsed = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not parsed:
        raise ValueError('expected at least one float')
    return parsed


def build_context_variants(args: argparse.Namespace) -> list[ContextVariant]:
    variants = []
    for source in parse_csv(args.proposal_sources):
        for proposal_doc_count in parse_ints(args.proposal_doc_counts):
            for append_count in parse_ints(args.append_counts):
                for delta_scale in parse_floats(args.delta_scales):
                    for shared_boost in parse_floats(args.shared_boosts):
                        delta = DeltaVariant(
                            append_count=append_count,
                            delta_scale=delta_scale,
                            name=(
                                f'append{append_count}_s{delta_scale:g}'
                                f'_shared{shared_boost:g}'
                            ),
                            shared_boost=shared_boost,
                        )
                        variants.append(ContextVariant(
                            delta=delta,
                            name=(
                                f'{source}_docs{proposal_doc_count}_'
                                f'{delta.name}'
                            ),
                            proposal_doc_count=proposal_doc_count,
                            proposal_source=source,
                        ))
    return variants


def sorted_rows_for_source(
    feature_rows: list[dict[str, Any]],
    *,
    preserve_top_k: int,
    source: str,
) -> list[dict[str, Any]]:
    if source == 'bm25_tail':
        rows = [
            row for row in feature_rows
            if row.get('bm25_rank') is not None
            and int(row.get('fused_rank') or 1_000_000_000) > preserve_top_k
        ]
        return sorted(rows, key=lambda row: (int(row['bm25_rank']), row['doc_id']))
    if source == 'bm25_top':
        rows = [row for row in feature_rows if row.get('bm25_rank') is not None]
        return sorted(rows, key=lambda row: (int(row['bm25_rank']), row['doc_id']))
    if source == 'p1_tail':
        rows = [
            row for row in feature_rows
            if row.get('p1_rank') is not None
            and int(row.get('fused_rank') or 1_000_000_000) > preserve_top_k
        ]
        return sorted(rows, key=lambda row: (int(row['p1_rank']), row['doc_id']))
    if source == 'fused_tail':
        rows = [
            row for row in feature_rows
            if int(row.get('fused_rank') or 1_000_000_000) > preserve_top_k
        ]
        return sorted(rows, key=lambda row: (int(row['fused_rank']), row['doc_id']))
    raise ValueError(f'unknown proposal source: {source}')


def build_query_contexts(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    events_by_query: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    if not hasattr(args, 'k'):
        args.k = args.candidate_k
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = query_map_for_dataset(args, dataset)
    query_ids = [query_id for query_id in events_by_query if query_id in queries]
    if args.limit_queries > 0:
        query_ids = query_ids[:args.limit_queries]
    qrels = load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    contexts = {}
    doc_ids_to_load: set[str] = set()
    counters: Counter[str] = Counter()
    proposal_sources = parse_csv(args.proposal_sources)
    max_doc_count = max(parse_ints(args.proposal_doc_counts))

    for query_id in query_ids:
        if query_id not in qrels:
            counters['query_without_qrels'] += 1
            continue
        query = queries[query_id]
        events = events_by_query[query_id]
        event_doc_ids = {str(event['positive_doc_id']) for event in events}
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
        for source in proposal_sources:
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
            'event_count': len(events),
            'event_doc_ids': event_doc_ids,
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
    events_by_query: dict[str, list[dict[str, Any]]],
    variants: list[ContextVariant],
) -> dict[str, Any]:
    prepared = build_query_contexts(
        conn,
        args=args,
        dataset=dataset,
        events_by_query=events_by_query,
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
        event_doc_ids = context['event_doc_ids']
        baseline_rows.append({
            'event_count': context['event_count'],
            'metrics': metrics_for_query(
                baseline_docs,
                context['qrels'],
                candidate_k=args.candidate_k,
            ),
            'query_id': query_id,
            'target_hit_at_100': target_hit_share(baseline_docs, event_doc_ids),
        })
        m674_rows.append({
            'event_count': context['event_count'],
            'metrics': metrics_for_query(
                context['m674_docs'],
                context['qrels'],
                candidate_k=args.candidate_k,
            ),
            'query_id': query_id,
            'target_hit_at_100': target_hit_share(
                context['m674_docs'],
                event_doc_ids,
            ),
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
                'event_count': context['event_count'],
                'metrics': metrics_for_query(
                    variant_docs,
                    context['qrels'],
                    candidate_k=args.candidate_k,
                ),
                'query_id': query_id,
                'target_hit_at_100': target_hit_share(
                    variant_docs,
                    event_doc_ids,
                ),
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


def aggregate_surface(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_queries = sum(int(row['baseline']['query_count']) for row in dataset_rows)
    if total_queries == 0:
        return {}
    variant_names = [
        variant['variant']
        for variant in dataset_rows[0]['variants']
    ] if dataset_rows else []

    def source_summary(row: dict[str, Any], source: str) -> dict[str, Any]:
        if source == 'baseline':
            return row[source]
        return row[source]['summary']

    def weighted_summary(source: str) -> dict[str, Any]:
        summary = {}
        for key in METRIC_KEYS:
            summary[key] = sum(
                float(source_summary(row, source)[key])
                * int(source_summary(row, source)['query_count'])
                for row in dataset_rows
            ) / total_queries
        summary['mean_top95_overlap'] = sum(
            float(source_summary(row, source).get('mean_top95_overlap', 1.0))
            * int(source_summary(row, source)['query_count'])
            for row in dataset_rows
        ) / total_queries
        summary['query_count'] = total_queries
        summary['target_hit_at_100'] = sum(
            float(source_summary(row, source).get('target_hit_at_100', 0.0))
            * int(source_summary(row, source)['query_count'])
            for row in dataset_rows
        ) / total_queries
        return summary

    baseline = weighted_summary('baseline')
    m674 = weighted_summary('m674')
    variants = []
    for name in variant_names:
        rows = [
            matched[0]
            for dataset_row in dataset_rows
            if (matched := [
                row for row in dataset_row['variants']
                if row['variant'] == name
            ])
        ]
        if not rows:
            continue
        summary = {}
        query_denominator = sum(int(row['summary']['query_count']) for row in rows)
        if query_denominator == 0:
            continue
        for key in METRIC_KEYS:
            summary[key] = sum(
                float(row['summary'][key]) * int(row['summary']['query_count'])
                for row in rows
            ) / query_denominator
        summary['mean_top95_overlap'] = sum(
            float(row['summary'].get('mean_top95_overlap', 1.0))
            * int(row['summary']['query_count'])
            for row in rows
        ) / query_denominator
        summary['query_count'] = query_denominator
        summary['target_hit_at_100'] = sum(
            float(row['summary'].get('target_hit_at_100', 0.0))
            * int(row['summary']['query_count'])
            for row in rows
        ) / query_denominator
        variants.append({
            'delta_vs_baseline': metric_delta(baseline, summary),
            'delta_vs_m674': metric_delta(m674, summary),
            'summary': summary,
            'variant': name,
        })
    return {
        'baseline': baseline,
        'm674': {
            'delta_vs_baseline': metric_delta(baseline, m674),
            'summary': m674,
        },
        'variants': variants,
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
            + 1.0 * delta['candidate_upper_bound']
            + 0.10 * summary['target_hit_at_100']
            - 0.25 * max(0.0, 0.95 - summary['mean_top95_overlap'])
        )
        rows.append({**row, 'score': score})
    rows.sort(key=lambda item: item['score'], reverse=True)
    return rows


def metric_row(source: str, summary: dict[str, Any]) -> str:
    return (
        f'| `{source}` | {int(summary["query_count"])} | '
        f'{summary["target_hit_at_100"]:.6f} | '
        f'{summary["recall_at_100"]:.6f} | '
        f'{summary["map_at_100"]:.6f} | '
        f'{summary["ndcg_at_10"]:.6f} | '
        f'{summary["mrr_at_20"]:.6f} | '
        f'{summary.get("mean_top95_overlap", 1.0):.6f} |'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    surface = payload['surface']
    best = best_variants(surface)
    lines = [
        '# M1187 Context-Candidate Delta Replay',
        '',
        'M1187 removes the M676 qrels-positive doc oracle.  Proposal atoms come',
        'from qrels-free native retrieval context: BM25/P1/fused candidate docs.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- preserve_top_k: `{payload["config"]["preserve_top_k"]}`',
        f'- proposal_sources: `{payload["config"]["proposal_sources"]}`',
        '',
        '## Surface Summary',
        '',
        '| Source | Queries | Target hit@100 | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | Top95 overlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        metric_row('baseline', surface['baseline']),
        metric_row('m674', surface['m674']['summary']),
    ]
    if best:
        lines.append(metric_row(best[0]['variant'], best[0]['summary']))
    lines.extend([
        '',
        '## Best Variants',
        '',
        '| Variant | Target hit@100 | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in best[:20]:
        delta = row['delta_vs_baseline']
        summary = row['summary']
        lines.append(
            f'| `{row["variant"]}` | '
            f'{summary["target_hit_at_100"]:.6f} | '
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
        return 'No qrels-free context proposal variant was evaluated.'
    top = best[0]
    delta = top['delta_vs_baseline']
    summary = top['summary']
    if (
        delta['recall_at_100'] > 0.0
        and delta['map_at_100'] >= 0.0
        and delta['ndcg_at_10'] >= 0.0
        and delta['mrr_at_20'] >= 0.0
        and summary['mean_top95_overlap'] >= 0.95
    ):
        return (
            'At least one qrels-free context-candidate delta improves native '
            'event-query metrics while preserving the head.  The next step is '
            'a heldout source-selection policy, not a larger blind compiler.'
        )
    return (
        'Qrels-free context-candidate deltas do not yet reproduce the M676 '
        'oracle shape under the native gate.  Do not train this policy larger '
        'until proposal selection is improved.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    teacher = load_teacher_events(args.teacher_events)
    variants = build_context_variants(args)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            if dataset not in teacher:
                continue
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                events_by_query=teacher[dataset],
                variants=variants,
            ))
    surface = aggregate_surface(dataset_rows)
    output_json = args.output_json or (
        args.output_root / 'm1187_context_candidate_delta_summary.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1187_context_candidate_delta_report.md'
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
        'schema': 'm1187_context_candidate_delta_replay_v1',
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
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'best': best_variants(payload['surface'])[:8],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
