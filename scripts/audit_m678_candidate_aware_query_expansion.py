#!/usr/bin/env python3
"""Audit M678 candidate-aware query expansion.

M678 tests the concrete failure mode found by M677: global atom tables are too
shallow.  This audit uses query-local native candidate context instead.  At
inference time it selects high-BM25 tail candidates from the baseline native
hybrid result, reads their indexed atoms, and emits a bounded query expansion.

M675 events are used only as an evaluation surface: they define event queries
and target positives.  The expansion policy does not read qrels or target
positive IDs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import DEFAULT_TEACHER_EVENTS
from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import aggregate_surface
from audit_m676_generated_posting_delta_feasibility import load_teacher_events
from audit_m676_generated_posting_delta_feasibility import mean
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import metric_table_row
from audit_m676_generated_posting_delta_feasibility import parse_csv
from audit_m676_generated_posting_delta_feasibility import parse_floats
from audit_m676_generated_posting_delta_feasibility import target_hit_share
from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m676_generated_posting_delta_feasibility import top_overlap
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


DEFAULT_OUTPUT_ROOT = Path('runs/m678_candidate_aware_query_expansion_v1')


@dataclass(frozen=True)
class ExpansionVariant:
    candidate_count: int
    doc_atom_head: int
    expansion_scale: float
    name: str
    shared_boost: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M678 candidate-aware query expansion.',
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
    parser.add_argument('--candidate-counts', default='1,3')
    parser.add_argument('--doc-atom-heads', default='4,8')
    parser.add_argument('--expansion-scales', default='0.05')
    parser.add_argument('--shared-boosts', default='1.0,1.15')
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    parsed = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not parsed:
        raise ValueError('expected at least one integer')
    return parsed


def build_variants(args: argparse.Namespace) -> list[ExpansionVariant]:
    variants = []
    for candidate_count in parse_ints(args.candidate_counts):
        for doc_atom_head in parse_ints(args.doc_atom_heads):
            for expansion_scale in parse_floats(args.expansion_scales):
                for shared_boost in parse_floats(args.shared_boosts):
                    variants.append(ExpansionVariant(
                        candidate_count=candidate_count,
                        doc_atom_head=doc_atom_head,
                        expansion_scale=expansion_scale,
                        name=(
                            f'cand{candidate_count}_head{doc_atom_head}'
                            f'_s{expansion_scale:g}_shared{shared_boost:g}'
                        ),
                        shared_boost=shared_boost,
                    ))
    return variants


def ensure_eval_compat_args(args: argparse.Namespace) -> None:
    if not hasattr(args, 'k'):
        args.k = args.candidate_k


def query_map_for_dataset(args: argparse.Namespace, dataset: str) -> dict[str, QueryAtoms]:
    path = args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    return {
        query.query_id: query
        for query in parse_query_atoms(path, id_field='id')
    }


def select_bm25_tail_candidates(
    feature_rows: list[dict[str, Any]],
    *,
    candidate_count: int,
    preserve_top_k: int,
) -> list[str]:
    baseline = baseline_order(feature_rows)
    preserved = {str(row['doc_id']) for row in baseline[:preserve_top_k]}
    tail = [
        row for row in feature_rows
        if str(row['doc_id']) not in preserved
        and row.get('bm25_score') is not None
    ]
    tail.sort(key=lambda row: (
        -float(row.get('bm25_score') or 0.0),
        int(row.get('fused_rank') or 1_000_000_000),
        str(row['doc_id']),
    ))
    return [str(row['doc_id']) for row in tail[:candidate_count]]


def expanded_query(
    *,
    doc_atoms: list[dict[str, Any]],
    max_query_atoms: int,
    query: QueryAtoms,
    variant: ExpansionVariant,
) -> QueryAtoms:
    weights = {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            query.atom_ids,
            query.atom_impacts,
            strict=False,
        )
    }
    original_atoms = set(weights)
    for atoms in doc_atoms:
        for atom_id, impact in top_doc_pairs(
            atoms,
            append_count=variant.doc_atom_head,
        ):
            if atom_id in weights:
                if weights[atom_id] * impact > 0.0:
                    weights[atom_id] *= variant.shared_boost
                continue
            weights[atom_id] = weights.get(atom_id, 0.0) + (
                variant.expansion_scale * float(impact)
            )
    ordered = sorted(
        weights.items(),
        key=lambda item: (
            item[0] not in original_atoms,
            -abs(item[1]),
            item[0],
        ),
    )
    if max_query_atoms > 0:
        ordered = ordered[:max_query_atoms]
    return QueryAtoms(
        atom_ids=[atom_id for atom_id, _ in ordered],
        atom_impacts=[impact for _, impact in ordered],
        query_id=query.query_id,
        text=query.text,
    )


def summarize_query_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        key: mean([float(row['metrics'][key]) for row in rows])
        for key in METRIC_KEYS
    }
    summary['event_count'] = sum(int(row['event_count']) for row in rows)
    summary['mean_selected_target_share'] = mean([
        float(row.get('selected_target_share', 0.0))
        for row in rows
    ])
    summary['mean_top95_overlap'] = mean([
        float(row.get('top95_overlap', 1.0))
        for row in rows
    ])
    summary['query_count'] = len(rows)
    summary['target_hit_at_100'] = mean([
        float(row.get('target_hit_at_100', 0.0))
        for row in rows
    ])
    return summary


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    events_by_query: dict[str, list[dict[str, Any]]],
    variants: list[ExpansionVariant],
) -> dict[str, Any]:
    ensure_eval_compat_args(args)
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = query_map_for_dataset(args, dataset)
    query_ids = [
        query_id for query_id in events_by_query
        if query_id in queries
    ]
    if args.limit_queries > 0:
        query_ids = query_ids[:args.limit_queries]
    qrels = load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    baseline_rows = []
    m674_rows = []
    variant_rows = {variant.name: [] for variant in variants}
    feature_rows_by_query: dict[str, list[dict[str, Any]]] = {}
    selected_by_query: dict[str, dict[str, list[str]]] = defaultdict(dict)
    doc_ids_to_load: set[str] = set()
    counters: Counter[str] = Counter()
    for query_id in query_ids:
        if query_id not in qrels:
            counters['query_without_qrels'] += 1
            continue
        query = queries[query_id]
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
        feature_rows_by_query[query_id] = feature_rows
        for variant in variants:
            selected = select_bm25_tail_candidates(
                feature_rows,
                candidate_count=variant.candidate_count,
                preserve_top_k=args.preserve_top_k,
            )
            selected_by_query[query_id][variant.name] = selected
            doc_ids_to_load.update(selected)
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    for query_id, feature_rows in feature_rows_by_query.items():
        query = queries[query_id]
        events = events_by_query[query_id]
        event_doc_ids = {str(event['positive_doc_id']) for event in events}
        baseline_docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        m674_docs = [
            str(row['doc_id'])
            for row in m670_order(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
            )
        ]
        event_count = len(events)
        baseline_rows.append({
            'event_count': event_count,
            'metrics': metrics_for_query(
                baseline_docs,
                qrels[query_id],
                candidate_k=args.candidate_k,
            ),
            'query_id': query_id,
            'target_hit_at_100': target_hit_share(baseline_docs, event_doc_ids),
        })
        m674_rows.append({
            'event_count': event_count,
            'metrics': metrics_for_query(
                m674_docs,
                qrels[query_id],
                candidate_k=args.candidate_k,
            ),
            'query_id': query_id,
            'target_hit_at_100': target_hit_share(m674_docs, event_doc_ids),
            'top95_overlap': top_overlap(
                baseline_docs,
                m674_docs,
                args.preserve_top_k,
            ),
        })
        for variant in variants:
            selected_doc_ids = selected_by_query[query_id][variant.name]
            selected_atoms = [
                doc_atoms[doc_id] for doc_id in selected_doc_ids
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
            selected_targets = set(selected_doc_ids) & event_doc_ids
            variant_rows[variant.name].append({
                'event_count': event_count,
                'metrics': metrics_for_query(
                    delta_docs,
                    qrels[query_id],
                    candidate_k=args.candidate_k,
                ),
                'query_id': query_id,
                'selected_target_share': (
                    len(selected_targets) / len(event_doc_ids)
                    if event_doc_ids else 0.0
                ),
                'target_hit_at_100': target_hit_share(delta_docs, event_doc_ids),
                'top95_overlap': top_overlap(
                    baseline_docs,
                    delta_docs,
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


def best_variant(surface: dict[str, Any]) -> dict[str, Any] | None:
    variants = surface.get('variants', [])
    if not variants:
        return None
    return max(
        variants,
        key=lambda row: (
            row['summary']['target_hit_at_100'],
            row['delta_vs_baseline']['recall_at_100'],
            row['summary']['mean_top95_overlap'],
            row['delta_vs_baseline']['map_at_100'],
        ),
    )


def source_summary(row: dict[str, Any], source: str) -> dict[str, Any]:
    if source == 'baseline':
        return row[source]
    return row[source]['summary']


def add_selected_target_share(
    surface: dict[str, Any],
    dataset_rows: list[dict[str, Any]],
) -> None:
    total_queries = int(surface['baseline']['query_count'])
    if total_queries <= 0:
        return
    for source in ('baseline', 'm674'):
        summary = (
            surface[source]
            if source == 'baseline'
            else surface[source]['summary']
        )
        summary['mean_selected_target_share'] = sum(
            float(source_summary(row, source).get(
                'mean_selected_target_share',
                0.0,
            ))
            * int(source_summary(row, source)['query_count'])
            for row in dataset_rows
        ) / total_queries
    for variant in surface.get('variants', []):
        rows = [
            matched
            for dataset_row in dataset_rows
            for matched in dataset_row['variants']
            if matched['variant'] == variant['variant']
        ]
        variant['summary']['mean_selected_target_share'] = sum(
            float(row['summary'].get('mean_selected_target_share', 0.0))
            * int(row['summary']['query_count'])
            for row in rows
        ) / total_queries


def metric_row(source: str, summary: dict[str, Any]) -> str:
    return (
        f"| `{source}` | "
        f"{int(summary['query_count'])} | "
        f"{summary['target_hit_at_100']:.6f} | "
        f"{summary['recall_at_100']:.6f} | "
        f"{summary['map_at_100']:.6f} | "
        f"{summary['ndcg_at_10']:.6f} | "
        f"{summary['mrr_at_20']:.6f} | "
        f"{summary.get('mean_top95_overlap', 1.0):.6f} | "
        f"{summary.get('mean_selected_target_share', 0.0):.6f} |"
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    surface = payload['surface']
    best = best_variant(surface)
    lines = [
        '# M678 Candidate-Aware Query Expansion Audit',
        '',
        (
            'M678 expands query atoms from query-local BM25 tail candidates. '
            'M675 only defines the event-query evaluation surface; qrels and '
            'target-positive IDs are not used by the expansion policy.'
        ),
        '',
        '## Surface Summary',
        '',
        '| Source | Queries | Target hit@100 | Recall@100 | MAP@100 | '
        'NDCG@10 | MRR@20 | Top95 overlap | Selected target share |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        metric_row('baseline', surface['baseline']),
        metric_row('m674', surface['m674']['summary']),
    ]
    if best:
        lines.append(metric_row(best['variant'], best['summary']))
    lines.extend([
        '',
        '## Variant Grid',
        '',
        '| Variant | Target hit@100 | dRecall | dMAP | dNDCG | dMRR | '
        'Top95 overlap | Selected target share |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in surface.get('variants', []):
        summary = row['summary']
        delta = row['delta_vs_baseline']
        lines.append(
            f"| `{row['variant']}` | "
            f"{summary['target_hit_at_100']:.6f} | "
            f"{delta['recall_at_100']:.6f} | "
            f"{delta['map_at_100']:.6f} | "
            f"{delta['ndcg_at_10']:.6f} | "
            f"{delta['mrr_at_20']:.6f} | "
            f"{summary['mean_top95_overlap']:.6f} | "
            f"{summary['mean_selected_target_share']:.6f} |"
        )
    lines.extend(['', '## Decision', '', interpretation(payload)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    surface = payload['surface']
    best = best_variant(surface)
    if not best:
        return 'No variant was evaluated; do not continue this route.'
    summary = best['summary']
    delta = best['delta_vs_baseline']
    if summary['mean_top95_overlap'] < 0.95:
        return (
            'Candidate-aware expansion moves the query, but it disturbs the '
            'preserved head too much. Add a stricter head guard before any '
            'training step.'
        )
    if delta['recall_at_100'] <= 0.0 or delta['map_at_100'] <= 0.0:
        return (
            'Candidate-aware expansion does not improve Recall and MAP '
            'together. Do not train this policy directly.'
        )
    if best['delta_vs_m674']['recall_at_100'] < 0.0:
        return (
            'Candidate-aware expansion improves over baseline but remains below '
            'M674 deterministic rescue. Use it as a query-local teacher feature, '
            'not as a promoted scorer.'
        )
    return (
        'Candidate-aware expansion clears M674 on Recall/MAP with sufficient '
        'head preservation. Promote it to a full native shared15 validation.'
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
    variants = build_variants(args)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, by_query in teacher.items():
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                events_by_query=by_query,
                variants=variants,
            ))
    surface = aggregate_surface(dataset_rows)
    add_selected_target_share(surface, dataset_rows)
    output_json = args.output_json or args.output_root / 'm678_summary.json'
    output_md = args.output_md or args.output_root / 'm678_report.md'
    payload = {
        'config': {
            'candidate_counts': parse_ints(args.candidate_counts),
            'doc_atom_heads': parse_ints(args.doc_atom_heads),
            'expansion_scales': parse_floats(args.expansion_scales),
            'max_query_atoms': args.max_query_atoms,
            'preserve_top_k': args.preserve_top_k,
            'shared_boosts': parse_floats(args.shared_boosts),
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm678_candidate_aware_query_expansion_v1',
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
    best = best_variant(payload['surface'])
    print(json.dumps({
        'best_variant': best['variant'] if best else None,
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
