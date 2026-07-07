#!/usr/bin/env python3
"""Audit M683 support-safe generated-posting boundary crossing.

M683 is an oracle feasibility audit, not a deployable model.  It uses M681
under-ranked qrels-positive documents at evaluation time to test whether a
query-local generated-posting delta can cross the top100 boundary while
preserving candidate upper bound and the protected head.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import mean
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import parse_csv
from audit_m676_generated_posting_delta_feasibility import parse_floats
from audit_m676_generated_posting_delta_feasibility import parse_ints
from audit_m676_generated_posting_delta_feasibility import target_hit_share
from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m676_generated_posting_delta_feasibility import top_overlap
from build_m675_retrieval_posting_teacher import load_doc_atoms
from build_m681_broader_retrieval_teacher import DEFAULT_OUTPUT_ROOT as M681_ROOT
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


DEFAULT_TEACHER_EVENTS = M681_ROOT / 'm681_teacher_events.jsonl'
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m683_support_safe_boundary_crossing_v1',
)


@dataclass(frozen=True)
class DeltaVariant:
    append_count: int
    delta_scale: float
    name: str
    shared_boost: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M683 support-safe boundary crossing.',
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
    parser.add_argument('--output-teacher-jsonl', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top95-floor', type=float, default=0.97)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--append-counts', default='4,8')
    parser.add_argument('--delta-scales', default='0.03,0.05')
    parser.add_argument('--shared-boosts', default='1.0,1.15')
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-events-per-query', type=int, default=6)
    parser.add_argument('--event-splits', default='train,holdout')
    parser.add_argument('--metric-tolerance', type=float, default=1.0e-9)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def build_variants(args: argparse.Namespace) -> list[DeltaVariant]:
    variants = []
    for append_count in parse_ints(args.append_counts):
        for delta_scale in parse_floats(args.delta_scales):
            for shared_boost in parse_floats(args.shared_boosts):
                variants.append(DeltaVariant(
                    append_count=append_count,
                    delta_scale=delta_scale,
                    name=(
                        f'append{append_count}_s{delta_scale:g}'
                        f'_shared{shared_boost:g}'
                    ),
                    shared_boost=shared_boost,
                ))
    return variants


def grouped_teacher_events(
    path: Path,
    *,
    datasets: set[str],
    splits: set[str],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for event in iter_jsonl(path):
        dataset = str(event['dataset'])
        if dataset not in datasets:
            continue
        if str(event.get('split')) not in splits:
            continue
        grouped[dataset][str(event['query_id'])].append(event)
    return {
        dataset: dict(by_query)
        for dataset, by_query in grouped.items()
    }


def event_sort_key(event: dict[str, Any]) -> tuple[Any, ...]:
    features = event.get('positive_doc_features') or {}
    return (
        bool(event.get('dense_hit_at_100')),
        int(features.get('fused_rank') or 1_000_000_000),
        int(features.get('bm25_rank') or 1_000_000_000),
        str(event.get('positive_doc_id')),
    )


def select_query_events(
    events: list[dict[str, Any]],
    *,
    max_events: int,
) -> list[dict[str, Any]]:
    selected = sorted(events, key=event_sort_key)
    if max_events > 0:
        selected = selected[:max_events]
    return selected


def query_map_for_dataset(args: argparse.Namespace, dataset: str) -> dict[str, QueryAtoms]:
    path = args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    return {
        query.query_id: query
        for query in parse_query_atoms(path, id_field='id')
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


def generated_query(
    *,
    max_query_atoms: int,
    positive_doc_atoms: list[dict[str, Any]],
    query: QueryAtoms,
    variant: DeltaVariant,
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
    for doc_atoms in positive_doc_atoms:
        for atom_id, impact in top_doc_pairs(
            doc_atoms,
            append_count=variant.append_count,
        ):
            if atom_id in weights:
                if weights[atom_id] * impact > 0.0:
                    weights[atom_id] *= variant.shared_boost
                continue
            weights[atom_id] = weights.get(atom_id, 0.0) + (
                variant.delta_scale * impact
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


def result_row(
    *,
    accepted: bool,
    baseline_docs: list[str],
    docs: list[str],
    event_count: int,
    event_doc_ids: set[str],
    preserve_top_k: int,
    qrels: dict[str, float],
    query_id: str,
    source: str,
    variant: str,
    candidate_k: int,
) -> dict[str, Any]:
    return {
        'accepted': accepted,
        'event_count': event_count,
        'metrics': metrics_for_query(docs, qrels, candidate_k=candidate_k),
        'query_id': query_id,
        'source': source,
        'target_hit_at_100': target_hit_share(docs, event_doc_ids),
        'top95_overlap': top_overlap(baseline_docs, docs, preserve_top_k),
        'variant': variant,
    }


def passes_support_gate(
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    tolerance: float,
    top95_floor: float,
) -> bool:
    return (
        candidate['top95_overlap'] >= top95_floor
        and candidate['metrics']['candidate_upper_bound']
        >= baseline['metrics']['candidate_upper_bound'] - tolerance
    )


def passes_rank_gate(
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    tolerance: float,
    top95_floor: float,
) -> bool:
    if not passes_support_gate(
        baseline=baseline,
        candidate=candidate,
        tolerance=tolerance,
        top95_floor=top95_floor,
    ):
        return False
    return (
        candidate['metrics']['ndcg_at_10']
        >= baseline['metrics']['ndcg_at_10'] - tolerance
        and candidate['metrics']['mrr_at_20']
        >= baseline['metrics']['mrr_at_20'] - tolerance
    )


def oracle_key(row: dict[str, Any]) -> tuple[float, ...]:
    metrics = row['metrics']
    return (
        float(metrics['recall_at_100']),
        float(metrics['map_at_100']),
        float(metrics['ndcg_at_10']),
        float(metrics['mrr_at_20']),
        float(row.get('target_hit_at_100', 0.0)),
        float(row.get('top95_overlap', 1.0)),
    )


def oracle_choice(
    *,
    baseline: dict[str, Any],
    candidates: list[dict[str, Any]],
    mode: str,
    tolerance: float,
    top95_floor: float,
) -> dict[str, Any]:
    passed = [baseline]
    for candidate in candidates:
        if mode == 'support_safe' and passes_support_gate(
            baseline=baseline,
            candidate=candidate,
            tolerance=tolerance,
            top95_floor=top95_floor,
        ):
            passed.append(candidate)
        elif mode == 'rank_safe' and passes_rank_gate(
            baseline=baseline,
            candidate=candidate,
            tolerance=tolerance,
            top95_floor=top95_floor,
        ):
            passed.append(candidate)
    best = max(passed, key=oracle_key)
    if best is baseline:
        return baseline
    copied = dict(best)
    copied['accepted'] = True
    copied['source'] = mode
    return copied


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    event_rows = [row for row in rows if int(row.get('event_count') or 0) > 0]
    summary = {
        key: mean([float(row['metrics'][key]) for row in rows])
        for key in METRIC_KEYS
    }
    summary['accepted_update_count'] = sum(
        1 for row in rows if row.get('accepted')
    )
    summary['event_query_count'] = len(event_rows)
    summary['mean_top95_overlap'] = mean([
        float(row.get('top95_overlap', 1.0))
        for row in rows
    ])
    summary['query_count'] = len(rows)
    summary['target_hit_at_100'] = mean([
        float(row.get('target_hit_at_100', 0.0))
        for row in event_rows
    ])
    return summary


def summarize_sources(
    rows_by_source: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    baseline = summarize_rows(rows_by_source['baseline'])
    result: dict[str, Any] = {
        'baseline': baseline,
        'sources': {},
    }
    for source, rows in rows_by_source.items():
        if source == 'baseline':
            continue
        summary = summarize_rows(rows)
        result['sources'][source] = {
            'delta_vs_baseline': metric_delta(baseline, summary),
            'summary': summary,
        }
    return result


def aggregate_sources(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(int(row['summary']['baseline']['query_count']) for row in dataset_rows)
    if total <= 0:
        return {}
    source_names = sorted({
        source
        for row in dataset_rows
        for source in row['summary']['sources']
    })

    def dataset_summary(row: dict[str, Any], source: str) -> dict[str, Any]:
        if source == 'baseline':
            return row['summary']['baseline']
        return row['summary']['sources'][source]['summary']

    def weighted(source: str) -> dict[str, Any]:
        summary = {
            key: sum(
                float(dataset_summary(row, source)[key])
                * int(dataset_summary(row, source)['query_count'])
                for row in dataset_rows
            ) / total
            for key in METRIC_KEYS
        }
        summary['accepted_update_count'] = sum(
            int(dataset_summary(row, source).get('accepted_update_count', 0))
            for row in dataset_rows
        )
        summary['event_query_count'] = sum(
            int(dataset_summary(row, source).get('event_query_count', 0))
            for row in dataset_rows
        )
        summary['mean_top95_overlap'] = sum(
            float(dataset_summary(row, source).get('mean_top95_overlap', 1.0))
            * int(dataset_summary(row, source)['query_count'])
            for row in dataset_rows
        ) / total
        summary['query_count'] = total
        event_total = summary['event_query_count']
        summary['target_hit_at_100'] = (
            sum(
                float(dataset_summary(row, source).get('target_hit_at_100', 0.0))
                * int(dataset_summary(row, source).get('event_query_count', 0))
                for row in dataset_rows
            ) / event_total
            if event_total > 0 else 0.0
        )
        return summary

    baseline = weighted('baseline')
    sources = {}
    for source in source_names:
        summary = weighted(source)
        sources[source] = {
            'delta_vs_baseline': metric_delta(baseline, summary),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'sources': sources,
    }


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    events_by_query: dict[str, list[dict[str, Any]]],
    variants: list[DeltaVariant],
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
    query_ids = query_ids_for_dataset(
        limit_queries=args.limit_queries,
        qrels=qrels,
        queries=queries,
    )
    selected_events_by_query = {
        query_id: select_query_events(
            events_by_query.get(query_id, []),
            max_events=args.max_events_per_query,
        )
        for query_id in query_ids
    }
    doc_ids_to_load = {
        str(event['positive_doc_id'])
        for events in selected_events_by_query.values()
        for event in events
    }
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    ) if doc_ids_to_load else {}
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    rows_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counters: Counter[str] = Counter()
    oracle_rows = []
    for query_id in query_ids:
        query = queries[query_id]
        events = selected_events_by_query.get(query_id, [])
        event_doc_ids = {str(event['positive_doc_id']) for event in events}
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
        baseline_docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        baseline = result_row(
            accepted=False,
            baseline_docs=baseline_docs,
            candidate_k=args.candidate_k,
            docs=baseline_docs,
            event_count=len(events),
            event_doc_ids=event_doc_ids,
            preserve_top_k=args.preserve_top_k,
            qrels=qrels[query_id],
            query_id=query_id,
            source='baseline',
            variant='baseline',
        )
        rows_by_source['baseline'].append(baseline)
        m674_docs = [
            str(row['doc_id'])
            for row in m670_order(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
            )
        ]
        m674 = result_row(
            accepted=True,
            baseline_docs=baseline_docs,
            candidate_k=args.candidate_k,
            docs=m674_docs,
            event_count=len(events),
            event_doc_ids=event_doc_ids,
            preserve_top_k=args.preserve_top_k,
            qrels=qrels[query_id],
            query_id=query_id,
            source='m674',
            variant='m674',
        )
        rows_by_source['m674'].append(m674)
        positive_atoms = [
            doc_atoms[str(event['positive_doc_id'])]
            for event in events
            if str(event['positive_doc_id']) in doc_atoms
        ]
        variant_rows = []
        if positive_atoms:
            counters['event_query_with_atoms'] += 1
            for variant in variants:
                delta_query = generated_query(
                    max_query_atoms=args.max_query_atoms,
                    positive_doc_atoms=positive_atoms,
                    query=query,
                    variant=variant,
                )
                variant_feature_rows = query_native_hybrid_feature_rows(
                    conn,
                    args=eval_args,
                    doc_ord_map_table=doc_ord_map_table,
                    query=delta_query,
                )
                variant_docs = [
                    str(row['doc_id'])
                    for row in baseline_order(variant_feature_rows)
                ]
                row = result_row(
                    accepted=True,
                    baseline_docs=baseline_docs,
                    candidate_k=args.candidate_k,
                    docs=variant_docs,
                    event_count=len(events),
                    event_doc_ids=event_doc_ids,
                    preserve_top_k=args.preserve_top_k,
                    qrels=qrels[query_id],
                    query_id=query_id,
                    source=variant.name,
                    variant=variant.name,
                )
                rows_by_source[variant.name].append(row)
                variant_rows.append(row)
        else:
            if events:
                counters['event_query_without_atoms'] += 1
            for variant in variants:
                copied = dict(baseline)
                copied['source'] = variant.name
                copied['variant'] = variant.name
                rows_by_source[variant.name].append(copied)
        support = oracle_choice(
            baseline=baseline,
            candidates=variant_rows,
            mode='support_safe',
            tolerance=args.metric_tolerance,
            top95_floor=args.top95_floor,
        )
        rank = oracle_choice(
            baseline=baseline,
            candidates=variant_rows,
            mode='rank_safe',
            tolerance=args.metric_tolerance,
            top95_floor=args.top95_floor,
        )
        rows_by_source['support_safe_oracle'].append(support)
        rows_by_source['rank_safe_oracle'].append(rank)
        oracle_rows.append(oracle_teacher_row(
            baseline=baseline,
            dataset=dataset,
            event_doc_ids=event_doc_ids,
            m674=m674,
            query_id=query_id,
            rank_choice=rank,
            support_choice=support,
        ))
    return {
        'counters': dict(counters),
        'dataset': dataset,
        'oracle_rows': oracle_rows,
        'summary': summarize_sources(rows_by_source),
    }


def best_source(surface: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    candidates = [
        (source, row)
        for source, row in surface.get('sources', {}).items()
        if source != 'm674'
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda item: (
            item[1]['delta_vs_baseline']['recall_at_100'],
            item[1]['delta_vs_baseline']['map_at_100'],
            item[1]['summary'].get('mean_top95_overlap', 1.0),
            item[1]['summary'].get('target_hit_at_100', 0.0),
        ),
    )


def metric_table_row(source: str, summary: dict[str, Any]) -> str:
    return (
        f"| `{source}` | "
        f"{int(summary['query_count'])} | "
        f"{int(summary.get('event_query_count', 0))} | "
        f"{int(summary.get('accepted_update_count', 0))} | "
        f"{summary.get('target_hit_at_100', 0.0):.6f} | "
        f"{summary['recall_at_100']:.6f} | "
        f"{summary['map_at_100']:.6f} | "
        f"{summary['ndcg_at_10']:.6f} | "
        f"{summary['mrr_at_20']:.6f} | "
        f"{summary['candidate_upper_bound']:.6f} | "
        f"{summary.get('mean_top95_overlap', 1.0):.6f} |"
    )


def delta_row(source: str, row: dict[str, Any]) -> str:
    delta = row['delta_vs_baseline']
    summary = row['summary']
    return (
        f"| `{source}` | "
        f"{delta['recall_at_100']:.6f} | "
        f"{delta['map_at_100']:.6f} | "
        f"{delta['ndcg_at_10']:.6f} | "
        f"{delta['mrr_at_20']:.6f} | "
        f"{delta['candidate_upper_bound']:.6f} | "
        f"{summary.get('mean_top95_overlap', 1.0):.6f} | "
        f"{summary.get('target_hit_at_100', 0.0):.6f} |"
    )


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        'accepted': bool(row.get('accepted')),
        'metrics': row['metrics'],
        'source': row.get('source'),
        'target_hit_at_100': row.get('target_hit_at_100', 0.0),
        'top95_overlap': row.get('top95_overlap', 1.0),
        'variant': row.get('variant'),
    }


def oracle_teacher_row(
    *,
    baseline: dict[str, Any],
    dataset: str,
    event_doc_ids: set[str],
    m674: dict[str, Any],
    query_id: str,
    rank_choice: dict[str, Any],
    support_choice: dict[str, Any],
) -> dict[str, Any]:
    return {
        'baseline': compact_row(baseline),
        'dataset': dataset,
        'event_doc_ids': sorted(event_doc_ids),
        'event_count': len(event_doc_ids),
        'm674': compact_row(m674),
        'query_id': query_id,
        'rank_safe_oracle': compact_row(rank_choice),
        'schema': 'm683_oracle_teacher_row_v1',
        'support_safe_oracle': compact_row(support_choice),
    }


def interpretation(payload: dict[str, Any]) -> str:
    surface = payload['surface']
    support = surface['sources'].get('support_safe_oracle')
    rank = surface['sources'].get('rank_safe_oracle')
    if not support or not rank:
        return 'No oracle result was produced; do not continue this route.'
    support_delta = support['delta_vs_baseline']
    rank_delta = rank['delta_vs_baseline']
    if support_delta['candidate_upper_bound'] < -1.0e-9:
        return (
            'Reject this delta family: support-safe oracle still loses '
            'candidate upper bound, which means the gate implementation is not '
            'actually support safe.'
        )
    if (
        support_delta['recall_at_100'] <= 0.0
        or support_delta['map_at_100'] <= 0.0
    ):
        return (
            'Support-safe boundary crossing is not visible with this generated '
            'posting shape. Do not train a model on it; change the proposal '
            'interface before continuing.'
        )
    if (
        rank_delta['recall_at_100'] > 0.0
        and rank_delta['map_at_100'] >= 0.0
        and rank_delta['ndcg_at_10'] >= 0.0
        and rank_delta['mrr_at_20'] >= 0.0
    ):
        return (
            'M683 finds a positive rank-safe oracle. The next step should train '
            'a query-local selector/compiler to approximate accepted deltas '
            'without qrels at inference.'
        )
    return (
        'M683 finds support-safe recall movement, but rank-safe movement is not '
        'strong enough. Continue only with a candidate-boundary objective that '
        'explicitly controls MAP/NDCG/MRR, not with larger raw deltas.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    surface = payload['surface']
    lines = [
        '# M683 Support-Safe Boundary Crossing Audit',
        '',
        (
            'M683 is a qrels-oracle feasibility audit. It uses M681 '
            'under-ranked positives at evaluation time to test whether '
            'query-local generated postings can cross the top100 boundary '
            'without losing candidate upper bound or protected head geometry.'
        ),
        '',
        '## Surface Summary',
        '',
        '| Source | Queries | Event queries | Accepted | Target hit@100 | '
        'Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
        metric_table_row('baseline', surface['baseline']),
    ]
    ordered_sources = ['m674', 'support_safe_oracle', 'rank_safe_oracle']
    ordered_sources.extend(
        source for source in sorted(surface['sources'])
        if source not in set(ordered_sources)
    )
    for source in ordered_sources:
        row = surface['sources'].get(source)
        if row:
            lines.append(metric_table_row(source, row['summary']))
    lines.extend([
        '',
        '## Delta vs Baseline',
        '',
        '| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | '
        'Target hit@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for source in ordered_sources:
        row = surface['sources'].get(source)
        if row:
            lines.append(delta_row(source, row))
    lines.extend([
        '',
        '## Dataset Summary',
        '',
        '| Dataset | Queries | Event queries | Support accepted | '
        'Rank accepted | Support dR | Support dMAP | Rank dR | Rank dMAP |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['dataset_rows']:
        summary = row['summary']
        support = summary['sources']['support_safe_oracle']
        rank = summary['sources']['rank_safe_oracle']
        lines.append(
            f"| `{row['dataset']}` | "
            f"{int(summary['baseline']['query_count'])} | "
            f"{int(summary['baseline']['event_query_count'])} | "
            f"{int(support['summary']['accepted_update_count'])} | "
            f"{int(rank['summary']['accepted_update_count'])} | "
            f"{support['delta_vs_baseline']['recall_at_100']:.6f} | "
            f"{support['delta_vs_baseline']['map_at_100']:.6f} | "
            f"{rank['delta_vs_baseline']['recall_at_100']:.6f} | "
            f"{rank['delta_vs_baseline']['map_at_100']:.6f} |"
        )
    lines.extend([
        '',
        '## Decision',
        '',
        interpretation(payload),
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    variants = build_variants(args)
    grouped = grouped_teacher_events(
        args.teacher_events,
        datasets=set(datasets),
        splits=set(parse_csv(args.event_splits)),
    )
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                events_by_query=grouped.get(dataset, {}),
                variants=variants,
            ))
    output_json = args.output_json or args.output_root / 'm683_summary.json'
    output_md = args.output_md or args.output_root / 'm683_report.md'
    output_teacher_jsonl = (
        args.output_teacher_jsonl
        or args.output_root / 'm683_oracle_rows.jsonl'
    )
    payload = {
        'config': {
            'append_counts': parse_ints(args.append_counts),
            'delta_scales': parse_floats(args.delta_scales),
            'event_splits': parse_csv(args.event_splits),
            'max_events_per_query': args.max_events_per_query,
            'shared_boosts': parse_floats(args.shared_boosts),
            'top95_floor': args.top95_floor,
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'teacher_jsonl': str(output_teacher_jsonl),
        },
        'schema': 'm683_support_safe_boundary_crossing_v1',
        'surface': aggregate_sources(dataset_rows),
        'teacher': {
            'dataset_count': len(grouped),
            'event_count': sum(
                len(events)
                for by_query in grouped.values()
                for events in by_query.values()
            ),
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    output_teacher_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_teacher_jsonl.open('w', encoding='utf-8') as handle:
        for dataset_row in dataset_rows:
            for row in dataset_row['oracle_rows']:
                handle.write(json.dumps(row, sort_keys=True) + '\n')
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'query_count': payload['surface']['baseline']['query_count'],
        'support_safe_delta': (
            payload['surface']['sources']['support_safe_oracle']
            ['delta_vs_baseline']['recall_at_100']
        ),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
