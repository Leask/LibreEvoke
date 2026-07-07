#!/usr/bin/env python3
"""Audit M676 generated-posting delta feasibility.

M676 is an oracle feasibility audit before training.  It uses M675 promoted
positive events to synthesize small query-side atom deltas, runs the mutated
queries through the native DB scorer, and measures whether such deltas can move
the target positives without destroying the preserved head.

This script intentionally does not claim a deployable model: it uses qrels
positive document atoms at evaluation time.  Its purpose is to decide whether a
bounded generated-posting compiler has a real target shape worth training.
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


DEFAULT_TEACHER_EVENTS = Path(
    'runs/m675_retrieval_posting_teacher_v1/m675_teacher_events.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m676_generated_posting_delta_feasibility_v1',
)
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


@dataclass(frozen=True)
class DeltaVariant:
    append_count: int
    delta_scale: float
    name: str
    shared_boost: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M676 generated-posting delta feasibility.',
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
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--append-counts', default='4,8')
    parser.add_argument('--delta-scales', default='0.05,0.10')
    parser.add_argument('--shared-boosts', default='1.0,1.25')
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
                raise ValueError(f'{path}:{line_no}: expected object')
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


def load_teacher_events(path: Path) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for event in iter_jsonl(path):
        grouped[str(event['dataset'])][str(event['query_id'])].append(event)
    return grouped


def query_map_for_dataset(args: argparse.Namespace, dataset: str) -> dict[str, QueryAtoms]:
    path = args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    return {
        query.query_id: query
        for query in parse_query_atoms(path, id_field='id')
    }


def top_doc_pairs(
    doc_atoms: dict[str, Any],
    *,
    append_count: int,
) -> list[tuple[int, float]]:
    pairs = [
        (int(atom_id), float(impact))
        for atom_id, impact in zip(
            doc_atoms.get('atom_ids', []),
            doc_atoms.get('atom_impacts', []),
            strict=False,
        )
    ]
    pairs.sort(key=lambda pair: abs(pair[1]), reverse=True)
    return pairs[:append_count]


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


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_query_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        key: mean([float(row['metrics'][key]) for row in rows])
        for key in METRIC_KEYS
    }
    summary['event_count'] = sum(int(row['event_count']) for row in rows)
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


def top_overlap(left: list[str], right: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(left[:k]) & set(right[:k])) / k


def metric_delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in METRIC_KEYS
    }


def target_hit_share(ranked_docs: list[str], event_doc_ids: set[str]) -> float:
    if not event_doc_ids:
        return 0.0
    top = set(ranked_docs[:100])
    return len(top & event_doc_ids) / len(event_doc_ids)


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
    query_ids = [
        query_id for query_id in events_by_query
        if query_id in queries
    ]
    if args.limit_queries > 0:
        query_ids = query_ids[:args.limit_queries]
    qrels = load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    doc_ids_to_load = {
        str(event['positive_doc_id'])
        for query_id in query_ids
        for event in events_by_query[query_id]
    }
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    baseline_rows = []
    m674_rows = []
    variant_rows = {variant.name: [] for variant in variants}
    counters: Counter[str] = Counter()
    for query_id in query_ids:
        if query_id not in qrels:
            counters['query_without_qrels'] += 1
            continue
        counters['query_with_qrels'] += 1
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
            for row in m670_order(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
            )
        ]
        baseline_rows.append({
            'event_count': len(events),
            'metrics': metrics_for_query(
                baseline_docs,
                qrels[query_id],
                candidate_k=args.candidate_k,
            ),
            'query_id': query_id,
            'target_hit_at_100': target_hit_share(baseline_docs, event_doc_ids),
        })
        m674_rows.append({
            'event_count': len(events),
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
        positive_atoms = [
            doc_atoms[str(event['positive_doc_id'])]
            for event in events
            if str(event['positive_doc_id']) in doc_atoms
        ]
        if not positive_atoms:
            counters['query_without_positive_atoms'] += 1
            continue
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
            variant_rows[variant.name].append({
                'event_count': len(events),
                'metrics': metrics_for_query(
                    variant_docs,
                    qrels[query_id],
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
        rows = []
        for dataset_row in dataset_rows:
            matched = [
                row for row in dataset_row['variants']
                if row['variant'] == name
            ]
            if matched:
                rows.append(matched[0])
        summary = {}
        for key in METRIC_KEYS:
            summary[key] = sum(
                float(row['summary'][key]) * int(row['summary']['query_count'])
                for row in rows
            ) / total_queries
        summary['mean_top95_overlap'] = sum(
            float(row['summary'].get('mean_top95_overlap', 1.0))
            * int(row['summary']['query_count'])
            for row in rows
        ) / total_queries
        summary['query_count'] = total_queries
        summary['target_hit_at_100'] = sum(
            float(row['summary'].get('target_hit_at_100', 0.0))
            * int(row['summary']['query_count'])
            for row in rows
        ) / total_queries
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


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    surface = payload['surface']
    best = best_variant(surface)
    lines = [
        '# M676 Generated-Posting Delta Feasibility Audit',
        '',
        (
            'This is an oracle feasibility audit. It uses M675 qrels-positive '
            'document atoms at evaluation time and is not a deployable model.'
        ),
        '',
        '## Surface Summary',
        '',
        '| Source | Queries | Target hit@100 | Recall@100 | MAP@100 | '
        'NDCG@10 | MRR@20 | Top95 overlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, summary in (
        ('baseline', surface['baseline']),
        ('m674', surface['m674']['summary']),
    ):
        lines.append(metric_table_row(source, summary))
    if best is not None:
        lines.append(metric_table_row(best['variant'], best['summary']))
    lines.extend([
        '',
        '## Variant Grid',
        '',
        '| Variant | Target hit@100 | dRecall vs baseline | '
        'dMAP vs baseline | dNDCG vs baseline | dMRR vs baseline | '
        'Top95 overlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in surface.get('variants', []):
        delta = row['delta_vs_baseline']
        summary = row['summary']
        lines.append(
            f"| `{row['variant']}` | "
            f"{summary['target_hit_at_100']:.6f} | "
            f"{delta['recall_at_100']:.6f} | "
            f"{delta['map_at_100']:.6f} | "
            f"{delta['ndcg_at_10']:.6f} | "
            f"{delta['mrr_at_20']:.6f} | "
            f"{summary['mean_top95_overlap']:.6f} |"
        )
    lines.extend([
        '',
        '## Decision',
        '',
        interpretation(payload),
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_table_row(source: str, summary: dict[str, Any]) -> str:
    return (
        f"| `{source}` | "
        f"{int(summary['query_count'])} | "
        f"{summary['target_hit_at_100']:.6f} | "
        f"{summary['recall_at_100']:.6f} | "
        f"{summary['map_at_100']:.6f} | "
        f"{summary['ndcg_at_10']:.6f} | "
        f"{summary['mrr_at_20']:.6f} | "
        f"{summary.get('mean_top95_overlap', 1.0):.6f} |"
    )


def interpretation(payload: dict[str, Any]) -> str:
    surface = payload['surface']
    best = best_variant(surface)
    if best is None:
        return 'No delta variant was evaluated; do not proceed to training.'
    best_summary = best['summary']
    m674_summary = surface['m674']['summary']
    if best_summary['mean_top95_overlap'] < 0.90:
        return (
            'Oracle deltas can be evaluated, but they disturb the preserved '
            'head too much.  Do not train this unconstrained delta shape; add '
            'a stronger head-overlap/support-preservation constraint first.'
        )
    if best_summary['target_hit_at_100'] <= m674_summary['target_hit_at_100']:
        return (
            'The best oracle delta does not beat the deterministic M674 target '
            'hit rate.  Use M675/M674 as a teacher source, but train a bounded '
            'compiler rather than copying this raw document-atom delta policy.'
        )
    return (
        'At least one oracle delta beats M674 on target movement while keeping '
        'a usable top95 overlap.  This supports a small M677 trainer over '
        'bounded query atom boosts, with strict native Recall/MAP gains and '
        'NDCG/MRR/head-overlap guards.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    variants = build_variants(args)
    teacher = load_teacher_events(args.teacher_events)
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
    output_json = (
        args.output_json
        or args.output_root / 'm676_delta_feasibility_summary.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm676_delta_feasibility_report.md'
    )
    payload = {
        'config': {
            'append_counts': parse_ints(args.append_counts),
            'candidate_k': args.candidate_k,
            'delta_scales': parse_floats(args.delta_scales),
            'max_query_atoms': args.max_query_atoms,
            'preserve_top_k': args.preserve_top_k,
            'shared_boosts': parse_floats(args.shared_boosts),
            'top_k': args.top_k,
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm676_generated_posting_delta_feasibility_v1',
        'surface': surface,
        'teacher_events': str(args.teacher_events),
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
