#!/usr/bin/env python3
"""Train M679 candidate-aware expansion selector.

M679 learns a small global selector over query-local BM25 tail candidates.  It
uses M675 promoted-positive events only on the training split to label which
tail candidates are useful, then evaluates held-out queries by selecting tail
candidate document atoms and running the expanded query through the native DB
scorer.
"""

from __future__ import annotations

import argparse
import json
import math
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
from audit_m676_generated_posting_delta_feasibility import top_overlap
from audit_m678_candidate_aware_query_expansion import ExpansionVariant
from audit_m678_candidate_aware_query_expansion import add_selected_target_share
from audit_m678_candidate_aware_query_expansion import expanded_query
from audit_m678_candidate_aware_query_expansion import select_bm25_tail_candidates
from audit_m678_candidate_aware_query_expansion import summarize_query_rows
from build_m675_retrieval_posting_teacher import load_doc_atoms
from build_m675_retrieval_posting_teacher import support_stats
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


DEFAULT_OUTPUT_ROOT = Path('runs/m679_candidate_aware_expansion_selector_v1')
FEATURE_NAMES = (
    'bm25_rank_recip',
    'bm25_score_log',
    'fused_rank_recip',
    'p1_rank_recip',
    'p1_score_log',
    'shared_atom_count',
    'shared_doc_abs_impact',
    'shared_query_abs_impact',
    'source_count',
    'top_head_missing',
    'top_head_shared',
)


@dataclass(frozen=True)
class SelectorModel:
    bias: float
    feature_names: tuple[str, ...]
    means: dict[str, float]
    scales: dict[str, float]
    weights: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M679 candidate-aware expansion selector.',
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


def ensure_eval_compat_args(args: argparse.Namespace) -> None:
    if not hasattr(args, 'k'):
        args.k = args.candidate_k


def query_map_for_dataset(args: argparse.Namespace, dataset: str) -> dict[str, QueryAtoms]:
    path = args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    return {
        query.query_id: query
        for query in parse_query_atoms(path, id_field='id')
    }


def candidate_pool(
    feature_rows: list[dict[str, Any]],
    *,
    pool_size: int,
    preserve_top_k: int,
) -> list[dict[str, Any]]:
    selected = select_bm25_tail_candidates(
        feature_rows,
        candidate_count=pool_size,
        preserve_top_k=preserve_top_k,
    )
    selected_set = set(selected)
    by_doc_id = {str(row['doc_id']): row for row in feature_rows}
    return [by_doc_id[doc_id] for doc_id in selected if doc_id in by_doc_id]


def signed_log(value: Any) -> float:
    if value is None:
        return 0.0
    number = float(value)
    return math.copysign(math.log1p(abs(number)), number)


def recip(value: Any) -> float:
    if value is None:
        return 0.0
    number = float(value)
    return 1.0 / max(1.0, number)


def candidate_features(
    *,
    doc_atoms: dict[str, Any] | None,
    query: QueryAtoms,
    row: dict[str, Any],
    support_head: int,
) -> dict[str, float]:
    support = support_stats(
        doc_atoms=doc_atoms,
        doc_atom_head=support_head,
        query_atom_ids=query.atom_ids,
        query_atom_impacts=query.atom_impacts,
    )
    return {
        'bm25_rank_recip': recip(row.get('bm25_rank')),
        'bm25_score_log': signed_log(row.get('bm25_score')),
        'fused_rank_recip': recip(row.get('fused_rank')),
        'p1_rank_recip': recip(row.get('p1_rank')),
        'p1_score_log': signed_log(row.get('p1_score')),
        'shared_atom_count': float(support['shared_atom_count']),
        'shared_doc_abs_impact': float(support['shared_doc_abs_impact']),
        'shared_query_abs_impact': float(support['shared_query_abs_impact']),
        'source_count': float(row.get('source_count') or 0.0),
        'top_head_missing': float(support['doc_top_head_missing']),
        'top_head_shared': float(support['doc_top_head_shared']),
    }


def train_selector(rows: list[dict[str, Any]]) -> tuple[SelectorModel, dict[str, Any]]:
    positives = [row for row in rows if row['label'] > 0]
    negatives = [row for row in rows if row['label'] <= 0]
    means = {}
    scales = {}
    weights = {}
    for name in FEATURE_NAMES:
        values = [float(row['features'][name]) for row in rows]
        means[name] = mean(values)
        variance = mean([(value - means[name]) ** 2 for value in values])
        scales[name] = math.sqrt(variance) or 1.0
        pos_mean = mean([float(row['features'][name]) for row in positives])
        neg_mean = mean([float(row['features'][name]) for row in negatives])
        weights[name] = (pos_mean - neg_mean) / scales[name]
    prior = len(positives) / max(1, len(rows))
    prior = min(0.99, max(0.01, prior))
    return SelectorModel(
        bias=math.log(prior / (1.0 - prior)),
        feature_names=FEATURE_NAMES,
        means=means,
        scales=scales,
        weights=weights,
    ), {
        'candidate_rows': len(rows),
        'negative_rows': len(negatives),
        'positive_rows': len(positives),
        'positive_share': prior,
        'top_weights': sorted(
            weights.items(),
            key=lambda item: -abs(item[1]),
        )[:8],
    }


def selector_score(model: SelectorModel, features: dict[str, float]) -> float:
    score = model.bias
    for name in model.feature_names:
        score += model.weights[name] * (
            (float(features[name]) - model.means[name]) / model.scales[name]
        )
    return score


def load_pool_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    doc_ids: set[str],
) -> dict[str, dict[str, Any]]:
    ensure_eval_compat_args(args)
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    return load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids,
    )


def collect_training_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    train_events: dict[str, dict[str, list[dict[str, Any]]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    counters: Counter[str] = Counter()
    for dataset, by_query in train_events.items():
        ensure_eval_compat_args(args)
        eval_args = build_eval_args(
            args,
            dataset=dataset,
            preserve_top_k=args.preserve_top_k,
        )
        queries = query_map_for_dataset(args, dataset)
        doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
        pools_by_query = {}
        doc_ids_to_load = set()
        for query_id, events in by_query.items():
            query = queries.get(query_id)
            if query is None:
                counters['missing_query'] += 1
                continue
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
            pools_by_query[query_id] = (query, events, pool)
            doc_ids_to_load.update(str(row['doc_id']) for row in pool)
        doc_atoms = load_pool_doc_atoms(
            conn,
            args=args,
            dataset=dataset,
            doc_ids=doc_ids_to_load,
        )
        for query_id, (query, events, pool) in pools_by_query.items():
            target_ids = {str(event['positive_doc_id']) for event in events}
            for row in pool:
                doc_id = str(row['doc_id'])
                rows.append({
                    'dataset': dataset,
                    'doc_id': doc_id,
                    'features': candidate_features(
                        doc_atoms=doc_atoms.get(doc_id),
                        query=query,
                        row=row,
                        support_head=args.support_head,
                    ),
                    'label': 1 if doc_id in target_ids else 0,
                    'query_id': query_id,
                })
    counters['candidate_rows'] = len(rows)
    counters['positive_rows'] = sum(int(row['label'] > 0) for row in rows)
    return rows, dict(counters)


def selected_docs_by_model(
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, dict[str, Any]],
    model: SelectorModel,
    pool: list[dict[str, Any]],
    query: QueryAtoms,
) -> list[str]:
    scored = []
    for row in pool:
        doc_id = str(row['doc_id'])
        features = candidate_features(
            doc_atoms=doc_atoms.get(doc_id),
            query=query,
            row=row,
            support_head=args.support_head,
        )
        scored.append((selector_score(model, features), doc_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for _, doc_id in scored[:args.selected_count]]


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    events_by_query: dict[str, list[dict[str, Any]]],
    model: SelectorModel,
    variant: ExpansionVariant,
) -> dict[str, Any]:
    ensure_eval_compat_args(args)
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
    baseline_rows = []
    m674_rows = []
    bm25_rows = []
    selector_rows = []
    pools_by_query = {}
    doc_ids_to_load = set()
    for query_id in query_ids:
        if query_id not in qrels:
            continue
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
    doc_atoms = load_pool_doc_atoms(
        conn,
        args=args,
        dataset=dataset,
        doc_ids=doc_ids_to_load,
    )
    for query_id, (query, feature_rows, pool) in pools_by_query.items():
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
        bm25_selected = [str(row['doc_id']) for row in pool[:args.selected_count]]
        selector_selected = selected_docs_by_model(
            args=args,
            doc_atoms=doc_atoms,
            model=model,
            pool=pool,
            query=query,
        )
        rows = (
            (baseline_rows, baseline_docs, None, None),
            (m674_rows, m674_docs, None, args.preserve_top_k),
        )
        for target_rows, docs, selected, overlap_k in rows:
            target_rows.append(query_result_row(
                baseline_docs=baseline_docs,
                docs=docs,
                event_doc_ids=event_doc_ids,
                events=events,
                overlap_k=overlap_k,
                qrels=qrels[query_id],
                selected=selected,
                candidate_k=args.candidate_k,
                query_id=query_id,
            ))
        for target_rows, selected in (
            (bm25_rows, bm25_selected),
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
                docs=delta_docs,
                event_doc_ids=event_doc_ids,
                events=events,
                overlap_k=args.preserve_top_k,
                qrels=qrels[query_id],
                selected=selected,
                candidate_k=args.candidate_k,
                query_id=query_id,
            ))
    baseline_summary = summarize_query_rows(baseline_rows)
    m674_summary = summarize_query_rows(m674_rows)
    bm25_summary = summarize_query_rows(bm25_rows)
    selector_summary = summarize_query_rows(selector_rows)
    return {
        'baseline': baseline_summary,
        'counters': {},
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


def query_result_row(
    *,
    baseline_docs: list[str],
    candidate_k: int,
    docs: list[str],
    event_doc_ids: set[str],
    events: list[dict[str, Any]],
    overlap_k: int | None,
    qrels: dict[str, float],
    query_id: str,
    selected: list[str] | None,
) -> dict[str, Any]:
    selected_set = set(selected or [])
    return {
        'event_count': len(events),
        'metrics': metrics_for_query(docs, qrels, candidate_k=candidate_k),
        'query_id': query_id,
        'selected_target_share': (
            len(selected_set & event_doc_ids) / len(event_doc_ids)
            if event_doc_ids else 0.0
        ),
        'target_hit_at_100': (
            len(set(docs[:100]) & event_doc_ids) / len(event_doc_ids)
            if event_doc_ids else 0.0
        ),
        'top95_overlap': (
            top_overlap(baseline_docs, docs, overlap_k)
            if overlap_k is not None else 1.0
        ),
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
    lines = [
        '# M679 Candidate-Aware Expansion Selector',
        '',
        (
            'M679 trains a small centroid selector over BM25 tail candidates. '
            'Evaluation is query-level held-out and uses the native DB scorer.'
        ),
        '',
        '## Held-Out Summary',
        '',
        '| Source | Queries | Target hit@100 | Recall@100 | MAP@100 | '
        'NDCG@10 | MRR@20 | Top95 overlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        metric_table_row('baseline', surface['baseline']),
        metric_table_row('m674', surface['m674']['summary']),
    ]
    for row in surface.get('variants', []):
        lines.append(metric_table_row(row['variant'], row['summary']))
    lines.extend([
        '',
        '## Train Signal',
        '',
        f"- Candidate rows: `{payload['train_stats']['candidate_rows']}`",
        f"- Positive rows: `{payload['train_stats']['positive_rows']}`",
        f"- Positive share: `{payload['train_stats']['positive_share']:.6f}`",
        '',
        'Top learned weights:',
        '',
    ])
    for name, value in payload['train_stats']['top_weights']:
        lines.append(f"- `{name}`: `{value:.6f}`")
    lines.extend(['', '## Decision', '', interpretation(payload)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    variants = {
        row['variant']: row
        for row in payload['surface'].get('variants', [])
    }
    selector = variants.get('m679_selector')
    reference = variants.get('m678_bm25_reference')
    if not selector or not reference:
        return 'Missing selector or reference rows; do not continue this route.'
    if selector['summary']['mean_top95_overlap'] < 0.95:
        return (
            'The selector disrupts the preserved head too much.  Add a stricter '
            'head guard before expanding the model.'
        )
    if selector['delta_vs_baseline']['recall_at_100'] <= 0.0:
        return (
            'The selector fails to improve held-out Recall.  Do not promote it.'
        )
    if (
        selector['summary']['target_hit_at_100']
        <= reference['summary']['target_hit_at_100']
    ):
        return (
            'The learned selector does not beat the BM25 top-k reference on '
            'target movement.  The current centroid selector is not enough; '
            'use richer query-conditioned features or broaden the teacher.'
        )
    return (
        'The selector beats the BM25 top-k reference on held-out target '
        'movement.  Promote to a fuller native shared15 validation.'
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
    train_events, test_events = split_teacher_events(
        teacher,
        holdout_bucket=args.holdout_bucket,
        split_buckets=args.split_buckets,
    )
    variant = ExpansionVariant(
        candidate_count=args.selected_count,
        doc_atom_head=args.doc_atom_head,
        expansion_scale=args.expansion_scale,
        name='m679_selector_expansion',
        shared_boost=args.shared_boost,
    )
    with psycopg.connect(args.dsn) as conn:
        train_rows, train_counters = collect_training_rows(
            conn,
            args=args,
            train_events=train_events,
        )
        model, train_stats = train_selector(train_rows)
        train_stats['counters'] = train_counters
        dataset_rows = [
            evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                events_by_query=by_query,
                model=model,
                variant=variant,
            )
            for dataset, by_query in test_events.items()
        ]
    surface = aggregate_surface(dataset_rows)
    add_selected_target_share(surface, dataset_rows)
    output_json = args.output_json or args.output_root / 'm679_summary.json'
    output_md = args.output_md or args.output_root / 'm679_report.md'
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
            'weights': model.weights,
        },
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm679_candidate_aware_expansion_selector_v1',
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
