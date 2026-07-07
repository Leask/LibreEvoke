#!/usr/bin/env python3
"""Train and audit M677 bounded atom boost compiler.

M677 is the first trainable step after M675/M676.  It learns global atom
boosts and atom-expansion pairs from M675 promoted-positive events, then
evaluates held-out event queries through the native DB scorer.  The learned
model only sees query atoms at inference time; qrels-positive document atoms are
used only to build the training signal.
"""

from __future__ import annotations

import argparse
import hashlib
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


DEFAULT_OUTPUT_ROOT = Path('runs/m677_bounded_atom_boost_compiler_v1')


@dataclass(frozen=True)
class AtomBoostModel:
    boosts: dict[int, float]
    expansion_rules: dict[int, list[tuple[int, float]]]
    norm: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M677 bounded atom boost compiler.',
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
    parser.add_argument('--positive-doc-head', type=int, default=12)
    parser.add_argument('--negative-doc-head', type=int, default=8)
    parser.add_argument('--source-query-head', type=int, default=32)
    parser.add_argument('--rules-per-source', type=int, default=8)
    parser.add_argument('--append-count', type=int, default=8)
    parser.add_argument('--expansion-scale', type=float, default=0.08)
    parser.add_argument('--boost-strengths', default='0.05,0.10,0.15')
    parser.add_argument('--max-boost', type=float, default=1.30)
    parser.add_argument('--min-boost', type=float, default=0.80)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--negative-weight', type=float, default=0.25)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--limit-test-queries', type=int, default=0)
    return parser.parse_args()


def stable_bucket(value: str, buckets: int) -> int:
    digest = hashlib.sha256(value.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') % buckets


def query_map_for_dataset(args: argparse.Namespace, dataset: str) -> dict[str, QueryAtoms]:
    path = args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    return {
        query.query_id: query
        for query in parse_query_atoms(path, id_field='id')
    }


def split_teacher_events(
    teacher: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    holdout_bucket: int,
    split_buckets: int,
) -> tuple[
    dict[str, dict[str, list[dict[str, Any]]]],
    dict[str, dict[str, list[dict[str, Any]]]],
]:
    train: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    test: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for dataset, by_query in teacher.items():
        for query_id, events in by_query.items():
            bucket = stable_bucket(f'{dataset}:{query_id}', split_buckets)
            target = test if bucket == holdout_bucket else train
            target[dataset][query_id] = events
    return train, test


def query_top_pairs(query: QueryAtoms, top_k: int) -> list[tuple[int, float]]:
    pairs = list(zip(query.atom_ids, query.atom_impacts, strict=False))
    pairs = [(int(atom_id), float(impact)) for atom_id, impact in pairs]
    pairs.sort(key=lambda pair: abs(pair[1]), reverse=True)
    return pairs[:top_k]


def sign(value: float) -> float:
    return -1.0 if value < 0.0 else 1.0


def add_shared_signal(
    *,
    atom_scores: dict[int, float],
    doc_atoms: dict[str, Any],
    multiplier: float,
    query: QueryAtoms,
) -> None:
    query_weights = {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            query.atom_ids,
            query.atom_impacts,
            strict=False,
        )
    }
    doc_weights = {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            doc_atoms.get('atom_ids', []),
            doc_atoms.get('atom_impacts', []),
            strict=False,
        )
    }
    for atom_id, query_weight in query_weights.items():
        doc_weight = doc_weights.get(atom_id)
        if doc_weight is None:
            continue
        direction = 1.0 if query_weight * doc_weight > 0.0 else -1.0
        atom_scores[atom_id] += (
            multiplier * direction * math.sqrt(abs(query_weight * doc_weight))
        )


def add_expansion_signal(
    *,
    doc_atoms: dict[str, Any],
    multiplier: float,
    pair_scores: dict[tuple[int, int], float],
    query: QueryAtoms,
    source_query_head: int,
    target_doc_head: int,
) -> None:
    query_atoms = {int(atom_id) for atom_id in query.atom_ids}
    sources = query_top_pairs(query, source_query_head)
    targets = [
        (atom_id, impact)
        for atom_id, impact in top_doc_pairs(
            doc_atoms,
            append_count=target_doc_head,
        )
        if atom_id not in query_atoms
    ]
    for source_atom, source_weight in sources:
        for target_atom, target_weight in targets:
            pair_scores[(source_atom, target_atom)] += (
                multiplier
                * abs(source_weight)
                * sign(target_weight)
                * math.sqrt(abs(target_weight))
            )


def load_dataset_doc_atoms(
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


def ensure_eval_compat_args(args: argparse.Namespace) -> None:
    if not hasattr(args, 'k'):
        args.k = args.candidate_k


def train_model(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    train_events: dict[str, dict[str, list[dict[str, Any]]]],
    strength: float,
) -> tuple[AtomBoostModel, dict[str, Any]]:
    atom_scores: dict[int, float] = defaultdict(float)
    pair_scores: dict[tuple[int, int], float] = defaultdict(float)
    counters: Counter[str] = Counter()
    for dataset, by_query in train_events.items():
        queries = query_map_for_dataset(args, dataset)
        qrels = load_qrels(conn, schema=args.base_schema, dataset=dataset)
        doc_ids = {
            str(event['positive_doc_id'])
            for events in by_query.values()
            for event in events
        }
        doc_ids.update({
            str(doc_id)
            for events in by_query.values()
            for event in events
            for doc_id in event.get('displaced_doc_ids', [])
        })
        doc_atoms = load_dataset_doc_atoms(
            conn,
            args=args,
            dataset=dataset,
            doc_ids=doc_ids,
        )
        for query_id, events in by_query.items():
            query = queries.get(query_id)
            if query is None:
                counters['missing_query'] += 1
                continue
            for event in events:
                positive_doc_id = str(event['positive_doc_id'])
                positive_atoms = doc_atoms.get(positive_doc_id)
                if positive_atoms is None:
                    counters['missing_positive_doc_atoms'] += 1
                    continue
                add_shared_signal(
                    atom_scores=atom_scores,
                    doc_atoms=positive_atoms,
                    multiplier=1.0,
                    query=query,
                )
                add_expansion_signal(
                    doc_atoms=positive_atoms,
                    multiplier=1.0,
                    pair_scores=pair_scores,
                    query=query,
                    source_query_head=args.source_query_head,
                    target_doc_head=args.positive_doc_head,
                )
                counters['positive_event'] += 1
                for doc_id in event.get('displaced_doc_ids', []):
                    rel = qrels.get(query_id, {}).get(str(doc_id), 0.0)
                    if rel > 0.0:
                        continue
                    negative_atoms = doc_atoms.get(str(doc_id))
                    if negative_atoms is None:
                        continue
                    add_shared_signal(
                        atom_scores=atom_scores,
                        doc_atoms=negative_atoms,
                        multiplier=-args.negative_weight,
                        query=query,
                    )
                    add_expansion_signal(
                        doc_atoms=negative_atoms,
                        multiplier=-args.negative_weight,
                        pair_scores=pair_scores,
                        query=query,
                        source_query_head=args.source_query_head,
                        target_doc_head=args.negative_doc_head,
                    )
                    counters['negative_doc'] += 1
    norm = max(
        1.0,
        sorted([abs(value) for value in atom_scores.values()] or [1.0])[
            int(0.90 * max(0, len(atom_scores) - 1))
        ],
    )
    boosts = {
        atom_id: max(
            args.min_boost,
            min(args.max_boost, 1.0 + strength * math.tanh(score / norm)),
        )
        for atom_id, score in atom_scores.items()
    }
    per_source: dict[int, list[tuple[int, float]]] = defaultdict(list)
    pair_norm = max(
        1.0,
        sorted([abs(value) for value in pair_scores.values()] or [1.0])[
            int(0.90 * max(0, len(pair_scores) - 1))
        ],
    )
    for (source_atom, target_atom), score in pair_scores.items():
        per_source[source_atom].append((target_atom, math.tanh(score / pair_norm)))
    expansion_rules = {
        source_atom: sorted(
            rules,
            key=lambda item: (-abs(item[1]), item[0]),
        )[:args.rules_per_source]
        for source_atom, rules in per_source.items()
    }
    stats = {
        'boost_atom_count': len(boosts),
        'counters': dict(counters),
        'expansion_rule_count': sum(len(v) for v in expansion_rules.values()),
        'pair_source_count': len(expansion_rules),
        'pair_score_norm': pair_norm,
        'shared_score_norm': norm,
        'strength': strength,
    }
    return AtomBoostModel(
        boosts=boosts,
        expansion_rules=expansion_rules,
        norm=norm,
    ), stats


def apply_model(
    *,
    args: argparse.Namespace,
    model: AtomBoostModel,
    query: QueryAtoms,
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
    for atom_id in list(weights):
        weights[atom_id] *= model.boosts.get(atom_id, 1.0)
    expansion_scores: dict[int, float] = defaultdict(float)
    for source_atom, source_weight in query_top_pairs(
        query,
        args.source_query_head,
    ):
        for target_atom, signed_score in model.expansion_rules.get(
            source_atom,
            [],
        ):
            if target_atom in weights:
                continue
            expansion_scores[target_atom] += abs(source_weight) * signed_score
    for target_atom, score in sorted(
        expansion_scores.items(),
        key=lambda item: (-abs(item[1]), item[0]),
    )[:args.append_count]:
        weights[target_atom] = args.expansion_scale * score
    ordered = sorted(
        weights.items(),
        key=lambda item: (
            item[0] not in original_atoms,
            -abs(item[1]),
            item[0],
        ),
    )
    if args.max_query_atoms > 0:
        ordered = ordered[:args.max_query_atoms]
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
    model: AtomBoostModel,
) -> dict[str, Any]:
    if not hasattr(args, 'k'):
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
    if args.limit_test_queries > 0:
        query_ids = query_ids[:args.limit_test_queries]
    qrels = load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    baseline_rows = []
    m674_rows = []
    model_rows = []
    counters: Counter[str] = Counter()
    for query_id in query_ids:
        if query_id not in qrels:
            counters['query_without_qrels'] += 1
            continue
        query = queries[query_id]
        event_doc_ids = {
            str(event['positive_doc_id'])
            for event in events_by_query[query_id]
        }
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
        model_query = apply_model(args=args, model=model, query=query)
        model_rows_raw = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=model_query,
        )
        model_docs = [str(row['doc_id']) for row in baseline_order(model_rows_raw)]
        event_count = len(events_by_query[query_id])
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
        model_rows.append({
            'event_count': event_count,
            'metrics': metrics_for_query(
                model_docs,
                qrels[query_id],
                candidate_k=args.candidate_k,
            ),
            'query_id': query_id,
            'target_hit_at_100': target_hit_share(model_docs, event_doc_ids),
            'top95_overlap': top_overlap(
                baseline_docs,
                model_docs,
                args.preserve_top_k,
            ),
        })
    baseline_summary = summarize_query_rows(baseline_rows)
    m674_summary = summarize_query_rows(m674_rows)
    model_summary = summarize_query_rows(model_rows)
    return {
        'baseline': baseline_summary,
        'counters': dict(counters),
        'dataset': dataset,
        'm674': {
            'delta_vs_baseline': metric_delta(baseline_summary, m674_summary),
            'summary': m674_summary,
        },
        'variants': [{
            'delta_vs_baseline': metric_delta(baseline_summary, model_summary),
            'delta_vs_m674': metric_delta(m674_summary, model_summary),
            'summary': model_summary,
            'variant': 'm677_model',
        }],
    }


def train_and_eval_strength(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    strength: float,
    test_events: dict[str, dict[str, list[dict[str, Any]]]],
    train_events: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    model, train_stats = train_model(
        conn,
        args=args,
        train_events=train_events,
        strength=strength,
    )
    dataset_rows = []
    for dataset, by_query in test_events.items():
        dataset_rows.append(evaluate_dataset(
            conn,
            args=args,
            dataset=dataset,
            events_by_query=by_query,
            model=model,
        ))
    surface = aggregate_surface(dataset_rows)
    return {
        'dataset_rows': dataset_rows,
        'strength': strength,
        'surface': surface,
        'train_stats': train_stats,
    }


def best_result(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not results:
        return None
    return max(
        results,
        key=lambda row: (
            row['surface']['variants'][0]['summary']['target_hit_at_100'],
            row['surface']['variants'][0]['delta_vs_baseline']['recall_at_100'],
            row['surface']['variants'][0]['summary']['mean_top95_overlap'],
            row['surface']['variants'][0]['delta_vs_baseline']['map_at_100'],
        ),
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    best = payload['best_result']
    lines = [
        '# M677 Bounded Atom Boost Compiler',
        '',
        (
            'M677 trains global atom boost and atom-expansion rules from M675 '
            'events, then evaluates held-out event queries through the native '
            'DB scorer. The model sees only query atoms at inference time.'
        ),
        '',
        '## Held-Out Summary',
        '',
        '| Source | Queries | Target hit@100 | Recall@100 | MAP@100 | '
        'NDCG@10 | MRR@20 | Top95 overlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    surface = best['surface'] if best else {}
    if surface:
        lines.append(metric_table_row('baseline', surface['baseline']))
        lines.append(metric_table_row('m674', surface['m674']['summary']))
        variant = surface['variants'][0]
        lines.append(metric_table_row(variant['variant'], variant['summary']))
    lines.extend([
        '',
        '## Strength Sweep',
        '',
        '| Strength | Target hit@100 | dRecall | dMAP | dNDCG | dMRR | Top95 overlap |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for result in payload['results']:
        variant = result['surface']['variants'][0]
        delta = variant['delta_vs_baseline']
        summary = variant['summary']
        lines.append(
            f"| {result['strength']:.3f} | "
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


def interpretation(payload: dict[str, Any]) -> str:
    best = payload['best_result']
    if not best:
        return 'No held-out result was produced; do not continue this route.'
    surface = best['surface']
    variant = surface['variants'][0]
    delta = variant['delta_vs_baseline']
    summary = variant['summary']
    if summary['mean_top95_overlap'] < 0.95:
        return (
            'The learned atom boost route is too disruptive to the preserved '
            'head. Do not scale it until a stronger head-preservation loss is '
            'introduced.'
        )
    if delta['recall_at_100'] <= 0.0 or delta['map_at_100'] <= 0.0:
        return (
            'The learned atom boost route does not improve held-out Recall and '
            'MAP together.  Broaden teacher construction before larger model '
            'training.'
        )
    if variant['delta_vs_m674']['recall_at_100'] < 0.0:
        return (
            'The learned model improves over baseline but remains below M674 '
            'deterministic rescue on Recall.  Keep it as a weak positive signal '
            'for compiler training, not as the next promoted scorer.'
        )
    return (
        'The learned model clears baseline and M674 on held-out Recall/MAP with '
        'head preservation.  Promote to a full shared15 native validation.'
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
    with psycopg.connect(args.dsn) as conn:
        results = [
            train_and_eval_strength(
                conn,
                args=args,
                strength=strength,
                test_events=test_events,
                train_events=train_events,
            )
            for strength in parse_floats(args.boost_strengths)
        ]
    best = best_result(results)
    output_json = args.output_json or args.output_root / 'm677_summary.json'
    output_md = args.output_md or args.output_root / 'm677_report.md'
    payload = {
        'best_result': best,
        'config': {
            'append_count': args.append_count,
            'boost_strengths': parse_floats(args.boost_strengths),
            'expansion_scale': args.expansion_scale,
            'holdout_bucket': args.holdout_bucket,
            'negative_weight': args.negative_weight,
            'split_buckets': args.split_buckets,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'results': results,
        'schema': 'm677_bounded_atom_boost_compiler_v1',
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
    best = payload['best_result']
    print(json.dumps({
        'best_strength': best['strength'] if best else None,
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'query_count': (
            best['surface']['baseline']['query_count'] if best else 0
        ),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
