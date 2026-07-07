#!/usr/bin/env python3
"""Train M682 balanced generated-posting compiler.

M682 is a conservative follow-up to M681.  It trains a small global query-side
atom boost/expansion table from the broader under-ranked-positive teacher, then
evaluates the result on both full shared15 and holdout-query native surfaces.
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
DEFAULT_OUTPUT_ROOT = Path('runs/m682_balanced_generated_posting_compiler_v1')


@dataclass(frozen=True)
class AtomCompiler:
    boosts: dict[int, float]
    expansion_rules: dict[int, list[tuple[int, float]]]
    strength: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M682 balanced generated-posting compiler.',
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
    parser.add_argument('--source-query-head', type=int, default=32)
    parser.add_argument('--positive-doc-head', type=int, default=12)
    parser.add_argument('--rules-per-source', type=int, default=8)
    parser.add_argument('--append-count', type=int, default=8)
    parser.add_argument('--expansion-scale', type=float, default=0.035)
    parser.add_argument('--boost-strengths', default='0.01,0.02,0.04')
    parser.add_argument('--max-boost', type=float, default=1.18)
    parser.add_argument('--min-boost', type=float, default=0.92)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-train-events-per-dataset', type=int, default=800)
    parser.add_argument('--max-train-events-per-query', type=int, default=4)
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


def grouped_teacher_events(
    path: Path,
    *,
    datasets: set[str],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for event in iter_jsonl(path):
        dataset = str(event['dataset'])
        if dataset not in datasets:
            continue
        grouped[dataset][str(event['query_id'])].append(event)
    return {
        dataset: dict(by_query)
        for dataset, by_query in grouped.items()
    }


def balanced_train_events(
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    max_per_dataset: int,
    max_per_query: int,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    selected: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for dataset, by_query in grouped.items():
        dataset_events = []
        for query_id in sorted(by_query):
            query_events = [
                event for event in by_query[query_id]
                if event.get('split') == 'train'
            ]
            query_events.sort(key=event_sort_key)
            if max_per_query > 0:
                query_events = query_events[:max_per_query]
            dataset_events.extend(query_events)
        dataset_events.sort(key=event_sort_key)
        if max_per_dataset > 0:
            dataset_events = dataset_events[:max_per_dataset]
        selected[dataset] = defaultdict(list)
        for event in dataset_events:
            selected[dataset][str(event['query_id'])].append(event)
        selected[dataset] = dict(selected[dataset])
    return selected


def event_sort_key(event: dict[str, Any]) -> tuple[Any, ...]:
    features = event.get('positive_doc_features') or {}
    return (
        str(event.get('query_id')),
        int(features.get('fused_rank') or 1_000_000_000),
        int(features.get('bm25_rank') or 1_000_000_000),
        str(event.get('positive_doc_id')),
    )


def query_map_for_dataset(args: argparse.Namespace, dataset: str) -> dict[str, QueryAtoms]:
    path = args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    return {
        query.query_id: query
        for query in parse_query_atoms(path, id_field='id')
    }


def query_top_pairs(query: QueryAtoms, top_k: int) -> list[tuple[int, float]]:
    pairs = [
        (int(atom_id), float(impact))
        for atom_id, impact in zip(
            query.atom_ids,
            query.atom_impacts,
            strict=False,
        )
    ]
    pairs.sort(key=lambda pair: (-abs(pair[1]), pair[0]))
    return pairs[:top_k]


def sign(value: float) -> float:
    return -1.0 if value < 0.0 else 1.0


def add_positive_signal(
    *,
    atom_scores: dict[int, float],
    doc_atoms: dict[str, Any],
    event: dict[str, Any],
    pair_scores: dict[tuple[int, int], float],
    query: QueryAtoms,
    source_query_head: int,
    target_doc_head: int,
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
    dense_weight = 0.50 if event.get('dense_hit_at_100') else 1.0
    bm25_rank = (event.get('positive_doc_features') or {}).get('bm25_rank')
    bm25_weight = 1.15 if bm25_rank is not None and int(bm25_rank) <= 50 else 1.0
    event_weight = dense_weight * bm25_weight
    for atom_id, query_weight in query_weights.items():
        doc_weight = doc_weights.get(atom_id)
        if doc_weight is None:
            continue
        direction = 1.0 if query_weight * doc_weight > 0.0 else -1.0
        atom_scores[atom_id] += (
            event_weight * direction * math.sqrt(abs(query_weight * doc_weight))
        )
    query_atoms = set(query_weights)
    targets = [
        (atom_id, impact)
        for atom_id, impact in top_doc_pairs(
            doc_atoms,
            append_count=target_doc_head,
        )
        if atom_id not in query_atoms
    ]
    for source_atom, source_weight in query_top_pairs(query, source_query_head):
        for target_atom, target_weight in targets:
            pair_scores[(source_atom, target_atom)] += (
                event_weight
                * abs(source_weight)
                * sign(target_weight)
                * math.sqrt(abs(target_weight))
            )


def quantile_norm(values: list[float], *, q: float) -> float:
    if not values:
        return 1.0
    ordered = sorted(abs(value) for value in values)
    index = min(len(ordered) - 1, max(0, int(q * (len(ordered) - 1))))
    return max(1.0, ordered[index])


def ensure_eval_compat_args(args: argparse.Namespace) -> None:
    if not hasattr(args, 'k'):
        args.k = args.candidate_k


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


def train_model(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    strength: float,
    train_events: dict[str, dict[str, list[dict[str, Any]]]],
) -> tuple[AtomCompiler, dict[str, Any]]:
    atom_scores: dict[int, float] = defaultdict(float)
    pair_scores: dict[tuple[int, int], float] = defaultdict(float)
    counters: Counter[str] = Counter()
    for dataset, by_query in train_events.items():
        queries = query_map_for_dataset(args, dataset)
        doc_ids = {
            str(event['positive_doc_id'])
            for events in by_query.values()
            for event in events
        }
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
                add_positive_signal(
                    atom_scores=atom_scores,
                    doc_atoms=positive_atoms,
                    event=event,
                    pair_scores=pair_scores,
                    query=query,
                    source_query_head=args.source_query_head,
                    target_doc_head=args.positive_doc_head,
                )
                counters['positive_event'] += 1
                if event.get('dense_hit_at_100'):
                    counters['dense_hit_event'] += 1
                else:
                    counters['dense_miss_event'] += 1
    atom_norm = quantile_norm(list(atom_scores.values()), q=0.90)
    boosts = {
        atom_id: max(
            args.min_boost,
            min(args.max_boost, 1.0 + strength * math.tanh(score / atom_norm)),
        )
        for atom_id, score in atom_scores.items()
    }
    pair_norm = quantile_norm(list(pair_scores.values()), q=0.90)
    per_source: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (source_atom, target_atom), score in pair_scores.items():
        per_source[source_atom].append((target_atom, math.tanh(score / pair_norm)))
    expansion_rules = {
        source_atom: sorted(
            rules,
            key=lambda item: (-abs(item[1]), item[0]),
        )[:args.rules_per_source]
        for source_atom, rules in per_source.items()
    }
    return AtomCompiler(
        boosts=boosts,
        expansion_rules=expansion_rules,
        strength=strength,
    ), {
        'atom_norm': atom_norm,
        'boost_atom_count': len(boosts),
        'counters': dict(counters),
        'expansion_rule_count': sum(len(value) for value in expansion_rules.values()),
        'pair_norm': pair_norm,
        'pair_source_count': len(expansion_rules),
        'strength': strength,
    }


def apply_model(
    *,
    args: argparse.Namespace,
    model: AtomCompiler,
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


def query_rows_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        key: mean([float(row['metrics'][key]) for row in rows])
        for key in METRIC_KEYS
    }
    summary['mean_top95_overlap'] = mean([
        float(row.get('top95_overlap', 1.0))
        for row in rows
    ])
    summary['query_count'] = len(rows)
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


def holdout_query_ids(
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for dataset, by_query in grouped.items():
        for query_id, events in by_query.items():
            if any(event.get('split') == 'holdout' for event in events):
                result[dataset].add(query_id)
    return result


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    holdout_queries: set[str],
    model: AtomCompiler,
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
    rows = {
        'full': {
            'baseline': [],
            'm674': [],
            'm682_model': [],
        },
        'holdout': {
            'baseline': [],
            'm674': [],
            'm682_model': [],
        },
    }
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
            for row in m670_order(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
            )
        ]
        model_query = apply_model(args=args, model=model, query=query)
        model_feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=model_query,
        )
        model_docs = [
            str(row['doc_id'])
            for row in baseline_order(model_feature_rows)
        ]
        per_source = {
            'baseline': query_result_row(
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                docs=baseline_docs,
                overlap_k=None,
                qrels=qrels[query_id],
                query_id=query_id,
            ),
            'm674': query_result_row(
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                docs=m674_docs,
                overlap_k=args.preserve_top_k,
                qrels=qrels[query_id],
                query_id=query_id,
            ),
            'm682_model': query_result_row(
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                docs=model_docs,
                overlap_k=args.preserve_top_k,
                qrels=qrels[query_id],
                query_id=query_id,
            ),
        }
        for source, row in per_source.items():
            rows['full'][source].append(row)
            if query_id in holdout_queries:
                rows['holdout'][source].append(row)
    return {
        'dataset': dataset,
        'full': summarize_source_rows(rows['full']),
        'holdout': summarize_source_rows(rows['holdout']),
    }


def summarize_source_rows(
    rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    baseline = query_rows_summary(rows['baseline'])
    m674 = query_rows_summary(rows['m674'])
    model = query_rows_summary(rows['m682_model'])
    return {
        'baseline': baseline,
        'm674': {
            'delta_vs_baseline': metric_delta(baseline, m674),
            'summary': m674,
        },
        'variants': [{
            'delta_vs_baseline': metric_delta(baseline, model),
            'delta_vs_m674': metric_delta(m674, model),
            'summary': model,
            'variant': 'm682_model',
        }],
    }


def aggregate_dataset_rows(
    dataset_rows: list[dict[str, Any]],
    *,
    surface_name: str,
) -> dict[str, Any]:
    selected = [row[surface_name] for row in dataset_rows]
    total = sum(int(row['baseline']['query_count']) for row in selected)
    if total <= 0:
        return {}

    def source(row: dict[str, Any], source_name: str) -> dict[str, Any]:
        if source_name == 'baseline':
            return row['baseline']
        if source_name == 'm674':
            return row['m674']['summary']
        for variant in row['variants']:
            if variant['variant'] == source_name:
                return variant['summary']
        raise KeyError(source_name)

    def weighted(source_name: str) -> dict[str, Any]:
        result = {
            key: sum(
                float(source(row, source_name)[key])
                * int(source(row, source_name)['query_count'])
                for row in selected
            ) / total
            for key in METRIC_KEYS
        }
        result['mean_top95_overlap'] = sum(
            float(source(row, source_name).get('mean_top95_overlap', 1.0))
            * int(source(row, source_name)['query_count'])
            for row in selected
        ) / total
        result['query_count'] = total
        return result

    baseline = weighted('baseline')
    m674 = weighted('m674')
    variants = []
    model = weighted('m682_model')
    variants.append({
        'delta_vs_baseline': metric_delta(baseline, model),
        'delta_vs_m674': metric_delta(m674, model),
        'summary': model,
        'variant': 'm682_model',
    })
    return {
        'baseline': baseline,
        'm674': {
            'delta_vs_baseline': metric_delta(baseline, m674),
            'summary': m674,
        },
        'variants': variants,
    }


def best_result(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not results:
        return None
    return max(
        results,
        key=lambda row: (
            row['surfaces']['holdout']['variants'][0]['delta_vs_baseline'][
                'recall_at_100'
            ],
            row['surfaces']['full']['variants'][0]['delta_vs_baseline'][
                'recall_at_100'
            ],
            row['surfaces']['full']['variants'][0]['summary'][
                'mean_top95_overlap'
            ],
            row['surfaces']['full']['variants'][0]['delta_vs_baseline'][
                'map_at_100'
            ],
        ),
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    best = payload['best_result']
    lines = [
        '# M682 Balanced Generated-Posting Compiler',
        '',
        (
            'M682 trains a conservative global query-side atom boost/expansion '
            'compiler from the M681 broader teacher, then evaluates through '
            'native full shared15 and holdout-query gates.'
        ),
        '',
        '## Best Strength',
        '',
        f"- Strength: `{best['strength'] if best else None}`",
        '',
    ]
    if best:
        for surface_name in ('full', 'holdout'):
            surface = best['surfaces'][surface_name]
            lines.extend([
                f'## {surface_name.title()} Surface',
                '',
                '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | '
                'Candidate UB | Top95 overlap |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
                metric_row('baseline', surface['baseline']),
                metric_row('m674', surface['m674']['summary']),
                metric_row('m682_model', surface['variants'][0]['summary']),
                '',
            ])
    lines.extend([
        '## Strength Sweep',
        '',
        '| Strength | Surface | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for result in payload['results']:
        for surface_name in ('full', 'holdout'):
            variant = result['surfaces'][surface_name]['variants'][0]
            delta = variant['delta_vs_baseline']
            summary = variant['summary']
            lines.append(
                f"| {result['strength']:.4f} | `{surface_name}` | "
                f"{delta['recall_at_100']:.6f} | "
                f"{delta['map_at_100']:.6f} | "
                f"{delta['ndcg_at_10']:.6f} | "
                f"{delta['mrr_at_20']:.6f} | "
                f"{delta['candidate_upper_bound']:.6f} | "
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
        return 'No result was produced; do not continue this route.'
    full = best['surfaces']['full']['variants'][0]
    holdout = best['surfaces']['holdout']['variants'][0]
    full_delta = full['delta_vs_baseline']
    holdout_delta = holdout['delta_vs_baseline']
    if full['summary']['mean_top95_overlap'] < 0.95:
        return (
            'Reject M682: full-query top95 preservation is below the floor. '
            'The broader teacher needs a stronger head-preservation objective.'
        )
    if (
        full_delta['recall_at_100'] <= 0.0
        or full_delta['map_at_100'] <= 0.0
        or holdout_delta['recall_at_100'] <= 0.0
    ):
        return (
            'Do not promote M682. The broader teacher did not produce a '
            'stable full/holdout Recall and MAP gain with this simple global '
            'compiler. The next step should use query-local candidate context '
            'or a learned per-query gate, not a larger global atom table.'
        )
    if full_delta['candidate_upper_bound'] < -1.0e-6:
        return (
            'Do not promote M682: candidate upper bound drops. Add an explicit '
            'CUB/head floor before scaling this route.'
        )
    return (
        'M682 clears the conservative full/holdout gate. Promote the broader '
        'teacher route to a deeper query-conditioned compiler.'
    )


def train_and_eval_strength(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    grouped_events: dict[str, dict[str, list[dict[str, Any]]]],
    holdout_queries: dict[str, set[str]],
    strength: float,
    train_events: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    model, train_stats = train_model(
        conn,
        args=args,
        strength=strength,
        train_events=train_events,
    )
    dataset_rows = [
        evaluate_dataset(
            conn,
            args=args,
            dataset=dataset,
            holdout_queries=holdout_queries.get(dataset, set()),
            model=model,
        )
        for dataset in parse_csv(args.datasets)
    ]
    return {
        'dataset_rows': dataset_rows,
        'strength': strength,
        'surfaces': {
            'full': aggregate_dataset_rows(dataset_rows, surface_name='full'),
            'holdout': aggregate_dataset_rows(dataset_rows, surface_name='holdout'),
        },
        'train_stats': train_stats,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(parse_csv(args.datasets))
    grouped = grouped_teacher_events(args.teacher_events, datasets=datasets)
    train_events = balanced_train_events(
        grouped,
        max_per_dataset=args.max_train_events_per_dataset,
        max_per_query=args.max_train_events_per_query,
    )
    holdout_queries = holdout_query_ids(grouped)
    with psycopg.connect(args.dsn) as conn:
        results = [
            train_and_eval_strength(
                conn,
                args=args,
                grouped_events=grouped,
                holdout_queries=holdout_queries,
                strength=strength,
                train_events=train_events,
            )
            for strength in parse_floats(args.boost_strengths)
        ]
    best = best_result(results)
    output_json = args.output_json or args.output_root / 'm682_summary.json'
    output_md = args.output_md or args.output_root / 'm682_report.md'
    payload = {
        'best_result': best,
        'config': {
            'append_count': args.append_count,
            'boost_strengths': parse_floats(args.boost_strengths),
            'expansion_scale': args.expansion_scale,
            'max_train_events_per_dataset': args.max_train_events_per_dataset,
            'max_train_events_per_query': args.max_train_events_per_query,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm682_balanced_generated_posting_compiler_v1',
        'teacher': {
            'dataset_count': len(grouped),
            'event_count': sum(
                len(events)
                for by_query in grouped.values()
                for events in by_query.values()
            ),
            'train_event_count': sum(
                len(events)
                for by_query in train_events.values()
                for events in by_query.values()
            ),
        },
        'results': results,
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
            best['surfaces']['full']['baseline']['query_count']
            if best else 0
        ),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
