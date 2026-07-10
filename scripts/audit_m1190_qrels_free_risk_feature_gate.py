#!/usr/bin/env python3
"""M1190 qrels-free risk-feature gate for context posting deltas.

M1189 showed that a single top-k overlap threshold is too shallow.  M1190
extracts richer query-time features, trains a global gate on qrels-derived
labels, and evaluates it with leave-one-dataset-out replay.  The deployed
features remain qrels-free: native row ranks/scores, head overlaps, proposal
document stats, and atom perturbation stats.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1187_context_candidate_delta_replay import ContextVariant
from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1189_context_delta_overlap_gate import built_in_variants
from audit_m676_generated_posting_delta_feasibility import generated_query
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows
from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m676_generated_posting_delta_feasibility import top_overlap
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1190_qrels_free_risk_feature_gate_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train/evaluate qrels-free risk-feature delta gates.',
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
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def metric_utility(metrics: dict[str, float]) -> float:
    return (
        5.0 * float(metrics['recall_at_100'])
        + 3.0 * float(metrics['map_at_100'])
        + 2.0 * float(metrics['ndcg_at_10'])
        + 2.0 * float(metrics['mrr_at_20'])
        + float(metrics['candidate_upper_bound'])
    )


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def safe_min(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return min(values) if values else math.nan


def safe_max(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return max(values) if values else math.nan


def safe_mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return sum(values) / len(values) if values else math.nan


def query_impact_stats(query: QueryAtoms) -> dict[str, float]:
    impacts = [abs(float(value)) for value in query.atom_impacts]
    return {
        'query_atom_count': float(len(query.atom_ids)),
        'query_abs_impact_max': safe_max(impacts),
        'query_abs_impact_mean': safe_mean(impacts),
        'query_abs_impact_sum': sum(impacts),
    }


def generated_query_for_variant(
    *,
    args: argparse.Namespace,
    context: dict[str, Any],
    doc_atoms: dict[str, Any],
    variant: ContextVariant,
) -> QueryAtoms | None:
    proposal_doc_ids = context['proposal_docs'][variant.proposal_source][
        :variant.proposal_doc_count
    ]
    proposal_atoms = [
        doc_atoms[doc_id]
        for doc_id in proposal_doc_ids
        if doc_id in doc_atoms
    ]
    if not proposal_atoms:
        return None
    return generated_query(
        max_query_atoms=args.max_query_atoms,
        positive_doc_atoms=proposal_atoms,
        query=context['query'],
        variant=variant.delta,
    )


def docs_and_rows_for_variant(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    context: dict[str, Any],
    doc_atoms: dict[str, Any],
    doc_ord_map_table: str,
    variant: ContextVariant,
) -> tuple[list[str], list[dict[str, Any]], QueryAtoms | None]:
    delta_query = generated_query_for_variant(
        args=args,
        context=context,
        doc_atoms=doc_atoms,
        variant=variant,
    )
    if delta_query is None:
        return [], [], None
    feature_rows = query_native_hybrid_feature_rows(
        conn,
        args=context['eval_args'],
        doc_ord_map_table=doc_ord_map_table,
        query=delta_query,
    )
    docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
    return docs, feature_rows, delta_query


def source_row_map(feature_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['doc_id']): row for row in feature_rows}


def top_source_stats(
    *,
    prefix: str,
    docs: list[str],
    row_map: dict[str, dict[str, Any]],
    k: int,
) -> dict[str, float]:
    rows = [row_map.get(doc_id, {}) for doc_id in docs[:k]]
    source_counts = [finite(row.get('source_count')) for row in rows]
    bm25_ranks = [finite(row.get('bm25_rank')) for row in rows]
    p1_ranks = [finite(row.get('p1_rank')) for row in rows]
    bm25_scores = [finite(row.get('bm25_score')) for row in rows]
    p1_scores = [finite(row.get('p1_score')) for row in rows]
    dual = [
        1.0 if row.get('bm25_rank') is not None
        and row.get('p1_rank') is not None else 0.0
        for row in rows
    ]
    bm25_only = [
        1.0 if row.get('bm25_rank') is not None
        and row.get('p1_rank') is None else 0.0
        for row in rows
    ]
    return {
        f'{prefix}_bm25_only_share': safe_mean(bm25_only),
        f'{prefix}_bm25_rank_mean': safe_mean(bm25_ranks),
        f'{prefix}_bm25_rank_min': safe_min(bm25_ranks),
        f'{prefix}_bm25_score_max': safe_max(bm25_scores),
        f'{prefix}_bm25_score_mean': safe_mean(bm25_scores),
        f'{prefix}_dual_share': safe_mean(dual),
        f'{prefix}_p1_rank_mean': safe_mean(p1_ranks),
        f'{prefix}_p1_rank_min': safe_min(p1_ranks),
        f'{prefix}_p1_score_max': safe_max(p1_scores),
        f'{prefix}_p1_score_mean': safe_mean(p1_scores),
        f'{prefix}_source_count_mean': safe_mean(source_counts),
    }


def proposal_atom_stats(
    *,
    context: dict[str, Any],
    doc_atoms: dict[str, Any],
    variant: ContextVariant,
) -> dict[str, float]:
    query_atom_ids = {int(atom_id) for atom_id in context['query'].atom_ids}
    proposal_doc_ids = context['proposal_docs'][variant.proposal_source][
        :variant.proposal_doc_count
    ]
    proposal_pairs = []
    for doc_id in proposal_doc_ids:
        atoms = doc_atoms.get(doc_id)
        if atoms is None:
            continue
        proposal_pairs.extend(top_doc_pairs(
            atoms,
            append_count=variant.delta.append_count,
        ))
    atom_ids = [atom_id for atom_id, _ in proposal_pairs]
    unique_ids = set(atom_ids)
    shared_ids = unique_ids & query_atom_ids
    abs_impacts = [abs(float(impact)) for _, impact in proposal_pairs]
    return {
        'proposal_atom_abs_impact_max': safe_max(abs_impacts),
        'proposal_atom_abs_impact_mean': safe_mean(abs_impacts),
        'proposal_atom_count': float(len(atom_ids)),
        'proposal_atom_new_count': float(len(unique_ids - query_atom_ids)),
        'proposal_atom_new_share': (
            len(unique_ids - query_atom_ids) / len(unique_ids)
            if unique_ids else 0.0
        ),
        'proposal_atom_shared_count': float(len(shared_ids)),
        'proposal_atom_shared_share': (
            len(shared_ids) / len(unique_ids) if unique_ids else 0.0
        ),
        'proposal_atom_unique_count': float(len(unique_ids)),
    }


def ranking_overlap_features(
    *,
    aggressive_docs: list[str],
    baseline_docs: list[str],
    conservative_docs: list[str],
) -> dict[str, float]:
    features = {}
    for k in (10, 20, 50, 95, 100):
        aggr = top_overlap(baseline_docs, aggressive_docs, k)
        cons = top_overlap(baseline_docs, conservative_docs, k)
        aggr_cons = top_overlap(aggressive_docs, conservative_docs, k)
        features[f'aggressive_overlap_at_{k}'] = aggr
        features[f'aggressive_changed_at_{k}'] = 1.0 - aggr
        features[f'conservative_overlap_at_{k}'] = cons
        features[f'aggressive_conservative_overlap_at_{k}'] = aggr_cons
    return features


def entrant_features(
    *,
    aggressive_docs: list[str],
    baseline_docs: list[str],
    baseline_row_map: dict[str, dict[str, Any]],
) -> dict[str, float]:
    baseline_top100 = set(baseline_docs[:100])
    entrants = [doc_id for doc_id in aggressive_docs[:100]
                if doc_id not in baseline_top100]
    entrant_rows = [baseline_row_map.get(doc_id, {}) for doc_id in entrants]
    bm25_present = [1.0 if row.get('bm25_rank') is not None else 0.0
                    for row in entrant_rows]
    p1_present = [1.0 if row.get('p1_rank') is not None else 0.0
                  for row in entrant_rows]
    dual = [
        1.0 if row.get('bm25_rank') is not None
        and row.get('p1_rank') is not None else 0.0
        for row in entrant_rows
    ]
    return {
        'aggressive_entrant_bm25_rank_mean': safe_mean([
            finite(row.get('bm25_rank')) for row in entrant_rows
        ]),
        'aggressive_entrant_bm25_share': safe_mean(bm25_present),
        'aggressive_entrant_count': float(len(entrants)),
        'aggressive_entrant_dual_share': safe_mean(dual),
        'aggressive_entrant_fused_rank_mean': safe_mean([
            finite(row.get('fused_rank')) for row in entrant_rows
        ]),
        'aggressive_entrant_p1_share': safe_mean(p1_present),
    }


def build_features(
    *,
    aggressive_docs: list[str],
    aggressive_rows: list[dict[str, Any]],
    aggressive_query: QueryAtoms | None,
    baseline_docs: list[str],
    baseline_rows: list[dict[str, Any]],
    conservative_docs: list[str],
    context: dict[str, Any],
    doc_atoms: dict[str, Any],
    variants: dict[str, ContextVariant],
) -> dict[str, float]:
    baseline_row_map = source_row_map(baseline_rows)
    aggressive_row_map = source_row_map(aggressive_rows)
    proposal_docs = context['proposal_docs']['bm25_top'][:3]
    features = {}
    features.update(query_impact_stats(context['query']))
    features.update(ranking_overlap_features(
        aggressive_docs=aggressive_docs,
        baseline_docs=baseline_docs,
        conservative_docs=conservative_docs,
    ))
    features.update(entrant_features(
        aggressive_docs=aggressive_docs,
        baseline_docs=baseline_docs,
        baseline_row_map=baseline_row_map,
    ))
    features.update(top_source_stats(
        prefix='proposal_docs3',
        docs=proposal_docs,
        row_map=baseline_row_map,
        k=3,
    ))
    features.update(top_source_stats(
        prefix='aggressive_top10',
        docs=aggressive_docs,
        row_map=aggressive_row_map,
        k=10,
    ))
    features.update(top_source_stats(
        prefix='aggressive_top100',
        docs=aggressive_docs,
        row_map=aggressive_row_map,
        k=100,
    ))
    features.update(proposal_atom_stats(
        context=context,
        doc_atoms=doc_atoms,
        variant=variants['aggressive'],
    ))
    if aggressive_query is not None:
        aggr_ids = set(aggressive_query.atom_ids)
        base_ids = set(context['query'].atom_ids)
        features['aggressive_query_atom_count'] = float(len(aggressive_query.atom_ids))
        features['aggressive_query_new_atom_count'] = float(len(aggr_ids - base_ids))
        features['aggressive_query_new_atom_share'] = (
            len(aggr_ids - base_ids) / len(aggr_ids) if aggr_ids else 0.0
        )
    else:
        features['aggressive_query_atom_count'] = math.nan
        features['aggressive_query_new_atom_count'] = math.nan
        features['aggressive_query_new_atom_share'] = math.nan
    return features


def query_row(
    *,
    gate_take: float,
    metrics: dict[str, float],
    query_id: str,
    top95_overlap_value: float,
) -> dict[str, Any]:
    return {
        'event_count': 0,
        'gate_take': gate_take,
        'metrics': metrics,
        'query_id': query_id,
        'target_hit_at_100': 0.0,
        'top95_overlap': top95_overlap_value,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_query_rows(rows)
    summary['gate_take_rate'] = mean([
        float(row.get('gate_take', 0.0))
        for row in rows
    ])
    return summary


def collect_dataset_examples(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    variants: dict[str, ContextVariant],
) -> dict[str, Any]:
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=list(variants.values()),
    )
    examples = []
    counters = Counter(prepared['counters'])
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    for query_id, context in prepared['contexts'].items():
        baseline_docs = context['baseline_docs']
        qrels = context['qrels']
        baseline_metrics = metrics_for_query(
            baseline_docs,
            qrels,
            candidate_k=args.candidate_k,
        )
        aggressive_docs, aggressive_rows, aggressive_query = docs_and_rows_for_variant(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            variant=variants['aggressive'],
        )
        conservative_docs, _, _ = docs_and_rows_for_variant(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            variant=variants['conservative'],
        )
        if not aggressive_docs:
            aggressive_docs = baseline_docs
            aggressive_rows = []
            counters['aggressive_missing_atoms'] += 1
        if not conservative_docs:
            conservative_docs = baseline_docs
            counters['conservative_missing_atoms'] += 1
        aggressive_metrics = metrics_for_query(
            aggressive_docs,
            qrels,
            candidate_k=args.candidate_k,
        )
        conservative_metrics = metrics_for_query(
            conservative_docs,
            qrels,
            candidate_k=args.candidate_k,
        )
        baseline_rows = query_native_hybrid_feature_rows(
            conn,
            args=context['eval_args'],
            doc_ord_map_table=doc_ord_map_table,
            query=context['query'],
        )
        features = build_features(
            aggressive_docs=aggressive_docs,
            aggressive_rows=aggressive_rows,
            aggressive_query=aggressive_query,
            baseline_docs=baseline_docs,
            baseline_rows=baseline_rows,
            conservative_docs=conservative_docs,
            context=context,
            doc_atoms=doc_atoms,
            variants=variants,
        )
        aggressive_utility = metric_utility(aggressive_metrics)
        conservative_utility = metric_utility(conservative_metrics)
        baseline_utility = metric_utility(baseline_metrics)
        label = 1 if aggressive_utility >= conservative_utility else 0
        safe_label = 1 if aggressive_utility >= max(
            conservative_utility,
            baseline_utility,
        ) else 0
        examples.append({
            'aggressive_metrics': aggressive_metrics,
            'baseline_metrics': baseline_metrics,
            'conservative_metrics': conservative_metrics,
            'dataset': dataset,
            'features': features,
            'label_aggressive_over_conservative': label,
            'label_aggressive_safe': safe_label,
            'query_id': query_id,
            'top95_overlap': features['aggressive_overlap_at_95'],
            'utility_aggressive': aggressive_utility,
            'utility_baseline': baseline_utility,
            'utility_conservative': conservative_utility,
        })
    return {
        'counters': dict(counters),
        'dataset': dataset,
        'examples': examples,
    }


def feature_names(examples: list[dict[str, Any]]) -> list[str]:
    names = sorted({
        name for example in examples
        for name in example['features']
    })
    return names


def feature_matrix(
    examples: list[dict[str, Any]],
    names: list[str],
) -> np.ndarray:
    return np.array([
        [finite(example['features'].get(name)) for name in names]
        for example in examples
    ], dtype=np.float64)


def make_model(name: str) -> Any:
    if name == 'logistic':
        return make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1190,
            ),
        )
    if name == 'hgb':
        return make_pipeline(
            SimpleImputer(strategy='median'),
            HistGradientBoostingClassifier(
                l2_regularization=0.05,
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=15,
                random_state=1190,
            ),
        )
    raise ValueError(f'unknown model: {name}')


def rows_for_examples(
    examples: list[dict[str, Any]],
    *,
    probabilities: np.ndarray | None = None,
    threshold: float = 0.5,
    source: str,
) -> list[dict[str, Any]]:
    rows = []
    for index, example in enumerate(examples):
        if source == 'baseline':
            metrics = example['baseline_metrics']
            gate_take = 0.0
            top95 = 1.0
        elif source == 'aggressive':
            metrics = example['aggressive_metrics']
            gate_take = 1.0
            top95 = float(example['top95_overlap'])
        elif source == 'conservative':
            metrics = example['conservative_metrics']
            gate_take = 1.0
            top95 = float(example['features']['conservative_overlap_at_95'])
        elif source == 'oracle_pair':
            take = (
                example['utility_aggressive']
                >= example['utility_conservative']
            )
            metrics = (
                example['aggressive_metrics'] if take
                else example['conservative_metrics']
            )
            gate_take = 1.0 if take else 0.0
            top95 = (
                float(example['top95_overlap']) if take
                else float(example['features']['conservative_overlap_at_95'])
            )
        elif source == 'oracle_best3':
            choices = [
                ('baseline', example['utility_baseline']),
                ('aggressive', example['utility_aggressive']),
                ('conservative', example['utility_conservative']),
            ]
            choice = max(choices, key=lambda item: item[1])[0]
            metrics = example[f'{choice}_metrics']
            gate_take = 1.0 if choice == 'aggressive' else 0.0
            top95 = (
                float(example['top95_overlap']) if choice == 'aggressive'
                else float(example['features'].get(
                    'conservative_overlap_at_95',
                    1.0,
                ))
            )
        elif source == 'model':
            if probabilities is None:
                raise ValueError('model source requires probabilities')
            take = float(probabilities[index]) >= threshold
            metrics = (
                example['aggressive_metrics'] if take
                else example['conservative_metrics']
            )
            gate_take = 1.0 if take else 0.0
            top95 = (
                float(example['top95_overlap']) if take
                else float(example['features']['conservative_overlap_at_95'])
            )
        else:
            raise ValueError(f'unknown source: {source}')
        rows.append(query_row(
            gate_take=gate_take,
            metrics=metrics,
            query_id=f'{example["dataset"]}:{example["query_id"]}',
            top95_overlap_value=top95,
        ))
    return rows


def select_threshold(
    examples: list[dict[str, Any]],
    probabilities: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    baseline = summarize_rows(rows_for_examples(examples, source='baseline'))
    best_threshold = 0.5
    best_summary = {}
    best_score = -1.0e9
    for threshold in np.linspace(0.05, 0.95, 19):
        rows = rows_for_examples(
            examples,
            probabilities=probabilities,
            source='model',
            threshold=float(threshold),
        )
        summary = summarize_rows(rows)
        delta = metric_delta(baseline, summary)
        score = (
            5.0 * delta['recall_at_100']
            + 3.0 * delta['map_at_100']
            + 2.0 * delta['ndcg_at_10']
            + 2.0 * delta['mrr_at_20']
            + delta['candidate_upper_bound']
        )
        if delta['candidate_upper_bound'] < 0.0:
            score -= 10.0 * abs(delta['candidate_upper_bound'])
        if delta['map_at_100'] < 0.0:
            score -= 5.0 * abs(delta['map_at_100'])
        if delta['ndcg_at_10'] < 0.0:
            score -= 5.0 * abs(delta['ndcg_at_10'])
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_summary = {
                'delta': delta,
                'score': score,
                'summary': summary,
            }
    return best_threshold, best_summary


def summarize_source(
    examples: list[dict[str, Any]],
    *,
    probabilities: np.ndarray | None = None,
    source: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    rows = rows_for_examples(
        examples,
        probabilities=probabilities,
        source=source,
        threshold=threshold,
    )
    return summarize_rows(rows)


def cross_validated_model_surface(
    examples: list[dict[str, Any]],
    *,
    model_name: str,
    names: list[str],
) -> dict[str, Any]:
    by_dataset = sorted({example['dataset'] for example in examples})
    all_rows = []
    folds = []
    for heldout in by_dataset:
        train = [example for example in examples if example['dataset'] != heldout]
        test = [example for example in examples if example['dataset'] == heldout]
        y_train = np.array([
            int(example['label_aggressive_over_conservative'])
            for example in train
        ])
        if len(set(y_train.tolist())) < 2:
            threshold = 1.0
            test_prob = np.zeros(len(test), dtype=np.float64)
            train_info = {'reason': 'single_class_train'}
        else:
            model = make_model(model_name)
            train_x = feature_matrix(train, names)
            test_x = feature_matrix(test, names)
            model.fit(train_x, y_train)
            train_prob = model.predict_proba(train_x)[:, 1]
            threshold, train_info = select_threshold(train, train_prob)
            test_prob = model.predict_proba(test_x)[:, 1]
        rows = rows_for_examples(
            test,
            probabilities=test_prob,
            source='model',
            threshold=threshold,
        )
        all_rows.extend(rows)
        folds.append({
            'heldout_dataset': heldout,
            'query_count': len(test),
            'selected_threshold': threshold,
            'take_rate': mean([float(row['gate_take']) for row in rows]),
            'train_selection': train_info,
        })
    return {
        'folds': folds,
        'summary': summarize_rows(all_rows),
    }


def surface_summary(examples: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = summarize_source(examples, source='baseline')
    sources = {}
    for source in (
        'aggressive',
        'conservative',
        'oracle_pair',
        'oracle_best3',
    ):
        summary = summarize_source(examples, source=source)
        sources[source] = {
            'delta_vs_baseline': metric_delta(baseline, summary),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'sources': sources,
    }


def model_score(row: dict[str, Any]) -> float:
    delta = row['delta_vs_baseline']
    return (
        5.0 * delta['recall_at_100']
        + 3.0 * delta['map_at_100']
        + 2.0 * delta['ndcg_at_10']
        + 2.0 * delta['mrr_at_20']
        + delta['candidate_upper_bound']
    )


def source_rows_for_report(payload: dict[str, Any]) -> list[dict[str, Any]]:
    surface = payload['surface']
    rows = []
    for source, value in surface['sources'].items():
        row = {
            'delta_vs_baseline': value['delta_vs_baseline'],
            'score': model_score(value),
            'summary': value['summary'],
            'variant': source,
        }
        rows.append(row)
    for model_name, value in payload['cv_models'].items():
        summary = value['summary']
        delta = metric_delta(surface['baseline'], summary)
        row = {
            'delta_vs_baseline': delta,
            'score': model_score({'delta_vs_baseline': delta}),
            'summary': summary,
            'variant': f'cv_{model_name}',
        }
        rows.append(row)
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
        f'{summary.get("mean_top95_overlap", 1.0):.6f} | '
        f'{summary.get("gate_take_rate", 0.0):.6f} |'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    ranked = source_rows_for_report(payload)
    lines = [
        '# M1190 Qrels-Free Risk Feature Gate',
        '',
        'M1190 trains global qrels-free feature gates with leave-one-dataset-out',
        'validation.  Labels use qrels only during training; runtime features',
        'are native row ranks/scores, top-k overlaps, proposal stats, and atom',
        'perturbation stats.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        f'- Feature count: `{len(payload["feature_names"])}`',
        '',
        '## Surface Summary',
        '',
        '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | CUB | Top95 | Take |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        metric_row('baseline', payload['surface']['baseline']),
    ]
    for row in ranked:
        lines.append(metric_row(row['variant'], row['summary']))
    lines.extend([
        '',
        '## Deltas',
        '',
        '| Variant | dRecall | dMAP | dNDCG | dMRR | dCUB | Take | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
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
            f'{summary.get("gate_take_rate", 0.0):.6f} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Model Folds',
        '',
        '| Model | Heldout | Threshold | Take | Train score |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for model_name, value in payload['cv_models'].items():
        for fold in value['folds']:
            selection = fold.get('train_selection', {})
            lines.append(
                f'| `{model_name}` | `{fold["heldout_dataset"]}` | '
                f'{fold["selected_threshold"]:.3f} | '
                f'{fold["take_rate"]:.3f} | '
                f'{float(selection.get("score", 0.0)):.6f} |'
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
    rows = source_rows_for_report(payload)
    if not rows:
        return 'No rows were evaluated.'
    best = rows[0]
    delta = best['delta_vs_baseline']
    if (
        best['variant'].startswith('cv_')
        and delta['candidate_upper_bound'] >= 0.0
        and delta['map_at_100'] > 0.0
        and delta['ndcg_at_10'] > 0.0
        and delta['mrr_at_20'] > 0.0
    ):
        return (
            'A learned qrels-free risk gate survives leave-one-dataset-out. '
            'Next step: inspect row-level harms and try a larger proposal '
            'family with the same gate contract.'
        )
    return (
        'The learned feature gate does not beat the simple fixed policies under '
        'leave-one-dataset-out.  The current signal is real, but better '
        'proposal generation or richer query-time observability is needed '
        'before scaling training.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    variants = built_in_variants()
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(collect_dataset_examples(
                conn,
                args=args,
                dataset=dataset,
                variants=variants,
            ))
    examples = [
        example
        for dataset_row in dataset_rows
        for example in dataset_row['examples']
    ]
    names = feature_names(examples)
    surface = surface_summary(examples)
    cv_models = {
        model_name: cross_validated_model_surface(
            examples,
            model_name=model_name,
            names=names,
        )
        for model_name in ('logistic', 'hgb')
    }
    output_json = args.output_json or (
        args.output_root / 'm1190_qrels_free_risk_feature_gate.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1190_qrels_free_risk_feature_gate.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'cv_models': cv_models,
        'dataset_rows': dataset_rows,
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'feature_names': names,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1190_qrels_free_risk_feature_gate_v1',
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'ranked': source_rows_for_report(payload),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
