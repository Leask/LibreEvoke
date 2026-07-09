#!/usr/bin/env python3
"""Run M733A source-aware fixed-delta native canary.

M733A is the first executable step after the evidence synthesis.  It keeps the
P1.3/M549U native document posting geometry frozen and tests whether a small
global selector can safely admit a fixed source-aware atom delta.

This is intentionally not a deep compiler:

* source-aware atom candidates reuse the M697 support_atoms384 interface;
* delta generation is deterministic and small;
* the only learned component is a query-level admission gate;
* output remains a query-local unified-posting delta, not a reranker score.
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

import numpy as np
import psycopg
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import mean
from audit_m676_generated_posting_delta_feasibility import parse_csv
from audit_m676_generated_posting_delta_feasibility import top_overlap
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from audit_m694_source_aware_atom_quota import quota_atoms
from audit_m695_corpus_positive_source import corpus_source_pools
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import m670_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from evaluate_p1_native_atoms_pg import parse_query_atoms
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m684_query_local_safe_selector import query_atom_features
from train_m684_query_local_safe_selector import query_ids_for_dataset
from train_m684_query_local_safe_selector import split_for_query
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m686_atom_delta_compiler import atom_candidate_rows
from train_m686_atom_delta_compiler import generated_query_from_atoms
from train_m686_atom_delta_compiler import query_map_for_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m733a_source_aware_fixed_delta_canary_v1')
DEFAULT_M683_ORACLE_ROWS = (
    Path('runs/m683_support_safe_boundary_crossing_v1')
    / 'm683_oracle_rows.jsonl'
)
DEFAULT_DENSE_ROOT = Path('runs/m721_dense_teacher_top256_shared15_v1')

CANARY_DATASETS = 'fiqa,arguana,scidocs,cqadupstack'

GATE_FEATURES = (
    'atom_abs_max',
    'atom_abs_mean',
    'atom_abs_sum_log',
    'atom_count_log',
    'boundary_atom_share',
    'corpus_support_pool_log',
    'delta_abs_vote_sum',
    'delta_atom_count_log',
    'delta_bm25_visible_mean',
    'delta_in_query_share',
    'delta_negative_vote_mean',
    'delta_p1_visible_mean',
    'delta_positive_vote_mean',
    'delta_score_weight_sum',
    'delta_same_sign_sum',
    'fused_gap_95_101',
    'fused_gap_100_101',
    'fused_score_100',
    'fused_score_101',
    'max_boundary_abs_impact',
    'max_delta_abs_vote',
    'selected_opposite_sign_sum',
    'selected_same_sign_sum',
)

QUOTA_MODE = {
    'current_tail': 48,
    'corpus_support_tail': 384,
}

SUMMARY_DELTA_KEYS = (
    *METRIC_KEYS,
    'dense_overlap_at_10',
    'dense_overlap_at_50',
    'dense_overlap_at_100',
    'dense_overlap_at_256',
    'gate_apply_rate',
    'mean_gate_score',
    'p1_overlap_at_95',
)


@dataclass(frozen=True)
class GateModel:
    classifier: Any
    feature_names: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    threshold: float


@dataclass(frozen=True)
class ConstantGateClassifier:
    probability: float

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        probabilities = np.zeros((matrix.shape[0], 2), dtype=np.float64)
        probabilities[:, 0] = 1.0 - self.probability
        probabilities[:, 1] = self.probability
        return probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M733A source-aware fixed-delta native canary.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=CANARY_DATASETS)
    parser.add_argument('--m683-oracle-rows', type=Path,
                        default=DEFAULT_M683_ORACLE_ROWS)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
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
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--fusion', default='sum')
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--split-buckets', type=int, default=5)
    parser.add_argument('--holdout-bucket', type=int, default=0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-atom-candidates-per-query', type=int,
                        default=512)
    parser.add_argument('--selected-atom-count', type=int, default=8)
    parser.add_argument('--expansion-scale', type=float, default=0.05)
    parser.add_argument('--shared-boost', type=float, default=1.15)
    parser.add_argument('--bm25-head-size', type=int, default=64)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--gate-threshold', type=float, default=0.5)
    parser.add_argument('--gate-threshold-mode', choices=('fixed', 'f05'),
                        default='f05')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            rows.append(row)
    return rows


def load_dense_rankings(path: Path) -> dict[str, list[str]]:
    rankings = {}
    if not path.exists():
        return rankings
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            rankings[str(row['query_id'])] = [
                str(doc_id) for doc_id in row.get('doc_ids', [])
            ]
    return rankings


def oracle_label(row: dict[str, Any] | None) -> int:
    if not row:
        return 0
    return int(bool((row.get('rank_safe_oracle') or {}).get('accepted')))


def score_at(rows: list[dict[str, Any]], rank: int) -> float:
    for row in rows:
        if int(row.get('fused_rank') or 0) == rank:
            return float(row.get('score') or 0.0)
    if 0 < rank <= len(rows):
        return float(rows[rank - 1].get('score') or 0.0)
    return 0.0


def safe_binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float64))
    if int((labels == 1).sum()) == 0 or int((labels == 0).sum()) == 0:
        return 0.5
    return float(roc_auc_score(labels, scores))


def choose_threshold_f05(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    best = {
        'false_positive': 0,
        'mode': 'f05',
        'score': -1.0,
        'threshold': 0.5,
        'true_positive': 0,
    }
    thresholds = sorted(set(float(score) for score in scores), reverse=True)
    for threshold in thresholds:
        predicted = scores >= threshold
        true_positive = int(((labels == 1) & predicted).sum())
        false_positive = int(((labels == 0) & predicted).sum())
        false_negative = int(((labels == 1) & ~predicted).sum())
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )
        beta2 = 0.25
        score = (
            (1.0 + beta2) * precision * recall
            / (beta2 * precision + recall)
            if precision > 0.0 and recall > 0.0 else 0.0
        )
        if score > best['score']:
            best = {
                'false_positive': false_positive,
                'mode': 'f05',
                'score': score,
                'threshold': threshold,
                'true_positive': true_positive,
            }
    return float(best['threshold']), best


def train_gate(
    rows: list[dict[str, Any]],
    *,
    threshold: float,
    threshold_mode: str,
) -> tuple[GateModel, dict[str, Any]]:
    if not rows:
        raise ValueError('no M733A gate rows')
    labels = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    matrix = np.asarray([
        [float(row['features'][name]) for name in GATE_FEATURES]
        for row in rows
    ], dtype=np.float64)
    matrix = np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    if len(set(labels.tolist())) == 1:
        classifier: Any = ConstantGateClassifier(float(labels[0]))
    else:
        classifier = LogisticRegression(
            C=0.5,
            class_weight='balanced',
            max_iter=1000,
            random_state=7331,
        )
        classifier.fit(scaled, labels)
    scores = np.nan_to_num(classifier.predict_proba(scaled)[:, 1])
    threshold_stats: dict[str, Any] = {
        'mode': 'fixed',
        'threshold': threshold,
    }
    if threshold_mode == 'f05' and len(set(labels.tolist())) > 1:
        threshold, threshold_stats = choose_threshold_f05(labels, scores)
    return GateModel(
        classifier=classifier,
        feature_names=GATE_FEATURES,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        threshold=threshold,
    ), {
        'auc': safe_binary_auc(labels, scores),
        'negative_rows': int((labels == 0).sum()),
        'positive_rows': int((labels == 1).sum()),
        'row_count': len(rows),
        'threshold': float(threshold),
        'threshold_stats': threshold_stats,
    }


def gate_score(model: GateModel, features: dict[str, float]) -> float:
    row = np.asarray(
        [[float(features[name]) for name in model.feature_names]],
        dtype=np.float64,
    )
    row = np.nan_to_num(row, neginf=-1.0e6, posinf=1.0e6)
    scale = np.where(model.scaler_scale == 0.0, 1.0, model.scaler_scale)
    scaled = (row - model.scaler_mean) / scale
    return float(model.classifier.predict_proba(scaled)[0, 1])


def gate_eval_stats(model: GateModel, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'row_count': 0}
    labels = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    scores = np.asarray([
        gate_score(model, row['features'])
        for row in rows
    ], dtype=np.float64)
    predicted = scores >= model.threshold
    true_positive = int(((labels == 1) & predicted).sum())
    predicted_count = int(predicted.sum())
    positive_count = int((labels == 1).sum())
    return {
        'auc': safe_binary_auc(labels, scores),
        'positive_rows': positive_count,
        'predicted_positive_rows': predicted_count,
        'precision': (
            true_positive / predicted_count if predicted_count else 0.0
        ),
        'recall': true_positive / positive_count if positive_count else 0.0,
        'row_count': len(rows),
    }


def unique_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    seen = set()
    for row in rows:
        doc_id = str(row['doc_id'])
        if doc_id in seen:
            continue
        seen.add(doc_id)
        selected.append(row)
    return selected


def select_source_aware_atoms(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    query: QueryAtoms,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    current = proposal_pool(
        feature_rows,
        bm25_tail_size=args.bm25_tail_size,
        native_tail_size=args.native_tail_size,
        p1_tail_size=args.p1_tail_size,
        pool_size=args.proposal_pool_size,
        preserve_top_k=args.preserve_top_k,
    )
    base_pools = source_pools(
        args=args,
        current=current,
        events=[],
        feature_rows=feature_rows,
    )
    pools = corpus_source_pools(
        args=args,
        base_pools=base_pools,
        doc_atoms=doc_atoms,
        feature_rows=feature_rows,
        query=query,
    )
    selected_atom_ids = quota_atoms(
        args=args,
        boundary=boundary,
        doc_atoms=doc_atoms,
        mode=QUOTA_MODE,
        pools=pools,
        query=query,
    )
    source_docs = unique_rows([
        *pools.get('current_tail', []),
        *pools.get('corpus_support_tail', []),
    ])
    atom_rows = atom_candidate_rows(
        args=args,
        boundary=boundary,
        doc_atoms=doc_atoms,
        pool=source_docs,
        query=query,
    )
    selected_rows = [
        row for row in atom_rows
        if int(row['atom_id']) in selected_atom_ids
    ]
    selected_rows.sort(
        key=lambda row: (
            -float(row['features']['abs_vote_sum']),
            -float(row['features']['score_weight_sum']),
            int(row['atom_id']),
        ),
    )
    return selected_rows[:args.selected_atom_count], {
        'corpus_support_pool_size': len(pools.get('corpus_support_tail', [])),
        'current_pool_size': len(current),
        'quota_atom_count': len(selected_atom_ids),
        'source_doc_count': len(source_docs),
    }


def gate_features(
    *,
    feature_rows: list[dict[str, Any]],
    query: QueryAtoms,
    selected: list[dict[str, Any]],
    source_stats: dict[str, Any],
) -> dict[str, float]:
    features = query_atom_features(query)
    score_95 = score_at(feature_rows, 95)
    score_100 = score_at(feature_rows, 100)
    score_101 = score_at(feature_rows, 101)
    count = max(1, len(selected))
    abs_votes = [float(row['features']['abs_vote_sum']) for row in selected]
    score_weights = [
        float(row['features']['score_weight_sum'])
        for row in selected
    ]
    features.update({
        'boundary_atom_share': mean([
            float(row['features']['boundary_atom'])
            for row in selected
        ]),
        'corpus_support_pool_log': math.log1p(
            float(source_stats.get('corpus_support_pool_size') or 0.0),
        ),
        'delta_abs_vote_sum': sum(abs_votes),
        'delta_atom_count_log': math.log1p(len(selected)),
        'delta_bm25_visible_mean': mean([
            float(row['features']['bm25_visible_share'])
            for row in selected
        ]),
        'delta_in_query_share': mean([
            float(row['features']['in_query'])
            for row in selected
        ]),
        'delta_negative_vote_mean': mean([
            float(row['features']['negative_vote_share'])
            for row in selected
        ]),
        'delta_p1_visible_mean': mean([
            float(row['features']['p1_visible_share'])
            for row in selected
        ]),
        'delta_positive_vote_mean': mean([
            float(row['features']['positive_vote_share'])
            for row in selected
        ]),
        'delta_score_weight_sum': sum(score_weights),
        'delta_same_sign_sum': sum(
            float(row['features']['same_sign_vote_sum'])
            for row in selected
        ),
        'fused_gap_95_101': score_95 - score_101,
        'fused_gap_100_101': score_100 - score_101,
        'fused_score_100': score_100,
        'fused_score_101': score_101,
        'max_boundary_abs_impact': max([
            float(row['features']['boundary_abs_impact'])
            for row in selected
        ], default=0.0),
        'max_delta_abs_vote': max(abs_votes, default=0.0),
        'selected_opposite_sign_sum': sum(
            float(row['features']['opposite_sign_vote_sum'])
            for row in selected
        ),
        'selected_same_sign_sum': sum(
            float(row['features']['same_sign_vote_sum'])
            for row in selected
        ),
    })
    for name in GATE_FEATURES:
        features.setdefault(name, 0.0)
    # Avoid unused-variable confusion in reviews; count stabilizes empty cases.
    features['delta_atom_count_log'] = math.log1p(count if selected else 0)
    return features


def load_query_contexts(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    query_ids: list[str],
    queries: dict[str, QueryAtoms],
) -> tuple[argparse.Namespace, str, dict[str, tuple[Any, ...]]]:
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    contexts = {}
    doc_ids = set()
    for query_id in query_ids:
        query = queries[query_id]
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
        boundary = boundary_row(feature_rows)
        contexts[query_id] = (boundary, feature_rows, query)
        doc_ids.update(str(row['doc_id']) for row in feature_rows)
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids,
    )
    enriched = {
        query_id: (*context, doc_atoms)
        for query_id, context in contexts.items()
    }
    return eval_args, doc_ord_map_table, enriched


def collect_gate_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    oracle_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in oracle_rows:
        grouped[str(row['dataset'])][str(row['query_id'])] = row
    train_rows = []
    holdout_rows = []
    counters: Counter[str] = Counter()
    for dataset, by_query in grouped.items():
        ensure_eval_compat_args(args)
        queries = query_map_for_dataset(args, dataset)
        query_ids = sorted(query_id for query_id in by_query if query_id in queries)
        with_context = load_query_contexts(
            conn,
            args=args,
            dataset=dataset,
            query_ids=query_ids,
            queries=queries,
        )[2]
        for query_id, oracle in by_query.items():
            context = with_context.get(query_id)
            if context is None:
                counters['missing_context'] += 1
                continue
            boundary, feature_rows, query, doc_atoms = context
            selected, source_stats = select_source_aware_atoms(
                args=args,
                boundary=boundary,
                doc_atoms=doc_atoms,
                feature_rows=feature_rows,
                query=query,
            )
            row = {
                'dataset': dataset,
                'features': gate_features(
                    feature_rows=feature_rows,
                    query=query,
                    selected=selected,
                    source_stats=source_stats,
                ),
                'label': oracle_label(oracle),
                'query_id': query_id,
                'split': split_for_query(
                    args,
                    dataset=dataset,
                    query_id=query_id,
                ),
            }
            if row['split'] == 'holdout':
                holdout_rows.append(row)
            else:
                train_rows.append(row)
    counters['holdout_rows'] = len(holdout_rows)
    counters['holdout_positive'] = sum(row['label'] for row in holdout_rows)
    counters['train_rows'] = len(train_rows)
    counters['train_positive'] = sum(row['label'] for row in train_rows)
    return train_rows, holdout_rows, dict(counters)


def dense_overlap_metrics(dense_docs: list[str], docs: list[str]) -> dict[str, float]:
    return {
        f'dense_overlap_at_{k}': top_overlap(dense_docs, docs, k)
        for k in (10, 50, 100, 256)
    }


def summary_delta(
    baseline: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(summary.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in SUMMARY_DELTA_KEYS
        if key in baseline or key in summary
    }


def query_result_row(
    *,
    baseline_dense: dict[str, float],
    baseline_docs: list[str],
    candidate_k: int,
    dense_docs: list[str],
    docs: list[str],
    failure_class: str,
    gate_applied: bool,
    gate_score_value: float,
    holdout: bool,
    qrels: dict[str, float],
    query_id: str,
) -> dict[str, Any]:
    metrics = metrics_for_query(docs, qrels, candidate_k=candidate_k)
    dense = dense_overlap_metrics(dense_docs, docs) if dense_docs else {}
    return {
        'failure_class': failure_class,
        'gate_applied': gate_applied,
        'gate_score': gate_score_value,
        'holdout': holdout,
        'metrics': metrics,
        'query_id': query_id,
        'p1_overlap_at_95': top_overlap(baseline_docs, docs, 95),
        'dense_metrics': dense,
        'dense_delta': summary_delta(baseline_dense, dense) if dense else {},
    }


def classify_delta(
    *,
    baseline_dense: dict[str, float],
    baseline_metrics: dict[str, float],
    candidate_dense: dict[str, float],
    candidate_metrics: dict[str, float],
    gate_applied: bool,
    selected: list[dict[str, Any]],
) -> str:
    if not gate_applied:
        return 'selector_abstained'
    if not selected:
        return 'no_source_atoms'
    if (
        candidate_dense.get('dense_overlap_at_100', 1.0)
        < baseline_dense.get('dense_overlap_at_100', 0.0)
    ):
        return 'o100_regression'
    if (
        candidate_dense.get('dense_overlap_at_256', 1.0)
        < baseline_dense.get('dense_overlap_at_256', 0.0) - 1.0e-12
    ):
        return 'o256_regression'
    if (
        candidate_metrics['candidate_upper_bound']
        < baseline_metrics['candidate_upper_bound'] - 1.0e-12
    ):
        return 'cub_regression'
    for key in ('recall_at_100', 'map_at_100', 'ndcg_at_10', 'mrr_at_20'):
        if candidate_metrics[key] < baseline_metrics[key] - 1.0e-12:
            return 'retrieval_metric_negative'
    return 'accepted'


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            'query_count': 0,
        }
    summary = {
        key: mean([float(row['metrics'][key]) for row in rows])
        for key in METRIC_KEYS
    }
    for key in (
        'dense_overlap_at_10',
        'dense_overlap_at_50',
        'dense_overlap_at_100',
        'dense_overlap_at_256',
    ):
        summary[key] = mean([
            float(row['dense_metrics'].get(key, 0.0))
            for row in rows
        ])
    summary['gate_apply_rate'] = mean([
        float(row.get('gate_applied', False))
        for row in rows
    ])
    summary['mean_gate_score'] = mean([
        float(row.get('gate_score', 0.0))
        for row in rows
    ])
    summary['p1_overlap_at_95'] = mean([
        float(row.get('p1_overlap_at_95', 1.0))
        for row in rows
    ])
    summary['query_count'] = len(rows)
    failures = Counter(str(row.get('failure_class', 'unknown')) for row in rows)
    summary['failure_classes'] = dict(sorted(failures.items()))
    return summary


def summarize_source_rows(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    baseline = summarize_rows(rows['baseline'])
    sources = {}
    for source, source_rows in rows.items():
        if source == 'baseline':
            continue
        summary = summarize_rows(source_rows)
        sources[source] = {
            'delta_vs_baseline': summary_delta(baseline, summary),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'sources': sources,
    }


def aggregate_dataset_rows(
    dataset_rows: list[dict[str, Any]],
    *,
    surface_name: str,
) -> dict[str, Any]:
    selected = [row[surface_name] for row in dataset_rows]
    total = sum(int(row['baseline']['query_count']) for row in selected)
    source_names = sorted({source for row in selected for source in row['sources']})

    def summary_for(row: dict[str, Any], source: str) -> dict[str, Any]:
        if source == 'baseline':
            return row['baseline']
        return row['sources'][source]['summary']

    def weighted(source: str) -> dict[str, Any]:
        metric_names = [
            *METRIC_KEYS,
            'dense_overlap_at_10',
            'dense_overlap_at_50',
            'dense_overlap_at_100',
            'dense_overlap_at_256',
            'gate_apply_rate',
            'mean_gate_score',
            'p1_overlap_at_95',
        ]
        summary = {}
        for key in metric_names:
            summary[key] = sum(
                float(summary_for(row, source).get(key, 0.0))
                * int(summary_for(row, source)['query_count'])
                for row in selected
            ) / total if total else 0.0
        summary['query_count'] = total
        failure_counter: Counter[str] = Counter()
        for row in selected:
            weight = int(summary_for(row, source)['query_count'])
            failures = summary_for(row, source).get('failure_classes', {})
            for name, count in failures.items():
                failure_counter[name] += int(count)
            if weight == 0:
                continue
        summary['failure_classes'] = dict(sorted(failure_counter.items()))
        return summary

    baseline = weighted('baseline')
    sources = {}
    for source in source_names:
        summary = weighted(source)
        sources[source] = {
            'delta_vs_baseline': summary_delta(baseline, summary),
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
    gate_model: GateModel,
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
    dense_rankings = load_dense_rankings(
        args.dense_root / dataset / 'dense_rankings.jsonl',
    )
    eval_args, doc_ord_map_table, contexts = load_query_contexts(
        conn,
        args=args,
        dataset=dataset,
        query_ids=query_ids,
        queries=queries,
    )
    rows = {
        'full': defaultdict(list),
        'holdout': defaultdict(list),
    }
    for query_id in query_ids:
        boundary, feature_rows, query, doc_atoms = contexts[query_id]
        holdout = split_for_query(args, dataset=dataset, query_id=query_id) == 'holdout'
        dense_docs = dense_rankings.get(query_id, [])
        baseline_docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        baseline_metrics = metrics_for_query(
            baseline_docs,
            qrels[query_id],
            candidate_k=args.candidate_k,
        )
        baseline_dense = dense_overlap_metrics(dense_docs, baseline_docs)
        m674_docs = [
            str(row['doc_id'])
            for row in m670_order(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
            )
        ]
        selected, source_stats = select_source_aware_atoms(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            query=query,
        )
        features = gate_features(
            feature_rows=feature_rows,
            query=query,
            selected=selected,
            source_stats=source_stats,
        )
        score = gate_score(gate_model, features)
        apply_gate = score >= gate_model.threshold
        generated = generated_query_from_atoms(
            args=args,
            query=query,
            selected=selected,
        )
        fixed_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=generated,
        )
        fixed_docs = [str(row['doc_id']) for row in baseline_order(fixed_rows)]
        fixed_metrics = metrics_for_query(
            fixed_docs,
            qrels[query_id],
            candidate_k=args.candidate_k,
        )
        fixed_dense = dense_overlap_metrics(dense_docs, fixed_docs)
        fixed_class = classify_delta(
            baseline_dense=baseline_dense,
            baseline_metrics=baseline_metrics,
            candidate_dense=fixed_dense,
            candidate_metrics=fixed_metrics,
            gate_applied=True,
            selected=selected,
        )
        gated_docs = fixed_docs if apply_gate else baseline_docs
        gated_metrics = fixed_metrics if apply_gate else baseline_metrics
        gated_dense = fixed_dense if apply_gate else baseline_dense
        gated_class = classify_delta(
            baseline_dense=baseline_dense,
            baseline_metrics=baseline_metrics,
            candidate_dense=gated_dense,
            candidate_metrics=gated_metrics,
            gate_applied=apply_gate,
            selected=selected,
        )
        source_docs = {
            'baseline': (baseline_docs, False, 0.0, baseline_metrics,
                         baseline_dense, 'baseline'),
            'm674': (m674_docs, True, 1.0,
                     metrics_for_query(
                         m674_docs,
                         qrels[query_id],
                         candidate_k=args.candidate_k,
                     ),
                     dense_overlap_metrics(dense_docs, m674_docs), 'm674'),
            'm733a_fixed_all': (fixed_docs, True, score, fixed_metrics,
                                fixed_dense, fixed_class),
            'm733a_fixed_gate': (gated_docs, apply_gate, score, gated_metrics,
                                 gated_dense, gated_class),
        }
        for source, (
            docs,
            applied,
            gate_value,
            _metrics,
            dense,
            failure_class,
        ) in source_docs.items():
            row = query_result_row(
                baseline_dense=baseline_dense,
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                dense_docs=dense_docs,
                docs=docs,
                failure_class=failure_class,
                gate_applied=applied,
                gate_score_value=gate_value,
                holdout=holdout,
                qrels=qrels[query_id],
                query_id=query_id,
            )
            # Keep the already computed dense metrics for consistency.
            row['dense_metrics'] = dense
            row['dense_delta'] = summary_delta(baseline_dense, dense)
            rows['full'][source].append(row)
            if holdout:
                rows['holdout'][source].append(row)
    return {
        'dataset': dataset,
        'full': summarize_source_rows(rows['full']),
        'holdout': summarize_source_rows(rows['holdout']),
    }


def format_metric_row(source: str, summary: dict[str, Any]) -> str:
    return (
        f"| `{source}` | "
        f"{int(summary['query_count'])} | "
        f"{summary['recall_at_100']:.6f} | "
        f"{summary['map_at_100']:.6f} | "
        f"{summary['ndcg_at_10']:.6f} | "
        f"{summary['mrr_at_20']:.6f} | "
        f"{summary['candidate_upper_bound']:.6f} | "
        f"{summary['dense_overlap_at_100']:.6f} | "
        f"{summary['dense_overlap_at_256']:.6f} | "
        f"{summary.get('gate_apply_rate', 0.0):.6f} |"
    )


def format_delta_row(source: str, row: dict[str, Any]) -> str:
    delta = row['delta_vs_baseline']
    summary = row['summary']
    return (
        f"| `{source}` | "
        f"{delta['recall_at_100']:.6f} | "
        f"{delta['map_at_100']:.6f} | "
        f"{delta['ndcg_at_10']:.6f} | "
        f"{delta['mrr_at_20']:.6f} | "
        f"{delta['candidate_upper_bound']:.6f} | "
        f"{delta['dense_overlap_at_100']:.6f} | "
        f"{delta['dense_overlap_at_256']:.6f} | "
        f"{summary.get('gate_apply_rate', 0.0):.6f} |"
    )


def gate_passed(surface: dict[str, Any], source: str) -> bool:
    row = surface['sources'].get(source)
    if not row:
        return False
    delta = row['delta_vs_baseline']
    return (
        delta['recall_at_100'] >= -1.0e-12
        and delta['map_at_100'] >= -1.0e-12
        and delta['candidate_upper_bound'] >= -1.0e-12
        and delta['dense_overlap_at_100'] >= -1.0e-12
        and delta['dense_overlap_at_256'] >= -1.0e-6
        and delta['ndcg_at_10'] >= -1.0e-6
        and delta['mrr_at_20'] >= -1.0e-6
    )


def interpretation(payload: dict[str, Any]) -> str:
    holdout = payload['surfaces']['holdout']
    full = payload['surfaces']['full']
    if gate_passed(holdout, 'm733a_fixed_gate') and gate_passed(
        full,
        'm733a_fixed_gate',
    ):
        return (
            'M733A passes the canary gate. Expand the same fixed source-aware '
            'delta policy to native shared15 before any deeper compiler.'
        )
    holdout_row = holdout['sources'].get('m733a_fixed_gate', {})
    delta = holdout_row.get('delta_vs_baseline', {})
    failures = holdout_row.get('summary', {}).get('failure_classes', {})
    return (
        'Do not expand M733A yet. The fixed source-aware delta canary did not '
        f'clear the holdout gate. Holdout deltas: '
        f"R@100={delta.get('recall_at_100', 0.0):+.6f}, "
        f"MAP={delta.get('map_at_100', 0.0):+.6f}, "
        f"O@100={delta.get('dense_overlap_at_100', 0.0):+.6f}, "
        f"O@256={delta.get('dense_overlap_at_256', 0.0):+.6f}. "
        f'Failure classes: {failures}.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M733A Source-Aware Fixed-Delta Canary',
        '',
        'M733A tests the first deployable step of the constrained',
        'retrieval-conditioned posting compiler.  It keeps P1.3/M549U native',
        'document geometry frozen and emits only query-local unified-posting',
        'deltas.',
        '',
        '## Gate Stats',
        '',
        f"- Train rows: `{payload['gate_train_stats']['row_count']}`",
        f"- Train positives: `{payload['gate_train_stats']['positive_rows']}`",
        f"- Train AUC: `{payload['gate_train_stats']['auc']:.6f}`",
        f"- Holdout rows: `{payload['gate_holdout_stats']['row_count']}`",
        f"- Holdout positives: `{payload['gate_holdout_stats']['positive_rows']}`",
        f"- Holdout AUC: `{payload['gate_holdout_stats']['auc']:.6f}`",
        f"- Holdout precision: `{payload['gate_holdout_stats']['precision']:.6f}`",
        f"- Holdout recall: `{payload['gate_holdout_stats']['recall']:.6f}`",
        '',
    ]
    for surface_name in ('full', 'holdout'):
        surface = payload['surfaces'][surface_name]
        lines.extend([
            f'## {surface_name.title()} Canary Surface',
            '',
            '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | '
            'CUB | O@100 | O@256 | Apply |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
            '---: | ---: |',
            format_metric_row('baseline', surface['baseline']),
        ])
        for source in ('m674', 'm733a_fixed_all', 'm733a_fixed_gate'):
            row = surface['sources'].get(source)
            if row:
                lines.append(format_metric_row(source, row['summary']))
        lines.extend([
            '',
            f'## {surface_name.title()} Delta vs Baseline',
            '',
            '| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 | '
            'dO@256 | Apply |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
            '---: |',
        ])
        for source in ('m674', 'm733a_fixed_all', 'm733a_fixed_gate'):
            row = surface['sources'].get(source)
            if row:
                lines.append(format_delta_row(source, row))
        lines.append('')
    lines.extend([
        '## Failure Classes',
        '',
        '```json',
        json.dumps(
            payload['surfaces']['holdout']['sources']['m733a_fixed_gate'][
                'summary'
            ].get('failure_classes', {}),
            indent=2,
            sort_keys=True,
        ),
        '```',
        '',
        '## Decision',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    oracle_rows = [
        row for row in iter_jsonl(args.m683_oracle_rows)
        if str(row['dataset']) in set(datasets)
    ]
    with psycopg.connect(args.dsn) as conn:
        train_rows, holdout_rows, collect_stats = collect_gate_rows(
            conn,
            args=args,
            oracle_rows=oracle_rows,
        )
        gate_model, gate_train_stats = train_gate(
            train_rows,
            threshold=args.gate_threshold,
            threshold_mode=args.gate_threshold_mode,
        )
        gate_holdout_stats = gate_eval_stats(gate_model, holdout_rows)
        dataset_rows = [
            evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                gate_model=gate_model,
            )
            for dataset in datasets
        ]
    surfaces = {
        'full': aggregate_dataset_rows(dataset_rows, surface_name='full'),
        'holdout': aggregate_dataset_rows(dataset_rows, surface_name='holdout'),
    }
    output_json = args.output_json or args.output_root / 'm733a_summary.json'
    output_md = args.output_md or args.output_root / 'm733a_report.md'
    payload = {
        'config': {
            'datasets': datasets,
            'expansion_scale': args.expansion_scale,
            'quota_mode': QUOTA_MODE,
            'selected_atom_count': args.selected_atom_count,
            'shared_boost': args.shared_boost,
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'gate_collect_stats': collect_stats,
        'gate_holdout_stats': gate_holdout_stats,
        'gate_train_stats': gate_train_stats,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm733a_source_aware_fixed_delta_canary_v1',
        'surfaces': surfaces,
        'interpretation': '',
    }
    payload['interpretation'] = interpretation(payload)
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
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
