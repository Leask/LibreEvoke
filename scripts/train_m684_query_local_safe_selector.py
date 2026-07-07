#!/usr/bin/env python3
"""Train M684 query-local support-safe generated-posting selector.

M684 is the non-oracle follow-up to M683.  It trains:

1. a candidate selector from M681 broader teacher events; and
2. a query-level gate from M683 rank-safe oracle rows.

At inference time it uses only native candidate/query features and indexed
candidate atoms.  Qrels are used only for training labels and evaluation
metrics.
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
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import parse_csv
from audit_m676_generated_posting_delta_feasibility import top_overlap
from audit_m678_candidate_aware_query_expansion import ExpansionVariant
from audit_m678_candidate_aware_query_expansion import expanded_query
from build_m675_retrieval_posting_teacher import load_doc_atoms
from build_m681_broader_retrieval_teacher import DEFAULT_OUTPUT_ROOT as M681_ROOT
from build_m681_broader_retrieval_teacher import stable_bucket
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
from train_m679_candidate_aware_expansion_selector import candidate_features
from train_m679_candidate_aware_expansion_selector import candidate_pool
from train_m679_candidate_aware_expansion_selector import collect_training_rows
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m679_candidate_aware_expansion_selector import selected_docs_by_model
from train_m679_candidate_aware_expansion_selector import selector_score
from train_m679_candidate_aware_expansion_selector import train_selector
from train_m682_balanced_generated_posting_compiler import balanced_train_events
from train_m682_balanced_generated_posting_compiler import grouped_teacher_events


DEFAULT_TEACHER_EVENTS = M681_ROOT / 'm681_teacher_events.jsonl'
DEFAULT_M683_ORACLE_ROWS = (
    Path('runs/m683_support_safe_boundary_crossing_v1')
    / 'm683_oracle_rows.jsonl'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m684_query_local_safe_selector_v1')

GATE_FEATURES = (
    'atom_abs_max',
    'atom_abs_mean',
    'atom_abs_sum_log',
    'atom_count_log',
    'bm25_pool_score_log_max',
    'bm25_pool_score_log_mean',
    'fused_gap_95_101',
    'fused_gap_100_101',
    'fused_score_100',
    'fused_score_101',
    'pool_size_log',
    'query_negative_share',
    'query_positive_share',
    'selector_margin_1_2',
    'selector_score_max',
    'selector_score_mean',
    'top_candidate_shared_atoms',
    'top_source_count',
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
        probabilities = np.full((matrix.shape[0], 2), 0.0, dtype=np.float64)
        probabilities[:, 0] = 1.0 - self.probability
        probabilities[:, 1] = self.probability
        return probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M684 query-local safe generated-posting selector.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--teacher-events', type=Path, default=DEFAULT_TEACHER_EVENTS)
    parser.add_argument('--m683-oracle-rows', type=Path,
                        default=DEFAULT_M683_ORACLE_ROWS)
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
    parser.add_argument('--split-buckets', type=int, default=5)
    parser.add_argument('--holdout-bucket', type=int, default=0)
    parser.add_argument('--pool-size', type=int, default=20)
    parser.add_argument('--selected-count', type=int, default=3)
    parser.add_argument('--doc-atom-head', type=int, default=8)
    parser.add_argument('--expansion-scale', type=float, default=0.05)
    parser.add_argument('--shared-boost', type=float, default=1.15)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-train-events-per-dataset', type=int, default=800)
    parser.add_argument('--max-train-events-per-query', type=int, default=4)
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
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            rows.append(row)
    return rows


def split_for_query(args: argparse.Namespace, *, dataset: str, query_id: str) -> str:
    bucket = stable_bucket(
        bucket_count=args.split_buckets,
        dataset=dataset,
        query_id=query_id,
    )
    return 'holdout' if bucket == args.holdout_bucket else 'train'


def query_map_for_dataset(args: argparse.Namespace, dataset: str) -> dict[str, QueryAtoms]:
    path = args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    return {
        query.query_id: query
        for query in parse_query_atoms(path, id_field='id')
    }


def signed_log(value: Any) -> float:
    if value is None:
        return 0.0
    number = float(value)
    return math.copysign(math.log1p(abs(number)), number)


def log1p_nonnegative(value: float) -> float:
    return math.log1p(max(0.0, value))


def fused_score_at(rows: list[dict[str, Any]], rank: int) -> float:
    for row in rows:
        if int(row.get('fused_rank') or 0) == rank:
            return float(row.get('score') or 0.0)
    if 0 < rank <= len(rows):
        return float(rows[rank - 1].get('score') or 0.0)
    return 0.0


def query_atom_features(query: QueryAtoms) -> dict[str, float]:
    impacts = [float(value) for value in query.atom_impacts]
    abs_impacts = [abs(value) for value in impacts]
    total = len(impacts) or 1
    return {
        'atom_abs_max': max(abs_impacts) if abs_impacts else 0.0,
        'atom_abs_mean': mean(abs_impacts),
        'atom_abs_sum_log': log1p_nonnegative(sum(abs_impacts)),
        'atom_count_log': log1p_nonnegative(len(impacts)),
        'query_negative_share': sum(1 for value in impacts if value < 0.0) / total,
        'query_positive_share': sum(1 for value in impacts if value > 0.0) / total,
    }


def gate_features(
    *,
    args: argparse.Namespace,
    candidate_model: Any,
    doc_atoms: dict[str, dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    pool: list[dict[str, Any]],
    query: QueryAtoms,
) -> dict[str, float]:
    features = query_atom_features(query)
    score_95 = fused_score_at(feature_rows, 95)
    score_100 = fused_score_at(feature_rows, 100)
    score_101 = fused_score_at(feature_rows, 101)
    selector_scores = []
    shared_counts = []
    for row in pool:
        doc_id = str(row['doc_id'])
        candidate_row = candidate_features(
            doc_atoms=doc_atoms.get(doc_id),
            query=query,
            row=row,
            support_head=args.support_head,
        )
        selector_scores.append(selector_score(candidate_model, candidate_row))
        shared_counts.append(candidate_row['shared_atom_count'])
    selector_scores.sort(reverse=True)
    bm25_scores = [
        signed_log(row.get('bm25_score'))
        for row in pool
        if row.get('bm25_score') is not None
    ]
    features.update({
        'bm25_pool_score_log_max': max(bm25_scores) if bm25_scores else 0.0,
        'bm25_pool_score_log_mean': mean(bm25_scores),
        'fused_gap_95_101': score_95 - score_101,
        'fused_gap_100_101': score_100 - score_101,
        'fused_score_100': score_100,
        'fused_score_101': score_101,
        'pool_size_log': log1p_nonnegative(len(pool)),
        'selector_margin_1_2': (
            selector_scores[0] - selector_scores[1]
            if len(selector_scores) >= 2 else 0.0
        ),
        'selector_score_max': selector_scores[0] if selector_scores else 0.0,
        'selector_score_mean': mean(selector_scores),
        'top_candidate_shared_atoms': max(shared_counts) if shared_counts else 0.0,
        'top_source_count': float(pool[0].get('source_count') or 0.0)
        if pool else 0.0,
    })
    return features


def oracle_label(row: dict[str, Any]) -> int:
    return int(bool((row.get('rank_safe_oracle') or {}).get('accepted')))


def f_beta_score(
    *,
    beta: float,
    false_positive: int,
    true_positive: int,
    positive_count: int,
) -> float:
    if true_positive <= 0:
        return 0.0
    predicted = true_positive + false_positive
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / positive_count if positive_count else 0.0
    beta_sq = beta * beta
    denominator = beta_sq * precision + recall
    if denominator <= 0.0:
        return 0.0
    return (1.0 + beta_sq) * precision * recall / denominator


def choose_threshold_f05(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, Any]]:
    thresholds = sorted(set(float(score) for score in scores), reverse=True)
    if not thresholds:
        return 0.5, {'mode': 'f05', 'score': 0.0}
    positive_count = int((labels == 1).sum())
    best = (0.0, 0.5, 0, 0)
    for threshold in thresholds:
        preds = scores >= threshold
        true_positive = int(((labels == 1) & preds).sum())
        false_positive = int(((labels == 0) & preds).sum())
        score = f_beta_score(
            beta=0.5,
            false_positive=false_positive,
            positive_count=positive_count,
            true_positive=true_positive,
        )
        candidate = (score, threshold, true_positive, false_positive)
        if candidate > best:
            best = candidate
    score, threshold, true_positive, false_positive = best
    return threshold, {
        'false_positive': false_positive,
        'mode': 'f05',
        'score': score,
        'threshold': threshold,
        'true_positive': true_positive,
    }


def train_gate(
    rows: list[dict[str, Any]],
    *,
    threshold: float,
    threshold_mode: str,
) -> tuple[GateModel, dict[str, Any]]:
    if not rows:
        raise ValueError('no gate training rows')
    labels = np.asarray([
        int(row['label']) if 'label' in row else oracle_label(row)
        for row in rows
    ], dtype=np.int64)
    matrix = np.asarray([
        [float(row['features'][name]) for name in GATE_FEATURES]
        for row in rows
    ], dtype=np.float64)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    if len(set(labels.tolist())) == 1:
        classifier: Any = ConstantGateClassifier(float(labels[0]))
    else:
        classifier = LogisticRegression(
            C=0.5,
            class_weight='balanced',
            max_iter=1000,
            random_state=6841,
        )
        classifier.fit(scaled, labels)
    scores = classifier.predict_proba(scaled)[:, 1]
    threshold_stats: dict[str, Any] = {
        'mode': 'fixed',
        'threshold': threshold,
    }
    if threshold_mode == 'f05' and len(set(labels.tolist())) > 1:
        threshold, threshold_stats = choose_threshold_f05(labels, scores)
    auc = (
        float(roc_auc_score(labels, scores))
        if len(set(labels.tolist())) > 1 else 0.5
    )
    return GateModel(
        classifier=classifier,
        feature_names=GATE_FEATURES,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
        threshold=threshold,
    ), {
        'auc': auc,
        'negative_rows': int((labels == 0).sum()),
        'positive_rows': int((labels == 1).sum()),
        'row_count': len(rows),
        'threshold': threshold,
        'threshold_stats': threshold_stats,
    }


def gate_score(model: GateModel, features: dict[str, float]) -> float:
    row = np.asarray(
        [[float(features[name]) for name in model.feature_names]],
        dtype=np.float64,
    )
    scale = np.where(model.scaler_scale == 0.0, 1.0, model.scaler_scale)
    scaled = (row - model.scaler_mean) / scale
    return float(model.classifier.predict_proba(scaled)[0, 1])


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


def query_result_row(
    *,
    baseline_docs: list[str],
    candidate_k: int,
    docs: list[str],
    gate_applied: bool,
    gate_score_value: float,
    holdout: bool,
    overlap_k: int | None,
    qrels: dict[str, float],
    query_id: str,
) -> dict[str, Any]:
    return {
        'gate_applied': gate_applied,
        'gate_score': gate_score_value,
        'holdout': holdout,
        'metrics': metrics_for_query(docs, qrels, candidate_k=candidate_k),
        'query_id': query_id,
        'top95_overlap': (
            top_overlap(baseline_docs, docs, overlap_k)
            if overlap_k is not None else 1.0
        ),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        key: mean([float(row['metrics'][key]) for row in rows])
        for key in METRIC_KEYS
    }
    summary['gate_apply_rate'] = mean([
        float(row.get('gate_applied', False))
        for row in rows
    ])
    summary['mean_gate_score'] = mean([
        float(row.get('gate_score', 0.0))
        for row in rows
    ])
    summary['mean_top95_overlap'] = mean([
        float(row.get('top95_overlap', 1.0))
        for row in rows
    ])
    summary['query_count'] = len(rows)
    return summary


def summarize_source_rows(
    rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    baseline = summarize_rows(rows['baseline'])
    sources = {}
    for source, source_rows in rows.items():
        if source == 'baseline':
            continue
        summary = summarize_rows(source_rows)
        sources[source] = {
            'delta_vs_baseline': metric_delta(baseline, summary),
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
    if total <= 0:
        return {}
    source_names = sorted({
        source for row in selected for source in row['sources']
    })

    def summary_for(row: dict[str, Any], source: str) -> dict[str, Any]:
        if source == 'baseline':
            return row['baseline']
        return row['sources'][source]['summary']

    def weighted(source: str) -> dict[str, Any]:
        summary = {
            key: sum(
                float(summary_for(row, source)[key])
                * int(summary_for(row, source)['query_count'])
                for row in selected
            ) / total
            for key in METRIC_KEYS
        }
        for key in ('gate_apply_rate', 'mean_gate_score', 'mean_top95_overlap'):
            summary[key] = sum(
                float(summary_for(row, source).get(key, 0.0))
                * int(summary_for(row, source)['query_count'])
                for row in selected
            ) / total
        summary['query_count'] = total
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
    candidate_model: Any,
    dataset: str,
    gate_model: GateModel,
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
    pools = {}
    doc_ids_to_load = set()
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
        pools[query_id] = (query, feature_rows, pool)
        doc_ids_to_load.update(str(row['doc_id']) for row in pool)
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    rows = {
        'full': defaultdict(list),
        'holdout': defaultdict(list),
    }
    for query_id, (query, feature_rows, pool) in pools.items():
        holdout = split_for_query(args, dataset=dataset, query_id=query_id) == 'holdout'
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
            model=candidate_model,
            pool=pool,
            query=query,
        )
        features = gate_features(
            args=args,
            candidate_model=candidate_model,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            pool=pool,
            query=query,
        )
        score = gate_score(gate_model, features)
        apply_gate = score >= gate_model.threshold

        def docs_for_selected(selected: list[str]) -> list[str]:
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
            return [str(row['doc_id']) for row in baseline_order(delta_rows)]

        bm25_docs = docs_for_selected(bm25_selected)
        selector_docs = docs_for_selected(selector_selected)
        source_docs = {
            'baseline': (baseline_docs, False, 0.0, None),
            'm674': (m674_docs, True, 1.0, args.preserve_top_k),
            'bm25_expansion_all': (
                bm25_docs,
                True,
                1.0,
                args.preserve_top_k,
            ),
            'selector_expansion_all': (
                selector_docs,
                True,
                score,
                args.preserve_top_k,
            ),
            'selector_expansion_gate': (
                selector_docs if apply_gate else baseline_docs,
                apply_gate,
                score,
                args.preserve_top_k if apply_gate else None,
            ),
        }
        for source, (docs, applied, gate_value, overlap_k) in source_docs.items():
            row = query_result_row(
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                docs=docs,
                gate_applied=applied,
                gate_score_value=gate_value,
                holdout=holdout,
                overlap_k=overlap_k,
                qrels=qrels[query_id],
                query_id=query_id,
            )
            rows['full'][source].append(row)
            if holdout:
                rows['holdout'][source].append(row)
    return {
        'dataset': dataset,
        'full': summarize_source_rows(rows['full']),
        'holdout': summarize_source_rows(rows['holdout']),
    }


def collect_gate_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    candidate_model: Any,
    oracle_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    grouped_rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in oracle_rows:
        grouped_rows[str(row['dataset'])][str(row['query_id'])] = row
    train_rows = []
    holdout_rows = []
    counters: Counter[str] = Counter()
    with conn.cursor():
        for dataset, by_query in grouped_rows.items():
            ensure_eval_compat_args(args)
            eval_args = build_eval_args(
                args,
                dataset=dataset,
                preserve_top_k=args.preserve_top_k,
            )
            queries = query_map_for_dataset(args, dataset)
            doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
            pools = {}
            doc_ids_to_load = set()
            for query_id, oracle in by_query.items():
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
                pools[query_id] = (oracle, query, feature_rows, pool)
                doc_ids_to_load.update(str(row['doc_id']) for row in pool)
            doc_atoms = load_doc_atoms(
                conn,
                relation=eval_args.doc_atom_table,
                doc_ids=doc_ids_to_load,
            )
            for query_id, (oracle, query, feature_rows, pool) in pools.items():
                features = gate_features(
                    args=args,
                    candidate_model=candidate_model,
                    doc_atoms=doc_atoms,
                    feature_rows=feature_rows,
                    pool=pool,
                    query=query,
                )
                row = {
                    'dataset': dataset,
                    'features': features,
                    'label': oracle_label(oracle),
                    'query_id': query_id,
                    'split': split_for_query(
                        args,
                        dataset=dataset,
                        query_id=query_id,
                    ),
                    'variant': oracle['rank_safe_oracle']['variant'],
                }
                if row['split'] == 'holdout':
                    holdout_rows.append(row)
                else:
                    train_rows.append(row)
    counters['gate_train_rows'] = len(train_rows)
    counters['gate_holdout_rows'] = len(holdout_rows)
    counters['gate_train_positive'] = sum(row['label'] for row in train_rows)
    counters['gate_holdout_positive'] = sum(row['label'] for row in holdout_rows)
    return train_rows, holdout_rows, dict(counters)


def gate_eval_stats(model: GateModel, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'row_count': 0}
    labels = [int(row['label']) for row in rows]
    scores = [gate_score(model, row['features']) for row in rows]
    preds = [1 if score >= model.threshold else 0 for score in scores]
    positives = sum(labels)
    predicted = sum(preds)
    true_positive = sum(
        1 for label, pred in zip(labels, preds, strict=False)
        if label and pred
    )
    auc = (
        float(roc_auc_score(labels, scores))
        if len(set(labels)) > 1 else 0.5
    )
    return {
        'auc': auc,
        'positive_rows': positives,
        'predicted_positive_rows': predicted,
        'precision': true_positive / predicted if predicted else 0.0,
        'recall': true_positive / positives if positives else 0.0,
        'row_count': len(rows),
    }


def metric_row(source: str, summary: dict[str, Any]) -> str:
    return (
        f"| `{source}` | "
        f"{int(summary['query_count'])} | "
        f"{summary['recall_at_100']:.6f} | "
        f"{summary['map_at_100']:.6f} | "
        f"{summary['ndcg_at_10']:.6f} | "
        f"{summary['mrr_at_20']:.6f} | "
        f"{summary['candidate_upper_bound']:.6f} | "
        f"{summary.get('mean_top95_overlap', 1.0):.6f} | "
        f"{summary.get('gate_apply_rate', 0.0):.6f} |"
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
        f"{summary.get('gate_apply_rate', 0.0):.6f} |"
    )


def interpretation(payload: dict[str, Any]) -> str:
    holdout = payload['surfaces']['holdout']
    full = payload['surfaces']['full']
    gated = holdout['sources'].get('selector_expansion_gate')
    if not gated:
        return 'No gated selector result was produced; do not continue.'
    gated_delta = gated['delta_vs_baseline']
    full_gated = full['sources']['selector_expansion_gate']
    if gated['summary']['mean_top95_overlap'] < 0.97:
        return (
            'Reject M684: the gated selector does not preserve the holdout '
            'top95 head strongly enough.'
        )
    if gated_delta['candidate_upper_bound'] < -1.0e-9:
        return 'Reject M684: holdout candidate upper bound drops.'
    if (
        gated_delta['recall_at_100'] <= 0.0
        or gated_delta['map_at_100'] <= 0.0
    ):
        return (
            'Do not promote M684. The query-local gate does not turn the '
            'M683 oracle into a positive holdout Recall/MAP result.'
        )
    if full_gated['delta_vs_baseline']['recall_at_100'] <= 0.0:
        return (
            'M684 has holdout lift but no full-surface Recall lift. Keep the '
            'signal for diagnostics, but train a stronger candidate selector.'
        )
    return (
        'M684 produces a non-oracle positive selector. Promote to a broader '
        'candidate-level compiler with the same native gates.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M684 Query-Local Safe Selector',
        '',
        (
            'M684 trains a non-oracle approximation to M683. It uses M681 '
            'train events for candidate selection and M683 rank-safe oracle '
            'rows only as train labels for a query gate.'
        ),
        '',
        '## Gate Stats',
        '',
        f"- Train rows: `{payload['gate_train_stats']['row_count']}`",
        f"- Train AUC: `{payload['gate_train_stats']['auc']:.6f}`",
        f"- Holdout rows: `{payload['gate_holdout_stats']['row_count']}`",
        f"- Holdout AUC: `{payload['gate_holdout_stats']['auc']:.6f}`",
        f"- Holdout precision: `{payload['gate_holdout_stats']['precision']:.6f}`",
        f"- Holdout recall: `{payload['gate_holdout_stats']['recall']:.6f}`",
        '',
    ]
    for surface_name in ('full', 'holdout'):
        surface = payload['surfaces'][surface_name]
        lines.extend([
            f'## {surface_name.title()} Native Surface',
            '',
            '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | '
            'CUB | Top95 | Apply rate |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            metric_row('baseline', surface['baseline']),
        ])
        for source in (
            'm674',
            'bm25_expansion_all',
            'selector_expansion_all',
            'selector_expansion_gate',
        ):
            row = surface['sources'].get(source)
            if row:
                lines.append(metric_row(source, row['summary']))
        lines.extend([
            '',
            f'## {surface_name.title()} Delta vs Baseline',
            '',
            '| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | '
            'Apply rate |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for source in (
            'm674',
            'bm25_expansion_all',
            'selector_expansion_all',
            'selector_expansion_gate',
        ):
            row = surface['sources'].get(source)
            if row:
                lines.append(delta_row(source, row))
        lines.append('')
    lines.extend(['## Decision', '', interpretation(payload)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(parse_csv(args.datasets))
    grouped = grouped_teacher_events(args.teacher_events, datasets=datasets)
    train_events = balanced_train_events(
        grouped,
        max_per_dataset=args.max_train_events_per_dataset,
        max_per_query=args.max_train_events_per_query,
    )
    oracle_rows = [
        row for row in iter_jsonl(args.m683_oracle_rows)
        if str(row['dataset']) in datasets
    ]
    variant = ExpansionVariant(
        candidate_count=args.selected_count,
        doc_atom_head=args.doc_atom_head,
        expansion_scale=args.expansion_scale,
        name=(
            f'cand{args.selected_count}_head{args.doc_atom_head}'
            f'_s{args.expansion_scale:g}_shared{args.shared_boost:g}'
        ),
        shared_boost=args.shared_boost,
    )
    with psycopg.connect(args.dsn) as conn:
        candidate_rows, candidate_stats = collect_training_rows(
            conn,
            args=args,
            train_events=train_events,
        )
        candidate_model, selector_stats = train_selector(candidate_rows)
        gate_train_rows, gate_holdout_rows, gate_collect_stats = collect_gate_rows(
            conn,
            args=args,
            candidate_model=candidate_model,
            oracle_rows=oracle_rows,
        )
        gate_model, gate_train_stats = train_gate(
            gate_train_rows,
            threshold=args.gate_threshold,
            threshold_mode=args.gate_threshold_mode,
        )
        gate_holdout_stats = gate_eval_stats(gate_model, gate_holdout_rows)
        dataset_rows = [
            evaluate_dataset(
                conn,
                args=args,
                candidate_model=candidate_model,
                dataset=dataset,
                gate_model=gate_model,
                variant=variant,
            )
            for dataset in parse_csv(args.datasets)
        ]
    surfaces = {
        'full': aggregate_dataset_rows(dataset_rows, surface_name='full'),
        'holdout': aggregate_dataset_rows(dataset_rows, surface_name='holdout'),
    }
    output_json = args.output_json or args.output_root / 'm684_summary.json'
    output_md = args.output_md or args.output_root / 'm684_report.md'
    payload = {
        'candidate_collect_stats': candidate_stats,
        'candidate_selector_stats': selector_stats,
        'config': {
            'doc_atom_head': args.doc_atom_head,
            'expansion_scale': args.expansion_scale,
            'gate_threshold': args.gate_threshold,
            'gate_threshold_mode': args.gate_threshold_mode,
            'pool_size': args.pool_size,
            'selected_count': args.selected_count,
            'shared_boost': args.shared_boost,
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'gate_collect_stats': gate_collect_stats,
        'gate_holdout_stats': gate_holdout_stats,
        'gate_train_stats': gate_train_stats,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm684_query_local_safe_selector_v1',
        'surfaces': surfaces,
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
    gated = payload['surfaces']['holdout']['sources']['selector_expansion_gate']
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'holdout_delta': gated['delta_vs_baseline'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'query_count': payload['surfaces']['full']['baseline']['query_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
