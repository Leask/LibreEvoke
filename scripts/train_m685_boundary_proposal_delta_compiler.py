#!/usr/bin/env python3
"""Train M685 boundary-aware generated-posting proposal compiler.

M685 is the direct follow-up to M684. M684 showed that a query-level safe gate
has signal, but BM25-tail proposal documents do not reproduce the M683 oracle
delta. This script changes the proposal interface:

1. build a wider native proposal pool from fused/P1/BM25 tails;
2. train a candidate-level model with features relative to the top100
   boundary; and
3. generate a weighted aggregate atom delta from selected proposal documents.

Qrels are used for training labels and evaluation only. Inference uses native
candidate rows, indexed atom postings, and query atoms.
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
from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m676_generated_posting_delta_feasibility import top_overlap
from build_m675_retrieval_posting_teacher import load_doc_atoms
from build_m675_retrieval_posting_teacher import support_stats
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
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m682_balanced_generated_posting_compiler import balanced_train_events
from train_m682_balanced_generated_posting_compiler import grouped_teacher_events
from train_m684_query_local_safe_selector import aggregate_dataset_rows
from train_m684_query_local_safe_selector import delta_row
from train_m684_query_local_safe_selector import fused_score_at
from train_m684_query_local_safe_selector import gate_eval_stats
from train_m684_query_local_safe_selector import gate_score
from train_m684_query_local_safe_selector import iter_jsonl
from train_m684_query_local_safe_selector import metric_row
from train_m684_query_local_safe_selector import oracle_label
from train_m684_query_local_safe_selector import query_atom_features
from train_m684_query_local_safe_selector import query_ids_for_dataset
from train_m684_query_local_safe_selector import query_result_row
from train_m684_query_local_safe_selector import split_for_query
from train_m684_query_local_safe_selector import summarize_source_rows
from train_m684_query_local_safe_selector import train_gate


DEFAULT_TEACHER_EVENTS = M681_ROOT / 'm681_teacher_events.jsonl'
DEFAULT_M683_ORACLE_ROWS = (
    Path('runs/m683_support_safe_boundary_crossing_v1')
    / 'm683_oracle_rows.jsonl'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m685_boundary_proposal_delta_compiler_v1')

PROPOSAL_FEATURES = (
    'bm25_rank_recip',
    'bm25_score_log',
    'bm25_score_gap_to_boundary',
    'boundary_shared_atom_count',
    'fused_rank_gap_from_100',
    'fused_rank_recip',
    'fused_score_gap_to_boundary',
    'is_bm25_visible',
    'is_p1_visible',
    'p1_rank_recip',
    'p1_score_gap_to_boundary',
    'p1_score_log',
    'rank_after_head_log',
    'shared_atom_count',
    'shared_atom_gap_to_boundary',
    'shared_doc_abs_impact',
    'shared_query_abs_impact',
    'source_count',
    'top_head_missing',
    'top_head_shared',
)


@dataclass(frozen=True)
class BoundaryProposalModel:
    classifier: Any
    feature_names: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray


@dataclass(frozen=True)
class ConstantProposalClassifier:
    probability: float

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        probabilities = np.zeros((matrix.shape[0], 2), dtype=np.float64)
        probabilities[:, 0] = 1.0 - self.probability
        probabilities[:, 1] = self.probability
        return probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M685 boundary-aware proposal delta compiler.',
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
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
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


def signed_log(value: Any) -> float:
    if value is None:
        return 0.0
    number = float(value)
    return math.copysign(math.log1p(abs(number)), number)


def recip(value: Any) -> float:
    if value is None:
        return 0.0
    return 1.0 / max(1.0, float(value))


def log1p_nonnegative(value: float) -> float:
    return math.log1p(max(0.0, value))


def query_map_for_dataset(args: argparse.Namespace, dataset: str) -> dict[str, QueryAtoms]:
    path = args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    return {
        query.query_id: query
        for query in parse_query_atoms(path, id_field='id')
    }


def row_rank(row: dict[str, Any], key: str) -> int:
    value = row.get(key)
    if value is None:
        return 1_000_000_000
    return int(value)


def proposal_pool(
    feature_rows: list[dict[str, Any]],
    *,
    bm25_tail_size: int,
    native_tail_size: int,
    p1_tail_size: int,
    pool_size: int,
    preserve_top_k: int,
) -> list[dict[str, Any]]:
    def after_head(row: dict[str, Any]) -> bool:
        return row_rank(row, 'fused_rank') > preserve_top_k

    native_tail = sorted(
        [row for row in feature_rows if after_head(row)],
        key=lambda row: (row_rank(row, 'fused_rank'), str(row['doc_id'])),
    )[:native_tail_size]
    p1_tail = sorted(
        [
            row for row in feature_rows
            if after_head(row) and row.get('p1_rank') is not None
        ],
        key=lambda row: (row_rank(row, 'p1_rank'), str(row['doc_id'])),
    )[:p1_tail_size]
    bm25_tail = sorted(
        [
            row for row in feature_rows
            if after_head(row) and row.get('bm25_rank') is not None
        ],
        key=lambda row: (row_rank(row, 'bm25_rank'), str(row['doc_id'])),
    )[:bm25_tail_size]
    selected = []
    seen = set()
    for row in [*native_tail, *p1_tail, *bm25_tail]:
        doc_id = str(row['doc_id'])
        if doc_id in seen:
            continue
        seen.add(doc_id)
        selected.append(row)
        if len(selected) >= pool_size:
            break
    return selected


def boundary_row(feature_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in feature_rows:
        if row_rank(row, 'fused_rank') == 100:
            return row
    ordered = sorted(
        feature_rows,
        key=lambda row: abs(row_rank(row, 'fused_rank') - 100),
    )
    return ordered[0] if ordered else None


def support_for(
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, Any] | None,
    query: QueryAtoms,
) -> dict[str, float]:
    support = support_stats(
        doc_atoms=doc_atoms,
        doc_atom_head=args.support_head,
        query_atom_ids=query.atom_ids,
        query_atom_impacts=query.atom_impacts,
    )
    return {
        'shared_atom_count': float(support['shared_atom_count']),
        'shared_doc_abs_impact': float(support['shared_doc_abs_impact']),
        'shared_query_abs_impact': float(support['shared_query_abs_impact']),
        'top_head_missing': float(support['doc_top_head_missing']),
        'top_head_shared': float(support['doc_top_head_shared']),
    }


def proposal_features(
    *,
    args: argparse.Namespace,
    boundary_atoms: dict[str, Any] | None,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, Any] | None,
    query: QueryAtoms,
    row: dict[str, Any],
) -> dict[str, float]:
    support = support_for(args=args, doc_atoms=doc_atoms, query=query)
    boundary_support = support_for(
        args=args,
        doc_atoms=boundary_atoms,
        query=query,
    ) if boundary else {
        'shared_atom_count': 0.0,
        'shared_doc_abs_impact': 0.0,
        'shared_query_abs_impact': 0.0,
        'top_head_missing': 0.0,
        'top_head_shared': 0.0,
    }
    boundary_fused = float((boundary or {}).get('score') or 0.0)
    boundary_p1 = float((boundary or {}).get('p1_score') or 0.0)
    boundary_bm25 = float((boundary or {}).get('bm25_score') or 0.0)
    fused_rank = row_rank(row, 'fused_rank')
    return {
        'bm25_rank_recip': recip(row.get('bm25_rank')),
        'bm25_score_log': signed_log(row.get('bm25_score')),
        'bm25_score_gap_to_boundary': (
            signed_log(row.get('bm25_score')) - signed_log(boundary_bm25)
        ),
        'boundary_shared_atom_count': boundary_support['shared_atom_count'],
        'fused_rank_gap_from_100': float(max(0, fused_rank - 100)),
        'fused_rank_recip': recip(row.get('fused_rank')),
        'fused_score_gap_to_boundary': (
            signed_log(row.get('score')) - signed_log(boundary_fused)
        ),
        'is_bm25_visible': 1.0 if row.get('bm25_rank') is not None else 0.0,
        'is_p1_visible': 1.0 if row.get('p1_rank') is not None else 0.0,
        'p1_rank_recip': recip(row.get('p1_rank')),
        'p1_score_gap_to_boundary': (
            signed_log(row.get('p1_score')) - signed_log(boundary_p1)
        ),
        'p1_score_log': signed_log(row.get('p1_score')),
        'rank_after_head_log': log1p_nonnegative(fused_rank - args.preserve_top_k),
        'shared_atom_count': support['shared_atom_count'],
        'shared_atom_gap_to_boundary': (
            support['shared_atom_count'] - boundary_support['shared_atom_count']
        ),
        'shared_doc_abs_impact': support['shared_doc_abs_impact'],
        'shared_query_abs_impact': support['shared_query_abs_impact'],
        'source_count': float(row.get('source_count') or 0.0),
        'top_head_missing': support['top_head_missing'],
        'top_head_shared': support['top_head_shared'],
    }


def train_proposal_model(
    rows: list[dict[str, Any]],
) -> tuple[BoundaryProposalModel, dict[str, Any]]:
    if not rows:
        raise ValueError('no proposal training rows')
    labels = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    matrix = np.asarray([
        [float(row['features'][name]) for name in PROPOSAL_FEATURES]
        for row in rows
    ], dtype=np.float64)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    if len(set(labels.tolist())) == 1:
        classifier: Any = ConstantProposalClassifier(float(labels[0]))
    else:
        classifier = LogisticRegression(
            C=0.5,
            class_weight='balanced',
            max_iter=1000,
            random_state=6851,
        )
        classifier.fit(scaled, labels)
    scores = classifier.predict_proba(scaled)[:, 1]
    auc = (
        float(roc_auc_score(labels, scores))
        if len(set(labels.tolist())) > 1 else 0.5
    )
    top_weights = []
    if hasattr(classifier, 'coef_'):
        top_weights = sorted(
            zip(PROPOSAL_FEATURES, classifier.coef_[0].tolist(), strict=False),
            key=lambda item: -abs(float(item[1])),
        )[:10]
    return BoundaryProposalModel(
        classifier=classifier,
        feature_names=PROPOSAL_FEATURES,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), {
        'auc': auc,
        'candidate_rows': len(rows),
        'negative_rows': int((labels == 0).sum()),
        'positive_rows': int((labels == 1).sum()),
        'positive_share': float((labels == 1).sum() / len(rows)),
        'top_weights': top_weights,
    }


def proposal_score(model: BoundaryProposalModel, features: dict[str, float]) -> float:
    row = np.asarray(
        [[float(features[name]) for name in model.feature_names]],
        dtype=np.float64,
    )
    scale = np.where(model.scaler_scale == 0.0, 1.0, model.scaler_scale)
    scaled = (row - model.scaler_mean) / scale
    return float(model.classifier.predict_proba(scaled)[0, 1])


def selected_proposals(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    model: BoundaryProposalModel,
    pool: list[dict[str, Any]],
    query: QueryAtoms,
) -> list[tuple[str, float]]:
    boundary_id = str(boundary['doc_id']) if boundary else ''
    boundary_atoms = doc_atoms.get(boundary_id)
    scored = []
    for row in pool:
        doc_id = str(row['doc_id'])
        features = proposal_features(
            args=args,
            boundary=boundary,
            boundary_atoms=boundary_atoms,
            doc_atoms=doc_atoms.get(doc_id),
            query=query,
            row=row,
        )
        scored.append((proposal_score(model, features), doc_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [
        (doc_id, score)
        for score, doc_id in scored[:args.selected_count]
    ]


def bm25_reference_selected(
    *,
    args: argparse.Namespace,
    pool: list[dict[str, Any]],
) -> list[tuple[str, float]]:
    ordered = sorted(
        pool,
        key=lambda row: (row_rank(row, 'bm25_rank'), row_rank(row, 'fused_rank')),
    )
    return [
        (str(row['doc_id']), 1.0)
        for row in ordered[:args.selected_count]
    ]


def weighted_generated_query(
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, dict[str, Any]],
    query: QueryAtoms,
    selected: list[tuple[str, float]],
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
    if not selected:
        return query
    raw_scores = [max(0.0, float(score)) for _, score in selected]
    total_score = sum(raw_scores)
    if total_score <= 0.0:
        raw_scores = [1.0 for _ in selected]
        total_score = float(len(raw_scores))
    atom_votes: dict[int, float] = defaultdict(float)
    for (doc_id, _), raw_score in zip(selected, raw_scores, strict=False):
        doc_atom = doc_atoms.get(doc_id)
        if not doc_atom:
            continue
        multiplier = raw_score / total_score
        for atom_id, impact in top_doc_pairs(
            doc_atom,
            append_count=args.doc_atom_head,
        ):
            atom_votes[int(atom_id)] += multiplier * float(impact)
    for atom_id, impact in sorted(
        atom_votes.items(),
        key=lambda item: (-abs(item[1]), item[0]),
    ):
        if atom_id in weights:
            if weights[atom_id] * impact > 0.0:
                weights[atom_id] *= args.shared_boost
            continue
        weights[atom_id] = args.expansion_scale * impact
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


def collect_proposal_rows(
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
            pool = proposal_pool(
                feature_rows,
                bm25_tail_size=args.bm25_tail_size,
                native_tail_size=args.native_tail_size,
                p1_tail_size=args.p1_tail_size,
                pool_size=args.proposal_pool_size,
                preserve_top_k=args.preserve_top_k,
            )
            boundary = boundary_row(feature_rows)
            pools_by_query[query_id] = (boundary, events, pool, query)
            doc_ids_to_load.update(str(row['doc_id']) for row in pool)
            if boundary:
                doc_ids_to_load.add(str(boundary['doc_id']))
        doc_atoms = load_doc_atoms(
            conn,
            relation=eval_args.doc_atom_table,
            doc_ids=doc_ids_to_load,
        )
        for query_id, (boundary, events, pool, query) in pools_by_query.items():
            target_ids = {str(event['positive_doc_id']) for event in events}
            visible_targets = target_ids & {str(row['doc_id']) for row in pool}
            counters['target_ids'] += len(target_ids)
            counters['visible_target_ids'] += len(visible_targets)
            boundary_id = str(boundary['doc_id']) if boundary else ''
            boundary_atoms = doc_atoms.get(boundary_id)
            for row in pool:
                doc_id = str(row['doc_id'])
                rows.append({
                    'dataset': dataset,
                    'doc_id': doc_id,
                    'features': proposal_features(
                        args=args,
                        boundary=boundary,
                        boundary_atoms=boundary_atoms,
                        doc_atoms=doc_atoms.get(doc_id),
                        query=query,
                        row=row,
                    ),
                    'label': 1 if doc_id in target_ids else 0,
                    'query_id': query_id,
                })
    counters['candidate_rows'] = len(rows)
    counters['positive_rows'] = sum(int(row['label'] > 0) for row in rows)
    return rows, dict(counters)


def proposal_gate_features(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    model: BoundaryProposalModel,
    pool: list[dict[str, Any]],
    query: QueryAtoms,
) -> dict[str, float]:
    features = query_atom_features(query)
    score_95 = fused_score_at(feature_rows, 95)
    score_100 = fused_score_at(feature_rows, 100)
    score_101 = fused_score_at(feature_rows, 101)
    boundary_id = str(boundary['doc_id']) if boundary else ''
    boundary_atoms = doc_atoms.get(boundary_id)
    proposal_scores = []
    shared_counts = []
    source_counts = []
    bm25_scores = []
    for row in pool:
        doc_id = str(row['doc_id'])
        row_features = proposal_features(
            args=args,
            boundary=boundary,
            boundary_atoms=boundary_atoms,
            doc_atoms=doc_atoms.get(doc_id),
            query=query,
            row=row,
        )
        proposal_scores.append(proposal_score(model, row_features))
        shared_counts.append(row_features['shared_atom_count'])
        source_counts.append(float(row.get('source_count') or 0.0))
        if row.get('bm25_score') is not None:
            bm25_scores.append(signed_log(row.get('bm25_score')))
    proposal_scores.sort(reverse=True)
    features.update({
        'bm25_pool_score_log_max': max(bm25_scores) if bm25_scores else 0.0,
        'bm25_pool_score_log_mean': mean(bm25_scores),
        'fused_gap_95_101': score_95 - score_101,
        'fused_gap_100_101': score_100 - score_101,
        'fused_score_100': score_100,
        'fused_score_101': score_101,
        'pool_size_log': log1p_nonnegative(len(pool)),
        'selector_margin_1_2': (
            proposal_scores[0] - proposal_scores[1]
            if len(proposal_scores) >= 2 else 0.0
        ),
        'selector_score_max': proposal_scores[0] if proposal_scores else 0.0,
        'selector_score_mean': mean(proposal_scores),
        'top_candidate_shared_atoms': max(shared_counts) if shared_counts else 0.0,
        'top_source_count': max(source_counts) if source_counts else 0.0,
    })
    return features


def collect_gate_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    oracle_rows: list[dict[str, Any]],
    proposal_model: BoundaryProposalModel,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    grouped_rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in oracle_rows:
        grouped_rows[str(row['dataset'])][str(row['query_id'])] = row
    train_rows = []
    holdout_rows = []
    counters: Counter[str] = Counter()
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
            pool = proposal_pool(
                feature_rows,
                bm25_tail_size=args.bm25_tail_size,
                native_tail_size=args.native_tail_size,
                p1_tail_size=args.p1_tail_size,
                pool_size=args.proposal_pool_size,
                preserve_top_k=args.preserve_top_k,
            )
            boundary = boundary_row(feature_rows)
            pools[query_id] = (boundary, feature_rows, oracle, pool, query)
            doc_ids_to_load.update(str(row['doc_id']) for row in pool)
            if boundary:
                doc_ids_to_load.add(str(boundary['doc_id']))
        doc_atoms = load_doc_atoms(
            conn,
            relation=eval_args.doc_atom_table,
            doc_ids=doc_ids_to_load,
        )
        for query_id, (boundary, feature_rows, oracle, pool, query) in pools.items():
            features = proposal_gate_features(
                args=args,
                boundary=boundary,
                doc_atoms=doc_atoms,
                feature_rows=feature_rows,
                model=proposal_model,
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


def docs_for_selected(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, dict[str, Any]],
    doc_ord_map_table: str,
    eval_args: argparse.Namespace,
    query: QueryAtoms,
    selected: list[tuple[str, float]],
) -> list[str]:
    delta_query = weighted_generated_query(
        args=args,
        doc_atoms=doc_atoms,
        query=query,
        selected=selected,
    )
    delta_rows = query_native_hybrid_feature_rows(
        conn,
        args=eval_args,
        doc_ord_map_table=doc_ord_map_table,
        query=delta_query,
    )
    return [str(row['doc_id']) for row in baseline_order(delta_rows)]


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    gate_model: Any,
    proposal_model: BoundaryProposalModel,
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
        pool = proposal_pool(
            feature_rows,
            bm25_tail_size=args.bm25_tail_size,
            native_tail_size=args.native_tail_size,
            p1_tail_size=args.p1_tail_size,
            pool_size=args.proposal_pool_size,
            preserve_top_k=args.preserve_top_k,
        )
        boundary = boundary_row(feature_rows)
        pools[query_id] = (boundary, feature_rows, pool, query)
        doc_ids_to_load.update(str(row['doc_id']) for row in pool)
        if boundary:
            doc_ids_to_load.add(str(boundary['doc_id']))
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    rows = {
        'full': defaultdict(list),
        'holdout': defaultdict(list),
    }
    for query_id, (boundary, feature_rows, pool, query) in pools.items():
        holdout = split_for_query(args, dataset=dataset, query_id=query_id) == 'holdout'
        baseline_docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        m674_docs = [
            str(row['doc_id'])
            for row in m670_order(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
            )
        ]
        bm25_selected = bm25_reference_selected(args=args, pool=pool)
        proposal_selected = selected_proposals(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            model=proposal_model,
            pool=pool,
            query=query,
        )
        features = proposal_gate_features(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            model=proposal_model,
            pool=pool,
            query=query,
        )
        score = gate_score(gate_model, features)
        apply_gate = score >= gate_model.threshold
        bm25_docs = docs_for_selected(
            conn,
            args=args,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            eval_args=eval_args,
            query=query,
            selected=bm25_selected,
        )
        proposal_docs = docs_for_selected(
            conn,
            args=args,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            eval_args=eval_args,
            query=query,
            selected=proposal_selected,
        )
        source_docs = {
            'baseline': (baseline_docs, False, 0.0, None),
            'm674': (m674_docs, True, 1.0, args.preserve_top_k),
            'bm25_pool_expansion_all': (
                bm25_docs,
                True,
                1.0,
                args.preserve_top_k,
            ),
            'proposal_expansion_all': (
                proposal_docs,
                True,
                score,
                args.preserve_top_k,
            ),
            'proposal_expansion_gate': (
                proposal_docs if apply_gate else baseline_docs,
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


def interpretation(payload: dict[str, Any]) -> str:
    holdout = payload['surfaces']['holdout']
    full = payload['surfaces']['full']
    gated = holdout['sources'].get('proposal_expansion_gate')
    if not gated:
        return 'No gated proposal result was produced; do not continue.'
    gated_delta = gated['delta_vs_baseline']
    full_gated = full['sources']['proposal_expansion_gate']
    if gated['summary']['mean_top95_overlap'] < 0.97:
        return (
            'Reject M685: the gated proposal does not preserve holdout top95 '
            'strongly enough.'
        )
    if gated_delta['candidate_upper_bound'] < -1.0e-9:
        return 'Reject M685: holdout candidate upper bound drops.'
    if (
        gated_delta['recall_at_100'] <= 0.0
        or gated_delta['map_at_100'] <= 0.0
    ):
        return (
            'Do not promote M685. Boundary-aware proposal still fails to '
            'produce positive holdout Recall/MAP together.'
        )
    if full_gated['delta_vs_baseline']['recall_at_100'] <= 0.0:
        return (
            'M685 has holdout lift but no full-surface Recall lift. Keep the '
            'proposal signal but do not promote.'
        )
    return (
        'M685 produces a non-oracle positive boundary proposal. Promote to a '
        'broader native validation and compare against M674.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M685 Boundary Proposal Delta Compiler',
        '',
        (
            'M685 changes the M684 proposal interface. It trains a '
            'boundary-aware candidate proposal model over a wider native '
            'fused/P1/BM25 tail pool, then generates weighted aggregate atom '
            'deltas from selected proposals.'
        ),
        '',
        '## Proposal Stats',
        '',
        f"- Candidate rows: `{payload['proposal_stats']['candidate_rows']}`",
        f"- Positive rows: `{payload['proposal_stats']['positive_rows']}`",
        f"- Positive share: `{payload['proposal_stats']['positive_share']:.6f}`",
        f"- Train AUC: `{payload['proposal_stats']['auc']:.6f}`",
        f"- Visible target ids: "
        f"`{payload['proposal_collect_stats'].get('visible_target_ids', 0)}` / "
        f"`{payload['proposal_collect_stats'].get('target_ids', 0)}`",
        '',
        'Top proposal weights:',
        '',
    ]
    for name, value in payload['proposal_stats'].get('top_weights', []):
        lines.append(f"- `{name}`: `{float(value):.6f}`")
    lines.extend([
        '',
        '## Gate Stats',
        '',
        f"- Train rows: `{payload['gate_train_stats']['row_count']}`",
        f"- Train AUC: `{payload['gate_train_stats']['auc']:.6f}`",
        f"- Holdout rows: `{payload['gate_holdout_stats']['row_count']}`",
        f"- Holdout AUC: `{payload['gate_holdout_stats']['auc']:.6f}`",
        f"- Holdout precision: "
        f"`{payload['gate_holdout_stats']['precision']:.6f}`",
        f"- Holdout recall: `{payload['gate_holdout_stats']['recall']:.6f}`",
        '',
    ])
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
            'bm25_pool_expansion_all',
            'proposal_expansion_all',
            'proposal_expansion_gate',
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
            'bm25_pool_expansion_all',
            'proposal_expansion_all',
            'proposal_expansion_gate',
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
    with psycopg.connect(args.dsn) as conn:
        proposal_rows, proposal_collect_stats = collect_proposal_rows(
            conn,
            args=args,
            train_events=train_events,
        )
        proposal_model, proposal_stats = train_proposal_model(proposal_rows)
        gate_train_rows, gate_holdout_rows, gate_collect_stats = collect_gate_rows(
            conn,
            args=args,
            oracle_rows=oracle_rows,
            proposal_model=proposal_model,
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
                dataset=dataset,
                gate_model=gate_model,
                proposal_model=proposal_model,
            )
            for dataset in parse_csv(args.datasets)
        ]
    surfaces = {
        'full': aggregate_dataset_rows(dataset_rows, surface_name='full'),
        'holdout': aggregate_dataset_rows(dataset_rows, surface_name='holdout'),
    }
    output_json = args.output_json or args.output_root / 'm685_summary.json'
    output_md = args.output_md or args.output_root / 'm685_report.md'
    payload = {
        'config': {
            'bm25_tail_size': args.bm25_tail_size,
            'doc_atom_head': args.doc_atom_head,
            'expansion_scale': args.expansion_scale,
            'gate_threshold_mode': args.gate_threshold_mode,
            'native_tail_size': args.native_tail_size,
            'p1_tail_size': args.p1_tail_size,
            'proposal_pool_size': args.proposal_pool_size,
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
        'proposal_collect_stats': proposal_collect_stats,
        'proposal_stats': proposal_stats,
        'schema': 'm685_boundary_proposal_delta_compiler_v1',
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
    gated = payload['surfaces']['holdout']['sources']['proposal_expansion_gate']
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
