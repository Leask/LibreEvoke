#!/usr/bin/env python3
"""Train M686 atom-level generated-posting delta compiler.

M686 follows the M685 negative result. M685 improved candidate-document
visibility, but copying or averaging selected document atoms was still the
wrong delta basis. M686 changes the target from document selection to atom-level
delta prediction:

1. reconstruct M683 accepted generated queries on the training split;
2. extract added/boosted atoms as labels;
3. build inference-time atom candidates from native proposal-pool doc atoms;
4. train a global atom proposal model; and
5. evaluate sparse generated query deltas through the native shared15 path.
"""

from __future__ import annotations

import argparse
import json
import math
import re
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
from audit_m683_support_safe_boundary_crossing import DeltaVariant
from audit_m683_support_safe_boundary_crossing import generated_query
from audit_m683_support_safe_boundary_crossing import grouped_teacher_events
from audit_m683_support_safe_boundary_crossing import select_query_events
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
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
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
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import log1p_nonnegative
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m685_boundary_proposal_delta_compiler import recip
from train_m685_boundary_proposal_delta_compiler import row_rank
from train_m685_boundary_proposal_delta_compiler import signed_log


DEFAULT_TEACHER_EVENTS = M681_ROOT / 'm681_teacher_events.jsonl'
DEFAULT_M683_ORACLE_ROWS = (
    Path('runs/m683_support_safe_boundary_crossing_v1')
    / 'm683_oracle_rows.jsonl'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m686_atom_delta_compiler_v1')

ATOM_FEATURES = (
    'abs_vote_mean',
    'abs_vote_sum',
    'bm25_visible_share',
    'boundary_abs_impact',
    'boundary_atom',
    'in_query',
    'max_abs_impact',
    'max_bm25_rank_recip',
    'max_fused_rank_recip',
    'max_p1_rank_recip',
    'max_source_count',
    'mean_abs_impact',
    'negative_vote_share',
    'opposite_sign_vote_sum',
    'p1_visible_share',
    'positive_vote_share',
    'query_abs_impact',
    'same_sign_vote_sum',
    'score_weight_sum',
    'signed_vote_mean',
    'signed_vote_sum',
    'vote_count_log',
)


@dataclass(frozen=True)
class AtomDeltaModel:
    classifier: Any
    feature_names: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray


@dataclass(frozen=True)
class ConstantAtomClassifier:
    probability: float

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        probabilities = np.zeros((matrix.shape[0], 2), dtype=np.float64)
        probabilities[:, 0] = 1.0 - self.probability
        probabilities[:, 1] = self.probability
        return probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M686 atom-level generated-posting compiler.',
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
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--selected-atom-count', type=int, default=8)
    parser.add_argument('--expansion-scale', type=float, default=0.05)
    parser.add_argument('--shared-boost', type=float, default=1.15)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-events-per-query', type=int, default=6)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=96)
    parser.add_argument('--max-negative-atoms-per-query', type=int, default=64)
    parser.add_argument('--gate-threshold', type=float, default=0.5)
    parser.add_argument('--gate-threshold-mode', choices=('fixed', 'f05'),
                        default='f05')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def query_map_for_dataset(args: argparse.Namespace, dataset: str) -> dict[str, QueryAtoms]:
    path = args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    return {
        query.query_id: query
        for query in parse_query_atoms(path, id_field='id')
    }


def parse_variant_name(name: str) -> DeltaVariant | None:
    match = re.fullmatch(r'append(\d+)_s([0-9.]+)_shared([0-9.]+)', name)
    if not match:
        return None
    append_count, scale, boost = match.groups()
    return DeltaVariant(
        append_count=int(append_count),
        delta_scale=float(scale),
        name=name,
        shared_boost=float(boost),
    )


def query_atom_map(query: QueryAtoms) -> dict[int, float]:
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            query.atom_ids,
            query.atom_impacts,
            strict=False,
        )
    }


def target_delta_atoms(
    *,
    generated: QueryAtoms,
    query: QueryAtoms,
) -> set[int]:
    baseline = query_atom_map(query)
    result = set()
    for atom_id, impact in query_atom_map(generated).items():
        old = baseline.get(atom_id)
        if old is None:
            result.add(atom_id)
        elif abs(impact) > abs(old) * 1.000001:
            result.add(atom_id)
    return result


def target_atoms_for_oracle(
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, dict[str, Any]],
    events: list[dict[str, Any]],
    oracle: dict[str, Any],
    query: QueryAtoms,
) -> set[int]:
    rank_choice = oracle.get('rank_safe_oracle') or {}
    if not bool(rank_choice.get('accepted')):
        return set()
    variant = parse_variant_name(str(rank_choice.get('variant')))
    if variant is None:
        return set()
    positive_atoms = [
        doc_atoms[str(event['positive_doc_id'])]
        for event in events
        if str(event['positive_doc_id']) in doc_atoms
    ]
    if not positive_atoms:
        return set()
    generated = generated_query(
        max_query_atoms=args.max_query_atoms,
        positive_doc_atoms=positive_atoms,
        query=query,
        variant=variant,
    )
    return target_delta_atoms(generated=generated, query=query)


def doc_atom_vote_weight(row: dict[str, Any]) -> float:
    rank_gap = max(1.0, row_rank(row, 'fused_rank') - 95.0)
    return 1.0 / math.sqrt(rank_gap)


def boundary_atom_map(
    doc_atoms: dict[str, dict[str, Any]],
    boundary: dict[str, Any] | None,
    *,
    head: int,
) -> dict[int, float]:
    if not boundary:
        return {}
    atom_row = doc_atoms.get(str(boundary['doc_id']))
    if not atom_row:
        return {}
    return {
        int(atom_id): float(impact)
        for atom_id, impact in top_doc_pairs(atom_row, append_count=head)
    }


def atom_candidate_rows(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    pool: list[dict[str, Any]],
    query: QueryAtoms,
) -> list[dict[str, Any]]:
    query_atoms = query_atom_map(query)
    boundary_atoms = boundary_atom_map(
        doc_atoms,
        boundary,
        head=args.doc_atom_head,
    )
    stats: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in pool:
        doc_id = str(row['doc_id'])
        atom_row = doc_atoms.get(doc_id)
        if not atom_row:
            continue
        weight = doc_atom_vote_weight(row)
        for atom_id, impact in top_doc_pairs(
            atom_row,
            append_count=args.doc_atom_head,
        ):
            atom_id = int(atom_id)
            impact = float(impact)
            item = stats[atom_id]
            item['abs_vote_sum'] += abs(impact) * weight
            item['signed_vote_sum'] += impact * weight
            item['score_weight_sum'] += weight
            item['vote_count'] += 1.0
            item['positive_vote_count'] += 1.0 if impact > 0.0 else 0.0
            item['negative_vote_count'] += 1.0 if impact < 0.0 else 0.0
            item['max_abs_impact'] = max(item['max_abs_impact'], abs(impact))
            item['max_fused_rank_recip'] = max(
                item['max_fused_rank_recip'],
                recip(row.get('fused_rank')),
            )
            item['max_p1_rank_recip'] = max(
                item['max_p1_rank_recip'],
                recip(row.get('p1_rank')),
            )
            item['max_bm25_rank_recip'] = max(
                item['max_bm25_rank_recip'],
                recip(row.get('bm25_rank')),
            )
            item['max_source_count'] = max(
                item['max_source_count'],
                float(row.get('source_count') or 0.0),
            )
            if row.get('bm25_rank') is not None:
                item['bm25_visible_count'] += 1.0
            if row.get('p1_rank') is not None:
                item['p1_visible_count'] += 1.0
    rows = []
    for atom_id, item in stats.items():
        vote_count = max(1.0, item['vote_count'])
        weight_sum = max(1.0e-12, item['score_weight_sum'])
        query_impact = query_atoms.get(atom_id, 0.0)
        signed_vote = item['signed_vote_sum']
        same = 0.0
        opposite = 0.0
        if query_impact != 0.0:
            if query_impact * signed_vote > 0.0:
                same = abs(signed_vote)
            elif query_impact * signed_vote < 0.0:
                opposite = abs(signed_vote)
        boundary_impact = boundary_atoms.get(atom_id, 0.0)
        features = {
            'abs_vote_mean': item['abs_vote_sum'] / weight_sum,
            'abs_vote_sum': item['abs_vote_sum'],
            'bm25_visible_share': item['bm25_visible_count'] / vote_count,
            'boundary_abs_impact': abs(boundary_impact),
            'boundary_atom': 1.0 if boundary_impact else 0.0,
            'in_query': 1.0 if query_impact else 0.0,
            'max_abs_impact': item['max_abs_impact'],
            'max_bm25_rank_recip': item['max_bm25_rank_recip'],
            'max_fused_rank_recip': item['max_fused_rank_recip'],
            'max_p1_rank_recip': item['max_p1_rank_recip'],
            'max_source_count': item['max_source_count'],
            'mean_abs_impact': item['abs_vote_sum'] / vote_count,
            'negative_vote_share': item['negative_vote_count'] / vote_count,
            'opposite_sign_vote_sum': opposite,
            'p1_visible_share': item['p1_visible_count'] / vote_count,
            'positive_vote_share': item['positive_vote_count'] / vote_count,
            'query_abs_impact': abs(query_impact),
            'same_sign_vote_sum': same,
            'score_weight_sum': item['score_weight_sum'],
            'signed_vote_mean': signed_vote / weight_sum,
            'signed_vote_sum': signed_vote,
            'vote_count_log': log1p_nonnegative(item['vote_count']),
        }
        rows.append({
            'atom_id': atom_id,
            'features': features,
            'impact': signed_vote / weight_sum,
        })
    rows.sort(
        key=lambda row: (
            -float(row['features']['abs_vote_sum']),
            int(row['atom_id']),
        ),
    )
    return rows[:args.max_atom_candidates_per_query]


def train_atom_model(rows: list[dict[str, Any]]) -> tuple[AtomDeltaModel, dict[str, Any]]:
    if not rows:
        raise ValueError('no atom training rows')
    labels = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    matrix = np.asarray([
        [float(row['features'][name]) for name in ATOM_FEATURES]
        for row in rows
    ], dtype=np.float64)
    matrix = np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    if len(set(labels.tolist())) == 1:
        classifier: Any = ConstantAtomClassifier(float(labels[0]))
    else:
        classifier = LogisticRegression(
            C=0.5,
            class_weight='balanced',
            max_iter=1000,
            random_state=6861,
        )
        classifier.fit(scaled, labels)
    scores = np.nan_to_num(
        classifier.predict_proba(scaled)[:, 1],
        neginf=0.0,
        posinf=1.0,
    )
    auc = safe_binary_auc(labels, scores)
    top_weights = []
    if hasattr(classifier, 'coef_'):
        top_weights = sorted(
            zip(ATOM_FEATURES, classifier.coef_[0].tolist(), strict=False),
            key=lambda item: -abs(float(item[1])),
        )[:10]
    return AtomDeltaModel(
        classifier=classifier,
        feature_names=ATOM_FEATURES,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), {
        'auc': auc,
        'negative_rows': int((labels == 0).sum()),
        'positive_rows': int((labels == 1).sum()),
        'positive_share': float((labels == 1).sum() / len(rows)),
        'row_count': len(rows),
        'top_weights': top_weights,
    }


def safe_binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float64))
    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())
    if positive_count == 0 or negative_count == 0:
        return 0.5
    try:
        return float(roc_auc_score(labels, scores))
    except (IndexError, ValueError):
        order = np.argsort(scores, kind='mergesort')
        sorted_scores = scores[order]
        ranks = np.empty(len(scores), dtype=np.float64)
        index = 0
        while index < len(scores):
            end = index + 1
            while end < len(scores) and sorted_scores[end] == sorted_scores[index]:
                end += 1
            avg_rank = (index + 1 + end) / 2.0
            ranks[order[index:end]] = avg_rank
            index = end
        positive_rank_sum = float(ranks[labels == 1].sum())
        return (
            positive_rank_sum - positive_count * (positive_count + 1) / 2.0
        ) / (positive_count * negative_count)


def atom_score(model: AtomDeltaModel, features: dict[str, float]) -> float:
    row = np.asarray(
        [[float(features[name]) for name in model.feature_names]],
        dtype=np.float64,
    )
    row = np.nan_to_num(row, neginf=-1.0e6, posinf=1.0e6)
    scale = np.where(model.scaler_scale == 0.0, 1.0, model.scaler_scale)
    scaled = (row - model.scaler_mean) / scale
    return float(model.classifier.predict_proba(scaled)[0, 1])


def selected_atoms(
    *,
    atom_rows: list[dict[str, Any]],
    model: AtomDeltaModel,
    selected_count: int,
) -> list[dict[str, Any]]:
    scored = []
    for row in atom_rows:
        scored.append((atom_score(model, row['features']), row))
    scored.sort(key=lambda item: (-item[0], int(item[1]['atom_id'])))
    selected = []
    for score, row in scored[:selected_count]:
        copied = dict(row)
        copied['score'] = score
        selected.append(copied)
    return selected


def generated_query_from_atoms(
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
    selected: list[dict[str, Any]],
) -> QueryAtoms:
    weights = query_atom_map(query)
    original_atoms = set(weights)
    for row in selected:
        atom_id = int(row['atom_id'])
        impact = float(row.get('impact') or 0.0)
        if impact == 0.0:
            continue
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


def collect_atom_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    events_by_dataset: dict[str, dict[str, list[dict[str, Any]]]],
    oracle_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    oracle_by_dataset: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in oracle_rows:
        dataset = str(row['dataset'])
        query_id = str(row['query_id'])
        if split_for_query(args, dataset=dataset, query_id=query_id) != 'train':
            continue
        oracle_by_dataset[dataset][query_id] = row
    rows = []
    counters: Counter[str] = Counter()
    for dataset, by_query in oracle_by_dataset.items():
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
        event_group = events_by_dataset.get(dataset, {})
        for query_id, oracle in by_query.items():
            query = queries.get(query_id)
            if query is None:
                counters['missing_query'] += 1
                continue
            events = select_query_events(
                event_group.get(query_id, []),
                max_events=args.max_events_per_query,
            )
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
            pools[query_id] = (boundary, events, oracle, pool, query)
            doc_ids_to_load.update(str(row['doc_id']) for row in pool)
            if boundary:
                doc_ids_to_load.add(str(boundary['doc_id']))
            doc_ids_to_load.update(str(event['positive_doc_id']) for event in events)
        doc_atoms = load_doc_atoms(
            conn,
            relation=eval_args.doc_atom_table,
            doc_ids=doc_ids_to_load,
        )
        for query_id, (boundary, events, oracle, pool, query) in pools.items():
            target_atoms = target_atoms_for_oracle(
                args=args,
                doc_atoms=doc_atoms,
                events=events,
                oracle=oracle,
                query=query,
            )
            atom_rows = atom_candidate_rows(
                args=args,
                boundary=boundary,
                doc_atoms=doc_atoms,
                pool=pool,
                query=query,
            )
            visible_targets = target_atoms & {
                int(row['atom_id']) for row in atom_rows
            }
            counters['target_atoms'] += len(target_atoms)
            counters['visible_target_atoms'] += len(visible_targets)
            positives = []
            negatives = []
            for row in atom_rows:
                labeled = dict(row)
                labeled['dataset'] = dataset
                labeled['label'] = 1 if int(row['atom_id']) in target_atoms else 0
                labeled['query_id'] = query_id
                if labeled['label']:
                    positives.append(labeled)
                else:
                    negatives.append(labeled)
            negatives = negatives[:args.max_negative_atoms_per_query]
            rows.extend(positives)
            rows.extend(negatives)
    counters['row_count'] = len(rows)
    counters['positive_rows'] = sum(int(row['label'] > 0) for row in rows)
    return rows, dict(counters)


def atom_gate_features(
    *,
    args: argparse.Namespace,
    atom_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    model: AtomDeltaModel,
    pool: list[dict[str, Any]],
    query: QueryAtoms,
) -> dict[str, float]:
    features = query_atom_features(query)
    score_95 = fused_score_at(feature_rows, 95)
    score_100 = fused_score_at(feature_rows, 100)
    score_101 = fused_score_at(feature_rows, 101)
    atom_scores = [atom_score(model, row['features']) for row in atom_rows]
    atom_scores.sort(reverse=True)
    bm25_scores = [
        signed_log(row.get('bm25_score'))
        for row in pool
        if row.get('bm25_score') is not None
    ]
    top_shared = max(
        [float(row['features']['in_query']) for row in atom_rows],
        default=0.0,
    )
    features.update({
        'bm25_pool_score_log_max': max(bm25_scores) if bm25_scores else 0.0,
        'bm25_pool_score_log_mean': mean(bm25_scores),
        'fused_gap_95_101': score_95 - score_101,
        'fused_gap_100_101': score_100 - score_101,
        'fused_score_100': score_100,
        'fused_score_101': score_101,
        'pool_size_log': log1p_nonnegative(len(pool)),
        'selector_margin_1_2': (
            atom_scores[0] - atom_scores[1] if len(atom_scores) >= 2 else 0.0
        ),
        'selector_score_max': atom_scores[0] if atom_scores else 0.0,
        'selector_score_mean': mean(atom_scores),
        'top_candidate_shared_atoms': top_shared,
        'top_source_count': max(
            [float(row.get('source_count') or 0.0) for row in pool],
            default=0.0,
        ),
    })
    return features


def collect_gate_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    atom_model: AtomDeltaModel,
    oracle_rows: list[dict[str, Any]],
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
            atom_rows = atom_candidate_rows(
                args=args,
                boundary=boundary,
                doc_atoms=doc_atoms,
                pool=pool,
                query=query,
            )
            features = atom_gate_features(
                args=args,
                atom_rows=atom_rows,
                feature_rows=feature_rows,
                model=atom_model,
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


def docs_for_atom_delta(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    atom_rows: list[dict[str, Any]],
    doc_ord_map_table: str,
    eval_args: argparse.Namespace,
    model: AtomDeltaModel,
    query: QueryAtoms,
) -> list[str]:
    selected = selected_atoms(
        atom_rows=atom_rows,
        model=model,
        selected_count=args.selected_atom_count,
    )
    delta_query = generated_query_from_atoms(
        args=args,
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


def docs_for_bm25_reference(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, dict[str, Any]],
    doc_ord_map_table: str,
    eval_args: argparse.Namespace,
    pool: list[dict[str, Any]],
    query: QueryAtoms,
) -> list[str]:
    ordered = sorted(
        pool,
        key=lambda row: (row_rank(row, 'bm25_rank'), row_rank(row, 'fused_rank')),
    )
    selected = [
        (str(row['doc_id']), 1.0)
        for row in ordered[:args.selected_atom_count]
    ]
    rows = []
    for doc_id, _ in selected:
        atom_row = doc_atoms.get(doc_id)
        if not atom_row:
            continue
        for atom_id, impact in top_doc_pairs(
            atom_row,
            append_count=args.doc_atom_head,
        ):
            rows.append({
                'atom_id': int(atom_id),
                'impact': float(impact),
                'score': 1.0,
            })
    delta_query = generated_query_from_atoms(
        args=args,
        query=query,
        selected=rows[:args.selected_atom_count],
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
    atom_model: AtomDeltaModel,
    dataset: str,
    gate_model: Any,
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
        atom_rows = atom_candidate_rows(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            pool=pool,
            query=query,
        )
        features = atom_gate_features(
            args=args,
            atom_rows=atom_rows,
            feature_rows=feature_rows,
            model=atom_model,
            pool=pool,
            query=query,
        )
        score = gate_score(gate_model, features)
        apply_gate = score >= gate_model.threshold
        bm25_docs = docs_for_bm25_reference(
            conn,
            args=args,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            eval_args=eval_args,
            pool=pool,
            query=query,
        )
        atom_docs = docs_for_atom_delta(
            conn,
            args=args,
            atom_rows=atom_rows,
            doc_ord_map_table=doc_ord_map_table,
            eval_args=eval_args,
            model=atom_model,
            query=query,
        )
        source_docs = {
            'baseline': (baseline_docs, False, 0.0, None),
            'm674': (m674_docs, True, 1.0, args.preserve_top_k),
            'bm25_atom_reference_all': (
                bm25_docs,
                True,
                1.0,
                args.preserve_top_k,
            ),
            'atom_delta_all': (
                atom_docs,
                True,
                score,
                args.preserve_top_k,
            ),
            'atom_delta_gate': (
                atom_docs if apply_gate else baseline_docs,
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
    gated = holdout['sources'].get('atom_delta_gate')
    if not gated:
        return 'No gated atom-delta result was produced; do not continue.'
    gated_delta = gated['delta_vs_baseline']
    full_gated = full['sources']['atom_delta_gate']
    if gated['summary']['mean_top95_overlap'] < 0.97:
        return 'Reject M686: holdout top95 preservation is too weak.'
    if gated_delta['candidate_upper_bound'] < -1.0e-9:
        return 'Reject M686: holdout candidate upper bound drops.'
    if (
        gated_delta['recall_at_100'] <= 0.0
        or gated_delta['map_at_100'] <= 0.0
    ):
        return (
            'Do not promote M686. Atom-level delta prediction still fails to '
            'produce positive holdout Recall/MAP together.'
        )
    if full_gated['delta_vs_baseline']['recall_at_100'] <= 0.0:
        return (
            'M686 has holdout lift but no full-surface Recall lift. Keep the '
            'atom signal but do not promote.'
        )
    return (
        'M686 produces a non-oracle positive atom-level delta compiler. '
        'Promote to broader validation and compare against M674.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M686 Atom Delta Compiler',
        '',
        (
            'M686 changes the generated-posting target from selected-document '
            'atom copying to atom-level delta prediction. The teacher is '
            'reconstructed from M683 accepted oracle rows; inference uses only '
            'native proposal-pool atom votes.'
        ),
        '',
        '## Atom Teacher Stats',
        '',
        f"- Training rows: `{payload['atom_stats']['row_count']}`",
        f"- Positive rows: `{payload['atom_stats']['positive_rows']}`",
        f"- Positive share: `{payload['atom_stats']['positive_share']:.6f}`",
        f"- Train AUC: `{payload['atom_stats']['auc']:.6f}`",
        f"- Visible target atoms: "
        f"`{payload['atom_collect_stats'].get('visible_target_atoms', 0)}` / "
        f"`{payload['atom_collect_stats'].get('target_atoms', 0)}`",
        '',
        'Top atom weights:',
        '',
    ]
    for name, value in payload['atom_stats'].get('top_weights', []):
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
            'bm25_atom_reference_all',
            'atom_delta_all',
            'atom_delta_gate',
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
            'bm25_atom_reference_all',
            'atom_delta_all',
            'atom_delta_gate',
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
    events_by_dataset = grouped_teacher_events(
        args.teacher_events,
        datasets=datasets,
        splits={'train', 'holdout'},
    )
    oracle_rows = [
        row for row in iter_jsonl(args.m683_oracle_rows)
        if str(row['dataset']) in datasets
    ]
    with psycopg.connect(args.dsn) as conn:
        atom_rows, atom_collect_stats = collect_atom_rows(
            conn,
            args=args,
            events_by_dataset=events_by_dataset,
            oracle_rows=oracle_rows,
        )
        atom_model, atom_stats = train_atom_model(atom_rows)
        gate_train_rows, gate_holdout_rows, gate_collect_stats = collect_gate_rows(
            conn,
            args=args,
            atom_model=atom_model,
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
                atom_model=atom_model,
                dataset=dataset,
                gate_model=gate_model,
            )
            for dataset in parse_csv(args.datasets)
        ]
    surfaces = {
        'full': aggregate_dataset_rows(dataset_rows, surface_name='full'),
        'holdout': aggregate_dataset_rows(dataset_rows, surface_name='holdout'),
    }
    output_json = args.output_json or args.output_root / 'm686_summary.json'
    output_md = args.output_md or args.output_root / 'm686_report.md'
    payload = {
        'atom_collect_stats': atom_collect_stats,
        'atom_stats': atom_stats,
        'config': {
            'doc_atom_head': args.doc_atom_head,
            'expansion_scale': args.expansion_scale,
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'proposal_pool_size': args.proposal_pool_size,
            'selected_atom_count': args.selected_atom_count,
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
        'schema': 'm686_atom_delta_compiler_v1',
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
    gated = payload['surfaces']['holdout']['sources']['atom_delta_gate']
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
