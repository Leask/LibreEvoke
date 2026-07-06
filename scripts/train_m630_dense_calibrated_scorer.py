#!/usr/bin/env python3
"""Train M630-B dense-calibrated native posting scorer.

M630-B keeps the P1.3/P1.4 first-stage candidate pool frozen and learns a
global score geometry from P1/posting-only features.  Dense ranks are labels
for listwise distillation; they are never inference features.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m628_top100_promotion_ranker import dcg
from train_m628_top100_promotion_ranker import mean_metric
from train_m628_top100_promotion_ranker import metric_delta
from train_m628_top100_promotion_ranker import numeric
from train_m628_top100_promotion_ranker import rank_value
from train_m628_top100_promotion_ranker import reciprocal_rank
from train_m628_top100_promotion_ranker import zscores


DEFAULT_INPUT = Path(
    'runs/m630_p1p4_score_geometry_audit_v1/'
    'm630_p1p4_score_geometry_dataset.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m630_p1p4_dense_calibrated_scorer_v1')

FEATURES = (
    'p1_score',
    'p1_zscore',
    'p1_rr',
    'p1_log_rank',
    'p1_inv_sqrt_rank',
    'p1_score_qz',
    'p1_score_pct',
    'p1_rank_pct',
    'rank_window_le_10',
    'rank_window_le_20',
    'rank_window_le_50',
    'rank_window_le_100',
    'rank_window_le_200',
    'rank_window_le_500',
    'rank_window_le_1000',
    'lexical_coverage',
    'lexical_jaccard',
    'lexical_overlap_count',
    'lexical_idf_overlap',
    'term_coverage',
    'query_length_tokens',
    'doc_length_tokens',
    'atom_shared_count',
    'atom_shared_doc_frac',
    'atom_shared_query_frac',
    'atom_positive_mass',
    'atom_negative_mass',
    'atom_conflict_rate',
    'atom_signed_dot',
    'atom_weighted_overlap',
    'has_query_text',
    'has_doc_text',
)


@dataclass
class M630LinearScorer:
    coef: np.ndarray
    features: tuple[str, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        transformed = (matrix - self.scaler_mean) / scale
        return transformed @ self.coef


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M630 dense-calibrated P1/posting scorer.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--learning-rate', type=float, default=0.03)
    parser.add_argument('--l2-weight', type=float, default=0.0001)
    parser.add_argument('--baseline-anchor-weight', type=float, default=0.0)
    parser.add_argument(
        '--loss-mode',
        choices=('listwise', 'dense_top100_pairwise'),
        default='listwise',
    )
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument('--max-pairs-per-query', type=int, default=2048)
    parser.add_argument('--max-rows-per-query', type=int, default=1000)
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--min-recall-delta', type=float, default=0.005)
    parser.add_argument('--min-map-delta', type=float, default=0.0)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    if args.epochs <= 0:
        raise ValueError('--epochs must be positive')
    if args.learning_rate <= 0.0:
        raise ValueError('--learning-rate must be positive')
    if args.l2_weight < 0.0:
        raise ValueError('--l2-weight must be non-negative')
    if args.baseline_anchor_weight < 0.0:
        raise ValueError('--baseline-anchor-weight must be non-negative')
    if args.max_rows_per_query <= 1:
        raise ValueError('--max-rows-per-query must be greater than one')
    if args.hard_negatives <= 0:
        raise ValueError('--hard-negatives must be positive')
    if args.max_iter <= 0:
        raise ValueError('--max-iter must be positive')
    if args.max_pairs_per_query <= 0:
        raise ValueError('--max-pairs-per-query must be positive')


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


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for row in iter_jsonl(path):
        if 'split' not in row:
            raise ValueError(f'{path}: missing split in row')
        rows.append(dict(row))
    return rows


def row_key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}\0{row['query_id']}"


def p1_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'p1_rank') or 1_000_000_000


def computed_feature_values(row: dict[str, Any]) -> dict[str, float]:
    rank = rank_value(row, 'p1_rank')
    rank_for_math = float(rank or 1_000_000_000)
    return {
        'p1_inv_sqrt_rank': 0.0 if rank is None else 1.0 / math.sqrt(rank),
        'p1_log_rank': math.log1p(rank_for_math),
        'p1_rr': reciprocal_rank(rank),
        'rank_window_le_10': 1.0 if rank is not None and rank <= 10 else 0.0,
        'rank_window_le_20': 1.0 if rank is not None and rank <= 20 else 0.0,
        'rank_window_le_50': 1.0 if rank is not None and rank <= 50 else 0.0,
        'rank_window_le_100': 1.0 if rank is not None and rank <= 100 else 0.0,
        'rank_window_le_200': 1.0 if rank is not None and rank <= 200 else 0.0,
        'rank_window_le_500': 1.0 if rank is not None and rank <= 500 else 0.0,
        'rank_window_le_1000': (
            1.0 if rank is not None and rank <= 1000 else 0.0
        ),
    }


def feature_vector(row: dict[str, Any]) -> list[float]:
    values = computed_feature_values(row)
    return [values.get(key, numeric(row, key)) for key in FEATURES]


def selected_query_indices(
    rows: list[dict[str, Any]],
    *,
    max_rows_per_query: int,
) -> list[list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if row['split'] == 'train' and row.get('candidate_present') is not False:
            grouped[row_key(row)].append(index)
    groups = []
    for indices in grouped.values():
        dense_indices = [
            index for index in indices
            if numeric(rows[index], 'dense_target_raw') > 0.0
        ]
        if not dense_indices:
            continue
        ordered = sorted(
            indices,
            key=lambda index: (
                0 if index in dense_indices else 1,
                p1_rank(rows[index]),
                str(rows[index]['doc_id']),
            ),
        )
        groups.append(ordered[:max_rows_per_query])
    return groups


def train_dense_calibrated_scorer(
    rows: list[dict[str, Any]],
    *,
    epochs: int,
    baseline_anchor_weight: float,
    l2_weight: float,
    learning_rate: float,
    max_rows_per_query: int,
) -> tuple[M630LinearScorer, dict[str, Any]]:
    train_rows = [
        row for row in rows
        if row['split'] == 'train' and row.get('candidate_present') is not False
    ]
    if not train_rows:
        raise ValueError('no train rows')
    train_matrix = np.asarray(
        [feature_vector(row) for row in train_rows],
        dtype=np.float64,
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_matrix).astype(np.float32)
    groups = selected_query_indices(
        train_rows,
        max_rows_per_query=max_rows_per_query,
    )
    if not groups:
        raise ValueError('no dense-target train groups generated')
    labels = np.asarray(
        [numeric(row, 'dense_target_raw') for row in train_rows],
        dtype=np.float32,
    )
    baseline_labels = np.asarray(
        [numeric(row, 'p1_zscore') for row in train_rows],
        dtype=np.float32,
    )
    docs = torch.from_numpy(scaled)
    label_tensor = torch.from_numpy(labels)
    baseline_tensor = torch.from_numpy(baseline_labels)
    weights = torch.zeros(len(FEATURES), dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=learning_rate)
    group_tensors = [torch.tensor(group, dtype=torch.long) for group in groups]
    loss_history = []
    for _epoch in range(epochs):
        total_loss = 0.0
        for idx in group_tensors:
            targets = label_tensor[idx]
            target_mass = torch.sum(targets)
            if float(target_mass) <= 0.0:
                continue
            target_dist = targets / target_mass
            scores = docs[idx] @ weights
            loss = -torch.sum(target_dist * torch.log_softmax(scores, dim=0))
            if baseline_anchor_weight > 0.0:
                baseline_dist = torch.softmax(baseline_tensor[idx], dim=0)
                loss = loss + baseline_anchor_weight * -torch.sum(
                    baseline_dist * torch.log_softmax(scores, dim=0),
                )
            if l2_weight > 0.0:
                loss = loss + l2_weight * torch.sum(weights * weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        loss_history.append(total_loss / len(group_tensors))
    stats = {
        'dense_positive_train_rows': int(np.count_nonzero(labels > 0.0)),
        'epoch_count': epochs,
        'baseline_anchor_weight': baseline_anchor_weight,
        'feature_count': len(FEATURES),
        'final_loss': loss_history[-1],
        'listwise_group_count': len(groups),
        'loss_history': loss_history,
        'max_rows_per_query': max_rows_per_query,
        'train_query_count': len(groups),
        'train_rows': len(train_rows),
    }
    return M630LinearScorer(
        coef=weights.detach().numpy().astype(np.float64),
        features=FEATURES,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), stats


def train_dense_top100_pairwise_scorer(
    rows: list[dict[str, Any]],
    *,
    hard_negatives: int,
    max_pairs_per_query: int,
    max_iter: int,
) -> tuple[M630LinearScorer, dict[str, Any]]:
    train_rows = [
        row for row in rows
        if row['split'] == 'train' and row.get('candidate_present') is not False
    ]
    if not train_rows:
        raise ValueError('no train rows')
    train_matrix = np.asarray(
        [feature_vector(row) for row in train_rows],
        dtype=np.float64,
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_matrix)
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(train_rows):
        grouped[row_key(row)].append(index)
    pair_rows = []
    pair_labels = []
    pair_weights = []
    dense_positive_count = 0
    query_pair_count = 0
    for indices in grouped.values():
        positives = [
            index for index in indices
            if numeric(train_rows[index], 'dense_target_raw') > 0.0
        ]
        negatives = [
            index for index in indices
            if numeric(train_rows[index], 'dense_target_raw') <= 0.0
        ]
        if not positives or not negatives:
            continue
        negatives = sorted(
            negatives,
            key=lambda index: (
                p1_rank(train_rows[index]),
                str(train_rows[index]['doc_id']),
            ),
        )
        query_pairs = 0
        for positive_index in sorted(
            positives,
            key=lambda index: (
                rank_value(train_rows[index], 'dense_rank') or 10**9,
                p1_rank(train_rows[index]),
            ),
        ):
            dense_positive_count += 1
            positive_row = train_rows[positive_index]
            hard_rank = max(p1_rank(positive_row), 100)
            hard_pool = [
                index for index in negatives
                if p1_rank(train_rows[index]) <= hard_rank
            ] or negatives
            dense_weight = 1.0 + 3.0 * numeric(
                positive_row,
                'dense_target_raw',
            )
            for negative_index in hard_pool[:hard_negatives]:
                if query_pairs >= max_pairs_per_query:
                    break
                diff = scaled[positive_index] - scaled[negative_index]
                pair_rows.append(diff)
                pair_labels.append(1)
                pair_weights.append(dense_weight)
                pair_rows.append(-diff)
                pair_labels.append(0)
                pair_weights.append(1.0)
                query_pairs += 1
                query_pair_count += 1
            if query_pairs >= max_pairs_per_query:
                break
    if not pair_rows:
        raise ValueError('no dense top100 pairwise rows generated')
    classifier = LogisticRegression(
        C=0.1,
        fit_intercept=False,
        max_iter=max_iter,
        solver='lbfgs',
    )
    classifier.fit(
        np.asarray(pair_rows, dtype=np.float64),
        np.asarray(pair_labels, dtype=np.int64),
        sample_weight=np.asarray(pair_weights, dtype=np.float64),
    )
    stats = {
        'dense_positive_train_rows': dense_positive_count,
        'feature_count': len(FEATURES),
        'final_loss': 0.0,
        'listwise_group_count': 0,
        'loss_history': [],
        'max_iter': max_iter,
        'pair_count': query_pair_count,
        'pair_rows': len(pair_rows),
        'train_query_count': len(grouped),
        'train_rows': len(train_rows),
    }
    return M630LinearScorer(
        coef=np.asarray(classifier.coef_[0], dtype=np.float64),
        features=FEATURES,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), stats


def softmax(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    shifted = values - float(np.max(values))
    exp_values = np.exp(shifted)
    denom = float(np.sum(exp_values))
    if denom <= 0.0:
        return np.zeros_like(values, dtype=np.float64)
    return exp_values / denom


def dense_kl(rows: list[dict[str, Any]], scores: np.ndarray) -> float | None:
    targets = np.asarray(
        [numeric(row, 'dense_target_raw') for row in rows],
        dtype=np.float64,
    )
    target_mass = float(np.sum(targets))
    if target_mass <= 0.0 or scores.size != targets.size:
        return None
    target_dist = targets / target_mass
    candidate = softmax(scores.astype(np.float64))
    used = target_dist > 0.0
    return float(
        np.sum(target_dist[used] * np.log(target_dist[used] / candidate[used])),
    )


def model_scores(
    rows: list[dict[str, Any]],
    *,
    model: M630LinearScorer,
) -> np.ndarray:
    if not rows:
        return np.asarray([], dtype=np.float64)
    matrix = np.asarray([feature_vector(row) for row in rows], dtype=np.float64)
    return model.decision_function(matrix)


def ranked_rows(
    rows: list[dict[str, Any]],
    *,
    model: M630LinearScorer | None,
) -> list[dict[str, Any]]:
    baseline = sorted(rows, key=lambda row: (p1_rank(row), str(row['doc_id'])))
    if model is None:
        return baseline
    scores = model_scores(rows, model=model)
    return [
        row for _score, row in sorted(
            zip(scores, rows, strict=True),
            key=lambda item: (
                -float(item[0]),
                p1_rank(item[1]),
                str(item[1]['doc_id']),
            ),
        )
    ]


def metrics_for_query(
    ranked_doc_ids: list[str],
    *,
    candidate_doc_ids: set[str],
    dense_top100: set[str],
    ideal_dcg_10: float,
    qrel_count_total: int,
    qrels: dict[str, float],
) -> dict[str, float]:
    if qrel_count_total <= 0:
        return {
            'candidate_upper_bound': 0.0,
            'dense_overlap_at_100': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.0,
        }
    top10_rels = [qrels.get(doc_id, 0.0) for doc_id in ranked_doc_ids[:10]]
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:100], start=1):
        if doc_id in qrels:
            hits += 1
            precision_sum += hits / rank
    reciprocal = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:20], start=1):
        if doc_id in qrels:
            reciprocal = 1.0 / rank
            break
    candidate_hits = sum(1 for doc_id in candidate_doc_ids if doc_id in qrels)
    top100 = ranked_doc_ids[:100]
    return {
        'candidate_upper_bound': candidate_hits / qrel_count_total,
        'dense_overlap_at_100': (
            len(set(top100) & dense_top100) / 100.0 if top100 else 0.0
        ),
        'map_at_100': precision_sum / qrel_count_total,
        'mrr_at_20': reciprocal,
        'ndcg_at_10': (
            dcg(top10_rels) / ideal_dcg_10 if ideal_dcg_10 > 0.0 else 0.0
        ),
        'recall_at_100': hits / qrel_count_total,
    }


def evaluate_rows(
    rows: list[dict[str, Any]],
    *,
    model: M630LinearScorer | None,
    split: str,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split and row.get('candidate_present') is not False:
            grouped[row_key(row)].append(row)
    per_query = []
    dense_kls = []
    for key, query_rows in grouped.items():
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 1.0)
            for row in query_rows
            if int(row.get('label') or 0) > 0
        }
        qrel_count_total = int(
            max(
                [numeric(row, 'qrel_count_total') for row in query_rows]
                + [float(len(qrels))],
            ),
        )
        ideal_dcg_10 = max(
            [numeric(row, 'qrel_ideal_dcg_10') for row in query_rows]
            + [dcg(sorted(qrels.values(), reverse=True)[:10])],
        )
        ranked = ranked_rows(query_rows, model=model)
        ranked_ids = [str(row['doc_id']) for row in ranked]
        dense_top100 = {
            str(row['doc_id'])
            for row in query_rows
            if row.get('dense_rank') is not None
        }
        scores = (
            model_scores(query_rows, model=model)
            if model is not None
            else zscores(
                np.asarray(
                    [numeric(row, 'p1_zscore') for row in query_rows],
                    dtype=np.float64,
                ),
            )
        )
        kl = dense_kl(query_rows, scores)
        if kl is not None:
            dense_kls.append(kl)
        metrics = metrics_for_query(
            ranked_ids,
            candidate_doc_ids={str(row['doc_id']) for row in query_rows},
            dense_top100=dense_top100,
            ideal_dcg_10=ideal_dcg_10,
            qrel_count_total=qrel_count_total,
            qrels=qrels,
        )
        dataset, query_id = key.split('\0', 1)
        per_query.append({
            'dataset': dataset,
            'metrics': metrics,
            'query_id': query_id,
        })
    metric_keys = (
        'candidate_upper_bound',
        'dense_overlap_at_100',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    )
    macro = {key: mean_metric([row['metrics'] for row in per_query], key)
             for key in metric_keys}
    macro['dense_kl'] = float(sum(dense_kls) / len(dense_kls)) if dense_kls else 0.0
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_query:
        by_dataset[row['dataset']].append(row['metrics'])
    dataset_macro = {
        dataset: {
            key: mean_metric(metrics, key)
            for key in metric_keys
        }
        for dataset, metrics in sorted(by_dataset.items())
    }
    return {
        'dataset_macro': dataset_macro,
        'macro': macro,
        'query_count': len(per_query),
    }


def gate_status(
    *,
    args: argparse.Namespace,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> str:
    deltas = {
        key: metric_delta(candidate, baseline, key)
        for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20')
    }
    if deltas['ndcg_at_10'] < -args.ndcg_regression_tolerance:
        return 'guarded_not_promoted'
    if deltas['mrr_at_20'] < -args.mrr_regression_tolerance:
        return 'guarded_not_promoted'
    if deltas['map_at_100'] < args.min_map_delta:
        return 'guarded_not_promoted'
    if deltas['recall_at_100'] < args.min_recall_delta:
        return 'guarded_not_promoted'
    return 'dense_calibration_gate_passed'


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    model: M630LinearScorer,
) -> None:
    payload = {
        'coef': model.coef.tolist(),
        'epochs': args.epochs,
        'baseline_anchor_weight': args.baseline_anchor_weight,
        'features': list(model.features),
        'hard_negatives': args.hard_negatives,
        'intercept': 0.0,
        'l2_weight': args.l2_weight,
        'learning_rate': args.learning_rate,
        'loss_mode': args.loss_mode,
        'max_iter': args.max_iter,
        'max_pairs_per_query': args.max_pairs_per_query,
        'max_rows_per_query': args.max_rows_per_query,
        'model_type': 'm630_dense_calibrated_posting_linear',
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    candidate = payload['candidate']['macro']
    deltas = payload['deltas']
    lines = [
        '# M630-B / P1.4 Dense-Calibrated Posting Scorer',
        '',
        f"- Status: `{payload['gate_status']}`",
        f"- Train rows: `{payload['training_stats']['train_rows']}`",
        f"- Eval queries: `{payload['baseline']['query_count']}`",
        f"- Final train loss: `{payload['training_stats']['final_loss']:.6f}`",
        '',
        '## Eval Macro',
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | '
        'Cand UB | Dense overlap@100 | Dense KL |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| `P1 baseline` | {baseline['ndcg_at_10']:.6f} | "
            f"{baseline['map_at_100']:.6f} | "
            f"{baseline['recall_at_100']:.6f} | "
            f"{baseline['mrr_at_20']:.6f} | "
            f"{baseline['candidate_upper_bound']:.6f} | "
            f"{baseline['dense_overlap_at_100']:.6f} | "
            f"{baseline['dense_kl']:.6f} |"
        ),
        (
            f"| `P1.4-M630B` | {candidate['ndcg_at_10']:.6f} | "
            f"{candidate['map_at_100']:.6f} | "
            f"{candidate['recall_at_100']:.6f} | "
            f"{candidate['mrr_at_20']:.6f} | "
            f"{candidate['candidate_upper_bound']:.6f} | "
            f"{candidate['dense_overlap_at_100']:.6f} | "
            f"{candidate['dense_kl']:.6f} |"
        ),
        '',
        '## Deltas',
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
    ]
    for key in (
        'ndcg_at_10',
        'map_at_100',
        'recall_at_100',
        'mrr_at_20',
        'dense_overlap_at_100',
        'dense_kl',
    ):
        lines.append(f"| `{key}` | {deltas[key]:+.6f} |")
    lines.extend([
        '',
        '## Per-Dataset Matrix',
        '',
        '| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | '
        'Dense overlap@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset in sorted(payload['baseline']['dataset_macro']):
        for source, block in (
            ('P1 baseline', payload['baseline']['dataset_macro'][dataset]),
            ('P1.4-M630B', payload['candidate']['dataset_macro'][dataset]),
        ):
            lines.append(
                f"| `{dataset}` | `{source}` | "
                f"{block['ndcg_at_10']:.6f} | "
                f"{block['map_at_100']:.6f} | "
                f"{block['recall_at_100']:.6f} | "
                f"{block['mrr_at_20']:.6f} | "
                f"{block['dense_overlap_at_100']:.6f} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm630_p1p4_dense_calibrated_replay.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm630_p1p4_dense_calibrated_replay.md'
    )
    model_json = (
        args.model_json
        or output_root / 'm630_p1p4_dense_calibrated_model.json'
    )
    rows = load_rows(args.input_jsonl)
    if args.loss_mode == 'listwise':
        model, training_stats = train_dense_calibrated_scorer(
            rows,
            epochs=args.epochs,
            baseline_anchor_weight=args.baseline_anchor_weight,
            l2_weight=args.l2_weight,
            learning_rate=args.learning_rate,
            max_rows_per_query=args.max_rows_per_query,
        )
    else:
        model, training_stats = train_dense_top100_pairwise_scorer(
            rows,
            hard_negatives=args.hard_negatives,
            max_iter=args.max_iter,
            max_pairs_per_query=args.max_pairs_per_query,
        )
    baseline = evaluate_rows(rows, model=None, split='eval')
    candidate = evaluate_rows(rows, model=model, split='eval')
    deltas = {
        key: metric_delta(candidate, baseline, key)
        for key in (
            'ndcg_at_10',
            'map_at_100',
            'recall_at_100',
            'mrr_at_20',
        )
    }
    deltas['dense_overlap_at_100'] = (
        candidate['macro']['dense_overlap_at_100']
        - baseline['macro']['dense_overlap_at_100']
    )
    deltas['dense_kl'] = (
        candidate['macro']['dense_kl'] - baseline['macro']['dense_kl']
    )
    payload = {
        'baseline': baseline,
        'candidate': candidate,
        'created_at_unix': time.time(),
        'deltas': deltas,
        'elapsed_seconds': time.monotonic() - started,
        'features': list(FEATURES),
        'gate_status': gate_status(
            args=args,
            baseline=baseline,
            candidate=candidate,
        ),
        'input_jsonl': str(args.input_jsonl),
        'loss_mode': args.loss_mode,
        'model_json': str(model_json),
        'schema': 'm630_dense_calibrated_scorer_train_v1',
        'training_stats': training_stats,
    }
    write_model_json(model_json, args=args, model=model)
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
        'deltas': payload['deltas'],
        'gate_status': payload['gate_status'],
        'model_json': payload['model_json'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
