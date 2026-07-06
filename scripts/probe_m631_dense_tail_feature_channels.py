#!/usr/bin/env python3
"""Probe M631 dense-tail support feature channels.

M631 is a first-stage audit line.  It looks for P1/posting features that can
separate dense-supported P1 tail documents from dense-missing P1 head
documents.  Dense labels are used only to build audit/probe targets.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m628_top100_promotion_ranker import dcg
from train_m628_top100_promotion_ranker import mean_metric
from train_m628_top100_promotion_ranker import numeric
from train_m628_top100_promotion_ranker import rank_value
from train_m628_top100_promotion_ranker import reciprocal_rank


DEFAULT_INPUT = Path(
    'runs/m630_p1p4_score_geometry_audit_smoke_v1/'
    'm630_p1p4_score_geometry_dataset.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m631_p1p5_dense_tail_probe_smoke_v1')

CORE_FEATURES = (
    'p1_score',
    'p1_zscore',
    'p1_score_qz',
    'p1_score_pct',
    'p1_rank_pct',
    'p1_rr',
    'p1_log_rank',
    'p1_tail_distance',
    'atom_signed_dot',
    'atom_weighted_overlap',
    'atom_shared_count',
    'atom_shared_doc_frac',
    'atom_shared_query_frac',
    'atom_positive_mass',
    'atom_negative_mass',
    'atom_conflict_rate',
    'signed_margin',
    'support_energy',
    'mass_balance_ratio',
    'conflict_penalty',
    'lexical_coverage',
    'lexical_jaccard',
    'lexical_overlap_count',
    'lexical_idf_overlap',
    'term_coverage',
    'query_length_tokens',
    'doc_length_tokens',
)

QUERY_LOCAL_FEATURES = (
    'atom_signed_dot_qz',
    'atom_signed_dot_minus_top100_mean',
    'signed_margin_qz',
    'signed_margin_minus_top100_mean',
    'support_energy_qz',
    'support_energy_minus_top100_mean',
    'atom_negative_mass_qz',
    'atom_conflict_rate_qz',
    'conflict_penalty_qz',
)

FEATURE_FAMILIES = {
    'p1_geometry': (
        'p1_score',
        'p1_zscore',
        'p1_score_qz',
        'p1_score_pct',
        'p1_rank_pct',
        'p1_rr',
        'p1_log_rank',
        'p1_tail_distance',
    ),
    'atom_overlap': (
        'atom_signed_dot',
        'atom_weighted_overlap',
        'atom_shared_count',
        'atom_shared_doc_frac',
        'atom_shared_query_frac',
    ),
    'signed_coordinate_margin': (
        'atom_positive_mass',
        'atom_negative_mass',
        'signed_margin',
        'support_energy',
        'mass_balance_ratio',
    ),
    'support_conflict_penalty': (
        'atom_negative_mass',
        'atom_conflict_rate',
        'conflict_penalty',
        'atom_negative_mass_qz',
        'atom_conflict_rate_qz',
        'conflict_penalty_qz',
    ),
    'query_local_atom_residual': (
        'atom_signed_dot_qz',
        'atom_signed_dot_minus_top100_mean',
        'signed_margin_qz',
        'signed_margin_minus_top100_mean',
        'support_energy_qz',
        'support_energy_minus_top100_mean',
    ),
    'lexical_coverage': (
        'lexical_coverage',
        'lexical_jaccard',
        'lexical_overlap_count',
        'lexical_idf_overlap',
        'term_coverage',
        'query_length_tokens',
        'doc_length_tokens',
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Probe M631 dense-tail displacement feature channels.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--audit-jsonl', type=Path)
    parser.add_argument('--audit-json', type=Path)
    parser.add_argument('--audit-md', type=Path)
    parser.add_argument('--probe-json', type=Path)
    parser.add_argument('--probe-md', type=Path)
    parser.add_argument('--native-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--surface', default='m631_p1p5_smoke')
    parser.add_argument('--max-tail-rank', type=int, default=1000)
    parser.add_argument('--preserve-top-k', type=int, default=20)
    parser.add_argument('--swap-budget', type=int, default=10)
    parser.add_argument('--max-iter', type=int, default=500)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    if args.max_tail_rank <= 100:
        raise ValueError('--max-tail-rank must be greater than 100')
    if args.preserve_top_k < 0 or args.preserve_top_k >= 100:
        raise ValueError('--preserve-top-k must be in [0, 99]')
    if args.swap_budget <= 0:
        raise ValueError('--swap-budget must be positive')
    if args.max_iter <= 0:
        raise ValueError('--max-iter must be positive')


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


def row_key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}\0{row['query_id']}"


def p1_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'p1_rank') or 1_000_000_000


def base_features(row: dict[str, Any]) -> dict[str, float]:
    rank = rank_value(row, 'p1_rank')
    positive = numeric(row, 'atom_positive_mass')
    negative = numeric(row, 'atom_negative_mass')
    support = positive + negative
    margin = positive - negative
    conflict = numeric(row, 'atom_conflict_rate')
    return {
        'conflict_penalty': conflict * support,
        'mass_balance_ratio': margin / support if support > 0.0 else 0.0,
        'p1_log_rank': math.log1p(float(rank or 1_000_000_000)),
        'p1_rr': reciprocal_rank(rank),
        'p1_tail_distance': max(0.0, float((rank or 0) - 100)),
        'signed_margin': margin,
        'support_energy': support,
    }


def qz(value: float, values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((item - mean) ** 2 for item in values) / len(values)
    std = math.sqrt(variance)
    return 0.0 if std <= 0.0 else (value - mean) / std


def enrich_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row_key(row)].append(dict(row))
    enriched = []
    for query_rows in grouped.values():
        for row in query_rows:
            row.update(base_features(row))
        feature_values = {
            key: [numeric(row, key) for row in query_rows]
            for key in (
                'atom_signed_dot',
                'signed_margin',
                'support_energy',
                'atom_negative_mass',
                'atom_conflict_rate',
                'conflict_penalty',
            )
        }
        top100 = [row for row in query_rows if p1_rank(row) <= 100]
        top100_means = {
            key: (
                sum(numeric(row, key) for row in top100) / len(top100)
                if top100 else 0.0
            )
            for key in (
                'atom_signed_dot',
                'signed_margin',
                'support_energy',
            )
        }
        for row in query_rows:
            for key, values in feature_values.items():
                row[f'{key}_qz'] = qz(numeric(row, key), values)
            for key, top_mean in top100_means.items():
                row[f'{key}_minus_top100_mean'] = numeric(row, key) - top_mean
            enriched.append(row)
    return enriched


def load_rows(path: Path) -> list[dict[str, Any]]:
    return enrich_rows([dict(row) for row in iter_jsonl(path)])


def contrast_category(row: dict[str, Any], *, max_tail_rank: int) -> str | None:
    rank = p1_rank(row)
    dense = row.get('dense_rank') is not None
    if dense and 100 < rank <= max_tail_rank:
        return 'dense_tail_positive'
    if not dense and rank <= 100:
        return 'displaced_head_negative'
    return None


def audit_rows(
    rows: list[dict[str, Any]],
    *,
    max_tail_rank: int,
) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        category = contrast_category(row, max_tail_rank=max_tail_rank)
        if category is None:
            continue
        out = {
            'category': category,
            'dataset': row['dataset'],
            'dense_rank': row.get('dense_rank'),
            'doc_id': row['doc_id'],
            'label': 1 if category == 'dense_tail_positive' else 0,
            'p1_rank': row.get('p1_rank'),
            'query_id': row['query_id'],
            'rel_score': row.get('rel_score'),
            'split': row['split'],
        }
        for key in sorted(set(CORE_FEATURES) | set(QUERY_LOCAL_FEATURES)):
            out[key] = numeric(row, key)
        result.append(out)
    return result


def summarize_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        'dense_tail_positive_count': sum(1 for row in rows if row['label'] == 1),
        'displaced_head_negative_count': sum(1 for row in rows if row['label'] == 0),
        'query_count': len({f"{row['dataset']}\0{row['query_id']}" for row in rows}),
        'row_count': len(rows),
    }
    by_dataset: dict[str, dict[str, int]] = defaultdict(lambda: {
        'dense_tail_positive_count': 0,
        'displaced_head_negative_count': 0,
        'query_count': 0,
        'row_count': 0,
    })
    query_sets: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        dataset = str(row['dataset'])
        by_dataset[dataset]['row_count'] += 1
        if row['label'] == 1:
            by_dataset[dataset]['dense_tail_positive_count'] += 1
        else:
            by_dataset[dataset]['displaced_head_negative_count'] += 1
        query_sets[dataset].add(str(row['query_id']))
    for dataset, query_ids in query_sets.items():
        by_dataset[dataset]['query_count'] = len(query_ids)
    return {
        'dataset_summary': dict(sorted(by_dataset.items())),
        'macro': summary,
    }


def vector(row: dict[str, Any], features: tuple[str, ...]) -> list[float]:
    return [numeric(row, key) for key in features]


def train_probe_model(
    rows: list[dict[str, Any]],
    *,
    features: tuple[str, ...],
    max_iter: int,
) -> tuple[LogisticRegression, StandardScaler]:
    train_rows = [row for row in rows if row['split'] == 'train']
    labels = np.asarray([int(row['label']) for row in train_rows], dtype=np.int64)
    if len(set(labels.tolist())) < 2:
        raise ValueError('train split must contain both labels')
    matrix = np.asarray([vector(row, features) for row in train_rows], dtype=np.float64)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    model = LogisticRegression(
        C=0.1,
        class_weight='balanced',
        max_iter=max_iter,
        solver='lbfgs',
    )
    model.fit(scaled, labels)
    return model, scaler


def score_rows(
    rows: list[dict[str, Any]],
    *,
    features: tuple[str, ...],
    model: LogisticRegression,
    scaler: StandardScaler,
) -> np.ndarray:
    if not rows:
        return np.asarray([], dtype=np.float64)
    matrix = np.asarray([vector(row, features) for row in rows], dtype=np.float64)
    scaled = scaler.transform(matrix)
    return model.decision_function(scaled)


def auc_for_rows(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
) -> float | None:
    labels = [int(row['label']) for row in rows]
    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def pairwise_order_agreement(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
) -> float | None:
    grouped: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for row, score in zip(rows, scores, strict=True):
        grouped[row_key(row)].append((row, float(score)))
    agreed = 0
    total = 0
    for items in grouped.values():
        positives = [score for row, score in items if int(row['label']) == 1]
        negatives = [score for row, score in items if int(row['label']) == 0]
        for pos_score in positives:
            for neg_score in negatives:
                total += 1
                if pos_score > neg_score:
                    agreed += 1
    return agreed / total if total else None


def dense_kl(query_rows: list[dict[str, Any]], scores: np.ndarray) -> float | None:
    targets = np.asarray(
        [numeric(row, 'dense_target_raw') for row in query_rows],
        dtype=np.float64,
    )
    target_mass = float(np.sum(targets))
    if target_mass <= 0.0 or scores.size != targets.size:
        return None
    target_dist = targets / target_mass
    shifted = scores.astype(np.float64) - float(np.max(scores))
    exp_values = np.exp(shifted)
    candidate = exp_values / float(np.sum(exp_values))
    used = target_dist > 0.0
    candidate = np.maximum(candidate, 1e-12)
    candidate = candidate / float(np.sum(candidate))
    return float(
        np.sum(target_dist[used] * np.log(target_dist[used] / candidate[used])),
    )


def ranked_with_conservative_swaps(
    query_rows: list[dict[str, Any]],
    scores: np.ndarray,
    *,
    preserve_top_k: int,
    swap_budget: int,
) -> list[dict[str, Any]]:
    by_id = {str(row['doc_id']): row for row in query_rows}
    score_by_id = {
        str(row['doc_id']): float(score)
        for row, score in zip(query_rows, scores, strict=True)
    }
    baseline = sorted(query_rows, key=lambda row: (p1_rank(row), str(row['doc_id'])))
    preserved = baseline[:preserve_top_k]
    swappable_head = baseline[preserve_top_k:100]
    tail = baseline[100:]
    removed = set()
    added = []
    head_by_weak = sorted(
        swappable_head,
        key=lambda row: (score_by_id[str(row['doc_id'])], -p1_rank(row)),
    )
    tail_by_strong = sorted(
        tail,
        key=lambda row: (-score_by_id[str(row['doc_id'])], p1_rank(row)),
    )
    for head_row, tail_row in zip(head_by_weak, tail_by_strong, strict=False):
        if len(added) >= swap_budget:
            break
        if score_by_id[str(tail_row['doc_id'])] <= score_by_id[str(head_row['doc_id'])]:
            continue
        removed.add(str(head_row['doc_id']))
        added.append(tail_row)
    top100 = [
        row for row in baseline[:100]
        if str(row['doc_id']) not in removed
    ] + added
    top100 = sorted(
        top100,
        key=lambda row: (-score_by_id[str(row['doc_id'])], p1_rank(row)),
    )
    used = {str(row['doc_id']) for row in top100}
    rest = [row for row in baseline if str(row['doc_id']) not in used]
    return [by_id[str(row['doc_id'])] for row in top100 + rest]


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
    return {
        'candidate_upper_bound': candidate_hits / qrel_count_total,
        'dense_overlap_at_100': (
            len(set(ranked_doc_ids[:100]) & dense_top100) / 100.0
        ),
        'map_at_100': precision_sum / qrel_count_total,
        'mrr_at_20': reciprocal,
        'ndcg_at_10': (
            dcg(top10_rels) / ideal_dcg_10 if ideal_dcg_10 > 0.0 else 0.0
        ),
        'recall_at_100': hits / qrel_count_total,
    }


def evaluate_swap_simulation(
    rows: list[dict[str, Any]],
    *,
    features: tuple[str, ...],
    model: LogisticRegression,
    preserve_top_k: int,
    scaler: StandardScaler,
    split: str,
    swap_budget: int,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split:
            grouped[row_key(row)].append(row)
    per_query = []
    dense_kls = []
    for key, query_rows in grouped.items():
        scores = score_rows(
            query_rows,
            features=features,
            model=model,
            scaler=scaler,
        )
        ranked = ranked_with_conservative_swaps(
            query_rows,
            scores,
            preserve_top_k=preserve_top_k,
            swap_budget=swap_budget,
        )
        ranked_ids = [str(row['doc_id']) for row in ranked]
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
        dense_top100 = {
            str(row['doc_id'])
            for row in query_rows
            if row.get('dense_rank') is not None
        }
        metrics = metrics_for_query(
            ranked_ids,
            candidate_doc_ids={str(row['doc_id']) for row in query_rows},
            dense_top100=dense_top100,
            ideal_dcg_10=ideal_dcg_10,
            qrel_count_total=qrel_count_total,
            qrels=qrels,
        )
        kl = dense_kl(query_rows, scores)
        if kl is not None:
            dense_kls.append(kl)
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
    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in metric_keys
    }
    macro['dense_kl'] = sum(dense_kls) / len(dense_kls) if dense_kls else 0.0
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_query:
        by_dataset[row['dataset']].append(row['metrics'])
    return {
        'dataset_macro': {
            dataset: {
                key: mean_metric(metrics, key)
                for key in metric_keys
            }
            for dataset, metrics in sorted(by_dataset.items())
        },
        'macro': macro,
        'query_count': len(per_query),
    }


def evaluate_baseline(rows: list[dict[str, Any]], *, split: str) -> dict[str, Any]:
    class ConstantModel:
        def decision_function(self, matrix: np.ndarray) -> np.ndarray:
            return np.zeros(matrix.shape[0], dtype=np.float64)

    # No swaps when swap_budget is zero, and scores are irrelevant.
    return evaluate_swap_simulation(
        rows,
        features=('p1_score',),
        model=ConstantModel(),  # type: ignore[arg-type]
        preserve_top_k=100,
        scaler=StandardScaler().fit(np.zeros((1, 1))),
        split=split,
        swap_budget=1,
    )


def deltas(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    return {
        key: candidate['macro'].get(key, 0.0) - baseline['macro'].get(key, 0.0)
        for key in (
            'ndcg_at_10',
            'map_at_100',
            'recall_at_100',
            'mrr_at_20',
            'dense_overlap_at_100',
            'dense_kl',
        )
    }


def probe_family(
    rows: list[dict[str, Any]],
    audit: list[dict[str, Any]],
    *,
    family: str,
    features: tuple[str, ...],
    max_iter: int,
    preserve_top_k: int,
    swap_budget: int,
) -> dict[str, Any]:
    model, scaler = train_probe_model(audit, features=features, max_iter=max_iter)
    train_rows = [row for row in audit if row['split'] == 'train']
    eval_rows = [row for row in audit if row['split'] == 'eval']
    train_scores = score_rows(
        train_rows,
        features=features,
        model=model,
        scaler=scaler,
    )
    eval_scores = score_rows(
        eval_rows,
        features=features,
        model=model,
        scaler=scaler,
    )
    baseline = evaluate_baseline(rows, split='eval')
    candidate = evaluate_swap_simulation(
        rows,
        features=features,
        model=model,
        preserve_top_k=preserve_top_k,
        scaler=scaler,
        split='eval',
        swap_budget=swap_budget,
    )
    return {
        'baseline': baseline,
        'candidate': candidate,
        'deltas': deltas(candidate, baseline),
        'eval_auc': auc_for_rows(eval_rows, eval_scores),
        'eval_pairwise_order_agreement': pairwise_order_agreement(
            eval_rows,
            eval_scores,
        ),
        'family': family,
        'features': list(features),
        'train_auc': auc_for_rows(train_rows, train_scores),
        'train_pairwise_order_agreement': pairwise_order_agreement(
            train_rows,
            train_scores,
        ),
    }


def gate_status(result: dict[str, Any]) -> str:
    delta = result['deltas']
    if delta['recall_at_100'] <= 0.0:
        return 'no_recall_signal'
    if delta['ndcg_at_10'] < -0.001:
        return 'ndcg_guard_failed'
    if delta['mrr_at_20'] < -0.001:
        return 'mrr_guard_failed'
    if delta['map_at_100'] < 0.0:
        return 'map_guard_failed'
    return 'smoke_probe_passed'


def select_best(results: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        results,
        key=lambda row: (
            1 if row['gate_status'] == 'smoke_probe_passed' else 0,
            row['deltas']['recall_at_100'],
            row['deltas']['map_at_100'],
            row['eval_auc'] or 0.0,
        ),
    )


def render_audit_md(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['summary']['macro']
    lines = [
        '# M631-A / Dense-Tail Displacement Audit',
        '',
        f"- Contrast rows: `{macro['row_count']}`",
        f"- Dense-tail positives: `{macro['dense_tail_positive_count']}`",
        f"- Displaced head negatives: `{macro['displaced_head_negative_count']}`",
        f"- Queries: `{macro['query_count']}`",
        '',
        '| Dataset | Queries | Dense-tail positives | Displaced head negatives | Rows |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['summary']['dataset_summary'].items():
        lines.append(
            f"| `{dataset}` | {row['query_count']} | "
            f"{row['dense_tail_positive_count']} | "
            f"{row['displaced_head_negative_count']} | "
            f"{row['row_count']} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def render_probe_md(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M631-B / Feature-Channel Separability Probes',
        '',
        f"- Decision: `{payload['decision']['status']}`",
        f"- Reason: {payload['decision']['reason']}",
        '',
        '| Family | Gate | Eval AUC | Pairwise | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dDense overlap | dKL |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['probe_results']:
        delta = row['deltas']
        lines.append(
            f"| `{row['family']}` | `{row['gate_status']}` | "
            f"{(row['eval_auc'] or 0.0):.6f} | "
            f"{(row['eval_pairwise_order_agreement'] or 0.0):.6f} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['dense_overlap_at_100']:+.6f} | "
            f"{delta['dense_kl']:+.6f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_eval_style(
    *,
    eval_root: Path,
    payload: dict[str, Any],
    source: str,
    source_key: str,
    surface: str,
) -> list[str]:
    written = []
    for dataset, summary in payload[source_key]['dataset_macro'].items():
        output = eval_root / surface / dataset / source / 'eval.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({
                'dataset': dataset,
                'schema': 'm631_eval_style_probe_summary_v1',
                'source': source,
                'summary': summary,
                'surface': surface,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        written.append(str(output))
    return written


def render_native_md(path: Path, payload: dict[str, Any]) -> None:
    best = payload['best_probe']
    lines = [
        '# M631 / Native Replay Decision',
        '',
        f"- Status: `{payload['decision']['status']}`",
        f"- Reason: {payload['decision']['reason']}",
        f"- Best probe: `{best['family']}`",
        f"- Eval-style root: `{payload['eval_root']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Dense overlap@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, block in (
        ('P1.3-a010', best['baseline']),
        (f"M631-probe-{best['family']}", best['candidate']),
    ):
        row = block['macro']
        lines.append(
            f"| `{source}` | {row['ndcg_at_10']:.6f} | "
            f"{row['map_at_100']:.6f} | "
            f"{row['recall_at_100']:.6f} | "
            f"{row['mrr_at_20']:.6f} | "
            f"{row['dense_overlap_at_100']:.6f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    audit_jsonl = args.audit_jsonl or output_root / 'm631_dense_tail_audit.jsonl'
    audit_json = args.audit_json or output_root / 'm631_dense_tail_audit.json'
    audit_md = args.audit_md or output_root / 'm631_dense_tail_audit.md'
    probe_json = args.probe_json or output_root / 'm631_feature_probe.json'
    probe_md = args.probe_md or output_root / 'm631_feature_probe.md'
    native_md = args.native_md or output_root / 'm631_native_replay_decision.md'
    eval_root = args.eval_root or output_root / 'eval_style'
    rows = load_rows(args.input_jsonl)
    contrast = audit_rows(rows, max_tail_rank=args.max_tail_rank)
    audit_payload = {
        'created_at_unix': time.time(),
        'input_jsonl': str(args.input_jsonl),
        'schema': 'm631_dense_tail_displacement_audit_v1',
        'summary': summarize_audit(contrast),
    }
    with audit_jsonl.open('w', encoding='utf-8') as handle:
        for row in contrast:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    audit_json.write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_audit_md(audit_md, audit_payload)
    probe_results = []
    for family, features in FEATURE_FAMILIES.items():
        result = probe_family(
            rows,
            contrast,
            family=family,
            features=features,
            max_iter=args.max_iter,
            preserve_top_k=args.preserve_top_k,
            swap_budget=args.swap_budget,
        )
        result['gate_status'] = gate_status(result)
        probe_results.append(result)
    best = select_best(probe_results)
    decision = {
        'best_family': best['family'],
        'reason': (
            'No feature family produced a positive Recall@100 delta within '
            'the smoke guard.'
            if best['gate_status'] != 'smoke_probe_passed'
            else 'At least one feature family produced a guarded Recall@100 signal.'
        ),
        'status': (
            'stop_no_recall_bearing_feature_channel'
            if best['gate_status'] != 'smoke_probe_passed'
            else 'feature_channel_probe_passed'
        ),
    }
    probe_payload = {
        'created_at_unix': time.time(),
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'input_jsonl': str(args.input_jsonl),
        'probe_results': probe_results,
        'schema': 'm631_feature_channel_probe_v1',
    }
    probe_json.write_text(
        json.dumps(probe_payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_probe_md(probe_md, probe_payload)
    eval_outputs = write_eval_style(
        eval_root=eval_root,
        payload=best,
        source='P1.3-a010',
        source_key='baseline',
        surface=args.surface,
    )
    eval_outputs.extend(write_eval_style(
        eval_root=eval_root,
        payload=best,
        source=f"M631-probe-{best['family']}",
        source_key='candidate',
        surface=args.surface,
    ))
    native_payload = {
        'best_probe': best,
        'decision': decision,
        'eval_root': str(eval_root),
        'eval_style_outputs': eval_outputs,
        'schema': 'm631_native_replay_decision_v1',
    }
    render_native_md(native_md, native_payload)
    return {
        'audit_json': str(audit_json),
        'decision': decision,
        'eval_style_count': len(eval_outputs),
        'probe_json': str(probe_json),
    }


def main() -> int:
    payload = run(parse_args())
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
