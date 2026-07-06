#!/usr/bin/env python3
"""Train the M617 guarded scorer over the M616 recovery dataset.

M617 is not a rerun of M605.  It consumes the M616 dataset, uses no dataset
identity feature, and optimizes query-local positive-vs-blocker pairs.  The
first output is a split-level recovery report.  Native DB/plugin replay is only
justified if this split gate improves recoverable Recall@100/MAP@100 without a
material NDCG@10 or MRR@20 regression.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


DEFAULT_INPUT = Path(
    'runs/m616_p1p3_scorer_recovery_dataset_v1/'
    'm616_p1p3_scorer_recovery_dataset.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m617_p1p3_recovery_ranker_v1')

FEATURES = (
    'fused_score',
    'fused_zscore',
    'p1_score',
    'p1_zscore',
    'bm25_score',
    'bm25_zscore',
    'p1_rr',
    'bm25_rr',
    'fused_rr',
    'source_count',
    'p1_minus_bm25_zscore',
    'fused_minus_p1_zscore',
    'fused_minus_bm25_zscore',
    'p1_minus_bm25_score',
    'has_p1',
    'has_bm25',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M617 recovery ranker from M616 JSONL.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--regularization-c', type=float, default=0.1)
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--max-pairs-per-query', type=int, default=512)
    parser.add_argument('--recovery-weight', type=float, default=4.0)
    parser.add_argument('--dense-miss-recovery-weight', type=float, default=8.0)
    parser.add_argument('--model-blend-alpha', type=float, default=0.35)
    parser.add_argument('--preserve-top-k', type=int, default=0)
    parser.add_argument(
        '--rerank-max-rank',
        type=int,
        default=0,
        help='Only rerank rows whose baseline fused rank is <= this value.',
    )
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    if args.regularization_c <= 0.0:
        raise ValueError('--regularization-c must be positive')
    if args.max_iter <= 0:
        raise ValueError('--max-iter must be positive')
    if args.hard_negatives <= 0:
        raise ValueError('--hard-negatives must be positive')
    if args.max_pairs_per_query <= 0:
        raise ValueError('--max-pairs-per-query must be positive')
    if args.recovery_weight <= 0.0:
        raise ValueError('--recovery-weight must be positive')
    if args.dense_miss_recovery_weight <= 0.0:
        raise ValueError('--dense-miss-recovery-weight must be positive')
    if not 0.0 <= args.model_blend_alpha <= 1.0:
        raise ValueError('--model-blend-alpha must be in [0, 1]')
    if args.preserve_top_k < 0:
        raise ValueError('--preserve-top-k must be non-negative')
    if args.rerank_max_rank < 0:
        raise ValueError('--rerank-max-rank must be non-negative')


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


def numeric(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    return float(value) if isinstance(value, int | float) else 0.0


def rank_value(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        rank = int(value)
    except (TypeError, ValueError):
        return None
    return rank if rank > 0 else None


def reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / float(rank)


def row_key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}\0{row['query_id']}"


def feature_vector(row: dict[str, Any]) -> list[float]:
    p1_rank = rank_value(row, 'p1_rank')
    bm25_rank = rank_value(row, 'bm25_rank')
    fused_rank = rank_value(row, 'fused_rank')
    p1_score = numeric(row, 'p1_score')
    bm25_score = numeric(row, 'bm25_score')
    fused_z = numeric(row, 'fused_zscore')
    p1_z = numeric(row, 'p1_zscore')
    bm25_z = numeric(row, 'bm25_zscore')
    return [
        numeric(row, 'fused_score'),
        fused_z,
        p1_score,
        p1_z,
        bm25_score,
        bm25_z,
        reciprocal_rank(p1_rank),
        reciprocal_rank(bm25_rank),
        reciprocal_rank(fused_rank),
        numeric(row, 'source_count'),
        p1_z - bm25_z,
        fused_z - p1_z,
        fused_z - bm25_z,
        p1_score - bm25_score,
        1.0 if p1_rank is not None else 0.0,
        1.0 if bm25_rank is not None else 0.0,
    ]


def fused_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'fused_rank') or 1_000_000_000


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for row in iter_jsonl(path):
        row = dict(row)
        if 'split' not in row:
            raise ValueError(f'{path}: missing split in row')
        rows.append(row)
    return rows


@dataclass
class PairwiseRecoveryModel:
    coef: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        transformed = (matrix - self.scaler_mean) / scale
        return transformed @ self.coef


def positive_pair_weight(
    row: dict[str, Any],
    *,
    recovery_weight: float,
    dense_miss_recovery_weight: float,
) -> float:
    if row.get('dense_miss_recovery_target') is True:
        return dense_miss_recovery_weight
    if row.get('recovery_target') is True:
        return recovery_weight
    return 1.0


def train_pairwise_recovery_model(
    rows: list[dict[str, Any]],
    *,
    hard_negatives: int,
    max_iter: int,
    max_pairs_per_query: int,
    recovery_weight: float,
    dense_miss_recovery_weight: float,
    regularization_c: float,
) -> tuple[PairwiseRecoveryModel, dict[str, Any]]:
    train_rows = [row for row in rows if row['split'] == 'train']
    if not train_rows:
        raise ValueError('no train rows')

    doc_matrix = np.asarray(
        [feature_vector(row) for row in train_rows],
        dtype=np.float64,
    )
    scaler = StandardScaler()
    scaled_docs = scaler.fit_transform(doc_matrix)

    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(train_rows):
        grouped[row_key(row)].append(index)

    pair_rows = []
    pair_labels = []
    pair_weights = []
    positive_count = 0
    recovery_positive_count = 0
    query_pair_count = 0
    for indices in grouped.values():
        positives = [
            index
            for index in indices
            if int(train_rows[index].get('label') or 0) > 0
        ]
        negatives = [
            index
            for index in indices
            if int(train_rows[index].get('label') or 0) <= 0
        ]
        negatives = sorted(
            negatives,
            key=lambda index: (
                fused_rank(train_rows[index]),
                str(train_rows[index]['doc_id']),
            ),
        )
        query_pairs = 0
        for positive_index in positives:
            positive_count += 1
            positive_row = train_rows[positive_index]
            if positive_row.get('recovery_target') is True:
                recovery_positive_count += 1
            positive_rank = fused_rank(positive_row)
            hard_pool = [
                index
                for index in negatives
                if fused_rank(train_rows[index]) <= max(positive_rank, 100)
            ]
            if not hard_pool:
                hard_pool = negatives
            weight = positive_pair_weight(
                positive_row,
                recovery_weight=recovery_weight,
                dense_miss_recovery_weight=dense_miss_recovery_weight,
            )
            for negative_index in hard_pool[:hard_negatives]:
                if query_pairs >= max_pairs_per_query:
                    break
                diff = scaled_docs[positive_index] - scaled_docs[negative_index]
                pair_rows.append(diff)
                pair_labels.append(1)
                pair_weights.append(weight)
                pair_rows.append(-diff)
                pair_labels.append(0)
                pair_weights.append(1.0)
                query_pairs += 1
                query_pair_count += 1
            if query_pairs >= max_pairs_per_query:
                break

    if not pair_rows:
        raise ValueError('no pairwise rows generated')

    classifier = LogisticRegression(
        C=regularization_c,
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
        'pair_count': query_pair_count,
        'pair_rows': len(pair_rows),
        'positive_count': positive_count,
        'recovery_positive_count': recovery_positive_count,
        'train_query_count': len(grouped),
        'train_rows': len(train_rows),
    }
    return PairwiseRecoveryModel(
        coef=np.asarray(classifier.coef_[0], dtype=np.float64),
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), stats


def dcg(rels: list[float]) -> float:
    return sum(
        (2.0 ** rel - 1.0) / np.log2(rank + 1.0)
        for rank, rel in enumerate(rels, start=1)
    )


def metrics_for_query(
    ranked_doc_ids: list[str],
    qrels: dict[str, float],
    candidate_doc_ids: set[str],
) -> dict[str, float]:
    if not qrels:
        return {
            'candidate_upper_bound': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.0,
        }
    rel_count = len(qrels)
    top10_rels = [qrels.get(doc_id, 0.0) for doc_id in ranked_doc_ids[:10]]
    ideal_rels = sorted(qrels.values(), reverse=True)[:10]
    ideal = dcg(ideal_rels)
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
        'candidate_upper_bound': candidate_hits / rel_count,
        'map_at_100': precision_sum / rel_count,
        'mrr_at_20': reciprocal,
        'ndcg_at_10': dcg(top10_rels) / ideal if ideal > 0.0 else 0.0,
        'recall_at_100': hits / rel_count,
    }


def mean_metric(rows: list[dict[str, float]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def zscores(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    std = float(np.std(values))
    if std <= 0.0:
        return np.zeros_like(values, dtype=np.float64)
    return (values - float(np.mean(values))) / std


def baseline_scores(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [-float(fused_rank(row)) for row in rows],
        dtype=np.float64,
    )


def model_scores(
    rows: list[dict[str, Any]],
    *,
    model: PairwiseRecoveryModel,
    model_blend_alpha: float,
) -> np.ndarray:
    if model_blend_alpha <= 0.0:
        return baseline_scores(rows)
    matrix = np.asarray([feature_vector(row) for row in rows], dtype=np.float64)
    raw_model = model.decision_function(matrix)
    if model_blend_alpha >= 1.0:
        return raw_model
    return (
        model_blend_alpha * zscores(raw_model)
        + (1.0 - model_blend_alpha) * zscores(baseline_scores(rows))
    )


def ranked_rows(
    rows: list[dict[str, Any]],
    *,
    model: PairwiseRecoveryModel | None,
    model_blend_alpha: float,
    preserve_top_k: int,
    rerank_max_rank: int,
) -> list[dict[str, Any]]:
    baseline = sorted(
        rows,
        key=lambda row: (fused_rank(row), str(row['doc_id'])),
    )
    if model is None or preserve_top_k >= len(baseline):
        return baseline
    preserved = baseline[:preserve_top_k]
    preserved_ids = {str(row['doc_id']) for row in preserved}
    if rerank_max_rank > 0:
        eligible_ids = {
            str(row['doc_id'])
            for row in baseline
            if fused_rank(row) <= rerank_max_rank
        }
    else:
        eligible_ids = {str(row['doc_id']) for row in baseline}
    rerankable = [
        row
        for row in rows
        if (
            str(row['doc_id']) not in preserved_ids
            and str(row['doc_id']) in eligible_ids
        )
    ]
    tail = [
        row
        for row in baseline
        if (
            str(row['doc_id']) not in preserved_ids
            and str(row['doc_id']) not in eligible_ids
        )
    ]
    scores = model_scores(
        rerankable,
        model=model,
        model_blend_alpha=model_blend_alpha,
    )
    reranked = [
        row
        for _score, row in sorted(
            zip(scores, rerankable, strict=True),
            key=lambda item: (
                -float(item[0]),
                fused_rank(item[1]),
                str(item[1]['doc_id']),
            ),
        )
    ]
    return preserved + reranked + tail


def evaluate_rows(
    rows: list[dict[str, Any]],
    *,
    model: PairwiseRecoveryModel | None,
    model_blend_alpha: float,
    preserve_top_k: int,
    split: str,
    rerank_max_rank: int = 0,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split:
            grouped[row_key(row)].append(row)

    per_query = []
    for key, query_rows in grouped.items():
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 1.0)
            for row in query_rows
            if int(row.get('label') or 0) > 0
        }
        candidate_doc_ids = {str(row['doc_id']) for row in query_rows}
        ranked = ranked_rows(
            query_rows,
            model=model,
            model_blend_alpha=model_blend_alpha,
            preserve_top_k=preserve_top_k,
            rerank_max_rank=rerank_max_rank,
        )
        metrics = metrics_for_query(
            [str(row['doc_id']) for row in ranked],
            qrels,
            candidate_doc_ids,
        )
        dataset, query_id = key.split('\0', 1)
        per_query.append({
            'dataset': dataset,
            'metrics': metrics,
            'query_id': query_id,
        })
    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in (
            'candidate_upper_bound',
            'map_at_100',
            'mrr_at_20',
            'ndcg_at_10',
            'recall_at_100',
        )
    }
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_query:
        by_dataset[row['dataset']].append(row['metrics'])
    return {
        'dataset_macro': {
            dataset: {
                key: mean_metric(metrics, key)
                for key in macro
            }
            for dataset, metrics in sorted(by_dataset.items())
        },
        'macro': macro,
        'query_count': len(per_query),
    }


def metric_delta(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    key: str,
) -> float:
    return float(candidate['macro'][key]) - float(baseline['macro'][key])


def gate_status(
    *,
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    ndcg_tolerance: float,
    mrr_tolerance: float,
) -> str:
    recall_delta = metric_delta(candidate, baseline, 'recall_at_100')
    map_delta = metric_delta(candidate, baseline, 'map_at_100')
    ndcg_delta = metric_delta(candidate, baseline, 'ndcg_at_10')
    mrr_delta = metric_delta(candidate, baseline, 'mrr_at_20')
    if recall_delta <= 0.0 or map_delta <= 0.0:
        return 'rejected_no_recall_map_gain'
    if ndcg_delta < -ndcg_tolerance:
        return 'rejected_ndcg_regression'
    if mrr_delta < -mrr_tolerance:
        return 'rejected_mrr_regression'
    return 'split_gate_passed'


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    model: PairwiseRecoveryModel,
) -> None:
    payload = {
        'coef': [model.coef.tolist()],
        'dense_miss_recovery_weight': args.dense_miss_recovery_weight,
        'features': list(FEATURES),
        'intercept': [0.0],
        'model_type': 'm617_pairwise_recovery_linear',
        'recovery_weight': args.recovery_weight,
        'regularization_c': args.regularization_c,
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
    candidate = payload['m617_ranker']['macro']
    lines = [
        '# M617 / P1.3 Recovery Ranker',
        '',
        f"- Status: `{payload['gate_status']}`",
        f"- Model blend alpha: `{payload['model_blend_alpha']}`",
        f"- Preserve top-k: `{payload['preserve_top_k']}`",
        f"- Rerank max rank: `{payload['rerank_max_rank']}`",
        f"- Pair count: `{payload['training_stats']['pair_count']}`",
        f"- Train rows: `{payload['training_stats']['train_rows']}`",
        f"- Eval queries: `{payload['baseline']['query_count']}`",
        '',
        '## Eval Macro',
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| `baseline` | {baseline['ndcg_at_10']:.6f} | "
            f"{baseline['map_at_100']:.6f} | "
            f"{baseline['recall_at_100']:.6f} | "
            f"{baseline['mrr_at_20']:.6f} | "
            f"{baseline['candidate_upper_bound']:.6f} |"
        ),
        (
            f"| `m617_ranker` | {candidate['ndcg_at_10']:.6f} | "
            f"{candidate['map_at_100']:.6f} | "
            f"{candidate['recall_at_100']:.6f} | "
            f"{candidate['mrr_at_20']:.6f} | "
            f"{candidate['candidate_upper_bound']:.6f} |"
        ),
        '',
        '## Deltas',
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
    ]
    for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20'):
        delta = candidate[key] - baseline[key]
        lines.append(f'| {key} | {delta:+.6f} |')

    lines.extend([
        '',
        '## Per-Dataset Eval Split',
        '',
        '| Dataset | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset in sorted(payload['baseline']['dataset_macro']):
        base_row = payload['baseline']['dataset_macro'][dataset]
        cand_row = payload['m617_ranker']['dataset_macro'][dataset]
        lines.append(
            f"| `{dataset}` | "
            f"{cand_row['ndcg_at_10'] - base_row['ndcg_at_10']:+.6f} | "
            f"{cand_row['map_at_100'] - base_row['map_at_100']:+.6f} | "
            f"{cand_row['recall_at_100'] - base_row['recall_at_100']:+.6f} | "
            f"{cand_row['mrr_at_20'] - base_row['mrr_at_20']:+.6f} |"
        )

    lines.extend([
        '',
        '## Decision',
        '',
        'This is a split-level recovery test over the M616 selected candidate',
        'surface, not a native DB/plugin benchmark.  Native replay is justified',
        'only if this gate passes and per-dataset regressions are acceptable.',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or output_root / 'm617_recovery_ranker.json'
    output_md = args.output_md or output_root / 'm617_recovery_ranker.md'
    model_json = args.model_json or output_root / 'm617_recovery_ranker_model.json'

    started = time.monotonic()
    rows = load_rows(args.input_jsonl)
    model, training_stats = train_pairwise_recovery_model(
        rows,
        hard_negatives=args.hard_negatives,
        max_iter=args.max_iter,
        max_pairs_per_query=args.max_pairs_per_query,
        recovery_weight=args.recovery_weight,
        dense_miss_recovery_weight=args.dense_miss_recovery_weight,
        regularization_c=args.regularization_c,
    )
    baseline = evaluate_rows(
        rows,
        model=None,
        model_blend_alpha=0.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )
    candidate = evaluate_rows(
        rows,
        model=model,
        model_blend_alpha=args.model_blend_alpha,
        preserve_top_k=args.preserve_top_k,
        rerank_max_rank=args.rerank_max_rank,
        split='eval',
    )
    status = gate_status(
        candidate=candidate,
        baseline=baseline,
        ndcg_tolerance=args.ndcg_regression_tolerance,
        mrr_tolerance=args.mrr_regression_tolerance,
    )
    payload = {
        'baseline': baseline,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'features': list(FEATURES),
        'gate_status': status,
        'hard_negatives': args.hard_negatives,
        'input_jsonl': str(args.input_jsonl),
        'max_pairs_per_query': args.max_pairs_per_query,
        'm617_ranker': candidate,
        'model_blend_alpha': args.model_blend_alpha,
        'model_json': str(model_json),
        'preserve_top_k': args.preserve_top_k,
        'rerank_max_rank': args.rerank_max_rank,
        'recovery_weight': args.recovery_weight,
        'dense_miss_recovery_weight': args.dense_miss_recovery_weight,
        'regularization_c': args.regularization_c,
        'training_stats': training_stats,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    write_model_json(model_json, args=args, model=model)
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'baseline': payload['baseline']['macro'],
        'gate_status': payload['gate_status'],
        'm617_ranker': payload['m617_ranker']['macro'],
        'output_json': str(args.output_json or args.output_root),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
