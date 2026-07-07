#!/usr/bin/env python3
"""Train M644 query-local replacement pair scorer.

M644 stops treating rows independently.  It builds query-local replacement
pairs:

- under-ranked positive > safe top100 negative
- protected top100 positive > under-ranked positive
- protected top100 positive > safe top100 negative

The learned model is still an auditable global linear scorer over M629 feature
vectors, so native replay remains comparable with M629-M643.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m642_m641_dominance import analyze_run
from train_m628_top100_promotion_ranker import parse_float_grid
from train_m628_top100_promotion_ranker import parse_int_grid
from train_m629_native_boundary_ranker import DEFAULT_INPUT
from train_m629_native_boundary_ranker import feature_vector
from train_m629_native_boundary_ranker import features_for_set
from train_m629_native_boundary_ranker import fused_rank
from train_m629_native_boundary_ranker import load_rows
from train_m629_native_boundary_ranker import result_sort_key
from train_m629_native_boundary_ranker import row_key
from train_m641_nonlinear_native_boundary_ranker import attach_eval_model_scores
from train_m641_nonlinear_native_boundary_ranker import evaluate_grid_cached
from train_m641_nonlinear_native_boundary_ranker import evaluate_rows_cached
from train_m641_nonlinear_native_boundary_ranker import json_safe_grid_results


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m644_p1p3_query_local_replacement_ranker_v1',
)


@dataclass
class M644PairwiseRanker:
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
        description='Train M644 query-local replacement ranker.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--feature-set', choices=('base', 'cross'),
                        default='cross')
    parser.add_argument('--regularization-c', type=float, default=0.5)
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument('--positive-max-rank', type=int, default=1000)
    parser.add_argument('--negative-max-rank', type=int, default=100)
    parser.add_argument('--max-under-positives-per-query', type=int, default=16)
    parser.add_argument('--safe-negatives-per-positive', type=int, default=16)
    parser.add_argument('--protected-positives-per-positive', type=int,
                        default=16)
    parser.add_argument('--top-positive-negative-pairs-per-query', type=int,
                        default=64)
    parser.add_argument('--max-pairs-per-query', type=int, default=512)
    parser.add_argument('--promotion-pair-weight', type=float, default=4.0)
    parser.add_argument('--protection-pair-weight', type=float, default=5.0)
    parser.add_argument('--top-positive-negative-weight', type=float,
                        default=1.5)
    parser.add_argument('--dataset-balance-exponent', type=float, default=0.25)
    parser.add_argument('--dataset-weight-min', type=float, default=0.5)
    parser.add_argument('--dataset-weight-max', type=float, default=2.0)
    parser.add_argument('--model-blend-alpha-grid', type=parse_float_grid,
                        default=parse_float_grid('0.05,0.08,0.10,0.12,0.15'))
    parser.add_argument('--preserve-top-k-grid', type=parse_int_grid,
                        default=parse_int_grid('95,98,99'))
    parser.add_argument('--rerank-max-rank-grid', type=parse_int_grid,
                        default=parse_int_grid('250,300,350'))
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--promotion-recall-threshold', type=float, default=0.005)
    parser.add_argument('--dataset-regression-threshold', type=float,
                        default=0.001)
    parser.add_argument('--max-positive-dataset-share', type=float,
                        default=0.75)
    parser.add_argument('--m629-reference-recall-delta', type=float,
                        default=0.001923)
    parser.add_argument('--m629-reference-map-delta', type=float,
                        default=0.000078)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    for name in (
        'regularization_c',
        'promotion_pair_weight',
        'protection_pair_weight',
        'top_positive_negative_weight',
        'dataset_weight_min',
        'dataset_weight_max',
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    for name in (
        'max_iter',
        'positive_max_rank',
        'negative_max_rank',
        'max_under_positives_per_query',
        'safe_negatives_per_positive',
        'protected_positives_per_positive',
        'top_positive_negative_pairs_per_query',
        'max_pairs_per_query',
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    if not 0.0 <= args.dataset_balance_exponent <= 2.0:
        raise ValueError('--dataset-balance-exponent must be in [0, 2]')
    if args.dataset_weight_max < args.dataset_weight_min:
        raise ValueError('--dataset-weight-max must be >= min')


def is_positive(row: dict[str, Any]) -> bool:
    return int(row.get('label') or 0) > 0


def train_rows_by_query(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] != 'train':
            continue
        if row.get('candidate_present') is False:
            continue
        grouped[row_key(row)].append(row)
    return grouped


def dataset_pair_weights(
    dataset_counts: Counter[str],
    *,
    exponent: float,
    weight_min: float,
    weight_max: float,
) -> dict[str, float]:
    if not dataset_counts:
        return {}
    mean_count = sum(dataset_counts.values()) / len(dataset_counts)
    weights = {}
    for dataset, count in dataset_counts.items():
        raw = (mean_count / max(count, 1)) ** exponent
        weights[dataset] = min(weight_max, max(weight_min, raw))
    return weights


def add_pair(
    pair_rows: list[np.ndarray],
    pair_labels: list[int],
    pair_weights: list[float],
    *,
    better: np.ndarray,
    worse: np.ndarray,
    weight: float,
) -> None:
    diff = better - worse
    pair_rows.append(diff)
    pair_labels.append(1)
    pair_weights.append(weight)
    pair_rows.append(-diff)
    pair_labels.append(0)
    pair_weights.append(weight)


def build_replacement_pairs(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    grouped = train_rows_by_query(rows)
    train_rows = [row for query_rows in grouped.values() for row in query_rows]
    if not train_rows:
        raise ValueError('no train rows')

    doc_matrix = np.asarray(
        [feature_vector(row, features=features) for row in train_rows],
        dtype=np.float64,
    )
    scaler = StandardScaler()
    scaled_docs = scaler.fit_transform(doc_matrix)
    row_to_index = {id(row): index for index, row in enumerate(train_rows)}

    pair_rows: list[np.ndarray] = []
    pair_labels: list[int] = []
    pair_weights: list[float] = []
    pair_dataset_counts: Counter[str] = Counter()
    pair_type_counts: Counter[str] = Counter()

    raw_pairs: list[tuple[int, int, float, str, str]] = []
    for key, query_rows in grouped.items():
        dataset = key.split('\0', 1)[0]
        positives = [row for row in query_rows if is_positive(row)]
        negatives = [row for row in query_rows if not is_positive(row)]
        under_positives = sorted(
            [
                row for row in positives
                if 100 < fused_rank(row) <= args.positive_max_rank
            ],
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )[:args.max_under_positives_per_query]
        protected_positives = sorted(
            [row for row in positives if fused_rank(row) <= 100],
            key=lambda row: (-fused_rank(row), str(row['doc_id'])),
        )
        safe_negatives = sorted(
            [
                row for row in negatives
                if fused_rank(row) <= args.negative_max_rank
            ],
            key=lambda row: (-fused_rank(row), str(row['doc_id'])),
        )

        query_pair_count = 0
        for positive in under_positives:
            positive_index = row_to_index[id(positive)]
            for negative in safe_negatives[:args.safe_negatives_per_positive]:
                if query_pair_count >= args.max_pairs_per_query:
                    break
                raw_pairs.append((
                    positive_index,
                    row_to_index[id(negative)],
                    args.promotion_pair_weight,
                    dataset,
                    'promotion',
                ))
                query_pair_count += 1
            if query_pair_count >= args.max_pairs_per_query:
                break
            for protected in protected_positives[
                :args.protected_positives_per_positive
            ]:
                if query_pair_count >= args.max_pairs_per_query:
                    break
                raw_pairs.append((
                    row_to_index[id(protected)],
                    positive_index,
                    args.protection_pair_weight,
                    dataset,
                    'protection',
                ))
                query_pair_count += 1
            if query_pair_count >= args.max_pairs_per_query:
                break

        top_pos_pairs = 0
        for protected in protected_positives:
            if top_pos_pairs >= args.top_positive_negative_pairs_per_query:
                break
            protected_index = row_to_index[id(protected)]
            for negative in safe_negatives:
                if top_pos_pairs >= args.top_positive_negative_pairs_per_query:
                    break
                raw_pairs.append((
                    protected_index,
                    row_to_index[id(negative)],
                    args.top_positive_negative_weight,
                    dataset,
                    'top_positive_negative',
                ))
                query_pair_count += 1
                top_pos_pairs += 1

    if not raw_pairs:
        raise ValueError('no replacement pairs generated')

    for _better, _worse, _weight, dataset, _pair_type in raw_pairs:
        pair_dataset_counts[dataset] += 1
    dataset_weights = dataset_pair_weights(
        pair_dataset_counts,
        exponent=args.dataset_balance_exponent,
        weight_min=args.dataset_weight_min,
        weight_max=args.dataset_weight_max,
    )
    for better, worse, weight, dataset, pair_type in raw_pairs:
        pair_type_counts[pair_type] += 1
        pair_weight = weight * dataset_weights[dataset]
        add_pair(
            pair_rows,
            pair_labels,
            pair_weights,
            better=scaled_docs[better],
            worse=scaled_docs[worse],
            weight=pair_weight,
        )

    stats = {
        'dataset_pair_counts': dict(sorted(pair_dataset_counts.items())),
        'dataset_pair_weights': dict(sorted(dataset_weights.items())),
        'feature_count': len(features),
        'pair_count': len(raw_pairs),
        'pair_rows': len(pair_rows),
        'pair_type_counts': dict(sorted(pair_type_counts.items())),
        'train_query_count': len(grouped),
        'train_rows': len(train_rows),
    }
    return (
        np.asarray(pair_rows, dtype=np.float64),
        np.asarray(pair_labels, dtype=np.int64),
        np.asarray(pair_weights, dtype=np.float64),
        {
            'scaler_mean': scaler.mean_,
            'scaler_scale': scaler.scale_,
            'stats': stats,
        },
    )


def train_m644_ranker(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[M644PairwiseRanker, dict[str, Any]]:
    pair_rows, pair_labels, pair_weights, metadata = build_replacement_pairs(
        rows,
        args=args,
        features=features,
    )
    classifier = LogisticRegression(
        C=args.regularization_c,
        fit_intercept=False,
        max_iter=args.max_iter,
        solver='lbfgs',
    )
    classifier.fit(pair_rows, pair_labels, sample_weight=pair_weights)
    stats = dict(metadata['stats'])
    stats.update({
        'coef_l2': float(np.linalg.norm(classifier.coef_[0])),
        'sample_weight_sum': float(pair_weights.sum()),
    })
    return M644PairwiseRanker(
        coef=np.asarray(classifier.coef_[0], dtype=np.float64),
        features=features,
        scaler_mean=np.asarray(metadata['scaler_mean'], dtype=np.float64),
        scaler_scale=np.asarray(metadata['scaler_scale'], dtype=np.float64),
    ), stats


def classify_m644(audit: dict[str, Any]) -> str:
    if audit['promotion_ready']:
        return 'promotion_ready'
    if audit['beats_m629_reference']:
        if audit['dominance_passed']:
            return 'capacity_breakthrough_dominance_passed'
        return 'capacity_breakthrough_dominance_limited'
    return 'not_promoted'


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    best: dict[str, Any],
    model: M644PairwiseRanker,
    training_stats: dict[str, Any],
) -> None:
    payload = {
        'coef': [model.coef.tolist()],
        'feature_set': args.feature_set,
        'features': list(model.features),
        'model_blend_alpha': best['model_blend_alpha'],
        'model_type': 'm644_query_local_pairwise_replacement_linear',
        'preserve_top_k': best['preserve_top_k'],
        'regularization_c': args.regularization_c,
        'rerank_max_rank': best['rerank_max_rank'],
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
        'training_stats': training_stats,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    best = payload['best_result']
    candidate = best['candidate']['macro']
    audit = payload['dominance_audit']
    counts = best['candidate']['promotion_counts']
    deltas = best['deltas']
    lines = [
        '# M644 / P1.3 Query-Local Replacement Ranker',
        '',
        f"Status: `{payload['promotion_status']}`",
        '',
        '## Goal',
        '',
        (
            'M644 trains query-local replacement pairs instead of independent '
            'row labels.  It enforces protected top100 positives above '
            'under-ranked positives, while still training under-ranked '
            'positives above safe top100 negatives.'
        ),
        '',
        '## Pair Surface',
        '',
        '| Pair type | Count |',
        '| --- | ---: |',
    ]
    for key, value in payload['training_stats']['pair_type_counts'].items():
        lines.append(f'| `{key}` | {value} |')
    lines.extend([
        '',
        '## Best Replay',
        '',
        f"- Gate: `{best['gate_status']}`",
        f"- alpha: `{best['model_blend_alpha']}`",
        f"- preserve top-k: `{best['preserve_top_k']}`",
        f"- window: `{best['rerank_max_rank']}`",
        f"- dominance passed: `{audit['dominance_passed']}`",
        f"- promotion ready: `{audit['promotion_ready']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| `P1.3-a010 proxy` | {baseline['ndcg_at_10']:.6f} | "
            f"{baseline['map_at_100']:.6f} | "
            f"{baseline['recall_at_100']:.6f} | "
            f"{baseline['mrr_at_20']:.6f} | "
            f"{baseline['candidate_upper_bound']:.6f} |"
        ),
        (
            f"| `P1.3-a010+M644` | {candidate['ndcg_at_10']:.6f} | "
            f"{candidate['map_at_100']:.6f} | "
            f"{candidate['recall_at_100']:.6f} | "
            f"{candidate['mrr_at_20']:.6f} | "
            f"{candidate['candidate_upper_bound']:.6f} |"
        ),
        '',
        '## Deltas And Audit',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| dNDCG@10 | {deltas['ndcg_at_10']:+.6f} |",
        f"| dMAP@100 | {deltas['map_at_100']:+.6f} |",
        f"| dRecall@100 | {deltas['recall_at_100']:+.6f} |",
        f"| dMRR@20 | {deltas['mrr_at_20']:+.6f} |",
        f"| net top100 positives | {audit['net_top100_positives']} |",
        f"| positive gain efficiency | {audit['positive_gain_efficiency']:.3f} |",
        (
            f"| max positive dataset share | "
            f"{audit['positive_share']['max_positive_share']:.3f} |"
        ),
        '',
        '## Promotion Counts',
        '',
        '| Counter | Value |',
        '| --- | ---: |',
    ])
    for key, value in sorted(counts.items()):
        lines.append(f'| `{key}` | {value} |')

    lines.extend([
        '',
        '## Dataset Recall Deltas',
        '',
        '| Dataset | dRecall@100 |',
        '| --- | ---: |',
    ])
    for dataset, delta in sorted(best['dataset_recall_deltas'].items()):
        lines.append(f'| `{dataset}` | {delta:+.6f} |')

    regressions = ', '.join(sorted(audit['major_regressions'])) or 'none'
    lines.extend([
        '',
        '## Interpretation',
        '',
        f'- Major regressions: `{regressions}`',
    ])
    if payload['promotion_status'] == 'promotion_ready':
        lines.append(
            '- M644 passes the offline promotion and dominance gates; the next '
            'step is native DB/plugin replay.'
        )
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_passed':
        lines.append(
            '- M644 improves over M629 and passes dominance, but still misses '
            'the +0.005 Recall@100 promotion gate.'
        )
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_limited':
        lines.append(
            '- M644 keeps a capacity breakthrough but still fails dominance or '
            'per-dataset regression checks.'
        )
    else:
        lines.append(
            '- M644 does not beat the M629 reference.  Query-local pairwise '
            'replacement in this linear form is not enough.'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm644_query_local_replacement_replay.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm644_query_local_replacement_replay.md'
    )
    model_json = (
        args.model_json
        or args.output_root / 'm644_query_local_replacement_model.json'
    )

    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    model, training_stats = train_m644_ranker(
        rows,
        args=args,
        features=features,
    )
    scored_eval_rows = attach_eval_model_scores(rows, model=model)
    training_stats['scored_eval_rows'] = scored_eval_rows
    baseline = evaluate_rows_cached(
        rows,
        model_blend_alpha=0.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )
    grid_results = evaluate_grid_cached(
        rows,
        args=args,
        baseline=baseline,
    )
    best = max(grid_results, key=result_sort_key)
    audit = analyze_run('m644', output_json, {'best_result': best}, args)
    promotion_status = classify_m644(audit)
    payload = {
        'baseline': baseline,
        'best_result': best,
        'created_at_unix': time.time(),
        'dominance_audit': audit,
        'elapsed_seconds': time.monotonic() - started,
        'feature_set': args.feature_set,
        'features': list(features),
        'grid_results': json_safe_grid_results(grid_results),
        'input_jsonl': str(args.input_jsonl),
        'model_json': str(model_json),
        'promotion_status': promotion_status,
        'schema': 'm644_query_local_replacement_ranker_v1',
        'training_stats': training_stats,
    }
    write_model_json(
        model_json,
        args=args,
        best=best,
        model=model,
        training_stats=training_stats,
    )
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
        'best_status': best['gate_status'],
        'deltas': best['deltas'],
        'model_json': payload['model_json'],
        'promotion_status': payload['promotion_status'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
