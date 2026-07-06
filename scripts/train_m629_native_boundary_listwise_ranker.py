#!/usr/bin/env python3
"""Train M629-C listwise native-boundary linear scorer."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m629_native_boundary_ranker import DEFAULT_INPUT
from train_m629_native_boundary_ranker import M629LinearRanker
from train_m629_native_boundary_ranker import evaluate_grid
from train_m629_native_boundary_ranker import evaluate_rows
from train_m629_native_boundary_ranker import feature_vector
from train_m629_native_boundary_ranker import features_for_set
from train_m629_native_boundary_ranker import fused_rank
from train_m629_native_boundary_ranker import json_safe_grid_results
from train_m629_native_boundary_ranker import load_rows
from train_m629_native_boundary_ranker import parse_float_grid
from train_m629_native_boundary_ranker import parse_int_grid
from train_m629_native_boundary_ranker import render_markdown
from train_m629_native_boundary_ranker import result_sort_key
from train_m629_native_boundary_ranker import select_best_result


DEFAULT_OUTPUT_ROOT = Path('runs/m629_p1p3_native_boundary_listwise_ranker_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M629 listwise native-boundary ranker.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument(
        '--feature-set',
        choices=('base', 'cross'),
        default='cross',
    )
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--learning-rate', type=float, default=0.05)
    parser.add_argument('--l2-weight', type=float, default=0.0001)
    parser.add_argument('--max-rows-per-query', type=int, default=512)
    parser.add_argument('--under-ranked-positive-weight', type=float, default=4.0)
    parser.add_argument('--tail-positive-weight', type=float, default=6.0)
    parser.add_argument('--model-blend-alpha-grid', type=parse_float_grid,
                        default=parse_float_grid('0.05,0.10,0.20,0.35,0.50'))
    parser.add_argument('--preserve-top-k-grid', type=parse_int_grid,
                        default=parse_int_grid('95,98,99'))
    parser.add_argument('--rerank-max-rank-grid', type=parse_int_grid,
                        default=parse_int_grid('150,200,300'))
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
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
    if args.max_rows_per_query <= 1:
        raise ValueError('--max-rows-per-query must be greater than one')
    if args.under_ranked_positive_weight <= 0.0:
        raise ValueError('--under-ranked-positive-weight must be positive')
    if args.tail_positive_weight <= 0.0:
        raise ValueError('--tail-positive-weight must be positive')


def row_key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}\0{row['query_id']}"


def positive_weight(row: dict[str, Any], *, args: argparse.Namespace) -> float:
    if int(row.get('label') or 0) <= 0:
        return 0.0
    rank = fused_rank(row)
    rel_score = float(row.get('rel_score') or 1.0)
    if rank > 300:
        return rel_score * args.tail_positive_weight
    if rank > 100:
        return rel_score * args.under_ranked_positive_weight
    return rel_score


def selected_query_indices(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> list[list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row_key(row)].append(index)
    selected = []
    for indices in grouped.values():
        positives = [
            index for index in indices
            if int(rows[index].get('label') or 0) > 0
        ]
        if not positives:
            continue
        sorted_indices = sorted(
            indices,
            key=lambda index: (
                0 if index in positives else 1,
                fused_rank(rows[index]),
                str(rows[index]['doc_id']),
            ),
        )
        selected.append(sorted_indices[:args.max_rows_per_query])
    return selected


def train_listwise_ranker(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[M629LinearRanker, dict[str, Any]]:
    train_rows = [
        row for row in rows
        if row['split'] == 'train' and row.get('candidate_present') is not False
    ]
    if not train_rows:
        raise ValueError('no train rows')
    matrix = np.asarray(
        [feature_vector(row, features=features) for row in train_rows],
        dtype=np.float64,
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix).astype(np.float32)
    groups = selected_query_indices(train_rows, args=args)
    if not groups:
        raise ValueError('no listwise groups generated')
    labels = np.asarray(
        [positive_weight(row, args=args) for row in train_rows],
        dtype=np.float32,
    )
    docs = torch.from_numpy(scaled)
    label_tensor = torch.from_numpy(labels)
    weights = torch.zeros(len(features), dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=args.learning_rate)
    loss_history = []
    for _epoch in range(args.epochs):
        total_loss = 0.0
        for indices in groups:
            idx = torch.tensor(indices, dtype=torch.long)
            targets = label_tensor[idx]
            target_mass = torch.sum(targets)
            if float(target_mass) <= 0.0:
                continue
            target_dist = targets / target_mass
            scores = docs[idx] @ weights
            loss = -torch.sum(target_dist * torch.log_softmax(scores, dim=0))
            if args.l2_weight > 0.0:
                loss = loss + args.l2_weight * torch.sum(weights * weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        loss_history.append(total_loss / len(groups))
    stats = {
        'epoch_count': args.epochs,
        'feature_count': len(features),
        'final_loss': loss_history[-1],
        'listwise_group_count': len(groups),
        'loss_history': loss_history,
        'pair_count': 0,
        'positive_count': int(np.count_nonzero(labels > 0.0)),
        'train_rows': len(train_rows),
    }
    return M629LinearRanker(
        coef=weights.detach().numpy().astype(np.float64),
        features=features,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float64),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float64),
    ), stats


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    best: dict[str, Any],
    model: M629LinearRanker,
) -> None:
    payload = {
        'coef': [model.coef.tolist()],
        'epochs': args.epochs,
        'feature_set': args.feature_set,
        'features': list(model.features),
        'intercept': [0.0],
        'l2_weight': args.l2_weight,
        'learning_rate': args.learning_rate,
        'max_rows_per_query': args.max_rows_per_query,
        'model_blend_alpha': best['model_blend_alpha'],
        'model_type': 'm629_listwise_native_boundary_linear',
        'preserve_top_k': best['preserve_top_k'],
        'rerank_max_rank': best['rerank_max_rank'],
        'scaler_mean': model.scaler_mean.tolist(),
        'scaler_scale': model.scaler_scale.tolist(),
        'tail_positive_weight': args.tail_positive_weight,
        'under_ranked_positive_weight': args.under_ranked_positive_weight,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm629_p1p3_native_boundary_listwise_replay.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm629_p1p3_native_boundary_listwise_replay.md'
    )
    model_json = (
        args.model_json
        or output_root / 'm629_p1p3_native_boundary_listwise_model.json'
    )
    features = features_for_set(args.feature_set)
    rows = load_rows(args.input_jsonl)
    model, training_stats = train_listwise_ranker(
        rows,
        args=args,
        features=features,
    )
    baseline = evaluate_rows(
        rows,
        model=None,
        model_blend_alpha=0.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )
    grid_results = evaluate_grid(
        rows,
        args=args,
        baseline=baseline,
        model=model,
    )
    best = select_best_result(grid_results)
    payload = {
        'baseline': baseline,
        'best_result': best,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_set': args.feature_set,
        'features': list(features),
        'grid_results': json_safe_grid_results(grid_results),
        'input_jsonl': str(args.input_jsonl),
        'model_json': str(model_json),
        'schema': 'm629_native_boundary_listwise_ranker_train_v1',
        'training_stats': training_stats,
    }
    write_model_json(model_json, args=args, best=best, model=model)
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
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
