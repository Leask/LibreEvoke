#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from research_sae_common import write_json
from research_sae_m213_alpha_gate import (
    DEFAULT_BLEND_ROOT,
    DEFAULT_RANKINGS_ROOT,
    QueryExample,
    evaluate_choice,
    evaluate_strategy,
    load_examples,
    standardize,
)
from research_sae_m214_binary_residual_gate import (
    BinaryGate,
    resolve_device,
    text_hash_features,
    threshold_choices,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train an M215 no-harm residual gate: base vs alpha=0.20.',
    )
    parser.add_argument('--rankings-root', type=Path, default=DEFAULT_RANKINGS_ROOT)
    parser.add_argument('--blend-root', type=Path, default=DEFAULT_BLEND_ROOT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact,arguana,scidocs,fiqa,trec-covid,'
        'webis-touche2020,cqadupstack,quora,nq',
    )
    parser.add_argument('--strategies', default='base,0p20')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=800)
    parser.add_argument('--lr', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--positive-margin', type=float, default=0.002)
    parser.add_argument('--neutral-weight', type=float, default=0.20)
    parser.add_argument('--gain-weight', type=float, default=40.0)
    parser.add_argument('--harm-weight', type=float, default=160.0)
    parser.add_argument('--expected-utility-weight', type=float, default=0.20)
    parser.add_argument('--dataset-balance', action='store_true')
    parser.add_argument('--text-hash-dim', type=int, default=0)
    parser.add_argument(
        '--thresholds',
        default='0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90',
    )
    parser.add_argument('--max-allowed-drop', type=float, default=0.001)
    parser.add_argument('--collapse-weight', type=float, default=8.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--utility-ndcg', type=float, default=1.0)
    parser.add_argument('--utility-mrr', type=float, default=0.3)
    parser.add_argument('--utility-map', type=float, default=0.5)
    parser.add_argument('--utility-recall', type=float, default=0.1)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def tensorize_features(
    examples: Sequence[QueryExample],
    *,
    text_hash_dim: int,
) -> torch.Tensor:
    features = [
        example.features + text_hash_features(example.query_text, text_hash_dim)
        for example in examples
    ]
    return torch.tensor(features, dtype=torch.float32)


def utility_deltas(examples: Sequence[QueryExample]) -> torch.Tensor:
    return torch.tensor(
        [example.utilities[1] - example.utilities[0] for example in examples],
        dtype=torch.float32,
    )


def dataset_weights(examples: Sequence[QueryExample]) -> torch.Tensor:
    counts: dict[str, int] = {}
    for example in examples:
        counts[example.dataset] = counts.get(example.dataset, 0) + 1
    total = float(len(examples))
    groups = float(max(1, len(counts)))
    return torch.tensor(
        [total / (groups * counts[example.dataset]) for example in examples],
        dtype=torch.float32,
    )


def noharm_targets(
    examples: Sequence[QueryExample],
    *,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    deltas = utility_deltas(examples)
    gains = deltas.clamp_min(0.0)
    harms = (-deltas).clamp_min(0.0)
    targets = (deltas > args.positive_margin).to(dtype=torch.float32)
    neutral = (
        (deltas >= 0.0)
        & (deltas <= args.positive_margin)
    ).to(dtype=torch.float32)
    weights = (
        targets * (1.0 + args.gain_weight * gains)
        + (1.0 - targets) * (1.0 + args.harm_weight * harms)
    )
    weights = torch.where(neutral > 0.0, weights * args.neutral_weight, weights)
    if args.dataset_balance:
        weights = weights * dataset_weights(examples)
    weights = weights / weights.mean().clamp_min(1.0e-8)
    return targets, weights, deltas


def train_gate(
    train_examples: Sequence[QueryExample],
    eval_examples: Sequence[QueryExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[float], dict[str, float]]:
    train_x = tensorize_features(train_examples, text_hash_dim=args.text_hash_dim)
    eval_x = tensorize_features(eval_examples, text_hash_dim=args.text_hash_dim)
    train_x, eval_x = standardize(train_x, eval_x)
    targets, weights, deltas = noharm_targets(train_examples, args=args)
    model = BinaryGate(
        input_dim=train_x.shape[1],
        hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    train_x = train_x.to(device)
    targets = targets.to(device)
    weights = weights.to(device)
    deltas = deltas.to(device)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float('inf')
    for _epoch in range(args.epochs):
        model.train()
        logits = model(train_x)
        probabilities = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction='none',
        )
        classification = (bce * weights).mean()
        expected_delta = probabilities * deltas
        utility_loss = -expected_delta.mean()
        loss = classification + args.expected_utility_weight * utility_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        value = float(loss.detach().cpu())
        if value < best_loss:
            best_loss = value
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(eval_x.to(device))).cpu().tolist()
    train_delta = utility_deltas(train_examples)
    stats = {
        'best_loss': best_loss,
        'harm_rate': float((train_delta < 0.0).float().mean()),
        'positive_rate': float((train_delta > args.positive_margin).float().mean()),
        'train_examples': float(len(train_examples)),
    }
    return [float(value) for value in probabilities], stats


def average_metric(rows: Sequence[dict[str, float]], metric: str) -> float:
    return sum(row[metric] for row in rows) / max(1, len(rows))


def metric_deltas(
    current: dict[str, float],
    base: dict[str, float],
) -> dict[str, float]:
    return {
        f'delta_{metric}': current[metric] - base[metric]
        for metric in METRICS
    }


def harmful_selection_count(
    examples: Sequence[QueryExample],
    choices: Sequence[int],
) -> int:
    return sum(
        1
        for example, choice in zip(examples, choices)
        if choice == 1 and example.utilities[1] < example.utilities[0]
    )


def safe_score(
    threshold_result: dict[str, float],
    per_dataset_deltas: Sequence[dict[str, float]],
    *,
    args: argparse.Namespace,
) -> float:
    gain = (
        threshold_result['delta_ndcg@10']
        + 0.5 * threshold_result['delta_map@100']
        + 0.3 * threshold_result['delta_mrr@20']
        + 0.1 * threshold_result['delta_recall@100']
    )
    collapse = 0.0
    for row in per_dataset_deltas:
        for metric in ('delta_ndcg@10', 'delta_map@100', 'delta_recall@100'):
            collapse += max(0.0, -args.max_allowed_drop - row[metric])
    return gain - args.collapse_weight * collapse


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    thresholds = [
        float(value.strip())
        for value in args.thresholds.split(',')
        if value.strip()
    ]
    strategies = [
        value.strip()
        for value in args.strategies.split(',')
        if value.strip()
    ]
    if strategies != ['base', '0p20']:
        raise ValueError('M215 requires strategies=base,0p20')
    examples = load_examples(args)
    datasets = sorted({example.dataset for example in examples})
    by_dataset = {
        dataset: [example for example in examples if example.dataset == dataset]
        for dataset in datasets
    }
    results: list[dict[str, object]] = []
    for dataset in datasets:
        eval_examples = by_dataset[dataset]
        train_examples = [
            example
            for example in examples
            if example.dataset != dataset
        ]
        probabilities, train_stats = train_gate(
            train_examples,
            eval_examples,
            args=args,
            device=device,
        )
        threshold_metrics = {}
        threshold_counts = {}
        threshold_harm_counts = {}
        for threshold in thresholds:
            key = f'{threshold:.2f}'
            choices = threshold_choices(probabilities, threshold)
            threshold_metrics[key] = evaluate_choice(
                eval_examples,
                choices,
                strategies,
            )
            threshold_counts[key] = sum(choices)
            threshold_harm_counts[key] = harmful_selection_count(
                eval_examples,
                choices,
            )
        results.append({
            'base': evaluate_strategy(eval_examples, 'base'),
            'dataset': dataset,
            'eval_queries': len(eval_examples),
            'probability_mean': sum(probabilities) / max(1, len(probabilities)),
            'residual': evaluate_strategy(eval_examples, '0p20'),
            'threshold_counts': threshold_counts,
            'threshold_harm_counts': threshold_harm_counts,
            'thresholds': threshold_metrics,
            'train': train_stats,
        })

    macro: dict[str, object] = {
        'base': {
            metric: average_metric([row['base'] for row in results], metric)
            for metric in METRICS
        },
        'residual': {
            metric: average_metric([row['residual'] for row in results], metric)
            for metric in METRICS
        },
        'thresholds': {},
    }
    threshold_payload = macro['thresholds']
    assert isinstance(threshold_payload, dict)
    for threshold in thresholds:
        key = f'{threshold:.2f}'
        row = {
            metric: average_metric(
                [entry['thresholds'][key] for entry in results],
                metric,
            )
            for metric in METRICS
        }
        base_row = macro['base']
        assert isinstance(base_row, dict)
        row.update(metric_deltas(row, base_row))
        row['selected_queries'] = sum(
            int(entry['threshold_counts'][key])
            for entry in results
        )
        row['harmful_selected_queries'] = sum(
            int(entry['threshold_harm_counts'][key])
            for entry in results
        )
        per_dataset_deltas = [
            metric_deltas(entry['thresholds'][key], entry['base'])
            for entry in results
        ]
        for metric in METRICS:
            name = f'delta_{metric}'
            row[f'min_{name}'] = min(delta[name] for delta in per_dataset_deltas)
        row['safe_score'] = safe_score(
            row,
            per_dataset_deltas,
            args=args,
        )
        threshold_payload[key] = row

    best_threshold = max(
        threshold_payload,
        key=lambda key: threshold_payload[key]['safe_score'],
    )
    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    payload = {
        'args': serializable_args,
        'best_threshold': best_threshold,
        'macro': macro,
        'results': results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm215_noharm_gate_summary.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
