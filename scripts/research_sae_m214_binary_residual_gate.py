#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Sequence

import torch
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
    tensorize,
)


class BinaryGate(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a binary M214 residual gate: base vs alpha=0.20.',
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
    parser.add_argument('--epochs', type=int, default=600)
    parser.add_argument('--lr', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--positive-margin', type=float, default=0.0)
    parser.add_argument('--text-hash-dim', type=int, default=0)
    parser.add_argument(
        '--thresholds',
        default='0.50,0.55,0.60,0.65,0.70,0.75,0.80',
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--utility-ndcg', type=float, default=1.0)
    parser.add_argument('--utility-mrr', type=float, default=0.3)
    parser.add_argument('--utility-map', type=float, default=0.5)
    parser.add_argument('--utility-recall', type=float, default=0.1)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def binary_labels(
    examples: Sequence[QueryExample],
    *,
    margin: float,
) -> torch.Tensor:
    labels = [
        1.0 if example.utilities[1] > example.utilities[0] + margin else 0.0
        for example in examples
    ]
    return torch.tensor(labels, dtype=torch.float32)


def text_hash_features(text: str, dim: int) -> list[float]:
    if dim <= 0:
        return []
    output = [0.0] * dim
    tokens = re.findall(r'[a-z0-9]+', text.lower())
    for token in tokens:
        digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
        bucket = int.from_bytes(digest, 'little') % dim
        output[bucket] += 1.0
    bigrams = zip(tokens, tokens[1:])
    for left, right in bigrams:
        value = f'{left}_{right}'
        digest = hashlib.blake2b(value.encode('utf-8'), digest_size=8).digest()
        bucket = int.from_bytes(digest, 'little') % dim
        output[bucket] += 0.5
    total = max(1.0, sum(abs(value) for value in output))
    return [value / total for value in output]


def tensorize_examples(
    examples: Sequence[QueryExample],
    *,
    text_hash_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    features = [
        example.features + text_hash_features(example.query_text, text_hash_dim)
        for example in examples
    ]
    values = torch.tensor(features, dtype=torch.float32)
    utilities = torch.tensor(
        [example.utilities for example in examples],
        dtype=torch.float32,
    )
    return values, utilities


def train_gate(
    train_examples: Sequence[QueryExample],
    eval_examples: Sequence[QueryExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[float], dict[str, float]]:
    train_x, _train_y_unused = tensorize_examples(
        train_examples,
        text_hash_dim=args.text_hash_dim,
    )
    eval_x, _eval_y_unused = tensorize_examples(
        eval_examples,
        text_hash_dim=args.text_hash_dim,
    )
    train_x, eval_x = standardize(train_x, eval_x)
    train_y = binary_labels(
        train_examples,
        margin=args.positive_margin,
    )
    positives = float(train_y.sum().item())
    negatives = float(train_y.numel() - positives)
    pos_weight = torch.tensor(
        [max(1.0, negatives / max(1.0, positives))],
        dtype=torch.float32,
        device=device,
    )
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
    train_y = train_y.to(device)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float('inf')
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _epoch in range(args.epochs):
        model.train()
        logits = model(train_x)
        loss = loss_fn(logits, train_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach().cpu())
        if value < best_loss:
            best_loss = value
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(eval_x.to(device))).detach().cpu().tolist()
    stats = {
        'best_loss': best_loss,
        'positive_rate': positives / max(1.0, positives + negatives),
        'train_examples': float(len(train_examples)),
    }
    return [float(value) for value in probs], stats


def threshold_choices(
    probabilities: Sequence[float],
    threshold: float,
) -> list[int]:
    return [1 if value >= threshold else 0 for value in probabilities]


def average_metric(
    rows: Sequence[dict[str, float]],
    metric: str,
) -> float:
    return sum(row[metric] for row in rows) / max(1, len(rows))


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
    examples = load_examples(args)
    strategies = [
        value.strip()
        for value in args.strategies.split(',')
        if value.strip()
    ]
    if strategies != ['base', '0p20']:
        raise ValueError('M214 requires strategies=base,0p20')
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
        for threshold in thresholds:
            choices = threshold_choices(probabilities, threshold)
            threshold_metrics[f'{threshold:.2f}'] = evaluate_choice(
                eval_examples,
                choices,
                strategies,
            )
            threshold_counts[f'{threshold:.2f}'] = sum(choices)
        results.append({
            'base': evaluate_strategy(eval_examples, 'base'),
            'dataset': dataset,
            'eval_queries': len(eval_examples),
            'probability_mean': sum(probabilities) / max(1, len(probabilities)),
            'residual': evaluate_strategy(eval_examples, '0p20'),
            'threshold_counts': threshold_counts,
            'thresholds': threshold_metrics,
            'train': train_stats,
        })

    metrics = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
    macro = {
        'base': {
            metric: average_metric([row['base'] for row in results], metric)
            for metric in metrics
        },
        'residual': {
            metric: average_metric([row['residual'] for row in results], metric)
            for metric in metrics
        },
        'thresholds': {},
    }
    for threshold in thresholds:
        key = f'{threshold:.2f}'
        macro['thresholds'][key] = {
            metric: average_metric(
                [row['thresholds'][key] for row in results],
                metric,
            )
            for metric in metrics
        }
        macro['thresholds'][key]['selected_queries'] = sum(
            int(row['threshold_counts'][key])
            for row in results
        )
    for key, values in macro['thresholds'].items():
        values['delta_recall@100'] = (
            values['recall@100'] - macro['base']['recall@100']
        )
        values['delta_mrr@20'] = values['mrr@20'] - macro['base']['mrr@20']
        values['delta_ndcg@10'] = values['ndcg@10'] - macro['base']['ndcg@10']
        values['delta_map@100'] = values['map@100'] - macro['base']['map@100']

    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    payload = {
        'args': serializable_args,
        'macro': macro,
        'results': results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm214_binary_gate_summary.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
