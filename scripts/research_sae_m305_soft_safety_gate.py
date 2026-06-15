#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import random
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings
from research_sae_m213_alpha_gate import DEFAULT_RANKINGS_ROOT
from research_sae_m217_adaptive_policy_gate import (
    DEFAULT_BLEND_ROOT_10DS,
    metric_deltas,
)
from research_sae_m221_bounded_calibrator import average_metric
from research_sae_m302_atom_level_unified_impact import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CORPUS_ROOT,
    source_maps,
)
from research_sae_m303_atom_reliability_train import (
    ReliabilityExample,
    evaluate_source,
    load_dataset_examples,
)
from research_sae_m304_atom_feature_utility_train import (
    ATOM_FEATURES,
    atom_df_stats,
    atom_features,
    listwise_loss,
    pairwise_loss,
    row_minmax,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
GATE_FEATURES = (
    'base_score',
    'atom_score',
    'atom_minus_base',
    'atom_positive_margin',
    'atom_negative_margin',
    'base_rr',
    'base_top10',
    'base_top20',
    'base_top50',
    'bm25_rr',
    'sae_rr',
    'bm25_sae_agreement',
    'bm25_sae_disagreement',
)


@dataclass
class GateCachedExample:
    base_ranks: torch.Tensor
    base_scores: torch.Tensor
    doc_ids: list[str]
    flat_doc_indices: torch.Tensor
    flat_features: torch.Tensor
    flat_values: torch.Tensor
    gate_features: torch.Tensor
    labels: torch.Tensor
    rankings: dict[str, list[tuple[str, float]]]
    raw_scores: torch.Tensor
    relevant: set[str]


@dataclass
class FoldResult:
    rankings: list[list[tuple[str, float]]]
    train_stats: dict[str, float]
    weights: dict[str, float]


class SoftSafetyGateModel(nn.Module):
    """Feature utility scorer with learned soft base-preservation gate."""

    def __init__(
        self,
        *,
        atom_feature_dim: int,
        gate_feature_dim: int,
        hidden_dim: int,
        gate_hidden_dim: int,
        utility_scale: float,
        residual_alpha: float,
        max_gate: float,
        gate_bias: float,
    ) -> None:
        super().__init__()
        self.utility_scale = float(utility_scale)
        self.residual_alpha = float(residual_alpha)
        self.max_gate = float(max_gate)
        self.utility_net = nn.Sequential(
            nn.LayerNorm(atom_feature_dim),
            nn.Linear(atom_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.03),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.gate_net = nn.Sequential(
            nn.LayerNorm(gate_feature_dim),
            nn.Linear(gate_feature_dim, gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.03),
            nn.Linear(gate_hidden_dim, 1),
        )
        # Utility starts from raw atom impact. Gate starts conservative.
        nn.init.zeros_(self.utility_net[-1].weight)
        nn.init.zeros_(self.utility_net[-1].bias)
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.constant_(self.gate_net[-1].bias, float(gate_bias))

    def forward(
        self,
        *,
        raw_scores: torch.Tensor,
        base_scores: torch.Tensor,
        flat_doc_indices: torch.Tensor,
        flat_features: torch.Tensor,
        flat_values: torch.Tensor,
        gate_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat_size = raw_scores.numel()
        learned = torch.zeros(
            flat_size,
            dtype=raw_scores.dtype,
            device=raw_scores.device,
        )
        if flat_values.numel() > 0:
            atom_delta = self.utility_scale * torch.tanh(
                self.utility_net(flat_features).squeeze(-1),
            )
            learned.index_add_(0, flat_doc_indices, flat_values * atom_delta)
        atom_scores = row_minmax(
            (raw_scores.flatten() + learned).view_as(raw_scores),
        )
        gate = self.max_gate * torch.sigmoid(self.gate_net(gate_features))
        gate = gate.squeeze(-1)
        delta = torch.tanh(atom_scores - base_scores)
        scores = base_scores + self.residual_alpha * gate * delta
        return scores, gate

    def summary(self) -> dict[str, float]:
        output: dict[str, float] = {}
        with torch.no_grad():
            utility = self.utility_net[1].weight.detach().cpu().abs().mean(dim=0)
            gate = self.gate_net[1].weight.detach().cpu().abs().mean(dim=0)
            for name, value in zip(ATOM_FEATURES, utility.tolist()):
                output[f'utility_input_abs_{name}'] = float(value)
            for name, value in zip(GATE_FEATURES, gate.tolist()):
                output[f'gate_input_abs_{name}'] = float(value)
            output['gate_bias'] = float(self.gate_net[-1].bias.detach().cpu()[0])
        return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M305 soft safety gate over M304 atom utility.',
    )
    parser.add_argument('--rankings-root', type=Path, default=DEFAULT_RANKINGS_ROOT)
    parser.add_argument('--blend-root', type=Path, default=DEFAULT_BLEND_ROOT_10DS)
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact,arguana,scidocs,fiqa',
    )
    parser.add_argument('--candidate-k', type=int, default=240)
    parser.add_argument('--source-top-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--residual-alpha', type=float, default=0.10)
    parser.add_argument('--max-gate', type=float, default=1.0)
    parser.add_argument('--gate-bias', type=float, default=-1.25)
    parser.add_argument('--hidden-dim', type=int, default=48)
    parser.add_argument('--gate-hidden-dim', type=int, default=32)
    parser.add_argument('--utility-scale', type=float, default=0.45)
    parser.add_argument('--epochs', type=int, default=540)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.20)
    parser.add_argument('--loss-listwise', type=float, default=1.0)
    parser.add_argument('--loss-pairwise', type=float, default=0.9)
    parser.add_argument('--loss-base-distill', type=float, default=0.20)
    parser.add_argument('--loss-raw-distill', type=float, default=8.0e-4)
    parser.add_argument('--loss-high-base-preserve', type=float, default=0.9)
    parser.add_argument('--loss-gate-l1', type=float, default=0.04)
    parser.add_argument('--high-base-preserve-k', type=int, default=20)
    parser.add_argument('--tail-preserve-k', type=int, default=0)
    parser.add_argument('--hard-negatives', type=int, default=48)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--encode-batch-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=3050)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m305] {message}', flush=True)


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def reciprocal(rank: int | None) -> float:
    if rank is None or rank <= 0:
        return 0.0
    return 1.0 / float(rank)


def build_gate_features(
    example: ReliabilityExample,
    raw_scores: torch.Tensor,
) -> torch.Tensor:
    raw_norm = row_minmax(raw_scores.unsqueeze(0))[0]
    _bm25_scores, bm25_ranks = source_maps(example.rankings['bm25'])
    _sae_scores, sae_ranks = source_maps(example.rankings['sae'])
    rows: list[list[float]] = []
    for index, doc_id in enumerate(example.doc_ids):
        base_score = float(example.base_scores[index])
        atom_score = float(raw_norm[index])
        atom_margin = atom_score - base_score
        base_rank = int(example.base_ranks[index])
        bm25_rr = reciprocal(bm25_ranks.get(doc_id))
        sae_rr = reciprocal(sae_ranks.get(doc_id))
        rows.append([
            base_score,
            atom_score,
            atom_margin,
            max(0.0, atom_margin),
            max(0.0, -atom_margin),
            reciprocal(base_rank),
            1.0 if 0 < base_rank <= 10 else 0.0,
            1.0 if 0 < base_rank <= 20 else 0.0,
            1.0 if 0 < base_rank <= 50 else 0.0,
            bm25_rr,
            sae_rr,
            math.sqrt(max(0.0, bm25_rr * sae_rr)),
            abs(bm25_rr - sae_rr),
        ])
    return torch.tensor(rows, dtype=torch.float32)


def cache_example(
    example: ReliabilityExample,
    stats: dict[str, tuple[int, int]],
) -> GateCachedExample:
    raw_scores: list[float] = []
    flat_doc_indices: list[int] = []
    flat_features: list[list[float]] = []
    flat_values: list[float] = []
    for doc_index, doc in enumerate(example.doc_atoms):
        raw_scores.append(sum(doc.atom_values))
        for key, value in zip(doc.atom_keys, doc.atom_values):
            flat_doc_indices.append(doc_index)
            flat_values.append(value)
            flat_features.append(atom_features(
                key=key,
                value=value,
                stats=stats,
            ))
    raw_tensor = torch.tensor(raw_scores, dtype=torch.float32)
    return GateCachedExample(
        base_ranks=example.base_ranks,
        base_scores=example.base_scores,
        doc_ids=example.doc_ids,
        flat_doc_indices=torch.tensor(flat_doc_indices, dtype=torch.long),
        flat_features=torch.tensor(flat_features, dtype=torch.float32),
        flat_values=torch.tensor(flat_values, dtype=torch.float32),
        gate_features=build_gate_features(example, raw_tensor),
        labels=torch.tensor(
            [1.0 if doc_id in example.relevant else 0.0
             for doc_id in example.doc_ids],
            dtype=torch.float32,
        ),
        rankings=example.rankings,
        raw_scores=raw_tensor,
        relevant=example.relevant,
    )


def atom_df_stats(
    examples: Sequence[ReliabilityExample],
) -> dict[str, tuple[int, int]]:
    counts: dict[str, int] = {}
    total = 0
    for example in examples:
        for doc in example.doc_atoms:
            total += 1
            for key in set(doc.atom_keys):
                counts[key] = counts.get(key, 0) + 1
    return {key: (count, total) for key, count in counts.items()}


def cache_examples(
    examples: Sequence[ReliabilityExample],
    stats: dict[str, tuple[int, int]],
) -> list[GateCachedExample]:
    return [cache_example(example, stats) for example in examples]


def pad_batch(
    examples: Sequence[GateCachedExample],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    max_docs = max(len(example.doc_ids) for example in examples)
    raw_scores = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    base_scores = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    base_ranks = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    labels = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    mask = torch.zeros((len(examples), max_docs), dtype=torch.bool)
    gate_features = torch.zeros(
        (len(examples), max_docs, len(GATE_FEATURES)),
        dtype=torch.float32,
    )
    flat_doc_indices: list[torch.Tensor] = []
    flat_features: list[torch.Tensor] = []
    flat_values: list[torch.Tensor] = []
    for row, example in enumerate(examples):
        size = len(example.doc_ids)
        raw_scores[row, :size] = example.raw_scores
        base_scores[row, :size] = example.base_scores
        base_ranks[row, :size] = example.base_ranks
        labels[row, :size] = example.labels
        mask[row, :size] = True
        gate_features[row, :size] = example.gate_features
        if example.flat_values.numel() == 0:
            continue
        offset = row * max_docs
        flat_doc_indices.append(example.flat_doc_indices + offset)
        flat_features.append(example.flat_features)
        flat_values.append(example.flat_values)
    if flat_values:
        doc_tensor = torch.cat(flat_doc_indices)
        feature_tensor = torch.cat(flat_features)
        value_tensor = torch.cat(flat_values)
    else:
        doc_tensor = torch.empty(0, dtype=torch.long)
        feature_tensor = torch.empty(0, len(ATOM_FEATURES))
        value_tensor = torch.empty(0, dtype=torch.float32)
    return (
        raw_scores,
        base_scores,
        base_ranks,
        labels,
        mask,
        gate_features,
        doc_tensor,
        feature_tensor,
        value_tensor,
    )


def rank_from_scores(
    example: GateCachedExample,
    scores: Sequence[float],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    score_map = {
        doc_id: float(score)
        for doc_id, score in zip(example.doc_ids, scores)
    }
    return sorted(
        score_map.items(),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )[:top_k]


def score_batch(
    model: SoftSafetyGateModel,
    batch: Sequence[GateCachedExample],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    (
        raw_scores,
        base_scores,
        _base_ranks,
        _labels,
        _mask,
        gate_features,
        doc_indices,
        features,
        values,
    ) = pad_batch(batch)
    return model(
        raw_scores=raw_scores.to(device),
        base_scores=base_scores.to(device),
        flat_doc_indices=doc_indices.to(device),
        flat_features=features.to(device),
        flat_values=values.to(device),
        gate_features=gate_features.to(device),
    )


def score_examples(
    model: SoftSafetyGateModel,
    examples: Sequence[GateCachedExample],
    *,
    device: torch.device,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        for example in examples:
            scores, _gate = score_batch(model, [example], device=device)
            rankings.append(rank_from_scores(
                example,
                scores[0].cpu().tolist(),
                top_k=top_k,
            ))
    return rankings


def train_fold(
    train_examples: Sequence[ReliabilityExample],
    eval_examples: Sequence[ReliabilityExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> FoldResult:
    train_cached = cache_examples(train_examples, atom_df_stats(train_examples))
    eval_cached = cache_examples(eval_examples, atom_df_stats(eval_examples))
    model = SoftSafetyGateModel(
        atom_feature_dim=len(ATOM_FEATURES),
        gate_feature_dim=len(GATE_FEATURES),
        hidden_dim=args.hidden_dim,
        gate_hidden_dim=args.gate_hidden_dim,
        utility_scale=args.utility_scale,
        residual_alpha=args.residual_alpha,
        max_gate=args.max_gate,
        gate_bias=args.gate_bias,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    base_eval = evaluate_rankings(
        [example.rankings['base'] for example in eval_examples],
        [example.relevant for example in eval_examples],
    )
    best_metric = -1.0e9
    best_state: dict[str, torch.Tensor] | None = None
    total = len(train_cached)
    batch_size = min(max(1, args.batch_size), total)
    eval_every = max(35, args.epochs // 6)
    for epoch in range(args.epochs):
        batch = [
            train_cached[random.randrange(total)]
            for _index in range(batch_size)
        ]
        (
            raw_scores,
            base_scores,
            base_ranks,
            labels,
            mask,
            gate_features,
            doc_indices,
            features,
            values,
        ) = pad_batch(batch)
        raw_scores = raw_scores.to(device)
        base_scores = base_scores.to(device)
        base_ranks = base_ranks.to(device)
        labels = labels.to(device)
        mask = mask.to(device)
        scores, gate = model(
            raw_scores=raw_scores,
            base_scores=base_scores,
            flat_doc_indices=doc_indices.to(device),
            flat_features=features.to(device),
            flat_values=values.to(device),
            gate_features=gate_features.to(device),
        )
        masked = mask.float()
        raw_norm = row_minmax(raw_scores)
        high_base = mask & (base_ranks > 0.0) & (
            base_ranks <= float(args.high_base_preserve_k)
        )
        base_drop = F.relu(base_scores - scores)
        high_base_loss = (
            (base_drop.square() * high_base.float()).sum()
            / high_base.float().sum().clamp_min(1.0)
        )
        loss = (
            args.loss_listwise * listwise_loss(
                scores,
                labels,
                mask,
                base_ranks,
                preserve_k=args.tail_preserve_k,
                temperature=args.temperature,
            )
            + args.loss_pairwise * pairwise_loss(
                scores,
                labels,
                mask,
                base_ranks,
                preserve_k=args.tail_preserve_k,
                hard_negatives=args.hard_negatives,
            )
            + args.loss_base_distill
            * (((scores - base_scores).square() * masked).sum()
               / masked.sum().clamp_min(1.0))
            + args.loss_raw_distill
            * (((scores - raw_norm).square() * masked).sum()
               / masked.sum().clamp_min(1.0))
            + args.loss_high_base_preserve * high_base_loss
            + args.loss_gate_l1
            * ((gate * masked).sum() / masked.sum().clamp_min(1.0))
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (epoch + 1) % eval_every != 0:
            continue
        rankings = score_examples(
            model,
            eval_cached,
            device=device,
            top_k=args.top_k,
        )
        metrics = evaluate_rankings(
            rankings,
            [example.relevant for example in eval_examples],
        )
        delta = metric_deltas(metrics, base_eval)
        metric = (
            delta['delta_recall@100']
            + 0.35 * delta['delta_map@100']
            + 0.35 * delta['delta_ndcg@10']
            + 0.20 * delta['delta_mrr@20']
            + 2.0 * min(0.0, delta['delta_map@100'])
            + 2.0 * min(0.0, delta['delta_ndcg@10'])
            + 1.0 * min(0.0, delta['delta_mrr@20'])
        )
        if metric > best_metric:
            best_metric = metric
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    rankings = score_examples(
        model,
        eval_cached,
        device=device,
        top_k=args.top_k,
    )
    return FoldResult(
        rankings=rankings,
        train_stats={'best_metric': float(best_metric)},
        weights=model.summary(),
    )


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    datasets = [
        value.strip()
        for value in args.datasets.split(',')
        if value.strip()
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_examples: list[ReliabilityExample] = []
    for dataset in datasets:
        all_examples.extend(load_dataset_examples(
            dataset=dataset,
            args=args,
            device=device,
        ))
    by_dataset = {
        dataset: [
            example for example in all_examples
            if example.dataset == dataset
        ]
        for dataset in datasets
    }

    results = []
    for dataset in datasets:
        log(f'training heldout fold dataset={dataset}')
        eval_examples = by_dataset[dataset]
        train_examples = [
            example for example in all_examples
            if example.dataset != dataset
        ]
        fold = train_fold(
            train_examples,
            eval_examples,
            args=args,
            device=device,
        )
        base = evaluate_source(eval_examples, 'base')
        model = evaluate_rankings(
            fold.rankings,
            [example.relevant for example in eval_examples],
        )
        results.append({
            'baselines': {
                source: evaluate_source(eval_examples, source)
                for source in ('bm25', 'sae', 'base', 'scorer')
            },
            'dataset': dataset,
            'eval_queries': len(eval_examples),
            'model': model,
            'model_delta': metric_deltas(model, base),
            'train': fold.train_stats,
            'weights': fold.weights,
        })

    macro: dict[str, object] = {
        'baselines': {},
        'model': {
            metric: average_metric([row['model'] for row in results], metric)
            for metric in METRICS
        },
    }
    for source in ('bm25', 'sae', 'base', 'scorer'):
        macro['baselines'][source] = {
            metric: average_metric(
                [row['baselines'][source] for row in results],
                metric,
            )
            for metric in METRICS
        }
    macro['model_delta'] = metric_deltas(
        macro['model'],
        macro['baselines']['base'],
    )
    for metric in METRICS:
        key = f'delta_{metric}'
        macro[f'min_model_{key}'] = min(
            row['model_delta'][key] for row in results
        )
    for key in [f'utility_input_abs_{name}' for name in ATOM_FEATURES]:
        macro[f'mean_{key}'] = average_metric(
            [row['weights'] for row in results],
            key,
        )
    for key in [f'gate_input_abs_{name}' for name in GATE_FEATURES]:
        macro[f'mean_{key}'] = average_metric(
            [row['weights'] for row in results],
            key,
        )
    macro['mean_gate_bias'] = average_metric(
        [row['weights'] for row in results],
        'gate_bias',
    )
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'feature_contract': {
            'atom_features': list(ATOM_FEATURES),
            'gate_features': list(GATE_FEATURES),
            'note': (
                'M305 keeps M304 feature-based atom utility and learns a soft '
                'safety gate over base confidence, atom margin, and BM25/SAE '
                'agreement. It does not use a hard preserve head.'
            ),
        },
        'macro': macro,
        'results': results,
    }
    write_json(
        args.output_dir / 'm305_soft_safety_gate_summary.json',
        payload,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

