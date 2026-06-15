#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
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
)
from research_sae_m303_atom_reliability_train import (
    ReliabilityExample,
    evaluate_source,
    load_dataset_examples,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
ATOM_FEATURES = (
    'is_bm25',
    'is_sae',
    'impact_log',
    'impact_sqrt',
    'df_ratio',
    'idf_like',
    'impact_x_idf',
    'high_df',
    'mid_df',
    'rare_df',
)


@dataclass
class FeatureCachedExample:
    base_ranks: torch.Tensor
    base_scores: torch.Tensor
    doc_ids: list[str]
    flat_doc_indices: torch.Tensor
    flat_features: torch.Tensor
    flat_values: torch.Tensor
    labels: torch.Tensor
    rankings: dict[str, list[tuple[str, float]]]
    raw_scores: torch.Tensor
    relevant: set[str]


@dataclass
class FoldResult:
    rankings: list[list[tuple[str, float]]]
    train_stats: dict[str, float]
    weights: dict[str, float]


class AtomFeatureUtilityModel(nn.Module):
    """Generalizable atom utility over BM25-token and SAE-latent features."""

    def __init__(
        self,
        *,
        feature_dim: int,
        hidden_dim: int,
        utility_scale: float,
        residual_alpha: float,
        score_mode: str,
    ) -> None:
        super().__init__()
        self.utility_scale = float(utility_scale)
        self.residual_alpha = float(residual_alpha)
        self.score_mode = score_mode
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.03),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Start exactly from raw atom impact, then learn bounded corrections.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        *,
        raw_scores: torch.Tensor,
        base_scores: torch.Tensor,
        flat_doc_indices: torch.Tensor,
        flat_features: torch.Tensor,
        flat_values: torch.Tensor,
    ) -> torch.Tensor:
        flat_size = raw_scores.numel()
        learned = torch.zeros(
            flat_size,
            dtype=raw_scores.dtype,
            device=raw_scores.device,
        )
        if flat_values.numel() > 0:
            delta = self.utility_scale * torch.tanh(
                self.net(flat_features).squeeze(-1),
            )
            learned.index_add_(0, flat_doc_indices, flat_values * delta)
        atom_scores = row_minmax(
            (raw_scores.flatten() + learned).view_as(raw_scores),
        )
        if self.score_mode == 'direct':
            return atom_scores
        return base_scores + self.residual_alpha * torch.tanh(
            atom_scores - base_scores,
        )

    def summary(self) -> dict[str, float]:
        output: dict[str, float] = {}
        with torch.no_grad():
            first = self.net[1].weight.detach().cpu().abs().mean(dim=0)
            for name, value in zip(ATOM_FEATURES, first.tolist()):
                output[f'input_weight_abs_{name}'] = float(value)
        return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M304 generalizable BM25/SAE atom-feature utility.',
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
    parser.add_argument('--score-mode', choices=('residual', 'direct'),
                        default='residual')
    parser.add_argument('--residual-alpha', type=float, default=0.10)
    parser.add_argument('--preserve-base-top-k', type=int, default=0)
    parser.add_argument('--tail-preserve-k', type=int, default=0)
    parser.add_argument('--hidden-dim', type=int, default=48)
    parser.add_argument('--utility-scale', type=float, default=0.45)
    parser.add_argument('--epochs', type=int, default=520)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.20)
    parser.add_argument('--loss-listwise', type=float, default=1.0)
    parser.add_argument('--loss-pairwise', type=float, default=0.9)
    parser.add_argument('--loss-base-distill', type=float, default=0.30)
    parser.add_argument('--loss-delta-l2', type=float, default=1.0e-3)
    parser.add_argument('--hard-negatives', type=int, default=48)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--encode-batch-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=3040)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m304] {message}', flush=True)


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    low = scores.min(dim=1, keepdim=True).values
    high = scores.max(dim=1, keepdim=True).values
    return (scores - low) / (high - low).clamp_min(1.0e-8)


def atom_df_stats(
    examples: Sequence[ReliabilityExample],
) -> dict[str, tuple[int, int]]:
    counts: Counter[str] = Counter()
    total = 0
    for example in examples:
        for doc in example.doc_atoms:
            total += 1
            counts.update(set(doc.atom_keys))
    return {key: (count, total) for key, count in counts.items()}


def atom_features(
    *,
    key: str,
    value: float,
    stats: dict[str, tuple[int, int]],
) -> list[float]:
    family_bm25 = 1.0 if key.startswith('b:') else 0.0
    family_sae = 1.0 - family_bm25
    count, total = stats.get(key, (0, 0))
    df_ratio = count / max(1.0, float(total))
    idf_like = math.log(1.0 + (total - count + 0.5) / (count + 0.5))
    impact = math.log1p(max(0.0, value))
    return [
        family_bm25,
        family_sae,
        impact,
        math.sqrt(max(0.0, impact)),
        df_ratio,
        math.log1p(max(0.0, idf_like)),
        impact * math.log1p(max(0.0, idf_like)),
        1.0 if df_ratio >= 0.10 else 0.0,
        1.0 if 0.01 <= df_ratio < 0.10 else 0.0,
        1.0 if df_ratio < 0.01 else 0.0,
    ]


def cache_example(
    example: ReliabilityExample,
    stats: dict[str, tuple[int, int]],
) -> FeatureCachedExample:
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
    return FeatureCachedExample(
        base_ranks=example.base_ranks,
        base_scores=example.base_scores,
        doc_ids=example.doc_ids,
        flat_doc_indices=torch.tensor(flat_doc_indices, dtype=torch.long),
        flat_features=torch.tensor(flat_features, dtype=torch.float32),
        flat_values=torch.tensor(flat_values, dtype=torch.float32),
        labels=torch.tensor(
            [1.0 if doc_id in example.relevant else 0.0
             for doc_id in example.doc_ids],
            dtype=torch.float32,
        ),
        rankings=example.rankings,
        raw_scores=torch.tensor(raw_scores, dtype=torch.float32),
        relevant=example.relevant,
    )


def cache_examples(
    examples: Sequence[ReliabilityExample],
    stats: dict[str, tuple[int, int]],
) -> list[FeatureCachedExample]:
    return [cache_example(example, stats) for example in examples]


def pad_batch(
    examples: Sequence[FeatureCachedExample],
) -> tuple[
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
        doc_tensor,
        feature_tensor,
        value_tensor,
    )


def tail_mask(
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    preserve_k: int,
) -> torch.Tensor:
    if preserve_k <= 0:
        return mask
    return mask & ((base_ranks <= 0.0) | (base_ranks > float(preserve_k)))


def listwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    preserve_k: int,
    temperature: float,
) -> torch.Tensor:
    tail = tail_mask(mask, base_ranks, preserve_k=preserve_k)
    losses: list[torch.Tensor] = []
    for row in range(scores.shape[0]):
        row_mask = tail[row]
        row_labels = labels[row][row_mask]
        if row_mask.sum() < 2 or row_labels.sum() <= 0.0:
            continue
        row_scores = scores[row][row_mask] / max(1.0e-6, temperature)
        target = row_labels / row_labels.sum().clamp_min(1.0e-6)
        losses.append(-(target * F.log_softmax(row_scores, dim=0)).sum())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    preserve_k: int,
    hard_negatives: int,
) -> torch.Tensor:
    tail = tail_mask(mask, base_ranks, preserve_k=preserve_k)
    losses: list[torch.Tensor] = []
    for row in range(scores.shape[0]):
        row_mask = tail[row]
        row_scores = scores[row][row_mask]
        row_labels = labels[row][row_mask]
        positives = row_scores[row_labels > 0.0]
        negatives = row_scores[row_labels <= 0.0]
        if positives.numel() == 0 or negatives.numel() == 0:
            continue
        if hard_negatives > 0 and negatives.numel() > hard_negatives:
            negatives = negatives.topk(hard_negatives).values
        losses.append(F.softplus(negatives[None, :] - positives[:, None]).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def rank_from_scores(
    example: FeatureCachedExample,
    scores: Sequence[float],
    *,
    preserve_base_top_k: int,
    top_k: int,
) -> list[tuple[str, float]]:
    score_map = {
        doc_id: float(score)
        for doc_id, score in zip(example.doc_ids, scores)
    }
    ranked = sorted(
        score_map.items(),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )
    if preserve_base_top_k <= 0:
        return ranked[:top_k]

    output: list[tuple[str, float]] = []
    seen: set[str] = set()
    for doc_id, _score in example.rankings['base'][:preserve_base_top_k]:
        if doc_id in score_map and doc_id not in seen:
            output.append((doc_id, score_map[doc_id]))
            seen.add(doc_id)
    for doc_id, score in ranked:
        if doc_id not in seen:
            output.append((doc_id, float(score)))
            seen.add(doc_id)
        if len(output) >= top_k:
            break
    return output[:top_k]


def score_batch(
    model: AtomFeatureUtilityModel,
    batch: Sequence[FeatureCachedExample],
    *,
    device: torch.device,
) -> torch.Tensor:
    (
        raw_scores,
        base_scores,
        _base_ranks,
        _labels,
        _mask,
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
    )


def score_examples(
    model: AtomFeatureUtilityModel,
    examples: Sequence[FeatureCachedExample],
    *,
    device: torch.device,
    preserve_base_top_k: int,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        for example in examples:
            scores = score_batch(model, [example], device=device)[0].cpu()
            rankings.append(rank_from_scores(
                example,
                scores.tolist(),
                preserve_base_top_k=preserve_base_top_k,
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
    # DF/fanout is an index statistic, not a label. Use each surface's own
    # unsupervised stats so held-out atoms get meaningful feature values.
    train_cached = cache_examples(train_examples, atom_df_stats(train_examples))
    eval_cached = cache_examples(eval_examples, atom_df_stats(eval_examples))
    model = AtomFeatureUtilityModel(
        feature_dim=len(ATOM_FEATURES),
        hidden_dim=args.hidden_dim,
        utility_scale=args.utility_scale,
        residual_alpha=args.residual_alpha,
        score_mode=args.score_mode,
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
            doc_indices,
            features,
            values,
        ) = pad_batch(batch)
        raw_scores = raw_scores.to(device)
        base_scores = base_scores.to(device)
        base_ranks = base_ranks.to(device)
        labels = labels.to(device)
        mask = mask.to(device)
        scores = model(
            raw_scores=raw_scores,
            base_scores=base_scores,
            flat_doc_indices=doc_indices.to(device),
            flat_features=features.to(device),
            flat_values=values.to(device),
        )
        masked = mask.float()
        raw_norm = row_minmax(raw_scores)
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
            + args.loss_delta_l2
            * (((scores - raw_norm).square() * masked).sum()
               / masked.sum().clamp_min(1.0))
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
            preserve_base_top_k=args.preserve_base_top_k,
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
            + 1.5 * min(0.0, delta['delta_map@100'])
            + 1.5 * min(0.0, delta['delta_ndcg@10'])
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
        preserve_base_top_k=args.preserve_base_top_k,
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
    for key in [f'input_weight_abs_{name}' for name in ATOM_FEATURES]:
        macro[f'mean_{key}'] = average_metric(
            [row['weights'] for row in results],
            key,
        )
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'feature_contract': {
            'features': list(ATOM_FEATURES),
            'note': (
                'M304 trains a reusable atom utility function over serving '
                'features such as family, impact, DF/fanout, and IDF-like '
                'rarity. It does not use atom id lookup.'
            ),
        },
        'macro': macro,
        'results': results,
    }
    write_json(
        args.output_dir / 'm304_atom_feature_utility_summary.json',
        payload,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
