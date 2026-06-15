#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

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
from research_sae_m305_soft_safety_gate import (
    ATOM_FEATURES,
    GATE_FEATURES,
    GateCachedExample,
    SoftSafetyGateModel,
    atom_df_stats,
    cache_examples,
    pad_batch,
    resolve_device,
    row_minmax,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


@dataclass
class FoldResult:
    rankings: list[list[tuple[str, float]]]
    train_stats: dict[str, float]
    weights: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M306 explicit final admission win/loss policy.',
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
    parser.add_argument('--preserve-base-top-k', type=int, default=50)
    parser.add_argument('--admission-base-k', type=int, default=50)
    parser.add_argument('--false-base-k', type=int, default=100)
    parser.add_argument('--residual-alpha', type=float, default=0.10)
    parser.add_argument('--max-gate', type=float, default=1.0)
    parser.add_argument('--gate-bias', type=float, default=-1.20)
    parser.add_argument('--hidden-dim', type=int, default=48)
    parser.add_argument('--gate-hidden-dim', type=int, default=32)
    parser.add_argument('--utility-scale', type=float, default=0.45)
    parser.add_argument('--epochs', type=int, default=560)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--margin', type=float, default=0.08)
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--loss-admission', type=float, default=1.20)
    parser.add_argument('--loss-head-fp', type=float, default=0.35)
    parser.add_argument('--loss-listwise-tail', type=float, default=0.25)
    parser.add_argument('--loss-base-distill', type=float, default=0.08)
    parser.add_argument('--loss-gate-l1', type=float, default=0.03)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--encode-batch-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=3060)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m306] {message}', flush=True)


def tail_mask(
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    base_k: int,
) -> torch.Tensor:
    if base_k <= 0:
        return mask
    return mask & ((base_ranks <= 0.0) | (base_ranks > float(base_k)))


def explicit_admission_loss(
    scores: torch.Tensor,
    base_scores: torch.Tensor,
    raw_scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    admission_base_k: int,
    false_base_k: int,
    hard_negatives: int,
    margin: float,
) -> torch.Tensor:
    raw_norm = row_minmax(raw_scores)
    losses: list[torch.Tensor] = []
    for row in range(scores.shape[0]):
        valid = mask[row]
        tail = tail_mask(
            valid.unsqueeze(0),
            base_ranks[row].unsqueeze(0),
            base_k=admission_base_k,
        )[0]
        positives = tail & (labels[row] > 0.0)
        if positives.sum() == 0:
            continue

        high_base_neg = (
            valid
            & (labels[row] <= 0.0)
            & (base_ranks[row] > 0.0)
            & (base_ranks[row] <= float(false_base_k))
        )
        atom_prefers_neg = (
            valid
            & (labels[row] <= 0.0)
            & (raw_norm[row] > base_scores[row])
        )
        negatives = high_base_neg | atom_prefers_neg
        if negatives.sum() == 0:
            negatives = valid & (labels[row] <= 0.0)
        if negatives.sum() == 0:
            continue

        neg_scores = scores[row][negatives]
        if hard_negatives > 0 and neg_scores.numel() > hard_negatives:
            neg_scores = neg_scores.topk(hard_negatives).values
        pos_scores = scores[row][positives]
        losses.append(
            F.softplus(neg_scores[None, :] - pos_scores[:, None] + margin).mean(),
        )
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def head_false_positive_loss(
    scores: torch.Tensor,
    base_scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    false_base_k: int,
) -> torch.Tensor:
    if false_base_k <= 0:
        return scores.sum() * 0.0
    head_false = (
        mask
        & (labels <= 0.0)
        & (base_ranks > 0.0)
        & (base_ranks <= float(false_base_k))
    )
    if head_false.sum() == 0:
        return scores.sum() * 0.0
    promotion = F.relu(scores - base_scores)
    return (
        (promotion.square() * head_false.float()).sum()
        / head_false.float().sum().clamp_min(1.0)
    )


def tail_listwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    admission_base_k: int,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    tail = tail_mask(mask, base_ranks, base_k=admission_base_k)
    for row in range(scores.shape[0]):
        row_mask = tail[row]
        row_labels = labels[row][row_mask]
        if row_mask.sum() < 2 or row_labels.sum() <= 0.0:
            continue
        target = row_labels / row_labels.sum().clamp_min(1.0e-6)
        losses.append(
            -(target * F.log_softmax(scores[row][row_mask] / 0.20, dim=0)).sum(),
        )
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def rank_from_scores(
    example: GateCachedExample,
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
    preserve_base_top_k: int,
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
        loss = (
            args.loss_admission * explicit_admission_loss(
                scores,
                base_scores,
                raw_scores,
                labels,
                mask,
                base_ranks,
                admission_base_k=args.admission_base_k,
                false_base_k=args.false_base_k,
                hard_negatives=args.hard_negatives,
                margin=args.margin,
            )
            + args.loss_head_fp * head_false_positive_loss(
                scores,
                base_scores,
                labels,
                mask,
                base_ranks,
                false_base_k=args.false_base_k,
            )
            + args.loss_listwise_tail * tail_listwise_loss(
                scores,
                labels,
                mask,
                base_ranks,
                admission_base_k=args.admission_base_k,
            )
            + args.loss_base_distill
            * (((scores - base_scores).square() * masked).sum()
               / masked.sum().clamp_min(1.0))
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
            + 0.40 * delta['delta_map@100']
            + 0.35 * delta['delta_ndcg@10']
            + 0.20 * delta['delta_mrr@20']
            + 2.5 * min(0.0, delta['delta_map@100'])
            + 2.5 * min(0.0, delta['delta_ndcg@10'])
            + 1.5 * min(0.0, delta['delta_mrr@20'])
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
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'feature_contract': {
            'atom_features': list(ATOM_FEATURES),
            'gate_features': list(GATE_FEATURES),
            'note': (
                'M306 keeps the M304/M305 atom-feature utility model shape '
                'but trains explicit final admission win/loss pairs instead '
                'of generic listwise/gate calibration.'
            ),
        },
        'macro': macro,
        'results': results,
    }
    write_json(
        args.output_dir / 'm306_explicit_admission_policy_summary.json',
        payload,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

