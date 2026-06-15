#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings
from research_sae_m213_alpha_gate import (
    DEFAULT_RANKINGS_ROOT,
    ap_at,
    ndcg_at,
    recall_at,
    rr_at,
)
from research_sae_m217_adaptive_policy_gate import (
    DEFAULT_BLEND_ROOT_10DS,
    metric_deltas,
)
from research_sae_m218_adaptive_fusion_scorer import (
    FusionExample,
    group_deltas,
    listwise_loss,
    load_examples,
    pairwise_loss,
    pad_batch,
    source_distill_loss,
    tail_listwise_loss,
    tail_pairwise_loss,
)
from research_sae_m221_bounded_calibrator import (
    BASE_SCORE_INDEX,
    BoundedCalibrator,
    average_metric,
    evaluate_source,
    score_examples,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M222 calibrated tail admission with group safety.',
    )
    parser.add_argument('--rankings-root', type=Path, default=DEFAULT_RANKINGS_ROOT)
    parser.add_argument('--blend-root', type=Path, default=DEFAULT_BLEND_ROOT_10DS)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact,arguana,scidocs,fiqa,trec-covid,'
        'webis-touche2020,cqadupstack,quora,nq',
    )
    parser.add_argument('--candidate-k', type=int, default=240)
    parser.add_argument('--source-top-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--residual-alpha', type=float, default=0.10)
    parser.add_argument('--residual-scale', type=float, default=1.0)
    parser.add_argument('--preserve-base-top-k', type=int, default=80)
    parser.add_argument('--epochs', type=int, default=700)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=6.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.20)
    parser.add_argument('--loss-listwise', type=float, default=0.0)
    parser.add_argument('--loss-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-tail-listwise', type=float, default=1.0)
    parser.add_argument('--loss-tail-pairwise', type=float, default=0.6)
    parser.add_argument('--loss-base-distill', type=float, default=0.55)
    parser.add_argument('--hard-negatives', type=int, default=32)
    parser.add_argument('--tail-preserve-k', type=int, default=80)
    parser.add_argument('--text-hash-dim', type=int, default=256)
    parser.add_argument('--group-min-queries', type=int, default=20)
    parser.add_argument('--group-report-limit', type=int, default=10)
    parser.add_argument('--group-floor', type=float, default=0.0)
    parser.add_argument('--unknown-group-policy', choices=('allow', 'block'), default='block')
    parser.add_argument('--utility-recall', type=float, default=1.0)
    parser.add_argument('--utility-map', type=float, default=0.25)
    parser.add_argument('--utility-ndcg', type=float, default=0.25)
    parser.add_argument('--utility-mrr', type=float, default=0.10)
    parser.add_argument('--seed', type=int, default=2220)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def ranking_utility(
    ranking: Sequence[tuple[str, float]],
    relevant: set[str],
    *,
    args: argparse.Namespace,
) -> float:
    return (
        args.utility_recall * recall_at(ranking, relevant, 100)
        + args.utility_map * ap_at(ranking, relevant, 100)
        + args.utility_ndcg * ndcg_at(ranking, relevant, 10)
        + args.utility_mrr * rr_at(ranking, relevant, 20)
    )


def train_calibrator(
    train_examples: Sequence[FusionExample],
    eval_examples: Sequence[FusionExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[BoundedCalibrator, dict[str, float]]:
    query, docs, _labels, _mask, _base_ranks = pad_batch([train_examples[0]])
    model = BoundedCalibrator(
        query_dim=int(query.shape[-1]),
        doc_dim=int(docs.shape[-1]),
        hidden_dim=args.hidden_dim,
        residual_alpha=args.residual_alpha,
        residual_scale=args.residual_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_metric = -1.0e9
    total = len(train_examples)
    batch_size = min(max(1, args.batch_size), total)
    base_eval = evaluate_source(eval_examples, 'base')
    for epoch in range(args.epochs):
        batch = [
            train_examples[random.randrange(total)]
            for _ in range(batch_size)
        ]
        query, docs, labels, mask, base_ranks = pad_batch(batch)
        query = query.to(device)
        docs = docs.to(device)
        labels = labels.to(device)
        mask = mask.to(device)
        base_ranks = base_ranks.to(device)
        scores = model(query, docs)
        loss = (
            args.loss_listwise * listwise_loss(
                scores,
                labels,
                mask,
                temperature=args.temperature,
            )
            + args.loss_pairwise * pairwise_loss(
                scores,
                labels,
                mask,
                hard_negatives=args.hard_negatives,
            )
            + args.loss_tail_listwise * tail_listwise_loss(
                scores,
                docs,
                labels,
                mask,
                base_ranks,
                preserve_k=args.tail_preserve_k,
                tail_bm25_only_positive_weight=1.0,
                tail_sae_positive_weight=1.0,
                tail_scorer_positive_weight=1.0,
                temperature=args.temperature,
            )
            + args.loss_tail_pairwise * tail_pairwise_loss(
                scores,
                docs,
                labels,
                mask,
                base_ranks,
                hard_negatives=args.hard_negatives,
                preserve_k=args.tail_preserve_k,
                tail_bm25_only_positive_weight=1.0,
                tail_high_bm25_negative_weight=1.0,
                tail_sae_positive_weight=1.0,
                tail_scorer_positive_weight=1.0,
            )
            + args.loss_base_distill * source_distill_loss(
                scores,
                docs,
                mask,
                feature_index=BASE_SCORE_INDEX,
                temperature=max(0.05, args.temperature),
            )
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (epoch + 1) % max(50, args.epochs // 5) != 0:
            continue
        rankings = score_examples(
            model,
            eval_examples,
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
            + 0.25 * delta['delta_map@100']
            + 0.25 * min(0.0, delta['delta_ndcg@10'])
        )
        if metric > best_metric:
            best_metric = metric
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {'best_metric': best_metric}


def build_group_safety(
    examples: Sequence[FusionExample],
    calibrator_rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    args: argparse.Namespace,
) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for example, ranking in zip(examples, calibrator_rankings):
        base_utility = ranking_utility(
            example.rankings['base'],
            example.relevant,
            args=args,
        )
        calibrated_utility = ranking_utility(
            ranking,
            example.relevant,
            args=args,
        )
        delta = calibrated_utility - base_utility
        for group in example.groups:
            values.setdefault(group, []).append(delta)
    return {
        group: sum(group_values) / len(group_values)
        for group, group_values in values.items()
        if len(group_values) >= args.group_min_queries
    }


def apply_group_gate(
    examples: Sequence[FusionExample],
    calibrator_rankings: Sequence[Sequence[tuple[str, float]]],
    group_safety: dict[str, float],
    *,
    args: argparse.Namespace,
) -> tuple[list[list[tuple[str, float]]], dict[str, Any]]:
    output = []
    selected = 0
    blocked_by_group: dict[str, int] = {}
    for example, calibrated in zip(examples, calibrator_rankings):
        allowed = True
        for group in example.groups:
            value = group_safety.get(group)
            if value is None and args.unknown_group_policy == 'allow':
                continue
            if value is None or value < args.group_floor:
                allowed = False
                blocked_by_group[group] = blocked_by_group.get(group, 0) + 1
        if allowed:
            output.append(list(calibrated))
            selected += 1
        else:
            output.append(list(example.rankings['base']))
    return output, {
        'blocked_by_group': sorted(
            blocked_by_group.items(),
            key=lambda item: (-item[1], item[0]),
        )[:20],
        'selected': selected,
        'total': len(examples),
    }


def evaluate_fold(
    examples: Sequence[FusionExample],
    rankings: Sequence[Sequence[tuple[str, float]]],
) -> dict[str, float]:
    return evaluate_rankings(
        rankings,
        [example.relevant for example in examples],
    )


def average_metric(rows: Sequence[dict[str, float]], metric: str) -> float:
    if not rows:
        return 0.0
    return float(sum(row.get(metric, 0.0) for row in rows) / len(rows))


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    examples = load_examples(args)
    datasets = sorted({example.dataset for example in examples})
    by_dataset = {
        dataset: [example for example in examples if example.dataset == dataset]
        for dataset in datasets
    }
    results: list[dict[str, Any]] = []
    for dataset in datasets:
        eval_examples = by_dataset[dataset]
        train_examples = [
            example
            for example in examples
            if example.dataset != dataset
        ]
        model, train_stats = train_calibrator(
            train_examples,
            eval_examples,
            args=args,
            device=device,
        )
        train_rankings = score_examples(
            model,
            train_examples,
            device=device,
            preserve_base_top_k=args.preserve_base_top_k,
            top_k=args.top_k,
        )
        eval_rankings = score_examples(
            model,
            eval_examples,
            device=device,
            preserve_base_top_k=args.preserve_base_top_k,
            top_k=args.top_k,
        )
        group_safety = build_group_safety(
            train_examples,
            train_rankings,
            args=args,
        )
        gated_rankings, gate_stats = apply_group_gate(
            eval_examples,
            eval_rankings,
            group_safety,
            args=args,
        )
        base = evaluate_source(eval_examples, 'base')
        calibrator = evaluate_fold(eval_examples, eval_rankings)
        gated = evaluate_fold(eval_examples, gated_rankings)
        results.append({
            'baselines': {
                source: evaluate_source(eval_examples, source)
                for source in ('bm25', 'sae', 'base', 'scorer')
            },
            'calibrator': calibrator,
            'calibrator_delta': metric_deltas(calibrator, base),
            'dataset': dataset,
            'eval_queries': len(eval_examples),
            'gate_stats': gate_stats,
            'gated': gated,
            'gated_delta': metric_deltas(gated, base),
            'group_deltas': group_deltas(
                eval_examples,
                gated_rankings,
                min_queries=args.group_min_queries,
                report_limit=args.group_report_limit,
            ),
            'train': train_stats,
        })
    macro = {
        'baselines': {},
        'calibrator': {
            metric: average_metric(
                [row['calibrator'] for row in results],
                metric,
            )
            for metric in METRICS
        },
        'gated': {
            metric: average_metric([row['gated'] for row in results], metric)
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
    macro['calibrator_delta'] = metric_deltas(
        macro['calibrator'],
        macro['baselines']['base'],
    )
    macro['gated_delta'] = metric_deltas(
        macro['gated'],
        macro['baselines']['base'],
    )
    for metric in METRICS:
        key = f'delta_{metric}'
        macro[f'min_calibrator_{key}'] = min(
            row['calibrator_delta'][key] for row in results
        )
        macro[f'min_gated_{key}'] = min(
            row['gated_delta'][key] for row in results
        )
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'macro': macro,
        'results': results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm222_calibrated_tail_gate_summary.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
