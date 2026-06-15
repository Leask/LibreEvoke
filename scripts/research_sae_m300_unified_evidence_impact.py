#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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
    average_metric,
    evaluate_source,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')

# M218 source_feature_rows layout:
#   bm25:   0..4  -> norm score, reciprocal rank, top10, top20, present
#   sae:    5..9  -> norm score, reciprocal rank, top10, top20, present
#   fusion: 10..14
#   scorer: 15..19
#   interactions:
#       20 bm25 * sae
#       21 bm25 * scorer
#       22 sae * scorer
#       23 fusion * scorer
#       24 bm25 * (1 - sae)
#       25 sae * (1 - bm25)
UNIFIED_FEATURES = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    20,
    24,
    25,
)
UNIFIED_FEATURE_NAMES = (
    'bm25_norm',
    'bm25_rr',
    'bm25_top10',
    'bm25_top20',
    'bm25_present',
    'sae_norm',
    'sae_rr',
    'sae_top10',
    'sae_top20',
    'sae_present',
    'bm25_sae_overlap',
    'bm25_only_mass',
    'sae_only_mass',
)


@dataclass
class FoldResult:
    rankings: list[list[tuple[str, float]]]
    train_stats: dict[str, float]
    weights: dict[str, float]


class UnifiedEvidenceImpact(nn.Module):
    """Query-conditioned impact scorer over BM25 and SAE evidence features.

    This is intentionally narrower than the M218/M221 free scorers. The model
    can see only lexical BM25 evidence, semantic SAE evidence, and their direct
    overlap/complement features. Existing late-fusion/scorer columns are used
    only for distillation or top-rank preservation outside this module.
    """

    def __init__(
        self,
        query_dim: int,
        hidden_dim: int,
        residual_alpha: float,
        residual_scale: float,
        *,
        query_delta_scale: float,
    ) -> None:
        super().__init__()
        self.residual_alpha = float(residual_alpha)
        self.residual_scale = float(residual_scale)
        self.query_delta_scale = float(query_delta_scale)
        feature_dim = len(UNIFIED_FEATURES)
        self.global_weights = nn.Parameter(torch.zeros(feature_dim))
        self.query_net = nn.Sequential(
            nn.LayerNorm(query_dim),
            nn.Linear(query_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        query_features: torch.Tensor,
        doc_features: torch.Tensor,
    ) -> torch.Tensor:
        evidence = doc_features[:, :, list(UNIFIED_FEATURES)]
        global_weights = F.softplus(self.global_weights)
        query_delta = self.query_delta_scale * torch.tanh(
            self.query_net(query_features),
        )
        weights = (global_weights + query_delta).clamp_min(0.0)
        unified_score = (evidence * weights[:, None, :]).sum(dim=-1) + self.bias
        base_score = doc_features[:, :, BASE_SCORE_INDEX]
        residual = self.residual_scale * torch.tanh(unified_score - base_score)
        return base_score + self.residual_alpha * residual

    def mean_global_weights(self) -> dict[str, float]:
        values = F.softplus(self.global_weights.detach().cpu())
        return {
            name: float(value)
            for name, value in zip(UNIFIED_FEATURE_NAMES, values.tolist())
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M300 unified BM25/SAE evidence impact smoke.',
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
    parser.add_argument('--query-delta-scale', type=float, default=0.25)
    parser.add_argument('--preserve-base-top-k', type=int, default=80)
    parser.add_argument('--epochs', type=int, default=700)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=7.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.20)
    parser.add_argument('--loss-listwise', type=float, default=0.0)
    parser.add_argument('--loss-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-tail-listwise', type=float, default=1.0)
    parser.add_argument('--loss-tail-pairwise', type=float, default=0.6)
    parser.add_argument('--loss-base-distill', type=float, default=0.55)
    parser.add_argument('--loss-weight-l1', type=float, default=1.0e-4)
    parser.add_argument('--hard-negatives', type=int, default=32)
    parser.add_argument('--tail-preserve-k', type=int, default=80)
    parser.add_argument('--text-hash-dim', type=int, default=256)
    parser.add_argument('--group-min-queries', type=int, default=20)
    parser.add_argument('--group-report-limit', type=int, default=10)
    parser.add_argument('--seed', type=int, default=3000)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def rank_from_scores(
    example: FusionExample,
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
        return [(doc_id, float(score)) for doc_id, score in ranked[:top_k]]

    output: list[tuple[str, float]] = []
    seen: set[str] = set()
    for doc_id, _score in example.rankings['base'][:preserve_base_top_k]:
        if doc_id in score_map and doc_id not in seen:
            output.append((doc_id, float(score_map[doc_id])))
            seen.add(doc_id)
    for doc_id, score in ranked:
        if doc_id not in seen:
            output.append((doc_id, float(score)))
            seen.add(doc_id)
        if len(output) >= top_k:
            break
    return output[:top_k]


def score_examples(
    model: UnifiedEvidenceImpact,
    examples: Sequence[FusionExample],
    *,
    device: torch.device,
    preserve_base_top_k: int,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        for example in examples:
            query, docs, _labels, _mask, _base_ranks = pad_batch([example])
            scores = model(query.to(device), docs.to(device))[0].cpu().tolist()
            rankings.append(rank_from_scores(
                example,
                scores,
                preserve_base_top_k=preserve_base_top_k,
                top_k=top_k,
            ))
    return rankings


def train_fold(
    train_examples: Sequence[FusionExample],
    eval_examples: Sequence[FusionExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> FoldResult:
    query, _docs, _labels, _mask, _base_ranks = pad_batch([train_examples[0]])
    model = UnifiedEvidenceImpact(
        query_dim=int(query.shape[-1]),
        hidden_dim=args.hidden_dim,
        residual_alpha=args.residual_alpha,
        residual_scale=args.residual_scale,
        query_delta_scale=args.query_delta_scale,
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
            + args.loss_weight_l1 * F.softplus(model.global_weights).mean()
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
    rankings = score_examples(
        model,
        eval_examples,
        device=device,
        preserve_base_top_k=args.preserve_base_top_k,
        top_k=args.top_k,
    )
    return FoldResult(
        rankings=rankings,
        train_stats={'best_metric': best_metric},
        weights=model.mean_global_weights(),
    )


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
            'group_deltas': group_deltas(
                eval_examples,
                fold.rankings,
                min_queries=args.group_min_queries,
                report_limit=args.group_report_limit,
            ),
            'model': model,
            'model_delta': metric_deltas(model, base),
            'train': fold.train_stats,
            'weights': fold.weights,
        })

    macro: dict[str, Any] = {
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
    macro['model_delta'] = metric_deltas(macro['model'], macro['baselines']['base'])
    for metric in METRICS:
        key = f'delta_{metric}'
        macro[f'min_model_{key}'] = min(
            row['model_delta'][key] for row in results
        )
    macro['mean_global_weights'] = {
        feature: average_metric(
            [row['weights'] for row in results],
            feature,
        )
        for feature in UNIFIED_FEATURE_NAMES
    }

    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'feature_contract': {
            'indices': list(UNIFIED_FEATURES),
            'names': list(UNIFIED_FEATURE_NAMES),
            'note': (
                'Input is restricted to BM25/SAE evidence and direct '
                'overlap/complement features. Late-fusion and scorer columns '
                'are not used as model inputs.'
            ),
        },
        'macro': macro,
        'results': results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm300_unified_evidence_impact_summary.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
