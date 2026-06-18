#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Sequence

import torch
from torch import nn

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings
from research_sae_m307_eval_posting_scorer import load_eval_surface
from research_sae_m307_train_posting_scorer import (
    FEATURES,
    PostingExample,
    TrainResult,
    evaluate_source,
    head_false_positive_loss,
    init_clearml,
    listwise_loss,
    load_surface,
    log,
    metric_deltas,
    normalize_examples,
    pad_batch,
    pairwise_loss,
    rank_from_tensor,
    resolve_device,
)


BUCKETS = ('bm25_only', 'sae_only', 'overlap', 'neither')
HAS_BM25_INDEX = FEATURES.index('has_bm25')
HAS_SAE_INDEX = FEATURES.index('has_sae')
HAS_BOTH_INDEX = FEATURES.index('has_both')


class SourceBucketScorer(nn.Module):
    """Residual scorer with separate heads per posting-source bucket."""

    def __init__(
        self,
        *,
        feature_dim: int,
        hidden_dim: int,
        residual_alpha: float,
    ) -> None:
        super().__init__()
        self.residual_alpha = float(residual_alpha)
        self.trunk = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.04),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _bucket in BUCKETS],
        )
        self.bucket_bias = nn.Parameter(torch.zeros(len(BUCKETS)))
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def bucket_ids(self, features: torch.Tensor) -> torch.Tensor:
        has_bm25 = features[..., HAS_BM25_INDEX] > 0.5
        has_sae = features[..., HAS_SAE_INDEX] > 0.5
        has_both = features[..., HAS_BOTH_INDEX] > 0.5
        bucket_ids = torch.full(
            has_bm25.shape,
            fill_value=3,
            dtype=torch.long,
            device=features.device,
        )
        bucket_ids = torch.where(has_bm25 & ~has_sae, 0, bucket_ids)
        bucket_ids = torch.where(has_sae & ~has_bm25, 1, bucket_ids)
        bucket_ids = torch.where(has_both, 2, bucket_ids)
        return bucket_ids

    def forward(
        self,
        *,
        features: torch.Tensor,
        base_scores: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.trunk(features)
        all_deltas = torch.stack(
            [head(hidden).squeeze(-1) for head in self.heads],
            dim=-1,
        )
        bucket_ids = self.bucket_ids(features)
        deltas = all_deltas.gather(-1, bucket_ids.unsqueeze(-1)).squeeze(-1)
        deltas = deltas + self.bucket_bias[bucket_ids]
        scores = base_scores + self.residual_alpha * torch.tanh(deltas)
        return scores.masked_fill(~mask, -1.0e9)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M307 source-bucket posting scorer canary.',
    )
    parser.add_argument('--train-root', type=Path, required=True)
    parser.add_argument('--validation-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--extra-eval-root',
        action='append',
        default=[],
        help='Extra eval surface as name=/path/to/root.',
    )
    parser.add_argument('--hidden-dim', type=int, default=96)
    parser.add_argument('--epochs', type=int, default=360)
    parser.add_argument('--batch-size', type=int, default=40)
    parser.add_argument('--lr', type=float, default=6.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.22)
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--loss-listwise', type=float, default=1.0)
    parser.add_argument('--loss-pairwise', type=float, default=1.0)
    parser.add_argument('--loss-base-distill', type=float, default=0.08)
    parser.add_argument('--loss-head-fp', type=float, default=0.15)
    parser.add_argument('--residual-alpha', type=float, default=0.35)
    parser.add_argument('--eval-every', type=int, default=20)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=3072)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--clearml-project', default='ii42_sae/M307')
    parser.add_argument(
        '--clearml-task-name',
        default='ii42-m307-source-bucket-scorer',
    )
    parser.add_argument('--clearml-web-host', default='http://100.116.110.26:8080')
    parser.add_argument('--clearml-api-host', default='http://100.116.110.26:8008')
    parser.add_argument(
        '--clearml-files-host',
        default='http://100.116.110.26:8081',
    )
    parser.add_argument('--no-clearml', action='store_true')
    return parser.parse_args()


def score_examples(
    model: SourceBucketScorer,
    examples: Sequence[PostingExample],
    *,
    device: torch.device,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        for example in examples:
            features, _labels, base_scores, mask = pad_batch([example])
            scores = model(
                features=features.to(device),
                base_scores=base_scores.to(device),
                mask=mask.to(device),
            )[0].cpu()
            rankings.append(rank_from_tensor(example, scores, top_k=top_k))
    return rankings


def evaluate_model(
    model: SourceBucketScorer,
    examples: Sequence[PostingExample],
    *,
    device: torch.device,
    top_k: int,
) -> dict[str, float]:
    return evaluate_rankings(
        score_examples(model, examples, device=device, top_k=top_k),
        [example.relevant for example in examples],
    )


def train(
    model: SourceBucketScorer,
    train_examples: Sequence[PostingExample],
    validation_examples: Sequence[PostingExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> TrainResult:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    best_metric = -1.0e9
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] = {}
    total = len(train_examples)
    batch_size = min(max(1, args.batch_size), total)
    base_eval = evaluate_source(validation_examples, 'base', top_k=args.top_k)
    for epoch in range(args.epochs):
        batch = [
            train_examples[random.randrange(total)]
            for _index in range(batch_size)
        ]
        features, labels, base_scores, mask = pad_batch(batch)
        features = features.to(device)
        labels = labels.to(device)
        base_scores = base_scores.to(device)
        mask = mask.to(device)
        scores = model(
            features=features,
            base_scores=base_scores,
            mask=mask,
        )
        valid = mask.float()
        loss = (
            args.loss_listwise
            * listwise_loss(
                scores,
                labels,
                mask,
                temperature=args.temperature,
            )
            + args.loss_pairwise
            * pairwise_loss(
                scores,
                labels,
                mask,
                hard_negatives=args.hard_negatives,
            )
            + args.loss_base_distill
            * (((scores - base_scores).square() * valid).sum()
               / valid.sum().clamp_min(1.0))
            + args.loss_head_fp
            * head_false_positive_loss(
                scores,
                labels,
                mask,
                base_scores,
                top_k=50,
            )
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (epoch + 1) % args.eval_every != 0 and epoch + 1 != args.epochs:
            continue
        metrics = evaluate_model(
            model,
            validation_examples,
            device=device,
            top_k=args.top_k,
        )
        delta = metric_deltas(metrics, base_eval)
        metric = (
            delta['delta_recall@100']
            + 0.5 * delta['delta_map@100']
            + 0.5 * delta['delta_ndcg@10']
            + 0.25 * delta['delta_mrr@20']
            + 2.0 * min(0.0, delta['delta_map@100'])
            + 2.0 * min(0.0, delta['delta_ndcg@10'])
        )
        log(
            f'epoch={epoch + 1} metric={metric:.6f} '
            f"delta_recall={delta['delta_recall@100']:.6f} "
            f"delta_ndcg={delta['delta_ndcg@10']:.6f} "
            f"delta_map={delta['delta_map@100']:.6f}",
        )
        if metric > best_metric:
            best_metric = float(metric)
            best_epoch = epoch + 1
            best_metrics = metrics
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(
        best_epoch=best_epoch,
        best_metric=float(best_metric),
        best_metrics=best_metrics,
    )


def parse_extra_roots(values: Sequence[str]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for value in values:
        if '=' not in value:
            raise ValueError(f'extra eval root must be name=path: {value}')
        name, raw_path = value.split('=', 1)
        roots[name] = Path(raw_path)
    return roots


def surface_metrics(
    model: SourceBucketScorer,
    examples: Sequence[PostingExample],
    *,
    device: torch.device,
    top_k: int,
) -> dict[str, Any]:
    baselines = {
        source: evaluate_source(examples, source, top_k=top_k)
        for source in ('bm25', 'sae', 'base', 'traversal')
    }
    model_metrics = evaluate_model(
        model,
        examples,
        device=device,
        top_k=top_k,
    )
    return {
        'baselines': baselines,
        'model': model_metrics,
        'model_delta_vs_base': metric_deltas(model_metrics, baselines['base']),
        'examples': len(examples),
    }


def load_normalized(root: Path) -> list[PostingExample]:
    examples = load_surface(root)
    normalize_examples(examples)
    return examples


def load_eval_normalized(root: Path) -> list[PostingExample]:
    examples = load_eval_surface(root)
    normalize_examples(examples)
    return examples


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    task = init_clearml(args)
    device = resolve_device(args.device)
    log(f'loading train surface root={args.train_root}')
    train_examples = load_normalized(args.train_root)
    log(f'loading validation surface root={args.validation_root}')
    validation_examples = load_normalized(args.validation_root)
    log(
        f'examples train={len(train_examples)} '
        f'validation={len(validation_examples)} device={device}',
    )
    model = SourceBucketScorer(
        feature_dim=len(FEATURES),
        hidden_dim=args.hidden_dim,
        residual_alpha=args.residual_alpha,
    ).to(device)
    result = train(
        model,
        train_examples,
        validation_examples,
        args=args,
        device=device,
    )
    evaluations = {
        'validation': surface_metrics(
            model,
            load_eval_normalized(args.validation_root),
            device=device,
            top_k=args.top_k,
        ),
    }
    for name, root in parse_extra_roots(args.extra_eval_root).items():
        log(f'loading extra eval surface name={name} root={root}')
        evaluations[name] = surface_metrics(
            model,
            load_eval_normalized(root),
            device=device,
            top_k=args.top_k,
        )
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'bucket_contract': {
            'buckets': list(BUCKETS),
            'note': (
                'Canary scorer keeps M307 posting evidence unchanged but '
                'uses separate residual heads for BM25-only, SAE-only, '
                'overlap, and neither buckets.'
            ),
        },
        'evaluations': evaluations,
        'feature_contract': {'features': list(FEATURES)},
        'train': {
            'best_epoch': result.best_epoch,
            'best_metric': result.best_metric,
            'best_metrics': result.best_metrics,
            'train_examples': len(train_examples),
            'validation_examples': len(validation_examples),
        },
    }
    torch.save({
        'args': payload['args'],
        'buckets': list(BUCKETS),
        'features': list(FEATURES),
        'model': model.state_dict(),
        'result': payload,
    }, args.output_dir / 'm307_source_bucket_scorer_best.pt')
    write_json(
        args.output_dir / 'm307_source_bucket_scorer_summary.json',
        payload,
    )
    if task is not None:
        task.upload_artifact('summary', payload)
        task.close()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
