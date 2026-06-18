#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings
from research_sae_m307_train_posting_scorer import (
    FEATURES,
    TrainResult,
    candidate_features,
    evaluate_source,
    head_false_positive_loss,
    init_clearml,
    listwise_loss,
    log,
    metric_deltas,
    pairwise_loss,
    rank_from_tensor,
    resolve_device,
    row_minmax,
)


BM25_FEATURES = (
    'impact_log',
    'idf_impact_log',
    'df_ratio',
    'idf_log',
    'tf_log',
    'rare_df',
    'mid_df',
    'high_df',
)

SAE_FEATURES = (
    'impact_log',
    'idf_impact_log',
    'df_ratio',
    'idf_log',
    'query_value',
    'doc_value',
    'query_doc_product',
    'rare_df',
    'mid_df',
    'high_df',
)

BUCKETS = ('bm25_only', 'sae_only', 'overlap', 'neither')


@dataclass
class PostingImpactExample:
    dataset: str
    query_id: str
    doc_ids: list[str]
    aggregate_features: torch.Tensor
    bm25_rows: list[torch.Tensor]
    sae_rows: list[torch.Tensor]
    labels: torch.Tensor
    relevant: set[str]
    scores: dict[str, torch.Tensor]
    bucket_ids: torch.Tensor


def safe_log1p(value: float) -> float:
    return float(torch.log1p(torch.tensor(max(0.0, value))).item())


def df_buckets(df_ratio: float) -> tuple[float, float, float]:
    return (
        1.0 if df_ratio < 0.01 else 0.0,
        1.0 if 0.01 <= df_ratio < 0.10 else 0.0,
        1.0 if df_ratio >= 0.10 else 0.0,
    )


def bm25_token_features(row: dict[str, Any]) -> list[float]:
    df_ratio = float(row.get('df_ratio') or 0.0)
    rare, mid, high = df_buckets(df_ratio)
    impact = float(row.get('impact') or 0.0)
    idf = float(row.get('idf') or 0.0)
    tf = float(row.get('tf') or 0.0)
    return [
        safe_log1p(impact),
        safe_log1p(impact * idf),
        df_ratio,
        safe_log1p(idf),
        safe_log1p(tf),
        rare,
        mid,
        high,
    ]


def sae_atom_features(row: dict[str, Any]) -> list[float]:
    df_ratio = float(row.get('df_ratio') or 0.0)
    rare, mid, high = df_buckets(df_ratio)
    impact = float(row.get('impact') or 0.0)
    idf_impact = float(row.get('idf_impact') or 0.0)
    idf = float(row.get('idf') or 0.0)
    query_value = float(row.get('query_value') or 0.0)
    doc_value = float(row.get('doc_value') or 0.0)
    return [
        safe_log1p(impact),
        safe_log1p(idf_impact),
        df_ratio,
        safe_log1p(idf),
        query_value,
        doc_value,
        query_value * doc_value,
        rare,
        mid,
        high,
    ]


def candidate_bucket(candidate: dict[str, Any]) -> int:
    has_bm25 = (
        bool(candidate.get('bm25_tokens'))
        or float(candidate.get('bm25_score') or 0.0) > 0.0
    )
    has_sae = (
        bool(candidate.get('sae_atoms'))
        or float(candidate.get('sae_score') or 0.0) > 0.0
    )
    if has_bm25 and has_sae:
        return 2
    if has_bm25:
        return 0
    if has_sae:
        return 1
    return 3


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_posting_surface(
    root: Path,
    *,
    require_positive: bool,
) -> list[PostingImpactExample]:
    examples: list[PostingImpactExample] = []
    files = sorted(root.glob('*/posting_surface.jsonl'))
    if not files and (root / 'posting_surface.jsonl').exists():
        files = [root / 'posting_surface.jsonl']
    if not files:
        raise ValueError(f'no posting_surface.jsonl files under {root}')
    for path in files:
        for row in read_jsonl(path):
            candidates = row.get('candidates') or []
            if not candidates:
                continue
            doc_ids = [str(candidate['doc_id']) for candidate in candidates]
            relevant = set(str(value) for value in row.get('relevant') or [])
            labels = torch.tensor(
                [1.0 if doc_id in relevant else 0.0 for doc_id in doc_ids],
                dtype=torch.float32,
            )
            if require_positive and labels.sum() <= 0.0:
                continue
            bm25_rows = [
                torch.tensor(
                    [
                        bm25_token_features(token)
                        for token in candidate.get('bm25_tokens') or []
                    ],
                    dtype=torch.float32,
                )
                for candidate in candidates
            ]
            sae_rows = [
                torch.tensor(
                    [
                        sae_atom_features(atom)
                        for atom in candidate.get('sae_atoms') or []
                    ],
                    dtype=torch.float32,
                )
                for candidate in candidates
            ]
            aggregate_features = torch.tensor(
                [candidate_features(candidate) for candidate in candidates],
                dtype=torch.float32,
            )
            scores = {
                'base': torch.tensor(
                    [float(c.get('posting_score') or 0.0) for c in candidates],
                    dtype=torch.float32,
                ),
                'bm25': torch.tensor(
                    [float(c.get('bm25_score') or 0.0) for c in candidates],
                    dtype=torch.float32,
                ),
                'sae': torch.tensor(
                    [float(c.get('sae_score') or 0.0) for c in candidates],
                    dtype=torch.float32,
                ),
                'traversal': torch.tensor(
                    [
                        float(c.get('posting_traversal_score') or 0.0)
                        for c in candidates
                    ],
                    dtype=torch.float32,
                ),
            }
            bucket_ids = torch.tensor(
                [candidate_bucket(candidate) for candidate in candidates],
                dtype=torch.long,
            )
            examples.append(PostingImpactExample(
                dataset=str(row.get('dataset')),
                query_id=str(row.get('query_id')),
                doc_ids=doc_ids,
                aggregate_features=aggregate_features,
                bm25_rows=bm25_rows,
                sae_rows=sae_rows,
                labels=labels,
                relevant=relevant,
                scores=scores,
                bucket_ids=bucket_ids,
            ))
    if not examples:
        raise ValueError(f'no posting examples under {root}')
    return examples


def normalize_examples(examples: Sequence[PostingImpactExample]) -> None:
    for example in examples:
        mask = torch.ones((1, len(example.doc_ids)), dtype=torch.bool)
        for key, value in list(example.scores.items()):
            example.scores[key] = row_minmax(value.unsqueeze(0), mask)[0]


class PostingImpactScorer(nn.Module):
    """Learns utility of matched BM25-token and SAE-atom posting evidence."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        aggregate_hidden_dim: int,
        residual_alpha: float,
        score_mode: str,
        base_source: str,
    ) -> None:
        super().__init__()
        self.residual_alpha = float(residual_alpha)
        self.score_mode = score_mode
        self.base_source = base_source
        self.aggregate_net = nn.Sequential(
            nn.LayerNorm(len(FEATURES)),
            nn.Linear(len(FEATURES), aggregate_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.04),
            nn.Linear(aggregate_hidden_dim, aggregate_hidden_dim),
            nn.GELU(),
            nn.Linear(aggregate_hidden_dim, 1),
        )
        self.bm25_net = nn.Sequential(
            nn.LayerNorm(len(BM25_FEATURES)),
            nn.Linear(len(BM25_FEATURES), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.sae_net = nn.Sequential(
            nn.LayerNorm(len(SAE_FEATURES)),
            nn.Linear(len(SAE_FEATURES), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.bucket_bias = nn.Parameter(torch.zeros(len(BUCKETS)))
        self.source_scale = nn.Parameter(torch.ones(2))
        self.interaction_scale = nn.Parameter(torch.zeros(1))
        for net in (self.aggregate_net, self.bm25_net, self.sae_net):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def candidate_impact(
        self,
        bm25_rows: torch.Tensor,
        sae_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if bm25_rows.numel() == 0:
            bm25_score = torch.zeros((), device=self.source_scale.device)
        else:
            bm25_score = self.bm25_net(bm25_rows).squeeze(-1).sum()
        if sae_rows.numel() == 0:
            sae_score = torch.zeros((), device=self.source_scale.device)
        else:
            sae_score = self.sae_net(sae_rows).squeeze(-1).sum()
        return bm25_score, sae_score

    def score_one(
        self,
        example: PostingImpactExample,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        raw_scores: list[torch.Tensor] = []
        for features, bm25_rows, sae_rows, bucket_id in zip(
            example.aggregate_features,
            example.bm25_rows,
            example.sae_rows,
            example.bucket_ids,
        ):
            aggregate_score = self.aggregate_net(
                features.to(device).unsqueeze(0),
            ).squeeze()
            bm25_score, sae_score = self.candidate_impact(
                bm25_rows.to(device),
                sae_rows.to(device),
            )
            score = (
                aggregate_score
                + self.source_scale[0] * bm25_score
                + self.source_scale[1] * sae_score
                + self.interaction_scale[0] * bm25_score * sae_score
                + self.bucket_bias[int(bucket_id)]
            )
            raw_scores.append(score)
        scores = torch.stack(raw_scores)
        if self.score_mode == 'direct':
            return scores
        base = example.scores[self.base_source].to(device)
        return base + self.residual_alpha * torch.tanh(scores)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M307 posting-level impact utility scorer.',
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
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--aggregate-hidden-dim', type=int, default=96)
    parser.add_argument('--epochs', type=int, default=180)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.22)
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--loss-listwise', type=float, default=1.0)
    parser.add_argument('--loss-pairwise', type=float, default=1.0)
    parser.add_argument('--loss-base-distill', type=float, default=0.08)
    parser.add_argument('--loss-head-fp', type=float, default=0.15)
    parser.add_argument('--loss-preserve-topk', type=float, default=0.0)
    parser.add_argument(
        '--preserve-source',
        choices=('base', 'bm25', 'sae', 'traversal'),
        default='sae',
    )
    parser.add_argument('--preserve-top-k', type=int, default=100)
    parser.add_argument('--preserve-margin', type=float, default=0.05)
    parser.add_argument('--residual-alpha', type=float, default=0.35)
    parser.add_argument(
        '--base-source',
        choices=('base', 'bm25', 'sae', 'traversal'),
        default='base',
    )
    parser.add_argument(
        '--score-mode',
        choices=('residual', 'direct'),
        default='residual',
    )
    parser.add_argument('--eval-every', type=int, default=15)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=3073)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--clearml-project', default='ii42_sae/M307')
    parser.add_argument(
        '--clearml-task-name',
        default='ii42-m307-posting-impact-scorer',
    )
    parser.add_argument('--clearml-web-host', default='http://100.116.110.26:8080')
    parser.add_argument('--clearml-api-host', default='http://100.116.110.26:8008')
    parser.add_argument(
        '--clearml-files-host',
        default='http://100.116.110.26:8081',
    )
    parser.add_argument('--no-clearml', action='store_true')
    return parser.parse_args()


def pad_scores(
    rows: Sequence[torch.Tensor],
    *,
    fill: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_docs = max(row.numel() for row in rows)
    values = torch.full((len(rows), max_docs), fill)
    mask = torch.zeros((len(rows), max_docs), dtype=torch.bool)
    for row_index, row in enumerate(rows):
        size = row.numel()
        values[row_index, :size] = row
        mask[row_index, :size] = True
    return values, mask


def topk_positive_preservation_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    preserve_scores: torch.Tensor,
    *,
    top_k: int,
    hard_negatives: int,
    margin: float,
) -> torch.Tensor:
    """Keep positives admitted by a trusted source from being pushed out.

    The model is still free to rerank the head. This only constrains positives
    that the preserve source already placed in its top-k candidate window.
    """

    losses: list[torch.Tensor] = []
    batch_size = scores.shape[0]
    for row_index in range(batch_size):
        valid = mask[row_index]
        if valid.sum() <= 1:
            continue
        valid_indices = torch.nonzero(valid, as_tuple=False).flatten()
        source_row = preserve_scores[row_index, valid_indices]
        keep = min(int(top_k), int(valid_indices.numel()))
        if keep <= 0:
            continue
        source_top = valid_indices[torch.topk(source_row, k=keep).indices]
        positive = torch.zeros_like(valid, dtype=torch.bool)
        positive[source_top] = labels[row_index, source_top] > 0.0
        if not positive.any():
            continue
        negative = valid & (labels[row_index] <= 0.0)
        if not negative.any():
            continue
        neg_scores = scores[row_index, negative]
        neg_keep = min(int(hard_negatives), int(neg_scores.numel()))
        hard_neg = torch.topk(neg_scores, k=neg_keep).values
        pos_scores = scores[row_index, positive]
        losses.append(
            F.relu(
                float(margin) - pos_scores[:, None] + hard_neg[None, :],
            ).mean(),
        )
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def score_examples(
    model: PostingImpactScorer,
    examples: Sequence[PostingImpactExample],
    *,
    device: torch.device,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        for example in examples:
            scores = model.score_one(example, device=device).cpu()
            rankings.append(rank_from_tensor(example, scores, top_k=top_k))
    return rankings


def evaluate_impact_source(
    examples: Sequence[PostingImpactExample],
    source: str,
    *,
    top_k: int,
) -> dict[str, float]:
    rankings = [
        rank_from_tensor(example, example.scores[source], top_k=top_k)
        for example in examples
    ]
    return evaluate_rankings(rankings, [example.relevant for example in examples])


def evaluate_model(
    model: PostingImpactScorer,
    examples: Sequence[PostingImpactExample],
    *,
    device: torch.device,
    top_k: int,
) -> dict[str, float]:
    return evaluate_rankings(
        score_examples(model, examples, device=device, top_k=top_k),
        [example.relevant for example in examples],
    )


def train(
    model: PostingImpactScorer,
    train_examples: Sequence[PostingImpactExample],
    validation_examples: Sequence[PostingImpactExample],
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
    base_eval = evaluate_impact_source(
        validation_examples,
        args.base_source,
        top_k=args.top_k,
    )
    total = len(train_examples)
    batch_size = min(max(1, args.batch_size), total)
    for epoch in range(args.epochs):
        batch = [
            train_examples[random.randrange(total)]
            for _index in range(batch_size)
        ]
        rows = [model.score_one(example, device=device) for example in batch]
        scores, mask = pad_scores(rows, fill=-1.0e9)
        labels, _label_mask = pad_scores([example.labels for example in batch])
        base_scores, _base_mask = pad_scores(
            [example.scores[args.base_source] for example in batch],
        )
        preserve_scores, _preserve_mask = pad_scores(
            [example.scores[args.preserve_source] for example in batch],
        )
        scores = scores.to(device)
        labels = labels.to(device)
        base_scores = base_scores.to(device)
        preserve_scores = preserve_scores.to(device)
        mask = mask.to(device)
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
            + args.loss_preserve_topk
            * topk_positive_preservation_loss(
                scores,
                labels,
                mask,
                preserve_scores,
                top_k=args.preserve_top_k,
                hard_negatives=args.hard_negatives,
                margin=args.preserve_margin,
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


def load_normalized(
    root: Path,
    *,
    require_positive: bool,
) -> list[PostingImpactExample]:
    examples = load_posting_surface(root, require_positive=require_positive)
    normalize_examples(examples)
    return examples


def surface_metrics(
    model: PostingImpactScorer,
    examples: Sequence[PostingImpactExample],
    *,
    device: torch.device,
    top_k: int,
) -> dict[str, Any]:
    baselines = {
        source: evaluate_impact_source(examples, source, top_k=top_k)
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
        'examples': len(examples),
        'model': model_metrics,
        'model_delta_vs_base': metric_deltas(model_metrics, baselines['base']),
        'model_delta_vs_residual_base': metric_deltas(
            model_metrics,
            baselines[model.base_source],
        ),
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    task = init_clearml(args)
    device = resolve_device(args.device)
    log(f'loading train surface root={args.train_root}')
    train_examples = load_normalized(args.train_root, require_positive=True)
    log(f'loading validation surface root={args.validation_root}')
    validation_train_examples = load_normalized(
        args.validation_root,
        require_positive=True,
    )
    log(
        f'examples train={len(train_examples)} '
        f'validation={len(validation_train_examples)} device={device}',
    )
    model = PostingImpactScorer(
        hidden_dim=args.hidden_dim,
        aggregate_hidden_dim=args.aggregate_hidden_dim,
        residual_alpha=args.residual_alpha,
        score_mode=args.score_mode,
        base_source=args.base_source,
    ).to(device)
    result = train(
        model,
        train_examples,
        validation_train_examples,
        args=args,
        device=device,
    )
    evaluations = {
        'validation': surface_metrics(
            model,
            load_normalized(args.validation_root, require_positive=False),
            device=device,
            top_k=args.top_k,
        ),
    }
    for name, root in parse_extra_roots(args.extra_eval_root).items():
        log(f'loading extra eval surface name={name} root={root}')
        evaluations[name] = surface_metrics(
            model,
            load_normalized(root, require_positive=False),
            device=device,
            top_k=args.top_k,
        )
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'evaluations': evaluations,
        'feature_contract': {
            'bm25_features': list(BM25_FEATURES),
            'sae_features': list(SAE_FEATURES),
            'aggregate_features': list(FEATURES),
            'buckets': list(BUCKETS),
            'residual_base_source': args.base_source,
        },
        'train': {
            'best_epoch': result.best_epoch,
            'best_metric': result.best_metric,
            'best_metrics': result.best_metrics,
            'train_examples': len(train_examples),
            'validation_examples': len(validation_train_examples),
        },
    }
    torch.save({
        'args': payload['args'],
        'feature_contract': payload['feature_contract'],
        'model': model.state_dict(),
        'result': payload,
    }, args.output_dir / 'm307_posting_impact_scorer_best.pt')
    write_json(
        args.output_dir / 'm307_posting_impact_scorer_summary.json',
        payload,
    )
    if task is not None:
        task.upload_artifact('summary', payload)
        task.close()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
