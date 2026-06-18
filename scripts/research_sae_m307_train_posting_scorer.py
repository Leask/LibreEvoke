#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')

FEATURES = (
    'bm25_score_log',
    'sae_score_log',
    'posting_score_log',
    'traversal_score_log',
    'has_bm25',
    'has_sae',
    'has_both',
    'bm25_token_count_log',
    'bm25_impact_sum_log',
    'bm25_impact_max_log',
    'bm25_idf_impact_sum_log',
    'bm25_df_mean',
    'bm25_df_max',
    'bm25_rare_ratio',
    'bm25_mid_ratio',
    'bm25_high_ratio',
    'bm25_tf_sum_log',
    'sae_atom_count_log',
    'sae_impact_sum_log',
    'sae_impact_max_log',
    'sae_idf_impact_sum_log',
    'sae_df_mean',
    'sae_df_max',
    'sae_rare_ratio',
    'sae_mid_ratio',
    'sae_high_ratio',
    'sae_query_value_sum_log',
    'sae_doc_value_sum_log',
    'bm25_sae_score_product_log',
    'forced_positive',
    'from_top_posting',
)


@dataclass
class PostingExample:
    dataset: str
    query_id: str
    doc_ids: list[str]
    features: torch.Tensor
    labels: torch.Tensor
    relevant: set[str]
    scores: dict[str, torch.Tensor]


@dataclass
class TrainResult:
    best_epoch: int
    best_metric: float
    best_metrics: dict[str, float]


class PostingScorer(nn.Module):
    def __init__(
        self,
        *,
        feature_dim: int,
        hidden_dim: int,
        residual_alpha: float,
        score_mode: str,
    ) -> None:
        super().__init__()
        self.residual_alpha = float(residual_alpha)
        self.score_mode = score_mode
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.04),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        *,
        features: torch.Tensor,
        base_scores: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        delta = torch.tanh(self.net(features).squeeze(-1))
        if self.score_mode == 'direct':
            scores = delta
        else:
            scores = base_scores + self.residual_alpha * delta
        return scores.masked_fill(~mask, -1.0e9)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M307 posting-level BM25+SAE scorer.',
    )
    parser.add_argument('--train-root', type=Path, required=True)
    parser.add_argument('--validation-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--hidden-dim', type=int, default=96)
    parser.add_argument('--epochs', type=int, default=420)
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--lr', type=float, default=6.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.22)
    parser.add_argument('--hard-negatives', type=int, default=64)
    parser.add_argument('--loss-listwise', type=float, default=1.0)
    parser.add_argument('--loss-pairwise', type=float, default=1.0)
    parser.add_argument('--loss-base-distill', type=float, default=0.08)
    parser.add_argument('--loss-head-fp', type=float, default=0.15)
    parser.add_argument('--loss-preserve-topk', type=float, default=0.0)
    parser.add_argument('--loss-source-structured', type=float, default=0.0)
    parser.add_argument(
        '--preserve-source',
        choices=('base', 'bm25', 'sae', 'traversal'),
        default='sae',
    )
    parser.add_argument('--preserve-top-k', type=int, default=100)
    parser.add_argument('--preserve-margin', type=float, default=0.05)
    parser.add_argument('--source-head-k', type=int, default=40)
    parser.add_argument('--source-positive-margin', type=float, default=0.04)
    parser.add_argument('--source-fp-margin', type=float, default=0.02)
    parser.add_argument('--residual-alpha', type=float, default=0.35)
    parser.add_argument(
        '--score-mode',
        choices=('residual', 'direct'),
        default='residual',
    )
    parser.add_argument('--eval-every', type=int, default=25)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=3070)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--clearml-project', default='ii42_sae/M307')
    parser.add_argument('--clearml-task-name', default='ii42-m307-posting-scorer')
    parser.add_argument('--clearml-web-host', default='http://100.116.110.26:8080')
    parser.add_argument('--clearml-api-host', default='http://100.116.110.26:8008')
    parser.add_argument(
        '--clearml-files-host',
        default='http://100.116.110.26:8081',
    )
    parser.add_argument('--no-clearml', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m307_train] {message}', flush=True)


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def safe_log1p(value: float) -> float:
    return float(torch.log1p(torch.tensor(max(0.0, float(value)))).item())


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def ratio(values: Sequence[float], low: float, high: float | None) -> float:
    if not values:
        return 0.0
    if high is None:
        count = sum(1 for value in values if value >= low)
    else:
        count = sum(1 for value in values if low <= value < high)
    return float(count / len(values))


def candidate_features(candidate: dict[str, Any]) -> list[float]:
    bm25_tokens = candidate.get('bm25_tokens') or []
    sae_atoms = candidate.get('sae_atoms') or []
    bm25_score = float(candidate.get('bm25_score') or 0.0)
    sae_score = float(candidate.get('sae_score') or 0.0)
    posting_score = float(candidate.get('posting_score') or 0.0)
    traversal_score = float(candidate.get('posting_traversal_score') or 0.0)

    bm25_impacts = [float(row.get('impact') or 0.0) for row in bm25_tokens]
    bm25_idf_impacts = [
        float(row.get('impact') or 0.0) * float(row.get('idf') or 0.0)
        for row in bm25_tokens
    ]
    bm25_dfs = [float(row.get('df_ratio') or 0.0) for row in bm25_tokens]
    bm25_tf_sum = sum(float(row.get('tf') or 0.0) for row in bm25_tokens)

    sae_impacts = [float(row.get('impact') or 0.0) for row in sae_atoms]
    sae_idf_impacts = [
        float(row.get('idf_impact') or 0.0) for row in sae_atoms
    ]
    sae_dfs = [float(row.get('df_ratio') or 0.0) for row in sae_atoms]
    sae_query_sum = sum(float(row.get('query_value') or 0.0) for row in sae_atoms)
    sae_doc_sum = sum(float(row.get('doc_value') or 0.0) for row in sae_atoms)

    source_flags = candidate.get('source_flags') or {}
    return [
        safe_log1p(bm25_score),
        safe_log1p(sae_score),
        safe_log1p(posting_score),
        safe_log1p(traversal_score),
        1.0 if bm25_tokens else 0.0,
        1.0 if sae_atoms else 0.0,
        1.0 if bm25_tokens and sae_atoms else 0.0,
        safe_log1p(len(bm25_tokens)),
        safe_log1p(sum(bm25_impacts)),
        safe_log1p(max(bm25_impacts) if bm25_impacts else 0.0),
        safe_log1p(sum(bm25_idf_impacts)),
        mean(bm25_dfs),
        max(bm25_dfs) if bm25_dfs else 0.0,
        ratio(bm25_dfs, 0.0, 0.01),
        ratio(bm25_dfs, 0.01, 0.10),
        ratio(bm25_dfs, 0.10, None),
        safe_log1p(bm25_tf_sum),
        safe_log1p(len(sae_atoms)),
        safe_log1p(sum(sae_impacts)),
        safe_log1p(max(sae_impacts) if sae_impacts else 0.0),
        safe_log1p(sum(sae_idf_impacts)),
        mean(sae_dfs),
        max(sae_dfs) if sae_dfs else 0.0,
        ratio(sae_dfs, 0.0, 0.01),
        ratio(sae_dfs, 0.01, 0.10),
        ratio(sae_dfs, 0.10, None),
        safe_log1p(sae_query_sum),
        safe_log1p(sae_doc_sum),
        safe_log1p(bm25_score * sae_score),
        1.0 if source_flags.get('forced_positive') else 0.0,
        1.0 if source_flags.get('from_top_posting') else 0.0,
    ]


def row_minmax(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = values.masked_fill(~mask, 0.0)
    high = masked.max(dim=1, keepdim=True).values
    low = values.masked_fill(~mask, 1.0e9).min(dim=1, keepdim=True).values
    low = torch.where(torch.isfinite(low), low, torch.zeros_like(low))
    return ((values - low) / (high - low).clamp_min(1.0e-8)).masked_fill(
        ~mask,
        0.0,
    )


def load_surface(root: Path) -> list[PostingExample]:
    examples: list[PostingExample] = []
    files = sorted(root.glob('*/posting_surface.jsonl'))
    if not files and (root / 'posting_surface.jsonl').exists():
        files = [root / 'posting_surface.jsonl']
    if not files:
        raise ValueError(f'no posting_surface.jsonl files under {root}')
    for path in files:
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                candidates = row.get('candidates') or []
                if not candidates:
                    continue
                doc_ids = [str(candidate['doc_id']) for candidate in candidates]
                relevant = set(str(value) for value in row.get('relevant') or [])
                labels = torch.tensor(
                    [1.0 if doc_id in relevant else 0.0 for doc_id in doc_ids],
                    dtype=torch.float32,
                )
                if labels.sum() <= 0.0:
                    continue
                features = torch.tensor(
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
                examples.append(PostingExample(
                    dataset=str(row.get('dataset')),
                    query_id=str(row.get('query_id')),
                    doc_ids=doc_ids,
                    features=features,
                    labels=labels,
                    relevant=relevant,
                    scores=scores,
                ))
    if not examples:
        raise ValueError(f'no trainable posting examples under {root}')
    return examples


def normalize_examples(examples: Sequence[PostingExample]) -> None:
    for example in examples:
        mask = torch.ones((1, len(example.doc_ids)), dtype=torch.bool)
        for key, value in list(example.scores.items()):
            example.scores[key] = row_minmax(value.unsqueeze(0), mask)[0]


def pad_batch(
    examples: Sequence[PostingExample],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_docs = max(len(example.doc_ids) for example in examples)
    feature_dim = examples[0].features.shape[1]
    features = torch.zeros((len(examples), max_docs, feature_dim))
    labels = torch.zeros((len(examples), max_docs))
    base_scores = torch.zeros((len(examples), max_docs))
    mask = torch.zeros((len(examples), max_docs), dtype=torch.bool)
    for row, example in enumerate(examples):
        size = len(example.doc_ids)
        features[row, :size] = example.features
        labels[row, :size] = example.labels
        base_scores[row, :size] = example.scores['base']
        mask[row, :size] = True
    return features, labels, base_scores, mask


def pad_score_rows(
    examples: Sequence[PostingExample],
    source: str,
) -> torch.Tensor:
    max_docs = max(len(example.doc_ids) for example in examples)
    scores = torch.zeros((len(examples), max_docs))
    for row, example in enumerate(examples):
        size = len(example.doc_ids)
        scores[row, :size] = example.scores[source]
    return scores


def listwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row in range(scores.shape[0]):
        valid = mask[row]
        row_labels = labels[row][valid]
        if valid.sum() < 2 or row_labels.sum() <= 0.0:
            continue
        target = row_labels / row_labels.sum().clamp_min(1.0e-8)
        row_scores = scores[row][valid] / max(1.0e-8, temperature)
        losses.append(-(target * F.log_softmax(row_scores, dim=0)).sum())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    *,
    hard_negatives: int,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row in range(scores.shape[0]):
        valid = mask[row]
        row_scores = scores[row][valid]
        row_labels = labels[row][valid]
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


def head_false_positive_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_scores: torch.Tensor,
    *,
    top_k: int,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row in range(scores.shape[0]):
        valid = mask[row]
        row_labels = labels[row]
        if (row_labels[valid] > 0.0).sum() == 0:
            continue
        valid_indices = torch.where(valid)[0]
        limit = min(top_k, valid_indices.numel())
        if limit <= 0:
            continue
        head_indices = valid_indices[base_scores[row][valid].topk(limit).indices]
        false_head = head_indices[row_labels[head_indices] <= 0.0]
        positives = torch.where(valid & (row_labels > 0.0))[0]
        if false_head.numel() == 0 or positives.numel() == 0:
            continue
        losses.append(
            F.softplus(
                scores[row][false_head][None, :]
                - scores[row][positives][:, None],
            ).mean(),
        )
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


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
    losses: list[torch.Tensor] = []
    for row in range(scores.shape[0]):
        valid = mask[row]
        if valid.sum() <= 1:
            continue
        valid_indices = torch.where(valid)[0]
        keep = min(int(top_k), int(valid_indices.numel()))
        if keep <= 0:
            continue
        source_top = valid_indices[
            preserve_scores[row][valid].topk(keep).indices
        ]
        positives = source_top[labels[row][source_top] > 0.0]
        negatives = torch.where(valid & (labels[row] <= 0.0))[0]
        if positives.numel() == 0 or negatives.numel() == 0:
            continue
        negative_scores = scores[row][negatives]
        neg_keep = min(int(hard_negatives), int(negative_scores.numel()))
        hard_negative_scores = negative_scores.topk(neg_keep).values
        positive_scores = scores[row][positives]
        losses.append(
            F.relu(
                float(margin)
                - positive_scores[:, None]
                + hard_negative_scores[None, :],
            ).mean(),
        )
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def source_structured_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    features: torch.Tensor,
    mask: torch.Tensor,
    bm25_scores: torch.Tensor,
    sae_scores: torch.Tensor,
    *,
    hard_negatives: int,
    head_k: int,
    positive_margin: float,
    fp_margin: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    has_bm25 = features[:, :, FEATURES.index('has_bm25')] > 0.5
    has_sae = features[:, :, FEATURES.index('has_sae')] > 0.5
    has_both = features[:, :, FEATURES.index('has_both')] > 0.5
    for row in range(scores.shape[0]):
        valid = mask[row]
        positives = valid & (labels[row] > 0.0)
        negatives = valid & (labels[row] <= 0.0)
        if positives.sum() == 0 or negatives.sum() == 0:
            continue

        bm25_only = has_bm25[row] & ~has_sae[row]
        sae_only = has_sae[row] & ~has_bm25[row]
        row_has_both = has_both[row]

        source_pairs = (
            (positives & sae_only, negatives & bm25_only, bm25_scores[row]),
            (positives & bm25_only, negatives & sae_only, sae_scores[row]),
            (
                positives & row_has_both,
                negatives,
                torch.maximum(bm25_scores[row], sae_scores[row]),
            ),
        )
        for positive_mask, negative_mask, source_scores in source_pairs:
            positive_indices = torch.where(positive_mask)[0]
            negative_indices = torch.where(negative_mask)[0]
            if positive_indices.numel() == 0 or negative_indices.numel() == 0:
                continue
            keep = min(int(hard_negatives), int(negative_indices.numel()))
            hard_negative_indices = negative_indices[
                source_scores[negative_indices].topk(keep).indices
            ]
            losses.append(
                F.relu(
                    float(positive_margin)
                    - scores[row][positive_indices][:, None]
                    + scores[row][hard_negative_indices][None, :],
                ).mean(),
            )

        false_positive_groups = (
            (negatives & bm25_only, bm25_scores[row]),
            (negatives & sae_only, sae_scores[row]),
        )
        positive_indices = torch.where(positives)[0]
        for false_mask, source_scores in false_positive_groups:
            false_indices = torch.where(false_mask)[0]
            if false_indices.numel() == 0:
                continue
            keep = min(int(head_k), int(false_indices.numel()))
            head_indices = false_indices[
                source_scores[false_indices].topk(keep).indices
            ]
            losses.append(
                F.softplus(
                    scores[row][head_indices][None, :]
                    - scores[row][positive_indices][:, None]
                    + float(fp_margin),
                ).mean(),
            )
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def rank_from_tensor(
    example: PostingExample,
    scores: torch.Tensor,
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    ranked = sorted(
        zip(example.doc_ids, scores.detach().cpu().tolist()),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )
    return [(doc_id, float(score)) for doc_id, score in ranked[:top_k]]


def evaluate_source(
    examples: Sequence[PostingExample],
    source: str,
    *,
    top_k: int,
) -> dict[str, float]:
    rankings = [
        rank_from_tensor(example, example.scores[source], top_k=top_k)
        for example in examples
    ]
    return evaluate_rankings(rankings, [example.relevant for example in examples])


def score_examples(
    model: PostingScorer,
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


def average_metric(metrics: Sequence[dict[str, float]], metric: str) -> float:
    if not metrics:
        return 0.0
    return float(sum(row.get(metric, 0.0) for row in metrics) / len(metrics))


def metric_deltas(
    metrics: dict[str, float],
    base: dict[str, float],
) -> dict[str, float]:
    return {
        f'delta_{metric}': float(metrics.get(metric, 0.0) - base.get(metric, 0.0))
        for metric in METRICS
    }


def init_clearml(args: argparse.Namespace) -> Any:
    if args.no_clearml:
        return None
    try:
        from clearml import Task
    except Exception as exc:  # pragma: no cover - optional dependency
        log(f'ClearML unavailable: {exc}')
        return None
    import os
    os.environ.setdefault('CLEARML_WEB_HOST', args.clearml_web_host)
    os.environ.setdefault('CLEARML_API_HOST', args.clearml_api_host)
    os.environ.setdefault('CLEARML_FILES_HOST', args.clearml_files_host)
    try:
        return Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task_name,
        )
    except Exception as exc:  # pragma: no cover - deployment dependent
        log(f'ClearML init failed; continuing without tracking: {exc}')
        return None


def train(
    model: PostingScorer,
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
        bm25_scores = pad_score_rows(batch, 'bm25')
        preserve_scores = pad_score_rows(batch, args.preserve_source)
        sae_scores = pad_score_rows(batch, 'sae')
        features = features.to(device)
        labels = labels.to(device)
        base_scores = base_scores.to(device)
        bm25_scores = bm25_scores.to(device)
        preserve_scores = preserve_scores.to(device)
        sae_scores = sae_scores.to(device)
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
            + args.loss_source_structured
            * source_structured_loss(
                scores,
                labels,
                features,
                mask,
                bm25_scores,
                sae_scores,
                hard_negatives=args.hard_negatives,
                head_k=args.source_head_k,
                positive_margin=args.source_positive_margin,
                fp_margin=args.source_fp_margin,
            )
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (epoch + 1) % args.eval_every != 0 and epoch + 1 != args.epochs:
            continue
        rankings = score_examples(
            model,
            validation_examples,
            device=device,
            top_k=args.top_k,
        )
        metrics = evaluate_rankings(
            rankings,
            [example.relevant for example in validation_examples],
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


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    task = init_clearml(args)
    device = resolve_device(args.device)
    log(f'loading train surface root={args.train_root}')
    train_examples = load_surface(args.train_root)
    log(f'loading validation surface root={args.validation_root}')
    validation_examples = load_surface(args.validation_root)
    normalize_examples(train_examples)
    normalize_examples(validation_examples)
    log(
        f'examples train={len(train_examples)} '
        f'validation={len(validation_examples)} device={device}',
    )
    model = PostingScorer(
        feature_dim=len(FEATURES),
        hidden_dim=args.hidden_dim,
        residual_alpha=args.residual_alpha,
        score_mode=args.score_mode,
    ).to(device)
    baselines = {
        source: evaluate_source(validation_examples, source, top_k=args.top_k)
        for source in ('bm25', 'sae', 'base', 'traversal')
    }
    result = train(
        model,
        train_examples,
        validation_examples,
        args=args,
        device=device,
    )
    model_rankings = score_examples(
        model,
        validation_examples,
        device=device,
        top_k=args.top_k,
    )
    model_metrics = evaluate_rankings(
        model_rankings,
        [example.relevant for example in validation_examples],
    )
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'baselines': baselines,
        'feature_contract': {
            'features': list(FEATURES),
            'note': (
                'M307 trains over compact features derived from actual '
                'BM25-token and SAE-atom posting evidence emitted by the '
                'posting-surface builder.'
            ),
        },
        'model': model_metrics,
        'model_delta_vs_base': metric_deltas(model_metrics, baselines['base']),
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
        'features': list(FEATURES),
        'model': model.state_dict(),
        'result': payload,
    }, args.output_dir / 'm307_posting_scorer_best.pt')
    write_json(args.output_dir / 'm307_posting_scorer_summary.json', payload)
    if task is not None:
        task.upload_artifact('summary', payload)
        task.close()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
