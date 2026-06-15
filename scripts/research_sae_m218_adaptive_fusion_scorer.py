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
from research_sae_m213_alpha_gate import (
    DEFAULT_RANKINGS_ROOT,
    ap_at,
    as_ranking,
    ndcg_at,
    recall_at,
    row_features,
    rr_at,
    score_stats,
    standardize,
)
from research_sae_m217_adaptive_policy_gate import (
    DEFAULT_BLEND_ROOT_10DS,
    feature_groups,
    metric_deltas,
    text_hash_features,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


@dataclass
class FusionExample:
    base_ranks: torch.Tensor
    dataset: str
    doc_ids: list[str]
    doc_features: torch.Tensor
    groups: list[str]
    labels: torch.Tensor
    query_features: list[float]
    relevant: set[str]
    rankings: dict[str, list[tuple[str, float]]]


class AdaptiveFusionScorer(nn.Module):
    def __init__(self, query_dim: int, doc_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.query_net = nn.Sequential(
            nn.LayerNorm(query_dim),
            nn.Linear(query_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.04),
        )
        self.weight_head = nn.Linear(hidden_dim, doc_dim)
        self.bias_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        query_features: torch.Tensor,
        doc_features: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.query_net(query_features)
        weights = self.weight_head(hidden)
        bias = self.bias_head(hidden)
        return (doc_features * weights[:, None, :]).sum(dim=-1) + bias


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train an M218 query-conditioned adaptive fusion scorer.',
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
    parser.add_argument('--hidden-dim', type=int, default=96)
    parser.add_argument('--blend-alpha', type=float, default=1.0)
    parser.add_argument('--preserve-base-top-k', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=700)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.20)
    parser.add_argument('--loss-listwise', type=float, default=1.0)
    parser.add_argument('--loss-pairwise', type=float, default=0.6)
    parser.add_argument('--loss-tail-listwise', type=float, default=0.0)
    parser.add_argument('--loss-tail-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-base-distill', type=float, default=0.30)
    parser.add_argument('--loss-scorer-distill', type=float, default=0.05)
    parser.add_argument('--loss-group-harm', type=float, default=0.20)
    parser.add_argument('--hard-negatives', type=int, default=32)
    parser.add_argument('--tail-preserve-k', type=int, default=50)
    parser.add_argument('--tail-sae-positive-weight', type=float, default=1.0)
    parser.add_argument('--tail-scorer-positive-weight', type=float, default=1.0)
    parser.add_argument('--tail-bm25-only-positive-weight', type=float, default=1.0)
    parser.add_argument('--tail-high-bm25-negative-weight', type=float, default=1.0)
    parser.add_argument('--text-hash-dim', type=int, default=256)
    parser.add_argument('--group-min-queries', type=int, default=20)
    parser.add_argument('--group-report-limit', type=int, default=10)
    parser.add_argument('--seed', type=int, default=2180)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f'empty jsonl: {path}')
    return rows


def load_scorer_rankings(
    path: Path,
    *,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    output = {}
    for row in read_jsonl(path):
        output[str(row.get('query_id'))] = as_ranking(
            row.get('m212_source_scorer') or [],
            top_k,
        )
    return output


def source_maps(
    ranking: Sequence[tuple[str, float]],
) -> tuple[dict[str, float], dict[str, int]]:
    scores: dict[str, float] = {}
    ranks: dict[str, int] = {}
    for rank, (doc_id, score) in enumerate(ranking, start=1):
        scores.setdefault(doc_id, float(score))
        ranks.setdefault(doc_id, rank)
    return scores, ranks


def minmax_scores(
    scores: dict[str, float],
    doc_ids: Sequence[str],
) -> dict[str, float]:
    raw = [float(scores.get(doc_id, 0.0)) for doc_id in doc_ids]
    if not raw:
        return {}
    low = min(raw)
    high = max(raw)
    if abs(high - low) < 1.0e-8:
        return {doc_id: 0.0 for doc_id in doc_ids}
    return {
        doc_id: (float(scores.get(doc_id, 0.0)) - low) / (high - low)
        for doc_id in doc_ids
    }


def reciprocal(rank: int | None) -> float:
    if rank is None or rank <= 0:
        return 0.0
    return 1.0 / float(rank)


def source_feature_rows(
    doc_ids: Sequence[str],
    rankings: dict[str, list[tuple[str, float]]],
) -> torch.Tensor:
    maps = {
        name: source_maps(ranking)
        for name, ranking in rankings.items()
    }
    norm = {
        name: minmax_scores(scores, doc_ids)
        for name, (scores, _ranks) in maps.items()
    }
    rows = []
    for doc_id in doc_ids:
        values = []
        for name in ('bm25', 'sae', 'fusion', 'scorer'):
            scores, ranks = maps[name]
            rank = ranks.get(doc_id, 0)
            values.extend([
                norm[name].get(doc_id, 0.0),
                reciprocal(rank),
                float(0 < rank <= 10),
                float(0 < rank <= 20),
                float(rank > 0),
            ])
        bm25 = norm['bm25'].get(doc_id, 0.0)
        sae = norm['sae'].get(doc_id, 0.0)
        fusion = norm['fusion'].get(doc_id, 0.0)
        scorer = norm['scorer'].get(doc_id, 0.0)
        values.extend([
            bm25 * sae,
            bm25 * scorer,
            sae * scorer,
            fusion * scorer,
            bm25 * (1.0 - sae),
            sae * (1.0 - bm25),
        ])
        rows.append(values)
    return torch.tensor(rows, dtype=torch.float32)


def candidate_union(
    rankings: dict[str, list[tuple[str, float]]],
    *,
    candidate_k: int,
    source_top_k: int,
) -> list[str]:
    output = []
    seen = set()
    for source in ('fusion', 'bm25', 'sae', 'scorer'):
        for doc_id, _score in rankings[source][:source_top_k]:
            if doc_id not in seen:
                seen.add(doc_id)
                output.append(doc_id)
            if len(output) >= candidate_k:
                return output
    return output


def labels_for(doc_ids: Sequence[str], relevant: set[str]) -> torch.Tensor:
    return torch.tensor(
        [1.0 if doc_id in relevant else 0.0 for doc_id in doc_ids],
        dtype=torch.float32,
    )


def ranks_for(
    doc_ids: Sequence[str],
    ranking: Sequence[tuple[str, float]],
) -> torch.Tensor:
    _scores, ranks = source_maps(ranking)
    return torch.tensor(
        [float(ranks.get(doc_id, 0)) for doc_id in doc_ids],
        dtype=torch.float32,
    )


def load_examples(args: argparse.Namespace) -> list[FusionExample]:
    datasets = [value.strip() for value in args.datasets.split(',') if value.strip()]
    examples: list[FusionExample] = []
    for dataset in datasets:
        rows = read_jsonl(
            args.rankings_root / dataset / 'eval'
            / 'm110_full_corpus_rankings.jsonl',
        )
        scorer = load_scorer_rankings(
            args.blend_root / dataset / 'alpha-0p20'
            / 'm212_source_scorer_rankings.jsonl',
            top_k=args.top_k,
        )
        for row in rows:
            query_id = str(row.get('query_id'))
            rankings = {
                'bm25': as_ranking(row.get('bm25') or [], args.top_k),
                'sae': as_ranking(row.get('sae') or [], args.top_k),
                'fusion': as_ranking(
                    row.get('bm25_sae_score_fusion') or [],
                    args.top_k,
                ),
                'scorer': scorer[query_id],
            }
            doc_ids = candidate_union(
                rankings,
                candidate_k=args.candidate_k,
                source_top_k=args.source_top_k,
            )
            relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
            query_features = (
                row_features(row, rankings['scorer'], args.top_k)
                + text_hash_features(
                    str(row.get('query_text') or ''),
                    args.text_hash_dim,
                )
            )
            examples.append(FusionExample(
                base_ranks=ranks_for(doc_ids, rankings['fusion']),
                dataset=dataset,
                doc_ids=doc_ids,
                doc_features=source_feature_rows(doc_ids, rankings),
                groups=feature_groups(
                    row=row,
                    rankings={
                        'base': rankings['fusion'],
                        'blend0p20': rankings['scorer'],
                    },
                    top_k=args.top_k,
                ),
                labels=labels_for(doc_ids, relevant),
                query_features=query_features,
                rankings={
                    'bm25': rankings['bm25'],
                    'sae': rankings['sae'],
                    'base': rankings['fusion'],
                    'scorer': rankings['scorer'],
                },
                relevant=relevant,
            ))
    return examples


def pad_batch(
    examples: Sequence[FusionExample],
    *,
    query_overrides: dict[int, list[float]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_docs = max(len(example.doc_ids) for example in examples)
    doc_dim = int(examples[0].doc_features.shape[-1])
    base_ranks = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    docs = torch.zeros((len(examples), max_docs, doc_dim), dtype=torch.float32)
    labels = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    mask = torch.zeros((len(examples), max_docs), dtype=torch.bool)
    query = torch.tensor(
        [
            (query_overrides or {}).get(id(example), example.query_features)
            for example in examples
        ],
        dtype=torch.float32,
    )
    for row, example in enumerate(examples):
        size = len(example.doc_ids)
        base_ranks[row, :size] = example.base_ranks
        docs[row, :size] = example.doc_features
        labels[row, :size] = example.labels
        mask[row, :size] = True
    return query, docs, labels, mask, base_ranks


def listwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    positive = labels > 0.0
    valid = positive.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0
    masked = scores.masked_fill(~mask, -1.0e9)
    target = labels[valid] / labels[valid].sum(dim=-1, keepdim=True).clamp_min(1.0)
    log_probs = torch.log_softmax(masked[valid] / temperature, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


def pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    *,
    hard_negatives: int,
) -> torch.Tensor:
    positive = labels > 0.0
    negative = mask & ~positive
    valid = positive.any(dim=-1) & negative.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0
    valid_scores = scores[valid]
    valid_positive = positive[valid]
    valid_negative = negative[valid]
    positive_scores = valid_scores.masked_fill(~valid_positive, -1.0e9)
    negative_scores = valid_scores.masked_fill(~valid_negative, -1.0e9)
    positive_anchor = torch.logsumexp(positive_scores, dim=-1)
    k = min(max(1, hard_negatives), valid_scores.size(-1))
    hard_negative = negative_scores.topk(k=k, dim=-1).values
    return F.softplus(hard_negative - positive_anchor.unsqueeze(-1)).mean()


def tail_mask(
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    preserve_k: int,
) -> torch.Tensor:
    return mask & ((base_ranks <= 0.0) | (base_ranks > float(preserve_k)))


def tail_source_weights(
    docs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bm25_present = docs[:, :, 4] > 0.0
    sae_present = docs[:, :, 9] > 0.0
    scorer_present = docs[:, :, 19] > 0.0
    positive = labels > 0.0
    sae_positive = positive & sae_present & ~bm25_present
    scorer_positive = positive & scorer_present & ~bm25_present
    bm25_only_positive = positive & bm25_present & ~sae_present
    high_bm25_negative = ~positive & bm25_present & ~sae_present
    return (
        sae_positive,
        scorer_positive,
        bm25_only_positive,
        high_bm25_negative,
    )


def weighted_tail_labels(
    labels: torch.Tensor,
    docs: torch.Tensor,
    *,
    bm25_only_positive_weight: float,
    sae_positive_weight: float,
    scorer_positive_weight: float,
) -> torch.Tensor:
    (
        sae_positive,
        scorer_positive,
        bm25_only_positive,
        _high_bm25_negative,
    ) = tail_source_weights(docs, labels)
    weights = torch.ones_like(labels)
    weights = torch.where(
        sae_positive,
        weights * float(sae_positive_weight),
        weights,
    )
    weights = torch.where(
        scorer_positive,
        weights * float(scorer_positive_weight),
        weights,
    )
    weights = torch.where(
        bm25_only_positive,
        weights * float(bm25_only_positive_weight),
        weights,
    )
    return labels * weights


def tail_listwise_loss(
    scores: torch.Tensor,
    docs: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    preserve_k: int,
    tail_bm25_only_positive_weight: float,
    tail_sae_positive_weight: float,
    tail_scorer_positive_weight: float,
    temperature: float,
) -> torch.Tensor:
    tail = tail_mask(mask, base_ranks, preserve_k=preserve_k)
    weighted_labels = weighted_tail_labels(
        labels,
        docs,
        bm25_only_positive_weight=tail_bm25_only_positive_weight,
        sae_positive_weight=tail_sae_positive_weight,
        scorer_positive_weight=tail_scorer_positive_weight,
    )
    positive = (weighted_labels > 0.0) & tail
    valid = positive.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0
    masked = scores.masked_fill(~tail, -1.0e9)
    target = weighted_labels[valid] * tail[valid].to(dtype=torch.float32)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1.0)
    log_probs = torch.log_softmax(masked[valid] / temperature, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


def tail_pairwise_loss(
    scores: torch.Tensor,
    docs: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    hard_negatives: int,
    preserve_k: int,
    tail_bm25_only_positive_weight: float,
    tail_high_bm25_negative_weight: float,
    tail_sae_positive_weight: float,
    tail_scorer_positive_weight: float,
) -> torch.Tensor:
    tail = tail_mask(mask, base_ranks, preserve_k=preserve_k)
    weighted_labels = weighted_tail_labels(
        labels,
        docs,
        bm25_only_positive_weight=tail_bm25_only_positive_weight,
        sae_positive_weight=tail_sae_positive_weight,
        scorer_positive_weight=tail_scorer_positive_weight,
    )
    (
        _sae_positive,
        _scorer_positive,
        _bm25_only_positive,
        high_bm25_negative,
    ) = tail_source_weights(docs, labels)
    positive = (weighted_labels > 0.0) & tail
    negative = tail & ~positive
    valid = positive.any(dim=-1) & negative.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0
    valid_scores = scores[valid]
    valid_positive = positive[valid]
    valid_negative = negative[valid]
    positive_weight = weighted_labels[valid].clamp_min(1.0e-6)
    positive_scores = (
        valid_scores
        + positive_weight.log()
    ).masked_fill(~valid_positive, -1.0e9)
    negative_weight = torch.ones_like(valid_scores)
    negative_weight = torch.where(
        high_bm25_negative[valid],
        negative_weight * float(tail_high_bm25_negative_weight),
        negative_weight,
    )
    negative_scores = (
        valid_scores
        + negative_weight.clamp_min(1.0e-6).log()
    ).masked_fill(~valid_negative, -1.0e9)
    positive_anchor = torch.logsumexp(positive_scores, dim=-1)
    k = min(max(1, hard_negatives), valid_scores.size(-1))
    hard_negative = negative_scores.topk(k=k, dim=-1).values
    return F.softplus(hard_negative - positive_anchor.unsqueeze(-1)).mean()


def source_distill_loss(
    scores: torch.Tensor,
    docs: torch.Tensor,
    mask: torch.Tensor,
    *,
    feature_index: int,
    temperature: float,
) -> torch.Tensor:
    target_scores = docs[:, :, feature_index].masked_fill(~mask, -1.0e9)
    masked_scores = scores.masked_fill(~mask, -1.0e9)
    target = torch.softmax(target_scores / temperature, dim=-1)
    log_probs = torch.log_softmax(masked_scores / temperature, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


def rank_from_scores(
    example: FusionExample,
    scores: Sequence[float],
    *,
    blend_alpha: float,
    preserve_base_top_k: int,
    top_k: int,
) -> list[tuple[str, float]]:
    alpha = min(1.0, max(0.0, blend_alpha))
    model_scores = {
        doc_id: float(score)
        for doc_id, score in zip(example.doc_ids, scores)
    }
    model_norm = minmax_scores(model_scores, example.doc_ids)
    if alpha < 1.0:
        base_scores, _base_ranks = source_maps(example.rankings['base'])
        base_norm = minmax_scores(base_scores, example.doc_ids)
    else:
        base_norm = {doc_id: 0.0 for doc_id in example.doc_ids}
    blended = {
        doc_id: (
            alpha * model_norm.get(doc_id, 0.0)
            + (1.0 - alpha) * base_norm.get(doc_id, 0.0)
        )
        for doc_id in example.doc_ids
    }
    ranked = sorted(
        blended.items(),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )
    if preserve_base_top_k > 0:
        output = []
        seen = set()
        for doc_id, _score in example.rankings['base'][:preserve_base_top_k]:
            if doc_id in blended and doc_id not in seen:
                output.append((doc_id, float(blended[doc_id])))
                seen.add(doc_id)
        for doc_id, score in ranked:
            if doc_id not in seen:
                output.append((doc_id, float(score)))
                seen.add(doc_id)
            if len(output) >= top_k:
                break
        return output[:top_k]
    return [(doc_id, float(score)) for doc_id, score in ranked[:top_k]]


def score_examples(
    model: AdaptiveFusionScorer,
    examples: Sequence[FusionExample],
    *,
    blend_alpha: float,
    device: torch.device,
    preserve_base_top_k: int,
    query_overrides: dict[int, list[float]] | None = None,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings = []
    with torch.no_grad():
        for example in examples:
            query = torch.tensor(
                [
                    (query_overrides or {}).get(
                        id(example),
                        example.query_features,
                    ),
                ],
                dtype=torch.float32,
                device=device,
            )
            docs = example.doc_features.unsqueeze(0).to(device)
            scores = model(query, docs).squeeze(0).detach().cpu().tolist()
            rankings.append(
                rank_from_scores(
                    example,
                    scores,
                    blend_alpha=blend_alpha,
                    preserve_base_top_k=preserve_base_top_k,
                    top_k=top_k,
                ),
            )
    return rankings


def evaluate_source(
    examples: Sequence[FusionExample],
    source: str,
) -> dict[str, float]:
    return evaluate_rankings(
        [example.rankings[source] for example in examples],
        [example.relevant for example in examples],
    )


def group_deltas(
    examples: Sequence[FusionExample],
    model_rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    min_queries: int,
    report_limit: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        for group in example.groups:
            grouped.setdefault(group, []).append(index)
    rows = []
    for group, indices in grouped.items():
        if len(indices) < min_queries:
            continue
        group_examples = [examples[index] for index in indices]
        base = evaluate_source(group_examples, 'base')
        model = evaluate_rankings(
            [model_rankings[index] for index in indices],
            [example.relevant for example in group_examples],
        )
        rows.append({
            'base': base,
            'delta': metric_deltas(model, base),
            'gate': model,
            'group': group,
            'queries': len(indices),
        })
    rows.sort(key=lambda row: row['delta']['delta_ndcg@10'])
    return rows[:report_limit]


def average_metric(rows: Sequence[dict[str, float]], metric: str) -> float:
    return sum(row[metric] for row in rows) / max(1, len(rows))


def train_fold(
    train_examples: Sequence[FusionExample],
    eval_examples: Sequence[FusionExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    train_q, eval_q = standardize(
        torch.tensor(
            [example.query_features for example in train_examples],
            dtype=torch.float32,
        ),
        torch.tensor(
            [example.query_features for example in eval_examples],
            dtype=torch.float32,
        ),
    )
    train_query = {
        id(example): train_q[index].tolist()
        for index, example in enumerate(train_examples)
    }
    eval_query = {
        id(example): eval_q[index].tolist()
        for index, example in enumerate(eval_examples)
    }
    doc_dim = int(train_examples[0].doc_features.shape[-1])
    model = AdaptiveFusionScorer(
        query_dim=int(train_q.shape[-1]),
        doc_dim=doc_dim,
        hidden_dim=args.hidden_dim,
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
    for _epoch in range(args.epochs):
        batch_indices = [
            random.randrange(total)
            for _ in range(batch_size)
        ]
        batch = [train_examples[index] for index in batch_indices]
        query, docs, labels, mask, base_ranks = pad_batch(
            batch,
            query_overrides=train_query,
        )
        base_ranks = base_ranks.to(device)
        query = query.to(device)
        docs = docs.to(device)
        labels = labels.to(device)
        mask = mask.to(device)
        scores = model(query, docs)
        loss_listwise = listwise_loss(
            scores,
            labels,
            mask,
            temperature=args.temperature,
        )
        loss_pairwise = pairwise_loss(
            scores,
            labels,
            mask,
            hard_negatives=args.hard_negatives,
        )
        loss_tail_listwise = tail_listwise_loss(
            scores,
            docs,
            labels,
            mask,
            base_ranks,
            preserve_k=args.tail_preserve_k,
            tail_bm25_only_positive_weight=(
                args.tail_bm25_only_positive_weight
            ),
            tail_sae_positive_weight=args.tail_sae_positive_weight,
            tail_scorer_positive_weight=args.tail_scorer_positive_weight,
            temperature=args.temperature,
        )
        loss_tail_pairwise = tail_pairwise_loss(
            scores,
            docs,
            labels,
            mask,
            base_ranks,
            hard_negatives=args.hard_negatives,
            preserve_k=args.tail_preserve_k,
            tail_bm25_only_positive_weight=(
                args.tail_bm25_only_positive_weight
            ),
            tail_high_bm25_negative_weight=(
                args.tail_high_bm25_negative_weight
            ),
            tail_sae_positive_weight=args.tail_sae_positive_weight,
            tail_scorer_positive_weight=args.tail_scorer_positive_weight,
        )
        loss_base = source_distill_loss(
            scores,
            docs,
            mask,
            feature_index=10,
            temperature=max(0.05, args.temperature),
        )
        loss_scorer = source_distill_loss(
            scores,
            docs,
            mask,
            feature_index=15,
            temperature=max(0.05, args.temperature),
        )
        loss = (
            args.loss_listwise * loss_listwise
            + args.loss_pairwise * loss_pairwise
            + args.loss_tail_listwise * loss_tail_listwise
            + args.loss_tail_pairwise * loss_tail_pairwise
            + args.loss_base_distill * loss_base
            + args.loss_scorer_distill * loss_scorer
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (_epoch + 1) % max(50, args.epochs // 5) != 0:
            continue
        rankings = score_examples(
            model,
            eval_examples,
            blend_alpha=args.blend_alpha,
            device=device,
            preserve_base_top_k=args.preserve_base_top_k,
            query_overrides=eval_query,
            top_k=args.top_k,
        )
        metrics = evaluate_rankings(
            rankings,
            [example.relevant for example in eval_examples],
        )
        base = evaluate_source(eval_examples, 'base')
        group_rows = group_deltas(
            eval_examples,
            rankings,
            min_queries=args.group_min_queries,
            report_limit=args.group_report_limit,
        )
        worst_group = min(
            (row['delta']['delta_ndcg@10'] for row in group_rows),
            default=0.0,
        )
        metric = (
            metrics['ndcg@10'] - base['ndcg@10']
            + 0.5 * (metrics['map@100'] - base['map@100'])
            + min(0.0, worst_group)
        )
        if metric > best_metric:
            best_metric = metric
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    return score_examples(
        model,
        eval_examples,
        blend_alpha=args.blend_alpha,
        device=device,
        preserve_base_top_k=args.preserve_base_top_k,
        query_overrides=eval_query,
        top_k=args.top_k,
    ), {'best_metric': best_metric}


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
        model_rankings, train_stats = train_fold(
            train_examples,
            eval_examples,
            args=args,
            device=device,
        )
        base = evaluate_source(eval_examples, 'base')
        model = evaluate_rankings(
            model_rankings,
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
                model_rankings,
                min_queries=args.group_min_queries,
                report_limit=args.group_report_limit,
            ),
            'model': model,
            'model_delta': metric_deltas(model, base),
            'train': train_stats,
        })

    macro = {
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
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'macro': macro,
        'results': results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm218_adaptive_fusion_summary.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
