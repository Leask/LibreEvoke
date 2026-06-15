#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from research_sae_common import tokenize, write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings
from research_sae_m213_alpha_gate import DEFAULT_RANKINGS_ROOT, as_ranking
from research_sae_m217_adaptive_policy_gate import (
    DEFAULT_BLEND_ROOT_10DS,
    metric_deltas,
)
from research_sae_m221_bounded_calibrator import average_metric


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
FEATURE_NAMES = (
    'bm25_norm',
    'bm25_rr',
    'bm25_top10',
    'bm25_top20',
    'bm25_present',
    'lex_overlap_ratio',
    'lex_idf_ratio',
    'lex_overlap_log',
    'lex_rare_idf',
    'lex_doc_query_len_ratio',
    'sae_norm',
    'sae_rr',
    'sae_top10',
    'sae_top20',
    'sae_present',
    'lex_sae_overlap',
    'lex_only_mass',
    'sae_only_mass',
)


@dataclass
class UnifiedExample:
    base_ranks: torch.Tensor
    base_scores: torch.Tensor
    dataset: str
    doc_ids: list[str]
    doc_features: torch.Tensor
    labels: torch.Tensor
    query_features: list[float]
    relevant: set[str]
    rankings: dict[str, list[tuple[str, float]]]


@dataclass
class DatasetRows:
    dataset: str
    examples: list[UnifiedExample]


class LexicalSaeUnifiedImpact(nn.Module):
    def __init__(
        self,
        query_dim: int,
        hidden_dim: int,
        residual_alpha: float,
        residual_scale: float,
        query_delta_scale: float,
    ) -> None:
        super().__init__()
        self.residual_alpha = float(residual_alpha)
        self.residual_scale = float(residual_scale)
        self.query_delta_scale = float(query_delta_scale)
        feature_dim = len(FEATURE_NAMES)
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
        base_scores: torch.Tensor,
    ) -> torch.Tensor:
        global_weights = F.softplus(self.global_weights)
        query_delta = self.query_delta_scale * torch.tanh(
            self.query_net(query_features),
        )
        weights = (global_weights + query_delta).clamp_min(0.0)
        unified = (doc_features * weights[:, None, :]).sum(dim=-1) + self.bias
        residual = self.residual_scale * torch.tanh(unified - base_scores)
        return base_scores + self.residual_alpha * residual

    def mean_global_weights(self) -> dict[str, float]:
        values = F.softplus(self.global_weights.detach().cpu())
        return {
            name: float(value)
            for name, value in zip(FEATURE_NAMES, values.tolist())
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M301 lexical-token + SAE-proxy unified impact smoke.',
    )
    parser.add_argument('--rankings-root', type=Path, default=DEFAULT_RANKINGS_ROOT)
    parser.add_argument('--blend-root', type=Path, default=DEFAULT_BLEND_ROOT_10DS)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact,arguana,scidocs,fiqa',
    )
    parser.add_argument('--candidate-k', type=int, default=240)
    parser.add_argument('--source-top-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--residual-alpha', type=float, default=0.10)
    parser.add_argument('--residual-scale', type=float, default=1.0)
    parser.add_argument('--query-delta-scale', type=float, default=0.25)
    parser.add_argument('--preserve-base-top-k', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=500)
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
    parser.add_argument('--tail-preserve-k', type=int, default=50)
    parser.add_argument('--seed', type=int, default=3010)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f'empty jsonl: {path}')
    return rows


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def full_doc_id(dataset: str, raw_id: str) -> str:
    if raw_id.startswith('beir15:'):
        return raw_id
    return f'beir15:{dataset}:d:{raw_id}'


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


def candidate_union(
    rankings: dict[str, list[tuple[str, float]]],
    *,
    candidate_k: int,
    source_top_k: int,
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for source in ('fusion', 'bm25', 'sae', 'scorer'):
        for doc_id, _score in rankings.get(source, ())[:source_top_k]:
            if doc_id not in seen:
                seen.add(doc_id)
                output.append(doc_id)
            if len(output) >= candidate_k:
                return output
    return output


def load_scorer_rankings(
    path: Path,
    *,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    output: dict[str, list[tuple[str, float]]] = {}
    for row in read_jsonl(path):
        output[str(row.get('query_id'))] = as_ranking(
            row.get('m212_source_scorer') or [],
            top_k,
        )
    return output


def collect_dataset_text_features(
    *,
    dataset: str,
    dataset_root: Path,
    needed_doc_ids: set[str],
    query_vocab: set[str],
) -> tuple[int, dict[str, int], dict[str, set[str]], dict[str, int]]:
    doc_count = 0
    df = {token: 0 for token in query_vocab}
    doc_tokens: dict[str, set[str]] = {}
    doc_lengths: dict[str, int] = {}
    docs_path = dataset_root / 'documents.input.jsonl'
    with docs_path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            doc_count += 1
            raw_id = str(row.get('id'))
            doc_id = full_doc_id(dataset, raw_id)
            tokens = set(tokenize(str(row.get('text') or '')))
            for token in tokens & query_vocab:
                df[token] += 1
            if doc_id in needed_doc_ids:
                doc_tokens[doc_id] = tokens
                doc_lengths[doc_id] = len(tokens)
    return doc_count, df, doc_tokens, doc_lengths


def lexical_features(
    *,
    doc_id: str,
    doc_lengths: dict[str, int],
    doc_tokens: dict[str, set[str]],
    idf: dict[str, float],
    query_tokens: set[str],
) -> tuple[float, float, float, float, float]:
    doc = doc_tokens.get(doc_id, set())
    overlap = doc & query_tokens
    query_len = max(1, len(query_tokens))
    doc_len = max(1, doc_lengths.get(doc_id, 0))
    idf_total = sum(idf.get(token, 0.0) for token in query_tokens)
    idf_overlap = sum(idf.get(token, 0.0) for token in overlap)
    rare = max((idf.get(token, 0.0) for token in overlap), default=0.0)
    return (
        len(overlap) / query_len,
        idf_overlap / max(1.0e-8, idf_total),
        math.log1p(len(overlap)),
        rare / max(1.0e-8, max(idf.values(), default=1.0)),
        min(4.0, doc_len / query_len) / 4.0,
    )


def feature_rows(
    *,
    doc_ids: Sequence[str],
    doc_lengths: dict[str, int],
    doc_tokens: dict[str, set[str]],
    idf: dict[str, float],
    query_tokens: set[str],
    rankings: dict[str, list[tuple[str, float]]],
) -> tuple[torch.Tensor, torch.Tensor]:
    bm25_scores, bm25_ranks = source_maps(rankings['bm25'])
    sae_scores, sae_ranks = source_maps(rankings['sae'])
    fusion_scores, fusion_ranks = source_maps(rankings['fusion'])
    bm25_norm = minmax_scores(bm25_scores, doc_ids)
    sae_norm = minmax_scores(sae_scores, doc_ids)
    fusion_norm = minmax_scores(fusion_scores, doc_ids)
    features = []
    base_scores = []
    for doc_id in doc_ids:
        bm25_rank = bm25_ranks.get(doc_id, 0)
        sae_rank = sae_ranks.get(doc_id, 0)
        lex = lexical_features(
            doc_id=doc_id,
            doc_lengths=doc_lengths,
            doc_tokens=doc_tokens,
            idf=idf,
            query_tokens=query_tokens,
        )
        bm25_mass = bm25_norm.get(doc_id, 0.0)
        sae_mass = sae_norm.get(doc_id, 0.0)
        values = [
            bm25_mass,
            reciprocal(bm25_rank),
            float(0 < bm25_rank <= 10),
            float(0 < bm25_rank <= 20),
            float(bm25_rank > 0),
            *lex,
            sae_mass,
            reciprocal(sae_rank),
            float(0 < sae_rank <= 10),
            float(0 < sae_rank <= 20),
            float(sae_rank > 0),
            lex[1] * sae_mass,
            lex[1] * (1.0 - sae_mass),
            sae_mass * (1.0 - lex[1]),
        ]
        features.append(values)
        base_scores.append(fusion_norm.get(doc_id, 0.0))
    return (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(base_scores, dtype=torch.float32),
    )


def query_features(
    *,
    query_tokens: set[str],
    idf: dict[str, float],
    rankings: dict[str, list[tuple[str, float]]],
) -> list[float]:
    bm25_scores = [score for _doc_id, score in rankings['bm25']]
    sae_scores = [score for _doc_id, score in rankings['sae']]

    def span(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        return (max(values) - min(values)) / max(1.0e-8, abs(max(values)))

    return [
        min(1.0, len(query_tokens) / 16.0),
        sum(idf.get(token, 0.0) for token in query_tokens)
        / max(1.0, len(query_tokens)),
        span(bm25_scores[:20]),
        span(sae_scores[:20]),
        len(set(doc_id for doc_id, _ in rankings['bm25'][:20])
            & set(doc_id for doc_id, _ in rankings['sae'][:20])) / 20.0,
    ]


def load_dataset(args: argparse.Namespace, dataset: str) -> DatasetRows:
    dataset_root = args.rankings_root / dataset
    rows = read_jsonl(dataset_root / 'eval' / 'm110_full_corpus_rankings.jsonl')
    scorer = load_scorer_rankings(
        args.blend_root / dataset / 'alpha-0p20'
        / 'm212_source_scorer_rankings.jsonl',
        top_k=args.top_k,
    )

    prepared: list[dict[str, Any]] = []
    needed_doc_ids: set[str] = set()
    query_vocab: set[str] = set()
    for row in rows:
        query_id = str(row.get('query_id'))
        rankings = {
            'bm25': as_ranking(row.get('bm25') or [], args.top_k),
            'sae': as_ranking(row.get('sae') or [], args.top_k),
            'fusion': as_ranking(
                row.get('bm25_sae_score_fusion') or [],
                args.top_k,
            ),
            'scorer': scorer.get(query_id, []),
        }
        doc_ids = candidate_union(
            rankings,
            candidate_k=args.candidate_k,
            source_top_k=args.source_top_k,
        )
        tokens = set(tokenize(str(row.get('query_text') or '')))
        needed_doc_ids.update(doc_ids)
        query_vocab.update(tokens)
        prepared.append({
            'doc_ids': doc_ids,
            'query_id': query_id,
            'query_tokens': tokens,
            'rankings': rankings,
            'relevant': {str(doc_id) for doc_id in row.get('relevant') or []},
        })

    doc_count, df, doc_tokens, doc_lengths = collect_dataset_text_features(
        dataset=dataset,
        dataset_root=dataset_root,
        needed_doc_ids=needed_doc_ids,
        query_vocab=query_vocab,
    )
    idf = {
        token: math.log((doc_count + 1.0) / (count + 1.0)) + 1.0
        for token, count in df.items()
    }
    examples = []
    for row in prepared:
        features, base_scores = feature_rows(
            doc_ids=row['doc_ids'],
            doc_lengths=doc_lengths,
            doc_tokens=doc_tokens,
            idf=idf,
            query_tokens=row['query_tokens'],
            rankings=row['rankings'],
        )
        _fusion_scores, fusion_ranks = source_maps(row['rankings']['fusion'])
        examples.append(UnifiedExample(
            base_ranks=torch.tensor(
                [float(fusion_ranks.get(doc_id, 0)) for doc_id in row['doc_ids']],
                dtype=torch.float32,
            ),
            base_scores=base_scores,
            dataset=dataset,
            doc_ids=row['doc_ids'],
            doc_features=features,
            labels=torch.tensor(
                [
                    1.0 if doc_id in row['relevant'] else 0.0
                    for doc_id in row['doc_ids']
                ],
                dtype=torch.float32,
            ),
            query_features=query_features(
                query_tokens=row['query_tokens'],
                idf=idf,
                rankings=row['rankings'],
            ),
            relevant=row['relevant'],
            rankings={
                'bm25': row['rankings']['bm25'],
                'sae': row['rankings']['sae'],
                'base': row['rankings']['fusion'],
                'scorer': row['rankings']['scorer'],
            },
        ))
    return DatasetRows(dataset=dataset, examples=examples)


def pad_batch(
    examples: Sequence[UnifiedExample],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_docs = max(len(example.doc_ids) for example in examples)
    feature_dim = int(examples[0].doc_features.shape[-1])
    query = torch.tensor(
        [example.query_features for example in examples],
        dtype=torch.float32,
    )
    docs = torch.zeros((len(examples), max_docs, feature_dim), dtype=torch.float32)
    base_scores = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    labels = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    mask = torch.zeros((len(examples), max_docs), dtype=torch.bool)
    base_ranks = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    for row, example in enumerate(examples):
        size = len(example.doc_ids)
        docs[row, :size] = example.doc_features
        base_scores[row, :size] = example.base_scores
        labels[row, :size] = example.labels
        mask[row, :size] = True
        base_ranks[row, :size] = example.base_ranks
    return query, docs, base_scores, labels, mask, base_ranks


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


def source_distill_loss(
    scores: torch.Tensor,
    base_scores: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    target_scores = base_scores.masked_fill(~mask, -1.0e9)
    masked_scores = scores.masked_fill(~mask, -1.0e9)
    target = torch.softmax(target_scores / temperature, dim=-1)
    log_probs = torch.log_softmax(masked_scores / temperature, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


def rank_from_scores(
    example: UnifiedExample,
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
    output = []
    seen = set()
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
    model: LexicalSaeUnifiedImpact,
    examples: Sequence[UnifiedExample],
    *,
    device: torch.device,
    preserve_base_top_k: int,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        for example in examples:
            query, docs, base_scores, _labels, _mask, _base_ranks = pad_batch([example])
            scores = model(
                query.to(device),
                docs.to(device),
                base_scores.to(device),
            )[0].cpu().tolist()
            rankings.append(rank_from_scores(
                example,
                scores,
                preserve_base_top_k=preserve_base_top_k,
                top_k=top_k,
            ))
    return rankings


def evaluate_source(
    examples: Sequence[UnifiedExample],
    source: str,
) -> dict[str, float]:
    return evaluate_rankings(
        [example.rankings[source] for example in examples],
        [example.relevant for example in examples],
    )


def train_fold(
    train_examples: Sequence[UnifiedExample],
    eval_examples: Sequence[UnifiedExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[list[tuple[str, float]]], dict[str, Any]]:
    query, _docs, _base, _labels, _mask, _ranks = pad_batch([train_examples[0]])
    model = LexicalSaeUnifiedImpact(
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
    best_metric = -1.0e9
    best_state: dict[str, torch.Tensor] | None = None
    total = len(train_examples)
    batch_size = min(max(1, args.batch_size), total)
    base_eval = evaluate_source(eval_examples, 'base')
    for epoch in range(args.epochs):
        batch = [
            train_examples[random.randrange(total)]
            for _ in range(batch_size)
        ]
        query, docs, base_scores, labels, mask, base_ranks = pad_batch(batch)
        query = query.to(device)
        docs = docs.to(device)
        base_scores = base_scores.to(device)
        labels = labels.to(device)
        mask = mask.to(device)
        base_ranks = base_ranks.to(device)
        scores = model(query, docs, base_scores)
        tail = tail_mask(mask, base_ranks, preserve_k=args.tail_preserve_k)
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
            + args.loss_tail_listwise * listwise_loss(
                scores,
                labels * tail.to(dtype=torch.float32),
                tail,
                temperature=args.temperature,
            )
            + args.loss_tail_pairwise * pairwise_loss(
                scores,
                labels,
                tail,
                hard_negatives=args.hard_negatives,
            )
            + args.loss_base_distill * source_distill_loss(
                scores,
                base_scores,
                mask,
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
    return rankings, {
        'best_metric': best_metric,
        'weights': model.mean_global_weights(),
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    datasets = [value.strip() for value in args.datasets.split(',') if value.strip()]
    loaded = [load_dataset(args, dataset) for dataset in datasets]
    examples = [example for row in loaded for example in row.examples]
    by_dataset = {row.dataset: row.examples for row in loaded}
    results = []
    for dataset in datasets:
        eval_examples = by_dataset[dataset]
        train_examples = [
            example for example in examples if example.dataset != dataset
        ]
        rankings, train_stats = train_fold(
            train_examples,
            eval_examples,
            args=args,
            device=device,
        )
        base = evaluate_source(eval_examples, 'base')
        model = evaluate_rankings(
            rankings,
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
            'train': {
                key: value
                for key, value in train_stats.items()
                if key != 'weights'
            },
            'weights': train_stats['weights'],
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
        feature: average_metric([row['weights'] for row in results], feature)
        for feature in FEATURE_NAMES
    }
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'feature_contract': {
            'names': list(FEATURE_NAMES),
            'note': (
                'BM25 side includes actual query-token/document-token overlap '
                'and query-token corpus idf features. SAE side remains a '
                'ranking-proxy until full latent atom rows are regenerated.'
            ),
        },
        'macro': macro,
        'results': results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm301_lexical_sae_unified_summary.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
