#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from research_sae_common import write_json
from research_sae_m1020_token_hidden_posting_sae import (
    average,
    evaluate,
    jsonable_config,
    normalize_scores,
)
from research_sae_m1050_broad_atom_posting_terms import (
    aggregate_rows,
    prepare_dataset,
)


METRICS = ('recall_at_100', 'mrr_at_20', 'ndcg_at_10', 'map_at_100')


@dataclass
class AdmissionExample:
    dataset: str
    query_id: str
    doc_ids: list[str]
    features: torch.Tensor
    anchor: torch.Tensor
    labels: torch.Tensor


class AdmissionScorer(nn.Module):
    def __init__(
        self,
        *,
        feature_dim: int,
        hidden_dim: int,
        residual_alpha: float,
    ) -> None:
        super().__init__()
        self.residual_alpha = float(residual_alpha)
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

    def forward(self, features: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        delta = torch.tanh(self.net(features).squeeze(-1))
        return anchor + self.residual_alpha * delta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M338: learn a compact admission policy from deep BM25/atom score '
            'maps without rebuilding encoder or posting caches.'
        ),
    )
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--candidate-cache-dir', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--variant', default='df_le_0p25')
    parser.add_argument('--seed', type=int, default=1050)
    parser.add_argument('--split-seed', type=int)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--source-top-k', type=int, default=1000)
    parser.add_argument('--admit-top-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--unified-candidate-scale',
        type=float,
        action='append',
        default=[],
    )
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=64)
    parser.add_argument('--max-pairs-per-dataset', type=int, default=512)
    parser.add_argument('--positives-per-query', type=int, default=2)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--background-docs-per-dataset', type=int, default=0)
    parser.add_argument('--max-train-positives-per-query', type=int, default=128)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--hidden-dim', type=int, default=96)
    parser.add_argument('--residual-alpha', type=float, default=0.35)
    parser.add_argument('--learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.20)
    parser.add_argument('--listwise-weight', type=float, default=0.45)
    parser.add_argument('--pairwise-weight', type=float, default=0.75)
    parser.add_argument('--bce-weight', type=float, default=0.10)
    parser.add_argument('--base-distill-weight', type=float, default=0.02)
    parser.add_argument('--margin', type=float, default=0.04)
    parser.add_argument('--hard-negatives', type=int, default=96)
    parser.add_argument('--pairwise-positives', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def signed_log1p(value: float) -> float:
    if value < 0.0:
        return -torch.log1p(torch.tensor(abs(float(value)))).item()
    return torch.log1p(torch.tensor(float(value))).item()


def load_surface(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f'{path}: expected dict payload')
    surface = payload.get('surface')
    if not isinstance(surface, dict):
        raise KeyError(f'{path}: missing surface dict')
    return dict(payload.get('config', {})), surface


def cache_path_for_dataset(cache_dir: Path, dataset: str) -> Path:
    matches = sorted(cache_dir.glob(f'{dataset}_*.pt'))
    if not matches:
        raise FileNotFoundError(f'{dataset}: no candidate cache in {cache_dir}')
    if len(matches) > 1:
        raise RuntimeError(
            f'{dataset}: multiple candidate caches, pass a clean cache dir: '
            f'{matches[:3]}',
        )
    return matches[0]


def top_indices(scores: Mapping[int, float], top_k: int) -> list[int]:
    rows = sorted(
        scores.items(),
        key=lambda item: (float(item[1]), -int(item[0])),
        reverse=True,
    )
    return [int(index) for index, _score in rows[:top_k]]


def rank_map(indexes: Sequence[int]) -> dict[int, int]:
    return {int(index): rank for rank, index in enumerate(indexes, start=1)}


def make_ranking(
    doc_ids: Sequence[str],
    scores: Mapping[int, float],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    rows = sorted(
        scores.items(),
        key=lambda item: (float(item[1]), -int(item[0])),
        reverse=True,
    )
    return [
        (doc_ids[int(index)], float(score))
        for index, score in rows[:top_k]
        if 0 <= int(index) < len(doc_ids)
    ]


def unified_score_map(
    lex_norm: Mapping[int, float],
    atom_norm: Mapping[int, float],
    *,
    scale: float,
) -> dict[int, float]:
    indexes = set(lex_norm) | set(atom_norm)
    return {
        int(index): (
            float(lex_norm.get(index, 0.0))
            + float(scale) * float(atom_norm.get(index, 0.0))
        )
        for index in indexes
    }


def build_feature(
    *,
    doc_index: int,
    lex_norm: Mapping[int, float],
    atom_norm: Mapping[int, float],
    lex_raw: Mapping[int, float],
    atom_raw: Mapping[int, float],
    lex_ranks: Mapping[int, int],
    atom_ranks: Mapping[int, int],
    unified_ranks: Sequence[Mapping[int, int]],
    source_top_k: int,
    lex_score_count: int,
    atom_score_count: int,
    candidate_count: int,
) -> list[float]:
    lex_score = float(lex_norm.get(doc_index, 0.0))
    atom_score = float(atom_norm.get(doc_index, 0.0))
    lex_rank = float(lex_ranks.get(doc_index, source_top_k + 1))
    atom_rank = float(atom_ranks.get(doc_index, source_top_k + 1))
    unified_rank_values = [
        float(ranks.get(doc_index, source_top_k + 1))
        for ranks in unified_ranks
    ]
    best_unified_rank = min(unified_rank_values or [source_top_k + 1.0])
    best_rank = min(lex_rank, atom_rank, best_unified_rank)
    rank_floor = float(source_top_k + 1)
    has_lex = 1.0 if doc_index in lex_ranks else 0.0
    has_atom = 1.0 if doc_index in atom_ranks else 0.0
    has_unified = 1.0 if best_unified_rank <= source_top_k else 0.0
    source_count = has_lex + has_atom + has_unified
    return [
        lex_score,
        atom_score,
        max(lex_score, atom_score),
        lex_score + atom_score,
        lex_score * atom_score,
        signed_log1p(float(lex_raw.get(doc_index, 0.0))),
        signed_log1p(float(atom_raw.get(doc_index, 0.0))),
        has_lex,
        has_atom,
        has_unified,
        source_count,
        1.0 / lex_rank,
        1.0 / atom_rank,
        1.0 / best_unified_rank,
        1.0 / best_rank,
        1.0 - min(1.0, lex_rank / rank_floor),
        1.0 - min(1.0, atom_rank / rank_floor),
        1.0 - min(1.0, best_unified_rank / rank_floor),
        1.0 - min(1.0, best_rank / rank_floor),
        torch.log1p(torch.tensor(float(lex_score_count))).item(),
        torch.log1p(torch.tensor(float(atom_score_count))).item(),
        torch.log1p(torch.tensor(float(candidate_count))).item(),
    ]


def select_train_positive_indexes(
    *,
    qrel_indexes: set[int],
    lex_norm: Mapping[int, float],
    atom_norm: Mapping[int, float],
    max_count: int,
) -> list[int]:
    present = [
        index for index in qrel_indexes
        if index in lex_norm or index in atom_norm
    ]
    present.sort(
        key=lambda index: (
            float(lex_norm.get(index, 0.0))
            + 0.5 * float(atom_norm.get(index, 0.0)),
            -int(index),
        ),
        reverse=True,
    )
    return present[:max_count] if max_count > 0 else present


def build_examples_for_dataset(
    *,
    dataset: str,
    dataset_info: Mapping[str, Any],
    surface: Mapping[str, Any],
    variant: str,
    args: argparse.Namespace,
) -> tuple[list[AdmissionExample], list[AdmissionExample], dict[str, Any]]:
    dataset_seed = args.seed + sum(ord(char) for char in dataset)
    rng = random.Random(dataset_seed)
    doc_ids = [str(doc_id) for doc_id in surface['doc_ids']]
    query_ids = [str(query_id) for query_id in surface['query_ids']]
    doc_index_by_id = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    qrels = dataset_info['qrels']
    variant_surface = surface[variant]
    train_ids_all = [str(query_id) for query_id in dataset_info['train_ids']]
    rng.shuffle(train_ids_all)
    train_ids = set(train_ids_all[:args.max_train_queries_per_dataset])
    heldout_ids = {str(query_id) for query_id in dataset_info['heldout_ids']}
    train_examples: list[AdmissionExample] = []
    heldout_examples: list[AdmissionExample] = []
    skipped_no_positive = 0
    candidate_sizes: list[int] = []
    for query_index, query_id in enumerate(query_ids):
        relevant_doc_ids = set(qrels.get(query_id, set()))
        if not relevant_doc_ids:
            continue
        split = (
            'train' if query_id in train_ids
            else 'heldout' if query_id in heldout_ids
            else 'skip'
        )
        if split == 'skip':
            continue
        lex_raw = surface['lex_scores'][query_index]
        atom_raw = variant_surface['atom_scores'][query_index]
        lex_norm = normalize_scores(lex_raw)
        atom_norm = normalize_scores(atom_raw)
        lex_top = top_indices(lex_norm, args.source_top_k)
        atom_top = top_indices(atom_norm, args.source_top_k)
        lex_ranks = rank_map(lex_top)
        atom_ranks = rank_map(atom_top)
        unified_ranks: list[dict[int, int]] = []
        candidate_indexes = set(lex_top) | set(atom_top)
        for scale in args.unified_candidate_scale:
            unified = unified_score_map(
                lex_norm,
                atom_norm,
                scale=float(scale),
            )
            unified_top = top_indices(unified, args.source_top_k)
            unified_ranks.append(rank_map(unified_top))
            candidate_indexes.update(unified_top)
        qrel_indexes = {
            doc_index_by_id[doc_id]
            for doc_id in relevant_doc_ids
            if doc_id in doc_index_by_id
        }
        if split == 'train':
            candidate_indexes.update(select_train_positive_indexes(
                qrel_indexes=qrel_indexes,
                lex_norm=lex_norm,
                atom_norm=atom_norm,
                max_count=args.max_train_positives_per_query,
            ))
        if not candidate_indexes:
            continue
        ordered = sorted(candidate_indexes)
        candidate_sizes.append(len(ordered))
        features = [
            build_feature(
                doc_index=index,
                lex_norm=lex_norm,
                atom_norm=atom_norm,
                lex_raw=lex_raw,
                atom_raw=atom_raw,
                lex_ranks=lex_ranks,
                atom_ranks=atom_ranks,
                unified_ranks=unified_ranks,
                source_top_k=args.source_top_k,
                lex_score_count=len(lex_norm),
                atom_score_count=len(atom_norm),
                candidate_count=len(ordered),
            )
            for index in ordered
        ]
        labels = [
            1.0 if doc_ids[index] in relevant_doc_ids else 0.0
            for index in ordered
        ]
        anchor = [
            float(lex_norm.get(index, 0.0))
            + 0.5 * float(atom_norm.get(index, 0.0))
            for index in ordered
        ]
        example = AdmissionExample(
            dataset=dataset,
            query_id=query_id,
            doc_ids=[doc_ids[index] for index in ordered],
            features=torch.tensor(features, dtype=torch.float32),
            anchor=torch.tensor(anchor, dtype=torch.float32),
            labels=torch.tensor(labels, dtype=torch.float32),
        )
        if split == 'train':
            if sum(labels) > 0.0:
                train_examples.append(example)
            else:
                skipped_no_positive += 1
        else:
            heldout_examples.append(example)
    stats = {
        'avg_candidates': average(candidate_sizes),
        'max_candidates': max(candidate_sizes, default=0),
        'train_positive_queries': len(train_examples),
        'heldout_queries': len(heldout_examples),
        'skipped_train_no_positive': skipped_no_positive,
    }
    return train_examples, heldout_examples, stats


def feature_norm(
    examples: Sequence[AdmissionExample],
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.cat([example.features for example in examples], dim=0)
    mean = rows.mean(dim=0)
    std = rows.std(dim=0)
    std = torch.where(std < 1.0e-6, torch.ones_like(std), std)
    return mean, std


def normalize_examples(
    examples: Sequence[AdmissionExample],
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> list[AdmissionExample]:
    output: list[AdmissionExample] = []
    mean = mean.to(device)
    std = std.to(device)
    for example in examples:
        output.append(AdmissionExample(
            dataset=example.dataset,
            query_id=example.query_id,
            doc_ids=list(example.doc_ids),
            features=(example.features.to(device) - mean) / std,
            anchor=example.anchor.to(device),
            labels=example.labels.to(device),
        ))
    return output


def admission_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    anchor: torch.Tensor,
    *,
    args: argparse.Namespace,
) -> torch.Tensor:
    positives = labels > 0.0
    negatives = ~positives
    if positives.sum() == 0 or negatives.sum() == 0:
        return scores.sum() * 0.0
    pos_scores = scores[positives]
    neg_scores = scores[negatives]
    if pos_scores.numel() > args.pairwise_positives:
        with torch.no_grad():
            selected = torch.topk(
                -pos_scores.detach(),
                k=args.pairwise_positives,
            ).indices
        pos_scores = pos_scores[selected]
    if neg_scores.numel() > args.hard_negatives:
        with torch.no_grad():
            selected = torch.topk(
                neg_scores.detach(),
                k=args.hard_negatives,
            ).indices
        neg_scores = neg_scores[selected]
    pairwise = F.softplus(
        neg_scores[:, None] - pos_scores[None, :] + args.margin,
    ).mean()
    target = labels / labels.sum().clamp_min(1.0)
    listwise = -(target * F.log_softmax(
        scores / args.temperature,
        dim=0,
    )).sum()
    pos_weight = torch.tensor(
        min(64.0, max(1.0, float((labels <= 0.0).sum()) / labels.sum().item())),
        device=scores.device,
    )
    bce = F.binary_cross_entropy_with_logits(
        scores,
        labels,
        pos_weight=pos_weight,
    )
    distill = F.mse_loss(scores, anchor)
    return (
        args.listwise_weight * listwise
        + args.pairwise_weight * pairwise
        + args.bce_weight * bce
        + args.base_distill_weight * distill
    )


def rankings_from_examples(
    examples: Sequence[AdmissionExample],
    *,
    model: AdmissionScorer | None,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    output: list[list[tuple[str, float]]] = []
    for example in examples:
        with torch.no_grad():
            if model is None:
                scores = example.anchor
            else:
                scores = model(example.features, example.anchor)
        order = torch.argsort(scores.detach().cpu(), descending=True)
        output.append([
            (example.doc_ids[int(index)], float(scores[int(index)].detach().cpu()))
            for index in order[:top_k]
        ])
    return output


def oracle_rankings_from_examples(
    examples: Sequence[AdmissionExample],
    *,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    output: list[list[tuple[str, float]]] = []
    for example in examples:
        scores = example.labels.detach().cpu() * 2.0 + example.anchor.cpu() * 0.01
        order = torch.argsort(scores, descending=True)
        output.append([
            (example.doc_ids[int(index)], float(scores[int(index)]))
            for index in order[:top_k]
        ])
    return output


def evaluate_examples(
    examples: Sequence[AdmissionExample],
    *,
    qrels: Mapping[str, set[str]],
    model: AdmissionScorer | None,
    top_k: int,
) -> dict[str, float]:
    return evaluate(
        [example.query_id for example in examples],
        rankings_from_examples(examples, model=model, top_k=top_k),
        qrels,
        top_k=top_k,
    )


def evaluate_oracle_examples(
    examples: Sequence[AdmissionExample],
    *,
    qrels: Mapping[str, set[str]],
    top_k: int,
) -> dict[str, float]:
    return evaluate(
        [example.query_id for example in examples],
        oracle_rankings_from_examples(examples, top_k=top_k),
        qrels,
        top_k=top_k,
    )


def train_model(
    train_examples: Sequence[AdmissionExample],
    heldout_examples: Sequence[AdmissionExample],
    *,
    qrels_by_dataset: Mapping[str, Mapping[str, set[str]]],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[AdmissionScorer, dict[str, Any]]:
    mean, std = feature_norm(train_examples)
    train_norm = normalize_examples(
        train_examples,
        mean=mean,
        std=std,
        device=device,
    )
    heldout_norm = normalize_examples(
        heldout_examples,
        mean=mean,
        std=std,
        device=device,
    )
    feature_dim = int(train_norm[0].features.shape[1])
    model = AdmissionScorer(
        feature_dim=feature_dim,
        hidden_dim=args.hidden_dim,
        residual_alpha=args.residual_alpha,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    events: list[dict[str, Any]] = []
    best_score = -1.0
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        order = list(range(len(train_norm)))
        random.shuffle(order)
        for index in order:
            example = train_norm[index]
            optimizer.zero_grad(set_to_none=True)
            scores = model(example.features, example.anchor)
            loss = admission_loss(scores, example.labels, example.anchor, args=args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate_dataset_group(
                heldout_norm,
                model=model,
                qrels_by_dataset=qrels_by_dataset,
                top_k=args.top_k,
            )['aggregate']
            score = float(metrics['ndcg_at_10'] + metrics['map_at_100'])
            event = {'epoch': epoch, 'loss': average(losses), **metrics}
            events.append(event)
            print(
                'M338_EPOCH '
                f'epoch={epoch} loss={event["loss"]:.4f} '
                f'R@100={metrics["recall_at_100"]:.4f} '
                f'MRR@20={metrics["mrr_at_20"]:.4f} '
                f'NDCG@10={metrics["ndcg_at_10"]:.4f} '
                f'MAP@100={metrics["map_at_100"]:.4f}',
                flush=True,
            )
            if score >= best_score:
                best_score = score
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
    model.load_state_dict(best_state)
    return model, {
        'events': events,
        'feature_mean': mean.tolist(),
        'feature_std': std.tolist(),
    }


def evaluate_dataset_group(
    examples: Sequence[AdmissionExample],
    *,
    model: AdmissionScorer | None,
    qrels_by_dataset: Mapping[str, Mapping[str, set[str]]],
    top_k: int,
) -> dict[str, Any]:
    dataset_results: dict[str, Any] = {}
    by_dataset: dict[str, list[AdmissionExample]] = {}
    for example in examples:
        by_dataset.setdefault(example.dataset, []).append(example)
    metric_totals = {metric: 0.0 for metric in METRICS}
    query_total = 0.0
    for dataset, dataset_examples in sorted(by_dataset.items()):
        qrels = qrels_by_dataset[dataset]
        rows = evaluate_examples(
            dataset_examples,
            qrels=qrels,
            model=model,
            top_k=top_k,
        )
        query_count = float(len(dataset_examples))
        query_total += query_count
        for metric in METRICS:
            metric_totals[metric] += query_count * float(rows[metric])
        dataset_results[dataset] = {
            'queries': len(dataset_examples),
            'metrics': rows,
        }
    aggregate = {
        metric: metric_totals[metric] / max(1.0, query_total)
        for metric in METRICS
    }
    return {'aggregate': aggregate, 'datasets': dataset_results}


def compact_cost(examples: Sequence[AdmissionExample]) -> dict[str, float]:
    sizes = [len(example.doc_ids) for example in examples]
    positives = [float(example.labels.sum().item()) for example in examples]
    return {
        'avg_candidates': average(sizes),
        'max_candidates': float(max(sizes, default=0)),
        'avg_qrel_docs_in_pool': average(positives),
    }


def main() -> int:
    args = parse_args()
    if not args.unified_candidate_scale:
        args.unified_candidate_scale = [0.25, 0.5]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dataset_args = copy.copy(args)
    if args.split_seed is not None:
        dataset_args.seed = int(args.split_seed)
    datasets = [
        prepare_dataset(dataset, args=dataset_args)
        for dataset in args.dataset
    ]
    qrels_by_dataset = {
        str(info['dataset']): info['qrels']
        for info in datasets
    }
    all_train: list[AdmissionExample] = []
    all_heldout: list[AdmissionExample] = []
    dataset_payloads: dict[str, Any] = {}
    for dataset_info in datasets:
        dataset = str(dataset_info['dataset'])
        cache_path = cache_path_for_dataset(args.candidate_cache_dir, dataset)
        config, surface = load_surface(cache_path)
        if config.get('dataset') != dataset:
            raise ValueError(f'{dataset}: cache config mismatch')
        if args.variant not in surface:
            raise KeyError(f'{dataset}: missing variant {args.variant}')
        train_examples, heldout_examples, stats = build_examples_for_dataset(
            dataset=dataset,
            dataset_info=dataset_info,
            surface=surface,
            variant=args.variant,
            args=args,
        )
        all_train.extend(train_examples)
        all_heldout.extend(heldout_examples)
        dataset_payloads[dataset] = {
            'cache_path': str(cache_path),
            'cache_config': config,
            'stats': stats,
            'train_examples': train_examples,
            'heldout_examples': heldout_examples,
        }
        print(
            'M338_DATASET '
            f'dataset={dataset} train={len(train_examples)} '
            f'heldout={len(heldout_examples)} '
            f'avg_candidates={stats["avg_candidates"]:.1f}',
            flush=True,
        )
    if not all_train:
        raise RuntimeError('no train examples')
    model, train_summary = train_model(
        all_train,
        all_heldout,
        qrels_by_dataset=qrels_by_dataset,
        args=args,
        device=device,
    )
    mean = torch.tensor(train_summary['feature_mean'], dtype=torch.float32)
    std = torch.tensor(train_summary['feature_std'], dtype=torch.float32)
    dataset_results: dict[str, Any] = {}
    for dataset, payload in sorted(dataset_payloads.items()):
        train_norm = normalize_examples(
            payload['train_examples'],
            mean=mean,
            std=std,
            device=device,
        )
        heldout_norm = normalize_examples(
            payload['heldout_examples'],
            mean=mean,
            std=std,
            device=device,
        )
        all_norm = [*train_norm, *heldout_norm]
        all_raw = [*payload['train_examples'], *payload['heldout_examples']]
        qrels = qrels_by_dataset[dataset]
        rows = {
            'm338_anchor': {
                'all': evaluate_examples(
                    all_norm,
                    qrels=qrels,
                    model=None,
                    top_k=args.top_k,
                ),
                'train': evaluate_examples(
                    train_norm,
                    qrels=qrels,
                    model=None,
                    top_k=args.top_k,
                ),
                'heldout': evaluate_examples(
                    heldout_norm,
                    qrels=qrels,
                    model=None,
                    top_k=args.top_k,
                ),
                'cost': compact_cost(heldout_norm),
            },
            'm338_learned_admission': {
                'all': evaluate_examples(
                    all_norm,
                    qrels=qrels,
                    model=model,
                    top_k=args.top_k,
                ),
                'train': evaluate_examples(
                    train_norm,
                    qrels=qrels,
                    model=model,
                    top_k=args.top_k,
                ),
                'heldout': evaluate_examples(
                    heldout_norm,
                    qrels=qrels,
                    model=model,
                    top_k=args.top_k,
                ),
                'cost': compact_cost(heldout_norm),
            },
            'm338_candidate_upper_bound': {
                'all': evaluate_oracle_examples(
                    all_raw,
                    qrels=qrels,
                    top_k=args.top_k,
                ),
                'train': evaluate_oracle_examples(
                    payload['train_examples'],
                    qrels=qrels,
                    top_k=args.top_k,
                ),
                'heldout': evaluate_oracle_examples(
                    payload['heldout_examples'],
                    qrels=qrels,
                    top_k=args.top_k,
                ),
                'cost': compact_cost(payload['heldout_examples']),
            },
        }
        dataset_results[dataset] = {
            'rows': rows,
            'queries': len(all_norm),
            'train_queries': len(train_norm),
            'heldout_queries': len(heldout_norm),
            'stats': payload['stats'],
        }
    output = {
        'config': jsonable_config(args),
        'datasets': list(args.dataset),
        'dataset_rows': dataset_results,
        'aggregate_rows': aggregate_rows(dataset_results),
        'train_summary': train_summary,
    }
    write_json(args.output_json, output)
    learned = output['aggregate_rows']['m338_learned_admission']['heldout']
    upper = output['aggregate_rows']['m338_candidate_upper_bound']['heldout']
    print(
        'M338_DONE '
        f'R@100={learned["recall_at_100"]:.4f} '
        f'MRR@20={learned["mrr_at_20"]:.4f} '
        f'NDCG@10={learned["ndcg_at_10"]:.4f} '
        f'MAP@100={learned["map_at_100"]:.4f} '
        f'upper_R@100={upper["recall_at_100"]:.4f}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
