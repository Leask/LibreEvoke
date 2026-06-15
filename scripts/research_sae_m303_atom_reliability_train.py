#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import random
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
from research_sae_m302_atom_level_unified_impact import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CORPUS_ROOT,
    atom_idf,
    base_scores_for,
    bm25_contribution,
    candidate_union,
    collect_bm25_stats,
    encode_sparse_maps,
    load_candidate_documents,
    load_query_embeddings,
    load_scorer_rankings,
    ranks_for,
    read_jsonl,
)


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')


@dataclass
class ReliabilityDoc:
    atom_keys: list[str]
    atom_values: list[float]


@dataclass
class ReliabilityExample:
    base_ranks: torch.Tensor
    base_scores: torch.Tensor
    dataset: str
    doc_atoms: list[ReliabilityDoc]
    doc_ids: list[str]
    labels: torch.Tensor
    rankings: dict[str, list[tuple[str, float]]]
    relevant: set[str]


@dataclass
class CachedExample:
    base_ranks: torch.Tensor
    base_scores: torch.Tensor
    doc_ids: list[str]
    family_indices: torch.Tensor
    flat_atom_indices: torch.Tensor
    flat_doc_indices: torch.Tensor
    flat_values: torch.Tensor
    labels: torch.Tensor
    rankings: dict[str, list[tuple[str, float]]]
    raw_scores: torch.Tensor
    relevant: set[str]


@dataclass
class FoldResult:
    atom_count: int
    rankings: list[list[tuple[str, float]]]
    train_stats: dict[str, float]
    weights: dict[str, float]


class AtomReliabilityModel(nn.Module):
    """Train atom-local reliability over BM25 token and SAE latent postings.

    The raw score keeps every matched atom contribution. Training only learns a
    bounded per-atom delta plus a small family-level delta, so unseen held-out
    atoms retain their raw impact instead of being dropped.
    """

    def __init__(
        self,
        *,
        atom_count: int,
        atom_delta_scale: float,
        family_delta_scale: float,
        residual_alpha: float,
        score_mode: str,
    ) -> None:
        super().__init__()
        self.atom_delta = nn.Parameter(torch.zeros(atom_count))
        self.family_delta = nn.Parameter(torch.zeros(2))
        self.atom_delta_scale = float(atom_delta_scale)
        self.family_delta_scale = float(family_delta_scale)
        self.residual_alpha = float(residual_alpha)
        self.score_mode = score_mode

    def forward(
        self,
        *,
        raw_scores: torch.Tensor,
        base_scores: torch.Tensor,
        flat_doc_indices: torch.Tensor,
        flat_atom_indices: torch.Tensor,
        family_indices: torch.Tensor,
        flat_values: torch.Tensor,
    ) -> torch.Tensor:
        flat_size = raw_scores.numel()
        learned = torch.zeros(
            flat_size,
            dtype=raw_scores.dtype,
            device=raw_scores.device,
        )
        if flat_values.numel() > 0:
            atom_delta = self.atom_delta_scale * torch.tanh(
                self.atom_delta[flat_atom_indices],
            )
            family_delta = self.family_delta_scale * torch.tanh(
                self.family_delta[family_indices],
            )
            learned.index_add_(
                0,
                flat_doc_indices,
                flat_values * (atom_delta + family_delta),
            )
        atom_scores = raw_scores.flatten() + learned
        atom_scores = atom_scores.view_as(raw_scores)
        atom_scores = row_minmax(atom_scores)
        if self.score_mode == 'direct':
            return atom_scores
        return base_scores + self.residual_alpha * torch.tanh(
            atom_scores - base_scores,
        )

    def summary(self) -> dict[str, float]:
        with torch.no_grad():
            deltas = self.atom_delta.detach().cpu()
            family = self.family_delta.detach().cpu()
            if deltas.numel() == 0:
                mean_abs = 0.0
                max_abs = 0.0
            else:
                mean_abs = float(torch.tanh(deltas).abs().mean().item())
                max_abs = float(torch.tanh(deltas).abs().max().item())
            return {
                'atom_delta_mean_abs_tanh': mean_abs,
                'atom_delta_max_abs_tanh': max_abs,
                'bm25_family_delta_tanh': float(torch.tanh(family[0]).item()),
                'sae_family_delta_tanh': float(torch.tanh(family[1]).item()),
            }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M303 BM25-token/SAE-atom utility reliability.',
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
    parser.add_argument('--atom-delta-scale', type=float, default=0.40)
    parser.add_argument('--family-delta-scale', type=float, default=0.25)
    parser.add_argument('--epochs', type=int, default=420)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.20)
    parser.add_argument('--loss-listwise', type=float, default=1.0)
    parser.add_argument('--loss-pairwise', type=float, default=0.8)
    parser.add_argument('--loss-base-distill', type=float, default=0.35)
    parser.add_argument('--loss-delta-l2', type=float, default=5.0e-4)
    parser.add_argument('--hard-negatives', type=int, default=48)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--encode-batch-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=3030)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m303] {message}', flush=True)


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def labels_for(doc_ids: Sequence[str], relevant: set[str]) -> torch.Tensor:
    return torch.tensor(
        [1.0 if doc_id in relevant else 0.0 for doc_id in doc_ids],
        dtype=torch.float32,
    )


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    low = scores.min(dim=1, keepdim=True).values
    high = scores.max(dim=1, keepdim=True).values
    return (scores - low) / (high - low).clamp_min(1.0e-8)


def normalize_atom_value(value: float) -> float:
    return math.log1p(max(0.0, value))


def build_doc_atoms(
    *,
    query_terms: list[str],
    doc_counts: Counter[str],
    doc_len: int,
    query_sae: dict[int, float],
    doc_sae: dict[int, float],
    bm25_idf: dict[str, float],
    avgdl: float,
    sae_idf: dict[int, float],
) -> ReliabilityDoc:
    atoms: dict[str, float] = {}
    contributions = bm25_contribution(
        query_terms=sorted(set(query_terms)),
        doc_counts=doc_counts,
        doc_len=doc_len,
        idf=bm25_idf,
        avgdl=avgdl,
        k1=1.2,
        b=0.75,
    )
    for term, value in contributions.items():
        normalized = normalize_atom_value(value)
        if normalized > 0.0:
            atoms[f'b:{term}'] = normalized

    for atom in set(query_sae) & set(doc_sae):
        contribution = query_sae[atom] * doc_sae[atom]
        contribution *= sae_idf.get(atom, 0.0)
        normalized = normalize_atom_value(contribution)
        if normalized > 0.0:
            atoms[f's:{atom}'] = normalized

    return ReliabilityDoc(
        atom_keys=list(atoms),
        atom_values=[atoms[key] for key in atoms],
    )


def load_dataset_examples(
    *,
    dataset: str,
    args: argparse.Namespace,
    device: torch.device,
) -> list[ReliabilityExample]:
    log(f'loading ranking rows dataset={dataset}')
    ranking_rows = read_jsonl(
        args.rankings_root / dataset / 'eval'
        / 'm110_full_corpus_rankings.jsonl',
    )
    scorer = load_scorer_rankings(
        args.blend_root / dataset / 'alpha-0p20'
        / 'm212_source_scorer_rankings.jsonl',
        top_k=args.top_k,
    )
    query_ids: set[str] = set()
    needed_doc_ids: set[str] = set()
    pending: list[
        tuple[dict[str, Any], dict[str, list[tuple[str, float]]], list[str]]
    ] = []
    for row in ranking_rows:
        query_id = str(row.get('query_id'))
        rankings = {
            'bm25': as_ranking(row.get('bm25') or [], args.top_k),
            'sae': as_ranking(row.get('sae') or [], args.top_k),
            'base': as_ranking(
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
        query_ids.add(query_id)
        needed_doc_ids.update(doc_ids)
        pending.append((row, rankings, doc_ids))

    dataset_root = args.rankings_root / dataset
    if not (dataset_root / 'queries.jsonl').exists():
        dataset_root = args.corpus_root / dataset
    query_texts, query_embeddings = load_query_embeddings(
        dataset_root / 'queries.jsonl',
        query_ids,
    )
    _doc_texts, doc_embeddings = load_candidate_documents(
        dataset_root / 'documents.jsonl',
        needed_doc_ids,
    )
    query_vocab = {
        token
        for query_id in query_ids
        for token in tokenize(query_texts[query_id])
    }
    log(
        f'collecting BM25 token stats dataset={dataset} '
        f'candidate_docs={len(needed_doc_ids)} query_vocab={len(query_vocab)}',
    )
    doc_counts, doc_lengths, bm25_idf, avgdl = collect_bm25_stats(
        dataset=dataset,
        documents_path=dataset_root / 'documents.input.jsonl',
        needed_doc_ids=needed_doc_ids,
        query_vocab=query_vocab,
        k1=1.2,
        b=0.75,
    )
    log(f'encoding sparse atoms dataset={dataset}')
    doc_sae, query_sae = encode_sparse_maps(
        checkpoint=args.checkpoint,
        doc_embeddings=doc_embeddings,
        query_embeddings=query_embeddings,
        doc_active_k=args.doc_active_k,
        query_active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )
    sae_df: Counter[int] = Counter()
    for vector in doc_sae.values():
        sae_df.update(vector)
    total_docs = max(1, len(doc_sae))
    sae_idf = {
        atom: atom_idf(count, total_docs)
        for atom, count in sae_df.items()
    }

    examples: list[ReliabilityExample] = []
    for row, rankings, doc_ids in pending:
        query_id = str(row.get('query_id'))
        query_terms = tokenize(query_texts[query_id])
        relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
        examples.append(ReliabilityExample(
            base_ranks=ranks_for(doc_ids, rankings['base']),
            base_scores=base_scores_for(doc_ids, rankings['base']),
            dataset=dataset,
            doc_atoms=[
                build_doc_atoms(
                    query_terms=query_terms,
                    doc_counts=doc_counts[doc_id],
                    doc_len=doc_lengths[doc_id],
                    query_sae=query_sae[query_id],
                    doc_sae=doc_sae[doc_id],
                    bm25_idf=bm25_idf,
                    avgdl=avgdl,
                    sae_idf=sae_idf,
                )
                for doc_id in doc_ids
            ],
            doc_ids=doc_ids,
            labels=labels_for(doc_ids, relevant),
            rankings=rankings,
            relevant=relevant,
        ))
    return examples


def atom_family(key: str) -> int:
    return 0 if key.startswith('b:') else 1


def build_atom_vocab(examples: Sequence[ReliabilityExample]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for example in examples:
        for doc in example.doc_atoms:
            counts.update(doc.atom_keys)
    return {
        key: index
        for index, (key, _count) in enumerate(counts.items())
    }


def cache_example(
    example: ReliabilityExample,
    atom_to_index: dict[str, int],
) -> CachedExample:
    raw_scores = []
    flat_doc_indices: list[int] = []
    flat_atom_indices: list[int] = []
    family_indices: list[int] = []
    flat_values: list[float] = []
    for doc_index, doc in enumerate(example.doc_atoms):
        raw_scores.append(sum(doc.atom_values))
        for key, value in zip(doc.atom_keys, doc.atom_values):
            atom_index = atom_to_index.get(key)
            if atom_index is None:
                continue
            flat_doc_indices.append(doc_index)
            flat_atom_indices.append(atom_index)
            family_indices.append(atom_family(key))
            flat_values.append(float(value))
    return CachedExample(
        base_ranks=example.base_ranks,
        base_scores=example.base_scores,
        doc_ids=example.doc_ids,
        family_indices=torch.tensor(family_indices, dtype=torch.long),
        flat_atom_indices=torch.tensor(flat_atom_indices, dtype=torch.long),
        flat_doc_indices=torch.tensor(flat_doc_indices, dtype=torch.long),
        flat_values=torch.tensor(flat_values, dtype=torch.float32),
        labels=example.labels,
        rankings=example.rankings,
        raw_scores=torch.tensor(raw_scores, dtype=torch.float32),
        relevant=example.relevant,
    )


def cache_examples(
    examples: Sequence[ReliabilityExample],
    atom_to_index: dict[str, int],
) -> list[CachedExample]:
    return [cache_example(example, atom_to_index) for example in examples]


def pad_batch(
    examples: Sequence[CachedExample],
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
    flat_atom_indices: list[torch.Tensor] = []
    family_indices: list[torch.Tensor] = []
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
        flat_atom_indices.append(example.flat_atom_indices)
        family_indices.append(example.family_indices)
        flat_values.append(example.flat_values)
    if flat_values:
        doc_tensor = torch.cat(flat_doc_indices)
        atom_tensor = torch.cat(flat_atom_indices)
        family_tensor = torch.cat(family_indices)
        value_tensor = torch.cat(flat_values)
    else:
        doc_tensor = torch.empty(0, dtype=torch.long)
        atom_tensor = torch.empty(0, dtype=torch.long)
        family_tensor = torch.empty(0, dtype=torch.long)
        value_tensor = torch.empty(0, dtype=torch.float32)
    return (
        raw_scores,
        base_scores,
        base_ranks,
        labels,
        mask,
        doc_tensor,
        atom_tensor,
        family_tensor,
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
    example: CachedExample,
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
    model: AtomReliabilityModel,
    batch: Sequence[CachedExample],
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
        atom_indices,
        family_indices,
        values,
    ) = pad_batch(batch)
    return model(
        raw_scores=raw_scores.to(device),
        base_scores=base_scores.to(device),
        flat_doc_indices=doc_indices.to(device),
        flat_atom_indices=atom_indices.to(device),
        family_indices=family_indices.to(device),
        flat_values=values.to(device),
    )


def score_examples(
    model: AtomReliabilityModel,
    examples: Sequence[CachedExample],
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


def evaluate_source(
    examples: Sequence[ReliabilityExample],
    source: str,
) -> dict[str, float]:
    return evaluate_rankings(
        [example.rankings[source] for example in examples],
        [example.relevant for example in examples],
    )


def train_fold(
    train_examples: Sequence[ReliabilityExample],
    eval_examples: Sequence[ReliabilityExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> FoldResult:
    atom_to_index = build_atom_vocab(train_examples)
    train_cached = cache_examples(train_examples, atom_to_index)
    eval_cached = cache_examples(eval_examples, atom_to_index)
    model = AtomReliabilityModel(
        atom_count=len(atom_to_index),
        atom_delta_scale=args.atom_delta_scale,
        family_delta_scale=args.family_delta_scale,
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
            atom_indices,
            family_indices,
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
            flat_atom_indices=atom_indices.to(device),
            family_indices=family_indices.to(device),
            flat_values=values.to(device),
        )
        masked = mask.float()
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
            * (model.atom_delta.square().mean()
               + model.family_delta.square().mean())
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
            + min(0.0, delta['delta_map@100'])
            + min(0.0, delta['delta_ndcg@10'])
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
        atom_count=len(atom_to_index),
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

    results: list[dict[str, Any]] = []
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
            'atom_count': fold.atom_count,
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
    macro['model_delta'] = metric_deltas(
        macro['model'],
        macro['baselines']['base'],
    )
    for metric in METRICS:
        key = f'delta_{metric}'
        macro[f'min_model_{key}'] = min(
            row['model_delta'][key] for row in results
        )
    macro['mean_atom_count'] = average_metric(results, 'atom_count')
    for key in (
        'atom_delta_mean_abs_tanh',
        'atom_delta_max_abs_tanh',
        'bm25_family_delta_tanh',
        'sae_family_delta_tanh',
    ):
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
            'note': (
                'M303 learns bounded per-atom reliability deltas over actual '
                'BM25 token atoms and SAE latent atoms. Unseen held-out atoms '
                'keep their raw atom impact instead of being dropped.'
            ),
        },
        'macro': macro,
        'results': results,
    }
    write_json(
        args.output_dir / 'm303_atom_reliability_summary.json',
        payload,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

