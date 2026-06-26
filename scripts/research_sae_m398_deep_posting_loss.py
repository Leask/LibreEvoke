#!/usr/bin/env python3
"""M398 deep dense-distilled posting encoder.

M397 proved that a qrels-free dense-teacher posting encoder can beat a
deterministic PCA posting baseline, but simple pointwise score regression
plateaued quickly. M398 makes the loss match the search objective more closely:

- hard active-coordinate masking during training;
- listwise teacher-distribution distillation;
- pairwise dense-order loss over teacher top documents versus tail/random docs;
- deeper posting heads, including a tied query adapter variant.

Qrels are still used only for final held-out evaluation.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    pca_rotation,
    rows_from_scores,
    score_source,
    select_budget,
    summarize,
    top_indices,
    topk_sparse,
    write_json,
    zscore,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    alpha_suffix,
    evaluate_exact_dense,
    parse_csv,
    parse_float_csv,
    split_queries,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m398-deep-posting-loss')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_VARIANTS = 'shared_deep,tied_dual'


@dataclass(frozen=True)
class GroupBatch:
    query_indices: np.ndarray
    doc_indices: np.ndarray
    targets: np.ndarray
    weights: np.ndarray


class PostingHead(nn.Module):
    def __init__(self, input_dims: int, hidden_dims: int, posting_dims: int):
        super().__init__()
        if hidden_dims <= 0:
            self.net = nn.Linear(input_dims, posting_dims, bias=False)
            self.skip = None
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, posting_dims, bias=False),
            )
            self.skip = nn.Linear(input_dims, posting_dims, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.skip is None:
            return self.net(values)
        return self.net(values) + 0.25 * self.skip(values)


class DeepPostingEncoder(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        posting_dims: int,
        variant: str,
        adapter_scale: float,
    ):
        super().__init__()
        self.variant = variant
        self.adapter_scale = adapter_scale
        if variant == 'shared_deep':
            self.doc_head = PostingHead(input_dims, hidden_dims, posting_dims)
            self.query_head = self.doc_head
            self.query_adapter = None
        elif variant == 'tied_dual':
            self.doc_head = PostingHead(input_dims, hidden_dims, posting_dims)
            self.query_head = self.doc_head
            self.query_adapter = nn.Sequential(
                nn.LayerNorm(posting_dims),
                nn.Linear(posting_dims, posting_dims, bias=False),
            )
        elif variant == 'dual_deep':
            self.doc_head = PostingHead(input_dims, hidden_dims, posting_dims)
            self.query_head = PostingHead(input_dims, hidden_dims, posting_dims)
            self.query_adapter = None
        else:
            raise ValueError(f'unknown variant: {variant}')

    def project_docs(self, docs: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.doc_head(docs), dim=-1)

    def project_queries(self, queries: torch.Tensor) -> torch.Tensor:
        projected = self.query_head(queries)
        if self.query_adapter is not None:
            projected = projected + self.adapter_scale * self.query_adapter(projected)
        return F.normalize(projected, dim=-1)

    def score_groups(
        self,
        queries: torch.Tensor,
        docs: torch.Tensor,
        *,
        active_dims: int,
    ) -> torch.Tensor:
        query_postings = self.project_queries(queries)
        doc_shape = docs.shape
        flat_docs = docs.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
        doc_postings = self.project_docs(flat_docs)
        doc_postings = doc_postings.reshape(
            doc_shape[0],
            doc_shape[1],
            doc_postings.shape[-1],
        )
        query_postings = hard_topk_normalize(query_postings, active_dims)
        doc_postings = hard_topk_normalize(doc_postings, active_dims)
        return (query_postings[:, None, :] * doc_postings).sum(dim=-1)


def hard_topk_normalize(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return F.normalize(values, dim=-1)
    top = torch.topk(values.abs(), active_dims, dim=-1).indices
    mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
    return F.normalize(values * mask, dim=-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a deeper dense-teacher posting encoder.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--variants', default=DEFAULT_VARIANTS)
    parser.add_argument('--posting-dims', type=int, default=384)
    parser.add_argument('--hidden-dims', type=int, default=768)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--train-active-dims', type=int, default=128)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10,0.18')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--teacher-pool-k', type=int, default=128)
    parser.add_argument('--teacher-top-k', type=int, default=64)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.15)
    parser.add_argument('--listwise-weight', type=float, default=1.0)
    parser.add_argument('--pairwise-weight', type=float, default=0.70)
    parser.add_argument('--balance-weight', type=float, default=1.0e-3)
    parser.add_argument(
        '--score-loss-mode',
        choices=('standardized', 'raw'),
        default='standardized',
    )
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.070)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=10.0)
    parser.add_argument('--adapter-scale', type=float, default=0.10)
    parser.add_argument('--seed', type=int, default=398)
    parser.add_argument('--report-name', default='m398_deep_posting_loss.md')
    parser.add_argument('--json-name', default='m398_deep_posting_loss.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m398] {message}', flush=True)


def collect_training_groups(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    train_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> GroupBatch:
    rng = np.random.default_rng(seed)
    query_rows = []
    doc_rows = []
    target_rows = []
    weight_rows = []
    doc_count = doc_matrix.shape[0]
    train_query_list = train_queries.tolist()
    if args.max_train_groups > 0 and len(train_query_list) > args.max_train_groups:
        train_query_list = sorted(
            rng.choice(
                np.asarray(train_query_list, dtype=np.int64),
                size=args.max_train_groups,
                replace=False,
            ).tolist(),
        )
    pool_k = max(args.teacher_pool_k, args.teacher_top_k)
    for query_index in train_query_list:
        scores = doc_matrix @ query_matrix[int(query_index)]
        teacher_docs = top_indices(scores, top_k=pool_k)
        teacher_set = {int(index) for index in teacher_docs.tolist()}
        negatives = sample_random_negatives(
            doc_count=doc_count,
            excluded=teacher_set,
            count=args.random_negatives,
            rng=rng,
        )
        selected = np.asarray(
            teacher_docs.tolist() + negatives,
            dtype=np.int64,
        )
        weights = group_weights(len(teacher_docs), len(negatives))
        query_rows.append(int(query_index))
        doc_rows.append(selected)
        target_rows.append(scores[selected].astype(np.float32))
        weight_rows.append(weights)
    if not doc_rows:
        raise ValueError('no training groups collected')
    return GroupBatch(
        query_indices=np.asarray(query_rows, dtype=np.int64),
        doc_indices=np.asarray(doc_rows, dtype=np.int64),
        targets=np.asarray(target_rows, dtype=np.float32),
        weights=np.asarray(weight_rows, dtype=np.float32),
    )


def sample_random_negatives(
    *,
    doc_count: int,
    excluded: set[int],
    count: int,
    rng: np.random.Generator,
) -> list[int]:
    negatives: list[int] = []
    while len(negatives) < count:
        batch = rng.integers(0, doc_count, size=max(count * 2, 64), dtype=np.int64)
        for index in batch.tolist():
            value = int(index)
            if value not in excluded:
                negatives.append(value)
                excluded.add(value)
                if len(negatives) >= count:
                    break
    return negatives


def group_weights(teacher_count: int, negative_count: int) -> np.ndarray:
    weights = np.full((teacher_count + negative_count,), 0.20, dtype=np.float32)
    for row_index in range(teacher_count):
        rank = row_index + 1
        weights[row_index] = 0.40 + 4.0 / math.log2(float(rank) + 1.0)
    return weights


def train_encoder(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    groups: GroupBatch,
    variant: str,
    args: argparse.Namespace,
) -> tuple[DeepPostingEncoder, dict[str, Any]]:
    torch.manual_seed(args.seed + sum(ord(ch) for ch in variant))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DeepPostingEncoder(
        input_dims=doc_matrix.shape[1],
        hidden_dims=args.hidden_dims,
        posting_dims=args.posting_dims,
        variant=variant,
        adapter_scale=args.adapter_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(groups.query_indices, dtype=torch.long),
        torch.tensor(groups.doc_indices, dtype=torch.long),
        torch.tensor(groups.targets, dtype=torch.float32),
        torch.tensor(groups.weights, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    doc_tensor = torch.tensor(doc_matrix, dtype=torch.float32, device=device)
    query_tensor = torch.tensor(query_matrix, dtype=torch.float32, device=device)
    losses = []
    score_losses = []
    listwise_losses = []
    pairwise_losses = []
    balance_losses = []
    model.train()
    for _epoch in range(args.epochs):
        epoch = []
        epoch_score = []
        epoch_listwise = []
        epoch_pairwise = []
        epoch_balance = []
        for query_indices, doc_indices, targets, weights in loader:
            query_indices = query_indices.to(device)
            doc_indices = doc_indices.to(device)
            targets = targets.to(device)
            weights = weights.to(device)
            scores = model.score_groups(
                query_tensor[query_indices],
                doc_tensor[doc_indices],
                active_dims=args.train_active_dims,
            )
            score_loss = weighted_score_loss(scores, targets, weights, args)
            listwise_loss = dense_listwise_loss(scores, targets, args)
            pairwise_loss = dense_pairwise_loss(scores, targets, args)
            balance_loss = posting_balance_loss(model, query_tensor[query_indices])
            loss = (
                args.score_weight * score_loss
                + args.listwise_weight * listwise_loss
                + args.pairwise_weight * pairwise_loss
                + args.balance_weight * balance_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch.append(float(loss.detach().cpu()))
            epoch_score.append(float(score_loss.detach().cpu()))
            epoch_listwise.append(float(listwise_loss.detach().cpu()))
            epoch_pairwise.append(float(pairwise_loss.detach().cpu()))
            epoch_balance.append(float(balance_loss.detach().cpu()))
        losses.append(mean(epoch))
        score_losses.append(mean(epoch_score))
        listwise_losses.append(mean(epoch_listwise))
        pairwise_losses.append(mean(epoch_pairwise))
        balance_losses.append(mean(epoch_balance))
    return model.cpu(), {
        'device': str(device),
        'groups': int(len(groups.query_indices)),
        'docs_per_group': int(groups.doc_indices.shape[1]),
        'losses': round_list(losses),
        'score_losses': round_list(score_losses),
        'listwise_losses': round_list(listwise_losses),
        'pairwise_losses': round_list(pairwise_losses),
        'balance_losses': round_list(balance_losses),
    }


def weighted_score_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    if args.score_loss_mode == 'raw':
        return ((scores - targets) ** 2 * weights).sum() / torch.clamp(
            weights.sum(),
            min=1.0,
        )
    centered_scores = scores - scores.mean(dim=1, keepdim=True)
    centered_targets = targets - targets.mean(dim=1, keepdim=True)
    score_scale = torch.clamp(centered_scores.std(dim=1, keepdim=True), min=1.0e-4)
    target_scale = torch.clamp(centered_targets.std(dim=1, keepdim=True), min=1.0e-4)
    norm_scores = centered_scores / score_scale
    norm_targets = centered_targets / target_scale
    return ((norm_scores - norm_targets) ** 2 * weights).sum() / torch.clamp(
        weights.sum(),
        min=1.0,
    )


def dense_listwise_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    teacher = F.softmax(targets / args.teacher_temperature, dim=1)
    student = F.log_softmax(scores / args.student_temperature, dim=1)
    return -(teacher * student).sum(dim=1).mean()


def dense_pairwise_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    winner_count = min(args.pairwise_winners, scores.shape[1] - 1)
    if winner_count <= 0:
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    winner_scores = scores[:, :winner_count]
    loser_scores = scores[:, winner_count:]
    winner_targets = targets[:, :winner_count]
    loser_targets = targets[:, winner_count:]
    if loser_scores.shape[1] == 0:
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    score_delta = winner_scores[:, :, None] - loser_scores[:, None, :]
    target_delta = torch.clamp(
        winner_targets[:, :, None] - loser_targets[:, None, :],
        min=0.0,
    )
    target_scale = torch.clamp(
        target_delta.detach().mean(dim=(1, 2), keepdim=True),
        min=1.0e-4,
    )
    pair_weights = torch.clamp(target_delta / target_scale, max=4.0)
    raw_loss = F.softplus(-args.pairwise_scale * score_delta)
    return (raw_loss * pair_weights).sum() / torch.clamp(
        pair_weights.sum(),
        min=1.0,
    )


def posting_balance_loss(
    model: DeepPostingEncoder,
    queries: torch.Tensor,
) -> torch.Tensor:
    projected = model.project_queries(queries)
    return (projected.mean(dim=0) ** 2).mean()


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(values))


def round_list(values: Sequence[float]) -> list[float]:
    return [round(float(value), 6) for value in values]


def project_matrix(
    model: DeepPostingEncoder,
    matrix: np.ndarray,
    *,
    kind: str,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            batch = torch.tensor(
                matrix[start:start + batch_size],
                dtype=torch.float32,
            )
            if kind == 'doc':
                projected = model.project_docs(batch)
            elif kind == 'query':
                projected = model.project_queries(batch)
            else:
                raise ValueError(f'unknown projection kind: {kind}')
            chunks.append(projected.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def evaluate_posting_source(
    *,
    source: str,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    doc_postings: np.ndarray,
    query_postings: np.ndarray,
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    args: argparse.Namespace,
    bm25: Any | None,
    query_texts: Sequence[str],
) -> dict[str, Any]:
    doc_sparse = topk_sparse(
        doc_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        query_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    heads = build_coordinate_heads(doc_sparse, prefix=args.prefix)
    doc_count = len(doc_ids)
    budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.budget)),
    )
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    rankings: dict[str, dict[str, list[tuple[str, float]]]] = {source: {}}
    touched: dict[str, list[int]] = {source: []}
    overlap_values: dict[str, list[float]] = {source: []}
    bm25_alphas = parse_float_csv(args.bm25_alphas) if bm25 is not None else []
    for alpha in bm25_alphas:
        alpha_source = f'{source}_bm25_zblend_{alpha_suffix(alpha)}'
        rankings[alpha_source] = {}
        touched[alpha_source] = []
        overlap_values[alpha_source] = []
    for query_index in eval_queries.tolist():
        query_id = query_ids[int(query_index)]
        if query_id not in qrels:
            continue
        candidates = heads.candidates(query_sparse[int(query_index)])
        sparse_scores = doc_sparse[candidates] @ query_sparse[int(query_index)]
        selected = select_budget(candidates, sparse_scores, budget_docs)
        selected_scores = doc_sparse[selected] @ query_sparse[int(query_index)]
        rankings[source][query_id] = rows_from_scores(
            doc_ids=doc_ids,
            doc_indices=selected,
            scores=selected_scores,
            top_k=args.top_k,
        )
        touched[source].append(len(selected))
        dense_top = set(
            int(index)
            for index in top_indices(
                doc_matrix @ query_matrix[int(query_index)],
                top_k=100,
            ).tolist()
        )
        source_top = set(
            int(index)
            for index in selected[
                np.argsort(-selected_scores, kind='mergesort')[:100]
            ].tolist()
        )
        overlap_values[source].append(
            len(dense_top & source_top) / float(max(len(dense_top), 1)),
        )
        if bm25 is None:
            continue
        bm25_scores = bm25.score_query(query_texts[int(query_index)])
        bm25_selected = top_indices(bm25_scores, top_k=bm25_budget_docs)
        union = np.asarray(
            sorted(set(selected.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        union_sparse = doc_sparse[union] @ query_sparse[int(query_index)]
        union_sparse_z = zscore(union_sparse)
        union_bm25_z = zscore(bm25_scores[union])
        for alpha in bm25_alphas:
            alpha_source = f'{source}_bm25_zblend_{alpha_suffix(alpha)}'
            union_scores = (1.0 - alpha) * union_sparse_z + alpha * union_bm25_z
            rankings[alpha_source][query_id] = rows_from_scores(
                doc_ids=doc_ids,
                doc_indices=union,
                scores=union_scores,
                top_k=args.top_k,
            )
            touched[alpha_source].append(len(union))
            alpha_top = set(
                int(index)
                for index in union[
                    np.argsort(-union_scores, kind='mergesort')[:100]
                ].tolist()
            )
            overlap_values[alpha_source].append(
                len(dense_top & alpha_top) / float(max(len(dense_top), 1)),
            )
    sources = {}
    for name, source_rankings in rankings.items():
        scored = score_source(rankings=source_rankings, qrels=qrels)
        touched_docs = [float(value) for value in touched[name]]
        scored['fanout'] = {
            'mean_touched_docs': average_float(touched_docs),
            'mean_touched_ratio': average_float(touched_docs) / float(max(doc_count, 1)),
        }
        scored['teacher_overlap'] = {
            'overlap_at_100': average_float(overlap_values[name]),
        }
        sources[name] = scored
    return sources


def average_float(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return round(float(sum(values) / len(values)), 5)


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'load {task}')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    eval_query_ids = {queries.ids[int(index)] for index in eval_queries.tolist()}
    eval_qrels = {
        query_id: rels
        for query_id, rels in qrels.items()
        if query_id in eval_query_ids
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_queries={len(train_queries)} eval_queries={len(eval_queries)}',
    )
    groups = collect_training_groups(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        seed=args.seed + len(task),
    )
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    log(f'{task}: pca baseline')
    rotation = pca_rotation(documents.matrix)
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    pca_sources = evaluate_posting_source(
        source='m398_pca_doc_coord',
        doc_ids=documents.ids,
        query_ids=queries.ids,
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        doc_postings=documents.matrix @ rotation,
        query_postings=queries.matrix @ rotation,
        eval_queries=eval_queries,
        qrels=eval_qrels,
        args=args,
        bm25=bm25,
        query_texts=queries.texts,
    )
    sources.update(pca_sources)
    training = {}
    for variant in parse_csv(args.variants):
        log(f'{task}: train {variant}')
        model, train_payload = train_encoder(
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            groups=groups,
            variant=variant,
            args=args,
        )
        training[variant] = train_payload
        log(f'{task}: evaluate {variant}')
        doc_postings = project_matrix(
            model,
            documents.matrix,
            kind='doc',
            batch_size=max(args.batch_size, 512),
        )
        query_postings = project_matrix(
            model,
            queries.matrix,
            kind='query',
            batch_size=max(args.batch_size, 512),
        )
        learned_sources = evaluate_posting_source(
            source=f'm398_{variant}_deep_posting_loss',
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            doc_postings=doc_postings,
            query_postings=query_postings,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            args=args,
            bm25=bm25,
            query_texts=queries.texts,
        )
        sources.update(learned_sources)
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
        'training': training,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M398 Deep Posting Loss',
        '',
        'M398 trains a deeper dense-teacher posting encoder with hard active ',
        'coordinate masking, listwise dense distillation, and pairwise ',
        'dense-order loss. Qrels are used only for final held-out evaluation.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Posting dims: `{payload['config']['posting_dims']}`",
        f"- Hidden dims: `{payload['config']['hidden_dims']}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Train active dims: `{payload['config']['train_active_dims']}`",
        f"- Budget: `{payload['config']['budget']}`",
        f"- BM25 alphas: `{', '.join(map(str, payload['config']['bm25_alphas']))}`",
        '',
        '## Macro Mean',
        '',
        '| Source | NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['main_score']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {float(row['main_score']):.5f} | "
            f"{int(row['tasks'])} |",
        )
    lines.extend([
        '',
        '## Unit Rows',
        '',
        '| Task | Source | NDCG@10 | Touch | Dense O@100 | Recall@100 | MRR@20 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        fanout = row.get('fanout', {})
        overlap = row.get('teacher_overlap', {})
        metrics = row.get('metrics', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{float(row['main_score']):.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(overlap.get('overlap_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
            f"{float(metrics.get('map_at_100', 0.0)):.5f} |",
        )
    lines.extend([
        '',
        '## Training',
        '',
    ])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        lines.append('')
        for variant, train in unit['training'].items():
            lines.append(
                f"- `{variant}` device `{train['device']}`, "
                f"groups `{train['groups']}`, docs/group "
                f"`{train['docs_per_group']}`",
            )
            lines.append(f"  - losses: `{train['losses']}`")
            lines.append(f"  - listwise: `{train['listwise_losses']}`")
            lines.append(f"  - pairwise: `{train['pairwise_losses']}`")
            lines.append(f"  - score: `{train['score_losses']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_names = parse_csv(args.tasks)
    units = [
        run_task(args.shared_root / task, args=args)
        for task in task_names
    ]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get('teacher_overlap', {})
                    break
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'bm25_alphas': parse_float_csv(args.bm25_alphas),
            'budget': args.budget,
            'hidden_dims': args.hidden_dims,
            'posting_dims': args.posting_dims,
            'score_loss_mode': args.score_loss_mode,
            'shared_root': str(args.shared_root),
            'tasks': task_names,
            'train_active_dims': args.train_active_dims,
            'variants': parse_csv(args.variants),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'units': units,
    }
    output_json = args.output_root / args.json_name
    output_md = args.output_root / args.report_name
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
