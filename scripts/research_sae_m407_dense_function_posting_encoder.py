#!/usr/bin/env python3
"""M407 dense-function distilled posting encoder.

M407 trains an indexable sparse-coordinate + residual-sketch student to
approximate a dense teacher similarity function.  It is qrels-free during
training; qrels are used only for final evaluation.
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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    summarize,
    top_indices,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    parse_csv,
    split_queries,
)
from research_sae_m401_structural_dense_tail_distillation import (
    build_targets,
    dense_listwise_loss,
    dense_pairwise_loss,
    evaluate_routes,
    make_route,
    weighted_standardized_loss,
)
from research_sae_m404_multitask_dense_preservation import resolve_task_roots


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m407-dense-function-posting-encoder')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_VARIANTS = 'shared_linear,shared_mlp'


@dataclass(frozen=True)
class FunctionGroups:
    query_indices: np.ndarray
    doc_indices: np.ndarray
    dense_targets: np.ndarray
    weights: np.ndarray


class PostingTower(nn.Module):
    def __init__(
        self,
        *,
        input_dims: int,
        hidden_dims: int,
        output_dims: int,
        variant: str,
    ):
        super().__init__()
        if variant == 'linear':
            self.net = nn.Linear(input_dims, output_dims, bias=False)
        elif variant == 'mlp':
            self.net = nn.Sequential(
                nn.Linear(input_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, output_dims, bias=False),
            )
        else:
            raise ValueError(f'unknown tower variant: {variant}')

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class DenseFunctionPostingEncoder(nn.Module):
    def __init__(
        self,
        *,
        input_dims: int,
        posting_dims: int,
        sketch_dims: int,
        hidden_dims: int,
        variant: str,
    ):
        super().__init__()
        if variant == 'shared_linear':
            self.doc_coord = PostingTower(
                input_dims=input_dims,
                hidden_dims=hidden_dims,
                output_dims=posting_dims,
                variant='linear',
            )
            self.query_coord = self.doc_coord
            self.doc_sketch = PostingTower(
                input_dims=input_dims,
                hidden_dims=hidden_dims,
                output_dims=sketch_dims,
                variant='linear',
            )
            self.query_sketch = self.doc_sketch
        elif variant == 'shared_mlp':
            self.doc_coord = PostingTower(
                input_dims=input_dims,
                hidden_dims=hidden_dims,
                output_dims=posting_dims,
                variant='mlp',
            )
            self.query_coord = self.doc_coord
            self.doc_sketch = PostingTower(
                input_dims=input_dims,
                hidden_dims=hidden_dims,
                output_dims=sketch_dims,
                variant='mlp',
            )
            self.query_sketch = self.doc_sketch
        elif variant == 'dual_mlp':
            self.doc_coord = PostingTower(
                input_dims=input_dims,
                hidden_dims=hidden_dims,
                output_dims=posting_dims,
                variant='mlp',
            )
            self.query_coord = PostingTower(
                input_dims=input_dims,
                hidden_dims=hidden_dims,
                output_dims=posting_dims,
                variant='mlp',
            )
            self.doc_sketch = PostingTower(
                input_dims=input_dims,
                hidden_dims=hidden_dims,
                output_dims=sketch_dims,
                variant='mlp',
            )
            self.query_sketch = PostingTower(
                input_dims=input_dims,
                hidden_dims=hidden_dims,
                output_dims=sketch_dims,
                variant='mlp',
            )
        else:
            raise ValueError(f'unknown variant: {variant}')
        self.variant = variant

    def project_docs(self, docs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.doc_coord(docs), self.doc_sketch(docs)

    def project_queries(
        self,
        queries: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.query_coord(queries), self.query_sketch(queries)

    def score_groups(
        self,
        queries: torch.Tensor,
        docs: torch.Tensor,
        *,
        active_dims: int,
    ) -> torch.Tensor:
        query_coord, query_sketch = self.project_queries(queries)
        doc_shape = docs.shape
        flat_docs = docs.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
        doc_coord, doc_sketch = self.project_docs(flat_docs)
        doc_coord = doc_coord.reshape(
            doc_shape[0],
            doc_shape[1],
            doc_coord.shape[-1],
        )
        doc_sketch = doc_sketch.reshape(
            doc_shape[0],
            doc_shape[1],
            doc_sketch.shape[-1],
        )
        doc_coord = hard_topk_values(doc_coord, active_dims)
        active_scores = (query_coord[:, None, :] * doc_coord).sum(dim=-1)
        sketch_scores = (query_sketch[:, None, :] * doc_sketch).sum(dim=-1)
        return active_scores + sketch_scores


def hard_topk_values(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return values
    top = torch.topk(values.abs(), active_dims, dim=-1).indices
    mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
    return values * mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M407 dense-function posting encoder canary.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--variants', default=DEFAULT_VARIANTS)
    parser.add_argument('--posting-dims', type=int, default=512)
    parser.add_argument('--sketch-dims', type=int, default=128)
    parser.add_argument('--hidden-dims', type=int, default=768)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--train-active-dims', type=int, default=128)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--teacher-pool-k', type=int, default=128)
    parser.add_argument('--teacher-top-k', type=int, default=64)
    parser.add_argument('--structural-pool-k', type=int, default=128)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=0)
    parser.add_argument('--geometry-eval-queries', type=int, default=96)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.25)
    parser.add_argument('--listwise-weight', type=float, default=0.90)
    parser.add_argument('--pairwise-weight', type=float, default=0.55)
    parser.add_argument('--balance-weight', type=float, default=0.02)
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.08)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=8.0)
    parser.add_argument('--seed', type=int, default=407)
    parser.add_argument('--report-name', default='m407_dense_function_encoder.md')
    parser.add_argument('--json-name', default='m407_dense_function_encoder.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m407] {message}', flush=True)


def sample_random_negatives(
    *,
    doc_count: int,
    excluded: set[int],
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    output = []
    attempts = 0
    max_attempts = max(count * 20, 100)
    while len(output) < count and attempts < max_attempts:
        value = int(rng.integers(0, doc_count))
        attempts += 1
        if value in excluded:
            continue
        excluded.add(value)
        output.append(value)
    return np.asarray(output, dtype=np.int64)


def collect_function_groups(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    train_queries: np.ndarray,
    structural_scores: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> FunctionGroups:
    rng = np.random.default_rng(seed)
    doc_count = doc_matrix.shape[0]
    query_list = train_queries.tolist()
    if args.max_train_groups > 0 and len(query_list) > args.max_train_groups:
        query_list = sorted(
            rng.choice(
                np.asarray(query_list, dtype=np.int64),
                size=args.max_train_groups,
                replace=False,
            ).tolist(),
        )
    query_rows = []
    doc_rows = []
    target_rows = []
    weight_rows = []
    pool_k = max(args.teacher_pool_k, args.teacher_top_k)
    for query_index in query_list:
        query_index = int(query_index)
        dense_scores = doc_matrix @ query_matrix[query_index]
        teacher_docs = top_indices(dense_scores, top_k=pool_k)
        structural_docs = top_indices(
            structural_scores[query_index],
            top_k=args.structural_pool_k,
        )
        excluded = set(int(index) for index in teacher_docs.tolist())
        excluded.update(int(index) for index in structural_docs.tolist())
        negatives = sample_random_negatives(
            doc_count=doc_count,
            excluded=excluded,
            count=args.random_negatives,
            rng=rng,
        )
        selected = np.asarray(
            teacher_docs.tolist() + structural_docs.tolist() + negatives.tolist(),
            dtype=np.int64,
        )
        weights = group_weights(
            teacher_count=len(teacher_docs),
            structural_count=len(structural_docs),
            random_count=len(negatives),
        )
        query_rows.append(query_index)
        doc_rows.append(selected)
        target_rows.append(dense_scores[selected].astype(np.float32))
        weight_rows.append(weights)
    if not doc_rows:
        raise ValueError('no M407 function groups collected')
    return FunctionGroups(
        query_indices=np.asarray(query_rows, dtype=np.int64),
        doc_indices=np.asarray(doc_rows, dtype=np.int64),
        dense_targets=np.asarray(target_rows, dtype=np.float32),
        weights=np.asarray(weight_rows, dtype=np.float32),
    )


def group_weights(
    *,
    teacher_count: int,
    structural_count: int,
    random_count: int,
) -> np.ndarray:
    values = []
    for index in range(teacher_count):
        values.append(1.0 + 4.0 / math.log2(float(index) + 2.0))
    for index in range(structural_count):
        values.append(0.55 + 1.0 / math.log2(float(index) + 2.0))
    values.extend([0.20] * random_count)
    return np.asarray(values, dtype=np.float32)


def train_encoder(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    groups: FunctionGroups,
    variant: str,
    args: argparse.Namespace,
) -> tuple[DenseFunctionPostingEncoder, dict[str, Any]]:
    torch.manual_seed(args.seed + sum(ord(ch) for ch in variant))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DenseFunctionPostingEncoder(
        input_dims=doc_matrix.shape[1],
        posting_dims=args.posting_dims,
        sketch_dims=args.sketch_dims,
        hidden_dims=args.hidden_dims,
        variant=variant,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(groups.query_indices, dtype=torch.long),
        torch.tensor(groups.doc_indices, dtype=torch.long),
        torch.tensor(groups.dense_targets, dtype=torch.float32),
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
    traces: dict[str, list[float]] = {
        'balance': [],
        'listwise': [],
        'loss': [],
        'pairwise': [],
        'score': [],
    }
    model.train()
    for _epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for query_indices, doc_indices, targets, weights in loader:
            query_indices = query_indices.to(device)
            doc_indices = doc_indices.to(device)
            targets = targets.to(device)
            weights = weights.to(device)
            query_batch = query_tensor[query_indices]
            doc_batch = doc_tensor[doc_indices]
            predicted = model.score_groups(
                query_batch,
                doc_batch,
                active_dims=args.train_active_dims,
            )
            score_loss = weighted_standardized_loss(predicted, targets, weights)
            listwise_loss = dense_listwise_loss(predicted, targets, args)
            pairwise_loss = dense_pairwise_loss(predicted, targets, args)
            balance_loss = posting_balance_loss(
                model,
                query_batch,
                doc_batch,
                active_dims=args.train_active_dims,
            )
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
            epoch_values['balance'].append(float(balance_loss.detach().cpu()))
            epoch_values['listwise'].append(float(listwise_loss.detach().cpu()))
            epoch_values['loss'].append(float(loss.detach().cpu()))
            epoch_values['pairwise'].append(float(pairwise_loss.detach().cpu()))
            epoch_values['score'].append(float(score_loss.detach().cpu()))
        for key, values in epoch_values.items():
            traces[key].append(round(float(np.mean(values)), 6))
    return model.cpu(), {
        'device': str(device),
        'docs_per_group': int(groups.doc_indices.shape[1]),
        'groups': int(len(groups.query_indices)),
        'variant': variant,
        **{f'{key}_trace': values for key, values in traces.items()},
    }


def posting_balance_loss(
    model: DenseFunctionPostingEncoder,
    query_batch: torch.Tensor,
    doc_batch: torch.Tensor,
    *,
    active_dims: int,
) -> torch.Tensor:
    query_coord, _query_sketch = model.project_queries(query_batch)
    doc_shape = doc_batch.shape
    flat_docs = doc_batch.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
    doc_coord, _doc_sketch = model.project_docs(flat_docs)
    values = torch.cat([query_coord, doc_coord], dim=0)
    if active_dims <= 0 or active_dims >= values.shape[1]:
        soft_load = torch.softmax(values.abs(), dim=-1).mean(dim=0)
    else:
        temperature = max(float(active_dims), 1.0) ** -0.5
        soft_load = torch.softmax(values.abs() / temperature, dim=-1).mean(dim=0)
    target = 1.0 / float(max(values.shape[1], 1))
    return ((soft_load - target) ** 2).mean() * values.shape[1]


def project_all(
    model: DenseFunctionPostingEncoder,
    matrix: np.ndarray,
    *,
    is_query: bool,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    coord_chunks = []
    sketch_chunks = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            batch = torch.tensor(matrix[start:start + batch_size])
            batch = batch.to(dtype=torch.float32)
            if is_query:
                coord, sketch = model.project_queries(batch)
            else:
                coord, sketch = model.project_docs(batch)
            coord_chunks.append(coord.cpu().numpy().astype(np.float32))
            sketch_chunks.append(sketch.cpu().numpy().astype(np.float32))
    return np.concatenate(coord_chunks, axis=0), np.concatenate(sketch_chunks, axis=0)


def dense_function_metrics(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    doc_coord: np.ndarray,
    query_coord: np.ndarray,
    doc_sketch: np.ndarray,
    query_sketch: np.ndarray,
    eval_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    query_list = eval_queries.tolist()
    if len(query_list) > args.geometry_eval_queries:
        query_list = sorted(
            rng.choice(
                np.asarray(query_list, dtype=np.int64),
                size=args.geometry_eval_queries,
                replace=False,
            ).tolist(),
        )
    doc_active = hard_topk_np(doc_coord, args.active_dims)
    pearsons = []
    overlaps = []
    pairwise = []
    for query_index in query_list:
        query_index = int(query_index)
        dense_scores = doc_matrix @ query_matrix[query_index]
        student_scores = (
            doc_active @ query_coord[query_index]
            + doc_sketch @ query_sketch[query_index]
        )
        pearsons.append(pearson(dense_scores, student_scores))
        dense_top = set(int(i) for i in top_indices(dense_scores, top_k=100))
        student_top = set(int(i) for i in top_indices(student_scores, top_k=100))
        overlaps.append(len(dense_top & student_top) / 100.0)
        pairwise.append(pairwise_agreement(dense_scores, student_scores, rng))
    return {
        'geometry_queries': float(len(query_list)),
        'pairwise_agreement': round(float(np.mean(pairwise)), 5),
        'pearson': round(float(np.mean(pearsons)), 5),
        'top100_overlap': round(float(np.mean(overlaps)), 5),
    }


def hard_topk_np(values: np.ndarray, active_dims: int) -> np.ndarray:
    if active_dims <= 0 or active_dims >= values.shape[1]:
        output = values.astype(np.float32, copy=True)
    else:
        indices = np.argpartition(np.abs(values), -active_dims, axis=1)[:, -active_dims:]
        output = np.zeros_like(values, dtype=np.float32)
        rows = np.arange(values.shape[0])[:, None]
        output[rows, indices] = values[rows, indices]
    norms = np.linalg.norm(output, axis=1, keepdims=True)
    norms[norms <= 0.0] = 1.0
    return output / norms


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float64)
    right = right.astype(np.float64)
    left = left - left.mean()
    right = right - right.mean()
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1.0e-12:
        return 0.0
    return float((left @ right) / denom)


def pairwise_agreement(
    dense_scores: np.ndarray,
    student_scores: np.ndarray,
    rng: np.random.Generator,
    *,
    pairs: int = 2048,
) -> float:
    left = rng.integers(0, len(dense_scores), size=pairs, dtype=np.int64)
    right = rng.integers(0, len(dense_scores), size=pairs, dtype=np.int64)
    dense_delta = dense_scores[left] - dense_scores[right]
    student_delta = student_scores[left] - student_scores[right]
    valid = np.abs(dense_delta) > 1.0e-6
    if not np.any(valid):
        return 0.0
    return float((dense_delta[valid] * student_delta[valid] > 0.0).mean())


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
    eval_qrels = {
        queries.ids[int(index)]: qrels[queries.ids[int(index)]]
        for index in eval_queries.tolist()
        if queries.ids[int(index)] in qrels
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_queries={len(train_queries)} eval_queries={len(eval_queries)}',
    )
    log(f'{task}: build deterministic structural baseline')
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    structural_scores = (
        targets.doc_active @ targets.query_rot.T
        + targets.doc_sketch @ targets.query_sketch.T
    ).T.astype(np.float32)
    groups = collect_function_groups(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        structural_scores=structural_scores,
        args=args,
        seed=args.seed + len(task),
    )
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    routes = [
        make_route(
            name='m407_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
    ]
    training = {}
    geometry = {}
    for variant in parse_csv(args.variants):
        log(f'{task}: train {variant}')
        model, training_payload = train_encoder(
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            groups=groups,
            variant=variant,
            args=args,
        )
        training[variant] = training_payload
        log(f'{task}: project {variant}')
        doc_coord, doc_sketch = project_all(
            model,
            documents.matrix,
            is_query=False,
            batch_size=args.project_batch_size,
        )
        query_coord, query_sketch = project_all(
            model,
            queries.matrix,
            is_query=True,
            batch_size=args.project_batch_size,
        )
        geometry[variant] = dense_function_metrics(
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            doc_coord=doc_coord,
            query_coord=query_coord,
            doc_sketch=doc_sketch,
            query_sketch=query_sketch,
            eval_queries=eval_queries,
            args=args,
            seed=args.seed + sum(ord(ch) for ch in variant),
        )
        routes.append(
            make_route(
                name=f'm407_{variant}',
                doc_rot=doc_coord,
                query_rot=query_coord,
                doc_sketch=doc_sketch,
                query_sketch=query_sketch,
                args=args,
            ),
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
    log(f'{task}: evaluate routes')
    sources.update(
        evaluate_routes(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            routes=routes,
            bm25=bm25,
            args=args,
        ),
    )
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'geometry': geometry,
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
        'training': training,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M407 Dense-Function Posting Encoder',
        '',
        'M407 trains an indexable sparse-coordinate + residual-sketch',
        'student against a dense teacher similarity function.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Posting dims: `{payload['config']['posting_dims']}`",
        f"- Sketch dims: `{payload['config']['sketch_dims']}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Max train groups: `{payload['config']['max_train_groups']}`",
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
        '## Dense-Function Metrics',
        '',
        '| Task | Variant | Pearson | Top100 Overlap | Pairwise Agreement |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for variant, row in sorted(unit['geometry'].items()):
            lines.append(
                f"| `{unit['task']}` | `{variant}` | "
                f"{float(row['pearson']):.5f} | "
                f"{float(row['top100_overlap']):.5f} | "
                f"{float(row['pairwise_agreement']):.5f} |",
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
    lines.extend(['', '## Training', ''])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        for variant, training in sorted(unit['training'].items()):
            lines.append(
                f"- `{variant}` groups `{training['groups']}`, "
                f"docs/group `{training['docs_per_group']}`, "
                f"device `{training['device']}`",
            )
            for key in ['loss', 'score', 'listwise', 'pairwise', 'balance']:
                lines.append(f"  - {key}: `{training[f'{key}_trace']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    raw_task_names = parse_csv(args.tasks)
    task_roots = resolve_task_roots(raw_task_names, shared_root=args.shared_root)
    units = [run_task(task_root, args=args) for _name, task_root in task_roots]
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
            'max_train_groups': args.max_train_groups,
            'posting_dims': args.posting_dims,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': [name for name, _root in task_roots],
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
