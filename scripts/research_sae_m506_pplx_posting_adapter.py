#!/usr/bin/env python3
"""M506 PPLX-initiated posting adapter gate.

M505 identified the official PPLX int8 SentenceTransformer output as the
correct model-side preservation surface.  M506 tests the next boundary without
touching BM25 or qrels during training:

    materialized PPLX dense -> sparse active coordinates + residual sketch

The goal is to isolate posting conversion quality.  If this gate cannot
preserve dense teacher neighborhoods, a text-to-posting encoder has no stable
target yet.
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
    build_coordinate_heads,
    joint_projection,
    load_matrix_rows,
    load_qrels,
    pca_rotation,
    score_ranking,
    top_indices,
    topk_sparse,
    write_json,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m506-pplx-posting-adapter')
DEFAULT_TASKS = 'FiQA2018'
K_VALUES = (10, 20, 100, 1000)


@dataclass(frozen=True)
class StructuralSurface:
    doc_active: np.ndarray
    doc_coord: np.ndarray
    doc_sketch: np.ndarray
    doc_sparse: np.ndarray
    projection: np.ndarray
    query_coord: np.ndarray
    query_sketch: np.ndarray
    query_sparse: np.ndarray
    rotation: np.ndarray


@dataclass(frozen=True)
class ScoreGroups:
    doc_indices: np.ndarray
    query_indices: np.ndarray
    targets: np.ndarray
    weights: np.ndarray


class PostingAdapter(nn.Module):
    def __init__(
        self,
        *,
        input_dims: int,
        sketch_dims: int,
        hidden_dims: int,
        variant: str,
    ) -> None:
        super().__init__()
        if variant == 'linear':
            self.trunk = nn.Identity()
            trunk_dims = input_dims
        elif variant == 'mlp':
            self.trunk = nn.Sequential(
                nn.Linear(input_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
            )
            trunk_dims = hidden_dims
        else:
            raise ValueError(f'unknown variant: {variant}')
        self.coord = nn.Linear(trunk_dims, input_dims, bias=False)
        self.sketch = nn.Linear(trunk_dims, sketch_dims, bias=False)

    def project(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(values)
        return self.coord(hidden), self.sketch(hidden)

    def score_groups(
        self,
        queries: torch.Tensor,
        docs: torch.Tensor,
        *,
        active_dims: int,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        query_coord, query_sketch = self.project(queries)
        doc_shape = docs.shape
        flat_docs = docs.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
        doc_coord, doc_sketch = self.project(flat_docs)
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
        doc_active = hard_topk_values(doc_coord, active_dims)
        scores = (
            (doc_active * query_coord[:, None, :]).sum(dim=-1)
            + (doc_sketch * query_sketch[:, None, :]).sum(dim=-1)
        )
        return scores, {
            'doc_coord': doc_coord,
            'doc_sketch': doc_sketch,
            'query_coord': query_coord,
            'query_sketch': query_sketch,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M506 PPLX dense-to-posting adapter gate.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--variants', default='linear,mlp')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--train-active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--hidden-dims', type=int, default=1024)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--teacher-pool-k', type=int, default=128)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=256)
    parser.add_argument('--max-eval-queries', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--project-batch-size', type=int, default=4096)
    parser.add_argument('--learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.65)
    parser.add_argument('--listwise-weight', type=float, default=0.75)
    parser.add_argument('--target-weight', type=float, default=0.20)
    parser.add_argument('--balance-weight', type=float, default=0.015)
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.08)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=506)
    parser.add_argument('--json-name', default='m506_pplx_posting_adapter.json')
    parser.add_argument('--report-name', default='m506_pplx_posting_adapter.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m506] {message}', flush=True)


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def average(values: Sequence[float]) -> float:
    return round(float(sum(values) / len(values)), 5) if values else 0.0


def safe_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.nan_to_num(matrix.astype(np.float32), copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1.0e-12)
    return (matrix / norms).astype(np.float32)


def quantize_symmetric(matrix: np.ndarray, *, qmax: int) -> np.ndarray:
    matrix = matrix.astype(np.float32, copy=False)
    max_abs = np.max(np.abs(matrix), axis=1, keepdims=True)
    scale = np.maximum(max_abs / float(qmax), 1.0e-12)
    quantized = np.clip(np.rint(matrix / scale), -qmax, qmax)
    return safe_normalize(quantized.astype(np.float32) * scale)


def teacher_surface(name: str, matrix: np.ndarray) -> np.ndarray:
    if name == 'exact_dense':
        return safe_normalize(matrix)
    if name == 'row_int8':
        return quantize_symmetric(matrix, qmax=127)
    if name == 'row_int4':
        return quantize_symmetric(matrix, qmax=7)
    raise ValueError(f'unknown teacher surface: {name}')


def resolve_task_roots(raw_tasks: str, *, shared_root: Path) -> list[tuple[str, Path]]:
    roots = []
    for task in parse_csv(raw_tasks):
        root = shared_root / task
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
        roots.append((task, root))
    return roots


def resolve_device(raw: str) -> torch.device:
    if raw == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def split_queries(
    count: int,
    *,
    fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(count, dtype=np.int64)
    rng.shuffle(indices)
    train_count = max(1, min(count - 1, int(round(count * fraction))))
    train = np.asarray(sorted(indices[:train_count].tolist()), dtype=np.int64)
    eval_rows = np.asarray(sorted(indices[train_count:].tolist()), dtype=np.int64)
    if len(eval_rows) == 0:
        eval_rows = train.copy()
    return train, eval_rows


def select_projection_queries(
    query_count: int,
    train_queries: np.ndarray,
    *,
    fraction: float,
    seed: int,
) -> np.ndarray:
    if fraction >= 1.0:
        return train_queries
    if fraction <= 0.0:
        raise ValueError('projection-query-fraction must be positive')
    count = max(1, int(round(len(train_queries) * fraction)))
    rng = np.random.default_rng(seed)
    return np.asarray(
        sorted(rng.choice(train_queries, size=count, replace=False).tolist()),
        dtype=np.int64,
    )


def build_structural_surface(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    train_queries: np.ndarray,
    task: str,
    args: argparse.Namespace,
) -> StructuralSurface:
    rotation = pca_rotation(doc_matrix)
    doc_coord = (doc_matrix @ rotation).astype(np.float32)
    query_coord = (query_matrix @ rotation).astype(np.float32)
    doc_active = topk_sparse(
        doc_coord,
        active_dims=args.active_dims,
        normalize=False,
    )
    doc_sparse = topk_sparse(
        doc_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        query_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    doc_tail = (doc_coord - doc_active).astype(np.float32)
    projection_queries = select_projection_queries(
        len(query_matrix),
        train_queries,
        fraction=args.projection_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    projection = joint_projection(
        doc_tail=doc_tail,
        query_full=query_coord[projection_queries],
        sketch_dims=args.sketch_dims,
    )
    return StructuralSurface(
        doc_active=doc_active,
        doc_coord=doc_coord,
        doc_sketch=(doc_tail @ projection).astype(np.float32),
        doc_sparse=doc_sparse,
        projection=projection,
        query_coord=query_coord,
        query_sketch=(query_coord @ projection).astype(np.float32),
        query_sparse=query_sparse,
        rotation=rotation,
    )


def sample_random_negatives(
    *,
    doc_count: int,
    excluded: set[int],
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    values = []
    attempts = 0
    max_attempts = max(100, count * 25)
    while len(values) < count and attempts < max_attempts:
        index = int(rng.integers(0, doc_count))
        attempts += 1
        if index in excluded:
            continue
        excluded.add(index)
        values.append(index)
    return np.asarray(values, dtype=np.int64)


def group_weights(teacher_count: int, random_count: int) -> np.ndarray:
    values = [1.0 + 4.0 / math.log2(float(i) + 2.0) for i in range(teacher_count)]
    values.extend([0.20] * random_count)
    return np.asarray(values, dtype=np.float32)


def collect_score_groups(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    train_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> ScoreGroups:
    rng = np.random.default_rng(seed)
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
    for query_index in query_list:
        query_index = int(query_index)
        dense_scores = doc_matrix @ query_matrix[query_index]
        teacher_docs = top_indices(dense_scores, top_k=args.teacher_pool_k)
        excluded = set(int(index) for index in teacher_docs.tolist())
        negatives = sample_random_negatives(
            doc_count=len(doc_matrix),
            excluded=excluded,
            count=args.random_negatives,
            rng=rng,
        )
        selected = np.asarray(
            teacher_docs.tolist() + negatives.tolist(),
            dtype=np.int64,
        )
        query_rows.append(query_index)
        doc_rows.append(selected)
        target_rows.append(dense_scores[selected].astype(np.float32))
        weight_rows.append(group_weights(len(teacher_docs), len(negatives)))
    if not query_rows:
        raise ValueError('no score groups collected')
    return ScoreGroups(
        doc_indices=np.asarray(doc_rows, dtype=np.int64),
        query_indices=np.asarray(query_rows, dtype=np.int64),
        targets=np.asarray(target_rows, dtype=np.float32),
        weights=np.asarray(weight_rows, dtype=np.float32),
    )


def hard_topk_values(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return values
    indices = torch.topk(values.abs(), active_dims, dim=-1).indices
    mask = torch.zeros_like(values).scatter_(-1, indices, 1.0)
    return values * mask


def weighted_z_mse(
    predicted: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    pred_z = (predicted - predicted.mean(dim=1, keepdim=True))
    pred_z = pred_z / pred_z.std(dim=1, keepdim=True).clamp_min(1.0e-4)
    target_z = target - target.mean(dim=1, keepdim=True)
    target_z = target_z / target_z.std(dim=1, keepdim=True).clamp_min(1.0e-4)
    scaled = (pred_z - target_z).pow(2) * weights
    return scaled.sum() / weights.sum().clamp_min(1.0)


def listwise_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    args: argparse.Namespace,
) -> torch.Tensor:
    teacher = torch.softmax(target / args.teacher_temperature, dim=1)
    student = torch.log_softmax(predicted / args.student_temperature, dim=1)
    return F.kl_div(student, teacher, reduction='batchmean')


def target_projection_loss(
    outputs: dict[str, torch.Tensor],
    *,
    doc_coord_target: torch.Tensor,
    doc_sketch_target: torch.Tensor,
    query_coord_target: torch.Tensor,
    query_sketch_target: torch.Tensor,
) -> torch.Tensor:
    coord_loss = F.mse_loss(
        F.normalize(outputs['doc_coord'], dim=-1),
        F.normalize(doc_coord_target, dim=-1),
    )
    coord_loss = coord_loss + F.mse_loss(
        F.normalize(outputs['query_coord'], dim=-1),
        F.normalize(query_coord_target, dim=-1),
    )
    sketch_loss = F.mse_loss(
        F.normalize(outputs['doc_sketch'], dim=-1),
        F.normalize(doc_sketch_target, dim=-1),
    )
    sketch_loss = sketch_loss + F.mse_loss(
        F.normalize(outputs['query_sketch'], dim=-1),
        F.normalize(query_sketch_target, dim=-1),
    )
    return coord_loss + sketch_loss


def balance_loss(values: torch.Tensor) -> torch.Tensor:
    load = torch.softmax(values.abs() / math.sqrt(values.shape[-1]), dim=-1)
    mean_load = load.mean(dim=0)
    target = 1.0 / float(values.shape[-1])
    return ((mean_load - target) ** 2).mean() * values.shape[-1]


def train_adapter(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    groups: ScoreGroups,
    structural: StructuralSurface,
    variant: str,
    args: argparse.Namespace,
) -> tuple[PostingAdapter, dict[str, Any]]:
    torch.manual_seed(args.seed + sum(ord(ch) for ch in variant))
    device = resolve_device(args.device)
    model = PostingAdapter(
        input_dims=doc_matrix.shape[1],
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
    doc_coord_target = torch.tensor(
        structural.doc_coord,
        dtype=torch.float32,
        device=device,
    )
    doc_sketch_target = torch.tensor(
        structural.doc_sketch,
        dtype=torch.float32,
        device=device,
    )
    query_coord_target = torch.tensor(
        structural.query_coord,
        dtype=torch.float32,
        device=device,
    )
    query_sketch_target = torch.tensor(
        structural.query_sketch,
        dtype=torch.float32,
        device=device,
    )
    traces: dict[str, list[float]] = {
        'balance': [],
        'listwise': [],
        'loss': [],
        'score': [],
        'target': [],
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
            predicted, outputs = model.score_groups(
                query_batch,
                doc_batch,
                active_dims=args.train_active_dims,
            )
            score = weighted_z_mse(predicted, targets, weights)
            listwise = listwise_loss(predicted, targets, args=args)
            target = target_projection_loss(
                outputs,
                doc_coord_target=doc_coord_target[doc_indices],
                doc_sketch_target=doc_sketch_target[doc_indices],
                query_coord_target=query_coord_target[query_indices],
                query_sketch_target=query_sketch_target[query_indices],
            )
            flat_doc_coord = outputs['doc_coord'].reshape(
                -1,
                outputs['doc_coord'].shape[-1],
            )
            balance = balance_loss(torch.cat([outputs['query_coord'], flat_doc_coord]))
            loss = (
                args.score_weight * score
                + args.listwise_weight * listwise
                + args.target_weight * target
                + args.balance_weight * balance
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_values['balance'].append(float(balance.detach().cpu()))
            epoch_values['listwise'].append(float(listwise.detach().cpu()))
            epoch_values['loss'].append(float(loss.detach().cpu()))
            epoch_values['score'].append(float(score.detach().cpu()))
            epoch_values['target'].append(float(target.detach().cpu()))
        for key, values in epoch_values.items():
            traces[key].append(round(float(np.mean(values)), 6))
    return model.cpu(), {
        'device': str(device),
        'docs_per_group': int(groups.doc_indices.shape[1]),
        'groups': int(len(groups.query_indices)),
        'variant': variant,
        **{f'{key}_trace': values for key, values in traces.items()},
    }


def project_all(
    model: PostingAdapter,
    matrix: np.ndarray,
    *,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    coord_chunks = []
    sketch_chunks = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            batch = torch.tensor(matrix[start:start + batch_size])
            coord, sketch = model.project(batch.to(dtype=torch.float32))
            coord_chunks.append(coord.cpu().numpy().astype(np.float32))
            sketch_chunks.append(sketch.cpu().numpy().astype(np.float32))
    return np.concatenate(coord_chunks, axis=0), np.concatenate(sketch_chunks, axis=0)


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = left.astype(np.float64) - float(np.mean(left))
    right = right.astype(np.float64) - float(np.mean(right))
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1.0e-12:
        return 0.0
    return float((left @ right) / denom)


def route_scores(
    *,
    doc_active: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    query_index: int,
    doc_indices: np.ndarray,
) -> np.ndarray:
    return (
        doc_active[doc_indices] @ query_coord[query_index]
        + doc_sketch[doc_indices] @ query_sketch[query_index]
    ).astype(np.float32)


def dense_rankings(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    query_indices: np.ndarray,
    top_k: int,
) -> dict[int, np.ndarray]:
    rankings = {}
    for query_index in query_indices.tolist():
        scores = doc_matrix @ query_matrix[int(query_index)]
        rankings[int(query_index)] = top_indices(scores, top_k=top_k)
    return rankings


def ranking_to_score_rows(
    *,
    doc_ids: Sequence[str],
    indices: np.ndarray,
    scores: np.ndarray,
    top_k: int,
) -> list[tuple[str, float]]:
    order = np.argsort(-scores, kind='mergesort')[:top_k]
    return [
        (str(doc_ids[int(indices[int(offset)])]), float(scores[int(offset)]))
        for offset in order.tolist()
    ]


def evaluate_dense_source(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    teacher_rankings: dict[int, np.ndarray],
    materialized_rankings: dict[int, np.ndarray],
    top_k: int,
) -> dict[str, Any]:
    metric_rows = []
    teacher_overlaps = []
    materialized_overlaps = []
    doc_all = np.arange(len(doc_ids), dtype=np.int64)
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = str(query_ids[query_index])
        if query_id not in qrels:
            continue
        scores = doc_matrix @ query_matrix[query_index]
        ranking = top_indices(scores, top_k=top_k)
        score_rows = ranking_to_score_rows(
            doc_ids=doc_ids,
            indices=doc_all[ranking],
            scores=scores[ranking],
            top_k=top_k,
        )
        metric_rows.append(score_ranking(
            ranking=score_rows,
            qrels=qrels[query_id],
            k_values=K_VALUES,
        ))
        teacher_overlaps.append(overlap_at(ranking, teacher_rankings[query_index], 100))
        materialized_overlaps.append(
            overlap_at(ranking, materialized_rankings[query_index], 100),
        )
    return {
        'candidate_recall_at_100': 1.0,
        'fanout': {'mean_touched_docs': len(doc_ids), 'mean_touched_ratio': 1.0},
        'metrics': average_metric_rows(metric_rows),
        'overlap_vs_materialized_at_100': average(materialized_overlaps),
        'overlap_vs_teacher_at_100': average(teacher_overlaps),
        'queries': len(metric_rows),
    }


def evaluate_posting_route(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_active: np.ndarray,
    doc_coord: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    candidate_doc_coord: np.ndarray | None = None,
    candidate_query_coord: np.ndarray | None = None,
    qrels: dict[str, dict[str, float]],
    eval_queries: np.ndarray,
    teacher_rankings: dict[int, np.ndarray],
    materialized_rankings: dict[int, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, Any]:
    candidate_docs = candidate_doc_coord if candidate_doc_coord is not None else doc_coord
    candidate_queries = (
        candidate_query_coord
        if candidate_query_coord is not None
        else query_coord
    )
    doc_sparse = topk_sparse(
        candidate_docs,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        candidate_queries,
        active_dims=args.active_dims,
        normalize=True,
    )
    heads = build_coordinate_heads(doc_sparse, prefix=args.prefix)
    metric_rows = []
    fanouts = []
    candidate_recalls = []
    teacher_overlaps = []
    materialized_overlaps = []
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = str(query_ids[query_index])
        if query_id not in qrels:
            continue
        candidates = heads.candidates(query_sparse[query_index])
        fanouts.append(len(candidates) / float(max(len(doc_ids), 1)))
        if len(candidates) == 0:
            metric_rows.append(score_ranking(
                ranking=[],
                qrels=qrels[query_id],
                k_values=K_VALUES,
            ))
            candidate_recalls.append(0.0)
            teacher_overlaps.append(0.0)
            materialized_overlaps.append(0.0)
            continue
        scores = route_scores(
            doc_active=doc_active,
            doc_sketch=doc_sketch,
            query_coord=query_coord,
            query_sketch=query_sketch,
            query_index=query_index,
            doc_indices=candidates,
        )
        ranking_rows = ranking_to_score_rows(
            doc_ids=doc_ids,
            indices=candidates,
            scores=scores,
            top_k=args.top_k,
        )
        metric_rows.append(score_ranking(
            ranking=ranking_rows,
            qrels=qrels[query_id],
            k_values=K_VALUES,
        ))
        order = np.argsort(-scores, kind='mergesort')[:args.top_k]
        ranked_indices = candidates[order]
        teacher_top = teacher_rankings[query_index][:100]
        materialized_top = materialized_rankings[query_index][:100]
        candidate_set = set(int(index) for index in candidates.tolist())
        candidate_recalls.append(
            len(candidate_set & set(int(i) for i in teacher_top.tolist())) / 100.0,
        )
        teacher_overlaps.append(overlap_at(ranked_indices, teacher_top, 100))
        materialized_overlaps.append(overlap_at(ranked_indices, materialized_top, 100))
    return {
        'candidate_recall_at_100': average(candidate_recalls),
        'fanout': {
            'mean_touched_docs': round(float(np.mean(fanouts)) * len(doc_ids), 2)
            if fanouts else 0.0,
            'mean_touched_ratio': average(fanouts),
        },
        'metrics': average_metric_rows(metric_rows),
        'overlap_vs_materialized_at_100': average(materialized_overlaps),
        'overlap_vs_teacher_at_100': average(teacher_overlaps),
        'queries': len(metric_rows),
    }


def average_metric_rows(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    names = sorted(rows[0])
    return {name: average([row[name] for row in rows]) for name in names}


def overlap_at(left: np.ndarray, right: np.ndarray, k: int) -> float:
    left_set = set(int(index) for index in left[:k].tolist())
    right_set = set(int(index) for index in right[:k].tolist())
    return len(left_set & right_set) / float(max(len(right_set), 1))


def geometry_metrics(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    doc_active: np.ndarray,
    doc_sketch: np.ndarray,
    query_coord: np.ndarray,
    query_sketch: np.ndarray,
    eval_queries: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, float]:
    query_rows = eval_queries
    if args.max_eval_queries > 0 and len(query_rows) > args.max_eval_queries:
        rng = np.random.default_rng(args.seed + 17)
        query_rows = np.asarray(
            sorted(rng.choice(query_rows, size=args.max_eval_queries, replace=False)),
            dtype=np.int64,
        )
    pearsons = []
    overlaps = []
    pairwise = []
    for query_index in query_rows.tolist():
        query_index = int(query_index)
        dense_scores = doc_matrix @ query_matrix[query_index]
        student_scores = (
            doc_active @ query_coord[query_index]
            + doc_sketch @ query_sketch[query_index]
        )
        pearsons.append(pearson(dense_scores, student_scores))
        overlaps.append(
            overlap_at(
                top_indices(student_scores, top_k=100),
                top_indices(dense_scores, top_k=100),
                100,
            ),
        )
        pairwise.append(pairwise_agreement(dense_scores, student_scores))
    return {
        'pairwise_agreement': average(pairwise),
        'score_pearson': average(pearsons),
        'top100_overlap': average(overlaps),
    }


def pairwise_agreement(
    dense_scores: np.ndarray,
    student_scores: np.ndarray,
    *,
    pairs: int = 2048,
) -> float:
    rng = np.random.default_rng(506)
    left = rng.integers(0, len(dense_scores), size=pairs, dtype=np.int64)
    right = rng.integers(0, len(dense_scores), size=pairs, dtype=np.int64)
    dense_delta = dense_scores[left] - dense_scores[right]
    student_delta = student_scores[left] - student_scores[right]
    valid = np.abs(dense_delta) > 1.0e-6
    if not np.any(valid):
        return 0.0
    return float((dense_delta[valid] * student_delta[valid] > 0.0).mean())


def run_task(task_name: str, task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    log(f'{task_name}: load rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    materialized_docs = safe_normalize(documents.matrix)
    materialized_queries = safe_normalize(queries.matrix)
    teacher_docs = teacher_surface(args.teacher_surface, materialized_docs)
    teacher_queries = teacher_surface(args.teacher_surface, materialized_queries)
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task_name),
    )
    if args.max_eval_queries > 0 and len(eval_queries) > args.max_eval_queries:
        rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name) + 91)
        eval_queries = np.asarray(
            sorted(rng.choice(eval_queries, size=args.max_eval_queries, replace=False)),
            dtype=np.int64,
        )
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    log(
        f'{task_name}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train={len(train_queries)} eval={len(eval_queries)}',
    )
    materialized_rankings = dense_rankings(
        doc_matrix=materialized_docs,
        query_matrix=materialized_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    teacher_rankings = dense_rankings(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        query_indices=eval_queries,
        top_k=args.top_k,
    )
    log(f'{task_name}: build structural compiler')
    structural = build_structural_surface(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        task=task_name,
        args=args,
    )
    sources: dict[str, Any] = {
        'exact_materialized_dense': evaluate_dense_source(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=materialized_docs,
            query_matrix=materialized_queries,
            eval_queries=eval_queries,
            qrels=qrels,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            top_k=args.top_k,
        ),
        f'teacher_{args.teacher_surface}_dense': evaluate_dense_source(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            eval_queries=eval_queries,
            qrels=qrels,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            top_k=args.top_k,
        ),
        'm506_structural_compiler': evaluate_posting_route(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_active=structural.doc_active,
            doc_coord=structural.doc_coord,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            args=args,
        ),
    }
    geometry = {
        'm506_structural_compiler': geometry_metrics(
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            doc_active=structural.doc_active,
            doc_sketch=structural.doc_sketch,
            query_coord=structural.query_coord,
            query_sketch=structural.query_sketch,
            eval_queries=eval_queries,
            args=args,
        ),
    }
    training = {}
    groups = collect_score_groups(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        args=args,
        seed=args.seed + len(task_name),
    )
    for variant in parse_csv(args.variants):
        log(f'{task_name}: train adapter {variant}')
        model, training_row = train_adapter(
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            groups=groups,
            structural=structural,
            variant=variant,
            args=args,
        )
        training[variant] = training_row
        log(f'{task_name}: project adapter {variant}')
        doc_coord, doc_sketch = project_all(
            model,
            teacher_docs,
            batch_size=args.project_batch_size,
        )
        query_coord, query_sketch = project_all(
            model,
            teacher_queries,
            batch_size=args.project_batch_size,
        )
        doc_active = topk_sparse(
            doc_coord,
            active_dims=args.active_dims,
            normalize=False,
        )
        source = f'm506_{variant}_adapter'
        sources[source] = evaluate_posting_route(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_active=doc_active,
            doc_coord=doc_coord,
            doc_sketch=doc_sketch,
            query_coord=query_coord,
            query_sketch=query_sketch,
            qrels=qrels,
            eval_queries=eval_queries,
            teacher_rankings=teacher_rankings,
            materialized_rankings=materialized_rankings,
            args=args,
        )
        sources[f'm506_{variant}_candidates_structural_score'] = (
            evaluate_posting_route(
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_active=structural.doc_active,
                doc_coord=structural.doc_coord,
                doc_sketch=structural.doc_sketch,
                query_coord=structural.query_coord,
                query_sketch=structural.query_sketch,
                candidate_doc_coord=doc_coord,
                candidate_query_coord=query_coord,
                qrels=qrels,
                eval_queries=eval_queries,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                args=args,
            )
        )
        sources[f'm506_structural_candidates_{variant}_score'] = (
            evaluate_posting_route(
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_active=doc_active,
                doc_coord=doc_coord,
                doc_sketch=doc_sketch,
                query_coord=query_coord,
                query_sketch=query_sketch,
                candidate_doc_coord=structural.doc_coord,
                candidate_query_coord=structural.query_coord,
                qrels=qrels,
                eval_queries=eval_queries,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                args=args,
            )
        )
        geometry[source] = geometry_metrics(
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            doc_active=doc_active,
            doc_sketch=doc_sketch,
            query_coord=query_coord,
            query_sketch=query_sketch,
            eval_queries=eval_queries,
            args=args,
        )
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'geometry': geometry,
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task_name,
        'task_root': str(task_root),
        'training': training,
    }


def summarize_payload(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = {}
    unit_rows = []
    for unit in units:
        for source, row in unit['sources'].items():
            by_source.setdefault(source, []).append(row)
            metrics = row.get('metrics', {})
            unit_rows.append({
                'candidate_recall_at_100': row.get('candidate_recall_at_100', 0.0),
                'fanout': row.get('fanout', {}),
                'main_score': metrics.get('ndcg_at_10', 0.0),
                'metrics': metrics,
                'overlap_vs_teacher_at_100': row.get('overlap_vs_teacher_at_100', 0.0),
                'source': source,
                'task': unit['task'],
            })
    source_macro = {}
    for source, rows in sorted(by_source.items()):
        source_macro[source] = {
            'candidate_recall_at_100': average([
                float(row.get('candidate_recall_at_100', 0.0)) for row in rows
            ]),
            'main_score': average([
                float(row.get('metrics', {}).get('ndcg_at_10', 0.0))
                for row in rows
            ]),
            'overlap_vs_teacher_at_100': average([
                float(row.get('overlap_vs_teacher_at_100', 0.0))
                for row in rows
            ]),
            'tasks': len(rows),
            'touched_ratio': average([
                float(row.get('fanout', {}).get('mean_touched_ratio', 0.0))
                for row in rows
            ]),
        }
    return {'source_macro': source_macro, 'unit_rows': unit_rows}


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get('metrics', {}).get(name, 0.0))


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M506 PPLX Posting Adapter Gate',
        '',
        'M506 tests whether the official PPLX dense surface can be converted',
        'into an indexable posting surface without BM25 or qrels in training.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Sketch dims: `{payload['config']['sketch_dims']}`",
        f"- Prefix: `{payload['config']['prefix']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    source_rows: dict[str, list[dict[str, Any]]] = {}
    for unit in payload['units']:
        for source, row in unit['sources'].items():
            source_rows.setdefault(source, []).append(row)
    for source, rows in sorted(
        source_rows.items(),
        key=lambda item: -average([metric(row, 'ndcg_at_10') for row in item[1]]),
    ):
        lines.append(
            f"| `{source}` | "
            f"{average([metric(row, 'ndcg_at_10') for row in rows]):.5f} | "
            f"{average([metric(row, 'recall_at_100') for row in rows]):.5f} | "
            f"{average([metric(row, 'mrr_at_20') for row in rows]):.5f} | "
            f"{average([metric(row, 'map_at_100') for row in rows]):.5f} | "
            f"{average([float(row.get('overlap_vs_teacher_at_100', 0.0)) for row in rows]):.5f} | "
            f"{average([float(row.get('candidate_recall_at_100', 0.0)) for row in rows]):.5f} | "
            f"{average([float(row.get('fanout', {}).get('mean_touched_ratio', 0.0)) for row in rows]):.5f} |",
        )
    lines.extend([
        '',
        '## Dense-Function Geometry',
        '',
        '| Task | Source | Score Pearson | Top100 Overlap | Pairwise |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for source, row in sorted(unit['geometry'].items()):
            lines.append(
                f"| `{unit['task']}` | `{source}` | "
                f"{float(row.get('score_pearson', 0.0)):.5f} | "
                f"{float(row.get('top100_overlap', 0.0)):.5f} | "
                f"{float(row.get('pairwise_agreement', 0.0)):.5f} |",
            )
    lines.extend(['', '## Training', ''])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        if not unit['training']:
            lines.append('- no trainable adapter variants')
        for variant, row in sorted(unit['training'].items()):
            lines.append(
                f"- `{variant}` groups `{row['groups']}`, "
                f"docs/group `{row['docs_per_group']}`, device `{row['device']}`",
            )
            for key in ['loss', 'score', 'listwise', 'target', 'balance']:
                lines.append(f"  - {key}: `{row[f'{key}_trace']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_roots = resolve_task_roots(args.tasks, shared_root=args.shared_root)
    units = [run_task(task, root, args=args) for task, root in task_roots]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'prefix': args.prefix,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
            'variants': parse_csv(args.variants),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summarize_payload(units),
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
