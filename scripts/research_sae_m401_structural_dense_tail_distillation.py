#!/usr/bin/env python3
"""M401 structural dense-tail distillation canary.

M392-M396 works because it preserves dense retrieval through a structure:
active signed-coordinate postings plus a compact dense-tail sketch. Earlier
neural experiments learned posting scores or sparse posting heads, but did not
try to distill that full structure.

M401 starts with the dense-embedding input layer:

    dense embedding -> rotated structural coordinates + tail sketch

The training target is qrels-free. It uses the deterministic M392 structural
route as teacher, and qrels are used only for held-out evaluation.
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
    joint_projection,
    load_matrix_rows,
    load_qrels,
    pca_rotation,
    quantize_sketch,
    rows_from_scores,
    select_budget,
    score_source,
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


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m401-structural-dense-tail-distillation')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_VARIANTS = 'shared_linear,shared_mlp'


@dataclass(frozen=True)
class StructuralTargets:
    rotation: np.ndarray
    projection: np.ndarray
    doc_rot: np.ndarray
    query_rot: np.ndarray
    doc_active: np.ndarray
    doc_sparse: np.ndarray
    query_sparse: np.ndarray
    doc_sketch: np.ndarray
    query_sketch: np.ndarray


@dataclass(frozen=True)
class ScoreGroups:
    query_indices: np.ndarray
    doc_indices: np.ndarray
    targets: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class StructuralRoute:
    name: str
    doc_rot: np.ndarray
    query_rot: np.ndarray
    doc_active: np.ndarray
    doc_sparse: np.ndarray
    query_sparse: np.ndarray
    doc_sketch: Any
    query_sketch: np.ndarray
    heads: Any


class StructuralEncoder(nn.Module):
    def __init__(
        self,
        *,
        input_dims: int,
        sketch_dims: int,
        hidden_dims: int,
        variant: str,
    ):
        super().__init__()
        self.variant = variant
        if variant == 'shared_linear':
            self.trunk = nn.Identity()
            trunk_dims = input_dims
        elif variant == 'shared_mlp':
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
        self.coord_head = nn.Linear(trunk_dims, input_dims, bias=False)
        self.sketch_head = nn.Linear(trunk_dims, sketch_dims, bias=False)

    def project(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(values)
        return self.coord_head(hidden), self.sketch_head(hidden)

    def score_groups(
        self,
        queries: torch.Tensor,
        docs: torch.Tensor,
        *,
        active_dims: int,
    ) -> torch.Tensor:
        query_rot, query_sketch = self.project(queries)
        doc_shape = docs.shape
        flat_docs = docs.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
        doc_rot, doc_sketch = self.project(flat_docs)
        doc_rot = doc_rot.reshape(doc_shape[0], doc_shape[1], doc_rot.shape[-1])
        doc_sketch = doc_sketch.reshape(
            doc_shape[0],
            doc_shape[1],
            doc_sketch.shape[-1],
        )
        doc_active = hard_topk_values(doc_rot, active_dims)
        active_scores = (doc_active * query_rot[:, None, :]).sum(dim=-1)
        sketch_scores = (doc_sketch * query_sketch[:, None, :]).sum(dim=-1)
        return active_scores + sketch_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Distill M392 structural dense-tail targets.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--variants', default=DEFAULT_VARIANTS)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--hidden-dims', type=int, default=768)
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
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.80)
    parser.add_argument('--listwise-weight', type=float, default=0.35)
    parser.add_argument('--pairwise-weight', type=float, default=0.10)
    parser.add_argument('--coord-weight', type=float, default=0.20)
    parser.add_argument('--active-weight', type=float, default=0.80)
    parser.add_argument('--sketch-weight', type=float, default=0.80)
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.10)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=8.0)
    parser.add_argument('--blend-alpha', type=float, default=0.10)
    parser.add_argument('--seed', type=int, default=401)
    parser.add_argument('--report-name', default='m401_structural_dense_tail.md')
    parser.add_argument('--json-name', default='m401_structural_dense_tail.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m401] {message}', flush=True)


def hard_topk_values(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return values
    top = torch.topk(values.abs(), active_dims, dim=-1).indices
    mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
    return values * mask


def build_targets(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    train_queries: np.ndarray,
    args: argparse.Namespace,
    task: str,
) -> StructuralTargets:
    rotation = pca_rotation(doc_matrix)
    doc_rot = (doc_matrix @ rotation).astype(np.float32)
    query_rot = (query_matrix @ rotation).astype(np.float32)
    doc_sparse = topk_sparse(doc_rot, active_dims=args.active_dims, normalize=True)
    query_sparse = topk_sparse(
        query_rot,
        active_dims=args.active_dims,
        normalize=True,
    )
    doc_active = topk_sparse(doc_rot, active_dims=args.active_dims, normalize=False)
    doc_tail = (doc_rot - doc_active).astype(np.float32)
    rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task))
    query_pool = train_queries
    if len(query_pool) > 1 and args.projection_query_fraction < 1.0:
        count = max(1, int(round(len(query_pool) * args.projection_query_fraction)))
        query_pool = np.asarray(
            sorted(rng.choice(query_pool, size=count, replace=False).tolist()),
            dtype=np.int64,
        )
    projection = joint_projection(
        doc_tail=doc_tail,
        query_full=query_rot[query_pool],
        sketch_dims=args.sketch_dims,
    )
    doc_sketch = (doc_tail @ projection).astype(np.float32)
    query_sketch = (query_rot @ projection).astype(np.float32)
    return StructuralTargets(
        rotation=rotation,
        projection=projection,
        doc_rot=doc_rot,
        query_rot=query_rot,
        doc_active=doc_active,
        doc_sparse=doc_sparse,
        query_sparse=query_sparse,
        doc_sketch=doc_sketch,
        query_sketch=query_sketch,
    )


def build_teacher_groups(
    *,
    targets: StructuralTargets,
    train_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> ScoreGroups:
    rng = np.random.default_rng(seed)
    query_rows = []
    doc_rows = []
    target_rows = []
    weight_rows = []
    doc_count = targets.doc_rot.shape[0]
    query_list = train_queries.tolist()
    if args.max_train_groups > 0 and len(query_list) > args.max_train_groups:
        query_list = sorted(
            rng.choice(
                np.asarray(query_list, dtype=np.int64),
                size=args.max_train_groups,
                replace=False,
            ).tolist(),
        )
    pool_k = max(args.teacher_pool_k, args.teacher_top_k)
    for query_index in query_list:
        query_index = int(query_index)
        scores = teacher_scores_for_query(
            targets=targets,
            query_index=query_index,
            doc_indices=np.arange(doc_count, dtype=np.int64),
        )
        teacher_docs = top_indices(scores, top_k=pool_k)
        teacher_set = {int(index) for index in teacher_docs.tolist()}
        negatives = sample_random_negatives(
            doc_count=doc_count,
            excluded=teacher_set,
            count=args.random_negatives,
            rng=rng,
        )
        selected = np.asarray(teacher_docs.tolist() + negatives, dtype=np.int64)
        query_rows.append(query_index)
        doc_rows.append(selected)
        target_rows.append(scores[selected].astype(np.float32))
        weight_rows.append(group_weights(len(teacher_docs), len(negatives)))
    if not doc_rows:
        raise ValueError('no structural teacher groups collected')
    return ScoreGroups(
        query_indices=np.asarray(query_rows, dtype=np.int64),
        doc_indices=np.asarray(doc_rows, dtype=np.int64),
        targets=np.asarray(target_rows, dtype=np.float32),
        weights=np.asarray(weight_rows, dtype=np.float32),
    )


def teacher_scores_for_query(
    *,
    targets: StructuralTargets,
    query_index: int,
    doc_indices: np.ndarray,
) -> np.ndarray:
    active_scores = targets.doc_active[doc_indices] @ targets.query_rot[query_index]
    sketch_scores = targets.doc_sketch[doc_indices] @ targets.query_sketch[query_index]
    return (active_scores + sketch_scores).astype(np.float32)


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
        weights[row_index] = 0.40 + 4.0 / math.log2(float(row_index) + 2.0)
    return weights


def train_structural_encoder(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    targets: StructuralTargets,
    groups: ScoreGroups,
    variant: str,
    args: argparse.Namespace,
) -> tuple[StructuralEncoder, dict[str, Any]]:
    torch.manual_seed(args.seed + sum(ord(ch) for ch in variant))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StructuralEncoder(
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
    target_doc_rot = torch.tensor(targets.doc_rot, dtype=torch.float32, device=device)
    target_query_rot = torch.tensor(
        targets.query_rot,
        dtype=torch.float32,
        device=device,
    )
    target_doc_sketch = torch.tensor(
        targets.doc_sketch,
        dtype=torch.float32,
        device=device,
    )
    target_query_sketch = torch.tensor(
        targets.query_sketch,
        dtype=torch.float32,
        device=device,
    )
    losses = []
    score_losses = []
    listwise_losses = []
    pairwise_losses = []
    structure_losses = []
    model.train()
    for _epoch in range(args.epochs):
        epoch = []
        epoch_score = []
        epoch_listwise = []
        epoch_pairwise = []
        epoch_structure = []
        for query_indices, doc_indices, teacher_targets, weights in loader:
            query_indices = query_indices.to(device)
            doc_indices = doc_indices.to(device)
            teacher_targets = teacher_targets.to(device)
            weights = weights.to(device)
            predicted_scores = model.score_groups(
                query_tensor[query_indices],
                doc_tensor[doc_indices],
                active_dims=args.active_dims,
            )
            score_loss = weighted_standardized_loss(
                predicted_scores,
                teacher_targets,
                weights,
            )
            listwise_loss = dense_listwise_loss(predicted_scores, teacher_targets, args)
            pairwise_loss = dense_pairwise_loss(predicted_scores, teacher_targets, args)
            structure_loss = representation_loss(
                model=model,
                doc_tensor=doc_tensor,
                query_tensor=query_tensor,
                target_doc_rot=target_doc_rot,
                target_query_rot=target_query_rot,
                target_doc_sketch=target_doc_sketch,
                target_query_sketch=target_query_sketch,
                doc_indices=doc_indices,
                query_indices=query_indices,
                args=args,
            )
            loss = (
                args.score_weight * score_loss
                + args.listwise_weight * listwise_loss
                + args.pairwise_weight * pairwise_loss
                + structure_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch.append(float(loss.detach().cpu()))
            epoch_score.append(float(score_loss.detach().cpu()))
            epoch_listwise.append(float(listwise_loss.detach().cpu()))
            epoch_pairwise.append(float(pairwise_loss.detach().cpu()))
            epoch_structure.append(float(structure_loss.detach().cpu()))
        losses.append(round(float(np.mean(epoch)), 6))
        score_losses.append(round(float(np.mean(epoch_score)), 6))
        listwise_losses.append(round(float(np.mean(epoch_listwise)), 6))
        pairwise_losses.append(round(float(np.mean(epoch_pairwise)), 6))
        structure_losses.append(round(float(np.mean(epoch_structure)), 6))
    return model.cpu(), {
        'device': str(device),
        'docs_per_group': int(groups.doc_indices.shape[1]),
        'groups': int(len(groups.query_indices)),
        'listwise_losses': listwise_losses,
        'losses': losses,
        'pairwise_losses': pairwise_losses,
        'score_losses': score_losses,
        'structure_losses': structure_losses,
        'variant': variant,
    }


def weighted_standardized_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    scores = scores - scores.mean(dim=1, keepdim=True)
    targets = targets - targets.mean(dim=1, keepdim=True)
    score_scale = torch.clamp(scores.std(dim=1, keepdim=True), min=1.0e-4)
    target_scale = torch.clamp(targets.std(dim=1, keepdim=True), min=1.0e-4)
    scores = scores / score_scale
    targets = targets / target_scale
    return ((scores - targets) ** 2 * weights).sum() / torch.clamp(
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


def representation_loss(
    *,
    model: StructuralEncoder,
    doc_tensor: torch.Tensor,
    query_tensor: torch.Tensor,
    target_doc_rot: torch.Tensor,
    target_query_rot: torch.Tensor,
    target_doc_sketch: torch.Tensor,
    target_query_sketch: torch.Tensor,
    doc_indices: torch.Tensor,
    query_indices: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    unique_docs = torch.unique(doc_indices.reshape(-1))
    doc_rot, doc_sketch = model.project(doc_tensor[unique_docs])
    query_rot, query_sketch = model.project(query_tensor[query_indices])
    doc_rot_target = target_doc_rot[unique_docs]
    query_rot_target = target_query_rot[query_indices]
    doc_sketch_target = target_doc_sketch[unique_docs]
    query_sketch_target = target_query_sketch[query_indices]
    coord_loss = (
        F.mse_loss(doc_rot, doc_rot_target)
        + F.mse_loss(query_rot, query_rot_target)
    ) * args.coord_weight
    active_loss = (
        F.mse_loss(
            doc_rot * active_mask(doc_rot_target, args.active_dims),
            hard_topk_values(doc_rot_target, args.active_dims),
        )
        + F.mse_loss(
            query_rot * active_mask(query_rot_target, args.active_dims),
            hard_topk_values(query_rot_target, args.active_dims),
        )
    ) * args.active_weight
    sketch_loss = (
        F.mse_loss(doc_sketch, doc_sketch_target)
        + F.mse_loss(query_sketch, query_sketch_target)
    ) * args.sketch_weight
    return coord_loss + active_loss + sketch_loss


def active_mask(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    return (hard_topk_values(values, active_dims).abs() > 0.0).to(values.dtype)


def project_all(
    model: StructuralEncoder,
    matrix: np.ndarray,
    *,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    rot_chunks = []
    sketch_chunks = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            batch = torch.tensor(matrix[start:start + batch_size], dtype=torch.float32)
            rot, sketch = model.project(batch)
            rot_chunks.append(rot.cpu().numpy().astype(np.float32))
            sketch_chunks.append(sketch.cpu().numpy().astype(np.float32))
    return np.concatenate(rot_chunks, axis=0), np.concatenate(sketch_chunks, axis=0)


def make_route(
    *,
    name: str,
    doc_rot: np.ndarray,
    query_rot: np.ndarray,
    doc_sketch: np.ndarray,
    query_sketch: np.ndarray,
    args: argparse.Namespace,
) -> StructuralRoute:
    doc_active = topk_sparse(doc_rot, active_dims=args.active_dims, normalize=False)
    doc_sparse = topk_sparse(doc_rot, active_dims=args.active_dims, normalize=True)
    query_sparse = topk_sparse(
        query_rot,
        active_dims=args.active_dims,
        normalize=True,
    )
    return StructuralRoute(
        name=name,
        doc_rot=doc_rot,
        query_rot=query_rot,
        doc_active=doc_active,
        doc_sparse=doc_sparse,
        query_sparse=query_sparse,
        doc_sketch=quantize_sketch(doc_sketch),
        query_sketch=query_sketch,
        heads=build_coordinate_heads(doc_sparse, prefix=args.prefix),
    )


def route_scores(
    route: StructuralRoute,
    *,
    query_index: int,
    doc_indices: np.ndarray,
) -> np.ndarray:
    active = route.doc_active[doc_indices] @ route.query_rot[query_index]
    sketch = route.doc_sketch.rows_dot(doc_indices, route.query_sketch[query_index])
    return (active + sketch).astype(np.float32)


def evaluate_routes(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    query_texts: Sequence[str],
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    routes: Sequence[StructuralRoute],
    bm25: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_count = len(doc_ids)
    budget_docs = max(args.selection_min_k, int(math.ceil(doc_count * args.budget)))
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    rankings: dict[str, dict[str, list[tuple[str, float]]]] = {}
    touched: dict[str, list[int]] = {}
    overlaps: dict[str, list[float]] = {}
    for route in routes:
        source = route.name
        rankings[source] = {}
        touched[source] = []
        overlaps[source] = []
        for alpha in parse_float_csv(args.bm25_alphas):
            blend = f'{source}_bm25_zblend_{alpha_suffix(alpha)}'
            rankings[blend] = {}
            touched[blend] = []
            overlaps[blend] = []
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = query_ids[query_index]
        if query_id not in qrels:
            continue
        dense_scores = doc_matrix @ query_matrix[query_index]
        dense_top = set(int(i) for i in top_indices(dense_scores, top_k=100).tolist())
        bm25_scores = bm25.score_query(query_texts[query_index])
        bm25_selected = top_indices(bm25_scores, top_k=bm25_budget_docs)
        for route in routes:
            candidates = route.heads.candidates(route.query_sparse[query_index])
            candidate_scores = (
                route.doc_sparse[candidates] @ route.query_sparse[query_index]
            )
            selected = select_budget(candidates, candidate_scores, budget_docs)
            selected_scores = route_scores(
                route,
                query_index=query_index,
                doc_indices=selected,
            )
            add_ranking(
                source=route.name,
                query_id=query_id,
                doc_ids=doc_ids,
                candidates=selected,
                scores=selected_scores,
                dense_top=dense_top,
                rankings=rankings,
                touched=touched,
                overlaps=overlaps,
                top_k=args.top_k,
            )
            union = np.asarray(
                sorted(set(selected.tolist()) | set(bm25_selected.tolist())),
                dtype=np.int64,
            )
            union_tail = route_scores(
                route,
                query_index=query_index,
                doc_indices=union,
            )
            union_bm25 = bm25_scores[union].astype(np.float32)
            for alpha in parse_float_csv(args.bm25_alphas):
                source = f'{route.name}_bm25_zblend_{alpha_suffix(alpha)}'
                scores = (1.0 - alpha) * zscore(union_tail) + alpha * zscore(
                    union_bm25,
                )
                add_ranking(
                    source=source,
                    query_id=query_id,
                    doc_ids=doc_ids,
                    candidates=union,
                    scores=scores,
                    dense_top=dense_top,
                    rankings=rankings,
                    touched=touched,
                    overlaps=overlaps,
                    top_k=args.top_k,
                )
    return {
        source: add_source_stats(
            source=source,
            rankings=rankings[source],
            touched=touched[source],
            overlaps=overlaps[source],
            doc_count=doc_count,
            qrels=qrels,
        )
        for source in rankings
    }


def add_ranking(
    *,
    source: str,
    query_id: str,
    doc_ids: Sequence[str],
    candidates: np.ndarray,
    scores: np.ndarray,
    dense_top: set[int],
    rankings: dict[str, dict[str, list[tuple[str, float]]]],
    touched: dict[str, list[int]],
    overlaps: dict[str, list[float]],
    top_k: int,
) -> None:
    rankings[source][query_id] = rows_from_scores(
        doc_ids=doc_ids,
        doc_indices=candidates,
        scores=scores,
        top_k=top_k,
    )
    touched[source].append(len(candidates))
    top = set(
        int(index)
        for index in candidates[
            np.argsort(-scores, kind='mergesort')[:100]
        ].tolist()
    )
    overlaps[source].append(len(dense_top & top) / float(max(len(dense_top), 1)))


def add_source_stats(
    *,
    source: str,
    rankings: dict[str, list[tuple[str, float]]],
    touched: list[int],
    overlaps: list[float],
    doc_count: int,
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    scored = score_source(rankings=rankings, qrels=qrels)
    mean_touched = float(sum(touched) / max(len(touched), 1))
    scored['fanout'] = {
        'mean_touched_docs': round(mean_touched, 5),
        'mean_touched_ratio': round(mean_touched / float(max(doc_count, 1)), 8),
    }
    scored['teacher_overlap'] = {
        'overlap_at_100': round(float(sum(overlaps) / max(len(overlaps), 1)), 5),
    }
    scored['source'] = source
    return scored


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
    log(f'{task}: build structural teacher')
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    groups = build_teacher_groups(
        targets=targets,
        train_queries=train_queries,
        args=args,
        seed=args.seed + len(task),
    )
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    routes = [
        make_route(
            name='m401_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
    ]
    training: dict[str, Any] = {}
    for variant in parse_csv(args.variants):
        log(f'{task}: train {variant}')
        model, training_payload = train_structural_encoder(
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            targets=targets,
            groups=groups,
            variant=variant,
            args=args,
        )
        training[variant] = training_payload
        log(f'{task}: project {variant}')
        learned_doc_rot, learned_doc_sketch = project_all(
            model,
            documents.matrix,
            batch_size=args.project_batch_size,
        )
        learned_query_rot, learned_query_sketch = project_all(
            model,
            queries.matrix,
            batch_size=args.project_batch_size,
        )
        routes.append(
            make_route(
                name=f'm401_{variant}_structural_tail',
                doc_rot=learned_doc_rot,
                query_rot=learned_query_rot,
                doc_sketch=learned_doc_sketch,
                query_sketch=learned_query_sketch,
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
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
        'training': training,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M401 Structural Dense-Tail Distillation',
        '',
        'M401 distills the M392 structural dense-tail route into a learned',
        'dense-embedding encoder. It trains against rotated coordinates,',
        'active signed-coordinate targets, tail-sketch targets, and M392',
        'teacher group scores. Qrels are used only for held-out evaluation.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Sketch dims: `{payload['config']['sketch_dims']}`",
        f"- Epochs: `{payload['config']['epochs']}`",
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
    lines.extend(['', '## Training', ''])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        for variant, training in unit['training'].items():
            lines.append(
                f"- `{variant}` device `{training['device']}`, groups "
                f"`{training['groups']}`, docs/group `{training['docs_per_group']}`",
            )
            lines.append(f"  - losses: `{training['losses']}`")
            lines.append(f"  - score: `{training['score_losses']}`")
            lines.append(f"  - listwise: `{training['listwise_losses']}`")
            lines.append(f"  - pairwise: `{training['pairwise_losses']}`")
            lines.append(f"  - structure: `{training['structure_losses']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_names = parse_csv(args.tasks)
    units = [run_task(args.shared_root / task, args=args) for task in task_names]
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
            'epochs': args.epochs,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': task_names,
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
