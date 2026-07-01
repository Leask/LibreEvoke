#!/usr/bin/env python3
"""M402 direct dense-rank structural encoder canary.

M401 failed because a randomly initialized shared encoder tried to learn the
whole dense-tail geometry through a global reconstruction/listwise objective.
M402 changes the target: start from the deterministic M392 structural transform
and train a small residual calibration model directly against exact dense
top-k rank groups.

The training is qrels-free. Qrels are used only for held-out evaluation.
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
    score_source,
    summarize,
    top_indices,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    parse_csv,
    parse_float_csv,
    split_queries,
)
from research_sae_m401_structural_dense_tail_distillation import (
    ScoreGroups,
    StructuralRoute,
    add_source_stats,
    build_targets,
    dense_listwise_loss,
    dense_pairwise_loss,
    evaluate_routes,
    group_weights,
    make_route,
    sample_random_negatives,
    weighted_standardized_loss,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m402-direct-dense-rank-encoder')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_VARIANTS = 'calibrated_linear'


@dataclass(frozen=True)
class BaseMaps:
    doc_coord: np.ndarray
    query_coord: np.ndarray
    doc_sketch: np.ndarray
    query_sketch: np.ndarray


class CalibratedRankEncoder(nn.Module):
    def __init__(
        self,
        *,
        bases: BaseMaps,
        hidden_dims: int,
        residual_scale: float,
        variant: str,
    ):
        super().__init__()
        self.variant = variant
        self.residual_scale = residual_scale
        input_dims = bases.doc_coord.shape[0]
        sketch_dims = bases.doc_sketch.shape[1]
        self.doc_coord_base = frozen_linear(bases.doc_coord)
        self.query_coord_base = frozen_linear(bases.query_coord)
        self.doc_sketch_base = frozen_linear(bases.doc_sketch)
        self.query_sketch_base = frozen_linear(bases.query_sketch)
        self.doc_coord_scale = nn.Parameter(torch.ones(input_dims))
        self.query_coord_scale = nn.Parameter(torch.ones(input_dims))
        self.doc_sketch_scale = nn.Parameter(torch.ones(sketch_dims))
        self.query_sketch_scale = nn.Parameter(torch.ones(sketch_dims))
        if variant == 'calibrated_linear':
            self.doc_coord_residual = zero_linear(input_dims, input_dims)
            self.query_coord_residual = zero_linear(input_dims, input_dims)
            self.doc_sketch_residual = zero_linear(input_dims, sketch_dims)
            self.query_sketch_residual = zero_linear(input_dims, sketch_dims)
        elif variant == 'calibrated_mlp':
            self.doc_coord_residual = zero_mlp(input_dims, hidden_dims, input_dims)
            self.query_coord_residual = zero_mlp(input_dims, hidden_dims, input_dims)
            self.doc_sketch_residual = zero_mlp(input_dims, hidden_dims, sketch_dims)
            self.query_sketch_residual = zero_mlp(input_dims, hidden_dims, sketch_dims)
        else:
            raise ValueError(f'unknown variant: {variant}')

    def project_doc(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coord = (
            self.doc_coord_base(values) * self.doc_coord_scale
            + self.residual_scale * self.doc_coord_residual(values)
        )
        sketch = (
            self.doc_sketch_base(values) * self.doc_sketch_scale
            + self.residual_scale * self.doc_sketch_residual(values)
        )
        return coord, sketch

    def project_query(
        self,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coord = (
            self.query_coord_base(values) * self.query_coord_scale
            + self.residual_scale * self.query_coord_residual(values)
        )
        sketch = (
            self.query_sketch_base(values) * self.query_sketch_scale
            + self.residual_scale * self.query_sketch_residual(values)
        )
        return coord, sketch

    def score_groups(
        self,
        queries: torch.Tensor,
        docs: torch.Tensor,
        *,
        active_dims: int,
    ) -> torch.Tensor:
        query_rot, query_sketch = self.project_query(queries)
        doc_shape = docs.shape
        flat_docs = docs.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
        doc_rot, doc_sketch = self.project_doc(flat_docs)
        doc_rot = doc_rot.reshape(doc_shape[0], doc_shape[1], doc_rot.shape[-1])
        doc_sketch = doc_sketch.reshape(
            doc_shape[0],
            doc_shape[1],
            doc_sketch.shape[-1],
        )
        active = hard_topk_values(doc_rot, active_dims)
        active_scores = (active * query_rot[:, None, :]).sum(dim=-1)
        sketch_scores = (doc_sketch * query_sketch[:, None, :]).sum(dim=-1)
        return active_scores + sketch_scores


def frozen_linear(weight: np.ndarray) -> nn.Linear:
    layer = nn.Linear(weight.shape[0], weight.shape[1], bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(weight.T, dtype=torch.float32))
    layer.weight.requires_grad_(False)
    return layer


def zero_linear(input_dims: int, output_dims: int) -> nn.Linear:
    layer = nn.Linear(input_dims, output_dims, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


def zero_mlp(input_dims: int, hidden_dims: int, output_dims: int) -> nn.Sequential:
    model = nn.Sequential(
        nn.Linear(input_dims, hidden_dims),
        nn.GELU(),
        nn.LayerNorm(hidden_dims),
        nn.Linear(hidden_dims, output_dims, bias=False),
    )
    nn.init.zeros_(model[-1].weight)
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M402 direct dense-rank structural encoder.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--variants', default=DEFAULT_VARIANTS)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--hidden-dims', type=int, default=512)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10,0.18')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--dense-pool-k', type=int, default=128)
    parser.add_argument('--dense-top-k', type=int, default=64)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.45)
    parser.add_argument('--listwise-weight', type=float, default=0.80)
    parser.add_argument('--pairwise-weight', type=float, default=0.35)
    parser.add_argument('--calibration-weight', type=float, default=0.02)
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.08)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=6.0)
    parser.add_argument('--residual-scale', type=float, default=0.05)
    parser.add_argument('--ridge', type=float, default=1.0e-3)
    parser.add_argument('--seed', type=int, default=402)
    parser.add_argument('--report-name', default='m402_direct_dense_rank.md')
    parser.add_argument('--json-name', default='m402_direct_dense_rank.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m402] {message}', flush=True)


def hard_topk_values(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return values
    top = torch.topk(values.abs(), active_dims, dim=-1).indices
    mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
    return values * mask


def fit_base_maps(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    targets: Any,
    train_queries: np.ndarray,
    ridge: float,
) -> BaseMaps:
    return BaseMaps(
        doc_coord=targets.rotation.astype(np.float32),
        query_coord=targets.rotation.astype(np.float32),
        doc_sketch=ridge_fit(doc_matrix, targets.doc_sketch, ridge=ridge),
        query_sketch=ridge_fit(
            query_matrix[train_queries],
            targets.query_sketch[train_queries],
            ridge=ridge,
        ),
    )


def ridge_fit(inputs: np.ndarray, targets: np.ndarray, *, ridge: float) -> np.ndarray:
    x = inputs.astype(np.float64, copy=False)
    y = targets.astype(np.float64, copy=False)
    gram = x.T @ x
    gram.flat[::gram.shape[0] + 1] += ridge
    rhs = x.T @ y
    return np.linalg.solve(gram, rhs).astype(np.float32)


def build_dense_rank_groups(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    train_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> ScoreGroups:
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
    pool_k = max(args.dense_pool_k, args.dense_top_k)
    query_rows = []
    doc_rows = []
    target_rows = []
    weight_rows = []
    all_docs = np.arange(doc_count, dtype=np.int64)
    for query_index in query_list:
        query_index = int(query_index)
        dense_scores = (doc_matrix @ query_matrix[query_index]).astype(np.float32)
        dense_docs = top_indices(dense_scores, top_k=pool_k)
        dense_set = {int(index) for index in dense_docs.tolist()}
        negatives = sample_random_negatives(
            doc_count=doc_count,
            excluded=dense_set,
            count=args.random_negatives,
            rng=rng,
        )
        selected = np.asarray(dense_docs.tolist() + negatives, dtype=np.int64)
        query_rows.append(query_index)
        doc_rows.append(selected)
        target_rows.append(dense_scores[selected])
        weight_rows.append(group_weights(len(dense_docs), len(negatives)))
    if not doc_rows:
        raise ValueError('no dense rank groups collected')
    del all_docs
    return ScoreGroups(
        query_indices=np.asarray(query_rows, dtype=np.int64),
        doc_indices=np.asarray(doc_rows, dtype=np.int64),
        targets=np.asarray(target_rows, dtype=np.float32),
        weights=np.asarray(weight_rows, dtype=np.float32),
    )


def train_rank_encoder(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    bases: BaseMaps,
    groups: ScoreGroups,
    variant: str,
    args: argparse.Namespace,
) -> tuple[CalibratedRankEncoder, dict[str, Any]]:
    torch.manual_seed(args.seed + sum(ord(ch) for ch in variant))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CalibratedRankEncoder(
        bases=bases,
        hidden_dims=args.hidden_dims,
        residual_scale=args.residual_scale,
        variant=variant,
    ).to(device)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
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
    traces: dict[str, list[float]] = {
        'calibration': [],
        'listwise': [],
        'loss': [],
        'pairwise': [],
        'score': [],
    }
    model.train()
    for _epoch in range(args.epochs):
        epoch: dict[str, list[float]] = {key: [] for key in traces}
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
            calibration_loss = calibration_regularization(model)
            loss = (
                args.score_weight * score_loss
                + args.listwise_weight * listwise_loss
                + args.pairwise_weight * pairwise_loss
                + args.calibration_weight * calibration_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch['loss'].append(float(loss.detach().cpu()))
            epoch['score'].append(float(score_loss.detach().cpu()))
            epoch['listwise'].append(float(listwise_loss.detach().cpu()))
            epoch['pairwise'].append(float(pairwise_loss.detach().cpu()))
            epoch['calibration'].append(float(calibration_loss.detach().cpu()))
        for key, values in epoch.items():
            traces[key].append(round(float(np.mean(values)), 6))
    return model.cpu(), {
        'device': str(device),
        'docs_per_group': int(groups.doc_indices.shape[1]),
        'groups': int(len(groups.query_indices)),
        'variant': variant,
        **{f'{key}_losses': value for key, value in traces.items()},
    }


def calibration_regularization(model: CalibratedRankEncoder) -> torch.Tensor:
    scale_terms = [
        model.doc_coord_scale,
        model.query_coord_scale,
        model.doc_sketch_scale,
        model.query_sketch_scale,
    ]
    scale_loss = sum(((term - 1.0) ** 2).mean() for term in scale_terms)
    residual_loss = torch.zeros((), device=scale_terms[0].device)
    for module in [
        model.doc_coord_residual,
        model.query_coord_residual,
        model.doc_sketch_residual,
        model.query_sketch_residual,
    ]:
        for parameter in module.parameters():
            residual_loss = residual_loss + (parameter ** 2).mean()
    return scale_loss + residual_loss


def project_all(
    model: CalibratedRankEncoder,
    matrix: np.ndarray,
    *,
    batch_size: int,
    side: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    rot_chunks = []
    sketch_chunks = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            batch = torch.tensor(matrix[start:start + batch_size], dtype=torch.float32)
            if side == 'doc':
                rot, sketch = model.project_doc(batch)
            elif side == 'query':
                rot, sketch = model.project_query(batch)
            else:
                raise ValueError(f'unknown side: {side}')
            rot_chunks.append(rot.cpu().numpy().astype(np.float32))
            sketch_chunks.append(sketch.cpu().numpy().astype(np.float32))
    return np.concatenate(rot_chunks, axis=0), np.concatenate(sketch_chunks, axis=0)


def evaluate_dense_rank_oracle(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    top_k: int,
    dense_pool_k: int,
) -> dict[str, Any]:
    rankings = {}
    touched = []
    overlaps = []
    doc_count = len(doc_ids)
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = query_ids[query_index]
        if query_id not in qrels:
            continue
        dense_scores = doc_matrix @ query_matrix[query_index]
        dense_top = top_indices(dense_scores, top_k=100)
        selected = top_indices(dense_scores, top_k=max(dense_pool_k, top_k))
        rankings[query_id] = [
            (doc_ids[int(index)], float(dense_scores[int(index)]))
            for index in selected[:top_k].tolist()
        ]
        touched.append(int(len(selected)))
        overlaps.append(1.0 if len(dense_top) else 0.0)
    return add_source_stats(
        source='exact_dense_topk_oracle',
        rankings=rankings,
        touched=touched,
        overlaps=overlaps,
        doc_count=doc_count,
        qrels=qrels,
    )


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
    log(f'{task}: build deterministic structural target')
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    log(f'{task}: fit initialized base maps')
    bases = fit_base_maps(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        targets=targets,
        train_queries=train_queries,
        ridge=args.ridge,
    )
    log(f'{task}: build dense rank groups')
    groups = build_dense_rank_groups(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        seed=args.seed + len(task),
    )
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    routes: list[StructuralRoute] = [
        make_route(
            name='m402_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
    ]
    init_model = CalibratedRankEncoder(
        bases=bases,
        hidden_dims=args.hidden_dims,
        residual_scale=args.residual_scale,
        variant='calibrated_linear',
    )
    init_doc_rot, init_doc_sketch = project_all(
        init_model,
        documents.matrix,
        batch_size=args.project_batch_size,
        side='doc',
    )
    init_query_rot, init_query_sketch = project_all(
        init_model,
        queries.matrix,
        batch_size=args.project_batch_size,
        side='query',
    )
    routes.append(
        make_route(
            name='m402_initialized_structural_tail',
            doc_rot=init_doc_rot,
            query_rot=init_query_rot,
            doc_sketch=init_doc_sketch,
            query_sketch=init_query_sketch,
            args=args,
        ),
    )
    training: dict[str, Any] = {}
    for variant in parse_csv(args.variants):
        log(f'{task}: train {variant}')
        model, training_payload = train_rank_encoder(
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            bases=bases,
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
            side='doc',
        )
        learned_query_rot, learned_query_sketch = project_all(
            model,
            queries.matrix,
            batch_size=args.project_batch_size,
            side='query',
        )
        routes.append(
            make_route(
                name=f'm402_{variant}_direct_dense_rank',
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
        'exact_dense_topk_oracle': evaluate_dense_rank_oracle(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
            dense_pool_k=args.dense_pool_k,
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
        '# M402 Direct Dense-Rank Encoder',
        '',
        'M402 trains a calibrated structural encoder directly against exact',
        'dense top-k rank groups.  It starts from deterministic M392-style',
        'coordinate/sketch maps and learns residual calibration.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Sketch dims: `{payload['config']['sketch_dims']}`",
        f"- Epochs: `{payload['config']['epochs']}`",
        f"- Dense pool k: `{payload['config']['dense_pool_k']}`",
        f"- Residual scale: `{payload['config']['residual_scale']}`",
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
            for key in ['loss', 'score', 'listwise', 'pairwise', 'calibration']:
                lines.append(f"  - {key}: `{training[f'{key}_losses']}`")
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
            'dense_pool_k': args.dense_pool_k,
            'epochs': args.epochs,
            'residual_scale': args.residual_scale,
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
