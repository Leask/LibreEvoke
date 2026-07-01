#!/usr/bin/env python3
"""M403 dense-faithful and BM25-aware query correction canary.

Branch A keeps document structural postings deterministic and learns only a
query-side correction from exact dense top-k score groups.

Branch B keeps the same query correction but adds a query-conditioned fusion
weight between structural scores and BM25 scores.  This branch is explicitly a
hybrid retrieval model, not proof of dense-faithful posting preservation.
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
    load_matrix_rows,
    load_qrels,
    score_source,
    summarize,
    top_indices,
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
from research_sae_m401_structural_dense_tail_distillation import (
    ScoreGroups,
    StructuralRoute,
    add_ranking,
    add_source_stats,
    build_targets,
    dense_listwise_loss,
    dense_pairwise_loss,
    evaluate_routes,
    make_route,
    sample_random_negatives,
    route_scores,
    weighted_standardized_loss,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m403-dense-vs-bm25-aware')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_BRANCHES = 'dense_query_mlp,hybrid_fusion_mlp'


@dataclass(frozen=True)
class RankGroups:
    query_indices: np.ndarray
    doc_indices: np.ndarray
    dense_targets: np.ndarray
    bm25_scores: np.ndarray
    weights: np.ndarray


class QueryCorrectionModel(nn.Module):
    def __init__(
        self,
        *,
        input_dims: int,
        sketch_dims: int,
        hidden_dims: int,
        residual_scale: float,
        branch: str,
        alpha_prior: float,
    ):
        super().__init__()
        self.branch = branch
        self.residual_scale = residual_scale
        self.coord_scale = nn.Parameter(torch.ones(input_dims))
        self.sketch_scale = nn.Parameter(torch.ones(sketch_dims))
        self.coord_residual = zero_mlp(input_dims, hidden_dims, input_dims)
        self.sketch_residual = zero_mlp(input_dims, hidden_dims, sketch_dims)
        if branch == 'hybrid_fusion_mlp':
            self.fusion = nn.Sequential(
                nn.Linear(input_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, 1),
            )
            alpha_prior = min(max(alpha_prior, 1.0e-4), 1.0 - 1.0e-4)
            bias = math.log(alpha_prior / (1.0 - alpha_prior))
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.constant_(self.fusion[-1].bias, bias)
        elif branch == 'dense_query_mlp':
            self.fusion = None
        else:
            raise ValueError(f'unknown branch: {branch}')

    def correct(
        self,
        query_dense: torch.Tensor,
        base_rot: torch.Tensor,
        base_sketch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        corrected_rot = (
            base_rot * self.coord_scale
            + self.residual_scale * self.coord_residual(query_dense)
        )
        corrected_sketch = (
            base_sketch * self.sketch_scale
            + self.residual_scale * self.sketch_residual(query_dense)
        )
        return corrected_rot, corrected_sketch

    def alpha(self, query_dense: torch.Tensor) -> torch.Tensor:
        if self.fusion is None:
            return torch.zeros((len(query_dense), 1), device=query_dense.device)
        return torch.sigmoid(self.fusion(query_dense))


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
        description='Run M403 dense-faithful and BM25-aware canaries.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--branches', default=DEFAULT_BRANCHES)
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
    parser.add_argument('--structural-pool-k', type=int, default=128)
    parser.add_argument('--bm25-pool-k', type=int, default=128)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.35)
    parser.add_argument('--listwise-weight', type=float, default=0.80)
    parser.add_argument('--pairwise-weight', type=float, default=0.35)
    parser.add_argument('--calibration-weight', type=float, default=0.02)
    parser.add_argument('--alpha-regularization', type=float, default=0.02)
    parser.add_argument('--alpha-prior', type=float, default=0.10)
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.08)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=6.0)
    parser.add_argument('--residual-scale', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=403)
    parser.add_argument('--report-name', default='m403_dense_vs_bm25_aware.md')
    parser.add_argument('--json-name', default='m403_dense_vs_bm25_aware.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m403] {message}', flush=True)


def build_rank_groups(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    train_queries: np.ndarray,
    targets: Any,
    bm25: Any,
    query_texts: Sequence[str],
    args: argparse.Namespace,
    seed: int,
) -> RankGroups:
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
    dense_rows = []
    bm25_rows = []
    weight_rows = []
    for query_index in query_list:
        query_index = int(query_index)
        dense_scores = (doc_matrix @ query_matrix[query_index]).astype(np.float32)
        structural_scores = (
            targets.doc_active @ targets.query_rot[query_index]
            + targets.doc_sketch @ targets.query_sketch[query_index]
        ).astype(np.float32)
        bm25_scores = bm25.score_query(query_texts[query_index]).astype(np.float32)
        dense_docs = top_indices(dense_scores, top_k=args.dense_pool_k)
        structural_docs = top_indices(
            structural_scores,
            top_k=args.structural_pool_k,
        )
        bm25_docs = top_indices(bm25_scores, top_k=args.bm25_pool_k)
        excluded = set(
            int(index)
            for index in np.concatenate([dense_docs, structural_docs, bm25_docs])
        )
        negatives = sample_random_negatives(
            doc_count=doc_count,
            excluded=excluded,
            count=args.random_negatives,
            rng=rng,
        )
        selected = np.asarray(
            dense_docs.tolist()
            + structural_docs.tolist()
            + bm25_docs.tolist()
            + negatives,
            dtype=np.int64,
        )
        query_rows.append(query_index)
        doc_rows.append(selected)
        dense_rows.append(dense_scores[selected])
        bm25_rows.append(bm25_scores[selected])
        weight_rows.append(make_rank_weights(args))
    if not doc_rows:
        raise ValueError('no M403 rank groups collected')
    return RankGroups(
        query_indices=np.asarray(query_rows, dtype=np.int64),
        doc_indices=np.asarray(doc_rows, dtype=np.int64),
        dense_targets=np.asarray(dense_rows, dtype=np.float32),
        bm25_scores=np.asarray(bm25_rows, dtype=np.float32),
        weights=np.asarray(weight_rows, dtype=np.float32),
    )


def make_rank_weights(args: argparse.Namespace) -> np.ndarray:
    sections = [
        (args.dense_pool_k, 1.0),
        (args.structural_pool_k, 0.50),
        (args.bm25_pool_k, 0.40),
        (args.random_negatives, 0.15),
    ]
    values = []
    for count, base in sections:
        for index in range(count):
            values.append(base + 2.0 / math.log2(float(index) + 2.0))
    return np.asarray(values, dtype=np.float32)


def train_model(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    targets: Any,
    groups: RankGroups,
    branch: str,
    args: argparse.Namespace,
) -> tuple[QueryCorrectionModel, dict[str, Any]]:
    torch.manual_seed(args.seed + sum(ord(ch) for ch in branch))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = QueryCorrectionModel(
        input_dims=query_matrix.shape[1],
        sketch_dims=args.sketch_dims,
        hidden_dims=args.hidden_dims,
        residual_scale=args.residual_scale,
        branch=branch,
        alpha_prior=args.alpha_prior,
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
        torch.tensor(groups.bm25_scores, dtype=torch.float32),
        torch.tensor(groups.weights, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    doc_active = torch.tensor(targets.doc_active, dtype=torch.float32, device=device)
    doc_sketch = torch.tensor(targets.doc_sketch, dtype=torch.float32, device=device)
    query_dense = torch.tensor(query_matrix, dtype=torch.float32, device=device)
    query_rot = torch.tensor(targets.query_rot, dtype=torch.float32, device=device)
    query_sketch = torch.tensor(
        targets.query_sketch,
        dtype=torch.float32,
        device=device,
    )
    traces: dict[str, list[float]] = {
        'alpha': [],
        'calibration': [],
        'listwise': [],
        'loss': [],
        'pairwise': [],
        'score': [],
    }
    model.train()
    for _epoch in range(args.epochs):
        epoch: dict[str, list[float]] = {key: [] for key in traces}
        for query_indices, doc_indices, dense_targets, bm25_scores, weights in loader:
            query_indices = query_indices.to(device)
            doc_indices = doc_indices.to(device)
            dense_targets = dense_targets.to(device)
            bm25_scores = bm25_scores.to(device)
            weights = weights.to(device)
            q_rot, q_sketch = model.correct(
                query_dense[query_indices],
                query_rot[query_indices],
                query_sketch[query_indices],
            )
            structural = (
                doc_active[doc_indices] * q_rot[:, None, :]
            ).sum(dim=-1) + (
                doc_sketch[doc_indices] * q_sketch[:, None, :]
            ).sum(dim=-1)
            alpha = model.alpha(query_dense[query_indices])
            if branch == 'hybrid_fusion_mlp':
                predicted = (
                    (1.0 - alpha) * torch_zscore(structural)
                    + alpha * torch_zscore(bm25_scores)
                )
            else:
                predicted = structural
            score_loss = weighted_standardized_loss(
                predicted,
                dense_targets,
                weights,
            )
            listwise_loss = dense_listwise_loss(predicted, dense_targets, args)
            pairwise_loss = dense_pairwise_loss(predicted, dense_targets, args)
            calibration_loss = calibration_regularization(model)
            alpha_loss = ((alpha - args.alpha_prior) ** 2).mean()
            loss = (
                args.score_weight * score_loss
                + args.listwise_weight * listwise_loss
                + args.pairwise_weight * pairwise_loss
                + args.calibration_weight * calibration_loss
                + args.alpha_regularization * alpha_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch['alpha'].append(float(alpha.detach().mean().cpu()))
            epoch['calibration'].append(float(calibration_loss.detach().cpu()))
            epoch['loss'].append(float(loss.detach().cpu()))
            epoch['score'].append(float(score_loss.detach().cpu()))
            epoch['listwise'].append(float(listwise_loss.detach().cpu()))
            epoch['pairwise'].append(float(pairwise_loss.detach().cpu()))
        for key, values in epoch.items():
            traces[key].append(round(float(np.mean(values)), 6))
    return model.cpu(), {
        'branch': branch,
        'device': str(device),
        'docs_per_group': int(groups.doc_indices.shape[1]),
        'groups': int(len(groups.query_indices)),
        **{f'{key}_trace': value for key, value in traces.items()},
    }


def torch_zscore(values: torch.Tensor) -> torch.Tensor:
    centered = values - values.mean(dim=1, keepdim=True)
    scale = torch.clamp(centered.std(dim=1, keepdim=True), min=1.0e-4)
    return centered / scale


def calibration_regularization(model: QueryCorrectionModel) -> torch.Tensor:
    terms = [
        ((model.coord_scale - 1.0) ** 2).mean(),
        ((model.sketch_scale - 1.0) ** 2).mean(),
    ]
    for module in [model.coord_residual, model.sketch_residual]:
        for parameter in module.parameters():
            terms.append((parameter ** 2).mean())
    if model.fusion is not None:
        for parameter in model.fusion.parameters():
            terms.append((parameter ** 2).mean() * 0.01)
    return sum(terms)


def project_queries(
    model: QueryCorrectionModel,
    query_matrix: np.ndarray,
    base_rot: np.ndarray,
    base_sketch: np.ndarray,
    *,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    rot_chunks = []
    sketch_chunks = []
    alpha_chunks = []
    with torch.no_grad():
        for start in range(0, len(query_matrix), batch_size):
            end = start + batch_size
            dense = torch.tensor(query_matrix[start:end], dtype=torch.float32)
            rot = torch.tensor(base_rot[start:end], dtype=torch.float32)
            sketch = torch.tensor(base_sketch[start:end], dtype=torch.float32)
            corrected_rot, corrected_sketch = model.correct(dense, rot, sketch)
            alpha = model.alpha(dense)
            rot_chunks.append(corrected_rot.cpu().numpy().astype(np.float32))
            sketch_chunks.append(corrected_sketch.cpu().numpy().astype(np.float32))
            alpha_chunks.append(alpha.cpu().numpy().reshape(-1).astype(np.float32))
    return (
        np.concatenate(rot_chunks, axis=0),
        np.concatenate(sketch_chunks, axis=0),
        np.concatenate(alpha_chunks, axis=0),
    )


def evaluate_hybrid(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    route: StructuralRoute,
    bm25: Any,
    alpha_by_query: np.ndarray,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    source: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_count = len(doc_ids)
    budget_docs = max(args.selection_min_k, int(math.ceil(doc_count * args.budget)))
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    rankings: dict[str, list[tuple[str, float]]] = {}
    touched = []
    overlaps = []
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = query_ids[query_index]
        if query_id not in qrels:
            continue
        dense_scores = doc_matrix @ query_matrix[query_index]
        dense_top = set(int(i) for i in top_indices(dense_scores, top_k=100))
        bm25_scores = bm25.score_query(query_texts[query_index])
        bm25_selected = top_indices(bm25_scores, top_k=bm25_budget_docs)
        candidates = route.heads.candidates(route.query_sparse[query_index])
        candidate_scores = (
            route.doc_sparse[candidates] @ route.query_sparse[query_index]
        )
        selected = select_budget_local(candidates, candidate_scores, budget_docs)
        union = np.asarray(
            sorted(set(selected.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        structural = route_scores(
            route,
            query_index=query_index,
            doc_indices=union,
        )
        alpha = float(alpha_by_query[query_index])
        scores = (1.0 - alpha) * zscore(structural) + alpha * zscore(
            bm25_scores[union].astype(np.float32),
        )
        add_ranking(
            source=source,
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=union,
            scores=scores,
            dense_top=dense_top,
            rankings={source: rankings},
            touched={source: touched},
            overlaps={source: overlaps},
            top_k=args.top_k,
        )
    return add_source_stats(
        source=source,
        rankings=rankings,
        touched=touched,
        overlaps=overlaps,
        doc_count=doc_count,
        qrels=qrels,
    )


def select_budget_local(
    candidates: np.ndarray,
    scores: np.ndarray,
    budget: int,
) -> np.ndarray:
    if len(candidates) <= budget:
        return candidates
    order = np.argsort(-scores, kind='mergesort')[:budget]
    return candidates[order]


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
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    log(f'{task}: build rank groups')
    groups = build_rank_groups(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        targets=targets,
        bm25=bm25,
        query_texts=queries.texts,
        args=args,
        seed=args.seed + len(task),
    )
    routes = [
        make_route(
            name='m403_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
    ]
    training: dict[str, Any] = {}
    branch_routes = []
    branch_alpha: dict[str, np.ndarray] = {}
    for branch in parse_csv(args.branches):
        log(f'{task}: train {branch}')
        model, training_payload = train_model(
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            targets=targets,
            groups=groups,
            branch=branch,
            args=args,
        )
        training[branch] = training_payload
        log(f'{task}: project {branch}')
        query_rot, query_sketch, alpha = project_queries(
            model,
            queries.matrix,
            targets.query_rot,
            targets.query_sketch,
            batch_size=args.project_batch_size,
        )
        route = make_route(
            name=f'm403_{branch}',
            doc_rot=targets.doc_rot,
            query_rot=query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=query_sketch,
            args=args,
        )
        branch_routes.append(route)
        branch_alpha[branch] = alpha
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
            routes=routes + branch_routes,
            bm25=bm25,
            args=args,
        ),
    )
    for route in branch_routes:
        branch = route.name.removeprefix('m403_')
        if branch != 'hybrid_fusion_mlp':
            continue
        sources[f'{route.name}_learned_bm25_fusion'] = evaluate_hybrid(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            route=route,
            bm25=bm25,
            alpha_by_query=branch_alpha[branch],
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            source=f'{route.name}_learned_bm25_fusion',
            args=args,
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
        '# M403 Dense-Faithful vs BM25-Aware',
        '',
        'M403 splits the post-M402 path into dense-faithful query correction',
        'and BM25-aware hybrid fusion.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Branches: `{', '.join(payload['config']['branches'])}`",
        f"- Epochs: `{payload['config']['epochs']}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Sketch dims: `{payload['config']['sketch_dims']}`",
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
        for branch, training in unit['training'].items():
            lines.append(
                f"- `{branch}` device `{training['device']}`, groups "
                f"`{training['groups']}`, docs/group `{training['docs_per_group']}`",
            )
            for key in ['loss', 'score', 'listwise', 'pairwise', 'alpha']:
                lines.append(f"  - {key}: `{training[f'{key}_trace']}`")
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
            'branches': parse_csv(args.branches),
            'budget': args.budget,
            'epochs': args.epochs,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': task_names,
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
