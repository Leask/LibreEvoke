#!/usr/bin/env python3
"""M506b candidate-support head training.

M506 showed that learned candidate support plus a fixed structural scorer is
the useful split.  M506b trains only the support head:

    PPLX dense -> learned posting support coordinates

The scorer remains the deterministic structural dense-tail scorer.  Training
uses dense teacher TopK membership and fanout/load regularization, not qrels,
BM25, or retrieval metrics.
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
    load_matrix_rows,
    load_qrels,
    top_indices,
    topk_sparse,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import (
    K_VALUES,
    average,
    build_structural_surface,
    dense_rankings,
    evaluate_dense_source,
    evaluate_posting_route,
    parse_csv,
    resolve_device,
    resolve_task_roots,
    safe_normalize,
    split_queries,
    teacher_surface,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m506b-candidate-support-head')
DEFAULT_TASKS = 'FiQA2018'


@dataclass(frozen=True)
class SupportGroups:
    doc_indices: np.ndarray
    labels: np.ndarray
    query_indices: np.ndarray
    targets: np.ndarray
    weights: np.ndarray


class SupportHead(nn.Module):
    def __init__(
        self,
        *,
        input_dims: int,
        hidden_dims: int,
        rotation: np.ndarray,
        variant: str,
    ) -> None:
        super().__init__()
        base_variant = variant.removeprefix('query_')
        if base_variant == 'rotation_linear':
            self.net = nn.Linear(input_dims, input_dims, bias=False)
            with torch.no_grad():
                self.net.weight.copy_(torch.tensor(rotation.T, dtype=torch.float32))
        elif base_variant == 'rotation_residual':
            self.net = nn.Linear(input_dims, input_dims, bias=False)
            with torch.no_grad():
                self.net.weight.zero_()
            self.register_buffer(
                'rotation',
                torch.tensor(rotation, dtype=torch.float32),
            )
        elif base_variant == 'mlp':
            self.net = nn.Sequential(
                nn.Linear(input_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, input_dims, bias=False),
            )
        else:
            raise ValueError(f'unknown support variant: {variant}')
        self.variant = variant

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.variant.removeprefix('query_') == 'rotation_residual':
            return values @ self.rotation + self.net(values)
        return self.net(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M506b candidate-support head training.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument(
        '--variants',
        default='rotation_linear,rotation_residual,query_rotation_linear',
    )
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--hidden-dims', type=int, default=1024)
    parser.add_argument('--sketch-dims', type=int, default=128)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--positive-k', type=int, default=100)
    parser.add_argument('--teacher-pool-k', type=int, default=512)
    parser.add_argument('--structural-negative-k', type=int, default=256)
    parser.add_argument('--random-negatives', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=256)
    parser.add_argument('--max-eval-queries', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--project-batch-size', type=int, default=4096)
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--support-temperature', type=float, default=0.08)
    parser.add_argument('--bce-weight', type=float, default=1.0)
    parser.add_argument('--listwise-weight', type=float, default=0.20)
    parser.add_argument('--score-weight', type=float, default=0.50)
    parser.add_argument('--anchor-weight', type=float, default=0.05)
    parser.add_argument('--balance-weight', type=float, default=0.01)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=5062)
    parser.add_argument('--json-name', default='m506b_candidate_support_head.json')
    parser.add_argument('--report-name', default='m506b_candidate_support_head.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m506b] {message}', flush=True)


def sample_without(
    *,
    count: int,
    excluded: set[int],
    limit: int,
    rng: np.random.Generator,
) -> list[int]:
    output: list[int] = []
    attempts = 0
    max_attempts = max(100, limit * 30)
    while len(output) < limit and attempts < max_attempts:
        value = int(rng.integers(0, count))
        attempts += 1
        if value in excluded:
            continue
        excluded.add(value)
        output.append(value)
    return output


def collect_support_groups(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    structural_doc_coord: np.ndarray,
    structural_query_coord: np.ndarray,
    train_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> SupportGroups:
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
    structural_sparse = topk_sparse(
        structural_doc_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    structural_queries = topk_sparse(
        structural_query_coord,
        active_dims=args.active_dims,
        normalize=True,
    )
    heads = build_coordinate_heads(structural_sparse, prefix=args.prefix)
    query_rows = []
    doc_rows = []
    label_rows = []
    target_rows = []
    weight_rows = []
    for query_index in query_list:
        query_index = int(query_index)
        dense_scores = doc_matrix @ query_matrix[query_index]
        teacher_docs = top_indices(dense_scores, top_k=args.teacher_pool_k)
        positives = teacher_docs[:args.positive_k]
        positive_set = set(int(index) for index in positives.tolist())
        structural_candidates = heads.candidates(structural_queries[query_index])
        structural_pool = [
            int(index)
            for index in structural_candidates.tolist()
            if int(index) not in positive_set
        ]
        if len(structural_pool) > args.structural_negative_k:
            structural_pool = sorted(
                structural_pool,
                key=lambda index: -float(dense_scores[index]),
            )[:args.structural_negative_k]
        excluded = set(int(index) for index in teacher_docs.tolist())
        excluded.update(structural_pool)
        random_pool = sample_without(
            count=len(doc_matrix),
            excluded=excluded,
            limit=args.random_negatives,
            rng=rng,
        )
        selected = positives.tolist() + structural_pool + random_pool
        labels = (
            [1.0] * len(positives)
            + [0.0] * len(structural_pool)
            + [0.0] * len(random_pool)
        )
        weights = (
            [3.0] * len(positives)
            + [1.0] * len(structural_pool)
            + [0.25] * len(random_pool)
        )
        query_rows.append(query_index)
        doc_rows.append(np.asarray(selected, dtype=np.int64))
        label_rows.append(np.asarray(labels, dtype=np.float32))
        target_rows.append(dense_scores[selected].astype(np.float32))
        weight_rows.append(np.asarray(weights, dtype=np.float32))
    return SupportGroups(
        doc_indices=np.asarray(doc_rows, dtype=np.int64),
        labels=np.asarray(label_rows, dtype=np.float32),
        query_indices=np.asarray(query_rows, dtype=np.int64),
        targets=np.asarray(target_rows, dtype=np.float32),
        weights=np.asarray(weight_rows, dtype=np.float32),
    )


def hard_topk_normalized(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        output = values
    else:
        indices = torch.topk(values.abs(), active_dims, dim=-1).indices
        mask = torch.zeros_like(values).scatter_(-1, indices, 1.0)
        output = values * mask
    return F.normalize(output, dim=-1)


def support_scores(
    *,
    query_coord: torch.Tensor,
    doc_coord: torch.Tensor,
    active_dims: int,
) -> torch.Tensor:
    query_sparse = hard_topk_normalized(query_coord, active_dims)
    doc_sparse = hard_topk_normalized(doc_coord, active_dims)
    return (query_sparse[:, None, :] * doc_sparse).sum(dim=-1)


def weighted_bce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)


def weighted_z_mse(
    predicted: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    pred_z = predicted - predicted.mean(dim=1, keepdim=True)
    pred_z = pred_z / pred_z.std(dim=1, keepdim=True).clamp_min(1.0e-4)
    target_z = target - target.mean(dim=1, keepdim=True)
    target_z = target_z / target_z.std(dim=1, keepdim=True).clamp_min(1.0e-4)
    loss = (pred_z - target_z).pow(2) * weights
    return loss.sum() / weights.sum().clamp_min(1.0)


def listwise_membership_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    target = labels / labels.sum(dim=1, keepdim=True).clamp_min(1.0)
    log_probs = torch.log_softmax(scores / temperature, dim=1)
    return -(target * log_probs).sum(dim=1).mean()


def balance_loss(values: torch.Tensor) -> torch.Tensor:
    load = torch.softmax(values.abs() / math.sqrt(values.shape[-1]), dim=-1)
    mean_load = load.mean(dim=0)
    target = 1.0 / float(values.shape[-1])
    return ((mean_load - target) ** 2).mean() * values.shape[-1]


def train_support_head(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    structural_doc_coord: np.ndarray,
    structural_query_coord: np.ndarray,
    groups: SupportGroups,
    rotation: np.ndarray,
    variant: str,
    args: argparse.Namespace,
) -> tuple[SupportHead, dict[str, Any]]:
    torch.manual_seed(args.seed + sum(ord(ch) for ch in variant))
    device = resolve_device(args.device)
    model = SupportHead(
        input_dims=doc_matrix.shape[1],
        hidden_dims=args.hidden_dims,
        rotation=rotation,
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
        torch.tensor(groups.labels, dtype=torch.float32),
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
    doc_anchor = torch.tensor(structural_doc_coord, dtype=torch.float32, device=device)
    query_anchor = torch.tensor(
        structural_query_coord,
        dtype=torch.float32,
        device=device,
    )
    traces: dict[str, list[float]] = {
        'anchor': [],
        'balance': [],
        'bce': [],
        'listwise': [],
        'loss': [],
        'score': [],
    }
    query_only = variant.startswith('query_')
    model.train()
    for _epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for query_indices, doc_indices, labels, targets, weights in loader:
            query_indices = query_indices.to(device)
            doc_indices = doc_indices.to(device)
            labels = labels.to(device)
            targets = targets.to(device)
            weights = weights.to(device)
            query_batch = query_tensor[query_indices]
            doc_batch = doc_tensor[doc_indices]
            query_coord = model(query_batch)
            if query_only:
                doc_coord = doc_anchor[doc_indices]
            else:
                flat_docs = doc_batch.reshape(-1, doc_batch.shape[-1])
                doc_coord = model(flat_docs).reshape(
                    doc_batch.shape[0],
                    doc_batch.shape[1],
                    -1,
                )
            scores = support_scores(
                query_coord=query_coord,
                doc_coord=doc_coord,
                active_dims=args.active_dims,
            )
            logits = scores / args.support_temperature
            bce = weighted_bce(logits, labels, weights)
            score = weighted_z_mse(scores, targets, weights)
            listwise = listwise_membership_loss(
                scores,
                labels,
                temperature=args.support_temperature,
            )
            anchor = F.mse_loss(
                F.normalize(query_coord, dim=-1),
                F.normalize(query_anchor[query_indices], dim=-1),
            )
            if not query_only:
                anchor = anchor + F.mse_loss(
                    F.normalize(doc_coord, dim=-1),
                    F.normalize(doc_anchor[doc_indices], dim=-1),
                )
            balance = balance_loss(torch.cat([
                query_coord,
                doc_coord.reshape(-1, doc_coord.shape[-1]),
            ]))
            loss = (
                args.bce_weight * bce
                + args.listwise_weight * listwise
                + args.score_weight * score
                + args.anchor_weight * anchor
                + args.balance_weight * balance
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_values['anchor'].append(float(anchor.detach().cpu()))
            epoch_values['balance'].append(float(balance.detach().cpu()))
            epoch_values['bce'].append(float(bce.detach().cpu()))
            epoch_values['listwise'].append(float(listwise.detach().cpu()))
            epoch_values['loss'].append(float(loss.detach().cpu()))
            epoch_values['score'].append(float(score.detach().cpu()))
        for key, values in epoch_values.items():
            traces[key].append(round(float(np.mean(values)), 6))
    return model.cpu(), {
        'device': str(device),
        'docs_per_group': int(groups.doc_indices.shape[1]),
        'groups': int(len(groups.query_indices)),
        'variant': variant,
        **{f'{key}_trace': values for key, values in traces.items()},
    }


def project_support(
    model: SupportHead,
    matrix: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            batch = torch.tensor(matrix[start:start + batch_size])
            coord = model(batch.to(dtype=torch.float32))
            chunks.append(coord.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get('metrics', {}).get(name, 0.0))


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
        rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name) + 1)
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
    structural = build_structural_surface(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        task=task_name,
        args=args,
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
        'm506b_structural_compiler': evaluate_posting_route(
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
    training = {}
    groups = collect_support_groups(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        structural_doc_coord=structural.doc_coord,
        structural_query_coord=structural.query_coord,
        train_queries=train_queries,
        args=args,
        seed=args.seed + len(task_name),
    )
    for variant in parse_csv(args.variants):
        log(f'{task_name}: train support {variant}')
        model, training_row = train_support_head(
            doc_matrix=teacher_docs,
            query_matrix=teacher_queries,
            structural_doc_coord=structural.doc_coord,
            structural_query_coord=structural.query_coord,
            groups=groups,
            rotation=structural.rotation,
            variant=variant,
            args=args,
        )
        training[variant] = training_row
        log(f'{task_name}: project support {variant}')
        doc_support = project_support(
            model,
            teacher_docs,
            batch_size=args.project_batch_size,
        )
        query_support = project_support(
            model,
            teacher_queries,
            batch_size=args.project_batch_size,
        )
        candidate_docs = (
            structural.doc_coord
            if variant.startswith('query_')
            else doc_support
        )
        sources[f'm506b_{variant}_support_structural_score'] = (
            evaluate_posting_route(
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_active=structural.doc_active,
                doc_coord=structural.doc_coord,
                doc_sketch=structural.doc_sketch,
                query_coord=structural.query_coord,
                query_sketch=structural.query_sketch,
                candidate_doc_coord=candidate_docs,
                candidate_query_coord=query_support,
                qrels=qrels,
                eval_queries=eval_queries,
                teacher_rankings=teacher_rankings,
                materialized_rankings=materialized_rankings,
                args=args,
            )
        )
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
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
            unit_rows.append({
                'candidate_recall_at_100': row.get('candidate_recall_at_100', 0.0),
                'fanout': row.get('fanout', {}),
                'main_score': metric(row, 'ndcg_at_10'),
                'metrics': row.get('metrics', {}),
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
            'main_score': average([metric(row, 'ndcg_at_10') for row in rows]),
            'overlap_vs_teacher_at_100': average([
                float(row.get('overlap_vs_teacher_at_100', 0.0)) for row in rows
            ]),
            'tasks': len(rows),
            'touched_ratio': average([
                float(row.get('fanout', {}).get('mean_touched_ratio', 0.0))
                for row in rows
            ]),
        }
    return {'source_macro': source_macro, 'unit_rows': unit_rows}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M506b Candidate-Support Head',
        '',
        'M506b trains only candidate/support coordinates.  The scorer is the',
        'fixed structural dense-tail scorer.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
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
    lines.extend(['', '## Training', ''])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        for variant, row in sorted(unit['training'].items()):
            lines.append(
                f"- `{variant}` groups `{row['groups']}`, "
                f"docs/group `{row['docs_per_group']}`, device `{row['device']}`",
            )
            for key in ['loss', 'bce', 'score', 'listwise', 'anchor', 'balance']:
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
