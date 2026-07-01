#!/usr/bin/env python3
"""M417 posting-aware dense distillation.

M417 keeps the M415/M416 Stage-1 rule: no qrels, no BM25, and no ranking
loss in training.  The difference is that raw-text student supervision now
includes the deterministic dense-derived posting shape:

    text -> student dense -> task rotation/projection -> coord/support/sketch

Qrels, structural retrieval, and BM25 remain evaluation-only.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import research_sae_m412_trainable_student_dense_distill as m412
from research_sae_m393_mteb_tail_bm25_eval import (
    build_bm25,
    load_matrix_rows,
    load_qrels,
    summarize,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    parse_csv,
    split_queries,
)
from research_sae_m401_structural_dense_tail_distillation import (
    build_targets,
    evaluate_routes,
    hard_topk_values,
    make_route,
)
from research_sae_m410_encoder_parity_posting import postprocess_encoded
from research_sae_m414_geometry_dense_distill import geometry_losses
from research_sae_m415_shared_geometry_dense_distill import (
    DEFAULT_SHARED_ROOT,
    DEFAULT_STUDENT_MODEL,
    SampleStats,
    resolve_m415_task_roots,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m417-posting-aware-dense-distill')
DEFAULT_TASKS = 'nfcorpus,scifact,fiqa,arguana'


@dataclass(frozen=True)
class TextPostingRow:
    text: str
    dense_target: np.ndarray
    coord_target: np.ndarray
    sketch_target: np.ndarray
    query: bool
    task_index: int


@dataclass(frozen=True)
class TaskProjection:
    name: str
    rotation: np.ndarray
    projection: np.ndarray


class TextPostingDataset(Dataset[TextPostingRow]):
    def __init__(self, rows: Sequence[TextPostingRow]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> TextPostingRow:
        return self.rows[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M417 posting-aware dense distillation.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--student-model', default=DEFAULT_STUDENT_MODEL)
    parser.add_argument('--student-query-prefix', default='')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-batch-size', type=int, default=24)
    parser.add_argument('--project-batch-size', type=int, default=128)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=8192)
    parser.add_argument('--max-query-rows-per-task', type=int, default=2048)
    parser.add_argument('--query-repeat', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--checkpoint-every-epochs', type=int, default=4)
    parser.add_argument('--head-hidden-dims', default='2048')
    parser.add_argument('--dropout', type=float, default=0.02)
    parser.add_argument('--learning-rate', type=float, default=8.0e-6)
    parser.add_argument('--head-learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--train-last-layers', type=int, default=4)
    parser.add_argument('--cosine-weight', type=float, default=1.0)
    parser.add_argument('--mse-weight', type=float, default=1.0)
    parser.add_argument('--relational-kl-weight', type=float, default=0.10)
    parser.add_argument('--relational-mse-weight', type=float, default=5.0)
    parser.add_argument('--topk-sim-weight', type=float, default=5.0)
    parser.add_argument('--relational-temperature', type=float, default=0.05)
    parser.add_argument('--relational-top-k', type=int, default=8)
    parser.add_argument('--posting-weight', type=float, default=0.35)
    parser.add_argument('--coord-weight', type=float, default=0.50)
    parser.add_argument('--active-bce-weight', type=float, default=0.30)
    parser.add_argument('--active-magnitude-weight', type=float, default=0.50)
    parser.add_argument('--inactive-weight', type=float, default=0.10)
    parser.add_argument('--sketch-weight', type=float, default=0.50)
    parser.add_argument('--active-temperature', type=float, default=0.03)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--eval-rows', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=417)
    parser.add_argument('--report-name', default='m417_posting_aware_dense.md')
    parser.add_argument('--json-name', default='m417_posting_aware_dense.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m417] {message}', flush=True)


def l2_normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms = np.maximum(norms, 1.0e-12)
    return (values / norms).astype(np.float32)


def sample_indices(
    count: int,
    *,
    limit: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if limit <= 0 or count <= limit:
        return np.arange(count, dtype=np.int64)
    return np.asarray(sorted(rng.choice(count, size=limit, replace=False)))


def build_rows_for_task(
    task_name: str,
    task_root: Path,
    task_index: int,
    *,
    args: argparse.Namespace,
) -> tuple[list[TextPostingRow], SampleStats, TaskProjection, int]:
    rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name))
    log(f'{task_name}: load matrices and build posting targets')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    train_queries, _eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task_name),
    )
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task_name,
    )
    doc_indices = sample_indices(
        len(documents.ids),
        limit=args.max_doc_rows_per_task,
        rng=rng,
    )
    query_indices = sample_indices(
        len(queries.ids),
        limit=args.max_query_rows_per_task,
        rng=rng,
    )
    rows: list[TextPostingRow] = []
    doc_dense = l2_normalize(documents.matrix[doc_indices])
    query_dense = l2_normalize(queries.matrix[query_indices])
    for offset, index in enumerate(doc_indices.tolist()):
        rows.append(
            TextPostingRow(
                text=documents.texts[int(index)],
                dense_target=doc_dense[offset].copy(),
                coord_target=targets.doc_rot[int(index)].copy(),
                sketch_target=targets.doc_sketch[int(index)].copy(),
                query=False,
                task_index=task_index,
            ),
        )
    query_rows: list[TextPostingRow] = []
    for offset, index in enumerate(query_indices.tolist()):
        query_rows.append(
            TextPostingRow(
                text=queries.texts[int(index)],
                dense_target=query_dense[offset].copy(),
                coord_target=targets.query_rot[int(index)].copy(),
                sketch_target=targets.query_sketch[int(index)].copy(),
                query=True,
                task_index=task_index,
            ),
        )
    for _ in range(max(1, args.query_repeat)):
        rows.extend(query_rows)
    return (
        rows,
        SampleStats(
            docs_seen=len(documents.ids),
            docs_used=len(doc_indices),
            queries_seen=len(queries.ids),
            queries_used=len(query_indices),
            task=task_name,
        ),
        TaskProjection(
            name=task_name,
            rotation=targets.rotation.astype(np.float32, copy=True),
            projection=targets.projection.astype(np.float32, copy=True),
        ),
        int(documents.matrix.shape[1]),
    )


def build_multitask_rows(
    task_roots: Sequence[tuple[str, Path]],
    *,
    args: argparse.Namespace,
) -> tuple[list[TextPostingRow], list[SampleStats], list[TaskProjection], int]:
    all_rows: list[TextPostingRow] = []
    stats: list[SampleStats] = []
    projections: list[TaskProjection] = []
    expected_dims = 0
    for task_index, (task_name, task_root) in enumerate(task_roots):
        rows, task_stats, projection, dims = build_rows_for_task(
            task_name,
            task_root,
            task_index,
            args=args,
        )
        if expected_dims == 0:
            expected_dims = dims
        elif expected_dims != dims:
            raise ValueError(f'{task_name}: expected dims {expected_dims}, got {dims}')
        all_rows.extend(rows)
        stats.append(task_stats)
        projections.append(projection)
    if not all_rows or expected_dims == 0:
        raise ValueError('no training rows collected')
    return all_rows, stats, projections, expected_dims


def collate_rows(
    rows: Sequence[TextPostingRow],
    *,
    tokenizer: Any,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, ...]:
    texts = [row.text[:args.max_chars] for row in rows]
    values = [
        f'{args.student_query_prefix}{text}'
        if row.query and args.student_query_prefix
        else text
        for row, text in zip(rows, texts, strict=True)
    ]
    encoded = tokenizer(
        values,
        max_length=args.max_seq_length,
        padding=True,
        truncation=True,
        return_tensors='pt',
    )
    dense_targets = torch.tensor(
        np.asarray([row.dense_target for row in rows], dtype=np.float32),
        dtype=torch.float32,
    )
    coord_targets = torch.tensor(
        np.asarray([row.coord_target for row in rows], dtype=np.float32),
        dtype=torch.float32,
    )
    sketch_targets = torch.tensor(
        np.asarray([row.sketch_target for row in rows], dtype=np.float32),
        dtype=torch.float32,
    )
    query_mask = torch.tensor([row.query for row in rows], dtype=torch.bool)
    task_indices = torch.tensor(
        [row.task_index for row in rows],
        dtype=torch.long,
    )
    return (
        encoded['input_ids'],
        encoded['attention_mask'],
        dense_targets,
        coord_targets,
        sketch_targets,
        query_mask,
        task_indices,
    )


def move_batch(
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    return tuple(value.to(device) for value in batch)


def active_mask(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return torch.ones_like(values)
    indices = torch.topk(values.abs(), active_dims, dim=-1).indices
    return torch.zeros_like(values).scatter_(-1, indices, 1.0)


def weighted_mean(values: list[torch.Tensor], counts: list[int]) -> torch.Tensor:
    total = float(sum(counts))
    if total <= 0.0:
        raise ValueError('empty weighted mean')
    return sum(value * (count / total) for value, count in zip(values, counts))


def posting_losses(
    *,
    predicted: torch.Tensor,
    dense_targets: torch.Tensor,
    coord_targets: torch.Tensor,
    sketch_targets: torch.Tensor,
    query_mask: torch.Tensor,
    task_indices: torch.Tensor,
    task_tensors: Sequence[dict[str, torch.Tensor]],
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    dense = geometry_losses(predicted=predicted, targets=dense_targets, args=args)
    coord_terms: list[torch.Tensor] = []
    active_bce_terms: list[torch.Tensor] = []
    active_mag_terms: list[torch.Tensor] = []
    inactive_terms: list[torch.Tensor] = []
    sketch_terms: list[torch.Tensor] = []
    counts: list[int] = []
    for task_index in torch.unique(task_indices).tolist():
        mask = task_indices == int(task_index)
        count = int(mask.sum().detach().cpu())
        if count <= 0:
            continue
        projection = task_tensors[int(task_index)]['projection']
        rotation = task_tensors[int(task_index)]['rotation']
        pred_coord = predicted[mask] @ rotation
        target_coord = coord_targets[mask]
        target_sketch = sketch_targets[mask]
        target_mask = active_mask(target_coord, args.active_dims)
        is_query = query_mask[mask]
        coord_terms.append(F.mse_loss(pred_coord, target_coord))
        logits = pred_coord.abs() / max(args.active_temperature, 1.0e-6)
        active_bce_terms.append(
            F.binary_cross_entropy_with_logits(logits, target_mask),
        )
        active_mag_terms.append(
            F.mse_loss(pred_coord * target_mask, target_coord * target_mask),
        )
        inactive_terms.append(torch.mean((pred_coord * (1.0 - target_mask)) ** 2))
        sketch_rows: list[torch.Tensor] = []
        sketch_targets_rows: list[torch.Tensor] = []
        if bool((~is_query).any()):
            doc_coord = pred_coord[~is_query]
            doc_mask = target_mask[~is_query]
            sketch_rows.append((doc_coord * (1.0 - doc_mask)) @ projection)
            sketch_targets_rows.append(target_sketch[~is_query])
        if bool(is_query.any()):
            sketch_rows.append(pred_coord[is_query] @ projection)
            sketch_targets_rows.append(target_sketch[is_query])
        sketch_terms.append(
            F.mse_loss(torch.cat(sketch_rows, dim=0), torch.cat(sketch_targets_rows, dim=0)),
        )
        counts.append(count)
    coord_loss = weighted_mean(coord_terms, counts)
    active_bce_loss = weighted_mean(active_bce_terms, counts)
    active_mag_loss = weighted_mean(active_mag_terms, counts)
    inactive_loss = weighted_mean(inactive_terms, counts)
    sketch_loss = weighted_mean(sketch_terms, counts)
    posting_loss = (
        args.coord_weight * coord_loss
        + args.active_bce_weight * active_bce_loss
        + args.active_magnitude_weight * active_mag_loss
        + args.inactive_weight * inactive_loss
        + args.sketch_weight * sketch_loss
    )
    return {
        'active_bce': active_bce_loss,
        'active_magnitude': active_mag_loss,
        'coord': coord_loss,
        'dense_cosine': dense['cosine'],
        'dense_geometry': dense['loss'],
        'dense_mse': dense['mse'],
        'inactive': inactive_loss,
        'loss': dense['loss'] + args.posting_weight * posting_loss,
        'posting': posting_loss,
        'relational_kl': dense['relational_kl'],
        'relational_mse': dense['relational_mse'],
        'sketch': sketch_loss,
        'topk_sim': dense['topk_sim'],
    }


def train_student(
    rows: Sequence[TextPostingRow],
    projections: Sequence[TaskProjection],
    *,
    args: argparse.Namespace,
    output_dims: int,
) -> tuple[m412.TrainableDenseStudent, Any, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(args.seed)
    device = m412.resolve_torch_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model)
    base_model = AutoModel.from_pretrained(args.student_model)
    m412.configure_trainable_layers(base_model, args.train_last_layers)
    model = m412.TrainableDenseStudent(
        base_model=base_model,
        dropout=args.dropout,
        head_hidden_dims=m412.parse_int_csv(args.head_hidden_dims),
        output_dims=output_dims,
    ).to(device)
    task_tensors = [
        {
            'projection': torch.tensor(item.projection, dtype=torch.float32, device=device),
            'rotation': torch.tensor(item.rotation, dtype=torch.float32, device=device),
        }
        for item in projections
    ]
    loader = DataLoader(
        TextPostingDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_rows(batch, tokenizer=tokenizer, args=args),
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(
        m412.build_optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )
    trace_keys = [
        'active_bce',
        'active_magnitude',
        'coord',
        'dense_cosine',
        'dense_geometry',
        'dense_mse',
        'inactive',
        'loss',
        'posting',
        'relational_kl',
        'relational_mse',
        'sketch',
        'topk_sim',
    ]
    traces: dict[str, list[float]] = {key: [] for key in trace_keys}
    model.train()
    for epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in trace_keys}
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            (
                input_ids,
                attention_mask,
                dense_targets,
                coord_targets,
                sketch_targets,
                query_mask,
                task_indices,
            ) = batch
            predicted = model(input_ids=input_ids, attention_mask=attention_mask)
            losses = posting_losses(
                predicted=predicted,
                dense_targets=dense_targets,
                coord_targets=coord_targets,
                sketch_targets=sketch_targets,
                query_mask=query_mask,
                task_indices=task_indices,
                task_tensors=task_tensors,
                args=args,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key in trace_keys:
                epoch_values[key].append(float(losses[key].detach().cpu()))
        for key, values_for_key in epoch_values.items():
            traces[key].append(round(float(np.mean(values_for_key)), 8))
        log(
            f'epoch {epoch + 1}/{args.epochs}: '
            f"loss={traces['loss'][-1]:.6f} "
            f"dense={traces['dense_geometry'][-1]:.6f} "
            f"posting={traces['posting'][-1]:.6f} "
            f"coord={traces['coord'][-1]:.6f} "
            f"active={traces['active_bce'][-1]:.6f} "
            f"sketch={traces['sketch'][-1]:.6f}",
        )
        if (
            args.checkpoint_every_epochs > 0
            and (epoch + 1) % args.checkpoint_every_epochs == 0
        ):
            m412.save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                args=args,
            )
    model.cpu()
    model.eval()
    return model, tokenizer, {
        'checkpoint_every_epochs': args.checkpoint_every_epochs,
        'device': str(device),
        'epochs': args.epochs,
        'head_hidden_dims': m412.parse_int_csv(args.head_hidden_dims),
        'loss_weights': {
            'active_bce': args.active_bce_weight,
            'active_magnitude': args.active_magnitude_weight,
            'coord': args.coord_weight,
            'dense_cosine': args.cosine_weight,
            'dense_mse': args.mse_weight,
            'inactive': args.inactive_weight,
            'posting': args.posting_weight,
            'relational_kl': args.relational_kl_weight,
            'relational_mse': args.relational_mse_weight,
            'sketch': args.sketch_weight,
            'topk_sim': args.topk_sim_weight,
        },
        'query_repeat': args.query_repeat,
        'relational_temperature': args.relational_temperature,
        'relational_top_k': args.relational_top_k,
        'rows': len(rows),
        'train_last_layers': args.train_last_layers,
        'trainable_parameters': m412.count_trainable_parameters(model),
        'variant': 'posting_aware_dense_distill',
        **{f'{key}_trace': values for key, values in traces.items()},
    }


def evaluate_task(
    task_root: Path,
    *,
    model: m412.TrainableDenseStudent,
    tokenizer: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'{task}: load evaluation rows')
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
        f'eval_queries={len(eval_qrels)}',
    )
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    log(f'{task}: project documents with posting-aware student')
    student_doc_dense = m412.project_texts(
        model=model,
        tokenizer=tokenizer,
        texts=documents.texts,
        query=False,
        args=args,
    )
    log(f'{task}: project queries with posting-aware student')
    student_query_dense = m412.project_texts(
        model=model,
        tokenizer=tokenizer,
        texts=queries.texts,
        query=True,
        args=args,
    )
    tensors = postprocess_encoded(
        doc_matrix=student_doc_dense,
        query_matrix=student_query_dense,
        targets=targets,
        args=args,
    )
    diagnostics = {
        'posting_aware_student_dense': {
            'representation': m412.representation_metrics(
                tensors=tensors,
                student_doc_dense=student_doc_dense,
                student_query_dense=student_query_dense,
                teacher_doc_dense=documents.matrix,
                teacher_query_dense=queries.matrix,
                targets=targets,
                args=args,
                seed=args.seed + len(task),
            ),
        },
    }
    log(f'{task}: build BM25 and evaluate routes')
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    routes = [
        make_route(
            name='m417_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
        make_route(
            name='m417_posting_aware_student_structural_tail',
            doc_rot=tensors.doc_coord,
            query_rot=tensors.query_coord,
            doc_sketch=tensors.doc_sketch,
            query_sketch=tensors.query_sketch,
            args=args,
        ),
    ]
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
        'exact_dense_student': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=student_doc_dense,
            query_matrix=student_query_dense,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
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
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    config = payload['config']
    lines = [
        '# M417 Posting-Aware Dense Distillation',
        '',
        'M417 trains one raw-text student encoder with dense-teacher geometry',
        'plus deterministic posting-shape supervision.  Qrels, BM25, and ranking',
        'losses are still evaluation-only.',
        '',
        '## Config',
        '',
        f"- Shared root: `{config['shared_root']}`",
        f"- Tasks: `{', '.join(config['tasks'])}`",
        f"- Student model: `{config['student_model']}`",
        f"- Rows: `{payload['training']['rows']}`",
        f"- Max docs/task: `{config['max_doc_rows_per_task']}`",
        f"- Max queries/task: `{config['max_query_rows_per_task']}`",
        f"- Query repeat: `{config['query_repeat']}`",
        f"- Epochs: `{config['epochs']}`",
        f"- Train last layers: `{config['train_last_layers']}`",
        f"- Loss weights: `{config['loss_weights']}`",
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
        '## Representation Diagnostics',
        '',
        '| Task | Doc Dense Cos | Query Dense Cos | Doc Active Jaccard | Query Active Jaccard |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']['posting_aware_student_dense']['representation']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_dense_cosine']):.5f} | "
            f"{float(row['query_dense_cosine']):.5f} | "
            f"{float(row['doc_active_jaccard']):.5f} | "
            f"{float(row['query_active_jaccard']):.5f} |",
        )
    training = payload['training']
    lines.extend([
        '',
        '## Training Diagnostics',
        '',
        f"- Final loss: `{training['loss_trace'][-1]:.6f}`",
        f"- Final dense geometry loss: `{training['dense_geometry_trace'][-1]:.6f}`",
        f"- Final posting loss: `{training['posting_trace'][-1]:.6f}`",
        f"- Final coord loss: `{training['coord_trace'][-1]:.6f}`",
        f"- Final active BCE: `{training['active_bce_trace'][-1]:.6f}`",
        f"- Final sketch loss: `{training['sketch_trace'][-1]:.6f}`",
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = resolve_m415_task_roots(
        parse_csv(args.tasks),
        shared_root=args.shared_root,
    )
    rows, sample_stats, projections, output_dims = build_multitask_rows(
        task_roots,
        args=args,
    )
    log(f'train posting-aware student rows={len(rows)} dims={output_dims}')
    model, tokenizer, training = train_student(
        rows,
        projections,
        args=args,
        output_dims=output_dims,
    )
    units = [
        evaluate_task(task_root, model=model, tokenizer=tokenizer, args=args)
        for _name, task_root in task_roots
    ]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get(
                        'teacher_overlap',
                        {},
                    )
                    break
    payload = {
        'config': {
            'checkpoint_every_epochs': args.checkpoint_every_epochs,
            'device': args.device,
            'epochs': args.epochs,
            'head_hidden_dims': args.head_hidden_dims,
            'loss_weights': training['loss_weights'],
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'max_query_rows_per_task': args.max_query_rows_per_task,
            'query_repeat': args.query_repeat,
            'shared_root': str(args.shared_root),
            'student_model': args.student_model,
            'student_query_prefix': args.student_query_prefix,
            'tasks': [name for name, _root in task_roots],
            'train_last_layers': args.train_last_layers,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sample_stats': [stat.__dict__ for stat in sample_stats],
        'summary': summary,
        'training': training,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
