#!/usr/bin/env python3
"""Train M653-E dense-boundary query compiler canary.

This is a first-stage dense-equivalence probe.  It trains only the query-side
generated-posting compiler, keeps document postings frozen, and uses dense
teacher boundary rows from M653-D.  It does not use BM25, qrels, rerankers,
learned gates, or dataset-specific thresholds for training.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    load_matrix_rows,
    load_qrels,
    score_ranking,
    write_json,
)
from research_sae_m526_corpus_posting_teacher_fit import (  # noqa: E402
    M549_TAIL_GAMMA,
)
from research_sae_m549u_official_root_compiler import (  # noqa: E402
    build_compiler,
    compiler_losses,
    project_matrix,
)


DEFAULT_SHARED_ROOT = Path(
    'data/ii42-m599-m551-beir15-shared15-root-v1/_shared/tasks',
)
DEFAULT_ROWS = Path(
    'runs/m653_dense_boundary_training_rows_canary_v1/'
    'm653_dense_boundary_training_rows.jsonl',
)
DEFAULT_P1_ATOM_ROOT = Path(
    'runs/m608_p1p3_signed_dot_query_atoms_shared15_v1',
)
DEFAULT_DENSE_TEACHER_ROOT = Path('runs/m653_dense_teacher_top256_canary_v1')
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m653_dense_boundary_compiler_canary_v1',
)
DEFAULT_RUN_NAME = 'm653_dense_boundary_compiler_id432_seed6532'
K_VALUES = (10, 20, 100, 1000)


@dataclass(frozen=True)
class TaskData:
    dataset: str
    doc_ids: list[str]
    doc_index: dict[str, int]
    doc_p1: np.ndarray
    doc_root: np.ndarray
    qrels: dict[str, dict[str, float]]
    query_ids: list[str]
    query_index: dict[str, int]
    query_p1: np.ndarray
    query_root: np.ndarray


@dataclass(frozen=True)
class BoundaryBatch:
    dense_margin: np.ndarray
    negative_doc: np.ndarray
    positive_doc: np.ndarray
    query: np.ndarray
    split: str


@dataclass(frozen=True)
class TailListwiseExample:
    dataset: str
    dense_scores: np.ndarray
    doc_indices: np.ndarray
    query_index: int
    split: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M653-E dense-boundary query compiler canary.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--rows-jsonl', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--dense-teacher-root', type=Path,
                        default=DEFAULT_DENSE_TEACHER_ROOT)
    parser.add_argument('--p1-atom-root', type=Path, default=DEFAULT_P1_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--compiler-mode', default='active_locked_bucket_delta')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--active-bucket-count', type=int, default=8)
    parser.add_argument('--active-lock-margin', type=float, default=1.0e-8)
    parser.add_argument('--bucket-scale-limit', type=float, default=0.10)
    parser.add_argument('--delta-hidden-dims', type=int, default=4)
    parser.add_argument('--delta-scale', type=float, default=0.016)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--init-gamma', type=float, default=M549_TAIL_GAMMA)
    parser.add_argument(
        '--learn-gamma',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--tail-identity-dims', type=int, default=432)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--max-train-steps', type=int, default=1200)
    parser.add_argument('--train-batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--faithfulness-weight', type=float, default=3.0)
    parser.add_argument('--pairwise-weight', type=float, default=1.0)
    parser.add_argument('--margin-fit-weight', type=float, default=0.25)
    parser.add_argument('--delta-l2-weight', type=float, default=1.0e-3)
    parser.add_argument('--pairwise-margin-scale', type=float, default=1.0)
    parser.add_argument('--tail-listwise-weight', type=float, default=0.0)
    parser.add_argument('--tail-listwise-temperature', type=float, default=0.02)
    parser.add_argument('--tail-listwise-top-k', type=int, default=256)
    parser.add_argument('--tail-listwise-candidate-k', type=int, default=256)
    parser.add_argument('--tail-listwise-query-batch-size', type=int, default=16)
    parser.add_argument('--support-cosine-weight', type=float, default=2.0)
    parser.add_argument('--support-mse-weight', type=float, default=0.5)
    parser.add_argument('--soft-support-kl-weight', type=float, default=0.5)
    parser.add_argument('--active-magnitude-weight', type=float, default=1.0)
    parser.add_argument('--active-margin-weight', type=float, default=0.0)
    parser.add_argument('--active-margin', type=float, default=0.0)
    parser.add_argument('--inactive-weight', type=float, default=0.01)
    parser.add_argument('--root-head-preservation-weight', type=float,
                        default=0.50)
    parser.add_argument('--root-head-preservation-top-k-values',
                        default='20,50,100')
    parser.add_argument('--dense-tail-false-head-weight', type=float,
                        default=0.10)
    parser.add_argument('--dense-tail-false-head-margin', type=float,
                        default=0.0)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--native-active-dims', type=int, default=512)
    parser.add_argument('--project-batch-size', type=int, default=512)
    parser.add_argument('--overlap-regression-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--cub-regression-tolerance', type=float, default=0.0)
    parser.add_argument('--recall-regression-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--support-cosine-floor', type=float, default=0.9990)
    parser.add_argument('--active-support-floor', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=6532)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m653e] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object')
            yield row


def compiler_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        active_bucket_count=args.active_bucket_count,
        active_dims=args.active_dims,
        active_lock_margin=args.active_lock_margin,
        bucket_scale_limit=args.bucket_scale_limit,
        compiler_mode=args.compiler_mode,
        delta_hidden_dims=args.delta_hidden_dims,
        delta_scale=args.delta_scale,
        dropout=args.dropout,
        init_gamma=args.init_gamma,
        learn_gamma=args.learn_gamma,
        tail_identity_dims=args.tail_identity_dims,
    )


def delta_l2(compiler: torch.nn.Module) -> torch.Tensor:
    values = [
        torch.mean(parameter ** 2)
        for name, parameter in compiler.named_parameters()
        if 'delta_' in name and parameter.requires_grad
    ]
    if not values:
        return next(compiler.parameters()).sum() * 0.0
    return torch.stack(values).mean()


def load_task(shared_root: Path, p1_atom_root: Path, dataset: str) -> TaskData:
    task_root = shared_root / dataset
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        doc_ids=set(documents.ids),
        query_ids=set(queries.ids),
    )
    doc_p1 = load_atom_matrix(
        p1_atom_root / dataset / 'documents.p1_atoms.jsonl',
        documents.ids,
    )
    query_p1 = load_atom_matrix(
        p1_atom_root / dataset / 'queries.p1_atoms.jsonl',
        queries.ids,
    )
    return TaskData(
        dataset=dataset,
        doc_ids=documents.ids,
        doc_index={doc_id: index for index, doc_id in enumerate(documents.ids)},
        doc_p1=doc_p1,
        doc_root=documents.matrix,
        qrels=qrels,
        query_ids=queries.ids,
        query_index={query_id: index for index, query_id in enumerate(queries.ids)},
        query_p1=query_p1,
        query_root=queries.matrix,
    )


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for row in iter_jsonl(path):
        if row.get('qrels_used') is not False:
            raise ValueError(f'{path}: row unexpectedly used qrels')
        if row.get('bm25_used') is not False:
            raise ValueError(f'{path}: row unexpectedly used BM25')
        rows.append(row)
    if not rows:
        raise ValueError(f'{path}: no boundary rows')
    return rows


def load_dense_teacher_rankings(
    root: Path,
) -> dict[str, dict[str, dict[str, Any]]]:
    rankings: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    if not root.exists():
        return {}
    for path in sorted(root.glob('*/dense_rankings.jsonl')):
        dataset = path.parent.name
        for row in iter_jsonl(path):
            query_id = str(row.get('query_id'))
            doc_ids = row.get('doc_ids')
            scores = row.get('scores')
            if not isinstance(doc_ids, list) or not isinstance(scores, list):
                continue
            if len(doc_ids) != len(scores):
                raise ValueError(f'{path}: doc_ids/scores length mismatch')
            rankings[dataset][query_id] = {
                'doc_ids': [str(doc_id) for doc_id in doc_ids],
                'scores': [float(score) for score in scores],
            }
    return dict(rankings)


def atom_vector(row: dict[str, Any]) -> np.ndarray:
    """Reconstruct signed-coordinate vector from P1 atom rows."""
    atom_ids = row.get('atom_ids')
    atom_weights = row.get('atom_weights') or row.get('atom_impacts')
    embedding = row.get('embedding')
    if not isinstance(embedding, list) or not embedding:
        raise ValueError('atom row missing embedding')
    if not isinstance(atom_ids, list) or not isinstance(atom_weights, list):
        raise ValueError('atom row missing atom arrays')
    vector = np.zeros((len(embedding),), dtype=np.float32)
    metadata = row.get('atom_metadata') or {}
    mode = metadata.get('emission_mode') if isinstance(metadata, dict) else None
    for atom_id, weight in zip(atom_ids, atom_weights, strict=True):
        atom_id = int(atom_id)
        dim = atom_id // 2
        if dim < 0 or dim >= vector.shape[0]:
            continue
        value = float(weight)
        if mode == 'signed_dot_query_dual':
            if atom_id % 2 == 0:
                vector[dim] = value
        else:
            sign = 1.0 if atom_id % 2 == 0 else -1.0
            vector[dim] = sign * abs(value)
    return vector


def load_atom_matrix(path: Path, ids: Sequence[str]) -> np.ndarray:
    by_id = {}
    for row in iter_jsonl(path):
        row_id = row.get('id') or row.get('record_id')
        if row_id is None:
            raise ValueError(f'{path}: atom row missing id')
        by_id[str(row_id)] = atom_vector(row)
    missing = [row_id for row_id in ids if row_id not in by_id]
    if missing:
        raise ValueError(f'{path}: missing {len(missing)} ids; first={missing[0]}')
    return np.asarray([by_id[row_id] for row_id in ids], dtype=np.float32)


def load_tasks_for_rows(
    *,
    p1_atom_root: Path,
    rows: Sequence[dict[str, Any]],
    shared_root: Path,
) -> dict[str, TaskData]:
    datasets = sorted({str(row['dataset']) for row in rows})
    return {
        dataset: load_task(shared_root, p1_atom_root, dataset)
        for dataset in datasets
    }


def build_batches(
    *,
    rows: Sequence[dict[str, Any]],
    tasks: dict[str, TaskData],
) -> dict[str, BoundaryBatch]:
    grouped: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: defaultdict(list),
    )
    skipped = 0
    for row in rows:
        dataset = str(row['dataset'])
        task = tasks[dataset]
        query_index = task.query_index.get(str(row['query_id']))
        positive_index = task.doc_index.get(str(row['positive_doc_id']))
        negative_index = task.doc_index.get(str(row['negative_doc_id']))
        if query_index is None or positive_index is None or negative_index is None:
            skipped += 1
            continue
        split = str(row['split'])
        grouped[split]['query'].append(query_index)
        grouped[split]['positive_doc'].append(positive_index)
        grouped[split]['negative_doc'].append(negative_index)
        grouped[split]['dense_margin'].append(float(row['target_dense_margin']))
        grouped[split]['dataset'].append(dataset)
    if skipped:
        log(f'skipped {skipped} boundary rows with missing ids')
    batches: dict[str, BoundaryBatch] = {}
    for split, values in grouped.items():
        batches[split] = BoundaryBatch(
            dense_margin=np.asarray(values['dense_margin'], dtype=np.float32),
            negative_doc=np.asarray(values['negative_doc'], dtype=np.int64),
            positive_doc=np.asarray(values['positive_doc'], dtype=np.int64),
            query=np.asarray(values['query'], dtype=np.int64),
            split=split,
        )
    return batches


def query_split_map(rows: Sequence[dict[str, Any]]) -> dict[tuple[str, str], str]:
    splits = {}
    for row in rows:
        splits[(str(row['dataset']), str(row['query_id']))] = str(row['split'])
    return splits


def build_tail_listwise_examples(
    *,
    args: argparse.Namespace,
    rows: Sequence[dict[str, Any]],
    tasks: dict[str, TaskData],
) -> dict[str, list[TailListwiseExample]]:
    if args.tail_listwise_weight <= 0.0:
        return {}
    dense_rankings = load_dense_teacher_rankings(args.dense_teacher_root)
    splits = query_split_map(rows)
    examples: dict[str, list[TailListwiseExample]] = defaultdict(list)
    for dataset, by_query in sorted(dense_rankings.items()):
        task = tasks.get(dataset)
        if task is None:
            continue
        for query_id, dense_row in sorted(by_query.items()):
            query_index = task.query_index.get(query_id)
            split = splits.get((dataset, query_id))
            if query_index is None or split is None:
                continue
            dense_doc_indices = [
                task.doc_index[doc_id]
                for doc_id in dense_row['doc_ids'][:args.tail_listwise_top_k]
                if doc_id in task.doc_index
            ]
            if not dense_doc_indices:
                continue
            p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
            p1_top = top_indices(
                p1_scores,
                top_k=args.tail_listwise_candidate_k,
            )
            union = list(dict.fromkeys(
                dense_doc_indices + [int(index) for index in p1_top.tolist()],
            ))
            dense_scores = task.doc_root[union] @ task.query_root[int(query_index)]
            examples[split].append(TailListwiseExample(
                dataset=dataset,
                dense_scores=np.asarray(dense_scores, dtype=np.float32),
                doc_indices=np.asarray(union, dtype=np.int64),
                query_index=int(query_index),
                split=split,
            ))
    return {split: list(items) for split, items in examples.items()}


def grouped_rows(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for row in rows:
        grouped[str(row['split'])][str(row['dataset'])].append(row)
    return {
        split: dict(by_dataset)
        for split, by_dataset in grouped.items()
    }


def top_indices(scores: np.ndarray, *, top_k: int) -> np.ndarray:
    limit = min(int(top_k), int(scores.shape[0]))
    if limit <= 0:
        return np.empty((0,), dtype=np.int64)
    if limit == scores.shape[0]:
        selected = np.arange(scores.shape[0], dtype=np.int64)
    else:
        selected = np.argpartition(-scores, limit - 1)[:limit]
    return selected[np.argsort(-scores[selected], kind='mergesort')].astype(
        np.int64,
        copy=False,
    )


def make_ranking(
    *,
    doc_ids: Sequence[str],
    order: np.ndarray,
    scores: np.ndarray,
) -> list[tuple[str, float]]:
    return [
        (doc_ids[int(index)], float(scores[int(index)]))
        for index in order.tolist()
    ]


def dense_overlap(order: np.ndarray, dense_order: np.ndarray, *, k: int) -> float:
    limit = min(k, len(order), len(dense_order))
    if limit <= 0:
        return 0.0
    return len(set(order[:limit].tolist()) & set(dense_order[:limit].tolist())) / limit


def row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    denom = np.maximum(left_norm * right_norm, 1.0e-12)
    return float(np.mean(np.sum(left * right, axis=1) / denom))


def active_support_recall(
    *,
    active_dims: int,
    predicted: np.ndarray,
    target: np.ndarray,
) -> float:
    limit = min(active_dims, predicted.shape[1], target.shape[1])
    if limit <= 0:
        return 0.0
    recalls = []
    for pred_row, target_row in zip(predicted, target, strict=True):
        pred = set(np.argpartition(np.abs(pred_row), -limit)[-limit:].tolist())
        tgt = set(np.argpartition(np.abs(target_row), -limit)[-limit:].tolist())
        recalls.append(len(pred & tgt) / limit)
    return float(np.mean(recalls)) if recalls else 0.0


def top_active_mask(matrix: np.ndarray, active_dims: int) -> np.ndarray:
    limit = min(active_dims, matrix.shape[1])
    if limit <= 0 or limit >= matrix.shape[1]:
        return matrix.astype(np.float32, copy=True)
    output = np.zeros_like(matrix, dtype=np.float32)
    indices = np.argpartition(np.abs(matrix), -limit, axis=1)[:, -limit:]
    rows = np.arange(matrix.shape[0])[:, None]
    output[rows, indices] = matrix[rows, indices]
    return output


def source_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted(rows[0])
    return {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in keys
    }


def evaluate_ranking_split(
    *,
    args: argparse.Namespace,
    compiler: torch.nn.Module,
    device: torch.device,
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    split: str,
    tasks: dict[str, TaskData],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task_rows = []
    query_rows = []
    for dataset, rows in sorted(rows_by_dataset.items()):
        task = tasks[dataset]
        query_ids = sorted({str(row['query_id']) for row in rows})
        query_indices = [
            task.query_index[query_id]
            for query_id in query_ids
            if query_id in task.query_index and query_id in task.qrels
        ]
        if not query_indices:
            continue
        generated_queries = project_matrix(
            compiler,
            task.query_root,
            batch_size=args.project_batch_size,
            device=device,
        )
        sources = ('dense_root', 'p1_native', 'm653_dense_boundary')
        source_scores: dict[str, list[dict[str, float]]] = {
            source: [] for source in sources
        }
        generated_subset = generated_queries[query_indices]
        target_subset = task.query_root[query_indices]
        support = {
            'active_support_recall': active_support_recall(
                active_dims=args.active_dims,
                predicted=generated_subset,
                target=target_subset,
            ),
            'support_cosine': row_cosine(generated_subset, target_subset),
        }
        for query_index in query_indices:
            query_id = task.query_ids[int(query_index)]
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            dense_scores = task.doc_root @ task.query_root[int(query_index)]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
            generated_query = top_active_mask(
                generated_queries[int(query_index):int(query_index) + 1],
                args.native_active_dims,
            )[0]
            candidate_scores = task.doc_p1 @ generated_query
            source_score_rows = {
                'dense_root': dense_scores,
                'p1_native': p1_scores,
                'm653_dense_boundary': candidate_scores,
            }
            for source, scores in source_score_rows.items():
                order = top_indices(scores, top_k=args.eval_top_k)
                metrics = score_ranking(
                    ranking=make_ranking(
                        doc_ids=task.doc_ids,
                        order=order,
                        scores=scores,
                    ),
                    qrels=qrels,
                    k_values=K_VALUES,
                )
                metrics['dense_overlap_at_10'] = (
                    1.0 if source == 'dense_root'
                    else dense_overlap(order, dense_order, k=10)
                )
                metrics['dense_overlap_at_50'] = (
                    1.0 if source == 'dense_root'
                    else dense_overlap(order, dense_order, k=50)
                )
                metrics['dense_overlap_at_100'] = (
                    1.0 if source == 'dense_root'
                    else dense_overlap(order, dense_order, k=100)
                )
                metrics['dense_overlap_at_256'] = (
                    1.0 if source == 'dense_root'
                    else dense_overlap(order, dense_order, k=256)
                )
                if source != 'dense_root':
                    metrics.update(support)
                source_scores[source].append(metrics)
                query_rows.append({
                    'candidate_upper_bound': metrics['recall_at_1000'],
                    'dataset': dataset,
                    'dense_overlap_at_10': metrics['dense_overlap_at_10'],
                    'dense_overlap_at_50': metrics['dense_overlap_at_50'],
                    'dense_overlap_at_100': metrics['dense_overlap_at_100'],
                    'dense_overlap_at_256': metrics['dense_overlap_at_256'],
                    'map_at_100': metrics['map_at_100'],
                    'mrr_at_20': metrics['mrr_at_20'],
                    'ndcg_at_10': metrics['ndcg_at_10'],
                    'query_id': query_id,
                    'recall_at_100': metrics['recall_at_100'],
                    'source': source,
                    'split': split,
                })
        task_rows.append({
            'dataset': dataset,
            'metrics': {
                source: source_metrics(values)
                for source, values in source_scores.items()
            },
            'query_count': len(query_indices),
            'split': split,
        })
    macro: dict[str, dict[str, float]] = {}
    if task_rows:
        sources = sorted(task_rows[0]['metrics'])
        for source in sources:
            keys = sorted(task_rows[0]['metrics'][source])
            macro[source] = {
                key: float(np.mean([
                    float(row['metrics'][source].get(key, 0.0))
                    for row in task_rows
                ]))
                for key in keys
            }
    return {'macro': macro, 'per_dataset': task_rows, 'split': split}, query_rows


def evaluate_boundary_rows(
    *,
    args: argparse.Namespace,
    compiler: torch.nn.Module,
    device: torch.device,
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    split: str,
    tasks: dict[str, TaskData],
) -> dict[str, Any]:
    dataset_rows = []
    for dataset, rows in sorted(rows_by_dataset.items()):
        task = tasks[dataset]
        compiler.eval()
        generated_queries = project_matrix(
            compiler,
            task.query_root,
            batch_size=512,
            device=device,
        )
        margins = []
        target_margins = []
        corrected = 0
        for row in rows:
            query_index = task.query_index.get(str(row['query_id']))
            positive = task.doc_index.get(str(row['positive_doc_id']))
            negative = task.doc_index.get(str(row['negative_doc_id']))
            if query_index is None or positive is None or negative is None:
                continue
            generated_query = top_active_mask(
                generated_queries[int(query_index):int(query_index) + 1],
                active_dims=args.native_active_dims,
            )[0]
            scores = task.doc_p1 @ generated_query
            margin = float(scores[int(positive)] - scores[int(negative)])
            target = float(row['target_dense_margin'])
            margins.append(margin)
            target_margins.append(target)
            if margin > 0.0:
                corrected += 1
        if not margins:
            continue
        margin_array = np.asarray(margins, dtype=np.float32)
        target_array = np.asarray(target_margins, dtype=np.float32)
        dataset_rows.append({
            'dataset': dataset,
            'mean_generated_margin': float(np.mean(margin_array)),
            'mean_margin_error': float(np.mean(np.abs(target_array - margin_array))),
            'mean_target_margin': float(np.mean(target_array)),
            'pair_count': int(len(margins)),
            'positive_margin_rate': float(corrected / len(margins)),
        })
    macro = {}
    if dataset_rows:
        keys = [
            'mean_generated_margin',
            'mean_margin_error',
            'mean_target_margin',
            'positive_margin_rate',
        ]
        macro = {
            key: float(np.mean([float(row[key]) for row in dataset_rows]))
            for key in keys
        }
        macro['pair_count'] = int(sum(int(row['pair_count']) for row in dataset_rows))
    return {'macro': macro, 'per_dataset': dataset_rows, 'split': split}


def dense_boundary_loss(
    *,
    generated_margin: torch.Tensor,
    margin_scale: float,
    target_margin: torch.Tensor,
) -> dict[str, torch.Tensor]:
    target = target_margin * float(margin_scale)
    pairwise = F.softplus(target + (-generated_margin)).mean()
    fit = F.smooth_l1_loss(generated_margin, target)
    return {'fit': fit, 'pairwise': pairwise}


def train_batch_loss(
    *,
    args: argparse.Namespace,
    batch: dict[str, torch.Tensor],
    compiler: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    predicted_query = compiler(batch['query_root'])
    score_query = predicted_query * batch['query_mask']
    score_pos = torch.sum(score_query * batch['positive_doc'], dim=1)
    score_neg = torch.sum(score_query * batch['negative_doc'], dim=1)
    generated_margin = score_pos - score_neg
    boundary = dense_boundary_loss(
        generated_margin=generated_margin,
        margin_scale=args.pairwise_margin_scale,
        target_margin=batch['dense_margin'],
    )
    faithfulness = compiler_losses(
        args=args,
        predicted=predicted_query,
        root=batch['query_root'],
        target=batch['query_target'],
    )
    regularizer = delta_l2(compiler)
    loss = (
        args.pairwise_weight * boundary['pairwise']
        + args.margin_fit_weight * boundary['fit']
        + args.faithfulness_weight * faithfulness['loss']
        + args.delta_l2_weight * regularizer
    )
    return {
        'boundary_fit': boundary['fit'],
        'boundary_pairwise': boundary['pairwise'],
        'faithfulness': faithfulness['loss'],
        'loss': loss,
        'regularizer': regularizer,
    }


def tail_listwise_loss(
    *,
    args: argparse.Namespace,
    compiler: torch.nn.Module,
    device: torch.device,
    examples: Sequence[TailListwiseExample],
    rng: np.random.Generator,
    tasks: dict[str, TaskData],
) -> torch.Tensor:
    if args.tail_listwise_weight <= 0.0 or not examples:
        return next(compiler.parameters()).sum() * 0.0
    sample_count = min(
        int(args.tail_listwise_query_batch_size),
        len(examples),
    )
    if sample_count <= 0:
        return next(compiler.parameters()).sum() * 0.0
    selected = rng.choice(
        len(examples),
        size=sample_count,
        replace=len(examples) < sample_count,
    )
    losses = []
    temperature = max(float(args.tail_listwise_temperature), 1.0e-6)
    for item in selected.tolist():
        example = examples[int(item)]
        task = tasks[example.dataset]
        query_root = torch.tensor(
            task.query_root[example.query_index:example.query_index + 1],
            dtype=torch.float32,
            device=device,
        )
        query_mask = torch.tensor(
            (task.query_p1[example.query_index:example.query_index + 1] != 0.0)
            .astype(np.float32),
            dtype=torch.float32,
            device=device,
        )
        doc_p1 = torch.tensor(
            task.doc_p1[example.doc_indices],
            dtype=torch.float32,
            device=device,
        )
        teacher = torch.tensor(
            example.dense_scores,
            dtype=torch.float32,
            device=device,
        )
        predicted = compiler(query_root) * query_mask
        student = doc_p1 @ predicted[0]
        teacher_logits = (teacher - teacher.mean()) / temperature
        student_logits = (student - student.mean()) / temperature
        losses.append(F.kl_div(
            F.log_softmax(student_logits, dim=0),
            F.softmax(teacher_logits, dim=0),
            reduction='sum',
        ))
    return torch.stack(losses).mean()


def tensor_batch(
    *,
    batch_indices: np.ndarray,
    boundary: BoundaryBatch,
    device: torch.device,
    tasks: dict[str, TaskData],
    train_rows: Sequence[dict[str, Any]],
) -> dict[str, torch.Tensor]:
    query_root = []
    query_target = []
    query_mask = []
    positive_doc = []
    negative_doc = []
    margins = []
    for row_index in batch_indices.tolist():
        row = train_rows[int(row_index)]
        task = tasks[str(row['dataset'])]
        query_index = task.query_index[str(row['query_id'])]
        positive = task.doc_index[str(row['positive_doc_id'])]
        negative = task.doc_index[str(row['negative_doc_id'])]
        query_root.append(task.query_root[query_index])
        query_target.append(task.query_root[query_index])
        query_mask.append((task.query_p1[query_index] != 0.0).astype(np.float32))
        positive_doc.append(task.doc_p1[positive])
        negative_doc.append(task.doc_p1[negative])
        margins.append(float(row['target_dense_margin']))
    return {
        'dense_margin': torch.tensor(margins, dtype=torch.float32, device=device),
        'negative_doc': torch.tensor(np.asarray(negative_doc), dtype=torch.float32,
                                     device=device),
        'positive_doc': torch.tensor(np.asarray(positive_doc), dtype=torch.float32,
                                     device=device),
        'query_mask': torch.tensor(np.asarray(query_mask), dtype=torch.float32,
                                   device=device),
        'query_root': torch.tensor(np.asarray(query_root), dtype=torch.float32,
                                   device=device),
        'query_target': torch.tensor(np.asarray(query_target), dtype=torch.float32,
                                     device=device),
    }


def split_rows(rows: Sequence[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    return [row for row in rows if str(row['split']) == split]


def metric_deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(set(baseline) | set(candidate))
    }


def gate_decision(
    *,
    args: argparse.Namespace,
    baseline: dict[str, float],
    boundary: dict[str, float],
    candidate: dict[str, float],
    selected_epoch: int,
    selected_step: int,
) -> dict[str, Any]:
    deltas = metric_deltas(baseline, candidate)
    checks = {
        'active_support_floor': (
            candidate.get('active_support_recall', 0.0)
            >= args.active_support_floor
        ),
        'cub_safe': (
            deltas.get('recall_at_1000', 0.0)
            >= -args.cub_regression_tolerance
        ),
        'dense_overlap_100_safe': (
            deltas.get('dense_overlap_at_100', 0.0)
            >= -args.overlap_regression_tolerance
        ),
        'dense_overlap_256_safe': (
            deltas.get('dense_overlap_at_256', 0.0)
            >= -args.overlap_regression_tolerance
        ),
        'recall_safe': (
            deltas.get('recall_at_100', 0.0)
            >= -args.recall_regression_tolerance
        ),
        'support_cosine_floor': (
            candidate.get('support_cosine', 0.0) >= args.support_cosine_floor
        ),
        'trained_checkpoint_selected': selected_step > 0,
    }
    if boundary:
        checks['boundary_positive_margin_improved'] = (
            boundary.get('positive_margin_rate', 0.0) > 0.0
        )
    failed = [key for key, value in checks.items() if not value]
    return {
        'checks': checks,
        'deltas': deltas,
        'failed_checks': failed,
        'selected_epoch': int(selected_epoch),
        'selected_global_step': int(selected_step),
        'status': 'dense_equivalence_gate_passed' if not failed
        else 'dense_equivalence_gate_failed',
    }


def choose_score(
    *,
    boundary: dict[str, float],
    candidate: dict[str, float],
) -> tuple[float, float, float]:
    return (
        float(boundary.get('positive_margin_rate', 0.0)),
        float(candidate.get('dense_overlap_at_100', 0.0)),
        float(candidate.get('recall_at_100', 0.0)),
    )


def train(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.rows_jsonl)
    tasks = load_tasks_for_rows(
        p1_atom_root=args.p1_atom_root,
        rows=rows,
        shared_root=args.shared_root,
    )
    grouped = grouped_rows(rows)
    batches = build_batches(rows=rows, tasks=tasks)
    if 'train' not in batches or batches['train'].dense_margin.size == 0:
        raise ValueError('no train boundary rows')
    tail_examples = build_tail_listwise_examples(
        args=args,
        rows=rows,
        tasks=tasks,
    )
    tail_example_counts = {
        split: len(items)
        for split, items in sorted(tail_examples.items())
    }
    if args.tail_listwise_weight > 0.0:
        log(f'tail listwise examples: {tail_example_counts}')
    dense_dims = int(next(iter(tasks.values())).doc_root.shape[1])
    device = torch.device(args.device)
    compiler = build_compiler(compiler_args(args), dense_dims).to(device)
    optimizer = torch.optim.AdamW(
        [param for param in compiler.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    train_rows = split_rows(rows, 'train')
    dev_rows = split_rows(rows, 'dev')
    test_rows = split_rows(rows, 'test')
    best_state = copy.deepcopy(compiler.state_dict())
    best_epoch = 0
    best_step = 0
    best_score = (-1.0, -1.0, -1.0)
    best_gate: dict[str, Any] | None = None
    global_step = 0
    trace = []
    tail_rng = np.random.default_rng(args.seed + 991)
    for epoch in range(1, args.epochs + 1):
        compiler.train()
        order = np.arange(len(train_rows), dtype=np.int64)
        np.random.default_rng(args.seed + epoch).shuffle(order)
        values: dict[str, list[float]] = defaultdict(list)
        for start in range(0, len(order), args.train_batch_size):
            global_step += 1
            batch_indices = order[start:start + args.train_batch_size]
            batch = tensor_batch(
                batch_indices=batch_indices,
                boundary=batches['train'],
                device=device,
                tasks=tasks,
                train_rows=train_rows,
            )
            losses = train_batch_loss(
                args=args,
                batch=batch,
                compiler=compiler,
            )
            tail_loss = tail_listwise_loss(
                args=args,
                compiler=compiler,
                device=device,
                examples=tail_examples.get('train', []),
                rng=tail_rng,
                tasks=tasks,
            )
            losses['tail_listwise'] = tail_loss
            losses['loss'] = losses['loss'] + (
                args.tail_listwise_weight * tail_loss
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(compiler.parameters(), 1.0)
            optimizer.step()
            for key, value in losses.items():
                values[key].append(float(value.detach().cpu()))
            if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                break
        dev_eval, _ = evaluate_ranking_split(
            args=args,
            compiler=compiler,
            device=device,
            rows_by_dataset=grouped.get('dev', {}),
            split='dev',
            tasks=tasks,
        )
        dev_boundary = evaluate_boundary_rows(
            args=args,
            compiler=compiler,
            device=device,
            rows_by_dataset=grouped.get('dev', {}),
            split='dev',
            tasks=tasks,
        )
        baseline = dev_eval['macro'].get('p1_native', {})
        candidate = dev_eval['macro'].get('m653_dense_boundary', {})
        gate = gate_decision(
            args=args,
            baseline=baseline,
            boundary=dev_boundary['macro'],
            candidate=candidate,
            selected_epoch=epoch,
            selected_step=global_step,
        )
        score = choose_score(
            boundary=dev_boundary['macro'],
            candidate=candidate,
        )
        if gate['status'] == 'dense_equivalence_gate_passed' and score > best_score:
            best_state = copy.deepcopy(compiler.state_dict())
            best_epoch = epoch
            best_step = global_step
            best_score = score
            best_gate = gate
        trace.append({
            'dev_boundary': dev_boundary['macro'],
            'dev_gate': gate,
            'epoch': epoch,
            'global_step': global_step,
            'losses': {
                key: round(float(np.mean(items)), 8)
                for key, items in sorted(values.items())
            },
        })
        log(
            f'epoch={epoch} step={global_step} '
            f"loss={trace[-1]['losses'].get('loss', 0.0):.6f} "
            f"gate={gate['status']}",
        )
        if args.max_train_steps > 0 and global_step >= args.max_train_steps:
            break
    compiler.load_state_dict(best_state)
    split_reports = {}
    boundary_reports = {}
    query_rows = []
    for split in ('dev', 'test'):
        report, split_query_rows = evaluate_ranking_split(
            args=args,
            compiler=compiler,
            device=device,
            rows_by_dataset=grouped.get(split, {}),
            split=split,
            tasks=tasks,
        )
        split_reports[split] = report
        query_rows.extend(split_query_rows)
        boundary_reports[split] = evaluate_boundary_rows(
            args=args,
            compiler=compiler,
            device=device,
            rows_by_dataset=grouped.get(split, {}),
            split=split,
            tasks=tasks,
        )
    test_baseline = split_reports['test']['macro'].get('p1_native', {})
    test_candidate = split_reports['test']['macro'].get('m653_dense_boundary', {})
    decision = gate_decision(
        args=args,
        baseline=test_baseline,
        boundary=boundary_reports['test']['macro'],
        candidate=test_candidate,
        selected_epoch=best_epoch,
        selected_step=best_step,
    )
    checkpoint_path = output_root / f'{args.run_name}.query_compiler.pt'
    torch.save({
        'config': serializable_config(args),
        'decision': decision,
        'state_dict': {
            key: value.detach().cpu()
            for key, value in compiler.state_dict().items()
        },
    }, checkpoint_path)
    rows_path = output_root / f'{args.run_name}_query_rows.jsonl'
    with rows_path.open('w', encoding='utf-8') as handle:
        for row in query_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    payload = {
        'artifacts': {
            'checkpoint': str(checkpoint_path),
            'query_rows': str(rows_path),
        },
        'baseline_source': 'p1_native',
        'boundary_rows': {
            'dev': len(dev_rows),
            'test': len(test_rows),
            'train': len(train_rows),
        },
        'config': serializable_config(args),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'schema': 'm653_dense_boundary_compiler_canary_v1',
        'splits': split_reports,
        'boundary_splits': boundary_reports,
        'tail_listwise_examples': tail_example_counts,
        'tasks': sorted(tasks),
        'trace': trace,
        'training': {
            'best_epoch': best_epoch,
            'best_gate': best_gate,
            'best_global_step': best_step,
            'global_steps': global_step,
            'selected_trained_checkpoint': best_step > 0,
        },
    }
    write_json(output_root / f'{args.run_name}.json', payload)
    render_report(
        output_root / f'{args.run_name}.md',
        payload=payload,
        title='M653-E Dense-Boundary Compiler Canary',
    )
    render_report(
        args.report_root / 'docs/research-reports/m0600-m0699/ii42-m653-dense-preserving-compiler-report.md',
        payload=payload,
        title='M653 Dense-Preserving Compiler Report',
    )
    return payload


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def metric_row(row: dict[str, float]) -> str:
    return (
        f"{fmt(row.get('recall_at_1000'))} | "
        f"{fmt(row.get('dense_overlap_at_10'))} | "
        f"{fmt(row.get('dense_overlap_at_50'))} | "
        f"{fmt(row.get('dense_overlap_at_100'))} | "
        f"{fmt(row.get('dense_overlap_at_256'))} | "
        f"{fmt(row.get('support_cosine'))} | "
        f"{fmt(row.get('active_support_recall'))} | "
        f"{fmt(row.get('ndcg_at_10'))} | "
        f"{fmt(row.get('map_at_100'))} | "
        f"{fmt(row.get('recall_at_100'))} | "
        f"{fmt(row.get('mrr_at_20'))}"
    )


def render_metric_table(macro: dict[str, dict[str, float]]) -> list[str]:
    rows = [
        '| Source | CUB | O@10 | O@50 | O@100 | O@256 | Support cos | '
        'Active recall | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(macro.items()):
        rows.append(f'| `{source}` | {metric_row(row)} |')
    return rows


def render_boundary_table(report: dict[str, Any]) -> list[str]:
    rows = [
        '| Dataset | Pairs | Target margin | Generated margin | '
        'Margin error | Positive-margin rate |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in report.get('per_dataset', []):
        rows.append(
            f"| `{row['dataset']}` | {fmt(row.get('pair_count'))} | "
            f"{fmt(row.get('mean_target_margin'))} | "
            f"{fmt(row.get('mean_generated_margin'))} | "
            f"{fmt(row.get('mean_margin_error'))} | "
            f"{fmt(row.get('positive_margin_rate'))} |"
        )
    return rows


def render_report(path: Path, *, payload: dict[str, Any], title: str) -> None:
    decision = payload['decision']
    lines = [
        f'# {title}',
        '',
        f"Status: `{decision['status']}`",
        '',
        'This canary trains only the query-side output compiler from M653-D',
        'dense-boundary rows.  Training rows explicitly mark `qrels_used=false`',
        'and `bm25_used=false`; qrels are used only for held-out metric',
        'reporting.',
        '',
        '## Boundary Rows',
        '',
        '```json',
        json.dumps(payload['boundary_rows'], indent=2, sort_keys=True),
        '```',
        '',
        '## Tail Listwise Examples',
        '',
        '```json',
        json.dumps(
            payload.get('tail_listwise_examples', {}),
            indent=2,
            sort_keys=True,
        ),
        '```',
        '',
        '## Test Ranking Macro',
        '',
        *render_metric_table(payload['splits']['test']['macro']),
        '',
        '## Test Boundary Rows',
        '',
        *render_boundary_table(payload['boundary_splits']['test']),
        '',
        '## Decision',
        '',
        '```json',
        json.dumps(decision, indent=2, sort_keys=True),
        '```',
        '',
        '## Training',
        '',
        '```json',
        json.dumps(payload['training'], indent=2, sort_keys=True),
        '```',
        '',
        '## Conclusion',
        '',
        conclusion(payload),
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def conclusion(payload: dict[str, Any]) -> str:
    if payload['decision']['status'] != 'dense_equivalence_gate_passed':
        return (
        'No trained dense-boundary compiler passed the strict first-stage '
        'gate.  Treat this as evidence that the current low-residual '
        'compiler capacity/objective is insufficient until the failed '
        'checks are analyzed.'
    )
    return (
        'A trained dense-boundary compiler passed the dense-equivalence gate.  '
        'The next step is to replay it on the full shared15/native matrix '
        'before considering any retrieval-expanded objective.'
    )


def main() -> int:
    train(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
