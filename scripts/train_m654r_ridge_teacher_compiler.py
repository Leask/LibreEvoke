#!/usr/bin/env python3
"""Train M654R ridge-teacher query compiler.

M653G showed that a per-query ridge oracle can safely improve dense overlap
inside frozen P1 document postings and original query support.  M654R tests
whether the existing query-side compiler can learn that safe-fit teacher.

The training target uses dense scores and P1 postings only.  BM25, rerankers,
learned gates, and qrels-driven losses are not used.  Qrels are used only by
the held-out ranking evaluator.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_m653_query_side_capacity_oracle import (  # noqa: E402
    fit_supported_query,
    union_top_indices,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    score_ranking,
    write_json,
)
from research_sae_m526_corpus_posting_teacher_fit import (  # noqa: E402
    M549_TAIL_GAMMA,
)
from research_sae_m549u_official_root_compiler import (  # noqa: E402
    build_compiler,
    compiler_losses,
)
from train_m653_dense_boundary_compiler import (  # noqa: E402
    DEFAULT_P1_ATOM_ROOT,
    DEFAULT_ROWS,
    DEFAULT_SHARED_ROOT,
    K_VALUES,
    TaskData,
    active_support_recall,
    compiler_args,
    delta_l2,
    grouped_rows,
    load_task,
    load_rows,
    load_tasks_for_rows,
    make_ranking,
    row_cosine,
    source_metrics,
    top_active_mask,
    top_indices,
)


DEFAULT_OUTPUT_ROOT = Path('runs/m654r_ridge_teacher_compiler_v1')
DEFAULT_RUN_NAME = 'm654r_ridge10_query_compiler_seed6541'


@dataclass(frozen=True)
class RidgeTeacherExample:
    boundary_negative_indices: np.ndarray
    boundary_positive_indices: np.ndarray
    candidate_indices: np.ndarray
    challenger_ceiling_indices: np.ndarray
    challenger_score_ceilings: np.ndarray
    dataset: str
    protected_doc_indices: np.ndarray
    protected_score_floors: np.ndarray
    query_id: str
    query_index: int
    split: str
    top100_boundary_margin_targets: np.ndarray
    top100_boundary_negative_indices: np.ndarray
    top100_boundary_positive_indices: np.ndarray
    swap_margin_targets: np.ndarray
    swap_negative_indices: np.ndarray
    swap_positive_indices: np.ndarray
    teacher_query: np.ndarray
    diagnostics: dict[str, float] = field(default_factory=dict)


class P1SupportResidualAdapter(nn.Module):
    """Residual output adapter constrained to original P1 query support."""

    uses_p1_base = True

    def __init__(
        self,
        *,
        active_dims: int,
        lock_active: bool,
        lock_margin: float,
        dense_dims: int,
        dropout: float,
        hidden_dims: int,
        residual_scale: float,
    ) -> None:
        super().__init__()
        self.active_dims = int(active_dims)
        self.lock_active = bool(lock_active)
        self.lock_margin = float(lock_margin)
        self.residual_scale = float(residual_scale)
        self.net = nn.Sequential(
            nn.LayerNorm(dense_dims * 2),
            nn.Dropout(dropout),
            nn.Linear(dense_dims * 2, hidden_dims),
            nn.GELU(),
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, dense_dims, bias=False),
        )
        with torch.no_grad():
            self.net[-1].weight.zero_()

    def forward(self, root: torch.Tensor, p1_query: torch.Tensor) -> torch.Tensor:
        features = torch.cat([root.float(), p1_query.float()], dim=1)
        support = (p1_query != 0.0).float()
        residual = self.net(features) * support
        output = p1_query.float() + self.residual_scale * residual
        if self.lock_active and 0 < self.active_dims < output.shape[1]:
            active_indices = torch.topk(
                p1_query.abs(),
                k=self.active_dims,
                dim=1,
            ).indices
            active_mask = torch.zeros_like(output, dtype=torch.bool)
            active_mask = active_mask.scatter(1, active_indices, True)
            inactive_abs = output.abs().masked_fill(active_mask, 0.0)
            inactive_ceiling = inactive_abs.amax(dim=1, keepdim=True)
            active_abs = output.abs().gather(1, active_indices)
            offsets = torch.linspace(
                self.active_dims,
                1,
                steps=self.active_dims,
                dtype=output.dtype,
                device=output.device,
            ).unsqueeze(0)
            floor = inactive_ceiling + max(self.lock_margin, 1.0e-8) * offsets
            locked_abs = torch.maximum(active_abs, floor)
            active_sign = output.gather(1, active_indices).sign()
            p1_sign = p1_query.gather(1, active_indices).sign()
            active_sign = torch.where(active_sign == 0.0, p1_sign, active_sign)
            output = output.scatter(1, active_indices, active_sign * locked_abs)
        return F.normalize(output, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M654R ridge-teacher query compiler.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--rows-jsonl', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--p1-atom-root', type=Path, default=DEFAULT_P1_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--candidate-source-name',
                        default='m654r_ridge_teacher')
    parser.add_argument('--report-name',
                        default='docs/research-reports/m0600-m0699/ii42-m654r-ridge-teacher-compiler-report.md')
    parser.add_argument('--report-title',
                        default='M654R Ridge-Teacher Query Compiler')
    parser.add_argument('--schema-name',
                        default='m654r_ridge_teacher_compiler_v1')
    parser.add_argument('--datasets', default='')
    parser.add_argument('--teacher-query-source', choices=('rows', 'all_queries'),
                        default='rows')
    parser.add_argument('--all-query-train-fraction', type=float, default=0.80)
    parser.add_argument('--all-query-dev-fraction', type=float, default=0.10)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--compiler-mode', default='active_locked_bucket_delta')
    parser.add_argument('--adapter-hidden-dims', type=int, default=64)
    parser.add_argument('--adapter-lock-active',
                        action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--active-bucket-count', type=int, default=8)
    parser.add_argument('--active-lock-margin', type=float, default=1.0e-8)
    parser.add_argument('--bucket-scale-limit', type=float, default=0.10)
    parser.add_argument('--delta-hidden-dims', type=int, default=8)
    parser.add_argument('--delta-scale', type=float, default=0.032)
    parser.add_argument('--output-blend-scale', type=float, default=1.0)
    parser.add_argument('--output-lock-active',
                        action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument('--output-lock-active-margin', type=float,
                        default=1.0e-8)
    parser.add_argument('--output-preserve-dense-top-k-values', default='')
    parser.add_argument('--output-preserve-p1-top-k-values', default='')
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--init-gamma', type=float, default=M549_TAIL_GAMMA)
    parser.add_argument(
        '--learn-gamma',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--tail-identity-dims', type=int, default=432)
    parser.add_argument('--ridge', type=float, default=10.0)
    parser.add_argument('--teacher-candidate-k', type=int, default=256)
    parser.add_argument('--teacher-policy', choices=('ridge',
                        'boundary_constrained'), default='ridge')
    parser.add_argument('--teacher-blend-scales',
                        default='0,0.00025,0.0005,0.001,0.002,0.005,0.01')
    parser.add_argument('--teacher-boundary-overlap-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--teacher-boundary-support-tolerance', type=float,
                        default=1.0e-5)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--max-train-steps', type=int, default=1200)
    parser.add_argument('--train-batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--teacher-weight', type=float, default=1.0)
    parser.add_argument('--score-fit-weight', type=float, default=0.25)
    parser.add_argument('--boundary-preservation-weight', type=float,
                        default=0.0)
    parser.add_argument('--boundary-positive-k', type=int, default=100)
    parser.add_argument('--boundary-negative-candidate-k', type=int,
                        default=256)
    parser.add_argument('--boundary-margin', type=float, default=0.0)
    parser.add_argument('--boundary-temperature', type=float, default=0.01)
    parser.add_argument('--protected-demotion-weight', type=float, default=0.0)
    parser.add_argument('--protected-demotion-positive-k', type=int,
                        default=100)
    parser.add_argument('--protected-demotion-tail-k', type=int, default=32)
    parser.add_argument('--protected-demotion-margin', type=float, default=0.0)
    parser.add_argument('--challenger-ceiling-weight', type=float, default=0.0)
    parser.add_argument('--challenger-ceiling-positive-k', type=int,
                        default=100)
    parser.add_argument('--challenger-ceiling-window-k', type=int, default=32)
    parser.add_argument('--challenger-ceiling-margin', type=float, default=0.0)
    parser.add_argument('--listwise-membership-weight', type=float,
                        default=0.0)
    parser.add_argument('--listwise-membership-margin-slack', type=float,
                        default=0.0)
    parser.add_argument('--listwise-membership-extra-margin', type=float,
                        default=0.0)
    parser.add_argument('--listwise-membership-clamp-target',
                        action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--swap-preservation-weight', type=float, default=0.0)
    parser.add_argument('--swap-positive-tail-k', type=int, default=16)
    parser.add_argument('--swap-negative-window-k', type=int, default=32)
    parser.add_argument('--swap-max-pairs', type=int, default=128)
    parser.add_argument('--swap-margin-slack', type=float, default=0.0)
    parser.add_argument('--top100-boundary-replay-weight', type=float,
                        default=0.0)
    parser.add_argument('--top100-boundary-replay-window-k', type=int,
                        default=8)
    parser.add_argument('--top100-boundary-replay-extra-margin', type=float,
                        default=0.0)
    parser.add_argument('--top100-boundary-replay-max-pairs', type=int,
                        default=8)
    parser.add_argument('--swap-gate-max-dense-hit-loss-queries', type=int,
                        default=-1)
    parser.add_argument('--delta-l2-weight', type=float, default=1.0e-3)
    parser.add_argument('--support-cosine-weight', type=float, default=4.0)
    parser.add_argument('--support-mse-weight', type=float, default=1.0)
    parser.add_argument('--soft-support-kl-weight', type=float, default=0.5)
    parser.add_argument('--active-magnitude-weight', type=float, default=2.0)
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
    parser.add_argument('--emit-full-eval',
                        action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument('--native-active-dims', type=int, default=512)
    parser.add_argument('--project-batch-size', type=int, default=512)
    parser.add_argument('--overlap-regression-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--overlap-gate-k-values', default='100,256')
    parser.add_argument('--cub-regression-tolerance', type=float, default=0.0)
    parser.add_argument('--recall-regression-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--support-cosine-floor', type=float, default=0.9990)
    parser.add_argument('--active-support-floor', type=float, default=1.0)
    parser.add_argument('--relative-support-gate',
                        action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument('--support-regression-tolerance', type=float,
                        default=0.0)
    parser.add_argument('--checkpoint-selection-policy',
                        choices=('legacy', 'support_floor_overlap'),
                        default='legacy')
    parser.add_argument('--selection-support-regression-tolerance',
                        type=float, default=2.0e-7)
    parser.add_argument('--select-best-rejected-checkpoint',
                        action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument('--seed', type=int, default=6541)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m654r] {message}', flush=True)


def l2_normalize(row: np.ndarray) -> np.ndarray:
    denom = max(float(np.linalg.norm(row)), 1.0e-12)
    return (row / denom).astype(np.float32, copy=False)


def parse_float_list(value: str) -> list[float]:
    values = []
    for item in value.split(','):
        stripped = item.strip()
        if stripped:
            values.append(float(stripped))
    if not values:
        raise ValueError('empty float list')
    return values


def parse_int_list(value: str) -> list[int]:
    values = []
    for item in value.split(','):
        stripped = item.strip()
        if stripped:
            values.append(int(stripped))
    if not values:
        raise ValueError('empty int list')
    return values


def parse_optional_int_list(value: str) -> list[int]:
    if not value.strip():
        return []
    return parse_int_list(value)


def dense_overlap(order: np.ndarray, dense_order: np.ndarray, *, k: int) -> float:
    limit = min(k, len(order), len(dense_order))
    if limit <= 0:
        return 0.0
    return (
        len(set(order[:limit].tolist()) & set(dense_order[:limit].tolist()))
        / limit
    )


def normalized_score_fit_mse(
    *,
    candidate_docs: np.ndarray,
    dense_scores: np.ndarray,
    doc_p1: np.ndarray,
    query: np.ndarray,
) -> float:
    student = doc_p1[candidate_docs] @ query
    target = dense_scores[candidate_docs]
    student = student - float(np.mean(student))
    target = target - float(np.mean(target))
    student_norm = max(float(np.sqrt(np.mean(student ** 2))), 1.0e-12)
    target_norm = max(float(np.sqrt(np.mean(target ** 2))), 1.0e-12)
    student = student / student_norm
    target = target / target_norm
    return float(np.mean((student - target) ** 2))


def single_support_metrics(
    *,
    active_dims: int,
    predicted: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    predicted_rows = predicted.reshape(1, -1)
    target_rows = target.reshape(1, -1)
    return {
        'active_support_recall': active_support_recall(
            active_dims=active_dims,
            predicted=predicted_rows,
            target=target_rows,
        ),
        'support_cosine': row_cosine(predicted_rows, target_rows),
    }


def choose_boundary_constrained_teacher(
    *,
    args: argparse.Namespace,
    candidate_docs: np.ndarray,
    dense_order: np.ndarray,
    dense_scores: np.ndarray,
    ridge_query: np.ndarray,
    task: TaskData,
    query_index: int,
) -> tuple[np.ndarray, dict[str, float]]:
    scales = sorted(set([0.0] + parse_float_list(args.teacher_blend_scales)))
    query_p1 = task.query_p1[int(query_index)]
    query_root = task.query_root[int(query_index)]
    p1_normalized = l2_normalize(query_p1)
    p1_scores = task.doc_p1 @ query_p1
    p1_order = top_indices(p1_scores, top_k=args.eval_top_k)
    p1_o100 = dense_overlap(p1_order, dense_order, k=100)
    p1_o256 = dense_overlap(p1_order, dense_order, k=256)
    p1_fit = normalized_score_fit_mse(
        candidate_docs=candidate_docs,
        dense_scores=dense_scores,
        doc_p1=task.doc_p1,
        query=p1_normalized,
    )
    p1_support = single_support_metrics(
        active_dims=args.active_dims,
        predicted=p1_normalized,
        target=query_root,
    )
    best_query = p1_normalized
    best_diag: dict[str, float] = {
        'fit_mse': p1_fit,
        'fit_mse_delta': 0.0,
        'query_delta_l2': 0.0,
        'safe_nonzero_count': 0.0,
        'selected_scale': 0.0,
        'teacher_active_support_delta': 0.0,
        'teacher_dense_overlap_100_delta': 0.0,
        'teacher_dense_overlap_256_delta': 0.0,
        'teacher_support_cosine_delta': 0.0,
    }
    best_rank = (0.0, -p1_fit, 0.0, 0.0)
    safe_nonzero_count = 0
    rejected_nonzero_count = 0
    for scale in scales:
        if scale == 0.0:
            query = p1_normalized
        else:
            query = l2_normalize(query_p1 + scale * (ridge_query - query_p1))
        scores = task.doc_p1 @ query
        order = top_indices(scores, top_k=args.eval_top_k)
        o100 = dense_overlap(order, dense_order, k=100)
        o256 = dense_overlap(order, dense_order, k=256)
        support = single_support_metrics(
            active_dims=args.active_dims,
            predicted=query,
            target=query_root,
        )
        fit_mse = normalized_score_fit_mse(
            candidate_docs=candidate_docs,
            dense_scores=dense_scores,
            doc_p1=task.doc_p1,
            query=query,
        )
        o100_delta = o100 - p1_o100
        o256_delta = o256 - p1_o256
        support_delta = (
            support['support_cosine'] - p1_support['support_cosine']
        )
        active_delta = (
            support['active_support_recall']
            - p1_support['active_support_recall']
        )
        fit_delta = fit_mse - p1_fit
        safe = (
            o100_delta >= -args.teacher_boundary_overlap_tolerance
            and support_delta >= -args.teacher_boundary_support_tolerance
            and active_delta >= -args.teacher_boundary_support_tolerance
        )
        if scale != 0.0:
            if safe:
                safe_nonzero_count += 1
            else:
                rejected_nonzero_count += 1
        if not safe:
            continue
        rank = (o256_delta, -fit_mse, o100_delta, -abs(scale))
        if rank <= best_rank:
            continue
        best_rank = rank
        best_query = query
        best_diag = {
            'fit_mse': fit_mse,
            'fit_mse_delta': fit_delta,
            'query_delta_l2': float(np.linalg.norm(query - p1_normalized)),
            'safe_nonzero_count': float(safe_nonzero_count),
            'selected_scale': float(scale),
            'teacher_active_support_delta': active_delta,
            'teacher_dense_overlap_100_delta': o100_delta,
            'teacher_dense_overlap_256_delta': o256_delta,
            'teacher_support_cosine_delta': support_delta,
        }
    best_diag['rejected_nonzero_count'] = float(rejected_nonzero_count)
    best_diag['safe_nonzero_count'] = float(safe_nonzero_count)
    return best_query, best_diag


def boundary_doc_sets(
    *,
    args: argparse.Namespace,
    dense_order: np.ndarray,
    p1_order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positive_k = max(int(args.boundary_positive_k), 1)
    candidate_k = max(int(args.boundary_negative_candidate_k), positive_k)
    dense_head = set(int(item) for item in dense_order[:positive_k].tolist())
    p1_head = set(int(item) for item in p1_order[:positive_k].tolist())
    positive = [
        int(item)
        for item in p1_order[:positive_k].tolist()
        if int(item) in dense_head
    ]
    candidates = union_top_indices(
        dense_order,
        p1_order,
        top_k=candidate_k,
    )
    negative = [
        int(item)
        for item in candidates.tolist()
        if int(item) not in dense_head and int(item) not in p1_head
    ]
    return (
        np.asarray(positive, dtype=np.int64),
        np.asarray(negative, dtype=np.int64),
    )


def protected_demotion_set(
    *,
    args: argparse.Namespace,
    dense_order: np.ndarray,
    p1_order: np.ndarray,
    p1_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return dense-hit P1 docs whose baseline scores must not be demoted."""

    positive_k = max(int(args.protected_demotion_positive_k), 1)
    dense_head = set(int(item) for item in dense_order[:positive_k].tolist())
    protected = [
        int(item)
        for item in p1_order[:positive_k].tolist()
        if int(item) in dense_head
    ]
    tail_k = max(int(args.protected_demotion_tail_k), 0)
    if tail_k > 0:
        protected = protected[-tail_k:]
    if not protected:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float32)
        return empty_i, empty_f
    indices = np.asarray(protected, dtype=np.int64)
    floors = np.asarray(p1_scores[indices], dtype=np.float32)
    return indices, floors


def challenger_ceiling_set(
    *,
    args: argparse.Namespace,
    dense_order: np.ndarray,
    p1_order: np.ndarray,
    p1_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return near-boundary challengers that must not rise above baseline."""

    positive_k = max(int(args.challenger_ceiling_positive_k), 1)
    window_k = max(int(args.challenger_ceiling_window_k), 0)
    if window_k <= 0:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float32)
        return empty_i, empty_f
    dense_head = set(int(item) for item in dense_order[:positive_k].tolist())
    challengers = [
        int(item)
        for item in p1_order[positive_k:positive_k + window_k].tolist()
        if int(item) not in dense_head
    ]
    if not challengers:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float32)
        return empty_i, empty_f
    indices = np.asarray(challengers, dtype=np.int64)
    ceilings = np.asarray(p1_scores[indices], dtype=np.float32)
    return indices, ceilings


def swap_preservation_pairs(
    *,
    args: argparse.Namespace,
    dense_order: np.ndarray,
    p1_order: np.ndarray,
    p1_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dense_head = set(int(item) for item in dense_order[:100].tolist())
    p1_head = [int(item) for item in p1_order[:100].tolist()]
    p1_challengers = [
        int(item)
        for item in p1_order[100:100 + max(int(args.swap_negative_window_k), 0)]
        .tolist()
        if int(item) not in dense_head
    ]
    protected_tail = [
        int(item) for item in p1_head if int(item) in dense_head
    ][-max(int(args.swap_positive_tail_k), 0):]
    pairs = []
    slack = float(args.swap_margin_slack)
    for positive in protected_tail:
        for negative in p1_challengers:
            baseline_margin = float(p1_scores[positive] - p1_scores[negative])
            if baseline_margin <= 0.0:
                continue
            pairs.append((
                baseline_margin,
                positive,
                negative,
                max(baseline_margin - slack, 0.0),
            ))
    pairs.sort(key=lambda item: item[0])
    max_pairs = max(int(args.swap_max_pairs), 0)
    if max_pairs:
        pairs = pairs[:max_pairs]
    if not pairs:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float32)
        return empty_i, empty_i, empty_f
    return (
        np.asarray([item[1] for item in pairs], dtype=np.int64),
        np.asarray([item[2] for item in pairs], dtype=np.int64),
        np.asarray([item[3] for item in pairs], dtype=np.float32),
    )


def top100_boundary_replay_pairs(
    *,
    args: argparse.Namespace,
    dense_order: np.ndarray,
    p1_order: np.ndarray,
    p1_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Protect the exact P1 rank100 boundary when it is a dense hit."""
    if p1_order.size <= 100:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float32)
        return empty_i, empty_i, empty_f
    dense_head = set(int(item) for item in dense_order[:100].tolist())
    positive = int(p1_order[99])
    if positive not in dense_head:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float32)
        return empty_i, empty_i, empty_f
    window_k = max(int(args.top100_boundary_replay_window_k), 1)
    extra_margin = max(float(args.top100_boundary_replay_extra_margin), 0.0)
    pairs = []
    for negative in p1_order[100:100 + window_k].tolist():
        negative = int(negative)
        baseline_margin = float(p1_scores[positive] - p1_scores[negative])
        if baseline_margin <= 0.0:
            continue
        pairs.append((
            baseline_margin,
            positive,
            negative,
            baseline_margin + extra_margin,
        ))
    pairs.sort(key=lambda item: item[0])
    max_pairs = max(int(args.top100_boundary_replay_max_pairs), 0)
    if max_pairs:
        pairs = pairs[:max_pairs]
    if not pairs:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float32)
        return empty_i, empty_i, empty_f
    return (
        np.asarray([item[1] for item in pairs], dtype=np.int64),
        np.asarray([item[2] for item in pairs], dtype=np.int64),
        np.asarray([item[3] for item in pairs], dtype=np.float32),
    )


def split_query_ids(
    rows: Sequence[dict[str, Any]],
) -> dict[str, set[tuple[str, str]]]:
    splits: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        splits[str(row['split'])].add((str(row['dataset']), str(row['query_id'])))
    return {split: set(values) for split, values in splits.items()}


def parse_datasets(args: argparse.Namespace, rows: Sequence[dict[str, Any]]) -> list[str]:
    if args.datasets.strip():
        return [item.strip() for item in args.datasets.split(',') if item.strip()]
    if args.teacher_query_source == 'rows':
        return sorted({str(row['dataset']) for row in rows})
    return sorted(path.name for path in args.shared_root.iterdir() if path.is_dir())


def load_tasks_for_datasets(
    *,
    args: argparse.Namespace,
    datasets: Sequence[str],
) -> dict[str, TaskData]:
    return {
        dataset: load_task(args.shared_root, args.p1_atom_root, dataset)
        for dataset in datasets
    }


def all_query_split_keys(
    *,
    args: argparse.Namespace,
    tasks: dict[str, TaskData],
) -> dict[str, set[tuple[str, str]]]:
    keys = [
        (dataset, query_id)
        for dataset, task in sorted(tasks.items())
        for query_id in task.query_ids
    ]
    rng = np.random.default_rng(args.seed + 177)
    rng.shuffle(keys)
    train_end = int(round(len(keys) * args.all_query_train_fraction))
    dev_end = train_end + int(round(len(keys) * args.all_query_dev_fraction))
    train_end = max(0, min(train_end, len(keys)))
    dev_end = max(train_end, min(dev_end, len(keys)))
    return {
        'dev': set(keys[train_end:dev_end]),
        'test': set(keys[dev_end:]),
        'train': set(keys[:train_end]),
    }


def evaluation_rows_from_examples(
    *,
    examples: dict[str, list[RidgeTeacherExample]],
    tasks: dict[str, TaskData],
) -> list[dict[str, Any]]:
    rows = []
    for split, split_examples in sorted(examples.items()):
        for example in split_examples:
            task = tasks[example.dataset]
            if example.query_id not in task.qrels:
                continue
            rows.append({
                'dataset': example.dataset,
                'query_id': example.query_id,
                'split': split,
            })
    return rows


def full_evaluation_rows(
    *,
    tasks: dict[str, TaskData],
) -> list[dict[str, Any]]:
    rows = []
    for dataset, task in sorted(tasks.items()):
        for query_id in task.query_ids:
            if query_id not in task.qrels:
                continue
            rows.append({
                'dataset': dataset,
                'query_id': query_id,
                'split': 'full',
            })
    return rows


def build_ridge_teacher_examples(
    *,
    args: argparse.Namespace,
    split_keys: dict[str, set[tuple[str, str]]],
    tasks: dict[str, TaskData],
) -> dict[str, list[RidgeTeacherExample]]:
    examples: dict[str, list[RidgeTeacherExample]] = defaultdict(list)
    for split, query_keys in sorted(split_keys.items()):
        for dataset, query_id in sorted(query_keys):
            task = tasks[dataset]
            query_index = task.query_index.get(query_id)
            if query_index is None:
                continue
            dense_scores = task.doc_root @ task.query_root[int(query_index)]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
            p1_order = top_indices(p1_scores, top_k=args.eval_top_k)
            candidates = union_top_indices(
                dense_order,
                p1_order,
                top_k=args.teacher_candidate_k,
            )
            boundary_positive, boundary_negative = boundary_doc_sets(
                args=args,
                dense_order=dense_order,
                p1_order=p1_order,
            )
            protected_indices, protected_floors = protected_demotion_set(
                args=args,
                dense_order=dense_order,
                p1_order=p1_order,
                p1_scores=p1_scores,
            )
            challenger_indices, challenger_ceilings = challenger_ceiling_set(
                args=args,
                dense_order=dense_order,
                p1_order=p1_order,
                p1_scores=p1_scores,
            )
            swap_positive, swap_negative, swap_margin = (
                swap_preservation_pairs(
                    args=args,
                    dense_order=dense_order,
                    p1_order=p1_order,
                    p1_scores=p1_scores,
                )
            )
            top100_positive, top100_negative, top100_margin = (
                top100_boundary_replay_pairs(
                    args=args,
                    dense_order=dense_order,
                    p1_order=p1_order,
                    p1_scores=p1_scores,
                )
            )
            teacher_query, _ = fit_supported_query(
                candidate_docs=candidates,
                dense_scores=dense_scores,
                doc_p1=task.doc_p1,
                query_p1=task.query_p1[int(query_index)],
                ridge=args.ridge,
            )
            diagnostics: dict[str, float] = {}
            if args.teacher_policy == 'boundary_constrained':
                teacher_query, diagnostics = choose_boundary_constrained_teacher(
                    args=args,
                    candidate_docs=candidates,
                    dense_order=dense_order,
                    dense_scores=dense_scores,
                    ridge_query=teacher_query,
                    task=task,
                    query_index=int(query_index),
                )
            examples[split].append(RidgeTeacherExample(
                boundary_negative_indices=boundary_negative,
                boundary_positive_indices=boundary_positive,
                candidate_indices=candidates,
                challenger_ceiling_indices=challenger_indices,
                challenger_score_ceilings=challenger_ceilings,
                dataset=dataset,
                protected_doc_indices=protected_indices,
                protected_score_floors=protected_floors,
                query_id=query_id,
                query_index=int(query_index),
                split=split,
                top100_boundary_margin_targets=top100_margin,
                top100_boundary_negative_indices=top100_negative,
                top100_boundary_positive_indices=top100_positive,
                swap_margin_targets=swap_margin,
                swap_negative_indices=swap_negative,
                swap_positive_indices=swap_positive,
                teacher_query=l2_normalize(teacher_query),
                diagnostics=diagnostics,
            ))
    return {split: list(items) for split, items in examples.items()}


def summarize_teacher_examples(
    examples: dict[str, list[RidgeTeacherExample]],
) -> dict[str, dict[str, float]]:
    summaries = {}
    for split, items in sorted(examples.items()):
        diagnostics = [item.diagnostics for item in items if item.diagnostics]
        if not diagnostics:
            summaries[split] = {'example_count': float(len(items))}
            continue
        keys = sorted({key for row in diagnostics for key in row})
        summary = {
            key: float(np.mean([float(row.get(key, 0.0)) for row in diagnostics]))
            for key in keys
        }
        summary['example_count'] = float(len(items))
        summary['moved_query_count'] = float(sum(
            1 for row in diagnostics if float(row.get('selected_scale', 0.0)) != 0.0
        ))
        summary['moved_query_rate'] = (
            summary['moved_query_count'] / max(float(len(items)), 1.0)
        )
        pair_counts = [
            float(item.swap_positive_indices.size)
            for item in items
        ]
        top100_pair_counts = [
            float(item.top100_boundary_positive_indices.size)
            for item in items
        ]
        protected_counts = [
            float(item.protected_doc_indices.size)
            for item in items
        ]
        challenger_counts = [
            float(item.challenger_ceiling_indices.size)
            for item in items
        ]
        summary['challenger_ceiling_count_mean'] = float(np.mean(
            challenger_counts,
        ))
        summary['challenger_ceiling_query_rate'] = float(np.mean([
            1.0 if count > 0.0 else 0.0 for count in challenger_counts
        ]))
        summary['protected_doc_count_mean'] = float(np.mean(protected_counts))
        summary['protected_doc_query_rate'] = float(np.mean([
            1.0 if count > 0.0 else 0.0 for count in protected_counts
        ]))
        summary['swap_pair_count_mean'] = float(np.mean(pair_counts))
        summary['swap_pair_query_rate'] = float(np.mean([
            1.0 if count > 0.0 else 0.0 for count in pair_counts
        ]))
        summary['top100_boundary_pair_count_mean'] = float(np.mean(
            top100_pair_counts,
        ))
        summary['top100_boundary_pair_query_rate'] = float(np.mean([
            1.0 if count > 0.0 else 0.0 for count in top100_pair_counts
        ]))
        summaries[split] = summary
    return summaries


def build_m654r_compiler(
    args: argparse.Namespace,
    dense_dims: int,
) -> torch.nn.Module:
    if args.compiler_mode == 'p1_support_residual':
        return P1SupportResidualAdapter(
            active_dims=args.active_dims,
            dense_dims=dense_dims,
            dropout=args.dropout,
            hidden_dims=args.adapter_hidden_dims,
            lock_active=args.adapter_lock_active,
            lock_margin=args.active_lock_margin,
            residual_scale=args.delta_scale,
        )
    return build_compiler(compiler_args(args), dense_dims)


def forward_compiler(
    compiler: torch.nn.Module,
    query_root: torch.Tensor,
    query_p1: torch.Tensor,
) -> torch.Tensor:
    if getattr(compiler, 'uses_p1_base', False):
        return compiler(query_root, query_p1)
    return compiler(query_root)


def lock_active_coordinates(
    *,
    active_dims: int,
    margin: float,
    output: torch.Tensor,
    p1_query: torch.Tensor,
) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= output.shape[1]:
        return output
    active_indices = torch.topk(
        p1_query.abs(),
        k=active_dims,
        dim=1,
    ).indices
    active_mask = torch.zeros_like(output, dtype=torch.bool)
    active_mask = active_mask.scatter(1, active_indices, True)
    inactive_abs = output.abs().masked_fill(active_mask, 0.0)
    inactive_ceiling = inactive_abs.amax(dim=1, keepdim=True)
    active_abs = output.abs().gather(1, active_indices)
    offsets = torch.linspace(
        active_dims,
        1,
        steps=active_dims,
        dtype=output.dtype,
        device=output.device,
    ).unsqueeze(0)
    floor = inactive_ceiling + max(margin, 1.0e-12) * offsets
    locked_abs = torch.maximum(active_abs, floor)
    active_sign = output.gather(1, active_indices).sign()
    p1_sign = p1_query.gather(1, active_indices).sign()
    active_sign = torch.where(active_sign == 0.0, p1_sign, active_sign)
    return output.scatter(1, active_indices, active_sign * locked_abs)


def preserve_dense_topk_hits(
    *,
    args: argparse.Namespace,
    generated_queries: np.ndarray,
    query_indices: Sequence[int] | None,
    task: TaskData,
) -> np.ndarray:
    k_values = parse_optional_int_list(args.output_preserve_dense_top_k_values)
    if not k_values:
        return generated_queries
    if query_indices is None:
        indices = range(task.query_root.shape[0])
    else:
        indices = query_indices
    output = generated_queries.copy()
    max_k = min(max(k_values), int(args.eval_top_k))
    for query_index in indices:
        index = int(query_index)
        dense_scores = task.doc_root @ task.query_root[index]
        dense_order = top_indices(dense_scores, top_k=max_k)
        p1_scores = task.doc_p1 @ task.query_p1[index]
        p1_order = top_indices(p1_scores, top_k=max_k)
        candidate_query = top_active_mask(
            output[index:index + 1],
            args.native_active_dims,
        )[0]
        candidate_scores = task.doc_p1 @ candidate_query
        candidate_order = top_indices(candidate_scores, top_k=max_k)
        unsafe = False
        for k_value in k_values:
            limit = min(
                int(k_value),
                len(candidate_order),
                len(dense_order),
                len(p1_order),
            )
            if limit <= 0:
                continue
            dense_hits = set(dense_order[:limit].tolist())
            p1_hits = set(p1_order[:limit].tolist()) & dense_hits
            candidate_hits = set(candidate_order[:limit].tolist()) & dense_hits
            if p1_hits - candidate_hits:
                unsafe = True
                break
        if unsafe:
            output[index] = task.query_p1[index]
    return output.astype(np.float32, copy=False)


def preserve_p1_topk_set(
    *,
    args: argparse.Namespace,
    generated_queries: np.ndarray,
    query_indices: Sequence[int] | None,
    task: TaskData,
) -> np.ndarray:
    k_values = parse_optional_int_list(args.output_preserve_p1_top_k_values)
    if not k_values:
        return generated_queries
    if query_indices is None:
        indices = range(task.query_root.shape[0])
    else:
        indices = query_indices
    output = generated_queries.copy()
    max_k = min(max(k_values), int(args.eval_top_k))
    for query_index in indices:
        index = int(query_index)
        p1_scores = task.doc_p1 @ task.query_p1[index]
        p1_order = top_indices(p1_scores, top_k=max_k)
        candidate_query = top_active_mask(
            output[index:index + 1],
            args.native_active_dims,
        )[0]
        candidate_scores = task.doc_p1 @ candidate_query
        candidate_order = top_indices(candidate_scores, top_k=max_k)
        unsafe = False
        for k_value in k_values:
            limit = min(int(k_value), len(candidate_order), len(p1_order))
            if limit <= 0:
                continue
            p1_set = set(p1_order[:limit].tolist())
            candidate_set = set(candidate_order[:limit].tolist())
            if p1_set - candidate_set:
                unsafe = True
                break
        if unsafe:
            output[index] = task.query_p1[index]
    return output.astype(np.float32, copy=False)


def project_generated_queries(
    *,
    args: argparse.Namespace,
    compiler: torch.nn.Module,
    device: torch.device,
    preserve_query_indices: Sequence[int] | None = None,
    task: TaskData,
) -> np.ndarray:
    compiler.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, task.query_root.shape[0], args.project_batch_size):
            end = min(start + args.project_batch_size, task.query_root.shape[0])
            root = torch.tensor(
                task.query_root[start:end],
                dtype=torch.float32,
                device=device,
            )
            p1 = torch.tensor(
                task.query_p1[start:end],
                dtype=torch.float32,
                device=device,
            )
            generated = forward_compiler(compiler, root, p1)
            blend_scale = float(getattr(args, 'output_blend_scale', 1.0))
            if blend_scale != 1.0:
                generated = p1.float() + blend_scale * (generated - p1.float())
            if bool(getattr(args, 'output_lock_active', False)):
                generated = lock_active_coordinates(
                    active_dims=int(args.active_dims),
                    margin=float(args.output_lock_active_margin),
                    output=generated,
                    p1_query=p1.float(),
                )
            if blend_scale != 1.0 or bool(getattr(args, 'output_lock_active', False)):
                generated = F.normalize(generated, dim=1, eps=1.0e-12)
            rows.append(generated.cpu().numpy())
    generated_queries = np.vstack(rows).astype(np.float32, copy=False)
    generated_queries = preserve_dense_topk_hits(
        args=args,
        generated_queries=generated_queries,
        query_indices=preserve_query_indices,
        task=task,
    )
    return preserve_p1_topk_set(
        args=args,
        generated_queries=generated_queries,
        query_indices=preserve_query_indices,
        task=task,
    )


def evaluate_ranking_split_local(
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
        generated_queries = project_generated_queries(
            args=args,
            compiler=compiler,
            device=device,
            preserve_query_indices=query_indices,
            task=task,
        )
        target_subset = task.query_root[query_indices]
        candidate_source = str(args.candidate_source_name)
        support_by_source = {
            'p1_native': {
                'active_support_recall': active_support_recall(
                    active_dims=args.active_dims,
                    predicted=task.query_p1[query_indices],
                    target=target_subset,
                ),
                'support_cosine': row_cosine(
                    task.query_p1[query_indices],
                    target_subset,
                ),
            },
            candidate_source: {
                'active_support_recall': active_support_recall(
                    active_dims=args.active_dims,
                    predicted=generated_queries[query_indices],
                    target=target_subset,
                ),
                'support_cosine': row_cosine(
                    generated_queries[query_indices],
                    target_subset,
                ),
            },
        }
        sources = ('dense_root', 'p1_native', candidate_source)
        source_scores: dict[str, list[dict[str, float]]] = {
            source: [] for source in sources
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
            score_rows = {
                'dense_root': dense_scores,
                'p1_native': p1_scores,
                candidate_source: candidate_scores,
            }
            for source, scores in score_rows.items():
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
                    else len(set(order[:10].tolist())
                             & set(dense_order[:10].tolist())) / 10
                )
                for k in (50, 100, 256):
                    limit = min(k, len(order), len(dense_order))
                    metrics[f'dense_overlap_at_{k}'] = (
                        1.0 if source == 'dense_root'
                        else len(set(order[:limit].tolist())
                                 & set(dense_order[:limit].tolist())) / limit
                )
                if source != 'dense_root':
                    metrics.update(support_by_source[source])
                source_scores[source].append(metrics)
                query_rows.append({
                    'candidate_upper_bound': metrics['recall_at_1000'],
                    'dataset': dataset,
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


def evaluate_swap_summary_local(
    *,
    args: argparse.Namespace,
    compiler: torch.nn.Module,
    device: torch.device,
    rows_by_dataset: dict[str, list[dict[str, Any]]],
    tasks: dict[str, TaskData],
) -> dict[str, float]:
    rows = []
    for dataset, rows_for_dataset in sorted(rows_by_dataset.items()):
        task = tasks[dataset]
        query_ids = sorted({str(row['query_id']) for row in rows_for_dataset})
        query_indices = [
            task.query_index[query_id]
            for query_id in query_ids
            if query_id in task.query_index
        ]
        if not query_indices:
            continue
        generated_queries = project_generated_queries(
            args=args,
            compiler=compiler,
            device=device,
            preserve_query_indices=query_indices,
            task=task,
        )
        for query_index in query_indices:
            dense_scores = task.doc_root @ task.query_root[int(query_index)]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            p1_scores = task.doc_p1 @ task.query_p1[int(query_index)]
            p1_order = top_indices(p1_scores, top_k=args.eval_top_k)
            generated_query = top_active_mask(
                generated_queries[int(query_index):int(query_index) + 1],
                args.native_active_dims,
            )[0]
            candidate_scores = task.doc_p1 @ generated_query
            candidate_order = top_indices(
                candidate_scores,
                top_k=args.eval_top_k,
            )
            dense_top100 = set(dense_order[:100].tolist())
            p1_top100 = set(p1_order[:100].tolist())
            candidate_top100 = set(candidate_order[:100].tolist())
            p1_dense_hits = p1_top100 & dense_top100
            candidate_dense_hits = candidate_top100 & dense_top100
            lost = p1_dense_hits - candidate_dense_hits
            gained = candidate_dense_hits - p1_dense_hits
            rows.append({
                'dense_hit_delta': len(gained) - len(lost),
                'gained_dense_count': len(gained),
                'lost_dense_count': len(lost),
            })
    if not rows:
        return {
            'dense_hit_gain_query_count': 0.0,
            'dense_hit_loss_query_count': 0.0,
            'query_count': 0.0,
            'total_gained_dense_docs': 0.0,
            'total_lost_dense_docs': 0.0,
            'total_net_dense_hit_delta': 0.0,
        }
    return {
        'dense_hit_gain_query_count': float(sum(
            1 for row in rows if row['gained_dense_count'] > 0
        )),
        'dense_hit_loss_query_count': float(sum(
            1 for row in rows if row['lost_dense_count'] > 0
        )),
        'query_count': float(len(rows)),
        'total_gained_dense_docs': float(sum(
            row['gained_dense_count'] for row in rows
        )),
        'total_lost_dense_docs': float(sum(
            row['lost_dense_count'] for row in rows
        )),
        'total_net_dense_hit_delta': float(sum(
            row['dense_hit_delta'] for row in rows
        )),
    }


def score_fit_loss(
    *,
    examples: Sequence[RidgeTeacherExample],
    predicted: torch.Tensor,
    tasks: dict[str, TaskData],
) -> torch.Tensor:
    losses = []
    for row_index, example in enumerate(examples):
        task = tasks[example.dataset]
        doc = torch.tensor(
            task.doc_p1[example.candidate_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        target_query = torch.tensor(
            example.teacher_query,
            dtype=torch.float32,
            device=predicted.device,
        )
        student = doc @ predicted[row_index]
        target = doc @ target_query
        student = student - student.mean()
        target = target - target.mean()
        student = student / torch.sqrt(torch.mean(student ** 2) + 1.0e-12)
        target = target / torch.sqrt(torch.mean(target ** 2) + 1.0e-12)
        losses.append(F.mse_loss(student, target))
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def boundary_preservation_loss(
    *,
    args: argparse.Namespace,
    examples: Sequence[RidgeTeacherExample],
    predicted: torch.Tensor,
    tasks: dict[str, TaskData],
) -> torch.Tensor:
    if args.boundary_preservation_weight <= 0.0:
        return predicted.sum() * 0.0
    losses = []
    temperature = max(float(args.boundary_temperature), 1.0e-6)
    margin = float(args.boundary_margin)
    for row_index, example in enumerate(examples):
        if (
            example.boundary_positive_indices.size == 0
            or example.boundary_negative_indices.size == 0
        ):
            continue
        task = tasks[example.dataset]
        positives = torch.tensor(
            task.doc_p1[example.boundary_positive_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        negatives = torch.tensor(
            task.doc_p1[example.boundary_negative_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        pos_scores = positives @ predicted[row_index]
        neg_scores = negatives @ predicted[row_index]
        protected_floor = -temperature * torch.logsumexp(
            -pos_scores / temperature,
            dim=0,
        )
        negative_ceiling = temperature * torch.logsumexp(
            neg_scores / temperature,
            dim=0,
        )
        losses.append(F.softplus(negative_ceiling + margin - protected_floor))
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def protected_demotion_loss(
    *,
    args: argparse.Namespace,
    examples: Sequence[RidgeTeacherExample],
    predicted: torch.Tensor,
    tasks: dict[str, TaskData],
) -> torch.Tensor:
    if args.protected_demotion_weight <= 0.0:
        return predicted.sum() * 0.0
    losses = []
    temperature = max(float(args.boundary_temperature), 1.0e-6)
    margin = float(args.protected_demotion_margin)
    for row_index, example in enumerate(examples):
        if example.protected_doc_indices.size == 0:
            continue
        task = tasks[example.dataset]
        protected_docs = torch.tensor(
            task.doc_p1[example.protected_doc_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        floors = torch.tensor(
            example.protected_score_floors,
            dtype=torch.float32,
            device=predicted.device,
        )
        scores = protected_docs @ predicted[row_index]
        deficits = floors + margin - scores
        losses.append(temperature * F.softplus(deficits / temperature).mean())
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def challenger_ceiling_loss(
    *,
    args: argparse.Namespace,
    examples: Sequence[RidgeTeacherExample],
    predicted: torch.Tensor,
    tasks: dict[str, TaskData],
) -> torch.Tensor:
    if args.challenger_ceiling_weight <= 0.0:
        return predicted.sum() * 0.0
    losses = []
    temperature = max(float(args.boundary_temperature), 1.0e-6)
    margin = float(args.challenger_ceiling_margin)
    for row_index, example in enumerate(examples):
        if example.challenger_ceiling_indices.size == 0:
            continue
        task = tasks[example.dataset]
        challenger_docs = torch.tensor(
            task.doc_p1[example.challenger_ceiling_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        ceilings = torch.tensor(
            example.challenger_score_ceilings,
            dtype=torch.float32,
            device=predicted.device,
        )
        scores = challenger_docs @ predicted[row_index]
        excess = scores - ceilings - margin
        losses.append(temperature * F.softplus(excess / temperature).mean())
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def listwise_membership_loss(
    *,
    args: argparse.Namespace,
    examples: Sequence[RidgeTeacherExample],
    predicted: torch.Tensor,
    tasks: dict[str, TaskData],
) -> torch.Tensor:
    if args.listwise_membership_weight <= 0.0:
        return predicted.sum() * 0.0
    losses = []
    temperature = max(float(args.boundary_temperature), 1.0e-6)
    slack = float(args.listwise_membership_margin_slack)
    extra_margin = float(args.listwise_membership_extra_margin)
    for row_index, example in enumerate(examples):
        if (
            example.protected_doc_indices.size == 0
            or example.challenger_ceiling_indices.size == 0
        ):
            continue
        task = tasks[example.dataset]
        protected_docs = torch.tensor(
            task.doc_p1[example.protected_doc_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        challenger_docs = torch.tensor(
            task.doc_p1[example.challenger_ceiling_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        protected_floors = torch.tensor(
            example.protected_score_floors,
            dtype=torch.float32,
            device=predicted.device,
        )
        challenger_ceilings = torch.tensor(
            example.challenger_score_ceilings,
            dtype=torch.float32,
            device=predicted.device,
        )
        baseline_protected_floor = -temperature * torch.logsumexp(
            -protected_floors / temperature,
            dim=0,
        )
        baseline_challenger_ceiling = temperature * torch.logsumexp(
            challenger_ceilings / temperature,
            dim=0,
        )
        target_margin = (
            baseline_protected_floor - baseline_challenger_ceiling - slack
        )
        if args.listwise_membership_clamp_target:
            target_margin = torch.clamp(target_margin, min=0.0)
        target_margin = target_margin + extra_margin
        protected_scores = protected_docs @ predicted[row_index]
        challenger_scores = challenger_docs @ predicted[row_index]
        protected_floor = -temperature * torch.logsumexp(
            -protected_scores / temperature,
            dim=0,
        )
        challenger_ceiling = temperature * torch.logsumexp(
            challenger_scores / temperature,
            dim=0,
        )
        predicted_margin = protected_floor - challenger_ceiling
        losses.append(
            temperature * F.softplus(
                (target_margin - predicted_margin) / temperature,
            )
        )
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def swap_preservation_loss(
    *,
    args: argparse.Namespace,
    examples: Sequence[RidgeTeacherExample],
    predicted: torch.Tensor,
    tasks: dict[str, TaskData],
) -> torch.Tensor:
    if args.swap_preservation_weight <= 0.0:
        return predicted.sum() * 0.0
    losses = []
    temperature = max(float(args.boundary_temperature), 1.0e-6)
    for row_index, example in enumerate(examples):
        if example.swap_positive_indices.size == 0:
            continue
        task = tasks[example.dataset]
        positives = torch.tensor(
            task.doc_p1[example.swap_positive_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        negatives = torch.tensor(
            task.doc_p1[example.swap_negative_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        targets = torch.tensor(
            example.swap_margin_targets,
            dtype=torch.float32,
            device=predicted.device,
        )
        margins = (positives @ predicted[row_index]) - (
            negatives @ predicted[row_index]
        )
        losses.append(
            temperature * F.softplus((targets - margins) / temperature).mean()
        )
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def top100_boundary_replay_loss(
    *,
    args: argparse.Namespace,
    examples: Sequence[RidgeTeacherExample],
    predicted: torch.Tensor,
    tasks: dict[str, TaskData],
) -> torch.Tensor:
    if args.top100_boundary_replay_weight <= 0.0:
        return predicted.sum() * 0.0
    losses = []
    temperature = max(float(args.boundary_temperature), 1.0e-6)
    for row_index, example in enumerate(examples):
        if example.top100_boundary_positive_indices.size == 0:
            continue
        task = tasks[example.dataset]
        positives = torch.tensor(
            task.doc_p1[example.top100_boundary_positive_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        negatives = torch.tensor(
            task.doc_p1[example.top100_boundary_negative_indices],
            dtype=torch.float32,
            device=predicted.device,
        )
        targets = torch.tensor(
            example.top100_boundary_margin_targets,
            dtype=torch.float32,
            device=predicted.device,
        )
        margins = (positives @ predicted[row_index]) - (
            negatives @ predicted[row_index]
        )
        losses.append(
            temperature * F.softplus((targets - margins) / temperature).mean()
        )
    if not losses:
        return predicted.sum() * 0.0
    return torch.stack(losses).mean()


def tensor_teacher_batch(
    *,
    batch_examples: Sequence[RidgeTeacherExample],
    device: torch.device,
    tasks: dict[str, TaskData],
) -> dict[str, torch.Tensor]:
    roots = []
    p1_queries = []
    targets = []
    for example in batch_examples:
        task = tasks[example.dataset]
        roots.append(task.query_root[example.query_index])
        p1_queries.append(task.query_p1[example.query_index])
        targets.append(example.teacher_query)
    return {
        'query_p1': torch.tensor(
            np.asarray(p1_queries, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        ),
        'query_root': torch.tensor(
            np.asarray(roots, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        ),
        'query_target': torch.tensor(
            np.asarray(targets, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        ),
    }


def train_batch_loss(
    *,
    args: argparse.Namespace,
    batch: dict[str, torch.Tensor],
    batch_examples: Sequence[RidgeTeacherExample],
    compiler: torch.nn.Module,
    tasks: dict[str, TaskData],
) -> dict[str, torch.Tensor]:
    predicted = forward_compiler(
        compiler,
        batch['query_root'],
        batch['query_p1'],
    )
    teacher = compiler_losses(
        args=args,
        predicted=predicted,
        root=batch['query_root'],
        target=batch['query_target'],
    )
    score_fit = score_fit_loss(
        examples=batch_examples,
        predicted=predicted,
        tasks=tasks,
    )
    boundary = boundary_preservation_loss(
        args=args,
        examples=batch_examples,
        predicted=predicted,
        tasks=tasks,
    )
    protected = protected_demotion_loss(
        args=args,
        examples=batch_examples,
        predicted=predicted,
        tasks=tasks,
    )
    challenger = challenger_ceiling_loss(
        args=args,
        examples=batch_examples,
        predicted=predicted,
        tasks=tasks,
    )
    listwise = listwise_membership_loss(
        args=args,
        examples=batch_examples,
        predicted=predicted,
        tasks=tasks,
    )
    swap = swap_preservation_loss(
        args=args,
        examples=batch_examples,
        predicted=predicted,
        tasks=tasks,
    )
    top100_boundary = top100_boundary_replay_loss(
        args=args,
        examples=batch_examples,
        predicted=predicted,
        tasks=tasks,
    )
    regularizer = delta_l2(compiler)
    loss = (
        args.teacher_weight * teacher['loss']
        + args.score_fit_weight * score_fit
        + args.boundary_preservation_weight * boundary
        + args.protected_demotion_weight * protected
        + args.challenger_ceiling_weight * challenger
        + args.listwise_membership_weight * listwise
        + args.swap_preservation_weight * swap
        + args.top100_boundary_replay_weight * top100_boundary
        + args.delta_l2_weight * regularizer
    )
    return {
        'boundary': boundary,
        'challenger': challenger,
        'listwise': listwise,
        'loss': loss,
        'protected': protected,
        'regularizer': regularizer,
        'score_fit': score_fit,
        'swap': swap,
        'teacher': teacher['loss'],
        'teacher_active': teacher['active_magnitude'],
        'teacher_cosine': teacher['support_cosine'],
        'teacher_mse': teacher['support_mse'],
        'top100_boundary': top100_boundary,
    }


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
        'cub_safe': (
            deltas.get('recall_at_1000', 0.0)
            >= -args.cub_regression_tolerance
        ),
        'recall_safe': (
            deltas.get('recall_at_100', 0.0)
            >= -args.recall_regression_tolerance
        ),
        'trained_checkpoint_selected': selected_step > 0,
    }
    for k_value in parse_int_list(args.overlap_gate_k_values):
        checks[f'dense_overlap_{k_value}_safe'] = (
            deltas.get(f'dense_overlap_at_{k_value}', 0.0)
            >= -args.overlap_regression_tolerance
        )
    if args.relative_support_gate:
        tolerance = float(args.support_regression_tolerance)
        checks['active_support_not_regressed'] = (
            deltas.get('active_support_recall', 0.0) >= -tolerance
        )
        checks['support_cosine_not_regressed'] = (
            deltas.get('support_cosine', 0.0) >= -tolerance
        )
    else:
        checks['active_support_floor'] = (
            candidate.get('active_support_recall', 0.0)
            >= args.active_support_floor
        )
        checks['support_cosine_floor'] = (
            candidate.get('support_cosine', 0.0) >= args.support_cosine_floor
        )
    if 'positive_margin_rate' in boundary:
        checks['boundary_positive_margin_improved'] = (
            boundary.get('positive_margin_rate', 0.0) > 0.0
        )
    if args.swap_gate_max_dense_hit_loss_queries >= 0:
        checks['swap_dense_hit_loss_query_safe'] = (
            boundary.get('dense_hit_loss_query_count', 0.0)
            <= float(args.swap_gate_max_dense_hit_loss_queries)
        )
    failed = [key for key, value in checks.items() if not value]
    return {
        'boundary': boundary,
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
    args: argparse.Namespace,
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> tuple[float, ...]:
    deltas = metric_deltas(baseline, candidate)
    if args.checkpoint_selection_policy == 'support_floor_overlap':
        support_delta = float(deltas.get('support_cosine', 0.0))
        support_ok = (
            1.0
            if support_delta >= -args.selection_support_regression_tolerance
            else 0.0
        )
        return (
            support_ok,
            float(deltas.get('dense_overlap_at_100', 0.0)),
            float(deltas.get('dense_overlap_at_256', 0.0)),
            support_delta,
            float(deltas.get('recall_at_100', 0.0)),
        )
    return (
        float(deltas.get('dense_overlap_at_256', 0.0)),
        float(deltas.get('dense_overlap_at_100', 0.0)),
        float(deltas.get('recall_at_100', 0.0)),
        float(deltas.get('map_at_100', 0.0)),
    )


def choose_rejected_score(gate: dict[str, Any]) -> tuple[float, ...]:
    boundary = gate.get('boundary', {})
    deltas = gate.get('deltas', {})
    failed_checks = gate.get('failed_checks', [])
    loss_queries = float(boundary.get('dense_hit_loss_query_count', 1.0e9))
    lost_docs = float(boundary.get('total_lost_dense_docs', 1.0e9))
    gained_docs = float(boundary.get('total_gained_dense_docs', 0.0))
    net_delta = float(boundary.get('total_net_dense_hit_delta', 0.0))
    return (
        -loss_queries,
        -lost_docs,
        -float(len(failed_checks)),
        float(deltas.get('dense_overlap_at_100', 0.0)),
        float(deltas.get('dense_overlap_at_256', 0.0)),
        float(deltas.get('recall_at_100', 0.0)),
        float(deltas.get('map_at_100', 0.0)),
        net_delta,
        gained_docs,
    )


def split_source(
    report: dict[str, Any],
    source: str,
) -> dict[str, float]:
    return report.get('macro', {}).get(source, {})


def train(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_root = args.output_root / args.run_name
    output_root.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.rows_jsonl)
    if args.teacher_query_source == 'rows':
        tasks = load_tasks_for_rows(
            p1_atom_root=args.p1_atom_root,
            rows=rows,
            shared_root=args.shared_root,
        )
        split_keys = split_query_ids(rows)
    else:
        datasets = parse_datasets(args, rows)
        tasks = load_tasks_for_datasets(args=args, datasets=datasets)
        split_keys = all_query_split_keys(args=args, tasks=tasks)
    examples = build_ridge_teacher_examples(
        args=args,
        split_keys=split_keys,
        tasks=tasks,
    )
    if args.teacher_query_source == 'rows':
        grouped = grouped_rows(rows)
    else:
        grouped = grouped_rows(evaluation_rows_from_examples(
            examples=examples,
            tasks=tasks,
        ))
    full_grouped = (
        grouped_rows(full_evaluation_rows(tasks=tasks))
        if args.emit_full_eval else {}
    )
    example_counts = {
        split: len(items)
        for split, items in sorted(examples.items())
    }
    teacher_summary = summarize_teacher_examples(examples)
    log(f'ridge teacher examples: {example_counts}')
    if not examples.get('train'):
        raise ValueError('no train ridge teacher examples')
    dense_dims = int(next(iter(tasks.values())).doc_root.shape[1])
    device = torch.device(args.device)
    compiler = build_m654r_compiler(args, dense_dims).to(device)
    optimizer = torch.optim.AdamW(
        [param for param in compiler.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    best_state = copy.deepcopy(compiler.state_dict())
    best_epoch = 0
    best_step = 0
    best_score: tuple[float, ...] | None = None
    best_gate: dict[str, Any] | None = None
    best_rejected_epoch = 0
    best_rejected_gate: dict[str, Any] | None = None
    best_rejected_score: tuple[float, ...] | None = None
    best_rejected_state: dict[str, torch.Tensor] | None = None
    best_rejected_step = 0
    global_step = 0
    trace = []
    train_examples = examples['train']
    for epoch in range(1, args.epochs + 1):
        compiler.train()
        order = np.arange(len(train_examples), dtype=np.int64)
        np.random.default_rng(args.seed + epoch).shuffle(order)
        values: dict[str, list[float]] = defaultdict(list)
        for start in range(0, len(order), args.train_batch_size):
            global_step += 1
            selected = order[start:start + args.train_batch_size]
            batch_examples = [train_examples[int(index)] for index in selected]
            batch = tensor_teacher_batch(
                batch_examples=batch_examples,
                device=device,
                tasks=tasks,
            )
            losses = train_batch_loss(
                args=args,
                batch=batch,
                batch_examples=batch_examples,
                compiler=compiler,
                tasks=tasks,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(compiler.parameters(), 1.0)
            optimizer.step()
            for key, value in losses.items():
                values[key].append(float(value.detach().cpu()))
            if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                break
        dev_eval, _ = evaluate_ranking_split_local(
            args=args,
            compiler=compiler,
            device=device,
            rows_by_dataset=grouped.get('dev', {}),
            split='dev',
            tasks=tasks,
        )
        baseline = split_source(dev_eval, 'p1_native')
        candidate = split_source(dev_eval, args.candidate_source_name)
        dev_boundary = {}
        if args.swap_gate_max_dense_hit_loss_queries >= 0:
            dev_boundary = evaluate_swap_summary_local(
                args=args,
                compiler=compiler,
                device=device,
                rows_by_dataset=grouped.get('dev', {}),
                tasks=tasks,
            )
        gate = gate_decision(
            args=args,
            baseline=baseline,
            boundary=dev_boundary,
            candidate=candidate,
            selected_epoch=epoch,
            selected_step=global_step,
        )
        score = choose_score(
            args=args,
            baseline=baseline,
            candidate=candidate,
        )
        if (
            gate['status'] == 'dense_equivalence_gate_passed'
            and (best_score is None or score > best_score)
        ):
            best_state = copy.deepcopy(compiler.state_dict())
            best_epoch = epoch
            best_step = global_step
            best_score = score
            best_gate = gate
        elif args.select_best_rejected_checkpoint:
            rejected_score = choose_rejected_score(gate)
            if (
                best_rejected_score is None
                or rejected_score > best_rejected_score
            ):
                best_rejected_state = copy.deepcopy(compiler.state_dict())
                best_rejected_epoch = epoch
                best_rejected_gate = gate
                best_rejected_score = rejected_score
                best_rejected_step = global_step
        trace.append({
            'dev_baseline': baseline,
            'dev_boundary': dev_boundary,
            'dev_candidate': candidate,
            'dev_gate': gate,
            'dev_selection_score': list(score),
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
    selected_rejected_checkpoint = False
    if (
        best_step == 0
        and args.select_best_rejected_checkpoint
        and best_rejected_state is not None
    ):
        best_state = best_rejected_state
        best_epoch = best_rejected_epoch
        best_gate = best_rejected_gate
        best_step = best_rejected_step
        selected_rejected_checkpoint = True
    compiler.load_state_dict(best_state)
    split_reports = {}
    split_boundaries = {}
    query_rows = []
    for split in ('dev', 'test'):
        report, split_query_rows = evaluate_ranking_split_local(
            args=args,
            compiler=compiler,
            device=device,
            rows_by_dataset=grouped.get(split, {}),
            split=split,
            tasks=tasks,
        )
        split_reports[split] = report
        query_rows.extend(split_query_rows)
        if args.swap_gate_max_dense_hit_loss_queries >= 0:
            split_boundaries[split] = evaluate_swap_summary_local(
                args=args,
                compiler=compiler,
                device=device,
                rows_by_dataset=grouped.get(split, {}),
                tasks=tasks,
            )
    if args.emit_full_eval:
        report, split_query_rows = evaluate_ranking_split_local(
            args=args,
            compiler=compiler,
            device=device,
            rows_by_dataset=full_grouped.get('full', {}),
            split='full',
            tasks=tasks,
        )
        split_reports['full'] = report
        query_rows.extend(split_query_rows)
        if args.swap_gate_max_dense_hit_loss_queries >= 0:
            split_boundaries['full'] = evaluate_swap_summary_local(
                args=args,
                compiler=compiler,
                device=device,
                rows_by_dataset=full_grouped.get('full', {}),
                tasks=tasks,
            )
    test_baseline = split_source(split_reports['test'], 'p1_native')
    test_candidate = split_source(
        split_reports['test'],
        args.candidate_source_name,
    )
    decision = gate_decision(
        args=args,
        baseline=test_baseline,
        boundary=split_boundaries.get('test', {}),
        candidate=test_candidate,
        selected_epoch=best_epoch,
        selected_step=best_step,
    )
    if selected_rejected_checkpoint:
        decision['checks']['dev_gate_passed_for_selected_checkpoint'] = False
        if 'dev_gate_passed_for_selected_checkpoint' not in decision[
            'failed_checks'
        ]:
            decision['failed_checks'].append(
                'dev_gate_passed_for_selected_checkpoint',
            )
        decision['status'] = 'dense_equivalence_gate_failed'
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
        'config': serializable_config(args),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'example_counts': example_counts,
        'schema': args.schema_name,
        'split_boundaries': split_boundaries,
        'splits': split_reports,
        'tasks': sorted(tasks),
        'teacher_summary': teacher_summary,
        'trace': trace,
        'training': {
            'best_epoch': best_epoch,
            'best_gate': best_gate,
            'best_global_step': best_step,
            'best_score': list(best_score)
            if best_score is not None else None,
            'best_rejected_epoch': best_rejected_epoch,
            'best_rejected_gate': best_rejected_gate,
            'best_rejected_global_step': best_rejected_step,
            'best_rejected_score': list(best_rejected_score)
            if best_rejected_score is not None else None,
            'global_steps': global_step,
            'selected_rejected_checkpoint': selected_rejected_checkpoint,
            'selected_trained_checkpoint': best_step > 0,
        },
    }
    write_json(output_root / f'{args.run_name}.json', payload)
    render_report(
        output_root / f'{args.run_name}.md',
        payload=payload,
    )
    render_report(
        args.report_root / args.report_name,
        payload=payload,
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
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def metric_table(macro: dict[str, dict[str, float]]) -> list[str]:
    rows = [
        '| Source | CUB | O@10 | O@50 | O@100 | O@256 | NDCG@10 | MAP@100 | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(macro.items()):
        rows.append(
            f"| `{source}` | {fmt(row.get('recall_at_1000'))} | "
            f"{fmt(row.get('dense_overlap_at_10'))} | "
            f"{fmt(row.get('dense_overlap_at_50'))} | "
            f"{fmt(row.get('dense_overlap_at_100'))} | "
            f"{fmt(row.get('dense_overlap_at_256'))} | "
            f"{fmt(row.get('ndcg_at_10'))} | "
            f"{fmt(row.get('map_at_100'))} | "
            f"{fmt(row.get('recall_at_100'))} | "
            f"{fmt(row.get('mrr_at_20'))} |"
        )
    return rows


def split_delta_payload(
    *,
    payload: dict[str, Any],
    split: str,
) -> dict[str, float]:
    config = payload.get('config', {})
    candidate_source = str(config.get('candidate_source_name', ''))
    macro = payload.get('splits', {}).get(split, {}).get('macro', {})
    baseline = macro.get('p1_native', {})
    candidate = macro.get(candidate_source, {})
    if not baseline or not candidate:
        return {}
    return metric_deltas(baseline, candidate)


def render_report(path: Path, *, payload: dict[str, Any]) -> None:
    decision = payload['decision']
    deltas = decision.get('deltas', {})
    config = payload.get('config', {})
    lines = [
        f"# {config.get('report_title', 'M654R Ridge-Teacher Query Compiler')}",
        '',
        f"Status: `{decision['status']}`",
        '',
        'This run trains the query-side compiler to distill an M653G-style',
        'ridge teacher.  It freezes document postings and uses no BM25,',
        'reranker, learned gate, or qrels-driven loss.  Qrels are used only',
        'for held-out metric reporting.',
        '',
        '## Example Counts',
        '',
        '```json',
        json.dumps(payload['example_counts'], indent=2, sort_keys=True),
        '```',
        '',
        '## Teacher Summary',
        '',
        '```json',
        json.dumps(payload.get('teacher_summary', {}), indent=2, sort_keys=True),
        '```',
        '',
        '## Test Macro',
        '',
        *metric_table(payload['splits']['test']['macro']),
        '',
        '## Test Deltas vs P1',
        '',
        '```json',
        json.dumps(deltas, indent=2, sort_keys=True),
        '```',
        '',
    ]
    if 'full' in payload.get('splits', {}):
        lines.extend([
            '## Full Macro',
            '',
            *metric_table(payload['splits']['full']['macro']),
            '',
            '## Full Deltas vs P1',
            '',
            '```json',
            json.dumps(
                split_delta_payload(payload=payload, split='full'),
                indent=2,
                sort_keys=True,
            ),
            '```',
            '',
        ])
    lines.extend([
        '## Split Boundary Summaries',
        '',
        '```json',
        json.dumps(payload.get('split_boundaries', {}),
                   indent=2, sort_keys=True),
        '```',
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
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def conclusion(payload: dict[str, Any]) -> str:
    policy = payload.get('config', {}).get('teacher_policy', 'ridge')
    if payload['decision']['status'] == 'dense_equivalence_gate_passed':
        return (
            f'The {policy} teacher compiler passed the canary first-stage gate.  '
            'Replay this checkpoint on full shared15 before promotion.'
        )
    return (
        f'The {policy} teacher compiler did not pass the canary first-stage gate.  '
        'This means the M653G oracle capacity has not yet transferred into '
        'the current global compiler architecture.'
    )


def main() -> int:
    train(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
