#!/usr/bin/env python3
"""M549U frozen-root output compiler smoke.

M549U.1 validated that the official PPLX SentenceTransformer/int8/nooverride
root matches the materialized M549 dense rows.  This script isolates the next
question:

    frozen dense root rows -> trainable compiler -> M549 tail768 support

No raw tokenizer path, queries-as-training-input, qrels, BM25, or ranking loss
is used.  Queries are evaluation-only so the gate can catch a compiler that
fits document rows but changes query/doc score geometry.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    write_json,
)
from research_sae_m505_model_side_compression_probe import (
    centered_pearson,
    topk_overlap,
)
from research_sae_m526_corpus_posting_teacher_fit import (
    M549_TAIL_GAMMA,
    M549_TAIL_IDENTITY_DIMS,
    active_recall,
    l2_normalize,
    m549_tail768_support_target,
    sign_accuracy_on_target_active,
    signed_active_recall,
    target_active_indices,
)
from research_sae_m536_overcomplete_corpus_product_distill import (
    support_kl_numpy,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m549u-official-root-compiler')
DEFAULT_TASKS = ','.join((
    'ArguAna',
    'CQADupstackGamingRetrieval',
    'CQADupstackUnixRetrieval',
    'ClimateFEVERHardNegatives',
    'FEVERHardNegatives',
    'FiQA2018',
    'HotpotQAHardNegatives',
    'SCIDOCS',
    'TRECCOVID',
    'Touche2020Retrieval.v3',
))


@dataclass(frozen=True)
class RootTask:
    doc_eval_indices: np.ndarray
    doc_root: np.ndarray
    doc_support: np.ndarray
    query_eval_indices: np.ndarray
    query_root: np.ndarray
    query_support: np.ndarray
    task: str
    train_indices: np.ndarray


class RootDataset(Dataset[tuple[np.ndarray, np.ndarray]]):
    def __init__(self, pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> None:
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return self.pairs[index]


class TailPowerCompiler(nn.Module):
    """Learn the M549 tail power while preserving root top-|value| coordinates."""

    def __init__(
        self,
        *,
        identity_dims: int,
        init_gamma: float,
        learn_gamma: bool,
    ) -> None:
        super().__init__()
        if init_gamma <= 0.0:
            raise ValueError('init_gamma must be positive')
        self.identity_dims = int(identity_dims)
        self.log_gamma = nn.Parameter(
            torch.tensor(math.log(init_gamma), dtype=torch.float32),
        )
        self.log_gamma.requires_grad = bool(learn_gamma)

    def forward(self, dense: torch.Tensor) -> torch.Tensor:
        root = F.normalize(dense.float(), dim=1, eps=1.0e-12)
        gamma = torch.exp(self.log_gamma).clamp(0.01, 100.0)
        transformed = root.sign() * root.abs().clamp_min(1.0e-12).pow(gamma)
        if 0 < self.identity_dims < root.shape[1]:
            indices = torch.topk(
                root.abs(),
                k=self.identity_dims,
                dim=1,
            ).indices
            transformed = transformed.scatter(1, indices, root.gather(1, indices))
        elif self.identity_dims >= root.shape[1]:
            transformed = root
        return F.normalize(transformed, dim=1, eps=1.0e-12)


class ActiveLockedTailPowerCompiler(nn.Module):
    """Tail-power compiler that locks canonical M549 active membership.

    The trainable gamma can improve support fit, but the output top-active set
    is anchored to the canonical M549 transform computed from the same root.
    This tests an active-preserving-by-construction head without BM25, qrels,
    or candidate-set losses.
    """

    def __init__(
        self,
        *,
        active_dims: int,
        identity_dims: int,
        init_gamma: float,
        learn_gamma: bool,
        lock_margin: float,
        target_gamma: float,
    ) -> None:
        super().__init__()
        if init_gamma <= 0.0:
            raise ValueError('init_gamma must be positive')
        self.active_dims = int(active_dims)
        self.identity_dims = int(identity_dims)
        self.lock_margin = float(lock_margin)
        self.target_gamma = float(target_gamma)
        self.log_gamma = nn.Parameter(
            torch.tensor(math.log(init_gamma), dtype=torch.float32),
        )
        self.log_gamma.requires_grad = bool(learn_gamma)

    def _numpy_masks(self, root: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        root_np = root.detach().cpu().numpy().astype(np.float32, copy=False)
        identity_count = min(self.identity_dims, root_np.shape[1])
        if identity_count <= 0 or identity_count >= root_np.shape[1]:
            identity = np.tile(
                np.arange(root_np.shape[1]),
                (root_np.shape[0], 1),
            )
        else:
            identity = np.argpartition(
                np.abs(root_np),
                -identity_count,
                axis=1,
            )[:, -identity_count:]
        target = m549_tail768_support_target(root_np)
        active = target_active_indices(target, self.active_dims)
        return (
            torch.as_tensor(identity, dtype=torch.long, device=root.device),
            torch.as_tensor(active, dtype=torch.long, device=root.device),
        )

    def _tail_power(
        self,
        root: torch.Tensor,
        gamma: torch.Tensor,
        identity_indices: torch.Tensor,
    ) -> torch.Tensor:
        transformed = root.sign() * root.abs().clamp_min(1.0e-12).pow(gamma)
        if identity_indices.shape[1] >= root.shape[1]:
            transformed = root
        elif identity_indices.shape[1] > 0:
            transformed = transformed.scatter(
                1,
                identity_indices,
                root.gather(1, identity_indices),
            )
        return transformed

    def forward(self, dense: torch.Tensor) -> torch.Tensor:
        root = F.normalize(dense.float(), dim=1, eps=1.0e-12)
        identity_indices, active_indices = self._numpy_masks(root)
        gamma = torch.exp(self.log_gamma).clamp(0.01, 100.0)
        transformed = self._tail_power(root, gamma, identity_indices)
        if 0 < self.active_dims < root.shape[1]:
            active_mask = torch.zeros_like(transformed, dtype=torch.bool)
            active_mask = active_mask.scatter(1, active_indices, True)
            inactive_abs = transformed.abs().masked_fill(active_mask, 0.0)
            inactive_ceiling = inactive_abs.amax(dim=1, keepdim=True)
            active_abs = transformed.abs().gather(1, active_indices)
            margin = max(0.0, self.lock_margin)
            offsets = torch.linspace(
                self.active_dims,
                1,
                steps=self.active_dims,
                dtype=transformed.dtype,
                device=transformed.device,
            )
            offsets = offsets.unsqueeze(0) * max(margin, 1.0e-8)
            locked_floor = inactive_ceiling + margin + offsets
            locked_abs = torch.maximum(active_abs, locked_floor)
            active_sign = transformed.gather(1, active_indices).sign()
            active_sign = torch.where(
                active_sign == 0.0,
                root.gather(1, active_indices).sign(),
                active_sign,
            )
            locked_values = active_sign * locked_abs
            transformed = transformed.scatter(1, active_indices, locked_values)
        return F.normalize(transformed, dim=1, eps=1.0e-12)


class ActiveLockedBucketScaleCompiler(ActiveLockedTailPowerCompiler):
    """Active-locked tail compiler with trainable rank-bucket mass scales."""

    def __init__(
        self,
        *,
        active_dims: int,
        bucket_count: int,
        bucket_scale_limit: float,
        identity_dims: int,
        init_gamma: float,
        learn_gamma: bool,
        lock_margin: float,
        target_gamma: float,
    ) -> None:
        super().__init__(
            active_dims=active_dims,
            identity_dims=identity_dims,
            init_gamma=init_gamma,
            learn_gamma=learn_gamma,
            lock_margin=lock_margin,
            target_gamma=target_gamma,
        )
        if bucket_count <= 0:
            raise ValueError('bucket_count must be positive')
        self.bucket_count = int(bucket_count)
        self.bucket_scale_limit = float(bucket_scale_limit)
        self.log_bucket_scales = nn.Parameter(
            torch.zeros(self.bucket_count, dtype=torch.float32),
        )

    def _rank_bucket_indices(self, root: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(root.abs(), dim=1, descending=True)
        positions = torch.empty_like(order)
        ranks = torch.arange(root.shape[1], device=root.device)
        positions.scatter_(1, order, ranks.unsqueeze(0).expand_as(order))
        buckets = positions * self.bucket_count // root.shape[1]
        return buckets.clamp_(0, self.bucket_count - 1)

    def _tail_power(
        self,
        root: torch.Tensor,
        gamma: torch.Tensor,
        identity_indices: torch.Tensor,
    ) -> torch.Tensor:
        base = root.sign() * root.abs().clamp_min(1.0e-12).pow(gamma)
        limit = max(0.0, self.bucket_scale_limit)
        scales = torch.exp(torch.clamp(
            self.log_bucket_scales,
            min=-limit,
            max=limit,
        ))
        bucket_indices = self._rank_bucket_indices(root)
        transformed = base * scales[bucket_indices]
        if identity_indices.shape[1] >= root.shape[1]:
            transformed = root
        elif identity_indices.shape[1] > 0:
            transformed = transformed.scatter(
                1,
                identity_indices,
                root.gather(1, identity_indices),
            )
        return transformed


class ActiveLockedBucketDeltaCompiler(ActiveLockedBucketScaleCompiler):
    """Bucket compiler plus a low-rank residual before active locking."""

    def __init__(
        self,
        *,
        active_dims: int,
        bucket_count: int,
        bucket_scale_limit: float,
        delta_rank: int,
        delta_scale: float,
        dense_dims: int,
        identity_dims: int,
        init_gamma: float,
        learn_gamma: bool,
        lock_margin: float,
        target_gamma: float,
    ) -> None:
        super().__init__(
            active_dims=active_dims,
            bucket_count=bucket_count,
            bucket_scale_limit=bucket_scale_limit,
            identity_dims=identity_dims,
            init_gamma=init_gamma,
            learn_gamma=learn_gamma,
            lock_margin=lock_margin,
            target_gamma=target_gamma,
        )
        self.delta_rank = int(max(0, delta_rank))
        self.delta_scale = float(delta_scale)
        if self.delta_rank > 0:
            self.delta_in = nn.Parameter(
                torch.empty(dense_dims, self.delta_rank, dtype=torch.float32),
            )
            self.delta_out = nn.Parameter(
                torch.zeros(self.delta_rank, dense_dims, dtype=torch.float32),
            )
            nn.init.normal_(self.delta_in, mean=0.0, std=0.02)
        else:
            self.register_parameter('delta_in', None)
            self.register_parameter('delta_out', None)

    def _tail_power(
        self,
        root: torch.Tensor,
        gamma: torch.Tensor,
        identity_indices: torch.Tensor,
    ) -> torch.Tensor:
        transformed = super()._tail_power(root, gamma, identity_indices)
        if self.delta_rank > 0:
            residual = (root @ self.delta_in) @ self.delta_out
            transformed = transformed + self.delta_scale * residual
            if identity_indices.shape[1] >= root.shape[1]:
                transformed = root
            elif identity_indices.shape[1] > 0:
                transformed = transformed.scatter(
                    1,
                    identity_indices,
                    root.gather(1, identity_indices),
                )
        return transformed


class DeltaCompiler(nn.Module):
    """Small residual compiler for probing whether more freedom helps."""

    def __init__(
        self,
        *,
        dense_dims: int,
        hidden_dims: int,
        delta_scale: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.delta_scale = float(delta_scale)
        if hidden_dims > 0:
            self.net = nn.Sequential(
                nn.LayerNorm(dense_dims),
                nn.Dropout(dropout),
                nn.Linear(dense_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Dropout(dropout),
                nn.Linear(hidden_dims, dense_dims, bias=False),
            )
            with torch.no_grad():
                self.net[-1].weight.zero_()
        else:
            self.net = nn.Linear(dense_dims, dense_dims, bias=False)
            with torch.no_grad():
                self.net.weight.zero_()

    def forward(self, dense: torch.Tensor) -> torch.Tensor:
        root = F.normalize(dense.float(), dim=1, eps=1.0e-12)
        support = root + self.delta_scale * self.net(root)
        return F.normalize(support, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a compiler on official/materialized M549 root rows.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument(
        '--compiler-mode',
        choices=(
            'tail_power',
            'active_locked_tail_power',
            'active_locked_bucket_scale',
            'active_locked_bucket_delta',
            'delta',
        ),
        default='tail_power',
    )
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--active-tie-tolerance', type=float, default=1.0e-6)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--tail-identity-dims', type=int,
                        default=M549_TAIL_IDENTITY_DIMS)
    parser.add_argument('--init-gamma', type=float, default=M549_TAIL_GAMMA)
    parser.add_argument('--learn-gamma',
                        action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--delta-hidden-dims', type=int, default=0)
    parser.add_argument('--delta-scale', type=float, default=0.1)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=20000)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--eval-query-rows', type=int, default=128)
    parser.add_argument('--train-batch-size', type=int, default=256)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--max-train-steps', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=2.0e-2)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--support-cosine-weight', type=float, default=2.0)
    parser.add_argument('--support-mse-weight', type=float, default=0.5)
    parser.add_argument('--soft-support-kl-weight', type=float, default=0.5)
    parser.add_argument('--active-magnitude-weight', type=float, default=1.0)
    parser.add_argument('--active-margin-weight', type=float, default=0.0)
    parser.add_argument('--active-margin', type=float, default=0.0)
    parser.add_argument('--active-lock-margin', type=float, default=1.0e-8)
    parser.add_argument('--active-bucket-count', type=int, default=8)
    parser.add_argument('--bucket-scale-limit', type=float, default=0.2)
    parser.add_argument('--inactive-weight', type=float, default=0.01)
    parser.add_argument('--root-head-preservation-weight', type=float,
                        default=0.0)
    parser.add_argument('--root-head-preservation-top-k-values',
                        default='20,50')
    parser.add_argument('--dense-tail-false-head-weight', type=float,
                        default=0.0)
    parser.add_argument('--dense-tail-false-head-margin', type=float,
                        default=0.0)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--selection-top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=5499)
    parser.add_argument('--top-k-values', default='10,50,100')
    parser.add_argument('--json-name',
                        default='m549u_official_root_compiler.json')
    parser.add_argument('--report-name',
                        default='m549u_official_root_compiler.md')
    parser.add_argument('--checkpoint-name',
                        default='m549u_official_root_compiler.pt')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    return [int(item) for item in parse_csv(raw)]


def log(message: str) -> None:
    print(f'[m549u-compiler] {message}', flush=True)


def sample_indices(count: int, *, limit: int, seed: int) -> np.ndarray:
    if limit <= 0 or limit >= count:
        return np.arange(count, dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected = rng.choice(count, size=limit, replace=False)
    return np.asarray(sorted(selected.tolist()), dtype=np.int64)


def split_train_eval(
    count: int,
    *,
    eval_limit: int,
    seed: int,
    train_limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(count, dtype=np.int64)
    rng.shuffle(indices)
    train_count = count if train_limit <= 0 else min(count, train_limit)
    train = np.asarray(sorted(indices[:train_count].tolist()), dtype=np.int64)
    remaining = indices[train_count:]
    if len(remaining) == 0:
        remaining = indices[:min(count, max(1, eval_limit))]
    eval_count = len(remaining) if eval_limit <= 0 else min(len(remaining), eval_limit)
    eval_indices = np.asarray(
        sorted(remaining[:eval_count].tolist()),
        dtype=np.int64,
    )
    return train, eval_indices


def load_tasks(args: argparse.Namespace) -> list[RootTask]:
    tasks = []
    for task in parse_csv(args.tasks):
        task_root = args.shared_root / task
        if not task_root.exists():
            raise FileNotFoundError(f'missing task root: {task_root}')
        log(f'load {task}')
        docs = load_matrix_rows(task_root / 'documents.jsonl')
        queries = load_matrix_rows(task_root / 'queries.jsonl')
        doc_root = l2_normalize(docs.matrix)
        query_root = l2_normalize(queries.matrix)
        doc_support = m549_tail768_support_target(doc_root)
        query_support = m549_tail768_support_target(query_root)
        seed_base = args.seed + sum(ord(ch) for ch in task)
        train_indices, eval_doc_indices = split_train_eval(
            len(docs.ids),
            eval_limit=args.eval_doc_rows,
            seed=seed_base,
            train_limit=args.max_doc_rows_per_task,
        )
        eval_query_indices = sample_indices(
            len(queries.ids),
            limit=args.eval_query_rows,
            seed=seed_base + 17,
        )
        tasks.append(RootTask(
            doc_eval_indices=eval_doc_indices,
            doc_root=doc_root,
            doc_support=doc_support,
            query_eval_indices=eval_query_indices,
            query_root=query_root,
            query_support=query_support,
            task=task,
            train_indices=train_indices,
        ))
    return tasks


def build_rows(tasks: Sequence[RootTask]) -> list[tuple[np.ndarray, np.ndarray]]:
    rows = []
    for task in tasks:
        for index in task.train_indices.tolist():
            rows.append((
                task.doc_root[int(index)].astype(np.float32, copy=True),
                task.doc_support[int(index)].astype(np.float32, copy=True),
            ))
    return rows


def collate_rows(
    rows: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[torch.Tensor, torch.Tensor]:
    root = np.asarray([row[0] for row in rows], dtype=np.float32)
    support = np.asarray([row[1] for row in rows], dtype=np.float32)
    return torch.tensor(root), torch.tensor(support)


def active_mask(values: torch.Tensor, count: int) -> torch.Tensor:
    if count <= 0 or count >= values.shape[1]:
        return torch.ones_like(values)
    indices = torch.topk(values.abs(), k=count, dim=1).indices
    return torch.zeros_like(values).scatter(1, indices, 1.0)


def soft_support_kl(
    *,
    predicted: torch.Tensor,
    support_prefix: int,
    target: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    mask = active_mask(target, support_prefix)
    target_logits = target.abs() / max(temperature, 1.0e-6)
    target_logits = target_logits.masked_fill(~mask.bool(), -1.0e9)
    target_probs = F.softmax(target_logits, dim=1).detach()
    pred_log_probs = F.log_softmax(
        predicted.abs() / max(temperature, 1.0e-6),
        dim=1,
    )
    return F.kl_div(pred_log_probs, target_probs, reduction='batchmean')


def active_margin_loss(
    *,
    active: torch.Tensor,
    margin: float,
    predicted: torch.Tensor,
) -> torch.Tensor:
    if active.numel() == 0:
        return predicted.new_tensor(0.0)
    pred_abs = predicted.abs()
    active_bool = active.bool()
    inactive_bool = ~active_bool
    if not torch.any(inactive_bool):
        return predicted.new_tensor(0.0)
    active_floor = pred_abs.masked_fill(inactive_bool, float('inf')).amin(dim=1)
    inactive_ceiling = pred_abs.masked_fill(active_bool, 0.0).amax(dim=1)
    return F.relu(inactive_ceiling + margin - active_floor).mean()


def masked_cosine_loss(
    *,
    mask: torch.Tensor,
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    mask = mask.float()
    pred_masked = predicted * mask
    target_masked = target * mask
    numerator = torch.sum(pred_masked * target_masked, dim=1)
    pred_norm = torch.sqrt(torch.sum(pred_masked ** 2, dim=1) + 1.0e-12)
    target_norm = torch.sqrt(torch.sum(target_masked ** 2, dim=1) + 1.0e-12)
    return 1.0 - torch.mean(numerator / (pred_norm * target_norm))


def root_head_preservation_loss(
    *,
    predicted: torch.Tensor,
    root: torch.Tensor,
    top_k_values: Sequence[int],
) -> torch.Tensor:
    losses = []
    for top_k in top_k_values:
        if top_k <= 0:
            continue
        mask = active_mask(root, top_k)
        losses.append(masked_cosine_loss(
            mask=mask,
            predicted=predicted,
            target=root,
        ))
    if not losses:
        return predicted.new_tensor(0.0)
    return torch.stack(losses).mean()


def dense_tail_false_head_loss(
    *,
    active_dims: int,
    margin: float,
    predicted: torch.Tensor,
    root: torch.Tensor,
    support_prefix: int,
    target: torch.Tensor,
) -> torch.Tensor:
    root_support = active_mask(root, support_prefix).bool()
    target_active = active_mask(target, active_dims).bool()
    predicted_active = active_mask(predicted.detach(), active_dims).bool()
    dense_tail = root_support & ~target_active
    false_head = predicted_active & ~root_support
    predicted_abs = predicted.abs()
    dense_tail_peak = predicted_abs.masked_fill(~dense_tail, 0.0).amax(dim=1)
    false_head_peak = predicted_abs.masked_fill(~false_head, 0.0).amax(dim=1)
    return F.relu(false_head_peak + margin - dense_tail_peak).mean()


def compiler_losses(
    *,
    args: argparse.Namespace,
    predicted: torch.Tensor,
    root: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    root_norm = F.normalize(root, dim=1, eps=1.0e-12)
    pred_norm = F.normalize(predicted, dim=1, eps=1.0e-12)
    target_norm = F.normalize(target, dim=1, eps=1.0e-12)
    support_cosine = 1.0 - torch.sum(pred_norm * target_norm, dim=1).mean()
    support_mse = F.mse_loss(pred_norm, target_norm)
    active = active_mask(target_norm, args.active_dims)
    support = active_mask(target_norm, args.support_prefix)
    active_magnitude = F.mse_loss(pred_norm * active, target_norm * active)
    active_margin = active_margin_loss(
        active=active,
        margin=args.active_margin,
        predicted=pred_norm,
    )
    inactive = torch.mean((pred_norm * (1.0 - support)) ** 2)
    support_kl = soft_support_kl(
        predicted=pred_norm,
        support_prefix=args.support_prefix,
        target=target_norm,
        temperature=args.support_temperature,
    )
    root_head = root_head_preservation_loss(
        predicted=pred_norm,
        root=root_norm,
        top_k_values=parse_int_csv(args.root_head_preservation_top_k_values),
    )
    dense_tail_guard = dense_tail_false_head_loss(
        active_dims=args.active_dims,
        margin=args.dense_tail_false_head_margin,
        predicted=pred_norm,
        root=root_norm,
        support_prefix=args.support_prefix,
        target=target_norm,
    )
    loss = (
        args.support_cosine_weight * support_cosine
        + args.support_mse_weight * support_mse
        + args.soft_support_kl_weight * support_kl
        + args.active_magnitude_weight * active_magnitude
        + args.active_margin_weight * active_margin
        + args.inactive_weight * inactive
        + args.root_head_preservation_weight * root_head
        + args.dense_tail_false_head_weight * dense_tail_guard
    )
    return {
        'active_margin': active_margin,
        'active_magnitude': active_magnitude,
        'dense_tail_false_head': dense_tail_guard,
        'inactive': inactive,
        'loss': loss,
        'root_head_preservation': root_head,
        'soft_support_kl': support_kl,
        'support_cosine': support_cosine,
        'support_mse': support_mse,
    }


def build_compiler(args: argparse.Namespace, dense_dims: int) -> nn.Module:
    if args.compiler_mode == 'tail_power':
        return TailPowerCompiler(
            identity_dims=args.tail_identity_dims,
            init_gamma=args.init_gamma,
            learn_gamma=args.learn_gamma,
        )
    if args.compiler_mode == 'active_locked_tail_power':
        return ActiveLockedTailPowerCompiler(
            active_dims=args.active_dims,
            identity_dims=args.tail_identity_dims,
            init_gamma=args.init_gamma,
            learn_gamma=args.learn_gamma,
            lock_margin=args.active_lock_margin,
            target_gamma=M549_TAIL_GAMMA,
        )
    if args.compiler_mode == 'active_locked_bucket_scale':
        return ActiveLockedBucketScaleCompiler(
            active_dims=args.active_dims,
            bucket_count=args.active_bucket_count,
            bucket_scale_limit=args.bucket_scale_limit,
            identity_dims=args.tail_identity_dims,
            init_gamma=args.init_gamma,
            learn_gamma=args.learn_gamma,
            lock_margin=args.active_lock_margin,
            target_gamma=M549_TAIL_GAMMA,
        )
    if args.compiler_mode == 'active_locked_bucket_delta':
        return ActiveLockedBucketDeltaCompiler(
            active_dims=args.active_dims,
            bucket_count=args.active_bucket_count,
            bucket_scale_limit=args.bucket_scale_limit,
            delta_rank=args.delta_hidden_dims,
            delta_scale=args.delta_scale,
            dense_dims=dense_dims,
            identity_dims=args.tail_identity_dims,
            init_gamma=args.init_gamma,
            learn_gamma=args.learn_gamma,
            lock_margin=args.active_lock_margin,
            target_gamma=M549_TAIL_GAMMA,
        )
    if args.compiler_mode == 'delta':
        return DeltaCompiler(
            dense_dims=dense_dims,
            delta_scale=args.delta_scale,
            dropout=args.dropout,
            hidden_dims=args.delta_hidden_dims,
        )
    raise ValueError(f'unknown compiler mode: {args.compiler_mode}')


@torch.no_grad()
def project_matrix(
    compiler: nn.Module,
    matrix: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    outputs = []
    compiler.eval()
    for start in range(0, len(matrix), batch_size):
        batch = torch.tensor(
            matrix[start:start + batch_size],
            dtype=torch.float32,
            device=device,
        )
        outputs.append(compiler(batch).detach().cpu().numpy())
    if not outputs:
        return np.empty((0, matrix.shape[1]), dtype=np.float32)
    return np.concatenate(outputs, axis=0).astype(np.float32)


def row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0:
        return 0.0
    return float(np.mean(np.sum(left * right, axis=1)))


def threshold_mask(values: np.ndarray, count: int, tolerance: float) -> np.ndarray:
    if count <= 0 or count >= values.shape[1]:
        return np.ones_like(values, dtype=bool)
    magnitudes = np.abs(values)
    threshold = np.partition(magnitudes, -count, axis=1)[:, -count]
    return magnitudes >= (threshold[:, None] - max(0.0, tolerance))


def active_tie_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    active_dims: int,
    tolerance: float,
) -> float:
    if len(predicted) == 0:
        return 0.0
    pred_mask = threshold_mask(predicted, active_dims, tolerance)
    target_mask = threshold_mask(target, active_dims, tolerance)
    hits = np.logical_and(pred_mask, target_mask).sum(axis=1)
    denom = target_mask.sum(axis=1)
    return float(np.mean(hits / np.maximum(denom, 1)))


def mse(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0:
        return 0.0
    return float(np.mean((left - right) ** 2))


def evaluate_task(
    task: RootTask,
    *,
    args: argparse.Namespace,
    compiler: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    doc_indices = task.doc_eval_indices
    query_indices = task.query_eval_indices
    pred_docs = project_matrix(
        compiler,
        task.doc_root[doc_indices],
        batch_size=args.project_batch_size,
        device=device,
    )
    pred_queries = project_matrix(
        compiler,
        task.query_root[query_indices],
        batch_size=args.project_batch_size,
        device=device,
    )
    target_docs = task.doc_support[doc_indices]
    target_queries = task.query_support[query_indices]
    target_scores = target_queries @ target_docs.T
    pred_scores = pred_queries @ pred_docs.T
    root_scores = task.query_root[query_indices] @ task.doc_root[doc_indices].T
    top_values = parse_int_csv(args.top_k_values)
    diagnostics: dict[str, Any] = {
        'dense_score_pearson': centered_pearson(root_scores, target_scores),
        'doc_active_recall': active_recall(
            pred_docs,
            target_docs,
            args.active_dims,
        ),
        'doc_active_tie_recall': active_tie_recall(
            pred_docs,
            target_docs,
            active_dims=args.active_dims,
            tolerance=args.active_tie_tolerance,
        ),
        'doc_mse': mse(pred_docs, target_docs),
        'doc_sign_accuracy': sign_accuracy_on_target_active(
            pred_docs,
            target_docs,
            args.active_dims,
        ),
        'doc_signed_active_recall': signed_active_recall(
            pred_docs,
            target_docs,
            args.active_dims,
        ),
        'doc_support_cosine': row_cosine(pred_docs, target_docs),
        'doc_support_kl': support_kl_numpy(
            pred_docs,
            target_docs,
            support_prefix=args.support_prefix,
            temperature=args.support_temperature,
        ),
        'query_active_recall': active_recall(
            pred_queries,
            target_queries,
            args.active_dims,
        ),
        'query_active_tie_recall': active_tie_recall(
            pred_queries,
            target_queries,
            active_dims=args.active_dims,
            tolerance=args.active_tie_tolerance,
        ),
        'query_mse': mse(pred_queries, target_queries),
        'query_sign_accuracy': sign_accuracy_on_target_active(
            pred_queries,
            target_queries,
            args.active_dims,
        ),
        'query_signed_active_recall': signed_active_recall(
            pred_queries,
            target_queries,
            args.active_dims,
        ),
        'query_support_cosine': row_cosine(pred_queries, target_queries),
        'query_support_kl': support_kl_numpy(
            pred_queries,
            target_queries,
            support_prefix=args.support_prefix,
            temperature=args.support_temperature,
        ),
        'score_pearson_m549': centered_pearson(pred_scores, target_scores),
    }
    for top_k in top_values:
        diagnostics[f'top{top_k}_overlap_m549'] = topk_overlap(
            target_scores,
            pred_scores,
            top_k=top_k,
        )
        diagnostics[f'top{top_k}_overlap_dense'] = topk_overlap(
            target_scores,
            root_scores,
            top_k=top_k,
        )
    return {
        'diagnostics': diagnostics,
        'eval_docs': int(len(doc_indices)),
        'eval_queries': int(len(query_indices)),
        'task': task.task,
        'train_docs': int(len(task.train_indices)),
    }


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not units:
        return {}
    keys = sorted(units[0]['diagnostics'])
    return {
        key: float(np.mean([
            float(unit['diagnostics'][key])
            for unit in units
        ]))
        for key in keys
    }


def evaluate(
    tasks: Sequence[RootTask],
    *,
    args: argparse.Namespace,
    compiler: nn.Module,
    device: torch.device,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    units = [
        evaluate_task(task, args=args, compiler=compiler, device=device)
        for task in tasks
    ]
    return summarize(units), units


def selection_score(
    summary: dict[str, float],
    *,
    top_k: int,
) -> tuple[float, float, float, float, float, float, float]:
    return (
        float(summary.get('doc_active_recall', 0.0)),
        float(summary.get('query_active_recall', 0.0)),
        float(summary.get('doc_active_tie_recall', 0.0)),
        float(summary.get('query_active_tie_recall', 0.0)),
        float(summary.get(f'top{top_k}_overlap_m549', 0.0)),
        float(summary.get('score_pearson_m549', 0.0)),
        float(summary.get('doc_support_cosine', 0.0)),
    )


def selection_floor_ok(
    summary: dict[str, float],
    floor: dict[str, float],
    *,
    top_k_values: Sequence[int],
) -> bool:
    keys = [
        'doc_active_recall',
        'query_active_recall',
        'doc_support_cosine',
        'query_support_cosine',
    ]
    for top_k in top_k_values:
        keys.append(f'top{top_k}_overlap_dense')
        keys.append(f'top{top_k}_overlap_m549')
    tolerance = 1.0e-12
    return all(
        float(summary.get(key, 0.0)) + tolerance
        >= float(floor.get(key, 0.0))
        for key in keys
    )


def train(
    rows: Sequence[tuple[np.ndarray, np.ndarray]],
    tasks: Sequence[RootTask],
    *,
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[nn.Module, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    compiler = build_compiler(args, dense_dims).to(device)
    loader = DataLoader(
        RootDataset(rows),
        batch_size=args.train_batch_size,
        collate_fn=collate_rows,
        generator=torch.Generator().manual_seed(args.seed),
        shuffle=True,
    )
    parameters = [param for param in compiler.parameters() if param.requires_grad]
    if not parameters:
        raise ValueError('compiler has no trainable parameters')
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    initial_summary, initial_units = evaluate(
        tasks,
        args=args,
        compiler=compiler,
        device=device,
    )
    best_state = copy.deepcopy(compiler.state_dict())
    best_summary = dict(initial_summary)
    best_epoch = 0
    best_step = 0
    best_score = selection_score(initial_summary, top_k=args.selection_top_k)
    selection_top_k_values = parse_int_csv(args.top_k_values)
    trace = [{
        'epoch': 0,
        'global_step': 0,
        'selection_floor_ok': True,
        **{f'eval_{key}': round(float(value), 8)
           for key, value in initial_summary.items()},
    }]
    log(
        'epoch 0: '
        f"doc_cos={initial_summary.get('doc_support_cosine', 0.0):.8f} "
        f"doc_active={initial_summary.get('doc_active_recall', 0.0):.8f} "
        f"top100={initial_summary.get('top100_overlap_m549', 0.0):.8f}",
    )
    loss_keys = [
        'active_margin',
        'active_magnitude',
        'dense_tail_false_head',
        'inactive',
        'loss',
        'root_head_preservation',
        'soft_support_kl',
        'support_cosine',
        'support_mse',
    ]
    global_step = 0
    stop = False
    for epoch in range(1, args.epochs + 1):
        compiler.train()
        epoch_values: dict[str, list[float]] = {key: [] for key in loss_keys}
        for root, target in loader:
            global_step += 1
            root = root.to(device)
            target = target.to(device)
            predicted = compiler(root)
            losses = compiler_losses(
                args=args,
                predicted=predicted,
                root=root,
                target=target,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(compiler.parameters(), 1.0)
            optimizer.step()
            for key in loss_keys:
                epoch_values[key].append(float(losses[key].detach().cpu()))
            if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                stop = True
                break
        summary, _ = evaluate(tasks, args=args, compiler=compiler, device=device)
        row = {
            'epoch': epoch,
            'global_step': global_step,
            **{
                key: round(float(np.mean(values)), 8)
                for key, values in epoch_values.items()
            },
            **{f'eval_{key}': round(float(value), 8)
               for key, value in summary.items()},
        }
        if hasattr(compiler, 'log_gamma'):
            row['gamma'] = round(
                float(torch.exp(compiler.log_gamma.detach()).cpu()),
                10,
            )
        row['selection_floor_ok'] = selection_floor_ok(
            summary,
            initial_summary,
            top_k_values=selection_top_k_values,
        )
        trace.append(row)
        score = selection_score(summary, top_k=args.selection_top_k)
        if row['selection_floor_ok'] and score > best_score:
            best_score = score
            best_state = copy.deepcopy(compiler.state_dict())
            best_summary = dict(summary)
            best_epoch = epoch
            best_step = global_step
        log(
            f'epoch {epoch}/{args.epochs}: '
            f"loss={row.get('loss', 0.0):.8f} "
            f"doc_cos={summary.get('doc_support_cosine', 0.0):.8f} "
            f"doc_active={summary.get('doc_active_recall', 0.0):.8f} "
            f"top100={summary.get('top100_overlap_m549', 0.0):.8f}",
        )
        if stop:
            log(f'stop: max train steps reached at {global_step}')
            break
    compiler.load_state_dict(best_state)
    final_summary, final_units = evaluate(
        tasks,
        args=args,
        compiler=compiler,
        device=device,
    )
    trainable = sum(param.numel() for param in parameters)
    total = sum(param.numel() for param in compiler.parameters())
    training = {
        'best_epoch': best_epoch,
        'best_global_step': best_step,
        'best_summary': {
            key: round(float(value), 8)
            for key, value in best_summary.items()
        },
        'compiler_mode': args.compiler_mode,
        'dense_dims': dense_dims,
        'device': str(device),
        'final_summary': {
            key: round(float(value), 8)
            for key, value in final_summary.items()
        },
        'global_steps': global_step,
        'init_gamma': args.init_gamma,
        'learn_gamma': bool(args.learn_gamma),
        'selection_top_k': args.selection_top_k,
        'selection_top_k_values': selection_top_k_values,
        'target_gamma': M549_TAIL_GAMMA,
        'active_bucket_count': args.active_bucket_count,
        'bucket_scale_limit': args.bucket_scale_limit,
        'dense_tail_false_head_margin': args.dense_tail_false_head_margin,
        'dense_tail_false_head_weight': args.dense_tail_false_head_weight,
        'root_head_preservation_top_k_values': (
            args.root_head_preservation_top_k_values
        ),
        'root_head_preservation_weight': args.root_head_preservation_weight,
        'tail_identity_dims': args.tail_identity_dims,
        'total_parameters': int(total),
        'train_rows': int(len(rows)),
        'trainable_parameters': int(trainable),
    }
    if hasattr(compiler, 'log_gamma'):
        training['learned_gamma'] = round(
            float(torch.exp(compiler.log_gamma.detach()).cpu()),
            10,
        )
    return compiler, training, trace, final_units


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    top_k = parse_int_csv(payload['config']['top_k_values'])[-1]
    lines = [
        '# M549U Official-Root Compiler',
        '',
        'This is a frozen-root first-stage compiler smoke. It trains only on',
        'materialized M549 dense-root rows and targets the deterministic',
        '`tail768_1p025625` support surface. Queries are evaluation-only.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Compiler mode: `{payload['config']['compiler_mode']}`",
        f"- Checkpoint: `{payload['artifacts']['compiler_checkpoint']}`",
        f"- Train rows: `{payload['training']['train_rows']}`",
        f"- Trainable parameters: `{payload['training']['trainable_parameters']}`",
        f"- Target gamma: `{payload['training']['target_gamma']}`",
        f"- Learned gamma: `{payload['training'].get('learned_gamma', 'n/a')}`",
        '',
        '## Macro',
        '',
        '| Metric | Initial | Final |',
        '| --- | ---: | ---: |',
    ]
    initial = payload['initial_summary']
    final = payload['summary']
    for key in sorted(final):
        lines.append(
            f'| `{key}` | {float(initial.get(key, 0.0)):.8f} | '
            f'{float(final[key]):.8f} |',
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        (
            '| Task | Doc Cos | Query Cos | Doc Active | Doc Tie Active | '
            f'Query Active | Query Tie Active | Top{top_k} | Pearson |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_support_cosine']):.8f} | "
            f"{float(row['query_support_cosine']):.8f} | "
            f"{float(row['doc_active_recall']):.8f} | "
            f"{float(row['doc_active_tie_recall']):.8f} | "
            f"{float(row['query_active_recall']):.8f} | "
            f"{float(row['query_active_tie_recall']):.8f} | "
            f"{float(row[f'top{top_k}_overlap_m549']):.8f} | "
            f"{float(row['score_pearson_m549']):.8f} |",
        )
    lines.extend([
        '',
        '## Trace',
        '',
        '```json',
        json_dumps(payload['trace']),
        '```',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def json_dumps(payload: Any) -> str:
    import json

    return json.dumps(payload, indent=2, sort_keys=True)


def save_compiler_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    compiler: nn.Module,
    dense_dims: int,
    payload: dict[str, Any],
) -> None:
    state_dict = {
        key: value.detach().cpu()
        for key, value in compiler.state_dict().items()
    }
    checkpoint = {
        'config': {
            'active_dims': args.active_dims,
            'active_bucket_count': args.active_bucket_count,
            'active_lock_margin': args.active_lock_margin,
            'bucket_scale_limit': args.bucket_scale_limit,
            'compiler_mode': args.compiler_mode,
            'delta_hidden_dims': args.delta_hidden_dims,
            'delta_scale': args.delta_scale,
            'dense_dims': dense_dims,
            'dropout': args.dropout,
            'init_gamma': args.init_gamma,
            'learn_gamma': bool(args.learn_gamma),
            'source': 'm549u_official_root_compiler',
            'support_prefix': args.support_prefix,
            'tail_identity_dims': args.tail_identity_dims,
            'target_gamma': M549_TAIL_GAMMA,
        },
        'state_dict': state_dict,
        'summary': payload['summary'],
        'training': payload['training'],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args)
    rows = build_rows(tasks)
    if not rows:
        raise ValueError('no training rows')
    dense_dims = int(rows[0][0].shape[0])
    log(f'train rows={len(rows)} dense_dims={dense_dims}')
    device = torch.device(args.device)
    initial_compiler = build_compiler(args, dense_dims).to(device)
    initial_summary, _ = evaluate(
        tasks,
        args=args,
        compiler=initial_compiler,
        device=device,
    )
    compiler, training, trace, units = train(
        rows,
        tasks,
        args=args,
        dense_dims=dense_dims,
    )
    summary = summarize(units)
    checkpoint_path = args.output_root / args.checkpoint_name
    payload = {
        'artifacts': {
            'compiler_checkpoint': str(checkpoint_path),
        },
        'config': {
            'active_dims': args.active_dims,
            'active_margin': args.active_margin,
            'active_margin_weight': args.active_margin_weight,
            'active_bucket_count': args.active_bucket_count,
            'active_tie_tolerance': args.active_tie_tolerance,
            'bucket_scale_limit': args.bucket_scale_limit,
            'compiler_mode': args.compiler_mode,
            'dense_tail_false_head_margin': (
                args.dense_tail_false_head_margin
            ),
            'dense_tail_false_head_weight': (
                args.dense_tail_false_head_weight
            ),
            'eval_doc_rows': args.eval_doc_rows,
            'eval_query_rows': args.eval_query_rows,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'root_head_preservation_top_k_values': (
                args.root_head_preservation_top_k_values
            ),
            'root_head_preservation_weight': (
                args.root_head_preservation_weight
            ),
            'shared_root': str(args.shared_root),
            'support_prefix': args.support_prefix,
            'selection_top_k': args.selection_top_k,
            'tasks': [task.task for task in tasks],
            'top_k_values': args.top_k_values,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'initial_summary': {
            key: round(float(value), 8)
            for key, value in initial_summary.items()
        },
        'summary': {
            key: round(float(value), 8)
            for key, value in summary.items()
        },
        'trace': trace,
        'training': training,
        'units': units,
    }
    save_compiler_checkpoint(
        checkpoint_path,
        args=args,
        compiler=compiler,
        dense_dims=dense_dims,
        payload=payload,
    )
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    log(f"wrote {args.output_root / args.json_name}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
