#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import ensure_dir, write_json
from research_sae_m80_trainable_dense_student import (
    CandidateExample,
    SentenceTransformerDenseStudent,
    TextRow,
    batches,
    choose_device,
    load_candidate_rows,
    load_text_rows,
    ranking_metrics,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m80'
    / 'neutral-stage-a-v0'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m80/sparse-preservation'


TopKMode = Literal['soft', 'straight_through', 'st', 'hard', 'none']
SoftTopKImpl = Literal['sigmoid', 'capped_simplex']


def _as_k_tensor(
    k: torch.Tensor | float | int,
    scores: torch.Tensor,
) -> torch.Tensor:
    return torch.as_tensor(k, dtype=scores.dtype, device=scores.device)


def _broadcast_k(k: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    try:
        return torch.broadcast_to(k, target_shape)
    except RuntimeError as exc:
        raise ValueError(
            f'k with shape {tuple(k.shape)} is not broadcastable to '
            f'scores.shape[:-1]={tuple(target_shape)}',
        ) from exc


class _SigmoidTopKMask(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        scores: torch.Tensor,
        k: torch.Tensor,
        tau: float,
        iters: int,
        eps: float,
    ) -> torch.Tensor:
        if scores.ndim < 1:
            raise ValueError('scores must have at least one dimension')
        if tau <= 0:
            raise ValueError('tau must be positive')

        n = scores.size(-1)
        if n == 0:
            raise ValueError('cannot select Top-K over an empty dimension')

        target_shape = scores.shape[:-1]
        k_expanded = _broadcast_k(
            k.to(device=scores.device, dtype=scores.dtype),
            target_shape,
        )
        k_clamped = k_expanded.clamp(min=eps, max=max(eps, float(n) - eps))
        k_active = (
            (k_expanded > eps) & (k_expanded < float(n) - eps)
        ).to(scores.dtype)

        detached = scores.detach()
        margin = float(tau) * 64.0
        lo = detached.amin(dim=-1) - margin
        hi = detached.amax(dim=-1) + margin

        for _ in range(int(iters)):
            mid = 0.5 * (lo + hi)
            mass = torch.sigmoid(
                (detached - mid.unsqueeze(-1)) / float(tau),
            ).sum(dim=-1)
            too_much = mass > k_clamped
            lo = torch.where(too_much, mid, lo)
            hi = torch.where(too_much, hi, mid)

        threshold = 0.5 * (lo + hi)
        mask = torch.sigmoid((scores - threshold.unsqueeze(-1)) / float(tau))

        ctx.save_for_backward(mask, k_active)
        ctx.tau = float(tau)
        ctx.k_shape = k.shape
        return mask

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        mask, k_active = ctx.saved_tensors
        tau = ctx.tau

        slope = mask * (1.0 - mask)
        tiny = torch.finfo(mask.dtype).tiny
        denom = slope.sum(dim=-1, keepdim=True).clamp_min(tiny)
        average_grad = (grad_out * slope).sum(dim=-1, keepdim=True) / denom

        grad_scores = (slope / tau) * (grad_out - average_grad)
        grad_k_expanded = average_grad.squeeze(-1) * k_active
        grad_k = grad_k_expanded.sum_to_size(ctx.k_shape)
        return grad_scores, grad_k, None, None, None


class _CappedSimplexTopKMask(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        scores: torch.Tensor,
        k: torch.Tensor,
        tau: float,
        iters: int,
        eps: float,
    ) -> torch.Tensor:
        if scores.ndim < 1:
            raise ValueError('scores must have at least one dimension')
        if tau <= 0:
            raise ValueError('tau must be positive')

        n = scores.size(-1)
        if n == 0:
            raise ValueError('cannot select Top-K over an empty dimension')

        target_shape = scores.shape[:-1]
        k_expanded = _broadcast_k(
            k.to(device=scores.device, dtype=scores.dtype),
            target_shape,
        )
        k_clamped = k_expanded.clamp(min=eps, max=max(eps, float(n) - eps))
        k_active = (
            (k_expanded > eps) & (k_expanded < float(n) - eps)
        ).to(scores.dtype)

        detached = scores.detach()
        lo = detached.amin(dim=-1) - float(tau)
        hi = detached.amax(dim=-1)

        for _ in range(int(iters)):
            mid = 0.5 * (lo + hi)
            mass = ((detached - mid.unsqueeze(-1)) / float(tau)).clamp(
                0.0,
                1.0,
            ).sum(dim=-1)
            too_much = mass > k_clamped
            lo = torch.where(too_much, mid, lo)
            hi = torch.where(too_much, hi, mid)

        threshold = 0.5 * (lo + hi)
        mask = ((scores - threshold.unsqueeze(-1)) / float(tau)).clamp(
            0.0,
            1.0,
        )

        ctx.save_for_backward(mask, k_active)
        ctx.tau = float(tau)
        ctx.k_shape = k.shape
        return mask

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        mask, k_active = ctx.saved_tensors
        tau = ctx.tau

        active = ((mask > 0.0) & (mask < 1.0)).to(mask.dtype)
        denom = active.sum(dim=-1, keepdim=True)
        has_active = denom > 0
        denom = denom.clamp_min(1.0)

        average_grad = (grad_out * active).sum(dim=-1, keepdim=True) / denom
        average_grad = torch.where(
            has_active,
            average_grad,
            torch.zeros_like(average_grad),
        )
        grad_scores = (active / tau) * (grad_out - average_grad)
        grad_k_expanded = average_grad.squeeze(-1) * k_active
        grad_k = grad_k_expanded.sum_to_size(ctx.k_shape)
        return grad_scores, grad_k, None, None, None


def soft_topk_mask(
    scores: torch.Tensor,
    k: torch.Tensor | float | int,
    *,
    tau: float,
    impl: SoftTopKImpl,
    iters: int,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    k_tensor = _as_k_tensor(k, scores)
    if impl == 'sigmoid':
        return _SigmoidTopKMask.apply(
            scores,
            k_tensor,
            float(tau),
            int(iters),
            float(eps),
        )
    if impl == 'capped_simplex':
        return _CappedSimplexTopKMask.apply(
            scores,
            k_tensor,
            float(tau),
            int(iters),
            float(eps),
        )
    raise ValueError(f'unknown soft Top-K implementation: {impl}')


def hard_topk_mask(
    scores: torch.Tensor,
    k: torch.Tensor | float | int,
) -> torch.Tensor:
    if scores.ndim < 1:
        raise ValueError('scores must have at least one dimension')

    n = scores.size(-1)
    flat_scores = scores.reshape(-1, n)
    target_shape = scores.shape[:-1]

    k_tensor = _as_k_tensor(k, scores)
    k_expanded = _broadcast_k(k_tensor, target_shape).reshape(-1)
    k_flat = k_expanded.round().to(torch.long).clamp(min=0, max=n)

    out = torch.zeros_like(flat_scores)
    max_k = int(k_flat.max().item()) if k_flat.numel() else 0
    if max_k == 0:
        return out.reshape_as(scores)

    _, indices = flat_scores.topk(max_k, dim=-1)
    keep = (
        torch.arange(max_k, device=scores.device).unsqueeze(0)
        < k_flat.unsqueeze(1)
    )
    out.scatter_(1, indices, keep.to(out.dtype))
    return out.reshape_as(scores)


def straight_through_topk_mask(
    scores: torch.Tensor,
    k: torch.Tensor | float | int,
    *,
    tau: float,
    impl: SoftTopKImpl,
    iters: int,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    soft = soft_topk_mask(
        scores,
        k,
        tau=tau,
        impl=impl,
        iters=iters,
        eps=eps,
    )
    hard = hard_topk_mask(scores, k)
    return hard + soft - soft.detach()


def topk_mask(
    scores: torch.Tensor,
    k: torch.Tensor | float | int,
    *,
    mode: TopKMode,
    tau: float,
    impl: SoftTopKImpl,
    iters: int,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    if mode == 'soft':
        return soft_topk_mask(
            scores,
            k,
            tau=tau,
            impl=impl,
            iters=iters,
            eps=eps,
        )
    if mode in {'straight_through', 'st'}:
        return straight_through_topk_mask(
            scores,
            k,
            tau=tau,
            impl=impl,
            iters=iters,
            eps=eps,
        )
    if mode == 'hard':
        return hard_topk_mask(scores, k)
    if mode == 'none':
        return torch.ones_like(scores)
    raise ValueError(f'unknown Top-K mode: {mode}')


class SparsePreservationSAE(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        latent_dims: int,
        active_dims: int,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dims = int(latent_dims)
        self.active_dims = int(active_dims)
        self.encoder = nn.Linear(self.input_dim, self.latent_dims)
        self.decoder = nn.Linear(self.latent_dims, self.input_dim)

    def encode(
        self,
        x: torch.Tensor,
        *,
        mode: TopKMode,
        tau: float,
        impl: SoftTopKImpl,
        iters: int,
    ) -> torch.Tensor:
        activations = torch.relu(self.encoder(x))
        mask = topk_mask(
            activations,
            self.active_dims,
            mode=mode,
            tau=tau,
            impl=impl,
            iters=iters,
        )
        return activations * mask

    def encode_topk(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(
            x,
            mode='hard',
            tau=1.0,
            impl='sigmoid',
            iters=64,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        mode: TopKMode,
        tau: float,
        impl: SoftTopKImpl,
        iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sparse = self.encode(x, mode=mode, tau=tau, impl=impl, iters=iters)
        return self.decoder(sparse), sparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train and evaluate M80-A2 dense-to-sparse SAE preservation.',
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--dense-checkpoint', type=Path, required=True)
    parser.add_argument('--dense-cache-dir', type=Path, action='append', default=[])
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--latent-dims', type=int, default=2048)
    parser.add_argument('--active-dims', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--candidate-batch-rows', type=int, default=8)
    parser.add_argument(
        '--candidate-sampling',
        choices=[
            'sequential',
            'shuffle',
            'family_balanced',
            'dataset_balanced',
        ],
        default='sequential',
    )
    parser.add_argument('--max-text-records', type=int, default=0)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--candidate-kl-weight', type=float, default=0.20)
    parser.add_argument('--label-ce-weight', type=float, default=0.0)
    parser.add_argument('--label-ce-temperature', type=float, default=0.05)
    parser.add_argument('--label-margin-weight', type=float, default=0.0)
    parser.add_argument('--label-margin', type=float, default=0.05)
    parser.add_argument('--reconstruction-weight', type=float, default=1.0)
    parser.add_argument('--activation-l1-weight', type=float, default=1.0e-4)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument(
        '--train-topk-mode',
        choices=['soft', 'straight_through', 'st', 'hard', 'none'],
        default='hard',
        help='TopK mode used during training. Hard preserves old A2 behavior.',
    )
    parser.add_argument(
        '--eval-topk-mode',
        choices=['soft', 'straight_through', 'st', 'hard', 'none'],
        default='hard',
        help='TopK mode used during evaluation/export-style scoring.',
    )
    parser.add_argument(
        '--topk-impl',
        choices=['sigmoid', 'capped_simplex'],
        default='sigmoid',
    )
    parser.add_argument('--topk-iters', type=int, default=64)
    parser.add_argument('--topk-tau-start', type=float, default=1.0)
    parser.add_argument('--topk-tau-end', type=float, default=0.25)
    parser.add_argument(
        '--sparse-value-transform',
        choices=['identity', 'sqrt', 'log1p', 'binary'],
        default='identity',
    )
    parser.add_argument('--sparse-checkpoint', type=Path)
    parser.add_argument('--sparse-teacher-checkpoint', type=Path)
    parser.add_argument('--sparse-teacher-weight', type=float, default=0.0)
    parser.add_argument(
        '--sparse-teacher-baseline-scoring',
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            'Reset sparse-teacher score calibration weights to zero. This '
            'matches the M90 promoted baseline-scored checkpoint.'
        ),
    )
    parser.add_argument('--pairwise-rank-weight', type=float, default=0.0)
    parser.add_argument('--pairwise-top-k', type=int, default=8)
    parser.add_argument('--pairwise-margin', type=float, default=0.05)
    parser.add_argument('--eval-every-epoch', type=int, default=0)
    parser.add_argument(
        '--selection-metric',
        choices=[
            'recall_at_10',
            'mrr',
            'ndcg_at_10',
            'balanced_gate',
            'budget_balanced_gate',
            'stage_a_closure_gate',
        ],
        default='ndcg_at_10',
    )
    parser.add_argument(
        '--select-best-eval',
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument('--score-normalize-sparse', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--score-raw-dot-weight', type=float, default=0.0)
    parser.add_argument('--score-overlap-weight', type=float, default=0.0)
    parser.add_argument('--score-doc-norm-weight', type=float, default=0.0)
    parser.add_argument('--score-doc-mass-weight', type=float, default=0.0)
    parser.add_argument('--selection-budget-reference', type=float, default=256.0)
    parser.add_argument('--selection-budget-penalty', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=80)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--save-checkpoint', action=argparse.BooleanOptionalAction, default=True)
    add_aim_args(parser)
    return parser.parse_args()


def namespace_from_checkpoint(payload: dict[str, Any]) -> argparse.Namespace:
    values = dict(payload['args'])
    path_keys = {'corpus_dir', 'output_dir'}
    for key in path_keys:
        if key in values:
            values[key] = Path(values[key])
    return argparse.Namespace(**values)


def load_dense_student(
    checkpoint: Path,
    *,
    device: torch.device,
) -> tuple[SentenceTransformerDenseStudent, argparse.Namespace]:
    payload = torch.load(
        checkpoint,
        map_location=torch.device(device),
        weights_only=False,
    )
    dense_args = namespace_from_checkpoint(payload)
    model = SentenceTransformerDenseStudent(
        model_id=dense_args.model_id,
        output_dim=int(dense_args.output_dim),
        projection_mode=dense_args.projection_mode,
        projection_hidden_dim=int(dense_args.projection_hidden_dim),
        device=device,
        trust_remote_code=bool(dense_args.trust_remote_code),
        train_mode=dense_args.encoder_train_mode,
        train_last_n_layers=int(dense_args.train_last_n_layers),
        gradient_checkpointing=bool(dense_args.gradient_checkpointing),
        max_seq_length=int(dense_args.max_seq_length),
        attn_implementation=dense_args.attn_implementation,
        disable_memory_efficient_attention=bool(
            dense_args.disable_memory_efficient_attention,
        ),
        disable_unpad_inputs=bool(dense_args.disable_unpad_inputs),
        encode_batch_size=int(dense_args.encode_batch_size),
    ).to(device)
    model.load_state_dict(payload['model_state_dict'])
    model.eval()
    return model, dense_args


@torch.no_grad()
def encode_rows(
    model: SentenceTransformerDenseStudent,
    rows: dict[str, TextRow],
    *,
    prefix: str,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    ids = list(rows)
    out: dict[str, torch.Tensor] = {}
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start:start + batch_size]
        texts = [prefix + rows[row_id].text for row_id in batch_ids]
        vectors = model(texts).detach().cpu()
        for row_id, vector in zip(batch_ids, vectors):
            out[row_id] = vector.float()
    return out


def cap_sequence[T](rows: Sequence[T], *, limit: int) -> list[T]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    return list(rows[:limit])


def required_document_ids(rows: Sequence[CandidateExample]) -> set[str]:
    return {doc_id for row in rows for doc_id in row.doc_ids}


def required_query_ids(rows: Sequence[CandidateExample]) -> set[str]:
    return {row.query_id for row in rows}


def subset_text_rows(
    rows: dict[str, TextRow],
    *,
    required_ids: set[str],
    fill_limit: int,
) -> dict[str, TextRow]:
    if fill_limit <= 0:
        return dict(rows)
    selected: dict[str, TextRow] = {
        row_id: rows[row_id]
        for row_id in sorted(required_ids)
        if row_id in rows
    }
    for row_id, row in rows.items():
        if len(selected) >= fill_limit:
            break
        selected.setdefault(row_id, row)
    return selected


def cache_split_paths(cache_dir: Path, label: str) -> tuple[Path, Path]:
    return (
        cache_dir / f'{label}.ids.jsonl',
        cache_dir / f'{label}.vectors.npy',
    )


def iter_cached_split(
    cache_dirs: Sequence[Path],
    *,
    label: str,
) -> Sequence[tuple[Path, Path]]:
    paths = []
    for cache_dir in cache_dirs:
        ids_path, vectors_path = cache_split_paths(cache_dir, label)
        if ids_path.exists() and vectors_path.exists():
            paths.append((ids_path, vectors_path))
    return paths


def load_dense_cache_split(
    cache_dirs: Sequence[Path],
    *,
    label: str,
    required_ids: set[str],
    fill_limit: int,
) -> dict[str, torch.Tensor]:
    split_paths = iter_cached_split(cache_dirs, label=label)
    if not split_paths:
        joined = ', '.join(str(path) for path in cache_dirs)
        raise FileNotFoundError(f'no cached {label} split found in {joined}')

    selected: dict[str, torch.Tensor] = {}

    def maybe_load(*, required_only: bool) -> None:
        for ids_path, vectors_path in split_paths:
            vectors = np.load(vectors_path, mmap_mode='r')
            with ids_path.open('r', encoding='utf-8') as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    row_id = str(row['id'])
                    if row_id in selected:
                        continue
                    if required_only and row_id not in required_ids:
                        continue
                    if (
                        not required_only
                        and fill_limit > 0
                        and len(selected) >= fill_limit
                    ):
                        return
                    offset = int(row['offset'])
                    # Copy out of the mmap row so the training tensors do not
                    # keep many file-backed tiny views alive.
                    selected[row_id] = torch.from_numpy(
                        np.array(vectors[offset], copy=True),
                    ).float()

    if fill_limit <= 0:
        maybe_load(required_only=False)
    else:
        maybe_load(required_only=True)
        maybe_load(required_only=False)

    missing = required_ids.difference(selected)
    if missing:
        sample = ', '.join(sorted(missing)[:5])
        raise ValueError(
            f'{label} dense cache misses {len(missing)} required ids: {sample}',
        )
    return selected


def clean_argument_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [clean_argument_value(item) for item in value]
    if isinstance(value, tuple):
        return [clean_argument_value(item) for item in value]
    return value


def build_candidate_tensors(
    rows: Sequence[CandidateExample],
    *,
    doc_vectors: dict[str, torch.Tensor],
    query_vectors: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    max_docs = max(len(row.doc_ids) for row in rows)
    dim = next(iter(doc_vectors.values())).shape[-1]
    queries = torch.zeros((len(rows), dim), dtype=torch.float32, device=device)
    docs = torch.zeros((len(rows), max_docs, dim), dtype=torch.float32, device=device)
    labels = torch.zeros((len(rows), max_docs), dtype=torch.float32, device=device)
    mask = torch.zeros((len(rows), max_docs), dtype=torch.bool, device=device)
    for row_index, row in enumerate(rows):
        queries[row_index] = query_vectors[row.query_id].to(device)
        for doc_index, doc_id in enumerate(row.doc_ids):
            docs[row_index, doc_index] = doc_vectors[doc_id].to(device)
            labels[row_index, doc_index] = row.labels[doc_index]
            mask[row_index, doc_index] = True
    return {
        'queries': queries,
        'docs': docs,
        'labels': labels,
        'mask': mask,
    }


def masked_kl(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    mask: torch.Tensor,
    *,
    student_temperature: float,
    teacher_temperature: float,
) -> torch.Tensor:
    logits = scores / student_temperature
    teacher_logits = teacher_scores / teacher_temperature
    logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    teacher_logits = teacher_logits.masked_fill(
        ~mask,
        torch.finfo(teacher_logits.dtype).min,
    )
    teacher = F.softmax(teacher_logits, dim=-1).masked_fill(~mask, 0.0)
    return F.kl_div(F.log_softmax(logits, dim=-1), teacher, reduction='batchmean')


def multi_positive_ce(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    logits = scores / max(float(temperature), 1.0e-6)
    logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    positives = (labels > 0.0) & mask
    if not bool(positives.any()):
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    positive_logits = logits.masked_fill(
        ~positives,
        torch.finfo(logits.dtype).min,
    )
    return -(
        torch.logsumexp(positive_logits, dim=-1)
        - torch.logsumexp(logits, dim=-1)
    ).mean()


def positive_margin_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    positives = (labels > 0.0) & mask
    negatives = (labels <= 0.0) & mask
    valid_rows = positives.any(dim=-1) & negatives.any(dim=-1)
    if not bool(valid_rows.any()):
        return torch.zeros((), dtype=scores.dtype, device=scores.device)

    pos_scores = scores.masked_fill(~positives, torch.finfo(scores.dtype).min)
    neg_scores = scores.masked_fill(~negatives, torch.finfo(scores.dtype).min)
    pos_pool = torch.logsumexp(pos_scores, dim=-1)
    neg_pool = torch.logsumexp(neg_scores, dim=-1)
    losses = F.softplus(float(margin) + neg_pool - pos_pool)
    return losses.masked_select(valid_rows).mean()


def topk_tau_for_epoch(args: argparse.Namespace, epoch_index: int) -> float:
    if args.epochs <= 1:
        return float(args.topk_tau_end)
    fraction = epoch_index / float(args.epochs - 1)
    return float(args.topk_tau_start) + fraction * (
        float(args.topk_tau_end) - float(args.topk_tau_start)
    )


def top_rank_pairwise_loss(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    mask: torch.Tensor,
    *,
    top_k: int,
    margin: float,
) -> torch.Tensor:
    if top_k <= 1:
        return torch.zeros((), dtype=scores.dtype, device=scores.device)

    k = min(int(top_k), scores.shape[-1])
    masked_teacher = teacher_scores.masked_fill(
        ~mask,
        torch.finfo(teacher_scores.dtype).min,
    )
    _, top_indices = masked_teacher.topk(k, dim=-1)
    top_valid = mask.gather(1, top_indices)
    top_teacher = teacher_scores.gather(1, top_indices)
    top_student = scores.gather(1, top_indices)

    teacher_delta = top_teacher.unsqueeze(2) - top_teacher.unsqueeze(1)
    student_delta = top_student.unsqueeze(2) - top_student.unsqueeze(1)
    valid_pairs = (
        top_valid.unsqueeze(2)
        & top_valid.unsqueeze(1)
        & (teacher_delta > 0.0)
    )
    if not bool(valid_pairs.any()):
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    losses = F.relu(float(margin) - student_delta)
    return losses.masked_select(valid_pairs).mean()


def transform_sparse_values(
    values: torch.Tensor,
    *,
    transform: str,
) -> torch.Tensor:
    if transform == 'identity':
        return values
    if transform == 'sqrt':
        return torch.sqrt(values.clamp_min(0.0))
    if transform == 'log1p':
        return torch.log1p(values.clamp_min(0.0))
    if transform == 'binary':
        return (values > 0.0).to(values.dtype)
    raise ValueError(f'unknown sparse value transform: {transform}')


def copy_state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def aim_eval_metrics(
    metrics: dict[str, Any],
    *,
    prefix: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for group in ['dense', 'sparse', 'sparse_tax']:
        for key, value in metrics.get(group, {}).items():
            if isinstance(value, (int, float)):
                out[f'{prefix}/{group}/{key}'] = float(value)
    for family, family_metrics in metrics.get('by_family', {}).items():
        for group in ['dense', 'sparse']:
            for key, value in family_metrics.get(group, {}).items():
                if isinstance(value, (int, float)):
                    out[f'{prefix}/family/{family}/{group}/{key}'] = (
                        float(value)
                    )
        dense = family_metrics.get('dense', {})
        sparse = family_metrics.get('sparse', {})
        for key in sorted(set(dense) | set(sparse)):
            dense_value = dense.get(key)
            sparse_value = sparse.get(key)
            if isinstance(dense_value, (int, float)) and isinstance(
                sparse_value,
                (int, float),
            ):
                out[f'{prefix}/family/{family}/tax/{key}'] = (
                    float(sparse_value) - float(dense_value)
                )
    return out


def selection_score(
    metrics: dict[str, Any],
    *,
    metric_name: str,
    active_dims: int,
    budget_reference: float,
    budget_penalty: float,
) -> float:
    if metric_name == 'stage_a_closure_gate':
        tax = metrics.get('sparse_tax', {})
        recall_tax = float(tax.get('recall_at_10', float('-inf')))
        mrr_tax = float(tax.get('mrr', float('-inf')))
        ndcg_tax = float(tax.get('ndcg_at_10', float('-inf')))
        if not all(math.isfinite(v) for v in [recall_tax, mrr_tax, ndcg_tax]):
            return float('-inf')

        # M83 selection targets Stage-A closure. M82 showed that optimizing the
        # overall gate can move tax between BEIR15 and broad/generated rows.
        # This gate still rewards global sparse preservation, but heavily
        # penalizes any family whose MRR/NDCG collapses below the closure band.
        score = 2.0 * ndcg_tax + 1.5 * mrr_tax + recall_tax
        score -= 3.0 * max(0.0, -0.020 - mrr_tax)
        score -= 2.0 * max(0.0, -0.010 - recall_tax)
        score -= 2.0 * max(0.0, -0.018 - ndcg_tax)

        for family_metrics in metrics.get('by_family', {}).values():
            dense = family_metrics.get('dense', {})
            sparse = family_metrics.get('sparse', {})
            family_recall = (
                float(sparse.get('recall_at_10', 0.0))
                - float(dense.get('recall_at_10', 0.0))
            )
            family_mrr = (
                float(sparse.get('mrr', 0.0)) - float(dense.get('mrr', 0.0))
            )
            family_ndcg = (
                float(sparse.get('ndcg_at_10', 0.0))
                - float(dense.get('ndcg_at_10', 0.0))
            )
            score += 0.40 * family_ndcg + 0.25 * family_mrr
            score -= 2.0 * max(0.0, -0.020 - family_ndcg)
            score -= 1.5 * max(0.0, -0.025 - family_mrr)
            score -= 1.0 * max(0.0, -0.010 - family_recall)
        return score

    if metric_name in {'balanced_gate', 'budget_balanced_gate'}:
        tax = metrics.get('sparse_tax', {})
        recall_tax = float(tax.get('recall_at_10', float('-inf')))
        mrr_tax = float(tax.get('mrr', float('-inf')))
        ndcg_tax = float(tax.get('ndcg_at_10', float('-inf')))
        if not all(math.isfinite(v) for v in [recall_tax, mrr_tax, ndcg_tax]):
            return float('-inf')

        # This is a model-selection gate, not a training loss. It keeps the
        # sparse checkpoint from chasing a single metric: NDCG/MRR protect
        # top-rank order, while Recall@10 protects candidate coverage.
        recall_floor_penalty = 2.0 * max(0.0, -0.01 - recall_tax)
        score = (
            2.0 * ndcg_tax
            + 1.5 * mrr_tax
            + recall_tax
            - recall_floor_penalty
        )
        if metric_name == 'budget_balanced_gate':
            reference = max(float(budget_reference), 1.0)
            score -= float(budget_penalty) * (float(active_dims) / reference)
        return score
    return float(metrics.get('sparse', {}).get(metric_name, float('-inf')))


def candidate_dataset_key(row: CandidateExample) -> str:
    parts = row.query_id.split(':')
    if len(parts) >= 2:
        return ':'.join(parts[:2])
    return row.source_family


def make_candidate_batches(
    rows: Sequence[CandidateExample],
    *,
    batch_size: int,
    sampling: str,
    seed: int,
    epoch_index: int,
) -> list[list[CandidateExample]]:
    if not rows:
        return []
    rng = random.Random(int(seed) + 7919 * int(epoch_index))
    if sampling == 'sequential':
        return batches(rows, batch_size=batch_size)
    if sampling == 'shuffle':
        shuffled = list(rows)
        rng.shuffle(shuffled)
        return batches(shuffled, batch_size=batch_size)

    groups: dict[str, list[CandidateExample]] = defaultdict(list)
    for row in rows:
        if sampling == 'family_balanced':
            key = row.source_family
        elif sampling == 'dataset_balanced':
            key = candidate_dataset_key(row)
        else:
            raise ValueError(f'unknown candidate sampling: {sampling}')
        groups[key].append(row)
    for group_rows in groups.values():
        rng.shuffle(group_rows)

    # Oversample smaller groups so each epoch sees comparable candidate
    # pressure per family/dataset. This is intentionally train-only; eval rows
    # remain unchanged and weighted by the real surface distribution.
    target = max(len(group_rows) for group_rows in groups.values())
    expanded: list[CandidateExample] = []
    for offset in range(target):
        keys = list(sorted(groups))
        rng.shuffle(keys)
        for key in keys:
            group_rows = groups[key]
            expanded.append(group_rows[offset % len(group_rows)])
    return batches(expanded, batch_size=batch_size)


def sparse_scores(
    model: SparsePreservationSAE,
    queries: torch.Tensor,
    docs: torch.Tensor,
    *,
    normalize: bool,
    mode: TopKMode,
    tau: float,
    impl: SoftTopKImpl,
    iters: int,
    value_transform: str,
    raw_dot_weight: float,
    overlap_weight: float,
    doc_norm_weight: float,
    doc_mass_weight: float,
) -> torch.Tensor:
    query_sparse = model.encode(queries, mode=mode, tau=tau, impl=impl, iters=iters)
    flat_docs = docs.reshape(-1, docs.shape[-1])
    doc_sparse = model.encode(flat_docs, mode=mode, tau=tau, impl=impl, iters=iters)
    doc_sparse = doc_sparse.reshape(
        docs.shape[0],
        docs.shape[1],
        -1,
    )
    query_sparse = transform_sparse_values(
        query_sparse,
        transform=value_transform,
    )
    doc_sparse = transform_sparse_values(
        doc_sparse,
        transform=value_transform,
    )
    raw_dot = torch.einsum('bd,bnd->bn', query_sparse, doc_sparse)
    if normalize:
        query_norm = query_sparse.norm(dim=-1).clamp_min(1.0e-12)
        doc_norm = doc_sparse.norm(dim=-1).clamp_min(1.0e-12)
        scores = raw_dot / (query_norm.unsqueeze(1) * doc_norm)
    else:
        doc_norm = doc_sparse.norm(dim=-1).clamp_min(1.0e-12)
        scores = raw_dot

    # A2.3 calibration keeps activation magnitude available after the sparse
    # support decision. The default remains pure cosine scoring, so existing
    # checkpoints and reports are exactly reproducible unless these weights are
    # explicitly enabled.
    if raw_dot_weight != 0.0:
        scores = scores + float(raw_dot_weight) * raw_dot
    if overlap_weight != 0.0 or doc_mass_weight != 0.0:
        query_active = (query_sparse > 0.0).to(query_sparse.dtype)
        doc_active = (doc_sparse > 0.0).to(doc_sparse.dtype)
    if overlap_weight != 0.0:
        overlap = torch.einsum('bd,bnd->bn', query_active, doc_active)
        query_count = query_active.sum(dim=-1).clamp_min(1.0)
        overlap = overlap / query_count.unsqueeze(1)
        scores = scores + float(overlap_weight) * overlap
    if doc_norm_weight != 0.0:
        scores = scores + float(doc_norm_weight) * doc_norm
    if doc_mass_weight != 0.0:
        doc_count = doc_active.sum(dim=-1).clamp_min(1.0)
        doc_mass = doc_sparse.abs().sum(dim=-1) / doc_count
        scores = scores + float(doc_mass_weight) * doc_mass
    return scores


def dense_scores(queries: torch.Tensor, docs: torch.Tensor) -> torch.Tensor:
    return torch.einsum(
        'bd,bnd->bn',
        F.normalize(queries, dim=-1),
        F.normalize(docs, dim=-1),
    )


def train_epoch(
    model: SparsePreservationSAE,
    *,
    sparse_teacher: SparsePreservationSAE | None,
    sparse_teacher_args: argparse.Namespace | None,
    text_loader: DataLoader,
    candidate_rows: Sequence[CandidateExample],
    doc_vectors: dict[str, torch.Tensor],
    query_vectors: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    device: torch.device,
    topk_tau: float,
    epoch_index: int,
) -> dict[str, float]:
    model.train()
    text_iter = iter(text_loader)
    candidate_batches = make_candidate_batches(
        candidate_rows,
        batch_size=args.candidate_batch_rows,
        sampling=args.candidate_sampling,
        seed=args.seed,
        epoch_index=epoch_index,
    )
    if not candidate_batches:
        candidate_batches = []
    losses: dict[str, list[float]] = defaultdict(list)
    steps = max(len(text_loader), len(candidate_batches), 1)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        try:
            (text_batch,) = next(text_iter)
        except StopIteration:
            text_iter = iter(text_loader)
            (text_batch,) = next(text_iter)
        text_batch = text_batch.to(device)
        reconstruction, sparse = model(
            text_batch,
            mode=args.train_topk_mode,
            tau=topk_tau,
            impl=args.topk_impl,
            iters=args.topk_iters,
        )
        recon = torch.mean((reconstruction - text_batch) ** 2)
        l1 = torch.mean(torch.abs(sparse))
        loss = args.reconstruction_weight * recon + args.activation_l1_weight * l1
        kl = torch.zeros((), dtype=torch.float32, device=device)
        sparse_teacher_kl = torch.zeros((), dtype=torch.float32, device=device)
        label_ce = torch.zeros((), dtype=torch.float32, device=device)
        label_margin = torch.zeros((), dtype=torch.float32, device=device)
        rank_loss = torch.zeros((), dtype=torch.float32, device=device)
        if candidate_batches:
            rows = candidate_batches[step % len(candidate_batches)]
            tensors = build_candidate_tensors(
                rows,
                doc_vectors=doc_vectors,
                query_vectors=query_vectors,
                device=device,
            )
            teacher = dense_scores(tensors['queries'], tensors['docs'])
            student = sparse_scores(
                model,
                tensors['queries'],
                tensors['docs'],
                normalize=args.score_normalize_sparse,
                mode=args.train_topk_mode,
                tau=topk_tau,
                impl=args.topk_impl,
                iters=args.topk_iters,
                value_transform=args.sparse_value_transform,
                raw_dot_weight=args.score_raw_dot_weight,
                overlap_weight=args.score_overlap_weight,
                doc_norm_weight=args.score_doc_norm_weight,
                doc_mass_weight=args.score_doc_mass_weight,
            )
            kl = masked_kl(
                student,
                teacher,
                tensors['mask'],
                student_temperature=args.student_temperature,
                teacher_temperature=args.teacher_temperature,
            )
            loss = loss + args.candidate_kl_weight * kl
            if (
                sparse_teacher is not None
                and sparse_teacher_args is not None
                and args.sparse_teacher_weight > 0.0
            ):
                # Support compression should preserve the already-promoted
                # sparse retrieval behavior, not just the dense geometry. This
                # optional teacher lets a lower-k student learn from the M90
                # k1024 sparse scorer while still keeping dense KL active.
                with torch.no_grad():
                    sparse_teacher_scores = sparse_scores(
                        sparse_teacher,
                        tensors['queries'],
                        tensors['docs'],
                        normalize=sparse_teacher_args.score_normalize_sparse,
                        mode=sparse_teacher_args.eval_topk_mode,
                        tau=sparse_teacher_args.topk_tau_end,
                        impl=sparse_teacher_args.topk_impl,
                        iters=sparse_teacher_args.topk_iters,
                        value_transform=(
                            sparse_teacher_args.sparse_value_transform
                        ),
                        raw_dot_weight=(
                            sparse_teacher_args.score_raw_dot_weight
                        ),
                        overlap_weight=sparse_teacher_args.score_overlap_weight,
                        doc_norm_weight=(
                            sparse_teacher_args.score_doc_norm_weight
                        ),
                        doc_mass_weight=(
                            sparse_teacher_args.score_doc_mass_weight
                        ),
                    )
                sparse_teacher_kl = masked_kl(
                    student,
                    sparse_teacher_scores,
                    tensors['mask'],
                    student_temperature=args.student_temperature,
                    teacher_temperature=args.teacher_temperature,
                )
                loss = loss + args.sparse_teacher_weight * sparse_teacher_kl
            if args.label_ce_weight > 0.0:
                # This is deliberately optional. KL preserves dense-teacher
                # shape, while a small CE term protects human-positive docs
                # from falling below the top ranks when dense scores are close.
                label_ce = multi_positive_ce(
                    student,
                    tensors['labels'],
                    tensors['mask'],
                    temperature=args.label_ce_temperature,
                )
                loss = loss + args.label_ce_weight * label_ce
            if args.label_margin_weight > 0.0:
                # Directly protects first-positive rank. Unlike CE, this asks
                # only that positive evidence beat the negative pool, so it is
                # a narrower MRR-oriented correction on top of teacher KL.
                label_margin = positive_margin_loss(
                    student,
                    tensors['labels'],
                    tensors['mask'],
                    margin=args.label_margin,
                )
                loss = loss + args.label_margin_weight * label_margin
            if args.pairwise_rank_weight > 0.0:
                rank_loss = top_rank_pairwise_loss(
                    student,
                    teacher,
                    tensors['mask'],
                    top_k=args.pairwise_top_k,
                    margin=args.pairwise_margin,
                )
                loss = loss + args.pairwise_rank_weight * rank_loss
        loss.backward()
        optimizer.step()
        losses['loss'].append(float(loss.detach().cpu()))
        losses['reconstruction'].append(float(recon.detach().cpu()))
        losses['activation_l1'].append(float(l1.detach().cpu()))
        losses['candidate_kl'].append(float(kl.detach().cpu()))
        losses['sparse_teacher_kl'].append(
            float(sparse_teacher_kl.detach().cpu()),
        )
        losses['label_ce'].append(float(label_ce.detach().cpu()))
        losses['label_margin'].append(float(label_margin.detach().cpu()))
        losses['pairwise_rank'].append(float(rank_loss.detach().cpu()))
    return {
        key: sum(values) / max(1, len(values))
        for key, values in losses.items()
    }


@torch.no_grad()
def evaluate(
    model: SparsePreservationSAE,
    rows: Sequence[CandidateExample],
    *,
    doc_vectors: dict[str, torch.Tensor],
    query_vectors: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    accum: dict[str, dict[str, list[float]]] = {
        'dense': defaultdict(list),
        'sparse': defaultdict(list),
    }
    by_family: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: {'dense': defaultdict(list), 'sparse': defaultdict(list)},
    )
    for batch_rows in batches(rows, batch_size=args.candidate_batch_rows):
        tensors = build_candidate_tensors(
            batch_rows,
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
            device=device,
        )
        dense = dense_scores(tensors['queries'], tensors['docs'])
        sparse = sparse_scores(
            model,
            tensors['queries'],
            tensors['docs'],
            normalize=args.score_normalize_sparse,
            mode=args.eval_topk_mode,
            tau=args.topk_tau_end,
            impl=args.topk_impl,
            iters=args.topk_iters,
            value_transform=args.sparse_value_transform,
            raw_dot_weight=args.score_raw_dot_weight,
            overlap_weight=args.score_overlap_weight,
            doc_norm_weight=args.score_doc_norm_weight,
            doc_mass_weight=args.score_doc_mass_weight,
        )
        dense = dense.masked_fill(~tensors['mask'], -1.0e9)
        sparse = sparse.masked_fill(~tensors['mask'], -1.0e9)
        for index, row in enumerate(batch_rows):
            for label, scores in [('dense', dense), ('sparse', sparse)]:
                metrics = ranking_metrics(scores[index], tensors['labels'][index])
                for key, value in metrics.items():
                    accum[label][key].append(value)
                    by_family[row.source_family][label][key].append(value)
    out = {
        label: {
            key: float(sum(values) / max(1, len(values)))
            for key, values in metrics.items()
        }
        for label, metrics in accum.items()
    }
    out['sparse_tax'] = {
        key: out['sparse'].get(key, 0.0) - out['dense'].get(key, 0.0)
        for key in sorted(set(out['dense']) | set(out['sparse']))
    }
    out['rows'] = len(rows)
    out['by_family'] = {
        family: {
            label: {
                key: float(sum(values) / max(1, len(values)))
                for key, values in metrics.items()
            }
            for label, metrics in labels.items()
        }
        for family, labels in by_family.items()
    }
    return out


def render_report(path: Path, payload: dict[str, Any]) -> None:
    metrics = payload['eval_metrics']
    lines = [
        '# M80-A2 Sparse Preservation Report',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `dense_checkpoint`: `{payload['dense_checkpoint']}`",
        f"- `latent_dims`: `{payload['arguments']['latent_dims']}`",
        f"- `active_dims`: `{payload['arguments']['active_dims']}`",
        f"- `train_topk_mode`: `{payload['arguments']['train_topk_mode']}`",
        f"- `eval_topk_mode`: `{payload['arguments']['eval_topk_mode']}`",
        f"- `topk_impl`: `{payload['arguments']['topk_impl']}`",
        f"- `topk_tau_start`: `{payload['arguments']['topk_tau_start']}`",
        f"- `topk_tau_end`: `{payload['arguments']['topk_tau_end']}`",
        f"- `sparse_value_transform`: `{payload['arguments']['sparse_value_transform']}`",
        f"- `score_raw_dot_weight`: `{payload['arguments']['score_raw_dot_weight']}`",
        f"- `score_overlap_weight`: `{payload['arguments']['score_overlap_weight']}`",
        f"- `score_doc_norm_weight`: `{payload['arguments']['score_doc_norm_weight']}`",
        f"- `score_doc_mass_weight`: `{payload['arguments']['score_doc_mass_weight']}`",
        f"- `sparse_checkpoint`: `{payload['arguments'].get('sparse_checkpoint')}`",
        f"- `sparse_teacher_checkpoint`: `{payload['arguments'].get('sparse_teacher_checkpoint')}`",
        f"- `sparse_teacher_weight`: `{payload['arguments']['sparse_teacher_weight']}`",
        f"- `pairwise_rank_weight`: `{payload['arguments']['pairwise_rank_weight']}`",
        f"- `label_ce_weight`: `{payload['arguments']['label_ce_weight']}`",
        f"- `label_margin_weight`: `{payload['arguments']['label_margin_weight']}`",
        f"- `eval_every_epoch`: `{payload['arguments']['eval_every_epoch']}`",
        f"- `selected_epoch`: `{payload.get('selected_epoch', 0)}`",
        f"- `selection_metric`: `{payload.get('selection_metric')}`",
        f"- `selection_score`: `{payload.get('selection_score')}`",
        f"- `eval_selection_score`: `{payload.get('eval_selection_score')}`",
        f"- `train_rows`: `{payload['train_rows']}`",
        f"- `eval_rows`: `{payload['eval_rows']}`",
        '',
        '## Dense vs Sparse Candidate Metrics',
        '',
        '| Source | Recall@10 | MRR | NDCG@10 |',
        '| --- | ---: | ---: | ---: |',
    ]
    for source in ['dense', 'sparse']:
        row = metrics[source]
        lines.append(
            f"| `{source}` | {row.get('recall_at_10', 0.0):.4f} | "
            f"{row.get('mrr', 0.0):.4f} | "
            f"{row.get('ndcg_at_10', 0.0):.4f} |"
        )
    tax = metrics['sparse_tax']
    lines.extend(
        [
            '',
            '## Sparse Tax',
            '',
            '| Metric | Sparse - dense |',
            '| --- | ---: |',
            f"| `recall_at_10` | {tax.get('recall_at_10', 0.0):+.4f} |",
            f"| `mrr` | {tax.get('mrr', 0.0):+.4f} |",
            f"| `ndcg_at_10` | {tax.get('ndcg_at_10', 0.0):+.4f} |",
            '',
            '## Source-Family Breakdown',
            '',
            '| Family | Source | Recall@10 | MRR | NDCG@10 |',
            '| --- | --- | ---: | ---: | ---: |',
        ]
    )
    for family, family_metrics in sorted(metrics['by_family'].items()):
        for source in ['dense', 'sparse']:
            row = family_metrics[source]
            lines.append(
                f"| `{family}` | `{source}` | "
                f"{row.get('recall_at_10', 0.0):.4f} | "
                f"{row.get('mrr', 0.0):.4f} | "
                f"{row.get('ndcg_at_10', 0.0):.4f} |"
            )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    ensure_dir(args.output_dir)
    device = choose_device(args.device)
    documents = load_text_rows(args.corpus_dir / 'documents.jsonl')
    queries = load_text_rows(args.corpus_dir / 'queries.jsonl')
    examples = load_candidate_rows(args.corpus_dir / 'candidate_rows.jsonl')
    train_rows = [row for row in examples if row.split == 'train']
    eval_rows = [row for row in examples if row.split != 'train'] or train_rows
    train_rows = cap_sequence(train_rows, limit=args.max_train_rows)
    eval_rows = cap_sequence(eval_rows, limit=args.max_eval_rows)
    candidate_rows = [*train_rows, *eval_rows]
    documents_to_encode = subset_text_rows(
        documents,
        required_ids=required_document_ids(candidate_rows),
        fill_limit=args.max_text_records,
    )
    queries_to_encode = subset_text_rows(
        queries,
        required_ids=required_query_ids(candidate_rows),
        fill_limit=args.max_text_records,
    )

    if args.dense_cache_dir:
        doc_vectors = load_dense_cache_split(
            args.dense_cache_dir,
            label='documents',
            required_ids=required_document_ids(candidate_rows),
            fill_limit=args.max_text_records,
        )
        query_vectors = load_dense_cache_split(
            args.dense_cache_dir,
            label='queries',
            required_ids=required_query_ids(candidate_rows),
            fill_limit=args.max_text_records,
        )
    else:
        dense_model, dense_args = load_dense_student(
            args.dense_checkpoint,
            device=device,
        )
        doc_vectors = encode_rows(
            dense_model,
            documents_to_encode,
            prefix=str(dense_args.document_prefix),
            batch_size=int(dense_args.encode_batch_size),
        )
        query_vectors = encode_rows(
            dense_model,
            queries_to_encode,
            prefix=str(dense_args.query_prefix),
            batch_size=int(dense_args.encode_batch_size),
        )
    text_vectors = list(doc_vectors.values()) + list(query_vectors.values())
    text_vectors = cap_sequence(text_vectors, limit=args.max_text_records)
    matrix = torch.stack(text_vectors).float()
    dataset = TensorDataset(matrix)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    sae = SparsePreservationSAE(
        input_dim=matrix.shape[-1],
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
    ).to(device)
    if args.sparse_checkpoint is not None:
        sparse_payload = torch.load(
            args.sparse_checkpoint,
            map_location=torch.device(device),
            weights_only=False,
        )
        sae.load_state_dict(sparse_payload['state_dict'])
    sparse_teacher: SparsePreservationSAE | None = None
    sparse_teacher_args: argparse.Namespace | None = None
    if args.sparse_teacher_checkpoint is not None:
        teacher_payload = torch.load(
            args.sparse_teacher_checkpoint,
            map_location=torch.device(device),
            weights_only=False,
        )
        sparse_teacher_args = argparse.Namespace(
            **teacher_payload['arguments'],
        )
        if int(teacher_payload['input_dim']) != int(matrix.shape[-1]):
            raise ValueError(
                'sparse teacher input dimension differs from training data: '
                f"{teacher_payload['input_dim']} != {int(matrix.shape[-1])}",
            )
        sparse_teacher = SparsePreservationSAE(
            input_dim=int(teacher_payload['input_dim']),
            latent_dims=int(sparse_teacher_args.latent_dims),
            active_dims=int(sparse_teacher_args.active_dims),
        ).to(device)
        sparse_teacher.load_state_dict(teacher_payload['state_dict'])
        sparse_teacher.eval()
        for parameter in sparse_teacher.parameters():
            parameter.requires_grad_(False)
        if args.sparse_teacher_baseline_scoring:
            sparse_teacher_args.score_raw_dot_weight = 0.0
            sparse_teacher_args.score_overlap_weight = 0.0
            sparse_teacher_args.score_doc_norm_weight = 0.0
            sparse_teacher_args.score_doc_mass_weight = 0.0
            sparse_teacher_args.score_normalize_sparse = True
    optimizer = torch.optim.AdamW(
        sae.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    aim_run = make_aim_run(
        args=args,
        run_kind='m80_sparse_preservation',
        hparams={
            'arguments': {
                key: clean_argument_value(value)
                for key, value in vars(args).items()
            },
            'train_rows': len(train_rows),
            'eval_rows': len(eval_rows),
            'text_records': len(text_vectors),
            'input_dim': int(matrix.shape[-1]),
        },
    )
    history = []
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_score = float('-inf')
    best_eval_metrics: dict[str, Any] | None = None
    started = time.perf_counter()
    for epoch in range(args.epochs):
        topk_tau = topk_tau_for_epoch(args, epoch)
        metrics = train_epoch(
            sae,
            sparse_teacher=sparse_teacher,
            sparse_teacher_args=sparse_teacher_args,
            text_loader=loader,
            candidate_rows=train_rows,
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
            optimizer=optimizer,
            args=args,
            device=device,
            topk_tau=topk_tau,
            epoch_index=epoch,
        )
        metrics['epoch'] = epoch + 1
        metrics['topk_tau'] = topk_tau
        if (
            args.eval_every_epoch > 0
            and (epoch + 1) % args.eval_every_epoch == 0
        ):
            epoch_eval = evaluate(
                sae,
                eval_rows,
                doc_vectors=doc_vectors,
                query_vectors=query_vectors,
                args=args,
                device=device,
            )
            score = selection_score(
                epoch_eval,
                metric_name=args.selection_metric,
                active_dims=args.active_dims,
                budget_reference=args.selection_budget_reference,
                budget_penalty=args.selection_budget_penalty,
            )
            metrics[f'eval_sparse_{args.selection_metric}'] = score
            metrics['eval_sparse_tax_ndcg_at_10'] = float(
                epoch_eval['sparse_tax'].get('ndcg_at_10', 0.0),
            )
            metrics['eval_sparse_tax_mrr'] = float(
                epoch_eval['sparse_tax'].get('mrr', 0.0),
            )
            metrics['eval_sparse_tax_recall_at_10'] = float(
                epoch_eval['sparse_tax'].get('recall_at_10', 0.0),
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch + 1
                best_eval_metrics = epoch_eval
                if args.select_best_eval:
                    best_state = copy_state_dict_to_cpu(sae)
        history.append(metrics)
        track_aim_metrics(
            aim_run,
            metrics,
            step=epoch + 1,
            context={'phase': 'train'},
        )
        if args.eval_every_epoch > 0:
            eval_metrics_for_aim = {
                key: value
                for key, value in metrics.items()
                if key.startswith('eval_sparse_')
            }
            track_aim_metrics(
                aim_run,
                eval_metrics_for_aim,
                step=epoch + 1,
                context={'phase': 'eval_summary'},
            )
        print(json.dumps(metrics, sort_keys=True), flush=True)

    if args.select_best_eval and best_state is not None:
        sae.load_state_dict(best_state)
    eval_metrics = evaluate(
        sae,
        eval_rows,
        doc_vectors=doc_vectors,
        query_vectors=query_vectors,
        args=args,
        device=device,
    )
    eval_selection_score = selection_score(
        eval_metrics,
        metric_name=args.selection_metric,
        active_dims=args.active_dims,
        budget_reference=args.selection_budget_reference,
        budget_penalty=args.selection_budget_penalty,
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'dense_checkpoint': str(args.dense_checkpoint),
        'corpus_dir': str(args.corpus_dir),
        'output_dir': str(args.output_dir),
        'train_rows': len(train_rows),
        'eval_rows': len(eval_rows),
        'text_records': len(text_vectors),
        'selected_epoch': best_epoch if args.select_best_eval else 0,
        'selection_metric': args.selection_metric,
        'selection_score': best_score if best_epoch > 0 else None,
        'eval_selection_score': eval_selection_score,
        'arguments': {
            key: clean_argument_value(value)
            for key, value in vars(args).items()
        },
        'train_history': history,
        'eval_metrics': eval_metrics,
    }
    if best_eval_metrics is not None:
        payload['best_eval_metrics'] = best_eval_metrics
    if aim_run is not None:
        aim_run['selected_epoch'] = payload['selected_epoch']
        aim_run['selection_metric'] = payload['selection_metric']
        aim_run['selection_score'] = payload['selection_score']
        aim_run['eval_selection_score'] = payload['eval_selection_score']
        aim_run['output_dir'] = str(args.output_dir)
    track_aim_metrics(
        aim_run,
        aim_eval_metrics(eval_metrics, prefix='final_eval'),
        step=max(1, args.epochs),
        context={'phase': 'final_eval'},
    )
    write_json(args.output_dir / 'metrics.json', payload)
    if args.save_checkpoint:
        torch.save(
            {
                'state_dict': sae.state_dict(),
                'arguments': payload['arguments'],
                'input_dim': int(matrix.shape[-1]),
            },
            args.output_dir / 'm80_sparse_sae.pt',
        )
        if args.select_best_eval and best_state is not None:
            torch.save(
                {
                    'state_dict': best_state,
                    'arguments': payload['arguments'],
                    'input_dim': int(matrix.shape[-1]),
                    'selected_epoch': best_epoch,
                    'selection_metric': args.selection_metric,
                    'selection_score': best_score,
                },
                args.output_dir / 'm80_sparse_sae.best.pt',
            )
    render_report(args.output_dir / 'summary.md', payload)
    print(f'wrote M80-A2 sparse preservation -> {args.output_dir}')
    print(json.dumps(eval_metrics, indent=2, sort_keys=True))
    close_aim_run(aim_run)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
