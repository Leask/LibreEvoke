#!/usr/bin/env python3
"""M526 corpus-only dense-derived posting teacher fit.

This is the corrected first-stage gate for the text-to-posting route:

    corpus text -> PPLX root + small adapter -> deterministic dense posting

The training rows are documents only.  Queries, qrels, BM25, route positives,
and ranking losses are intentionally excluded.  The goal is to answer a
narrow question before doing another route run: can the encoder/head reproduce
the posting target that we already know how to derive from dense embeddings?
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
from torch import nn
from torch.utils.data import DataLoader, Dataset

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    pca_rotation,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import (
    parse_csv,
    safe_normalize,
    teacher_surface,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m526-corpus-posting-teacher-fit')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
M549_TAIL_IDENTITY_DIMS = 768
M549_TAIL_GAMMA = 1.02562527
TARGET_MODES = ('dense_signed', 'doc_pca_signed', 'm549_tail768_signed')


@dataclass(frozen=True)
class CorpusRow:
    text: str
    dense_target: np.ndarray
    support_target: np.ndarray
    task: str


@dataclass(frozen=True)
class CorpusTask:
    dense_target: np.ndarray
    eval_indices: np.ndarray
    ids: Sequence[str]
    support_target: np.ndarray
    target_metadata: dict[str, Any]
    task: str
    texts: Sequence[str]
    train_indices: np.ndarray


class CorpusDataset(Dataset[CorpusRow]):
    def __init__(self, rows: Sequence[CorpusRow]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> CorpusRow:
        return self.rows[index]


class DenseOutputPostingEncoder(nn.Module):
    """Project PPLX hidden states to dense, then derive posting from dense."""

    def __init__(
        self,
        *,
        base_model: Any,
        dense_dims: int,
        posting_init_identity: bool,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        hidden_dims = int(base_model.config.hidden_size)
        self.dense_head = nn.Linear(hidden_dims, dense_dims, bias=False)
        self.posting_head = nn.Linear(dense_dims, dense_dims, bias=False)
        if hidden_dims == dense_dims:
            with torch.no_grad():
                self.dense_head.weight.copy_(torch.eye(dense_dims))
        if posting_init_identity:
            with torch.no_grad():
                self.posting_head.weight.copy_(torch.eye(dense_dims))

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = m509.mean_pool(outputs.last_hidden_state, attention_mask)
        hidden = F.normalize(hidden, p=2.0, dim=1, eps=1.0e-12)
        dense = F.normalize(self.dense_head(hidden), p=2.0, dim=1, eps=1.0e-12)
        support = self.posting_head(dense)
        return dense, support


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M526 corpus-only posting teacher-fit gate.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--target-modes', default='dense_signed')
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument('--model-revision', default=None)
    parser.add_argument('--fix-mistral-regex', action='store_true')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--adapter', choices=('head', 'lora'), default='head')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--support-hidden-dims', type=int, default=2048)
    parser.add_argument('--train-last-layers', type=int, default=0)
    parser.add_argument('--lora-rank', type=int, default=8)
    parser.add_argument('--lora-alpha', type=float, default=16.0)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--dropout', type=float, default=0.02)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=4096)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--train-batch-size', type=int, default=4)
    parser.add_argument('--project-batch-size', type=int, default=16)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=5.0e-6)
    parser.add_argument('--head-learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--dense-cosine-weight', type=float, default=0.35)
    parser.add_argument('--dense-mse-weight', type=float, default=0.35)
    parser.add_argument('--support-cosine-weight', type=float, default=0.80)
    parser.add_argument('--support-mse-weight', type=float, default=1.00)
    parser.add_argument('--active-bce-weight', type=float, default=0.40)
    parser.add_argument('--active-magnitude-weight', type=float, default=0.80)
    parser.add_argument('--inactive-weight', type=float, default=0.05)
    parser.add_argument('--sign-weight', type=float, default=0.35)
    parser.add_argument('--active-temperature', type=float, default=0.03)
    parser.add_argument('--sign-temperature', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=5260)
    parser.add_argument(
        '--json-name',
        default='m526_corpus_posting_teacher_fit.json',
    )
    parser.add_argument(
        '--report-name',
        default='m526_corpus_posting_teacher_fit.md',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m526] {message}', flush=True)


def l2_normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1.0e-12)).astype(np.float32)


def m549_tail768_support_target(dense: np.ndarray) -> np.ndarray:
    matrix = dense.astype(np.float32, copy=False)
    transformed = np.sign(matrix) * np.power(
        np.maximum(np.abs(matrix), 1.0e-12),
        M549_TAIL_GAMMA,
    )
    top_k = min(M549_TAIL_IDENTITY_DIMS, matrix.shape[1])
    if top_k >= matrix.shape[1]:
        return l2_normalize(matrix.copy())
    indices = np.argpartition(np.abs(matrix), -top_k, axis=1)[:, -top_k:]
    row_indices = np.arange(matrix.shape[0])[:, None]
    transformed[row_indices, indices] = matrix[row_indices, indices]
    return l2_normalize(transformed.astype(np.float32, copy=False))


def target_active_indices(values: np.ndarray, active_dims: int) -> np.ndarray:
    if active_dims <= 0 or active_dims >= values.shape[1]:
        return np.tile(np.arange(values.shape[1]), (values.shape[0], 1))
    return np.argpartition(np.abs(values), -active_dims, axis=1)[:, -active_dims:]


def active_mask(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return torch.ones_like(values)
    indices = torch.topk(values.abs(), active_dims, dim=-1).indices
    return torch.zeros_like(values).scatter_(-1, indices, 1.0)


def split_doc_indices(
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
    eval_rows = np.asarray(sorted(remaining[:eval_count].tolist()), dtype=np.int64)
    return train, eval_rows


def build_support_target(
    dense: np.ndarray,
    *,
    mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if mode == 'dense_signed':
        return dense.astype(np.float32, copy=True), {
            'target': 'row_int8_dense_coordinates',
        }
    if mode == 'doc_pca_signed':
        rotation = pca_rotation(dense)
        return (dense @ rotation).astype(np.float32), {
            'target': 'doc_pca_signed_coordinates',
            'rotation_shape': list(rotation.shape),
        }
    if mode == 'm549_tail768_signed':
        return m549_tail768_support_target(dense), {
            'target': 'm549_tail768_1p025625_signed_coordinates',
            'tail_gamma': M549_TAIL_GAMMA,
            'tail_identity_dims': M549_TAIL_IDENTITY_DIMS,
        }
    raise ValueError(f'unknown target mode: {mode}')


def build_corpus_tasks(
    *,
    args: argparse.Namespace,
    mode: str,
) -> list[CorpusTask]:
    tasks = []
    for task in parse_csv(args.tasks):
        root = args.shared_root / task
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
        log(f'{mode}: load {task}')
        rows = load_matrix_rows(root / 'documents.jsonl')
        dense = teacher_surface(args.teacher_surface, safe_normalize(rows.matrix))
        support, metadata = build_support_target(dense, mode=mode)
        train_indices, eval_indices = split_doc_indices(
            len(rows.ids),
            eval_limit=args.eval_doc_rows,
            seed=args.seed + sum(ord(ch) for ch in task + mode),
            train_limit=args.max_doc_rows_per_task,
        )
        tasks.append(CorpusTask(
            dense_target=dense.astype(np.float32, copy=False),
            eval_indices=eval_indices,
            ids=rows.ids,
            support_target=support.astype(np.float32, copy=False),
            target_metadata={
                **metadata,
                'mode': mode,
                'teacher_surface': args.teacher_surface,
            },
            task=task,
            texts=rows.texts,
            train_indices=train_indices,
        ))
    return tasks


def build_rows(tasks: Sequence[CorpusTask]) -> list[CorpusRow]:
    rows = []
    for item in tasks:
        for index in item.train_indices.tolist():
            rows.append(CorpusRow(
                dense_target=item.dense_target[int(index)].copy(),
                support_target=item.support_target[int(index)].copy(),
                task=item.task,
                text=item.texts[int(index)],
            ))
    return rows


def collate_rows(
    rows: Sequence[CorpusRow],
    *,
    args: argparse.Namespace,
    tokenizer: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    texts = [row.text[:args.max_chars] for row in rows]
    encoded = tokenizer(
        texts,
        max_length=args.max_seq_length,
        padding=True,
        truncation=True,
        return_tensors='pt',
    )
    dense_targets = torch.tensor(
        l2_normalize(np.asarray([row.dense_target for row in rows], dtype=np.float32)),
        dtype=torch.float32,
    )
    support_targets = torch.tensor(
        np.asarray([row.support_target for row in rows], dtype=np.float32),
        dtype=torch.float32,
    )
    return encoded['input_ids'], encoded['attention_mask'], dense_targets, support_targets


def teacher_fit_losses(
    *,
    args: argparse.Namespace,
    dense_pred: torch.Tensor,
    dense_target: torch.Tensor,
    support_pred: torch.Tensor,
    support_target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    dense_cosine = 1.0 - torch.sum(dense_pred * dense_target, dim=1).mean()
    dense_mse = F.mse_loss(dense_pred, dense_target)
    support_norm = F.normalize(support_pred, dim=1, eps=1.0e-12)
    target_norm = F.normalize(support_target, dim=1, eps=1.0e-12)
    support_cosine = 1.0 - torch.sum(support_norm * target_norm, dim=1).mean()
    support_mse = F.mse_loss(support_pred, support_target)
    target_mask = active_mask(support_target, args.active_dims)
    active_logits = support_pred.abs() / max(args.active_temperature, 1.0e-6)
    active_bce = F.binary_cross_entropy_with_logits(active_logits, target_mask)
    active_magnitude = F.mse_loss(
        support_pred * target_mask,
        support_target * target_mask,
    )
    inactive = torch.mean((support_pred * (1.0 - target_mask)) ** 2)
    target_sign = support_target.sign()
    sign_margin = support_pred * target_sign / max(args.sign_temperature, 1.0e-6)
    sign_loss = (F.softplus(-sign_margin) * target_mask).sum()
    sign_loss = sign_loss / target_mask.sum().clamp_min(1.0)
    loss = (
        args.dense_cosine_weight * dense_cosine
        + args.dense_mse_weight * dense_mse
        + args.support_cosine_weight * support_cosine
        + args.support_mse_weight * support_mse
        + args.active_bce_weight * active_bce
        + args.active_magnitude_weight * active_magnitude
        + args.inactive_weight * inactive
        + args.sign_weight * sign_loss
    )
    return {
        'active_bce': active_bce,
        'active_magnitude': active_magnitude,
        'dense_cosine': dense_cosine,
        'dense_mse': dense_mse,
        'inactive': inactive,
        'loss': loss,
        'sign': sign_loss,
        'support_cosine': support_cosine,
        'support_mse': support_mse,
    }


def build_model(
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[DenseOutputPostingEncoder, Any, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        **m509.tokenizer_load_kwargs(args),
    )
    load_kwargs = m509.model_load_kwargs(args)
    try:
        base_model = AutoModel.from_pretrained(
            args.model_name,
            attn_implementation='eager',
            **load_kwargs,
        )
    except TypeError:
        base_model = AutoModel.from_pretrained(args.model_name, **load_kwargs)

    if args.adapter == 'lora':
        if args.train_last_layers <= 0:
            args.train_last_layers = 2
        installed = m510.install_lora(
            base_model,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            layers=args.train_last_layers,
            rank=args.lora_rank,
        )
        metadata = {
            'adapter': 'lora',
            'lora_alpha': args.lora_alpha,
            'lora_dropout': args.lora_dropout,
            'lora_modules': installed,
            'lora_rank': args.lora_rank,
            'train_last_layers': args.train_last_layers,
        }
    else:
        m509.configure_trainable_layers(base_model, args.train_last_layers)
        installed = []
        metadata = {
            'adapter': 'head',
            'lora_modules': installed,
            'train_last_layers': args.train_last_layers,
        }
    model = DenseOutputPostingEncoder(
        base_model=base_model,
        dense_dims=dense_dims,
        posting_init_identity=True,
    )
    return model, tokenizer, {
        **metadata,
        'posting_head': 'dense_output_linear',
        'posting_init': 'identity',
    }


def optimizer_groups(
    model: DenseOutputPostingEncoder,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    head_params = (
        list(model.dense_head.parameters())
        + list(model.posting_head.parameters())
    )
    groups = [{'params': head_params, 'lr': args.head_learning_rate}]
    base_params = [
        parameter
        for parameter in model.base_model.parameters()
        if parameter.requires_grad
    ]
    if base_params:
        groups.append({'params': base_params, 'lr': args.learning_rate})
    return groups


def train_model(
    rows: Sequence[CorpusRow],
    *,
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[DenseOutputPostingEncoder, Any, dict[str, Any]]:
    torch.manual_seed(args.seed)
    device = m509.resolve_device(args.device)
    model, tokenizer, adapter = build_model(args, dense_dims)
    model.to(device)
    loader = DataLoader(
        CorpusDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_rows(batch, tokenizer=tokenizer, args=args),
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )
    trace_keys = [
        'active_bce',
        'active_magnitude',
        'dense_cosine',
        'dense_mse',
        'inactive',
        'loss',
        'sign',
        'support_cosine',
        'support_mse',
    ]
    traces: dict[str, list[float]] = {key: [] for key in trace_keys}
    model.train()
    for epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in trace_keys}
        for raw_batch in loader:
            input_ids, attention_mask, dense_target, support_target = [
                value.to(device)
                for value in raw_batch
            ]
            dense_pred, support_pred = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            losses = teacher_fit_losses(
                args=args,
                dense_pred=dense_pred,
                dense_target=dense_target,
                support_pred=support_pred,
                support_target=support_target,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key in trace_keys:
                epoch_values[key].append(float(losses[key].detach().cpu()))
        for key, values in epoch_values.items():
            traces[key].append(round(float(np.mean(values)), 8))
        log(
            f'epoch {epoch + 1}/{args.epochs}: '
            f"loss={traces['loss'][-1]:.6f} "
            f"support={traces['support_cosine'][-1]:.6f} "
            f"sign={traces['sign'][-1]:.6f}",
        )
    model.eval()
    model.cpu()
    total, trainable = m509.count_parameters(model)
    return model, tokenizer, {
        **adapter,
        'device': str(device),
        'epochs': args.epochs,
        'rows': len(rows),
        'total_parameters': total,
        'trainable_parameters': trainable,
        **{f'{key}_trace': value for key, value in traces.items()},
    }


def sign_accuracy_on_target_active(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    indices = target_active_indices(target, active_dims)
    scores = []
    for row, dims in enumerate(indices):
        pred_sign = np.sign(predicted[row, dims])
        target_sign = np.sign(target[row, dims])
        scores.append(float(np.mean(pred_sign == target_sign)))
    return float(np.mean(scores)) if scores else 0.0


def active_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    pred_indices = target_active_indices(predicted, active_dims)
    target_indices = target_active_indices(target, active_dims)
    scores = []
    for left, right in zip(pred_indices, target_indices, strict=True):
        scores.append(len(set(left.tolist()) & set(right.tolist())) / len(right))
    return float(np.mean(scores)) if scores else 0.0


def signed_active_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    pred_indices = target_active_indices(predicted, active_dims)
    target_indices = target_active_indices(target, active_dims)
    scores = []
    for row, (left, right) in enumerate(zip(pred_indices, target_indices, strict=True)):
        pred_pairs = {
            (int(dim), int(np.sign(predicted[row, int(dim)])))
            for dim in left.tolist()
        }
        target_pairs = {
            (int(dim), int(np.sign(target[row, int(dim)])))
            for dim in right.tolist()
        }
        scores.append(len(pred_pairs & target_pairs) / len(target_pairs))
    return float(np.mean(scores)) if scores else 0.0


def active_magnitude_cosine(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    indices = target_active_indices(target, active_dims)
    scores = []
    for row, dims in enumerate(indices):
        pred_values = predicted[row, dims]
        target_values = target[row, dims]
        pred_norm = np.linalg.norm(pred_values)
        target_norm = np.linalg.norm(target_values)
        if pred_norm <= 0.0 or target_norm <= 0.0:
            scores.append(0.0)
        else:
            scores.append(float(np.dot(pred_values, target_values) / pred_norm / target_norm))
    return float(np.mean(scores)) if scores else 0.0


@torch.no_grad()
def project_task(
    *,
    args: argparse.Namespace,
    model: DenseOutputPostingEncoder,
    task: CorpusTask,
    tokenizer: Any,
) -> tuple[np.ndarray, np.ndarray]:
    texts = [task.texts[int(index)] for index in task.eval_indices.tolist()]
    return m509.project_texts(
        args=args,
        model=model,
        query=False,
        texts=texts,
        tokenizer=tokenizer,
    )


def evaluate_model(
    tasks: Sequence[CorpusTask],
    *,
    args: argparse.Namespace,
    model: DenseOutputPostingEncoder,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    units = []
    for task in tasks:
        log(f'{task.task}: evaluate docs={len(task.eval_indices)}')
        pred_dense, pred_support = project_task(
            args=args,
            model=model,
            task=task,
            tokenizer=tokenizer,
        )
        target_dense = task.dense_target[task.eval_indices]
        target_support = task.support_target[task.eval_indices]
        units.append({
            'diagnostics': {
                'active_jaccard': m509.active_jaccard(
                    pred_support,
                    target_support,
                    args.active_dims,
                ),
                'active_magnitude_cosine': active_magnitude_cosine(
                    pred_support,
                    target_support,
                    args.active_dims,
                ),
                'active_recall': active_recall(
                    pred_support,
                    target_support,
                    args.active_dims,
                ),
                'dense_cosine': m509.row_cosine(pred_dense, target_dense),
                'dense_mse': m509.mse(pred_dense, target_dense),
                'sign_accuracy_on_target_active': sign_accuracy_on_target_active(
                    pred_support,
                    target_support,
                    args.active_dims,
                ),
                'signed_active_recall': signed_active_recall(
                    pred_support,
                    target_support,
                    args.active_dims,
                ),
                'support_cosine': m509.row_cosine(pred_support, target_support),
                'support_mse': m509.mse(pred_support, target_support),
            },
            'eval_docs': int(len(task.eval_indices)),
            'target_metadata': task.target_metadata,
            'task': task.task,
            'train_docs': int(len(task.train_indices)),
        })
    return units


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not units:
        return {}
    keys = sorted(units[0]['diagnostics'])
    return {
        key: float(np.mean([float(unit['diagnostics'][key]) for unit in units]))
        for key in keys
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M526 Corpus Posting Teacher Fit',
        '',
        'M526 is query-independent corpus distillation.  It trains only from',
        'document text to deterministic dense-derived posting targets; qrels,',
        'BM25, route positives, and ranking losses are not used.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Target mode: `{payload['target_mode']}`",
        f"- Adapter: `{payload['training']['adapter']}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        f"- Model revision: `{payload['config']['model_revision']}`",
        f"- Train rows: `{payload['training']['rows']}`",
        f"- Trainable parameters: `{payload['training']['trainable_parameters']}`",
        '',
        '## Macro Teacher-Fit Diagnostics',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key, value in sorted(payload['summary'].items()):
        lines.append(f'| `{key}` | {float(value):.5f} |')
    lines.extend([
        '',
        '## Task Diagnostics',
        '',
        '| Task | Dense Cos | Support Cos | Active Jaccard | Active Recall | '
        'Signed Active Recall | Sign Acc | Active Mag Cos |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['dense_cosine']):.5f} | "
            f"{float(row['support_cosine']):.5f} | "
            f"{float(row['active_jaccard']):.5f} | "
            f"{float(row['active_recall']):.5f} | "
            f"{float(row['signed_active_recall']):.5f} | "
            f"{float(row['sign_accuracy_on_target_active']):.5f} | "
            f"{float(row['active_magnitude_cosine']):.5f} |",
        )
    lines.extend([
        '',
        '## Training Trace',
        '',
        f"`{payload['training']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_mode(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    started = time.perf_counter()
    tasks = build_corpus_tasks(args=args, mode=mode)
    rows = build_rows(tasks)
    if not rows:
        raise ValueError('no corpus training rows collected')
    dense_dims = int(tasks[0].dense_target.shape[1])
    log(f'{mode}: train rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, training = train_model(rows, args=args, dense_dims=dense_dims)
    units = evaluate_model(tasks, args=args, model=model, tokenizer=tokenizer)
    return {
        'config': {
            'active_dims': args.active_dims,
            'adapter': args.adapter,
            'eval_doc_rows': args.eval_doc_rows,
            'fix_mistral_regex': args.fix_mistral_regex,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'shared_root': str(args.shared_root),
            'tasks': [task.task for task in tasks],
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize(units),
        'target_mode': mode,
        'training': training,
        'units': units,
    }


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    modes = parse_csv(args.target_modes)
    unknown = [mode for mode in modes if mode not in TARGET_MODES]
    if unknown:
        raise ValueError(f'unknown target modes: {unknown}')
    payloads = []
    for mode in modes:
        payload = run_mode(args, mode)
        payloads.append(payload)
        suffix = mode if len(modes) > 1 else ''
        json_name = args.json_name
        report_name = args.report_name
        if suffix:
            json_name = json_name.replace('.json', f'_{suffix}.json')
            report_name = report_name.replace('.md', f'_{suffix}.md')
        write_json(args.output_root / json_name, payload)
        render_markdown(args.output_root / report_name, payload)
        print({mode: payload['summary']})
    if len(payloads) > 1:
        write_json(args.output_root / args.json_name, {'modes': payloads})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
