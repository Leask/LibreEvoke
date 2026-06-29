#!/usr/bin/env python3
"""M509 PPLX-root direct posting encoder smoke.

M508 proved that the useful pressure belongs in the posting/support head, not
in a posthoc admission gate.  M509 starts the raw text stage cautiously:

    text -> PPLX root -> dense head + direct support/posting head

The first smoke freezes the PPLX root and trains only lightweight heads against
row-int8 dense plus M508 direct posting targets.  If this passes, the next
variant can unfreeze last layers or add LoRA adapters.  BM25 and qrels are not
training inputs.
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

import research_sae_m508_direct_posting_head as m508
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    top_indices,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import (
    build_structural_surface,
    parse_csv,
    safe_normalize,
    split_queries,
    teacher_surface,
)
from research_sae_m506b_candidate_support_head import (
    project_support,
    train_support_head,
)
from research_sae_m506d_adaptive_fanout import args_with_prefix


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m509-pplx-direct-posting-encoder')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'


@dataclass(frozen=True)
class DirectPostingRow:
    text: str
    dense_target: np.ndarray
    support_target: np.ndarray
    query: bool
    task_index: int


@dataclass(frozen=True)
class DirectTaskTargets:
    doc_dense: np.ndarray
    doc_support: np.ndarray
    doc_texts: Sequence[str]
    name: str
    query_dense: np.ndarray
    query_support: np.ndarray
    query_texts: Sequence[str]
    training: dict[str, Any]


class DirectPostingDataset(Dataset[DirectPostingRow]):
    def __init__(self, rows: Sequence[DirectPostingRow]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> DirectPostingRow:
        return self.rows[index]


class PplxDirectPostingEncoder(nn.Module):
    def __init__(
        self,
        *,
        base_model: Any,
        dense_dims: int,
        dropout: float,
        support_hidden_dims: int,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        hidden_dims = int(base_model.config.hidden_size)
        self.dense_head = nn.Linear(hidden_dims, dense_dims, bias=False)
        self.support_head = nn.Sequential(
            nn.LayerNorm(hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, support_hidden_dims),
            nn.GELU(),
            nn.LayerNorm(support_hidden_dims),
            nn.Dropout(dropout),
            nn.Linear(support_hidden_dims, dense_dims, bias=False),
        )
        if hidden_dims == dense_dims:
            with torch.no_grad():
                self.dense_head.weight.copy_(torch.eye(dense_dims))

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
        hidden = mean_pool(outputs.last_hidden_state, attention_mask)
        hidden = F.normalize(hidden, p=2.0, dim=1, eps=1.0e-12)
        dense = F.normalize(self.dense_head(hidden), p=2.0, dim=1, eps=1.0e-12)
        support = self.support_head(hidden)
        return dense, support


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M509 PPLX direct posting encoder smoke.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument('--model-revision', default=None)
    parser.add_argument('--fix-mistral-regex', action='store_true')
    parser.add_argument('--query-prefix', default='query: ')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--variant', default='rotation_residual')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--hidden-dims', type=int, default=1024)
    parser.add_argument('--support-hidden-dims', type=int, default=2048)
    parser.add_argument('--sketch-dims', type=int, default=128)
    parser.add_argument('--base-prefix', type=int, default=256)
    parser.add_argument('--high-prefix', type=int, default=768)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--positive-k', type=int, default=100)
    parser.add_argument('--winner-k', type=int, default=160)
    parser.add_argument('--teacher-pool-k', type=int, default=512)
    parser.add_argument('--structural-negative-k', type=int, default=512)
    parser.add_argument('--random-negatives', type=int, default=256)
    parser.add_argument('--winner-weight', type=float, default=2.0)
    parser.add_argument('--teacher-weight', type=float, default=4.0)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-target-groups', type=int, default=96)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=1024)
    parser.add_argument('--max-query-rows-per-task', type=int, default=256)
    parser.add_argument('--query-repeat', type=int, default=4)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--eval-query-rows', type=int, default=128)
    parser.add_argument('--target-epochs', type=int, default=4)
    parser.add_argument('--target-batch-size', type=int, default=8)
    parser.add_argument('--target-learning-rate', type=float, default=4.0e-4)
    parser.add_argument('--support-temperature', type=float, default=0.08)
    parser.add_argument('--bce-weight', type=float, default=1.2)
    parser.add_argument('--listwise-weight', type=float, default=0.30)
    parser.add_argument('--score-weight', type=float, default=0.90)
    parser.add_argument('--anchor-weight', type=float, default=0.02)
    parser.add_argument('--balance-weight', type=float, default=0.01)
    parser.add_argument('--train-batch-size', type=int, default=4)
    parser.add_argument('--project-batch-size', type=int, default=8)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=5.0e-6)
    parser.add_argument('--head-learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--train-last-layers', type=int, default=0)
    parser.add_argument('--dropout', type=float, default=0.02)
    parser.add_argument('--dense-cosine-weight', type=float, default=1.0)
    parser.add_argument('--dense-mse-weight', type=float, default=1.0)
    parser.add_argument('--support-weight', type=float, default=1.0)
    parser.add_argument('--support-cosine-weight', type=float, default=0.5)
    parser.add_argument('--active-bce-weight', type=float, default=0.30)
    parser.add_argument('--active-magnitude-weight', type=float, default=0.70)
    parser.add_argument('--inactive-weight', type=float, default=0.05)
    parser.add_argument('--active-temperature', type=float, default=0.03)
    parser.add_argument('--seed', type=int, default=5090)
    parser.add_argument('--json-name', default='m509_pplx_direct_posting.json')
    parser.add_argument('--report-name', default='m509_pplx_direct_posting.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m509] {message}', flush=True)


def mean_pool(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
    summed = torch.sum(token_embeddings * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1.0e-12)
    return summed / counts


def l2_normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1.0e-12)).astype(np.float32)


def sample_indices(
    count: int,
    *,
    limit: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if limit <= 0 or count <= limit:
        return np.arange(count, dtype=np.int64)
    return np.asarray(sorted(rng.choice(count, size=limit, replace=False)))


def hard_topk_np(values: np.ndarray, active_dims: int) -> np.ndarray:
    if active_dims <= 0 or active_dims >= values.shape[1]:
        output = values.astype(np.float32, copy=True)
    else:
        output = np.zeros_like(values, dtype=np.float32)
        indices = np.argpartition(np.abs(values), -active_dims, axis=1)[:, -active_dims:]
        rows = np.arange(values.shape[0])[:, None]
        output[rows, indices] = values[rows, indices]
    return l2_normalize(output)


def active_jaccard(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    if len(predicted) == 0:
        return 0.0
    pred_indices = np.argpartition(
        np.abs(predicted),
        -active_dims,
        axis=1,
    )[:, -active_dims:]
    target_indices = np.argpartition(
        np.abs(target),
        -active_dims,
        axis=1,
    )[:, -active_dims:]
    scores = []
    for left, right in zip(pred_indices, target_indices, strict=True):
        left_set = set(int(index) for index in left.tolist())
        right_set = set(int(index) for index in right.tolist())
        scores.append(len(left_set & right_set) / max(1, len(left_set | right_set)))
    return float(np.mean(scores))


def row_cosine(predicted: np.ndarray, target: np.ndarray) -> float:
    if len(predicted) == 0:
        return 0.0
    pred = l2_normalize(predicted)
    gold = l2_normalize(target)
    return float(np.mean(np.sum(pred * gold, axis=1)))


def mse(predicted: np.ndarray, target: np.ndarray) -> float:
    if len(predicted) == 0:
        return 0.0
    return float(np.mean((predicted.astype(np.float32) - target.astype(np.float32)) ** 2))


def build_direct_targets(
    task_name: str,
    task_root: Path,
    task_index: int,
    *,
    args: argparse.Namespace,
) -> DirectTaskTargets:
    log(f'{task_name}: load rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    materialized_docs = safe_normalize(documents.matrix)
    materialized_queries = safe_normalize(queries.matrix)
    teacher_docs = teacher_surface(args.teacher_surface, materialized_docs)
    teacher_queries = teacher_surface(args.teacher_surface, materialized_queries)
    train_queries, _eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task_name),
    )
    log(f'{task_name}: build M508 target surface')
    structural = build_structural_surface(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        train_queries=train_queries,
        task=task_name,
        args=args_with_prefix(args, args.base_prefix),
    )
    target_args = argparse.Namespace(**vars(args))
    target_args.max_train_groups = args.max_target_groups
    target_args.epochs = args.target_epochs
    target_args.batch_size = args.target_batch_size
    target_args.learning_rate = args.target_learning_rate
    groups = m508.collect_direct_posting_groups(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        structural_doc_coord=structural.doc_coord,
        structural_query_coord=structural.query_coord,
        doc_active=structural.doc_active,
        doc_sketch=structural.doc_sketch,
        query_coord=structural.query_coord,
        query_sketch=structural.query_sketch,
        train_queries=train_queries,
        args=target_args,
        seed=args.seed + len(task_name),
    )
    log(f'{task_name}: train M508 support target head')
    model, training = train_support_head(
        doc_matrix=teacher_docs,
        query_matrix=teacher_queries,
        structural_doc_coord=structural.doc_coord,
        structural_query_coord=structural.query_coord,
        groups=groups,
        rotation=structural.rotation,
        variant=args.variant,
        args=args_with_prefix(target_args, args.base_prefix),
    )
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
    return DirectTaskTargets(
        doc_dense=teacher_docs.astype(np.float32, copy=False),
        doc_support=doc_support.astype(np.float32, copy=False),
        doc_texts=documents.texts,
        name=task_name,
        query_dense=teacher_queries.astype(np.float32, copy=False),
        query_support=query_support.astype(np.float32, copy=False),
        query_texts=queries.texts,
        training=training,
    )


def build_training_rows(
    targets: Sequence[DirectTaskTargets],
    *,
    args: argparse.Namespace,
) -> list[DirectPostingRow]:
    rows: list[DirectPostingRow] = []
    for task_index, item in enumerate(targets):
        rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in item.name))
        doc_indices = sample_indices(
            len(item.doc_texts),
            limit=args.max_doc_rows_per_task,
            rng=rng,
        )
        query_indices = sample_indices(
            len(item.query_texts),
            limit=args.max_query_rows_per_task,
            rng=rng,
        )
        for index in doc_indices.tolist():
            rows.append(
                DirectPostingRow(
                    text=item.doc_texts[int(index)],
                    dense_target=item.doc_dense[int(index)].copy(),
                    support_target=item.doc_support[int(index)].copy(),
                    query=False,
                    task_index=task_index,
                ),
            )
        query_rows = [
            DirectPostingRow(
                text=item.query_texts[int(index)],
                dense_target=item.query_dense[int(index)].copy(),
                support_target=item.query_support[int(index)].copy(),
                query=True,
                task_index=task_index,
            )
            for index in query_indices.tolist()
        ]
        for _ in range(max(1, args.query_repeat)):
            rows.extend(query_rows)
    return rows


def collate_rows(
    rows: Sequence[DirectPostingRow],
    *,
    tokenizer: Any,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    texts = [row.text[:args.max_chars] for row in rows]
    values = [
        f'{args.query_prefix}{text}' if row.query and args.query_prefix else text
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
        l2_normalize(np.asarray([row.dense_target for row in rows], dtype=np.float32)),
        dtype=torch.float32,
    )
    support_targets = torch.tensor(
        np.asarray([row.support_target for row in rows], dtype=np.float32),
        dtype=torch.float32,
    )
    return encoded['input_ids'], encoded['attention_mask'], dense_targets, support_targets


def active_mask(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return torch.ones_like(values)
    indices = torch.topk(values.abs(), active_dims, dim=-1).indices
    return torch.zeros_like(values).scatter_(-1, indices, 1.0)


def direct_losses(
    *,
    dense_pred: torch.Tensor,
    support_pred: torch.Tensor,
    dense_target: torch.Tensor,
    support_target: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    dense_cosine = 1.0 - torch.sum(dense_pred * dense_target, dim=1).mean()
    dense_mse = F.mse_loss(dense_pred, dense_target)
    support_norm = F.normalize(support_pred, dim=1, eps=1.0e-12)
    target_norm = F.normalize(support_target, dim=1, eps=1.0e-12)
    support_cosine = 1.0 - torch.sum(support_norm * target_norm, dim=1).mean()
    support_mse = F.mse_loss(support_pred, support_target)
    target_mask = active_mask(support_target, args.active_dims)
    logits = support_pred.abs() / max(args.active_temperature, 1.0e-6)
    active_bce = F.binary_cross_entropy_with_logits(logits, target_mask)
    active_magnitude = F.mse_loss(
        support_pred * target_mask,
        support_target * target_mask,
    )
    inactive = torch.mean((support_pred * (1.0 - target_mask)) ** 2)
    support_loss = (
        support_mse
        + args.support_cosine_weight * support_cosine
        + args.active_bce_weight * active_bce
        + args.active_magnitude_weight * active_magnitude
        + args.inactive_weight * inactive
    )
    loss = (
        args.dense_cosine_weight * dense_cosine
        + args.dense_mse_weight * dense_mse
        + args.support_weight * support_loss
    )
    return {
        'active_bce': active_bce,
        'active_magnitude': active_magnitude,
        'dense_cosine': dense_cosine,
        'dense_mse': dense_mse,
        'inactive': inactive,
        'loss': loss,
        'support_cosine': support_cosine,
        'support_loss': support_loss,
        'support_mse': support_mse,
    }


def resolve_device(value: str) -> torch.device:
    if value == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(value)


def layer_candidates(base_model: Any) -> list[nn.Module]:
    candidates = [
        getattr(getattr(base_model, 'encoder', None), 'layer', None),
        getattr(getattr(base_model, 'model', None), 'layers', None),
        getattr(base_model, 'layers', None),
        getattr(getattr(base_model, 'transformer', None), 'h', None),
    ]
    for value in candidates:
        if value is not None:
            return list(value)
    return []


def configure_trainable_layers(base_model: Any, train_last_layers: int) -> None:
    for parameter in base_model.parameters():
        parameter.requires_grad = False
    if train_last_layers == 0:
        return
    if train_last_layers < 0:
        for parameter in base_model.parameters():
            parameter.requires_grad = True
        return
    layers = layer_candidates(base_model)
    for layer in layers[-train_last_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total, trainable


def tokenizer_load_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        'local_files_only': args.local_files_only,
        'trust_remote_code': True,
    }
    if args.model_revision:
        kwargs['revision'] = args.model_revision
    if args.fix_mistral_regex:
        kwargs['fix_mistral_regex'] = True
    return kwargs


def model_load_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        'local_files_only': args.local_files_only,
        'trust_remote_code': True,
    }
    if args.model_revision:
        kwargs['revision'] = args.model_revision
    return kwargs


def build_model(args: argparse.Namespace, dense_dims: int) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        **tokenizer_load_kwargs(args),
    )
    load_kwargs = model_load_kwargs(args)
    try:
        base_model = AutoModel.from_pretrained(
            args.model_name,
            attn_implementation='eager',
            **load_kwargs,
        )
    except TypeError:
        base_model = AutoModel.from_pretrained(args.model_name, **load_kwargs)
    configure_trainable_layers(base_model, args.train_last_layers)
    model = PplxDirectPostingEncoder(
        base_model=base_model,
        dense_dims=dense_dims,
        dropout=args.dropout,
        support_hidden_dims=args.support_hidden_dims,
    )
    return model, tokenizer


def optimizer_groups(
    model: PplxDirectPostingEncoder,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    head_params = list(model.dense_head.parameters()) + list(model.support_head.parameters())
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
    rows: Sequence[DirectPostingRow],
    *,
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[PplxDirectPostingEncoder, Any, dict[str, Any]]:
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model, tokenizer = build_model(args, dense_dims)
    model.to(device)
    loader = DataLoader(
        DirectPostingDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_rows(batch, tokenizer=tokenizer, args=args),
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(optimizer_groups(model, args), weight_decay=args.weight_decay)
    trace_keys = [
        'active_bce',
        'active_magnitude',
        'dense_cosine',
        'dense_mse',
        'inactive',
        'loss',
        'support_cosine',
        'support_loss',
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
            losses = direct_losses(
                dense_pred=dense_pred,
                support_pred=support_pred,
                dense_target=dense_target,
                support_target=support_target,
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
            f"dense={traces['dense_cosine'][-1]:.6f} "
            f"support={traces['support_loss'][-1]:.6f}",
        )
    model.eval()
    model.cpu()
    total, trainable = count_parameters(model)
    return model, tokenizer, {
        'device': str(device),
        'epochs': args.epochs,
        'rows': len(rows),
        'total_parameters': total,
        'train_last_layers': args.train_last_layers,
        'trainable_parameters': trainable,
        'variant': 'pplx_direct_posting_head',
        **{f'{key}_trace': value for key, value in traces.items()},
    }


@torch.no_grad()
def project_texts(
    *,
    model: PplxDirectPostingEncoder,
    tokenizer: Any,
    texts: Sequence[str],
    query: bool,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    device = resolve_device(args.device)
    model.to(device)
    model.eval()
    dense_chunks = []
    support_chunks = []
    for start in range(0, len(texts), args.project_batch_size):
        clipped = [text[:args.max_chars] for text in texts[start:start + args.project_batch_size]]
        values = [
            f'{args.query_prefix}{text}' if query and args.query_prefix else text
            for text in clipped
        ]
        encoded = tokenizer(
            values,
            max_length=args.max_seq_length,
            padding=True,
            truncation=True,
            return_tensors='pt',
        )
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        dense, support = model(input_ids=input_ids, attention_mask=attention_mask)
        dense_chunks.append(dense.detach().cpu().numpy().astype(np.float32))
        support_chunks.append(support.detach().cpu().numpy().astype(np.float32))
    model.cpu()
    if not dense_chunks:
        return (
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 0), dtype=np.float32),
        )
    return np.concatenate(dense_chunks, axis=0), np.concatenate(support_chunks, axis=0)


def subset_candidate_recall(
    *,
    doc_dense: np.ndarray,
    doc_support: np.ndarray,
    query_dense: np.ndarray,
    query_support: np.ndarray,
    active_dims: int,
    top_k: int,
) -> float:
    if len(doc_dense) == 0 or len(query_dense) == 0:
        return 0.0
    k = min(top_k, len(doc_dense))
    doc_sparse = hard_topk_np(doc_support, active_dims)
    query_sparse = hard_topk_np(query_support, active_dims)
    teacher_scores = query_dense @ doc_dense.T
    support_scores = query_sparse @ doc_sparse.T
    values = []
    for row in range(len(query_dense)):
        teacher_top = set(top_indices(teacher_scores[row], top_k=k).tolist())
        support_top = set(top_indices(support_scores[row], top_k=k).tolist())
        values.append(len(teacher_top & support_top) / max(1, k))
    return float(np.mean(values))


def evaluate_targets(
    targets: Sequence[DirectTaskTargets],
    *,
    model: PplxDirectPostingEncoder,
    tokenizer: Any,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    units = []
    for item in targets:
        rng = np.random.default_rng(args.seed + len(item.name))
        doc_indices = sample_indices(
            len(item.doc_texts),
            limit=args.eval_doc_rows,
            rng=rng,
        )
        query_indices = sample_indices(
            len(item.query_texts),
            limit=args.eval_query_rows,
            rng=rng,
        )
        log(
            f'{item.name}: project eval docs={len(doc_indices)} '
            f'queries={len(query_indices)}',
        )
        pred_doc_dense, pred_doc_support = project_texts(
            model=model,
            tokenizer=tokenizer,
            texts=[item.doc_texts[int(index)] for index in doc_indices.tolist()],
            query=False,
            args=args,
        )
        pred_query_dense, pred_query_support = project_texts(
            model=model,
            tokenizer=tokenizer,
            texts=[item.query_texts[int(index)] for index in query_indices.tolist()],
            query=True,
            args=args,
        )
        target_doc_dense = item.doc_dense[doc_indices]
        target_doc_support = item.doc_support[doc_indices]
        target_query_dense = item.query_dense[query_indices]
        target_query_support = item.query_support[query_indices]
        units.append({
            'diagnostics': {
                'doc_dense_cosine': row_cosine(pred_doc_dense, target_doc_dense),
                'doc_dense_mse': mse(pred_doc_dense, target_doc_dense),
                'doc_support_active_jaccard': active_jaccard(
                    pred_doc_support,
                    target_doc_support,
                    args.active_dims,
                ),
                'doc_support_cosine': row_cosine(pred_doc_support, target_doc_support),
                'doc_support_mse': mse(pred_doc_support, target_doc_support),
                'query_dense_cosine': row_cosine(
                    pred_query_dense,
                    target_query_dense,
                ),
                'query_dense_mse': mse(pred_query_dense, target_query_dense),
                'query_support_active_jaccard': active_jaccard(
                    pred_query_support,
                    target_query_support,
                    args.active_dims,
                ),
                'query_support_cosine': row_cosine(
                    pred_query_support,
                    target_query_support,
                ),
                'query_support_mse': mse(pred_query_support, target_query_support),
                'subset_candidate_recall_at_100': subset_candidate_recall(
                    doc_dense=target_doc_dense,
                    doc_support=pred_doc_support,
                    query_dense=target_query_dense,
                    query_support=pred_query_support,
                    active_dims=args.active_dims,
                    top_k=100,
                ),
            },
            'target_training': item.training,
            'task': item.name,
        })
    return units


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted(units[0]['diagnostics']) if units else []
    return {
        key: float(np.mean([float(unit['diagnostics'][key]) for unit in units]))
        for key in keys
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M509 PPLX Direct Posting Encoder',
        '',
        'M509a freezes the PPLX root and trains dense/support heads against',
        'row-int8 dense plus M508 direct posting targets.  This is a smoke gate',
        'before LoRA or last-layer transfer.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Model: `{payload['config']['model_name']}`",
        f"- Model revision: `{payload['config']['model_revision']}`",
        f"- Fix Mistral regex: `{payload['config']['fix_mistral_regex']}`",
        f"- Train last layers: `{payload['training']['train_last_layers']}`",
        f"- Trainable parameters: `{payload['training']['trainable_parameters']}`",
        '',
        '## Macro Diagnostics',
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
        '| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | '
        'Query Support Cos | Doc Active Jaccard | Query Active Jaccard | '
        'Subset Cand R@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_dense_cosine']):.5f} | "
            f"{float(row['query_dense_cosine']):.5f} | "
            f"{float(row['doc_support_cosine']):.5f} | "
            f"{float(row['query_support_cosine']):.5f} | "
            f"{float(row['doc_support_active_jaccard']):.5f} | "
            f"{float(row['query_support_active_jaccard']):.5f} | "
            f"{float(row['subset_candidate_recall_at_100']):.5f} |",
        )
    lines.extend(['', '## Training Trace', '', f"`{payload['training']}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = m508.resolve_task_roots(args.tasks, shared_root=args.shared_root)
    targets = [
        build_direct_targets(task, root, index, args=args)
        for index, (task, root) in enumerate(task_roots)
    ]
    rows = build_training_rows(targets, args=args)
    if not rows:
        raise ValueError('no training rows collected')
    dense_dims = int(targets[0].doc_dense.shape[1])
    log(f'train PPLX direct posting rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, training = train_model(rows, args=args, dense_dims=dense_dims)
    units = evaluate_targets(targets, model=model, tokenizer=tokenizer, args=args)
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'eval_doc_rows': args.eval_doc_rows,
            'eval_query_rows': args.eval_query_rows,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'max_query_rows_per_task': args.max_query_rows_per_task,
            'fix_mistral_regex': args.fix_mistral_regex,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'query_prefix': args.query_prefix,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
            'variant': args.variant,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize(units),
        'training': training,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
