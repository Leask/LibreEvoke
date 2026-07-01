#!/usr/bin/env python3
"""M527 raw-PPLX dense surface alignment.

M526 showed that dense-derived posting is easy to learn when the posting head
sits behind the dense output.  The remaining miss is now earlier:

    raw AutoModel mean dense != materialized official PPLX dense

M527 isolates that boundary.  It trains a small adapter from raw mean-pooled
PPLX dense vectors to materialized dense rows using corpus documents only, then
checks whether active signed posting coordinates improve.

No qrels, BM25, route positives, or ranking losses are used.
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
from torch.utils.data import DataLoader, TensorDataset

import research_sae_m509_pplx_direct_posting_encoder as m509
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import (
    parse_csv,
    safe_normalize,
    teacher_surface,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m527-dense-surface-alignment')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
ADAPTERS = ('linear', 'residual_mlp')


@dataclass(frozen=True)
class DenseTask:
    eval_indices: np.ndarray
    ids: Sequence[str]
    raw_dense: np.ndarray
    task: str
    target_dense: np.ndarray
    texts: Sequence[str]
    train_indices: np.ndarray


class DenseAdapter(nn.Module):
    def __init__(
        self,
        *,
        dims: int,
        hidden_dims: int,
        mode: str,
    ) -> None:
        super().__init__()
        self.mode = mode
        if mode == 'linear':
            self.adapter = nn.Linear(dims, dims, bias=False)
            with torch.no_grad():
                self.adapter.weight.copy_(torch.eye(dims))
        elif mode == 'residual_mlp':
            self.adapter = nn.Sequential(
                nn.LayerNorm(dims),
                nn.Linear(dims, hidden_dims),
                nn.GELU(),
                nn.Linear(hidden_dims, dims),
            )
            self.scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        else:
            raise ValueError(f'unknown adapter mode: {mode}')

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.mode == 'linear':
            output = self.adapter(values)
        else:
            output = values + self.scale * self.adapter(values)
        return F.normalize(output, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M527 dense surface alignment.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument('--model-revision', default=None)
    parser.add_argument('--fix-mistral-regex', action='store_true')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--adapters', default='linear')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--hidden-dims', type=int, default=2048)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=8192)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--encode-batch-size', type=int, default=16)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--epochs', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--cosine-weight', type=float, default=1.0)
    parser.add_argument('--mse-weight', type=float, default=1.0)
    parser.add_argument('--active-bce-weight', type=float, default=0.25)
    parser.add_argument('--active-magnitude-weight', type=float, default=0.50)
    parser.add_argument('--sign-weight', type=float, default=0.20)
    parser.add_argument('--inactive-weight', type=float, default=0.03)
    parser.add_argument('--active-temperature', type=float, default=0.03)
    parser.add_argument('--sign-temperature', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=5270)
    parser.add_argument(
        '--json-name',
        default='m527_dense_surface_alignment.json',
    )
    parser.add_argument(
        '--report-name',
        default='m527_dense_surface_alignment.md',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m527] {message}', flush=True)


def resolve_device(raw: str) -> torch.device:
    if raw == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def split_indices(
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


def build_raw_model(args: argparse.Namespace) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        **m509.tokenizer_load_kwargs(args),
    )
    load_kwargs = m509.model_load_kwargs(args)
    try:
        model = AutoModel.from_pretrained(
            args.model_name,
            attn_implementation='eager',
            **load_kwargs,
        )
    except TypeError:
        model = AutoModel.from_pretrained(args.model_name, **load_kwargs)
    return tokenizer, model


@torch.no_grad()
def encode_texts(
    texts: Sequence[str],
    *,
    args: argparse.Namespace,
    model: Any,
    tokenizer: Any,
) -> np.ndarray:
    device = resolve_device(args.device)
    model.to(device)
    model.eval()
    chunks = []
    for start in range(0, len(texts), args.encode_batch_size):
        batch = [text[:args.max_chars] for text in texts[start:start + args.encode_batch_size]]
        encoded = tokenizer(
            batch,
            max_length=args.max_seq_length,
            padding=True,
            truncation=True,
            return_tensors='pt',
        )
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        pooled = m509.mean_pool(outputs.last_hidden_state, attention_mask)
        pooled = F.normalize(pooled.float(), dim=1, eps=1.0e-12)
        chunks.append(pooled.detach().cpu().numpy().astype(np.float32))
    model.cpu()
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0), dtype=np.float32)


def load_tasks(args: argparse.Namespace) -> list[tuple[str, Any]]:
    tasks = []
    for task in parse_csv(args.tasks):
        root = args.shared_root / task
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
        rows = load_matrix_rows(root / 'documents.jsonl')
        tasks.append((task, rows))
    return tasks


def build_dense_tasks(args: argparse.Namespace) -> list[DenseTask]:
    tokenizer, model = build_raw_model(args)
    units = []
    for task, rows in load_tasks(args):
        log(f'{task}: encode raw mean dense for {len(rows.texts)} docs')
        target = teacher_surface(args.teacher_surface, safe_normalize(rows.matrix))
        train_indices, eval_indices = split_indices(
            len(rows.ids),
            eval_limit=args.eval_doc_rows,
            seed=args.seed + sum(ord(ch) for ch in task),
            train_limit=args.max_doc_rows_per_task,
        )
        selected = np.asarray(
            sorted(set(train_indices.tolist()) | set(eval_indices.tolist())),
            dtype=np.int64,
        )
        raw_selected = encode_texts(
            [rows.texts[int(index)] for index in selected.tolist()],
            args=args,
            model=model,
            tokenizer=tokenizer,
        )
        raw_dense = np.empty((len(rows.ids), raw_selected.shape[1]), dtype=np.float32)
        raw_dense[selected] = raw_selected
        units.append(DenseTask(
            eval_indices=eval_indices,
            ids=rows.ids,
            raw_dense=raw_dense,
            task=task,
            target_dense=target.astype(np.float32, copy=False),
            texts=rows.texts,
            train_indices=train_indices,
        ))
    return units


def active_indices(values: np.ndarray, active_dims: int) -> np.ndarray:
    if active_dims <= 0 or active_dims >= values.shape[1]:
        return np.tile(np.arange(values.shape[1]), (values.shape[0], 1))
    return np.argpartition(np.abs(values), -active_dims, axis=1)[:, -active_dims:]


def active_mask(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return torch.ones_like(values)
    indices = torch.topk(values.abs(), active_dims, dim=-1).indices
    return torch.zeros_like(values).scatter_(-1, indices, 1.0)


def row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = safe_normalize(left)
    right = safe_normalize(right)
    return float(np.mean(np.sum(left * right, axis=1)))


def active_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    pred_indices = active_indices(predicted, active_dims)
    target_indices = active_indices(target, active_dims)
    values = []
    for left, right in zip(pred_indices, target_indices, strict=True):
        values.append(len(set(left.tolist()) & set(right.tolist())) / len(right))
    return float(np.mean(values)) if values else 0.0


def active_jaccard(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    pred_indices = active_indices(predicted, active_dims)
    target_indices = active_indices(target, active_dims)
    values = []
    for left, right in zip(pred_indices, target_indices, strict=True):
        left_set = set(left.tolist())
        right_set = set(right.tolist())
        values.append(len(left_set & right_set) / len(left_set | right_set))
    return float(np.mean(values)) if values else 0.0


def signed_active_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    pred_indices = active_indices(predicted, active_dims)
    target_indices = active_indices(target, active_dims)
    values = []
    for row, (left, right) in enumerate(zip(pred_indices, target_indices, strict=True)):
        pred_pairs = {
            (int(dim), int(np.sign(predicted[row, int(dim)])))
            for dim in left.tolist()
        }
        target_pairs = {
            (int(dim), int(np.sign(target[row, int(dim)])))
            for dim in right.tolist()
        }
        values.append(len(pred_pairs & target_pairs) / len(target_pairs))
    return float(np.mean(values)) if values else 0.0


def sign_accuracy(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    indices = active_indices(target, active_dims)
    values = []
    for row, dims in enumerate(indices):
        values.append(float(np.mean(np.sign(predicted[row, dims]) == np.sign(target[row, dims]))))
    return float(np.mean(values)) if values else 0.0


def active_magnitude_cosine(
    predicted: np.ndarray,
    target: np.ndarray,
    active_dims: int,
) -> float:
    indices = active_indices(target, active_dims)
    values = []
    for row, dims in enumerate(indices):
        left = predicted[row, dims]
        right = target[row, dims]
        denom = np.linalg.norm(left) * np.linalg.norm(right)
        values.append(float(np.dot(left, right) / max(denom, 1.0e-12)))
    return float(np.mean(values)) if values else 0.0


def metrics(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    active_dims: int,
) -> dict[str, float]:
    return {
        'active_jaccard': active_jaccard(predicted, target, active_dims),
        'active_magnitude_cosine': active_magnitude_cosine(
            predicted,
            target,
            active_dims,
        ),
        'active_recall': active_recall(predicted, target, active_dims),
        'cosine': row_cosine(predicted, target),
        'mse': float(np.mean((predicted.astype(np.float32) - target.astype(np.float32)) ** 2)),
        'sign_accuracy_on_target_active': sign_accuracy(
            predicted,
            target,
            active_dims,
        ),
        'signed_active_recall': signed_active_recall(
            predicted,
            target,
            active_dims,
        ),
    }


def train_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    target = F.normalize(target, dim=1, eps=1.0e-12)
    cosine = 1.0 - torch.sum(predicted * target, dim=1).mean()
    mse = F.mse_loss(predicted, target)
    mask = active_mask(target, args.active_dims)
    logits = predicted.abs() / max(args.active_temperature, 1.0e-6)
    active_bce = F.binary_cross_entropy_with_logits(logits, mask)
    active_mag = F.mse_loss(predicted * mask, target * mask)
    inactive = torch.mean((predicted * (1.0 - mask)) ** 2)
    sign_margin = predicted * target.sign() / max(args.sign_temperature, 1.0e-6)
    sign = (F.softplus(-sign_margin) * mask).sum() / mask.sum().clamp_min(1.0)
    loss = (
        args.cosine_weight * cosine
        + args.mse_weight * mse
        + args.active_bce_weight * active_bce
        + args.active_magnitude_weight * active_mag
        + args.inactive_weight * inactive
        + args.sign_weight * sign
    )
    return loss, {
        'active_bce': float(active_bce.detach().cpu()),
        'active_magnitude': float(active_mag.detach().cpu()),
        'cosine': float(cosine.detach().cpu()),
        'inactive': float(inactive.detach().cpu()),
        'loss': float(loss.detach().cpu()),
        'mse': float(mse.detach().cpu()),
        'sign': float(sign.detach().cpu()),
    }


def train_adapter(
    tasks: Sequence[DenseTask],
    *,
    args: argparse.Namespace,
    mode: str,
) -> tuple[DenseAdapter, dict[str, Any]]:
    train_raw = np.concatenate([task.raw_dense[task.train_indices] for task in tasks], axis=0)
    train_target = np.concatenate([task.target_dense[task.train_indices] for task in tasks], axis=0)
    dims = int(train_raw.shape[1])
    device = resolve_device(args.device)
    model = DenseAdapter(dims=dims, hidden_dims=args.hidden_dims, mode=mode).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(train_raw, dtype=torch.float32),
        torch.tensor(train_target, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    traces: dict[str, list[float]] = {
        'active_bce': [],
        'active_magnitude': [],
        'cosine': [],
        'inactive': [],
        'loss': [],
        'mse': [],
        'sign': [],
    }
    for epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        model.train()
        for raw, target in loader:
            raw = raw.to(device)
            target = target.to(device)
            predicted = model(raw)
            loss, loss_values = train_loss(predicted, target, args=args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key, value in loss_values.items():
                epoch_values[key].append(value)
        for key, values in epoch_values.items():
            traces[key].append(round(float(np.mean(values)), 8))
        if epoch == 0 or epoch == args.epochs - 1:
            log(
                f'{mode} epoch {epoch + 1}/{args.epochs}: '
                f"loss={traces['loss'][-1]:.6f} "
                f"cos={traces['cosine'][-1]:.6f} "
                f"sign={traces['sign'][-1]:.6f}",
            )
    total = sum(param.numel() for param in model.parameters())
    return model.cpu().eval(), {
        'adapter': mode,
        'epochs': args.epochs,
        'parameters': total,
        'rows': int(len(train_raw)),
        **{f'{key}_trace': value for key, value in traces.items()},
    }


@torch.no_grad()
def apply_adapter(
    model: DenseAdapter,
    values: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    chunks = []
    for start in range(0, len(values), batch_size):
        raw = torch.tensor(values[start:start + batch_size], dtype=torch.float32)
        chunks.append(model(raw).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0), dtype=np.float32)


def evaluate_adapter(
    tasks: Sequence[DenseTask],
    *,
    args: argparse.Namespace,
    model: DenseAdapter | None,
    source: str,
) -> dict[str, Any]:
    units = []
    for task in tasks:
        raw = task.raw_dense[task.eval_indices]
        target = task.target_dense[task.eval_indices]
        predicted = raw if model is None else apply_adapter(
            model,
            raw,
            batch_size=args.batch_size,
        )
        units.append({
            'diagnostics': metrics(
                predicted,
                target,
                active_dims=args.active_dims,
            ),
            'eval_docs': int(len(task.eval_indices)),
            'source': source,
            'task': task.task,
            'train_docs': int(len(task.train_indices)),
        })
    keys = sorted(units[0]['diagnostics']) if units else []
    summary = {
        key: float(np.mean([float(unit['diagnostics'][key]) for unit in units]))
        for key in keys
    }
    return {'source': source, 'summary': summary, 'units': units}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M527 Dense Surface Alignment',
        '',
        'M527 trains small adapters from raw AutoModel mean-pooled dense to',
        'materialized official PPLX dense using corpus documents only.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Teacher surface: `{payload['config']['teacher_surface']}`",
        f"- Model revision: `{payload['config']['model_revision']}`",
        f"- Train rows per task: `{payload['config']['max_doc_rows_per_task']}`",
        '',
        '## Macro',
        '',
        '| Source | Cosine | Active Recall | Active Jaccard | '
        'Signed Active Recall | Sign Acc | Active Mag Cos | MSE |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for result in payload['results']:
        row = result['summary']
        lines.append(
            f"| `{result['source']}` | "
            f"{float(row['cosine']):.5f} | "
            f"{float(row['active_recall']):.5f} | "
            f"{float(row['active_jaccard']):.5f} | "
            f"{float(row['signed_active_recall']):.5f} | "
            f"{float(row['sign_accuracy_on_target_active']):.5f} | "
            f"{float(row['active_magnitude_cosine']):.5f} | "
            f"{float(row['mse']):.8f} |",
        )
    lines.extend(['', '## Training', ''])
    for training in payload['training']:
        lines.append(f"- `{training['adapter']}`: `{training}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    tasks = build_dense_tasks(args)
    results = [evaluate_adapter(tasks, args=args, model=None, source='raw_mean')]
    training = []
    for mode in parse_csv(args.adapters):
        if mode not in ADAPTERS:
            raise ValueError(f'unknown adapter: {mode}')
        model, train_payload = train_adapter(tasks, args=args, mode=mode)
        training.append(train_payload)
        results.append(evaluate_adapter(tasks, args=args, model=model, source=mode))
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'adapters': parse_csv(args.adapters),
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
        'results': results,
        'training': training,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print({result['source']: result['summary'] for result in results})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
