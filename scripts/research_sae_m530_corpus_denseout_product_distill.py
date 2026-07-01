#!/usr/bin/env python3
"""M530 corpus-only denseout product distillation.

This is the corrected first-stage training route for text-to-posting:

    document text -> PPLX raw denseout -> residual adapter -> posting product

Training rows are corpus documents only.  Queries, qrels, BM25, and ranking
losses are excluded.  The teacher product is inferred from materialized dense
document embeddings, then learned at corpus scale.
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import research_sae_m526_corpus_posting_teacher_fit as m526
import research_sae_m527_dense_surface_alignment as m527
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


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m530-corpus-denseout-product-distill')
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_TASKS = 'fiqa,arguana,scidocs,trec-covid'
TASK_ALIASES = {
    'arguana': 'ArguAna',
    'cqadupstack': 'CQADupstackGamingRetrieval',
    'cqadupstack-gaming': 'CQADupstackGamingRetrieval',
    'cqadupstack_gaming': 'CQADupstackGamingRetrieval',
    'fiqa': 'FiQA2018',
    'fiqa2018': 'FiQA2018',
    'nfcorpus': 'NFCorpus',
    'scidocs': 'SCIDOCS',
    'scifact': 'SciFact',
    'touche': 'Touche2020Retrieval.v3',
    'touche2020': 'Touche2020Retrieval.v3',
    'trec-covid': 'TRECCOVID',
    'treccovid': 'TRECCOVID',
    'webis-touche2020': 'Touche2020Retrieval.v3',
}


@dataclass(frozen=True)
class TaskEval:
    eval_indices: np.ndarray
    raw_eval: np.ndarray
    target_eval: np.ndarray
    task: str
    train_docs: int


class ResidualDenseoutAdapter(nn.Module):
    def __init__(
        self,
        *,
        dims: int,
        hidden_dims: int,
        scale_init: float,
    ) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale_init, dtype=torch.float32))
        self.residual = nn.Sequential(
            nn.LayerNorm(dims),
            nn.Linear(dims, hidden_dims),
            nn.GELU(),
            nn.Linear(hidden_dims, dims, bias=False),
        )
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = F.normalize(values, dim=1, eps=1.0e-12)
        output = values + self.scale * self.residual(values)
        return F.normalize(output, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M530 corpus-only denseout product distillation.',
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
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--hidden-dims', type=int, default=2048)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=16384)
    parser.add_argument('--max-train-total', type=int, default=0)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--encode-batch-size', type=int, default=16)
    parser.add_argument('--train-batch-size', type=int, default=1024)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--scale-init', type=float, default=0.05)
    parser.add_argument('--cosine-weight', type=float, default=2.0)
    parser.add_argument('--mse-weight', type=float, default=1.0)
    parser.add_argument('--active-bce-weight', type=float, default=0.35)
    parser.add_argument('--active-magnitude-weight', type=float, default=0.75)
    parser.add_argument('--inactive-weight', type=float, default=0.05)
    parser.add_argument('--sign-weight', type=float, default=0.20)
    parser.add_argument('--raw-anchor-weight', type=float, default=0.10)
    parser.add_argument('--active-temperature', type=float, default=0.02)
    parser.add_argument('--sign-temperature', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=5300)
    parser.add_argument(
        '--json-name',
        default='m530_corpus_denseout_product_distill.json',
    )
    parser.add_argument(
        '--report-name',
        default='m530_corpus_denseout_product_distill.md',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m530] {message}', flush=True)


def resolve_task_roots(
    task_names: Sequence[str],
    *,
    shared_root: Path,
) -> list[tuple[str, Path]]:
    roots = []
    missing = []
    for raw in task_names:
        task = TASK_ALIASES.get(raw.strip().lower(), raw.strip())
        root = shared_root / task
        if root.exists():
            roots.append((task, root))
        else:
            missing.append(f'{raw}->{task}')
    if missing:
        available = sorted(path.name for path in shared_root.iterdir() if path.is_dir())
        raise FileNotFoundError(
            f"missing task roots: {', '.join(missing)}; available: {available}",
        )
    return roots


def row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    return m526.active_magnitude_cosine(left, right, left.shape[1])


def sample_global_train(
    raw_train: np.ndarray,
    target_train: np.ndarray,
    *,
    limit: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if limit <= 0 or len(raw_train) <= limit:
        return raw_train, target_train
    rng = np.random.default_rng(seed)
    indices = np.asarray(
        sorted(rng.choice(len(raw_train), size=limit, replace=False).tolist()),
        dtype=np.int64,
    )
    return raw_train[indices], target_train[indices]


def collect_corpus_arrays(
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, list[TaskEval], dict[str, Any]]:
    tokenizer, raw_model = m527.build_raw_model(args)
    train_raw_chunks = []
    train_target_chunks = []
    eval_units: list[TaskEval] = []
    task_roots = resolve_task_roots(parse_csv(args.tasks), shared_root=args.shared_root)
    for task_index, (task, root) in enumerate(task_roots):
        rows = load_matrix_rows(root / 'documents.jsonl')
        dense_target = teacher_surface(
            args.teacher_surface,
            safe_normalize(rows.matrix),
        )
        train_indices, eval_indices = m526.split_doc_indices(
            len(rows.ids),
            eval_limit=args.eval_doc_rows,
            seed=args.seed + task_index + sum(ord(ch) for ch in task),
            train_limit=args.max_doc_rows_per_task,
        )
        log(
            f'{task}: encode train_docs={len(train_indices)} '
            f'eval_docs={len(eval_indices)}',
        )
        train_texts = [rows.texts[int(index)] for index in train_indices.tolist()]
        eval_texts = [rows.texts[int(index)] for index in eval_indices.tolist()]
        raw_train = m527.encode_texts(
            train_texts,
            args=args,
            model=raw_model,
            tokenizer=tokenizer,
        )
        raw_eval = m527.encode_texts(
            eval_texts,
            args=args,
            model=raw_model,
            tokenizer=tokenizer,
        )
        train_raw_chunks.append(raw_train)
        train_target_chunks.append(dense_target[train_indices].astype(np.float32))
        eval_units.append(TaskEval(
            eval_indices=eval_indices,
            raw_eval=raw_eval,
            target_eval=dense_target[eval_indices].astype(np.float32),
            task=task,
            train_docs=len(train_indices),
        ))
    raw_train = np.concatenate(train_raw_chunks, axis=0)
    target_train = np.concatenate(train_target_chunks, axis=0)
    raw_train, target_train = sample_global_train(
        raw_train,
        target_train,
        limit=args.max_train_total,
        seed=args.seed + 530,
    )
    return raw_train, target_train, eval_units, {
        'model_name': args.model_name,
        'model_revision': args.model_revision,
        'tasks': [task for task, _root in task_roots],
        'teacher_surface': args.teacher_surface,
        'train_rows': int(len(raw_train)),
    }


def active_threshold(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return torch.zeros((values.shape[0], 1), device=values.device)
    return torch.topk(values.abs(), active_dims, dim=1).values[:, -1:]


def loss_terms(
    *,
    args: argparse.Namespace,
    predicted: torch.Tensor,
    raw_values: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    target = F.normalize(target, dim=1, eps=1.0e-12)
    cosine = 1.0 - torch.sum(predicted * target, dim=1).mean()
    mse = F.mse_loss(predicted, target)
    mask = m526.active_mask(target, args.active_dims)
    threshold = active_threshold(target, args.active_dims)
    active_logits = (predicted.abs() - threshold) / max(
        args.active_temperature,
        1.0e-6,
    )
    active_bce = F.binary_cross_entropy_with_logits(active_logits, mask)
    active_magnitude = F.mse_loss(predicted * mask, target * mask)
    inactive = torch.mean((predicted * (1.0 - mask)) ** 2)
    sign_margin = predicted * target.sign() / max(args.sign_temperature, 1.0e-6)
    sign = (F.softplus(-sign_margin) * mask).sum()
    sign = sign / mask.sum().clamp_min(1.0)
    raw_anchor = 1.0 - torch.sum(predicted * raw_values, dim=1).mean()
    loss = (
        args.cosine_weight * cosine
        + args.mse_weight * mse
        + args.active_bce_weight * active_bce
        + args.active_magnitude_weight * active_magnitude
        + args.inactive_weight * inactive
        + args.sign_weight * sign
        + args.raw_anchor_weight * raw_anchor
    )
    return {
        'active_bce': active_bce,
        'active_magnitude': active_magnitude,
        'cosine': cosine,
        'inactive': inactive,
        'loss': loss,
        'mse': mse,
        'raw_anchor': raw_anchor,
        'sign': sign,
    }


def metrics_for(predicted: np.ndarray, target: np.ndarray, active_dims: int) -> dict[str, float]:
    return {
        'active_jaccard': m526.m509.active_jaccard(predicted, target, active_dims),
        'active_magnitude_cosine': m526.active_magnitude_cosine(
            predicted,
            target,
            active_dims,
        ),
        'active_recall': m526.active_recall(predicted, target, active_dims),
        'cosine': m526.m509.row_cosine(predicted, target),
        'mse': m526.m509.mse(predicted, target),
        'sign_accuracy_on_target_active': m526.sign_accuracy_on_target_active(
            predicted,
            target,
            active_dims,
        ),
        'signed_active_recall': m526.signed_active_recall(
            predicted,
            target,
            active_dims,
        ),
    }


@torch.no_grad()
def project_adapter(
    adapter: ResidualDenseoutAdapter,
    values: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    adapter.to(device)
    adapter.eval()
    chunks = []
    for start in range(0, len(values), batch_size):
        batch = torch.tensor(
            values[start:start + batch_size],
            dtype=torch.float32,
            device=device,
        )
        chunks.append(adapter(batch).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else values.copy()


def evaluate_units(
    adapter: ResidualDenseoutAdapter,
    units: Sequence[TaskEval],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rendered = []
    summaries = []
    for unit in units:
        adapted = project_adapter(
            adapter,
            unit.raw_eval,
            batch_size=args.train_batch_size,
            device=device,
        )
        raw_metrics = metrics_for(unit.raw_eval, unit.target_eval, args.active_dims)
        adapted_metrics = metrics_for(adapted, unit.target_eval, args.active_dims)
        rendered.append({
            'adapted': adapted_metrics,
            'eval_docs': int(len(unit.eval_indices)),
            'raw': raw_metrics,
            'task': unit.task,
            'train_docs': int(unit.train_docs),
        })
        summaries.append(adapted_metrics)
    macro = {
        key: float(np.mean([row[key] for row in summaries]))
        for key in sorted(summaries[0])
    } if summaries else {}
    return rendered, macro


def train_adapter(
    raw_train: np.ndarray,
    target_train: np.ndarray,
    eval_units: Sequence[TaskEval],
    *,
    args: argparse.Namespace,
) -> tuple[ResidualDenseoutAdapter, dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(args.seed)
    device = m527.resolve_device(args.device)
    dims = int(raw_train.shape[1])
    adapter = ResidualDenseoutAdapter(
        dims=dims,
        hidden_dims=args.hidden_dims,
        scale_init=args.scale_init,
    ).to(device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loader = DataLoader(
        TensorDataset(
            torch.tensor(raw_train, dtype=torch.float32),
            torch.tensor(target_train, dtype=torch.float32),
        ),
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    _initial_units, initial_macro = evaluate_units(
        adapter,
        eval_units,
        args=args,
        device=device,
    )
    best_state = copy.deepcopy(adapter.state_dict())
    best_score = float(initial_macro.get('active_recall', 0.0))
    best_epoch = 0
    trace = []
    for epoch in range(args.epochs):
        adapter.train()
        epoch_terms: dict[str, list[float]] = {}
        for raw_batch, target_batch in loader:
            raw_batch = raw_batch.to(device)
            target_batch = target_batch.to(device)
            predicted = adapter(raw_batch)
            losses = loss_terms(
                args=args,
                predicted=predicted,
                raw_values=raw_batch,
                target=target_batch,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            for key, value in losses.items():
                epoch_terms.setdefault(key, []).append(float(value.detach().cpu()))
        units, macro = evaluate_units(adapter, eval_units, args=args, device=device)
        score = float(macro.get('active_recall', 0.0))
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(adapter.state_dict())
        row = {
            key: round(float(np.mean(values)), 8)
            for key, values in sorted(epoch_terms.items())
        }
        row.update({
            'eval_active_recall': round(score, 8),
            'eval_cosine': round(float(macro.get('cosine', 0.0)), 8),
            'epoch': epoch + 1,
        })
        trace.append(row)
        log(
            f'epoch {epoch + 1}/{args.epochs}: '
            f"loss={row['loss']:.6f} "
            f"eval_active={row['eval_active_recall']:.5f} "
            f"eval_cos={row['eval_cosine']:.5f}",
        )
        del units
    adapter.load_state_dict(best_state)
    total = sum(parameter.numel() for parameter in adapter.parameters())
    return adapter.cpu(), {
        'best_active_recall': round(best_score, 8),
        'best_epoch': int(best_epoch),
        'epochs': args.epochs,
        'initial_active_recall': round(
            float(initial_macro.get('active_recall', 0.0)),
            8,
        ),
        'initial_cosine': round(float(initial_macro.get('cosine', 0.0)), 8),
        'trace': trace,
        'trainable_parameters': int(total),
        'train_rows': int(len(raw_train)),
    }, trace


def summarize_raw(units: Sequence[dict[str, Any]]) -> dict[str, float]:
    rows = [unit['raw'] for unit in units]
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in sorted(rows[0])
    } if rows else {}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    raw = payload['summary']['raw_macro']
    adapted = payload['summary']['adapted_macro']
    lines = [
        '# M530 Corpus Denseout Product Distillation',
        '',
        'M530 is document-only first-stage distillation. It infers the dense',
        'posting product from materialized corpus embeddings, then learns a',
        'small residual adapter over raw PPLX denseout. Queries, qrels, BM25,',
        'and ranking losses are not training inputs.',
        '',
        '## Macro',
        '',
        '| Source | Cosine | Active Recall | Active Jaccard | Signed Active | '
        'Sign Acc | MSE |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        f"| `raw_denseout` | {raw['cosine']:.5f} | "
        f"{raw['active_recall']:.5f} | {raw['active_jaccard']:.5f} | "
        f"{raw['signed_active_recall']:.5f} | "
        f"{raw['sign_accuracy_on_target_active']:.5f} | {raw['mse']:.8f} |",
        f"| `adapted_denseout` | {adapted['cosine']:.5f} | "
        f"{adapted['active_recall']:.5f} | {adapted['active_jaccard']:.5f} | "
        f"{adapted['signed_active_recall']:.5f} | "
        f"{adapted['sign_accuracy_on_target_active']:.5f} | "
        f"{adapted['mse']:.8f} |",
        '',
        '## Task Diagnostics',
        '',
        '| Task | Train Docs | Eval Docs | Raw Active | Adapted Active | '
        'Raw Cos | Adapted Cos |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for unit in payload['units']:
        lines.append(
            f"| `{unit['task']}` | {unit['train_docs']} | {unit['eval_docs']} | "
            f"{unit['raw']['active_recall']:.5f} | "
            f"{unit['adapted']['active_recall']:.5f} | "
            f"{unit['raw']['cosine']:.5f} | "
            f"{unit['adapted']['cosine']:.5f} |",
        )
    lines.extend([
        '',
        '## Config',
        '',
        f"`{payload['config']}`",
        '',
        '## Training',
        '',
        f"`{payload['training']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    raw_train, target_train, eval_units, config = collect_corpus_arrays(args)
    device = m527.resolve_device(args.device)
    baseline_adapter = ResidualDenseoutAdapter(
        dims=int(raw_train.shape[1]),
        hidden_dims=args.hidden_dims,
        scale_init=0.0,
    )
    raw_units, _raw_as_adapted = evaluate_units(
        baseline_adapter,
        eval_units,
        args=args,
        device=device,
    )
    adapter, training, _trace = train_adapter(
        raw_train,
        target_train,
        eval_units,
        args=args,
    )
    units, adapted_macro = evaluate_units(adapter, eval_units, args=args, device=device)
    for unit, raw_unit in zip(units, raw_units, strict=True):
        unit['raw'] = raw_unit['raw']
    payload = {
        'config': {
            **config,
            'active_dims': args.active_dims,
            'eval_doc_rows': args.eval_doc_rows,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'max_train_total': args.max_train_total,
            'shared_root': str(args.shared_root),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {
            'adapted_macro': adapted_macro,
            'raw_macro': summarize_raw(raw_units),
        },
        'training': training,
        'units': units,
    }
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
