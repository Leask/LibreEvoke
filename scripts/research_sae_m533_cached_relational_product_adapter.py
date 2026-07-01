#!/usr/bin/env python3
"""M533 cached relational product adapter.

M533 is the first cached neural product-distillation gate after M531/M532:

    cached raw denseout -> residual product adapter -> teacher product surface

Training is still document-only.  It uses no queries, qrels, BM25, route
positives, or ranking losses.  Compared with M530, the expensive PPLX encode is
removed and the loss includes batch relational dense-sim preservation.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import research_sae_m526_corpus_posting_teacher_fit as m526
import research_sae_m530_corpus_denseout_product_distill as m530
import research_sae_m532_cached_denseout_calibration as m532
from research_sae_m393_mteb_tail_bm25_eval import write_json


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m533-cached-relational-product-adapter')


class RelationalProductAdapter(nn.Module):
    def __init__(
        self,
        *,
        dims: int,
        dropout: float,
        hidden_dims: int,
        scale_init: float,
    ) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale_init, dtype=torch.float32))
        self.residual = nn.Sequential(
            nn.LayerNorm(dims),
            nn.Linear(dims, hidden_dims),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dims),
            nn.Linear(hidden_dims, hidden_dims),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, dims, bias=False),
        )
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = F.normalize(values, dim=1, eps=1.0e-12)
        output = values + self.scale * self.residual(values)
        return F.normalize(output, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M533 cached relational product adapter.',
    )
    parser.add_argument('--cache-manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--hidden-dims', type=int, default=4096)
    parser.add_argument('--dropout', type=float, default=0.02)
    parser.add_argument('--scale-init', type=float, default=0.05)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--eval-batch-size', type=int, default=2048)
    parser.add_argument('--learning-rate', type=float, default=8.0e-5)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--cosine-weight', type=float, default=4.0)
    parser.add_argument('--mse-weight', type=float, default=1.0)
    parser.add_argument('--active-bce-weight', type=float, default=0.10)
    parser.add_argument('--active-magnitude-weight', type=float, default=0.25)
    parser.add_argument('--inactive-weight', type=float, default=0.01)
    parser.add_argument('--sign-weight', type=float, default=0.05)
    parser.add_argument('--raw-anchor-weight', type=float, default=1.0)
    parser.add_argument('--relational-weight', type=float, default=2.0)
    parser.add_argument('--active-temperature', type=float, default=0.02)
    parser.add_argument('--sign-temperature', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=5330)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--json-name', default='m533_cached_relational_adapter.json')
    parser.add_argument('--report-name', default='m533_cached_relational_adapter.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m533] {message}', flush=True)


def resolve_device(raw: str) -> torch.device:
    if raw == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1.0e-12)).astype(np.float32)


def load_manifest(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text())


def load_task_arrays(unit: dict[str, Any]) -> dict[str, Any]:
    cache = m532.load_cache(Path(unit['cache_path']))
    return {
        'raw_eval': normalize(cache['doc_raw_eval'].astype(np.float32)),
        'raw_train': normalize(cache['doc_raw_train'].astype(np.float32)),
        'target_eval': normalize(cache['doc_teacher_eval'].astype(np.float32)),
        'target_train': normalize(cache['doc_teacher_train'].astype(np.float32)),
        'task': str(unit['task']),
    }


def concat_train(tasks: Sequence[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    raw = np.concatenate([task['raw_train'] for task in tasks], axis=0)
    target = np.concatenate([task['target_train'] for task in tasks], axis=0)
    return raw.astype(np.float32), target.astype(np.float32)


def active_threshold(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return torch.zeros((values.shape[0], 1), device=values.device)
    return torch.topk(values.abs(), active_dims, dim=1).values[:, -1:]


def relational_mse(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_sim = predicted @ predicted.T
    target_sim = target @ target.T
    if pred_sim.shape[0] > 1:
        mask = ~torch.eye(pred_sim.shape[0], dtype=torch.bool, device=pred_sim.device)
        return F.mse_loss(pred_sim[mask], target_sim[mask])
    return F.mse_loss(pred_sim, target_sim)


def loss_terms(
    *,
    args: argparse.Namespace,
    predicted: torch.Tensor,
    raw_values: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    raw_values = F.normalize(raw_values, dim=1, eps=1.0e-12)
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
    relational = relational_mse(predicted, target)
    loss = (
        args.cosine_weight * cosine
        + args.mse_weight * mse
        + args.active_bce_weight * active_bce
        + args.active_magnitude_weight * active_magnitude
        + args.inactive_weight * inactive
        + args.sign_weight * sign
        + args.raw_anchor_weight * raw_anchor
        + args.relational_weight * relational
    )
    return {
        'active_bce': active_bce,
        'active_magnitude': active_magnitude,
        'cosine': cosine,
        'inactive': inactive,
        'loss': loss,
        'mse': mse,
        'raw_anchor': raw_anchor,
        'relational': relational,
        'sign': sign,
    }


@torch.no_grad()
def project(
    model: RelationalProductAdapter,
    values: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    model.to(device)
    model.eval()
    chunks = []
    for start in range(0, len(values), args.eval_batch_size):
        batch = torch.tensor(
            values[start:start + args.eval_batch_size],
            dtype=torch.float32,
            device=device,
        )
        chunks.append(model(batch).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else values.copy()


def evaluate(
    model: RelationalProductAdapter,
    tasks: Sequence[dict[str, Any]],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    units = []
    adapted_rows = []
    for task in tasks:
        adapted = project(model, task['raw_eval'], args=args, device=device)
        raw_metrics = m530.metrics_for(
            task['raw_eval'],
            task['target_eval'],
            args.active_dims,
        )
        adapted_metrics = m530.metrics_for(
            adapted,
            task['target_eval'],
            args.active_dims,
        )
        units.append({
            'adapted': adapted_metrics,
            'raw': raw_metrics,
            'task': task['task'],
        })
        adapted_rows.append(adapted_metrics)
    macro = {
        key: float(np.mean([row[key] for row in adapted_rows]))
        for key in sorted(adapted_rows[0])
    } if adapted_rows else {}
    return units, macro


def raw_macro(units: Sequence[dict[str, Any]]) -> dict[str, float]:
    rows = [unit['raw'] for unit in units]
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in sorted(rows[0])
    } if rows else {}


def train_model(
    raw_train: np.ndarray,
    target_train: np.ndarray,
    tasks: Sequence[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> tuple[RelationalProductAdapter, dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model = RelationalProductAdapter(
        dims=int(raw_train.shape[1]),
        dropout=args.dropout,
        hidden_dims=args.hidden_dims,
        scale_init=args.scale_init,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loader = DataLoader(
        TensorDataset(
            torch.tensor(raw_train, dtype=torch.float32),
            torch.tensor(target_train, dtype=torch.float32),
        ),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    initial_units, initial_macro = evaluate(model, tasks, args=args, device=device)
    best_state = copy.deepcopy(model.state_dict())
    best_score = float(initial_macro.get('active_recall', 0.0))
    best_epoch = 0
    trace = []
    for epoch in range(args.epochs):
        model.train()
        epoch_terms: dict[str, list[float]] = {}
        for raw_batch, target_batch in loader:
            raw_batch = raw_batch.to(device)
            target_batch = target_batch.to(device)
            predicted = model(raw_batch)
            losses = loss_terms(
                args=args,
                predicted=predicted,
                raw_values=raw_batch,
                target=target_batch,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key, value in losses.items():
                epoch_terms.setdefault(key, []).append(float(value.detach().cpu()))
        _units, macro = evaluate(model, tasks, args=args, device=device)
        score = float(macro.get('active_recall', 0.0))
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
        row = {
            key: round(float(np.mean(values)), 8)
            for key, values in sorted(epoch_terms.items())
        }
        row.update({
            'epoch': epoch + 1,
            'eval_active_recall': round(score, 8),
            'eval_cosine': round(float(macro.get('cosine', 0.0)), 8),
        })
        trace.append(row)
        log(
            f'epoch {epoch + 1}/{args.epochs}: '
            f"loss={row['loss']:.6f} "
            f"active={row['eval_active_recall']:.5f} "
            f"cos={row['eval_cosine']:.5f}",
        )
    model.load_state_dict(best_state)
    total = sum(parameter.numel() for parameter in model.parameters())
    return model.cpu(), {
        'best_active_recall': round(best_score, 8),
        'best_epoch': best_epoch,
        'initial_active_recall': round(
            float(initial_macro.get('active_recall', 0.0)),
            8,
        ),
        'initial_cosine': round(float(initial_macro.get('cosine', 0.0)), 8),
        'trace': trace,
        'train_rows': int(len(raw_train)),
        'trainable_parameters': int(total),
    }, initial_units


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    raw = payload['summary']['raw_macro']
    adapted = payload['summary']['adapted_macro']
    lines = [
        '# M533 Cached Relational Product Adapter',
        '',
        'M533 trains a cached document-only neural adapter with pointwise and',
        'batch relational dense-sim losses. Queries, qrels, BM25, and ranking',
        'losses are not used.',
        '',
        '## Macro',
        '',
        '| Source | Active Recall | Cosine | Active Jaccard | MSE |',
        '| --- | ---: | ---: | ---: | ---: |',
        f"| `raw` | {raw['active_recall']:.5f} | {raw['cosine']:.5f} | "
        f"{raw['active_jaccard']:.5f} | {raw['mse']:.8f} |",
        f"| `adapted` | {adapted['active_recall']:.5f} | "
        f"{adapted['cosine']:.5f} | {adapted['active_jaccard']:.5f} | "
        f"{adapted['mse']:.8f} |",
        '',
        '## Task Diagnostics',
        '',
        '| Task | Raw Active | Adapted Active | Raw Cos | Adapted Cos |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for unit in payload['units']:
        lines.append(
            f"| `{unit['task']}` | {unit['raw']['active_recall']:.5f} | "
            f"{unit['adapted']['active_recall']:.5f} | "
            f"{unit['raw']['cosine']:.5f} | "
            f"{unit['adapted']['cosine']:.5f} |",
        )
    lines.extend([
        '',
        '## Training',
        '',
        f"`{payload['training']}`",
        '',
        '## Config',
        '',
        f"`{payload['config']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.cache_manifest)
    tasks = [load_task_arrays(unit) for unit in manifest['units']]
    raw_train, target_train = concat_train(tasks)
    model, training, _initial_units = train_model(
        raw_train,
        target_train,
        tasks,
        args=args,
    )
    device = resolve_device(args.device)
    units, adapted_macro = evaluate(model, tasks, args=args, device=device)
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'batch_size': args.batch_size,
            'cache_manifest': str(args.cache_manifest),
            'epochs': args.epochs,
            'hidden_dims': args.hidden_dims,
            'relational_weight': args.relational_weight,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {
            'adapted_macro': adapted_macro,
            'raw_macro': raw_macro(units),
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
