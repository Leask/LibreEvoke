#!/usr/bin/env python3
"""M539 cached nonlinear product calibration.

M537 showed that closed-form output calibration has very little headroom.  M539
tests a slightly stronger diagnostic without touching the text encoder:

    cached raw PPLX denseout -> residual MLP -> teacher dense/product surface

This is still corpus-only and query-independent.  It uses no queries, qrels,
BM25 features, route positives, or ranking losses.  If this cached nonlinear
adapter cannot materially improve over raw denseout, the next useful work is
not another shallow output head; it is deeper representation distillation or a
stage-two scorer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_m393_mteb_tail_bm25_eval import write_json
import research_sae_m536_overcomplete_corpus_product_distill as m536


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m539-cached-nonlinear-calibration')


class ResidualCalibrator(nn.Module):
    def __init__(self, dims: int, hidden_dims: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dims, hidden_dims),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, dims),
        )
        self.scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = self.net(values)
        calibrated = values + self.scale * residual
        return F.normalize(calibrated, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M539 cached nonlinear product calibration.',
    )
    parser.add_argument('--cache-manifest', type=Path, required=True)
    parser.add_argument('--local-cache-dir', type=Path, default=None)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--teacher-active-dims', type=int, default=128)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--selection-prefix', type=int, default=256)
    parser.add_argument('--prefixes', default='128,160,192,224,256,384,512')
    parser.add_argument('--hidden-dims', type=int, default=2048)
    parser.add_argument('--dropout', type=float, default=0.02)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--cosine-weight', type=float, default=1.0)
    parser.add_argument('--mse-weight', type=float, default=0.2)
    parser.add_argument('--soft-support-kl-weight', type=float, default=1.0)
    parser.add_argument('--support-magnitude-weight', type=float, default=1.0)
    parser.add_argument('--inactive-weight', type=float, default=0.02)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=5390)
    parser.add_argument('--json-name', default='m539_cached_nonlinear.json')
    parser.add_argument('--report-name', default='m539_cached_nonlinear.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m539] {message}', flush=True)


def parse_ints(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(',') if item.strip()]


def resolve_device(raw: str) -> torch.device:
    if raw != 'auto':
        return torch.device(raw)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1.0e-12)).astype(np.float32)


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def resolve_cache_path(unit: dict[str, Any], args: argparse.Namespace) -> Path:
    path = Path(unit['cache_path'])
    if path.exists():
        return path
    if args.local_cache_dir is not None:
        candidate = args.local_cache_dir / path.name
        if candidate.exists():
            return candidate
    peer = args.cache_manifest.parent / path.name
    if peer.exists():
        return peer
    raise FileNotFoundError(f'missing cache for {unit["task"]}: {path}')


def load_arrays(
    manifest: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    train_raw = []
    train_target = []
    eval_units = []
    for unit in manifest['units']:
        with np.load(resolve_cache_path(unit, args)) as cache:
            raw_train = normalize(cache['doc_raw_train'].astype(np.float32))
            teacher_train = normalize(cache['doc_teacher_train'].astype(np.float32))
            raw_eval = normalize(cache['doc_raw_eval'].astype(np.float32))
            teacher_eval = normalize(cache['doc_teacher_eval'].astype(np.float32))
        train_raw.append(raw_train)
        train_target.append(teacher_train)
        eval_units.append({
            'raw_eval': raw_eval,
            'task': str(unit['task']),
            'teacher_eval': teacher_eval,
            'train_docs': int(raw_train.shape[0]),
        })
    return (
        np.concatenate(train_raw, axis=0),
        np.concatenate(train_target, axis=0),
        eval_units,
    )


def active_mask(values: torch.Tensor, count: int) -> torch.Tensor:
    if count <= 0 or count >= values.shape[-1]:
        return torch.ones_like(values)
    indices = torch.topk(values.abs(), count, dim=1).indices
    return torch.zeros_like(values).scatter_(1, indices, 1.0)


def loss_row(
    predicted: torch.Tensor,
    target: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    predicted = F.normalize(predicted, dim=1, eps=1.0e-12)
    target = F.normalize(target, dim=1, eps=1.0e-12)
    support = active_mask(target, args.support_prefix)
    target_probs = m536.soft_support_target(
        target,
        support_mask=support,
        temperature=args.support_temperature,
    )
    pred_log_probs = F.log_softmax(
        predicted.abs() / max(args.support_temperature, 1.0e-6),
        dim=1,
    )
    soft_support_kl = F.kl_div(
        pred_log_probs,
        target_probs,
        reduction='batchmean',
    )
    cosine = 1.0 - torch.sum(predicted * target, dim=1).mean()
    mse = F.mse_loss(predicted, target)
    support_magnitude = F.mse_loss(predicted * support, target * support)
    inactive = torch.mean((predicted * (1.0 - support)) ** 2)
    loss = (
        args.cosine_weight * cosine
        + args.mse_weight * mse
        + args.soft_support_kl_weight * soft_support_kl
        + args.support_magnitude_weight * support_magnitude
        + args.inactive_weight * inactive
    )
    return {
        'cosine': cosine,
        'inactive': inactive,
        'loss': loss,
        'mse': mse,
        'soft_support_kl': soft_support_kl,
        'support_magnitude': support_magnitude,
    }


def top_indices(values: np.ndarray, count: int) -> np.ndarray:
    count = int(min(count, values.shape[1]))
    return np.argpartition(np.abs(values), -count, axis=1)[:, -count:]


def prefix_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    prefix: int,
    teacher_count: int,
) -> float:
    pred_rows = top_indices(predicted, prefix)
    target_rows = top_indices(target, teacher_count)
    scores = []
    for left, right in zip(pred_rows, target_rows, strict=True):
        scores.append(len(set(left.tolist()) & set(right.tolist())))
    return float(np.mean(scores) / max(1, teacher_count)) if scores else 0.0


def row_cosine(predicted: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.sum(normalize(predicted) * normalize(target), axis=1)))


def metrics_for(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    args: argparse.Namespace,
    prefixes: Sequence[int],
) -> dict[str, float]:
    rows = {'cosine': row_cosine(predicted, target)}
    for prefix in prefixes:
        key = f'top{prefix}_recall_teacher_top{args.teacher_active_dims}'
        rows[key] = prefix_recall(
            predicted,
            target,
            prefix=prefix,
            teacher_count=args.teacher_active_dims,
        )
    return rows


@torch.no_grad()
def project(
    model: ResidualCalibrator,
    values: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    chunks = []
    for start in range(0, len(values), batch_size):
        batch = torch.tensor(
            values[start:start + batch_size],
            dtype=torch.float32,
            device=device,
        )
        chunks.append(model(batch).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def evaluate(
    model: ResidualCalibrator,
    eval_units: Sequence[dict[str, Any]],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, Any]]:
    prefixes = parse_ints(args.prefixes)
    units = []
    for unit in eval_units:
        calibrated = project(
            model,
            unit['raw_eval'],
            batch_size=args.batch_size,
            device=device,
        )
        units.append({
            'eval_docs': int(unit['raw_eval'].shape[0]),
            'methods': {
                'calibrated': metrics_for(
                    calibrated,
                    unit['teacher_eval'],
                    args=args,
                    prefixes=prefixes,
                ),
                'raw': metrics_for(
                    unit['raw_eval'],
                    unit['teacher_eval'],
                    args=args,
                    prefixes=prefixes,
                ),
            },
            'task': unit['task'],
            'train_docs': int(unit['train_docs']),
        })
    return units


def average_dicts(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted(rows[0])
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in keys
    }


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    methods = sorted(units[0]['methods']) if units else []
    return {
        method: average_dicts([
            unit['methods'][method]
            for unit in units
        ])
        for method in methods
    }


def train(
    raw_train: np.ndarray,
    teacher_train: np.ndarray,
    eval_units: Sequence[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> tuple[ResidualCalibrator, dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model = ResidualCalibrator(
        dims=raw_train.shape[1],
        dropout=args.dropout,
        hidden_dims=args.hidden_dims,
    ).to(device)
    dataset = TensorDataset(
        torch.tensor(raw_train, dtype=torch.float32),
        torch.tensor(teacher_train, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        generator=torch.Generator().manual_seed(args.seed),
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    initial_units = evaluate(model, eval_units, args=args, device=device)
    trace = []
    for epoch in range(args.epochs):
        model.train()
        epoch_values: dict[str, list[float]] = {
            key: []
            for key in [
                'cosine',
                'inactive',
                'loss',
                'mse',
                'soft_support_kl',
                'support_magnitude',
            ]
        }
        for raw_batch, target_batch in loader:
            predicted = model(raw_batch.to(device))
            losses = loss_row(
                predicted,
                target_batch.to(device),
                args,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key in epoch_values:
                epoch_values[key].append(float(losses[key].detach().cpu()))
        row = {
            key: round(float(np.mean(values)), 8)
            for key, values in sorted(epoch_values.items())
        }
        row['epoch'] = epoch + 1
        trace.append(row)
        log(
            f"epoch {epoch + 1}/{args.epochs}: "
            f"loss={row['loss']:.6f} "
            f"cos={row['cosine']:.6f} "
            f"kl={row['soft_support_kl']:.6f}",
        )
    return model, {'device': str(device), 'trace': trace}, initial_units


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    initial = payload['initial_summary']
    selection = payload['selection_metric']
    lines = [
        '# M539 Cached Nonlinear Product Calibration',
        '',
        'M539 trains a residual MLP over cached raw PPLX denseout. It does not',
        'train the text encoder and uses no queries, qrels, BM25 features,',
        'route positives, or ranking losses.',
        '',
        '## Macro',
        '',
        '| Method | Selection | Top128 | Top512 | Cosine |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    top128 = f"top128_recall_teacher_top{payload['teacher_active_dims']}"
    top512 = f"top512_recall_teacher_top{payload['teacher_active_dims']}"
    for method in ['raw', 'calibrated']:
        row = summary[method]
        lines.append(
            f"| `{method}` | {row[selection]:.6f} | "
            f"{row[top128]:.6f} | {row[top512]:.6f} | "
            f"{row['cosine']:.6f} |",
        )
    lines.extend([
        '',
        '## Initial Macro',
        '',
        f"`{initial}`",
        '',
        '## Training',
        '',
        f"`{payload['training']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    manifest = load_manifest(args.cache_manifest)
    raw_train, teacher_train, eval_units = load_arrays(manifest, args)
    log(f'train rows={len(raw_train)} dims={raw_train.shape[1]}')
    model, training, initial_units = train(
        raw_train,
        teacher_train,
        eval_units,
        args=args,
    )
    device = resolve_device(args.device)
    model.to(device)
    units = evaluate(model, eval_units, args=args, device=device)
    selection = f'top{args.selection_prefix}_recall_teacher_top'
    selection = f'{selection}{args.teacher_active_dims}'
    return {
        'cache_manifest': str(args.cache_manifest),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'initial_summary': summarize(initial_units),
        'selection_metric': selection,
        'summary': summarize(units),
        'teacher_active_dims': args.teacher_active_dims,
        'training': training,
        'units': units,
    }


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
