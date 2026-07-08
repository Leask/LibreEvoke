#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from analyze_rankstage_l2_atom_runtime_gate import (
    FEATURE_COLUMNS,
    METRIC,
    policy_breakdowns,
    safe_float,
    scale_key,
    scale_label,
    select_gate_policy,
    write_json,
)


DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l2-s43-runtime-mlp-gate-v1')
DEFAULT_GATE_SCALES = ('0.50', '0.75', '1.00')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train an MLP admission gate from S42 runtime-safe feature rows.',
    )
    parser.add_argument('--features-jsonl', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--gate-scale', action='append', default=[])
    parser.add_argument('--gate-label-margin', type=float, default=0.0)
    parser.add_argument('--large-loss-weight', type=float, default=0.10)
    parser.add_argument('--negative-rate-weight', type=float, default=0.0)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=1200)
    parser.add_argument('--lr', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=42840)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


class MlpGate(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, max(8, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(max(8, hidden_dim // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_scales(values: Sequence[str]) -> list[float]:
    raw = values or list(DEFAULT_GATE_SCALES)
    return sorted({float(value) for value in raw if float(value) > 0.0})


def split_rows(rows: Sequence[dict[str, Any]], split_group: str) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get('split_group') or '') == split_group]


def matrix(rows: Sequence[dict[str, Any]], features: Sequence[str]) -> torch.Tensor:
    return torch.tensor(
        [[safe_float(row.get(feature)) for feature in features] for row in rows],
        dtype=torch.float32,
    )


def labels(rows: Sequence[dict[str, Any]], scale: float, margin: float) -> torch.Tensor:
    suffix = scale_key(scale_label(scale))
    return torch.tensor(
        [
            1.0
            if safe_float(row.get(f'delta_{METRIC}_scale{suffix}')) > float(margin)
            else 0.0
            for row in rows
        ],
        dtype=torch.float32,
    )


def normalize_train(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True)
    std = torch.where(std < 1.0e-9, torch.ones_like(std), std)
    return (x - mean) / std, mean, std


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std


def train_model(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    input_dim: int,
    hidden_dim: int,
    dropout: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
) -> tuple[MlpGate, list[dict[str, float]]]:
    torch.manual_seed(seed)
    random.seed(seed)
    model = MlpGate(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout).to(device)
    x = x.to(device)
    y = y.to(device)
    pos = y.sum().clamp_min(1.0)
    neg = (y.numel() - y.sum()).clamp_min(1.0)
    pos_weight = neg / pos
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    history: list[dict[str, float]] = []
    for epoch in range(1, max(1, int(epochs)) + 1):
        model.train()
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 10) == 0:
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                pred = probs >= 0.5
                history.append(
                    {
                        'epoch': float(epoch),
                        'loss': float(loss.detach().cpu()),
                        'accuracy_at_0p5': float((pred == (y > 0.5)).float().mean().cpu()),
                        'positive_rate_at_0p5': float(pred.float().mean().cpu()),
                    },
                )
    return model, history


def predict(
    model: MlpGate,
    x: torch.Tensor,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> list[float]:
    model.eval()
    with torch.no_grad():
        x_norm = normalize(x, mean, std).to(device)
        probs = torch.sigmoid(model(x_norm)).detach().cpu()
    return [float(value) for value in probs.tolist()]


def tune_threshold(
    rows: Sequence[dict[str, Any]],
    probs: Sequence[float],
    *,
    scale: float,
    large_loss_weight: float,
    negative_rate_weight: float,
) -> tuple[float, dict[str, Any]]:
    best_threshold = 0.50
    best_summary: dict[str, Any] | None = None
    best_score = -float('inf')
    for threshold in [index / 100.0 for index in range(5, 96, 5)]:
        policy_rows = select_gate_policy(
            rows,
            probs=probs,
            threshold=threshold,
            scale=scale,
            name=f'tune_mlp_scale{scale_key(scale_label(scale))}',
        )
        summary = policy_breakdowns(policy_rows)['all']
        negative_rate = summary['negative_rows'] / max(1, summary['rows'])
        score = (
            safe_float(summary['mean_delta_ndcg@20'])
            - float(large_loss_weight) * safe_float(summary['large_loss_rate'])
            - float(negative_rate_weight) * negative_rate
        )
        if score > best_score:
            best_threshold = threshold
            best_summary = summary
            best_score = score
    assert best_summary is not None
    return best_threshold, {'selection_score': best_score, **best_summary}


def format_float(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:+.6f}' if math.isfinite(value) and abs(value) > 1.0e-12 else '0.000000'
    return str(value)


def markdown_table(rows: Sequence[dict[str, Any]], columns: Sequence[tuple[str, str]]) -> list[str]:
    lines = [
        '| ' + ' | '.join(title for title, _key in columns) + ' |',
        '| ' + ' | '.join('---' for _title, _key in columns) + ' |',
    ]
    for row in rows:
        lines.append(
            '| ' + ' | '.join(format_float(row.get(key, '')) for _title, key in columns) + ' |',
        )
    return lines


def compact_row(policy: str, split: str, summary: dict[str, Any], selected: dict[str, int]) -> dict[str, Any]:
    all_summary = summary['all']
    return {
        'policy': policy,
        'split': split,
        'rows': all_summary['rows'],
        'mean_delta_ndcg@20': all_summary['mean_delta_ndcg@20'],
        'negative_rows': all_summary['negative_rows'],
        'teacher_capture_rate_ndcg@20': all_summary['teacher_capture_rate_ndcg@20'],
        'rank1_demotion_rate': all_summary['rank1_demotion_rate'],
        'large_loss_rate': all_summary['large_loss_rate'],
        'selected_scales': ', '.join(f'{key}:{value}' for key, value in sorted(selected.items())),
    }


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for policy, model in summary['models'].items():
        for split_name, split_summary in model['splits'].items():
            rows.append(
                compact_row(
                    policy,
                    split_name,
                    split_summary,
                    split_summary.get('selected_scale_counts', {}),
                ),
            )
    lines = [
        f"# {summary['run_name']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- features_jsonl: `{summary['features_jsonl']}`",
        f"- train_rows: `{summary['train_rows']}`",
        f"- test_rows: `{summary['test_rows']}`",
        f"- holdout_rows: `{summary['holdout_rows']}`",
        '',
        '## MLP Gate Policies',
        '',
        *markdown_table(
            rows,
            [
                ('policy', 'policy'),
                ('split', 'split'),
                ('rows', 'rows'),
                ('mean delta', 'mean_delta_ndcg@20'),
                ('negative rows', 'negative_rows'),
                ('teacher capture', 'teacher_capture_rate_ndcg@20'),
                ('rank1 demotion', 'rank1_demotion_rate'),
                ('large loss', 'large_loss_rate'),
                ('selected scales', 'selected_scales'),
            ],
        ),
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    gate_scales = parse_scales(args.gate_scale)
    rows = read_jsonl(args.features_jsonl)
    train_rows = split_rows(rows, 'validation')
    test_rows = split_rows(rows, 'test')
    holdout_rows = split_rows(rows, 'holdout')
    if len(train_rows) < 2:
        raise ValueError('too few validation rows for training')

    train_x_raw = matrix(train_rows, FEATURE_COLUMNS)
    train_x, feature_mean, feature_std = normalize_train(train_x_raw)

    models: dict[str, Any] = {}
    for index, scale in enumerate(gate_scales):
        train_y = labels(train_rows, scale, float(args.gate_label_margin))
        model, history = train_model(
            train_x,
            train_y,
            input_dim=len(FEATURE_COLUMNS),
            hidden_dim=int(args.hidden_dim),
            dropout=float(args.dropout),
            epochs=int(args.epochs),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            seed=int(args.seed) + index,
            device=device,
        )
        train_probs = predict(
            model,
            train_x_raw,
            mean=feature_mean,
            std=feature_std,
            device=device,
        )
        threshold, threshold_summary = tune_threshold(
            train_rows,
            train_probs,
            scale=scale,
            large_loss_weight=float(args.large_loss_weight),
            negative_rate_weight=float(args.negative_rate_weight),
        )
        policy = f'mlp_gate_scale{scale_key(scale_label(scale))}'
        model_summary: dict[str, Any] = {
            'scale': scale_label(scale),
            'positive_train_rows': int(train_y.sum().item()),
            'threshold': threshold,
            'threshold_train_summary': threshold_summary,
            'history': history,
            'splits': {},
        }
        for split_name, split_data in [
            ('validation', train_rows),
            ('test', test_rows),
            ('holdout', holdout_rows),
            ('all', rows),
        ]:
            if not split_data:
                continue
            probs = predict(
                model,
                matrix(split_data, FEATURE_COLUMNS),
                mean=feature_mean,
                std=feature_std,
                device=device,
            )
            policy_rows = select_gate_policy(
                split_data,
                probs=probs,
                threshold=threshold,
                scale=scale,
                name=policy,
            )
            model_summary['splits'][split_name] = policy_breakdowns(policy_rows)
        models[policy] = model_summary

    output_summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'features_jsonl': str(args.features_jsonl),
        'feature_columns': list(FEATURE_COLUMNS),
        'device': str(device),
        'gate_scales': [scale_label(scale) for scale in gate_scales],
        'train_rows': len(train_rows),
        'test_rows': len(test_rows),
        'holdout_rows': len(holdout_rows),
        'hidden_dim': int(args.hidden_dim),
        'epochs': int(args.epochs),
        'lr': float(args.lr),
        'weight_decay': float(args.weight_decay),
        'dropout': float(args.dropout),
        'models': models,
        'outputs': {
            'summary_json': str(args.output_dir / 'rankstage_l2_atom_runtime_mlp_gate_summary.json'),
            'summary_md': str(args.output_dir / 'rankstage_l2_atom_runtime_mlp_gate_summary.md'),
        },
    }
    write_json(args.output_dir / 'rankstage_l2_atom_runtime_mlp_gate_summary.json', output_summary)
    write_markdown(args.output_dir / 'rankstage_l2_atom_runtime_mlp_gate_summary.md', output_summary)
    print(
        json.dumps(
            {
                'elapsed_seconds': output_summary['elapsed_seconds'],
                'output_dir': str(args.output_dir),
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
