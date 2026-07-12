#!/usr/bin/env python3
"""Run a forward/backward-only memory canary for M1690 S2A."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from train_m1690_paired_sparse_kd import (
    BRANCHES,
    batch_scores,
    candidate_kl,
    load_model,
    load_training_rows,
    set_seed,
    source_signature,
)


SCHEMA = 'm1690_training_memory_canary_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--branch',
        choices=BRANCHES,
        default='stored_cross_kd',
    )
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-seq-length', type=int, default=512)
    parser.add_argument('--max-reserved-ratio', type=float, default=0.85)
    parser.add_argument('--seed', type=int, default=1690)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def memory_gate(
    *,
    finite_loss: bool,
    finite_gradients: bool,
    peak_reserved_bytes: int,
    total_bytes: int,
    max_reserved_ratio: float,
) -> dict[str, Any]:
    ratio = peak_reserved_bytes / max(total_bytes, 1)
    return {
        'finite_loss': finite_loss,
        'finite_gradients': finite_gradients,
        'peak_reserved_ratio': ratio,
        'max_reserved_ratio': max_reserved_ratio,
        'memory_pass': ratio < max_reserved_ratio,
        'pass': (
            finite_loss
            and finite_gradients
            and ratio < max_reserved_ratio
        ),
    }


def all_gradients_finite(model: Any) -> bool:
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    return bool(gradients) and all(
        bool(torch.isfinite(gradient).all()) for gradient in gradients
    )


def render(payload: Mapping[str, Any]) -> str:
    gate = payload['gate']
    memory = payload['memory']
    return '\n'.join(
        [
            '# M1690 S2A Memory Canary',
            '',
            f"Decision: **{payload['decision']}**",
            '',
            f"- branch: `{payload['branch']}`",
            f"- loss: `{payload['loss']:.6f}`",
            f"- peak allocated bytes: `{memory['peak_allocated_bytes']}`",
            f"- peak reserved bytes: `{memory['peak_reserved_bytes']}`",
            f"- device bytes: `{memory['total_bytes']}`",
            f"- reserved ratio: `{gate['peak_reserved_ratio']:.2%}`",
            f"- finite gradients: `{gate['finite_gradients']}`",
            '',
        ]
    )


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.batch_size <= 0:
        raise ValueError('batch size must be positive')
    args.output_dir.mkdir(parents=True)
    set_seed(args.seed)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    rows = load_training_rows(args.data, args.branch)
    batch = rows[:args.batch_size]
    if len(batch) != args.batch_size:
        raise ValueError('not enough rows for the locked canary batch')
    tokenizer, model = load_model(args.model_path, device)
    model.train()
    model.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    scores, _queries, _documents = batch_scores(
        model,
        tokenizer,
        batch,
        device=device,
        max_length=args.max_seq_length,
    )
    teacher = torch.as_tensor(
        [row['teacher'] for row in batch],
        dtype=torch.float32,
        device=device,
    )
    loss = candidate_kl(scores, teacher)
    loss.backward()
    finite_loss = bool(torch.isfinite(loss))
    finite_gradients = all_gradients_finite(model)
    if device.type == 'cuda':
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        total_bytes = torch.cuda.get_device_properties(device).total_memory
    else:
        peak_allocated = 0
        peak_reserved = 0
        total_bytes = 1
    gate = memory_gate(
        finite_loss=finite_loss,
        finite_gradients=finite_gradients,
        peak_reserved_bytes=peak_reserved,
        total_bytes=total_bytes,
        max_reserved_ratio=args.max_reserved_ratio,
    )
    payload = {
        'schema': SCHEMA,
        'decision': 'authorize_s2a' if gate['pass'] else 'stop_s2a',
        'branch': args.branch,
        'loss': float(loss.detach()),
        'gate': gate,
        'memory': {
            'peak_allocated_bytes': peak_allocated,
            'peak_reserved_bytes': peak_reserved,
            'total_bytes': total_bytes,
        },
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'model_path': str(args.model_path.resolve()),
            'output_dir': str(args.output_dir.resolve()),
        },
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    model.zero_grad(set_to_none=True)
    print(f"[m1690-memory] decision={payload['decision']}", flush=True)


if __name__ == '__main__':
    main()
