#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Create Stage-D checkpoint weight interpolations.',
    )
    parser.add_argument('--base-checkpoint', type=Path, required=True)
    parser.add_argument('--target-checkpoint', type=Path, required=True)
    parser.add_argument('--output-checkpoint', type=Path, required=True)
    parser.add_argument('--alpha', type=float, required=True)
    parser.add_argument('--run-name', required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_diff_summary(
    base_model: dict[str, torch.Tensor],
    target_model: dict[str, torch.Tensor],
) -> dict[str, Any]:
    common = sorted(set(base_model) & set(target_model))
    floating = 0
    copied = 0
    max_abs_delta = 0.0
    for key in common:
        left = base_model[key]
        right = target_model[key]
        if left.shape != right.shape:
            raise ValueError(f'shape mismatch for {key}: {left.shape} vs {right.shape}')
        if torch.is_floating_point(left):
            floating += 1
            delta = (right.float() - left.float()).abs().max().item()
            max_abs_delta = max(max_abs_delta, float(delta))
        else:
            copied += 1
    return {
        'base_only_tensors': sorted(set(base_model) - set(target_model)),
        'common_tensors': len(common),
        'copied_nonfloating_tensors': copied,
        'floating_tensors': floating,
        'max_abs_target_delta': max_abs_delta,
        'target_only_tensors': sorted(set(target_model) - set(base_model)),
    }


def interpolate_model(
    base_model: dict[str, torch.Tensor],
    target_model: dict[str, torch.Tensor],
    *,
    alpha: float,
) -> dict[str, torch.Tensor]:
    if set(base_model) != set(target_model):
        raise ValueError('checkpoint model tensor key sets differ')
    mixed: dict[str, torch.Tensor] = {}
    for key, base_value in base_model.items():
        target_value = target_model[key]
        if base_value.shape != target_value.shape:
            raise ValueError(f'shape mismatch for {key}: {base_value.shape} vs {target_value.shape}')
        if torch.is_floating_point(base_value):
            mixed[key] = base_value + float(alpha) * (target_value - base_value)
        else:
            if not torch.equal(base_value, target_value):
                raise ValueError(f'non-floating tensor differs for {key}')
            mixed[key] = base_value.clone()
    return mixed


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError(f'alpha must be in [0, 1], got {args.alpha}')

    base = torch.load(args.base_checkpoint, map_location='cpu', weights_only=False)
    target = torch.load(args.target_checkpoint, map_location='cpu', weights_only=False)
    base_model = base['model']
    target_model = target['model']
    diff = tensor_diff_summary(base_model, target_model)
    mixed_model = interpolate_model(base_model, target_model, alpha=args.alpha)

    config = dict(base.get('config') or {})
    config.update(
        {
            'interpolation_alpha': float(args.alpha),
            'interpolation_base_checkpoint': str(args.base_checkpoint),
            'interpolation_target_checkpoint': str(args.target_checkpoint),
            'run_name': args.run_name,
            'stage': 'stage_d1_weight_interpolation',
        },
    )
    payload = {
        **base,
        'best_event': {
            'event': 'interpolation',
            'alpha': float(args.alpha),
            'base_checkpoint': str(args.base_checkpoint),
            'target_checkpoint': str(args.target_checkpoint),
        },
        'config': config,
        'interpolation': {
            **diff,
            'alpha': float(args.alpha),
            'base_checkpoint': str(args.base_checkpoint),
            'base_sha256': sha256(args.base_checkpoint),
            'target_checkpoint': str(args.target_checkpoint),
            'target_sha256': sha256(args.target_checkpoint),
        },
        'model': mixed_model,
    }

    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output_checkpoint)
    write_json(
        args.output_checkpoint.with_suffix('.json'),
        {
            'alpha': float(args.alpha),
            'base_checkpoint': str(args.base_checkpoint),
            'diff': diff,
            'output_checkpoint': str(args.output_checkpoint),
            'output_sha256': sha256(args.output_checkpoint),
            'run_name': args.run_name,
            'target_checkpoint': str(args.target_checkpoint),
        },
    )
    print(json.dumps(payload['interpolation'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
