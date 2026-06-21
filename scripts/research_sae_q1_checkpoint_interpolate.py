#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Interpolate compatible Q1 BM25-SAE checkpoints.',
    )
    parser.add_argument('--base-checkpoint', type=Path, required=True)
    parser.add_argument('--target-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--alpha', type=float, action='append', required=True)
    parser.add_argument('--target-label', required=True)
    parser.add_argument('--output-prefix', default='interp')
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def validate_state_dicts(
    base_state: dict[str, torch.Tensor],
    target_state: dict[str, torch.Tensor],
) -> None:
    base_keys = set(base_state)
    target_keys = set(target_state)
    if base_keys != target_keys:
        mismatch = sorted(base_keys ^ target_keys)
        raise ValueError(f'checkpoint model keys differ: {mismatch[:20]}')
    for key in sorted(base_keys):
        if base_state[key].shape != target_state[key].shape:
            raise ValueError(
                f'checkpoint tensor shape differs for {key}: '
                f'{tuple(base_state[key].shape)} != '
                f'{tuple(target_state[key].shape)}',
            )


def interpolate_payload(
    base_payload: dict[str, Any],
    target_payload: dict[str, Any],
    *,
    alpha: float,
    target_label: str,
    output_id: str,
    base_checkpoint: Path,
    target_checkpoint: Path,
) -> dict[str, Any]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f'alpha must be within [0, 1], got {alpha}')
    base_state = base_payload['model']
    target_state = target_payload['model']
    validate_state_dicts(base_state, target_state)

    payload = copy.deepcopy(base_payload)
    payload['model'] = {}
    for key, base_value in base_state.items():
        target_value = target_state[key]
        if torch.is_floating_point(base_value):
            payload['model'][key] = (
                (1.0 - float(alpha)) * base_value
                + float(alpha) * target_value
            )
        else:
            payload['model'][key] = base_value

    config = dict(payload.get('config') or {})
    config['checkpoint_id'] = output_id
    config['run_name'] = output_id
    config['lineage'] = (
        f"{config.get('lineage', 'Q1 BM25-SAE')} + checkpoint interpolation "
        f"target={target_label} alpha={alpha:.4f}"
    )
    config['checkpoint_interpolation'] = {
        'alpha': float(alpha),
        'base_checkpoint': str(base_checkpoint),
        'target_checkpoint': str(target_checkpoint),
        'target_label': target_label,
    }
    payload['config'] = config

    q1_protocol = dict(payload.get('q1_protocol') or {})
    q1_protocol['checkpoint_id'] = output_id
    q1_protocol['lineage'] = config['lineage']
    q1_protocol['stage'] = 'Q1-DATA-checkpoint-interpolation'
    q1_protocol['experiment_stage'] = 'Q1-DATA-checkpoint-interpolation'
    q1_protocol['checkpoint_interpolation'] = config['checkpoint_interpolation']
    payload['q1_protocol'] = q1_protocol

    payload['best_event'] = dict(payload.get('best_event') or {})
    payload['best_event']['event'] = 'checkpoint_interpolation'
    payload['best_event']['checkpoint_id'] = output_id
    payload['best_event']['interpolation_alpha'] = float(alpha)
    payload['best_event']['interpolation_target_label'] = target_label
    return payload


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_payload = torch.load(
        args.base_checkpoint,
        map_location='cpu',
        weights_only=False,
    )
    target_payload = torch.load(
        args.target_checkpoint,
        map_location='cpu',
        weights_only=False,
    )

    outputs: list[dict[str, Any]] = []
    for alpha in args.alpha:
        output_id = (
            f'{args.output_prefix}-{args.target_label}-alpha{float(alpha):.2f}'
        )
        payload = interpolate_payload(
            base_payload,
            target_payload,
            alpha=float(alpha),
            target_label=args.target_label,
            output_id=output_id,
            base_checkpoint=args.base_checkpoint,
            target_checkpoint=args.target_checkpoint,
        )
        output_path = args.output_dir / f'{output_id}.pt'
        torch.save(payload, output_path)
        row = {
            'alpha': float(alpha),
            'base_checkpoint': str(args.base_checkpoint),
            'path': str(output_path),
            'target_checkpoint': str(args.target_checkpoint),
            'target_label': args.target_label,
        }
        outputs.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    write_json(
        args.output_dir / f'{args.output_prefix}-{args.target_label}-summary.json',
        {'outputs': outputs},
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
