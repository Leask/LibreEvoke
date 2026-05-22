#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import torch

from research_sae_common import ensure_dir, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Interpolate compatible SAE checkpoints.',
    )
    parser.add_argument('--base-checkpoint', type=Path, required=True)
    parser.add_argument('--target-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--alpha', type=float, action='append', required=True)
    parser.add_argument('--output-prefix', default='interp_alpha')
    return parser.parse_args()


def validate_state_dicts(
    base_state: dict[str, torch.Tensor],
    target_state: dict[str, torch.Tensor],
) -> None:
    base_keys = set(base_state)
    target_keys = set(target_state)
    if base_keys != target_keys:
        missing = sorted(base_keys ^ target_keys)
        raise ValueError(f'checkpoint state keys differ: {missing[:20]}')
    for key in sorted(base_keys):
        if base_state[key].shape != target_state[key].shape:
            raise ValueError(
                f'checkpoint state shape differs for {key}: '
                f'{tuple(base_state[key].shape)} != '
                f'{tuple(target_state[key].shape)}'
            )


def interpolate_payload(
    base_payload: dict[str, Any],
    target_payload: dict[str, Any],
    *,
    alpha: float,
) -> dict[str, Any]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f'alpha must be within [0, 1], got {alpha}')

    base_state = base_payload['state_dict']
    target_state = target_payload['state_dict']
    validate_state_dicts(base_state, target_state)

    payload = copy.deepcopy(base_payload)
    payload['state_dict'] = {}
    for key, base_value in base_state.items():
        target_value = target_state[key]
        if torch.is_floating_point(base_value):
            payload['state_dict'][key] = (
                (1.0 - alpha) * base_value + alpha * target_value
            )
        else:
            payload['state_dict'][key] = base_value

    payload['selected_epoch'] = (
        f'interpolated_base_to_target_alpha_{alpha:.6f}'
    )
    payload['selection_metric'] = 'checkpoint_interpolation'
    payload['selection_score'] = float(alpha)
    payload['arguments'] = dict(payload.get('arguments', {}))
    payload['arguments']['selection_metric'] = 'checkpoint_interpolation'
    return payload


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)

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

    outputs = []
    for alpha in args.alpha:
        payload = interpolate_payload(
            base_payload,
            target_payload,
            alpha=float(alpha),
        )
        output_path = (
            args.output_dir / f'{args.output_prefix}_{alpha:.2f}.pt'
        )
        torch.save(payload, output_path)
        outputs.append(
            {
                'alpha': float(alpha),
                'path': str(output_path),
                'base_checkpoint': str(args.base_checkpoint),
                'target_checkpoint': str(args.target_checkpoint),
            }
        )
        print(output_path, flush=True)

    write_json(
        args.output_dir / 'checkpoint_interpolation_summary.json',
        {'outputs': outputs},
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
