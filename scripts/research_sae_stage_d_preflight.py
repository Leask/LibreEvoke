#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from research_sae_common import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Stage-D checkpoint preflight.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reference-checkpoint', type=Path, default=None)
    parser.add_argument('--output', type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def payload_summary(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    return {
        'best_event_step': (payload.get('best_event') or {}).get('step'),
        'config': {
            key: config.get(key)
            for key in (
                'd_model',
                'feature_k',
                'fusion_bm25_mode',
                'n_features',
                'run_name',
                'score_fusion_bm25_weight',
                'score_fusion_sae_weight',
                'stage',
                'steps',
            )
            if key in config
        },
        'path': str(path),
        'sha256': sha256(path),
    }


def compare_models(left: Path, right: Path) -> dict[str, Any]:
    left_payload = torch.load(left, map_location='cpu', weights_only=False)
    right_payload = torch.load(right, map_location='cpu', weights_only=False)
    left_state = left_payload['model']
    right_state = right_payload['model']
    left_keys = set(left_state)
    right_keys = set(right_state)
    common = sorted(left_keys & right_keys)
    max_abs = 0.0
    differing = 0
    for key in common:
        delta = (left_state[key].detach().float() - right_state[key].detach().float()).abs()
        value = float(delta.max()) if delta.numel() else 0.0
        if value > 0.0:
            differing += 1
        max_abs = max(max_abs, value)
    return {
        'common_tensors': len(common),
        'differing_tensors': differing,
        'left_only_keys': sorted(left_keys - right_keys),
        'max_abs_diff': max_abs,
        'models_identical': differing == 0 and not (left_keys - right_keys) and not (right_keys - left_keys),
        'right_only_keys': sorted(right_keys - left_keys),
    }


def main() -> int:
    args = parse_args()
    payload = {'checkpoint': payload_summary(args.checkpoint)}
    if args.reference_checkpoint is not None:
        payload['reference_checkpoint'] = payload_summary(args.reference_checkpoint)
        payload['model_compare'] = compare_models(args.checkpoint, args.reference_checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
