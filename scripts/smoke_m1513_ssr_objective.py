#!/usr/bin/env python3
"""Run a bounded forward/backward smoke for the paper-aligned SSR loss."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


EXPECTED_LOSSES = {
    'reconstruction',
    'reconstruction_4k',
    'auxk',
    'unsupervised_cl',
    'maxsim',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ssr-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--model-name',
        default='prajjwal1/bert-tiny',
    )
    parser.add_argument('--device', default='cuda:0')
    return parser.parse_args()


def move_to_device(features: dict, device: str) -> dict:
    return {
        key: value.to(device) if hasattr(value, 'to') else value
        for key, value in features.items()
    }


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.ssr_root.resolve()))

    import torch

    from ssr.losses import CombinedSAELoss, LossWeights
    from ssr.model import build_ssr

    torch.manual_seed(1513)
    model = build_ssr(
        args.model_name,
        n_latents=512,
        topk=8,
        auxk=32,
        token_scope='all',
        device=args.device,
    )
    model.train()

    text_columns = [
        [
            'what improves sparse information retrieval',
            'how do sparse retrieval models work',
        ],
        [
            'sparse token groups preserve fine grained interactions',
            'posting lists can support late interaction retrieval',
        ],
        [
            'a recipe for chocolate cake',
            'weather observations from a coastal station',
        ],
    ]
    sentence_features = [
        move_to_device(model.tokenize(texts), args.device)
        for texts in text_columns
    ]
    weights = LossWeights(
        recon=1.0,
        recon_4k=0.125,
        auxk=0.03125,
        ucl=0.1,
        maxsim=0.05,
    )
    objective = CombinedSAELoss(
        model=model,
        weights=weights,
    )
    losses = objective(sentence_features)
    missing = EXPECTED_LOSSES - set(losses)
    if missing:
        raise RuntimeError(f'missing loss components: {sorted(missing)}')

    values = {
        name: float(value.detach().cpu())
        for name, value in losses.items()
    }
    invalid = {
        name: value
        for name, value in values.items()
        if not math.isfinite(value)
    }
    if invalid:
        raise RuntimeError(f'non-finite losses: {invalid}')
    if values['reconstruction_4k'] <= 0.0:
        raise RuntimeError('reconstruction_4k must be positive')

    total = sum(losses.values())
    total.backward()
    gradient_tensors = 0
    gradient_l2_sq = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        if not torch.isfinite(gradient).all():
            raise RuntimeError('non-finite gradient detected')
        gradient_tensors += 1
        gradient_l2_sq += float(gradient.float().pow(2).sum().cpu())
    gradient_l2 = math.sqrt(gradient_l2_sq)
    if gradient_tensors == 0 or gradient_l2 <= 0.0:
        raise RuntimeError('objective produced no non-zero gradients')

    payload = {
        'schema_version': 1,
        'experiment': 'M1513-S0',
        'model_name': args.model_name,
        'device': args.device,
        'losses': values,
        'total_loss': float(total.detach().cpu()),
        'gradient_tensors': gradient_tensors,
        'gradient_l2': gradient_l2,
        'passed': True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
