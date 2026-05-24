#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Print learned BM25+SAE score-fusion weights.',
    )
    parser.add_argument('checkpoint', type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = torch.load(
        args.checkpoint,
        map_location='cpu',
        weights_only=False,
    )
    config = payload.get('config') or {}
    sae_weight = float(config.get('score_fusion_sae_weight', 1.0))
    bm25_weight = float(config.get('score_fusion_bm25_weight', 1.0))
    print(sae_weight, bm25_weight)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
