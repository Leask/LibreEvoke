#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from research_sae_common import (
    TrainConfig,
    load_embedding_records,
    records_to_matrix,
    train_topk_sae,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a TopK SAE over dense embeddings.',
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--latent-dims', type=int, default=1024)
    parser.add_argument('--active-dims', type=int, default=32)
    parser.add_argument('--normalize', choices=('l2', 'none'), default='l2')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--seed', type=int, default=13)
    parser.add_argument('--device', default='cpu')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.input)
    matrix = records_to_matrix(records)
    config = TrainConfig(
        input_dim=int(matrix.shape[1]),
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
        normalize=args.normalize,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    metrics = train_topk_sae(
        matrix,
        config,
        output_dir=args.output_dir,
        device=args.device,
    )
    print(
        'trained SAE: '
        f"final_loss={metrics['final_loss']} "
        f"elapsed_seconds={metrics['elapsed_seconds']:.2f}"
    )


if __name__ == '__main__':
    main()
