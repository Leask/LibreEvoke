#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from research_sae_common import (
    compute_idf,
    encode_latents,
    latent_density_report,
    load_embedding_records,
    load_sae_model,
    write_json,
    write_latent_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Encode dense embeddings into sparse SAE latents.',
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stats-output', type=Path)
    parser.add_argument('--density-output', type=Path)
    parser.add_argument('--normalize', choices=('l2', 'none'), default='l2')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', default='cpu')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.input)
    model = load_sae_model(args.model_dir, device=args.device)
    latents = encode_latents(
        records,
        model,
        batch_size=args.batch_size,
        normalize=args.normalize,
        device=args.device,
    )
    write_latent_records(args.output, latents)
    if args.stats_output:
        idf = compute_idf(latents)
        write_json(
            args.stats_output,
            {
                'dimensions': {
                    str(dim): {'idf': value}
                    for dim, value in sorted(idf.items())
                }
            },
        )
    if args.density_output:
        write_json(args.density_output, latent_density_report(latents))
    print(f'encoded {len(latents)} records -> {args.output}')


if __name__ == '__main__':
    main()
