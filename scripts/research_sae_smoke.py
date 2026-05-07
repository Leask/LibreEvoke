#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from research_sae_common import (
    TrainConfig,
    dense_rankings,
    encode_latents,
    evaluate_rankings,
    generate_synthetic_records,
    latent_density_report,
    load_embedding_records,
    load_latent_records,
    load_sae_model,
    qrels_from_queries,
    sparse_rankings,
    train_topk_sae,
    records_to_matrix,
    write_json,
    write_latent_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run an end-to-end SAE latent sparse smoke test.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('research/sae/smoke/current'),
    )
    parser.add_argument('--documents', type=int, default=240)
    parser.add_argument('--queries', type=int, default=24)
    parser.add_argument('--embedding-dim', type=int, default=64)
    parser.add_argument('--clusters', type=int, default=8)
    parser.add_argument('--latent-dims', type=int, default=256)
    parser.add_argument('--active-dims', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--seed', type=int, default=13)
    return parser.parse_args()


def encode_file(
    *,
    input_path: Path,
    model_dir: Path,
    output_path: Path,
    density_path: Path,
) -> None:
    records = load_embedding_records(input_path)
    model = load_sae_model(model_dir)
    latents = encode_latents(
        records,
        model,
        batch_size=256,
        normalize='l2',
    )
    write_latent_records(output_path, latents)
    write_json(density_path, latent_density_report(latents))
    print(f'encoded {len(latents)} records -> {output_path}')


def main() -> None:
    args = parse_args()
    data_dir = args.output_dir / 'data'
    model_dir = args.output_dir / 'model'
    run_dir = args.output_dir / 'run'
    generate_synthetic_records(
        output_dir=data_dir,
        documents=args.documents,
        queries=args.queries,
        embedding_dim=args.embedding_dim,
        clusters=args.clusters,
        seed=args.seed,
    )

    documents = load_embedding_records(data_dir / 'documents.jsonl')
    queries = load_embedding_records(data_dir / 'queries.jsonl')
    matrix = records_to_matrix(documents)
    config = TrainConfig(
        input_dim=int(matrix.shape[1]),
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
        normalize='l2',
        epochs=args.epochs,
        batch_size=64,
        learning_rate=1.0e-3,
        seed=args.seed,
    )
    train_topk_sae(matrix, config, output_dir=model_dir)

    run_dir.mkdir(parents=True, exist_ok=True)
    encode_file(
        input_path=data_dir / 'documents.jsonl',
        model_dir=model_dir,
        output_path=run_dir / 'doc_latents.jsonl',
        density_path=run_dir / 'doc_density.json',
    )
    encode_file(
        input_path=data_dir / 'queries.jsonl',
        model_dir=model_dir,
        output_path=run_dir / 'query_latents.jsonl',
        density_path=run_dir / 'query_density.json',
    )

    doc_latents = load_latent_records(run_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(run_dir / 'query_latents.jsonl')
    qrels = qrels_from_queries(queries)
    sparse = sparse_rankings(
        doc_latents,
        query_latents,
        top_k=100,
        score_mode='idf_dot',
    )
    dense = dense_rankings(documents, queries, top_k=100)
    sparse_metrics = evaluate_rankings(sparse, qrels, ks=(20, 100))
    dense_metrics = evaluate_rankings(dense, qrels, ks=(20, 100))
    print('sparse_latent:', sparse_metrics)
    print('dense:', dense_metrics)
    if sparse_metrics.get('recall_at_20', 0.0) <= 0.0:
        raise SystemExit('SAE sparse smoke failed: recall_at_20 is zero.')
    print(f'smoke output: {args.output_dir}')


if __name__ == '__main__':
    main()
