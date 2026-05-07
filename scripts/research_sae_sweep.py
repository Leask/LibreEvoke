#!/usr/bin/env python3

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

from research_sae_common import (
    TrainConfig,
    bm25_rankings,
    dense_rankings,
    encode_latents,
    evaluate_rankings,
    latent_density_report,
    load_embedding_records,
    load_sae_model,
    qrels_from_queries,
    ranking_overlap,
    render_summary_markdown,
    sparse_rankings,
    train_topk_sae,
    records_to_matrix,
    write_json,
    write_latent_records,
)


def parse_int_list(value: str) -> list[int]:
    return [int(part) for part in value.split(',') if part.strip()]


def parse_str_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(',') if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run SAE latent sparse parameter sweeps.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--latent-dims', default='256,512')
    parser.add_argument('--active-dims', default='16,32')
    parser.add_argument(
        '--score-modes',
        default='idf_dot,normalized_idf_dot',
    )
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--seed', type=int, default=13)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--device', default='cpu')
    return parser.parse_args()


def metric_subset(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in metrics.items()
        if key.startswith('recall_at_') or key.startswith('mrr_at_')
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    matrix = records_to_matrix(documents)
    qrels = qrels_from_queries(queries)
    dense = dense_rankings(documents, queries, top_k=args.top_k)
    bm25 = bm25_rankings(documents, queries, top_k=args.top_k)
    dense_metrics = evaluate_rankings(
        dense,
        qrels,
        ks=(20, 100, min(args.top_k, 1000)),
    )
    bm25_metrics = evaluate_rankings(
        bm25,
        qrels,
        ks=(20, 100, min(args.top_k, 1000)),
    )

    rows: list[dict[str, Any]] = []
    latent_dims_values = parse_int_list(args.latent_dims)
    active_dims_values = parse_int_list(args.active_dims)
    score_modes = parse_str_list(args.score_modes)

    for latent_dims, active_dims in itertools.product(
        latent_dims_values,
        active_dims_values,
    ):
        if active_dims > latent_dims:
            continue
        run_id = f'latent{latent_dims}_active{active_dims}'
        run_dir = args.output_dir / run_id
        model_dir = run_dir / 'model'
        config = TrainConfig(
            input_dim=int(matrix.shape[1]),
            latent_dims=latent_dims,
            active_dims=active_dims,
            normalize='l2',
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
        train_topk_sae(
            matrix,
            config,
            output_dir=model_dir,
            device=args.device,
        )
        model = load_sae_model(model_dir, device=args.device)
        doc_latents = encode_latents(
            documents,
            model,
            batch_size=args.batch_size,
            normalize='l2',
            device=args.device,
        )
        query_latents = encode_latents(
            queries,
            model,
            batch_size=args.batch_size,
            normalize='l2',
            device=args.device,
        )
        write_latent_records(run_dir / 'doc_latents.jsonl', doc_latents)
        write_latent_records(run_dir / 'query_latents.jsonl', query_latents)
        density = {
            'documents': latent_density_report(doc_latents),
            'queries': latent_density_report(query_latents),
        }
        write_json(run_dir / 'density.json', density)

        for score_mode in score_modes:
            sparse = sparse_rankings(
                doc_latents,
                query_latents,
                top_k=args.top_k,
                score_mode=score_mode,
            )
            sparse_metrics = evaluate_rankings(
                sparse,
                qrels,
                ks=(20, 100, min(args.top_k, 1000)),
            )
            result = {
                'run_id': run_id,
                'latent_dims': latent_dims,
                'active_dims': active_dims,
                'score_mode': score_mode,
                'sparse': sparse_metrics,
                'dense': dense_metrics,
                'bm25': bm25_metrics,
                'density': density,
                'overlap': {
                    'sparse_dense_at_20': ranking_overlap(
                        sparse,
                        dense,
                        k=20,
                    ),
                    'sparse_bm25_at_20': ranking_overlap(
                        sparse,
                        bm25,
                        k=20,
                    ),
                },
            }
            rows.append(result)
            write_json(
                run_dir / f'metrics_{score_mode}.json',
                result,
            )

    summary = {
        'dataset': {
            'documents': len(documents),
            'queries': len(queries),
            'embedding_dim': int(matrix.shape[1]),
        },
        'baselines': {
            'dense': dense_metrics,
            'bm25': bm25_metrics,
        },
        'runs': rows,
    }
    write_json(args.output_dir / 'sweep_results.json', summary)
    compact = {
        'baselines': {
            'dense': metric_subset(dense_metrics),
            'bm25': metric_subset(bm25_metrics),
        },
        'runs': {
            (
                f"{row['run_id']}:{row['score_mode']}"
            ): {
                'sparse': metric_subset(row['sparse']),
                'overlap': row['overlap'],
                'doc_density': row['density']['documents'],
            }
            for row in rows
        },
    }
    render_summary_markdown(
        title='SAE Latent Sparse Sweep Report',
        metrics=compact,
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote SAE sweep -> {args.output_dir}')


if __name__ == '__main__':
    main()
