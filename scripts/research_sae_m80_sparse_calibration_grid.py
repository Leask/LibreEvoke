#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from research_sae_common import ensure_dir, write_json
from research_sae_m80_sparse_preservation import (
    DEFAULT_CORPUS_DIR,
    SparsePreservationSAE,
    cap_sequence,
    choose_device,
    encode_rows,
    evaluate,
    load_candidate_rows,
    load_dense_student,
    load_text_rows,
    required_document_ids,
    required_query_ids,
)


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / 'results/sae/m80/sparse-calibration-grid'
)


DEFAULT_CONFIGS = [
    'baseline:0,0,0,0',
    'rawp0005:0.0005,0,0,0',
    'rawp001:0.001,0,0,0',
    'rawp003:0.003,0,0,0',
    'rawm0005:-0.0005,0,0,0',
    'overp005:0,0.05,0,0',
    'overp010:0,0.10,0,0',
    'overm005:0,-0.05,0,0',
    'docnormp001:0,0,0.001,0',
    'docnormm001:0,0,-0.001,0',
    'docmassp005:0,0,0,0.005',
    'docmassm005:0,0,0,-0.005',
    'rawp0005_overp005:0.0005,0.05,0,0',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate M80-A2 sparse scoring calibration grid.',
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--dense-checkpoint', type=Path, required=True)
    parser.add_argument('--sparse-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=256)
    parser.add_argument('--candidate-batch-rows', type=int, default=16)
    parser.add_argument('--max-text-records', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--eval-topk-mode', default='hard')
    parser.add_argument('--topk-impl', default='sigmoid')
    parser.add_argument('--topk-iters', type=int, default=64)
    parser.add_argument('--topk-tau-end', type=float, default=0.25)
    parser.add_argument('--sparse-value-transform', default='identity')
    parser.add_argument(
        '--score-normalize-sparse',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        '--config',
        action='append',
        default=[],
        help=(
            'One calibration config as name:raw,overlap,doc_norm,doc_mass. '
            'May be repeated. Defaults to the M80-A2.3 grid.'
        ),
    )
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def parse_config(raw: str) -> dict[str, float | str]:
    name, _, values = raw.partition(':')
    if not name or not values:
        raise ValueError(f'invalid config: {raw}')
    parts = [float(part.strip()) for part in values.split(',')]
    if len(parts) != 4:
        raise ValueError(f'config needs four weights: {raw}')
    return {
        'name': name,
        'raw_dot_weight': parts[0],
        'overlap_weight': parts[1],
        'doc_norm_weight': parts[2],
        'doc_mass_weight': parts[3],
    }


def selection_score(metrics: dict[str, Any]) -> float:
    tax = metrics['sparse_tax']
    recall_tax = float(tax.get('recall_at_10', 0.0))
    mrr_tax = float(tax.get('mrr', 0.0))
    ndcg_tax = float(tax.get('ndcg_at_10', 0.0))
    recall_floor_penalty = 2.0 * max(0.0, -0.01 - recall_tax)
    return (
        2.0 * ndcg_tax
        + 1.5 * mrr_tax
        + recall_tax
        - recall_floor_penalty
    )


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M80-A2.3 Sparse Calibration Grid',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `dense_checkpoint`: `{payload['dense_checkpoint']}`",
        f"- `sparse_checkpoint`: `{payload['sparse_checkpoint']}`",
        f"- `latent_dims`: `{payload['arguments']['latent_dims']}`",
        f"- `active_dims`: `{payload['arguments']['active_dims']}`",
        f"- `eval_rows`: `{payload['eval_rows']}`",
        '',
        '| Config | Raw | Overlap | Doc norm | Doc mass | Recall@10 tax | '
        'MRR tax | NDCG@10 tax | Balanced score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in sorted(
        payload['results'],
        key=lambda item: item['balanced_score'],
        reverse=True,
    ):
        weights = row['weights']
        tax = row['metrics']['sparse_tax']
        lines.append(
            f"| `{row['name']}` | {weights['raw_dot_weight']:.4g} | "
            f"{weights['overlap_weight']:.4g} | "
            f"{weights['doc_norm_weight']:.4g} | "
            f"{weights['doc_mass_weight']:.4g} | "
            f"{tax.get('recall_at_10', 0.0):+.4f} | "
            f"{tax.get('mrr', 0.0):+.4f} | "
            f"{tax.get('ndcg_at_10', 0.0):+.4f} | "
            f"{row['balanced_score']:+.4f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def exact_text_subset(
    rows: dict[str, Any],
    required_ids: set[str],
) -> dict[str, Any]:
    return {
        row_id: rows[row_id]
        for row_id in sorted(required_ids)
        if row_id in rows
    }


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    device = choose_device(args.device)
    configs = [parse_config(value) for value in (args.config or DEFAULT_CONFIGS)]

    documents = load_text_rows(args.corpus_dir / 'documents.jsonl')
    queries = load_text_rows(args.corpus_dir / 'queries.jsonl')
    examples = load_candidate_rows(args.corpus_dir / 'candidate_rows.jsonl')
    eval_rows = [row for row in examples if row.split != 'train']
    eval_rows = eval_rows or examples
    eval_rows = cap_sequence(eval_rows, limit=args.max_eval_rows)
    documents_to_encode = exact_text_subset(
        documents,
        required_document_ids(eval_rows),
    )
    queries_to_encode = exact_text_subset(
        queries,
        required_query_ids(eval_rows),
    )
    if args.max_text_records > 0:
        documents_to_encode = dict(
            list(documents_to_encode.items())[: args.max_text_records],
        )
        queries_to_encode = dict(
            list(queries_to_encode.items())[: args.max_text_records],
        )

    dense_model, dense_args = load_dense_student(args.dense_checkpoint, device=device)
    doc_vectors = encode_rows(
        dense_model,
        documents_to_encode,
        prefix=str(dense_args.document_prefix),
        batch_size=int(dense_args.encode_batch_size),
    )
    query_vectors = encode_rows(
        dense_model,
        queries_to_encode,
        prefix=str(dense_args.query_prefix),
        batch_size=int(dense_args.encode_batch_size),
    )

    first_vector = next(iter(doc_vectors.values()))
    model = SparsePreservationSAE(
        input_dim=first_vector.shape[-1],
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
    ).to(device)
    sparse_payload = torch.load(
        args.sparse_checkpoint,
        map_location=torch.device(device),
        weights_only=False,
    )
    model.load_state_dict(sparse_payload['state_dict'])

    results = []
    started = time.perf_counter()
    for config in configs:
        eval_args = argparse.Namespace(
            candidate_batch_rows=args.candidate_batch_rows,
            score_normalize_sparse=args.score_normalize_sparse,
            eval_topk_mode=args.eval_topk_mode,
            topk_tau_end=args.topk_tau_end,
            topk_impl=args.topk_impl,
            topk_iters=args.topk_iters,
            sparse_value_transform=args.sparse_value_transform,
            score_raw_dot_weight=float(config['raw_dot_weight']),
            score_overlap_weight=float(config['overlap_weight']),
            score_doc_norm_weight=float(config['doc_norm_weight']),
            score_doc_mass_weight=float(config['doc_mass_weight']),
        )
        metrics = evaluate(
            model,
            eval_rows,
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
            args=eval_args,
            device=device,
        )
        row = {
            'name': config['name'],
            'weights': {
                key: config[key]
                for key in [
                    'raw_dot_weight',
                    'overlap_weight',
                    'doc_norm_weight',
                    'doc_mass_weight',
                ]
            },
            'balanced_score': selection_score(metrics),
            'metrics': metrics,
        }
        results.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'dense_checkpoint': str(args.dense_checkpoint),
        'sparse_checkpoint': str(args.sparse_checkpoint),
        'corpus_dir': str(args.corpus_dir),
        'eval_rows': len(eval_rows),
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'results': results,
    }
    write_json(args.output_dir / 'metrics.json', payload)
    render_report(args.output_dir / 'summary.md', payload)
    print(f'wrote sparse calibration grid -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
