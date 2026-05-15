#!/usr/bin/env python3

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path
from typing import Any

import torch

from research_sae_text_atom_train import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    TextAtomEncoder,
    compute_means,
    evaluate_dataset,
)
from research_sae_common import ensure_dir, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate a saved text-to-sparse-atoms checkpoint.',
    )
    parser.add_argument(
        '--checkpoint',
        type=Path,
        required=True,
        help='Path to text_atom_student.pt.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Directory for eval-only matrix output.',
    )
    parser.add_argument('--teacher-run', default='sae_8192_64')
    parser.add_argument(
        '--active-dims',
        nargs='+',
        type=int,
        default=None,
        help='Shorthand for equal doc and query active atom budgets.',
    )
    parser.add_argument(
        '--doc-active-dims',
        nargs='+',
        type=int,
        default=None,
        help='Doc-side active atom budgets for asymmetric sweeps.',
    )
    parser.add_argument(
        '--query-active-dims',
        nargs='+',
        type=int,
        default=None,
        help='Query-side active atom budgets for asymmetric sweeps.',
    )
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--student-sae-weight', type=float, default=0.75)
    parser.add_argument(
        '--student-sae-weight-grid',
        nargs='+',
        type=float,
        default=[0.25, 0.5, 0.75, 1.0, 1.5],
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()
    if args.active_dims is None and (
        args.doc_active_dims is None or args.query_active_dims is None
    ):
        parser.error(
            'provide either --active-dims or both --doc-active-dims and '
            '--query-active-dims',
        )
    return args


def load_checkpoint(
    checkpoint_path: Path,
    *,
    device: torch.device,
) -> tuple[TextAtomEncoder, dict[str, int], dict[str, Any]]:
    payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    config = dict(payload['config'])
    model = TextAtomEncoder(
        vocab_size=int(config['vocab_size']),
        hidden_dim=int(config['hidden_dim']),
        latent_dims=int(config['latent_dims']),
        value_scale=float(config['value_scale']),
        encoder_mode=str(config['encoder_mode']),
        transformer_layers=int(config.get('transformer_layers', 1)),
        transformer_heads=int(config.get('transformer_heads', 4)),
        dropout=float(config.get('dropout', 0.1)),
        max_tokens=int(config['max_tokens']),
    ).to(device)
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, payload['vocab'], config


def make_eval_args(
    *,
    args: argparse.Namespace,
    checkpoint_config: dict[str, Any],
    doc_active_dims: int,
    query_active_dims: int,
) -> argparse.Namespace:
    return argparse.Namespace(
        data_root=args.data_root,
        teacher_run=args.teacher_run,
        latent_dims=int(checkpoint_config['latent_dims']),
        student_active_dims=max(doc_active_dims, query_active_dims),
        student_doc_active_dims=doc_active_dims,
        student_query_active_dims=query_active_dims,
        max_tokens=int(checkpoint_config['max_tokens']),
        feature_mode=str(checkpoint_config['feature_mode']),
        batch_size=args.batch_size,
        score_mode=args.score_mode,
        bm25_mode=args.bm25_mode,
        bm25_weight=args.bm25_weight,
        sae_weight=args.sae_weight,
        student_sae_weight=args.student_sae_weight,
        student_sae_weight_grid=args.student_sae_weight_grid,
        top_k=args.top_k,
        device=args.device,
    )


def best_student_sources(
    means: dict[str, dict[str, float]],
) -> dict[str, tuple[str, float]]:
    student_sources = [
        source
        for source in means
        if source.startswith('bm25_student_atoms')
    ]
    return {
        metric: max(
            ((source, means[source][metric]) for source in student_sources),
            key=lambda item: item[1],
        )
        for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
    }


def render_markdown(
    *,
    payload: dict[str, Any],
    output_path: Path,
) -> None:
    lines = [
        '# Eval-Only Text Atom Checkpoint Matrix',
        '',
        f"- `checkpoint`: `{payload['checkpoint']}`",
        f"- `teacher_run`: `{payload['config']['teacher_run']}`",
        f"- `datasets`: `{', '.join(payload['datasets'])}`",
        '',
        '## Active-Dim Sweep',
        '',
        '| Doc active | Query active | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    for _key, result in payload['runs'].items():
        for source, row in result['means'].items():
            lines.append(
                f'| {result["doc_active_dims"]} | '
                f'{result["query_active_dims"]} | `{source}` | '
                f'{row["recall@100"]:.4f} | {row["mrr@20"]:.4f} | '
                f'{row["ndcg@10"]:.4f} | {row["map@100"]:.4f} |'
            )

    lines.extend(
        [
            '',
            '## Best Student Rows',
            '',
            '| Doc active | Query active | Metric | Source | Value |',
            '| ---: | ---: | --- | --- | ---: |',
        ]
    )
    for _key, result in payload['runs'].items():
        for metric, (source, value) in result['best_student'].items():
            lines.append(
                f'| {result["doc_active_dims"]} | '
                f'{result["query_active_dims"]} | `{metric}` | '
                f'`{source}` | {value:.4f} |'
            )

    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_active_dim_eval(
    *,
    args: argparse.Namespace,
    model: TextAtomEncoder,
    vocab: dict[str, int],
    checkpoint_config: dict[str, Any],
    doc_active_dims: int,
    query_active_dims: int,
) -> dict[str, Any]:
    active_dir = (
        args.output_dir
        / f'doc-{doc_active_dims}-query-{query_active_dims}'
    )
    ensure_dir(active_dir)
    eval_args = make_eval_args(
        args=args,
        checkpoint_config=checkpoint_config,
        doc_active_dims=doc_active_dims,
        query_active_dims=query_active_dims,
    )
    results = {
        dataset: evaluate_dataset(
            dataset=dataset,
            model=model,
            vocab=vocab,
            args=eval_args,
            output_dir=active_dir,
        )
        for dataset in args.datasets
    }
    sources = next(iter(results.values()))['ranking_sources']
    means = compute_means(results, sources)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'checkpoint': str(args.checkpoint),
        'doc_active_dims': doc_active_dims,
        'query_active_dims': query_active_dims,
        'datasets': args.datasets,
        'sources': sources,
        'config': {
            'teacher_run': args.teacher_run,
            'student_active_dims': max(doc_active_dims, query_active_dims),
            'student_doc_active_dims': doc_active_dims,
            'student_query_active_dims': query_active_dims,
            'sae_weight': args.sae_weight,
            'student_sae_weight': args.student_sae_weight,
            'student_sae_weight_grid': args.student_sae_weight_grid,
            'checkpoint_config': checkpoint_config,
        },
        'results': results,
        'means': means,
        'best_student': best_student_sources(means),
    }
    write_json(active_dir / 'text_atom_training_matrix.json', payload)
    render_markdown(
        payload={
            'checkpoint': str(args.checkpoint),
            'config': {'teacher_run': args.teacher_run},
            'datasets': args.datasets,
            'runs': {
                f'doc-{doc_active_dims}-query-{query_active_dims}': payload,
            },
        },
        output_path=active_dir / 'summary.md',
    )
    return payload


def budget_pairs(args: argparse.Namespace) -> list[tuple[int, int]]:
    if args.active_dims is not None:
        return [(value, value) for value in args.active_dims]
    return list(itertools.product(args.doc_active_dims, args.query_active_dims))


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    device = torch.device(args.device)
    model, vocab, checkpoint_config = load_checkpoint(
        args.checkpoint,
        device=device,
    )
    runs = {
        f'doc-{doc_active_dims}-query-{query_active_dims}': run_active_dim_eval(
            args=args,
            model=model,
            vocab=vocab,
            checkpoint_config=checkpoint_config,
            doc_active_dims=doc_active_dims,
            query_active_dims=query_active_dims,
        )
        for doc_active_dims, query_active_dims in budget_pairs(args)
    }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'checkpoint': str(args.checkpoint),
        'datasets': args.datasets,
        'config': {
            'teacher_run': args.teacher_run,
            'active_dims': args.active_dims,
            'doc_active_dims': args.doc_active_dims,
            'query_active_dims': args.query_active_dims,
            'checkpoint_config': checkpoint_config,
        },
        'runs': runs,
    }
    write_json(args.output_dir / 'checkpoint_eval_matrix.json', payload)
    render_markdown(payload=payload, output_path=args.output_dir / 'summary.md')
    print(f'wrote checkpoint eval matrix -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
