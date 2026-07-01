#!/usr/bin/env python3
"""M375 leave-dataset-out dense-score posting transcoder.

M372 is the current dense-only neural posting baseline, but it was trained and
evaluated on the same cross-dataset pool. M375 runs one fold per held-out
dataset: train the M372 dense-score transcoder on all other datasets and
evaluate only on the held-out dataset.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_common import ensure_dir, write_json
from research_sae_m367_beir15_coordinate_posting_eval import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
)
from research_sae_m371_neural_posting_transcoder import (
    build_contexts,
    feature_names,
    frontier_rows,
    macro_rows,
    parse_csv,
    parse_float_csv,
    parse_int_csv,
    run_evaluation,
    serializable_args,
)
from research_sae_m372_neural_dense_score_transcoder import (
    collect_regression_examples,
    train_regression_model,
)


M375_OUTPUT_DIR = Path('/tmp/ii42-m375-lodo-dense-score-transcoder')
DEFAULT_ROTATIONS = 'pca_doc'
DEFAULT_ACTIVE_DIMS = '128'
DEFAULT_BUDGETS = '0.10'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Leave-dataset-out validation for M372 dense-score scorer.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=M375_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--heldout-datasets', default='')
    parser.add_argument('--rotations', default=DEFAULT_ROTATIONS)
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--budgets', default=DEFAULT_BUDGETS)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--negatives-per-positive', type=int, default=8)
    parser.add_argument('--min-negatives-per-query', type=int, default=64)
    parser.add_argument('--max-positives-per-query', type=int, default=128)
    parser.add_argument('--max-train-examples', type=int, default=500000)
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=375)
    parser.add_argument('--report-name', default='m375_lodo_dense_score.md')
    parser.add_argument('--json-name', default='m375_lodo_dense_score.json')
    return parser.parse_args()


def run_lodo(
    *,
    contexts: Sequence[Any],
    heldout_datasets: Sequence[str],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    folds = []
    for fold_index, heldout in enumerate(heldout_datasets):
        train_contexts = [context for context in contexts if context.dataset != heldout]
        eval_contexts = [context for context in contexts if context.dataset == heldout]
        if not eval_contexts:
            raise ValueError(f'heldout dataset has no context: {heldout}')
        if not train_contexts:
            raise ValueError(f'heldout dataset leaves no train context: {heldout}')
        fold_args = copy.copy(args)
        fold_args.seed = args.seed + 1009 * fold_index
        print(
            f'[m375] fold {fold_index + 1}/{len(heldout_datasets)} '
            f'heldout={heldout} train_contexts={len(train_contexts)}',
            flush=True,
        )
        started_at = time.perf_counter()
        features, targets, weights = collect_regression_examples(
            contexts=train_contexts,
            args=fold_args,
        )
        model, train_metadata = train_regression_model(
            features=features,
            targets=targets,
            weights=weights,
            args=fold_args,
        )
        fold_rows = run_evaluation(
            contexts=eval_contexts,
            model=model,
            train_metadata=train_metadata,
            budgets=parse_float_csv(args.budgets),
            prefix=args.prefix,
            top_k=args.top_k,
        )
        rows.extend(fold_rows)
        folds.append({
            'heldout_dataset': heldout,
            'seed': int(fold_args.seed),
            'train_context_count': len(train_contexts),
            'eval_context_count': len(eval_contexts),
            'train_examples': int(train_metadata['train_examples']),
            'weighted_positive_rate': float(
                train_metadata['weighted_positive_rate'],
            ),
            'losses': train_metadata['losses'],
            'elapsed_seconds': time.perf_counter() - started_at,
        })
    return rows, folds


def fold_metric_rows(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        if row['source'] == 'dense_exact':
            continue
        output.append({
            'dataset': row['dataset'],
            'source': row['source'],
            'metrics': row['metrics'],
            'dense_metrics': row['dense_rerank_metrics'],
            'dense_overlap@10': row['dense_overlap@10'],
            'dense_overlap@100': row['dense_overlap@100'],
            'mean_touched_ratio': row['fanout']['mean_touched_ratio'],
        })
    return output


def render_report(path: Path, payload: dict[str, Any]) -> None:
    dense = next(row for row in payload['macro'] if row['source'] == 'dense_exact')
    lines = [
        '# II-42 M375 LODO Dense-Score Transcoder Report',
        '',
        'M375 validates the M372 dense-only posting scorer with '
        'leave-dataset-out training.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: {payload['dataset_count']}",
        f"- Heldout folds: {len(payload['folds'])}",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Budgets: `{payload['arguments']['budgets']}`",
        f"- Max train examples per fold: "
        f"{payload['arguments']['max_train_examples']}",
        f"- Epochs: {payload['arguments']['epochs']}",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Macro',
        '',
        '| Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense-rerank NDCG@10 | Dense O@10 | Mean touched ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['macro']:
        metrics = row['metrics']
        dense_metrics = row['dense_rerank_metrics']
        lines.append(
            f"| {row['source']} | {metrics['recall@100']:.4f} | "
            f"{metrics['mrr@20']:.4f} | {metrics['ndcg@10']:.4f} | "
            f"{metrics['map@100']:.4f} | {dense_metrics['ndcg@10']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )
    lines.extend([
        '',
        'Dense baseline:',
        '',
        '| R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        metric_row(dense['metrics']),
        '',
        '## Frontier',
        '',
        '| Touched ratio <= | Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense O@10 | Dense-rerank NDCG@10 | Actual touched |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['frontier']:
        if row.get('source') is None:
            lines.append(f"| {row['threshold']:.2f} | none | | | | | | | |")
            continue
        metrics = row['metrics']
        dense_metrics = row['dense_rerank_metrics']
        lines.append(
            f"| {row['threshold']:.2f} | {row['source']} | "
            f"{metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
            f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{dense_metrics['ndcg@10']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )
    lines.extend([
        '',
        '## Per-Fold Scorer Rows',
        '',
        '| Heldout | Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense-rerank NDCG@10 | Dense O@10 | Touch |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['fold_metric_rows']:
        metrics = row['metrics']
        dense_metrics = row['dense_metrics']
        lines.append(
            f"| {row['dataset']} | {row['source']} | "
            f"{metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
            f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} | "
            f"{dense_metrics['ndcg@10']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )
    lines.extend([
        '',
        '## Fold Training',
        '',
        '| Heldout | Train examples | Positive rate | Final loss | Seconds |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for fold in payload['folds']:
        final_loss = fold['losses'][-1] if fold['losses'] else 0.0
        lines.append(
            f"| {fold['heldout_dataset']} | {fold['train_examples']} | "
            f"{fold['weighted_positive_rate']:.4f} | {final_loss:.4f} | "
            f"{fold['elapsed_seconds']:.2f} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- This is the first strict cross-dataset generalization check for the '
        'M372 dense-only neural posting scorer.',
        '- If LODO stays close to the mixed M372 score, the next step is richer '
        'posting-edge features or set encoders.',
        '- If LODO collapses, the route needs regularization and broader '
        'training diversity before more model complexity.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f"| {metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
        f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} |"
    )


def main() -> None:
    args = parse_args()
    started_at = time.perf_counter()
    datasets = parse_csv(args.datasets)
    heldout_datasets = parse_csv(args.heldout_datasets) or datasets
    contexts = build_contexts(
        data_root=args.data_root,
        datasets=datasets,
        rotations=parse_csv(args.rotations),
        active_dims_values=parse_int_csv(args.active_dims),
        top_k=args.top_k,
    )
    rows, folds = run_lodo(
        contexts=contexts,
        heldout_datasets=heldout_datasets,
        args=args,
    )
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m375.lodo_dense_score_transcoder.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'dataset_count': len(datasets),
        'heldout_dataset_count': len(heldout_datasets),
        'feature_names': feature_names(),
        'folds': folds,
        'macro': macro,
        'frontier': frontier_rows(macro),
        'fold_metric_rows': fold_metric_rows(rows),
        'rows': rows,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m375] wrote {json_path}', flush=True)
    print(f'[m375] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
