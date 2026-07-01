#!/usr/bin/env python3
"""M376 target-domain dense-teacher adaptation.

M375 showed that M372 generalizes on most datasets, but fails badly on
trec-covid in leave-dataset-out mode while candidate dense-rerank remains
strong. M376 tests whether disjoint target-domain dense teacher queries are
enough to calibrate the scorer. Qrels remain evaluation-only.
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import replace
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


M376_OUTPUT_DIR = Path('/tmp/ii42-m376-target-domain-dense-adapt')
DEFAULT_ROTATIONS = 'pca_doc'
DEFAULT_ACTIVE_DIMS = '128'
DEFAULT_BUDGETS = '0.10'
DEFAULT_TARGET_FRACTIONS = '0.00,0.25,0.50,1.00'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Target-domain dense-teacher adaptation for M372 scorer.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=M376_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--target-dataset', default='trec-covid')
    parser.add_argument('--target-train-fractions', default=DEFAULT_TARGET_FRACTIONS)
    parser.add_argument('--target-eval-fraction', type=float, default=0.5)
    parser.add_argument('--rotations', default=DEFAULT_ROTATIONS)
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--budgets', default=DEFAULT_BUDGETS)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--source-train-query-fraction', type=float, default=0.5)
    parser.add_argument('--negatives-per-positive', type=int, default=8)
    parser.add_argument('--min-negatives-per-query', type=int, default=64)
    parser.add_argument('--max-positives-per-query', type=int, default=128)
    parser.add_argument('--source-max-train-examples', type=int, default=500000)
    parser.add_argument('--target-max-train-examples', type=int, default=100000)
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=376)
    parser.add_argument('--split-seed', type=int, default=1376)
    parser.add_argument('--report-name', default='m376_target_domain_adapt.md')
    parser.add_argument('--json-name', default='m376_target_domain_adapt.json')
    return parser.parse_args()


def split_target_queries(
    context: Any,
    *,
    eval_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if not 0.0 < eval_fraction < 1.0:
        raise ValueError('--target-eval-fraction must be between 0 and 1')
    rng = np.random.default_rng(seed)
    indices = np.arange(len(context.query_ids))
    rng.shuffle(indices)
    eval_count = max(1, int(round(len(indices) * eval_fraction)))
    eval_indices = sorted(indices[:eval_count].tolist())
    train_pool_indices = sorted(indices[eval_count:].tolist())
    if not train_pool_indices:
        raise ValueError('target train pool is empty')
    return train_pool_indices, eval_indices


def subset_context(
    context: Any,
    query_indices: Sequence[int],
) -> Any:
    query_indices_array = np.asarray(query_indices, dtype=np.int64)
    query_ids = [context.query_ids[index] for index in query_indices]
    query_id_set = set(query_ids)
    dense_rankings = {
        query_id: context.dense_rankings[query_id]
        for query_id in query_ids
    }
    qrels = {
        query_id: context.qrels[query_id]
        for query_id in query_ids
        if query_id in context.qrels
    }
    return replace(
        context,
        query_ids=query_ids,
        query_matrix=context.query_matrix[query_indices_array],
        query_sparse=context.query_sparse[query_indices_array],
        qrels=qrels,
        dense_rankings=dense_rankings,
        dense_top100=[
            context.dense_top100[index]
            for index in query_indices
        ],
        dense_rank_by_query=[
            context.dense_rank_by_query[index]
            for index in query_indices
        ],
    )


def target_train_indices(
    pool_indices: Sequence[int],
    fraction: float,
) -> list[int]:
    if fraction <= 0.0:
        return []
    if fraction > 1.0:
        raise ValueError('target train fraction must be <= 1')
    count = max(1, int(round(len(pool_indices) * fraction)))
    count = min(count, len(pool_indices))
    return sorted(pool_indices[:count])


def collect_source_examples(
    *,
    source_contexts: Sequence[Any],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_args = copy.copy(args)
    source_args.train_query_fraction = args.source_train_query_fraction
    source_args.max_train_examples = args.source_max_train_examples
    return collect_regression_examples(contexts=source_contexts, args=source_args)


def collect_target_examples(
    *,
    target_context: Any,
    args: argparse.Namespace,
    fraction_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_args = copy.copy(args)
    target_args.train_query_fraction = 1.0
    target_args.max_train_examples = args.target_max_train_examples
    target_args.seed = args.seed + 1009 * (fraction_index + 1)
    return collect_regression_examples(contexts=[target_context], args=target_args)


def run_adaptation(
    *,
    source_contexts: Sequence[Any],
    target_context: Any,
    train_pool_indices: Sequence[int],
    eval_indices: Sequence[int],
    fractions: Sequence[float],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    print('[m376] collecting source examples', flush=True)
    source_features, source_targets, source_weights = collect_source_examples(
        source_contexts=source_contexts,
        args=args,
    )
    eval_context = subset_context(target_context, eval_indices)
    rows = []
    runs = []
    dense_added = False
    for index, fraction in enumerate(fractions):
        started_at = time.perf_counter()
        selected_indices = target_train_indices(train_pool_indices, fraction)
        print(
            f'[m376] target_fraction={fraction:.2f} '
            f'target_train_queries={len(selected_indices)}',
            flush=True,
        )
        features = source_features
        targets = source_targets
        weights = source_weights
        if selected_indices:
            train_context = subset_context(target_context, selected_indices)
            target_features, target_targets, target_weights = collect_target_examples(
                target_context=train_context,
                args=args,
                fraction_index=index,
            )
            features = np.concatenate([source_features, target_features], axis=0)
            targets = np.concatenate([source_targets, target_targets], axis=0)
            weights = np.concatenate([source_weights, target_weights], axis=0)
        train_args = copy.copy(args)
        train_args.seed = args.seed + 7919 * index
        model, train_metadata = train_regression_model(
            features=features,
            targets=targets,
            weights=weights,
            args=train_args,
        )
        eval_rows = run_evaluation(
            contexts=[eval_context],
            model=model,
            train_metadata=train_metadata,
            budgets=parse_float_csv(args.budgets),
            prefix=args.prefix,
            top_k=args.top_k,
        )
        for row in eval_rows:
            if row['source'] == 'dense_exact':
                if dense_added:
                    continue
                dense_added = True
                rows.append(row)
                continue
            updated = dict(row)
            updated['source'] = f'target{fraction:.2f}_{row["source"]}'
            updated['target_train_fraction'] = float(fraction)
            updated['target_train_query_count'] = len(selected_indices)
            rows.append(updated)
        runs.append({
            'target_train_fraction': float(fraction),
            'target_train_query_count': len(selected_indices),
            'target_eval_query_count': len(eval_indices),
            'source_train_examples': int(len(source_targets)),
            'total_train_examples': int(train_metadata['train_examples']),
            'weighted_positive_rate': float(
                train_metadata['weighted_positive_rate'],
            ),
            'losses': train_metadata['losses'],
            'elapsed_seconds': time.perf_counter() - started_at,
        })
    return rows, runs


def render_report(path: Path, payload: dict[str, Any]) -> None:
    dense = next(row for row in payload['macro'] if row['source'] == 'dense_exact')
    lines = [
        '# II-42 M376 Target-Domain Dense Adapt Report',
        '',
        'M376 tests target-domain dense-teacher adaptation with target train '
        'queries disjoint from target eval queries.',
        '',
        '## Setup',
        '',
        f"- Target dataset: `{payload['target_dataset']}`",
        f"- Target train pool queries: {payload['target_train_pool_query_count']}",
        f"- Target eval queries: {payload['target_eval_query_count']}",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Budgets: `{payload['arguments']['budgets']}`",
        f"- Source max train examples: "
        f"{payload['arguments']['source_max_train_examples']}",
        f"- Target max train examples: "
        f"{payload['arguments']['target_max_train_examples']}",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Macro',
        '',
        '| Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense-rerank NDCG@10 | Dense O@10 | Touch |',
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
        'Dense baseline on the eval split:',
        '',
        '| R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        metric_row(dense['metrics']),
        '',
        '## Training Runs',
        '',
        '| Target fraction | Target train queries | Total examples | '
        'Final loss | Seconds |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ])
    for run in payload['runs']:
        final_loss = run['losses'][-1] if run['losses'] else 0.0
        lines.append(
            f"| {run['target_train_fraction']:.2f} | "
            f"{run['target_train_query_count']} | "
            f"{run['total_train_examples']} | {final_loss:.4f} | "
            f"{run['elapsed_seconds']:.2f} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- `target0.00` is source-only zero-shot on the target eval split.',
        '- Higher target fractions use only dense teacher labels from target '
        'train queries, never qrels.',
        '- If target adaptation closes the gap, the practical route is '
        'per-corpus dense distillation rather than pure zero-shot transfer.',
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
    contexts = build_contexts(
        data_root=args.data_root,
        datasets=datasets,
        rotations=parse_csv(args.rotations),
        active_dims_values=parse_int_csv(args.active_dims),
        top_k=args.top_k,
    )
    target_contexts = [
        context for context in contexts
        if context.dataset == args.target_dataset
    ]
    if len(target_contexts) != 1:
        raise ValueError(f'expected exactly one target context: {args.target_dataset}')
    target_context = target_contexts[0]
    source_contexts = [
        context for context in contexts
        if context.dataset != args.target_dataset
    ]
    train_pool_indices, eval_indices = split_target_queries(
        target_context,
        eval_fraction=args.target_eval_fraction,
        seed=args.split_seed,
    )
    rows, runs = run_adaptation(
        source_contexts=source_contexts,
        target_context=target_context,
        train_pool_indices=train_pool_indices,
        eval_indices=eval_indices,
        fractions=parse_float_csv(args.target_train_fractions),
        args=args,
    )
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m376.target_domain_dense_adapt.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'target_dataset': args.target_dataset,
        'target_train_pool_query_count': len(train_pool_indices),
        'target_eval_query_count': len(eval_indices),
        'feature_names': feature_names(),
        'runs': runs,
        'macro': macro,
        'frontier': frontier_rows(macro),
        'rows': rows,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m376] wrote {json_path}', flush=True)
    print(f'[m376] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
