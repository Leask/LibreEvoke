#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import ensure_dir, write_json
from research_sae_m80_sparse_preservation import (
    SparsePreservationSAE,
    build_candidate_tensors,
    dense_scores,
    load_dense_cache_split,
    required_document_ids,
    required_query_ids,
    sparse_scores,
)
from research_sae_m80_trainable_dense_student import (
    CandidateExample,
    batches,
    choose_device,
    load_candidate_rows,
    ranking_metrics,
)


DEFAULT_CORPUS_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m81'
    / 'large-stage-a-v0'
)
DEFAULT_OUTPUT_DIR = Path('results/sae/m82/taxonomy')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Break down M81 sparse tax by dataset and miss type.',
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--sparse-checkpoint', type=Path, required=True)
    parser.add_argument('--dense-cache-dir', type=Path, action='append', default=[])
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--candidate-batch-rows', type=int, default=16)
    parser.add_argument(
        '--split',
        choices=['eval', 'all', 'train', 'validation', 'holdout'],
        default='eval',
    )
    parser.add_argument('--device', default='auto')
    parser.add_argument('--worst-rows', type=int, default=20)
    return parser.parse_args()


def dataset_key(row: CandidateExample) -> str:
    parts = row.query_id.split(':')
    if len(parts) >= 2:
        return ':'.join(parts[:2])
    return row.source_family


def select_rows(
    rows: Sequence[CandidateExample],
    *,
    split: str,
) -> list[CandidateExample]:
    if split == 'all':
        return list(rows)
    if split == 'eval':
        selected = [row for row in rows if row.split != 'train']
        return selected or list(rows)
    return [row for row in rows if row.split == split]


def mean(values: list[float]) -> float:
    return float(sum(values) / max(1, len(values)))


def summarize_bucket(bucket: dict[str, list[float]]) -> dict[str, Any]:
    dense = {
        key.removeprefix('dense_'): mean(values)
        for key, values in bucket.items()
        if key.startswith('dense_')
    }
    sparse = {
        key.removeprefix('sparse_'): mean(values)
        for key, values in bucket.items()
        if key.startswith('sparse_')
    }
    tax = {
        key: sparse.get(key, 0.0) - dense.get(key, 0.0)
        for key in sorted(set(dense) | set(sparse))
    }
    flags = {
        key.removeprefix('flag_'): int(sum(values))
        for key, values in bucket.items()
        if key.startswith('flag_')
    }
    return {
        'rows': int(sum(bucket.get('row_count', []))),
        'dense': dense,
        'sparse': sparse,
        'tax': tax,
        'flags': flags,
    }


def add_row_metrics(
    bucket: dict[str, list[float]],
    *,
    dense: dict[str, float],
    sparse: dict[str, float],
) -> None:
    bucket['row_count'].append(1.0)
    for key, value in dense.items():
        bucket[f'dense_{key}'].append(float(value))
    for key, value in sparse.items():
        bucket[f'sparse_{key}'].append(float(value))

    bucket['flag_top1_regression'].append(
        1.0 if sparse['recall_at_1'] < dense['recall_at_1'] else 0.0,
    )
    bucket['flag_top10_coverage_regression'].append(
        1.0 if sparse['recall_at_10'] < dense['recall_at_10'] else 0.0,
    )
    bucket['flag_mrr_regression_gt_0_05'].append(
        1.0 if sparse['mrr'] - dense['mrr'] < -0.05 else 0.0,
    )
    bucket['flag_ndcg_regression_gt_0_05'].append(
        1.0 if sparse['ndcg_at_10'] - dense['ndcg_at_10'] < -0.05 else 0.0,
    )
    bucket['flag_sparse_win_ndcg'].append(
        1.0 if sparse['ndcg_at_10'] > dense['ndcg_at_10'] else 0.0,
    )


def make_runtime_args(checkpoint_args: dict[str, Any], batch_rows: int) -> Any:
    values = dict(checkpoint_args)
    values['candidate_batch_rows'] = batch_rows
    return argparse.Namespace(**values)


@torch.no_grad()
def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    rows = select_rows(
        load_candidate_rows(args.corpus_dir / 'candidate_rows.jsonl'),
        split=args.split,
    )
    if not rows:
        raise ValueError(f'no candidate rows selected for split={args.split}')
    if not args.dense_cache_dir:
        raise ValueError('at least one --dense-cache-dir is required')

    checkpoint = torch.load(
        args.sparse_checkpoint,
        map_location=torch.device('cpu'),
        weights_only=False,
    )
    checkpoint_args = checkpoint['arguments']
    runtime_args = make_runtime_args(
        checkpoint_args,
        batch_rows=args.candidate_batch_rows,
    )
    device = choose_device(args.device)
    model = SparsePreservationSAE(
        input_dim=int(checkpoint['input_dim']),
        latent_dims=int(checkpoint_args['latent_dims']),
        active_dims=int(checkpoint_args['active_dims']),
    ).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    doc_required = required_document_ids(rows)
    query_required = required_query_ids(rows)
    doc_vectors = load_dense_cache_split(
        args.dense_cache_dir,
        label='documents',
        required_ids=doc_required,
        fill_limit=len(doc_required),
    )
    query_vectors = load_dense_cache_split(
        args.dense_cache_dir,
        label='queries',
        required_ids=query_required,
        fill_limit=len(query_required),
    )

    overall: dict[str, list[float]] = defaultdict(list)
    by_family: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )
    by_dataset: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )
    by_split: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )
    worst_rows: list[dict[str, Any]] = []

    for batch_rows in batches(rows, batch_size=args.candidate_batch_rows):
        tensors = build_candidate_tensors(
            batch_rows,
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
            device=device,
        )
        dense = dense_scores(tensors['queries'], tensors['docs'])
        sparse = sparse_scores(
            model,
            tensors['queries'],
            tensors['docs'],
            normalize=bool(runtime_args.score_normalize_sparse),
            mode=runtime_args.eval_topk_mode,
            tau=float(runtime_args.topk_tau_end),
            impl=runtime_args.topk_impl,
            iters=int(runtime_args.topk_iters),
            value_transform=runtime_args.sparse_value_transform,
            raw_dot_weight=float(runtime_args.score_raw_dot_weight),
            overlap_weight=float(runtime_args.score_overlap_weight),
            doc_norm_weight=float(runtime_args.score_doc_norm_weight),
            doc_mass_weight=float(runtime_args.score_doc_mass_weight),
        )
        dense = dense.masked_fill(~tensors['mask'], -1.0e9)
        sparse = sparse.masked_fill(~tensors['mask'], -1.0e9)

        for index, row in enumerate(batch_rows):
            dense_metrics = ranking_metrics(
                dense[index],
                tensors['labels'][index],
            )
            sparse_metrics = ranking_metrics(
                sparse[index],
                tensors['labels'][index],
            )
            add_row_metrics(overall, dense=dense_metrics, sparse=sparse_metrics)
            add_row_metrics(
                by_family[row.source_family],
                dense=dense_metrics,
                sparse=sparse_metrics,
            )
            add_row_metrics(
                by_dataset[dataset_key(row)],
                dense=dense_metrics,
                sparse=sparse_metrics,
            )
            add_row_metrics(
                by_split[row.split],
                dense=dense_metrics,
                sparse=sparse_metrics,
            )
            worst_rows.append(
                {
                    'row_id': row.row_id,
                    'query_id': row.query_id,
                    'dataset': dataset_key(row),
                    'source_family': row.source_family,
                    'split': row.split,
                    'dense': dense_metrics,
                    'sparse': sparse_metrics,
                    'tax': {
                        key: sparse_metrics.get(key, 0.0)
                        - dense_metrics.get(key, 0.0)
                        for key in sorted(
                            set(dense_metrics) | set(sparse_metrics),
                        )
                    },
                }
            )

    worst_rows.sort(key=lambda row: row['tax']['ndcg_at_10'])
    return {
        'status': 'm82_taxonomy',
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'corpus_dir': str(args.corpus_dir),
        'sparse_checkpoint': str(args.sparse_checkpoint),
        'dense_cache_dir': [str(path) for path in args.dense_cache_dir],
        'split': args.split,
        'rows': len(rows),
        'overall': summarize_bucket(overall),
        'by_family': {
            key: summarize_bucket(bucket)
            for key, bucket in sorted(by_family.items())
        },
        'by_dataset': {
            key: summarize_bucket(bucket)
            for key, bucket in sorted(by_dataset.items())
        },
        'by_split': {
            key: summarize_bucket(bucket)
            for key, bucket in sorted(by_split.items())
        },
        'worst_rows': worst_rows[: max(0, args.worst_rows)],
        'arguments': {
            key: [str(item) for item in value]
            if isinstance(value, list)
            else str(value)
            if isinstance(value, Path)
            else value
            for key, value in vars(args).items()
        },
    }


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M82 Sparse Taxonomy Report',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `split`: `{payload['split']}`",
        f"- `rows`: `{payload['rows']}`",
        f"- `sparse_checkpoint`: `{payload['sparse_checkpoint']}`",
        '',
        '## Overall',
        '',
        '| Source | Recall@10 | MRR | NDCG@10 |',
        '| --- | ---: | ---: | ---: |',
    ]
    overall = payload['overall']
    for source in ['dense', 'sparse', 'tax']:
        row = overall[source]
        lines.append(
            f"| `{source}` | {row.get('recall_at_10', 0.0):+.4f} | "
            f"{row.get('mrr', 0.0):+.4f} | "
            f"{row.get('ndcg_at_10', 0.0):+.4f} |"
        )

    lines.extend(
        [
            '',
            '## Dataset Tax',
            '',
            '| Dataset | Rows | Recall@10 tax | MRR tax | NDCG@10 tax | '
            'Top1 regressions | NDCG regressions >0.05 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    datasets = sorted(
        payload['by_dataset'].items(),
        key=lambda item: item[1]['tax'].get('ndcg_at_10', 0.0),
    )
    for dataset, row in datasets:
        flags = row['flags']
        tax = row['tax']
        lines.append(
            f"| `{dataset}` | {row['rows']} | "
            f"{tax.get('recall_at_10', 0.0):+.4f} | "
            f"{tax.get('mrr', 0.0):+.4f} | "
            f"{tax.get('ndcg_at_10', 0.0):+.4f} | "
            f"{flags.get('top1_regression', 0)} | "
            f"{flags.get('ndcg_regression_gt_0_05', 0)} |"
        )

    lines.extend(
        [
            '',
            '## Worst Rows By NDCG Tax',
            '',
            '| Query | Dataset | Split | NDCG tax | MRR tax | Recall@10 tax |',
            '| --- | --- | --- | ---: | ---: | ---: |',
        ]
    )
    for row in payload['worst_rows']:
        tax = row['tax']
        lines.append(
            f"| `{row['query_id']}` | `{row['dataset']}` | "
            f"`{row['split']}` | "
            f"{tax.get('ndcg_at_10', 0.0):+.4f} | "
            f"{tax.get('mrr', 0.0):+.4f} | "
            f"{tax.get('recall_at_10', 0.0):+.4f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    payload = run(args)
    write_json(args.output_dir / 'taxonomy.json', payload)
    render_report(args.output_dir / 'summary.md', payload)
    print(json.dumps(payload['overall'], indent=2, sort_keys=True))
    print(f'wrote M82 taxonomy -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
