#!/usr/bin/env python3
"""M368 rotated dense-coordinate posting evaluation.

M367 showed that raw signed dense coordinates preserve dense retrieval quality
at high active-k, but lose first-stage pruning because fanout quickly approaches
full scan. M368 tests whether orthogonal coordinate rotations improve the
quality/fanout frontier on the local shared BEIR15 artifact face.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_common import ensure_dir, write_json
from research_sae_m367_beir15_coordinate_posting_eval import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    average_metric_payloads,
    evaluate_rankings,
    fanout_stats,
    filter_qrels,
    load_embedding_rows,
    load_quality_qrels,
    rank_all,
    ranking_overlap,
    rows_to_matrix,
    topk_sparse,
)


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m368-rotated-coordinate-posting')
DEFAULT_ACTIVE_DIMS = '16,32,64,96,128,192,256,384'
DEFAULT_ROTATIONS = 'raw,pca_doc,random_orthogonal,hadamard1024'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate rotated dense-coordinate postings on BEIR15.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--rotations', default=DEFAULT_ROTATIONS)
    parser.add_argument('--seed', type=int, default=368)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--report-name', default='m368_rotated_coordinate.md')
    parser.add_argument('--json-name', default='m368_rotated_coordinate.json')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_active_dims(raw: str) -> list[int]:
    values = sorted({int(item) for item in parse_csv(raw)})
    if not values:
        raise ValueError('active dims must not be empty')
    return values


def random_orthogonal_matrix(dim: int, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(dim, dim)).astype(np.float32)
    q, r = np.linalg.qr(raw)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return (q * signs).astype(np.float32)


def pca_doc_rotation(doc_matrix: np.ndarray) -> np.ndarray:
    _u, _s, vh = np.linalg.svd(doc_matrix, full_matrices=False)
    return vh.T.astype(np.float32)


def next_power_of_two(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def fwht_rows(matrix: np.ndarray) -> np.ndarray:
    output = matrix.copy()
    size = output.shape[1]
    width = 1
    while width < size:
        step = width * 2
        view = output.reshape(output.shape[0], -1, step)
        left = view[:, :, :width].copy()
        right = view[:, :, width:step].copy()
        view[:, :, :width] = left + right
        view[:, :, width:step] = left - right
        width = step
    return output / math.sqrt(float(size))


def hadamard1024_transform(
    matrix: np.ndarray,
    *,
    signs: np.ndarray,
) -> np.ndarray:
    size = len(signs)
    if matrix.shape[1] > size:
        raise ValueError('input dimension exceeds Hadamard size')
    padded = np.zeros((matrix.shape[0], size), dtype=np.float32)
    padded[:, :matrix.shape[1]] = matrix
    padded *= signs[None, :]
    return fwht_rows(padded)


def make_hadamard_signs(dim: int, *, seed: int) -> np.ndarray:
    size = next_power_of_two(dim)
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], size=size).astype(np.float32)


def apply_rotation(
    name: str,
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if name == 'raw':
        return doc_matrix, query_matrix, {
            'rotation': name,
            'dimension': int(doc_matrix.shape[1]),
            'preserves_full_dot': True,
        }
    if name == 'random_orthogonal':
        rotation = random_orthogonal_matrix(doc_matrix.shape[1], seed=seed)
        return doc_matrix @ rotation, query_matrix @ rotation, {
            'rotation': name,
            'dimension': int(doc_matrix.shape[1]),
            'seed': seed,
            'preserves_full_dot': True,
        }
    if name == 'pca_doc':
        rotation = pca_doc_rotation(doc_matrix)
        return doc_matrix @ rotation, query_matrix @ rotation, {
            'rotation': name,
            'dimension': int(doc_matrix.shape[1]),
            'preserves_full_dot': True,
        }
    if name == 'hadamard1024':
        signs = make_hadamard_signs(doc_matrix.shape[1], seed=seed)
        return (
            hadamard1024_transform(doc_matrix, signs=signs),
            hadamard1024_transform(query_matrix, signs=signs),
            {
                'rotation': name,
                'dimension': int(len(signs)),
                'seed': seed,
                'preserves_full_dot': True,
            },
        )
    raise ValueError(f'unknown rotation: {name}')


def run_source(
    *,
    source: str,
    rotated_docs: np.ndarray,
    rotated_queries: np.ndarray,
    dense_rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
    active_dims: int,
    top_k: int,
) -> dict[str, Any]:
    sparse_docs = topk_sparse(rotated_docs, active_dims=active_dims)
    sparse_queries = topk_sparse(rotated_queries, active_dims=active_dims)
    rankings = rank_all(
        query_matrix=sparse_queries,
        doc_matrix=sparse_docs,
        query_ids=query_ids,
        doc_ids=doc_ids,
        top_k=top_k,
    )
    return {
        'source': source,
        'active_dims': active_dims,
        'metrics': evaluate_rankings(rankings, qrels, top_k=top_k),
        'dense_overlap@10': ranking_overlap(rankings, dense_rankings, k=10),
        'dense_overlap@100': ranking_overlap(rankings, dense_rankings, k=100),
        'fanout': fanout_stats(
            doc_matrix=rotated_docs,
            query_matrix=rotated_queries,
            active_dims=active_dims,
        ),
    }


def run_dataset(
    dataset: str,
    *,
    data_root: Path,
    rotations: Sequence[str],
    active_dims: Sequence[int],
    seed: int,
    top_k: int,
) -> dict[str, Any]:
    dataset_dir = data_root / dataset
    documents = load_embedding_rows(dataset_dir / 'documents.jsonl')
    queries = load_embedding_rows(dataset_dir / 'queries.jsonl')
    doc_ids = [row.row_id for row in documents]
    query_ids = [row.row_id for row in queries]
    doc_matrix = rows_to_matrix(documents)
    query_matrix = rows_to_matrix(queries)
    qrels_raw = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    qrels = filter_qrels(
        qrels_raw,
        query_ids=set(query_ids),
        doc_ids=set(doc_ids),
    )
    dense_rankings = rank_all(
        query_matrix=query_matrix,
        doc_matrix=doc_matrix,
        query_ids=query_ids,
        doc_ids=doc_ids,
        top_k=top_k,
    )
    dense_metrics = evaluate_rankings(dense_rankings, qrels, top_k=top_k)
    results: list[dict[str, Any]] = [{
        'source': 'dense_exact',
        'rotation': 'dense_exact',
        'active_dims': int(doc_matrix.shape[1]),
        'metrics': dense_metrics,
        'dense_overlap@10': 1.0,
        'dense_overlap@100': 1.0,
        'fanout': {
            'mean_touched_ratio': 1.0,
            'mean_touched_docs': float(len(documents)),
            'max_touched_docs': float(len(documents)),
        },
    }]
    rotation_meta = []
    for rotation_index, rotation in enumerate(rotations):
        rotation_seed = seed + rotation_index * 1009
        rotated_docs, rotated_queries, meta = apply_rotation(
            rotation,
            doc_matrix=doc_matrix,
            query_matrix=query_matrix,
            seed=rotation_seed,
        )
        rotation_meta.append(meta)
        for active in active_dims:
            results.append(
                run_source(
                    source=f'{rotation}_k{active}',
                    rotated_docs=rotated_docs,
                    rotated_queries=rotated_queries,
                    dense_rankings=dense_rankings,
                    query_ids=query_ids,
                    doc_ids=doc_ids,
                    qrels=qrels,
                    active_dims=active,
                    top_k=top_k,
                ),
            )
    return {
        'dataset': dataset,
        'documents': len(documents),
        'queries': len(queries),
        'qrel_queries_raw': len(qrels_raw),
        'qrel_queries_present': len(qrels),
        'qrels_present': sum(len(row) for row in qrels.values()),
        'embedding_dim': int(doc_matrix.shape[1]),
        'rotation_meta': rotation_meta,
        'results': results,
    }


def macro_rows(dataset_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    source_names = [row['source'] for row in dataset_rows[0]['results']]
    rows = []
    for source in source_names:
        source_results = [
            result
            for dataset in dataset_rows
            for result in dataset['results']
            if result['source'] == source
        ]
        rows.append({
            'source': source,
            'active_dims': int(source_results[0]['active_dims']),
            'metrics': average_metric_payloads(
                [row['metrics'] for row in source_results],
            ),
            'dense_overlap@10': mean([
                float(row['dense_overlap@10']) for row in source_results
            ]),
            'dense_overlap@100': mean([
                float(row['dense_overlap@100']) for row in source_results
            ]),
            'mean_touched_ratio': mean([
                float(row['fanout']['mean_touched_ratio'])
                for row in source_results
            ]),
        })
    return rows


def mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def best_frontier_rows(
    rows: Sequence[dict[str, Any]],
    *,
    thresholds: Sequence[float],
) -> list[dict[str, Any]]:
    frontier = []
    for threshold in thresholds:
        candidates = [
            row for row in rows
            if row['source'] != 'dense_exact'
            and float(row['mean_touched_ratio']) <= threshold
        ]
        if not candidates:
            frontier.append({'threshold': threshold, 'source': None})
            continue
        best = max(
            candidates,
            key=lambda row: (
                row['metrics']['ndcg@10'],
                row['metrics']['recall@100'],
            ),
        )
        frontier.append({'threshold': threshold, **best})
    return frontier


def render_report(path: Path, payload: dict[str, Any]) -> None:
    dense = next(row for row in payload['macro'] if row['source'] == 'dense_exact')
    lines = [
        '# II-42 M368 Rotated Coordinate Posting Report',
        '',
        'M368 tests whether orthogonal coordinate rotations can improve the '
        'dense-quality versus fanout frontier found in M367.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: {len(payload['datasets'])}",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Seed: {payload['arguments']['seed']}",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Dense Baseline',
        '',
        '| R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        metric_table_row(dense),
        '',
        '## Best Frontier By Fanout',
        '',
        '| Touched ratio <= | Source | R@100 | MRR@20 | NDCG@10 | '
        'MAP@100 | Dense O@10 | Dense O@100 | Actual touched |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['frontier']:
        if row.get('source') is None:
            lines.append(f"| {row['threshold']:.2f} | none | | | | | | | |")
            continue
        metrics = row['metrics']
        lines.append(
            f"| {row['threshold']:.2f} | {row['source']} | "
            f"{metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
            f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{row['dense_overlap@100']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )

    lines.extend([
        '',
        '## Macro Rows',
        '',
        '| Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense O@10 | Dense O@100 | Mean touched ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['macro']:
        metrics = row['metrics']
        lines.append(
            f"| {row['source']} | {metrics['recall@100']:.4f} | "
            f"{metrics['mrr@20']:.4f} | {metrics['ndcg@10']:.4f} | "
            f"{metrics['map@100']:.4f} | {row['dense_overlap@10']:.4f} | "
            f"{row['dense_overlap@100']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Orthogonal rotations are only useful if they improve low-k quality '
        'before fanout becomes full scan.',
        '- The frontier table is the promotion surface: a row that reaches '
        'near-dense NDCG/MAP while staying below full fanout is meaningful; '
        'a high-quality row at touched ratio 1.0 is only another quality '
        'baseline.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_table_row(row: dict[str, Any]) -> str:
    metrics = row['metrics']
    return (
        f"| {metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
        f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} |"
    )


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    output = {}
    for key, value in vars(args).items():
        output[key] = str(value) if isinstance(value, Path) else value
    return output


def main() -> None:
    args = parse_args()
    datasets = parse_csv(args.datasets)
    rotations = parse_csv(args.rotations)
    active_dims = parse_active_dims(args.active_dims)
    started_at = time.perf_counter()
    rows = []
    for dataset in datasets:
        print(f'[m368] evaluating {dataset}', flush=True)
        rows.append(
            run_dataset(
                dataset,
                data_root=args.data_root,
                rotations=rotations,
                active_dims=active_dims,
                seed=args.seed,
                top_k=args.top_k,
            ),
        )
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m368.rotated_coordinate_posting.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'datasets': rows,
        'macro': macro,
        'frontier': best_frontier_rows(
            macro,
            thresholds=(0.20, 0.50, 0.85, 0.999, 1.0),
        ),
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m368] wrote {json_path}', flush=True)
    print(f'[m368] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
