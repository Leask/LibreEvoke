#!/usr/bin/env python3
"""M369 impact-capped dense-coordinate posting evaluation.

M368 showed that PCA coordinates improve low-k quality but still touch almost
all documents. M369 tests a product-like candidate generation rule: for each
active query coordinate, open only the top impact postings for the matching
sign, then score the resulting candidate union with sparse coordinate cosine.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_common import ensure_dir, write_json
from research_sae_m367_beir15_coordinate_posting_eval import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    average_metric_payloads,
    evaluate_rankings,
    filter_qrels,
    load_embedding_rows,
    load_quality_qrels,
    rank_all,
    ranking_overlap,
    rows_to_matrix,
    topk_sparse,
)
from research_sae_m368_rotated_coordinate_posting_eval import pca_doc_rotation


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m369-coordinate-impact-cap')
DEFAULT_ACTIVE_DIMS = '32,64,96,128'
DEFAULT_CAPS = '8,16,32,64,128,256'
DEFAULT_ROTATIONS = 'raw,pca_doc'


PostingList = dict[tuple[int, int], list[tuple[int, float]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate impact-capped coordinate postings on BEIR15.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--rotations', default=DEFAULT_ROTATIONS)
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--caps', default=DEFAULT_CAPS)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--report-name', default='m369_coordinate_impact_cap.md')
    parser.add_argument('--json-name', default='m369_coordinate_impact_cap.json')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    values = sorted({int(item) for item in parse_csv(raw)})
    if not values:
        raise ValueError('integer csv must not be empty')
    return values


def apply_rotation(
    name: str,
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if name == 'raw':
        return doc_matrix, query_matrix
    if name == 'pca_doc':
        rotation = pca_doc_rotation(doc_matrix)
        return doc_matrix @ rotation, query_matrix @ rotation
    raise ValueError(f'unknown rotation: {name}')


def build_postings(doc_sparse: np.ndarray) -> PostingList:
    postings: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
    nonzero_rows, nonzero_cols = np.nonzero(doc_sparse)
    for doc_index, dim in zip(nonzero_rows.tolist(), nonzero_cols.tolist()):
        value = float(doc_sparse[doc_index, dim])
        if value > 0.0:
            postings[(dim, 1)].append((int(doc_index), value))
        elif value < 0.0:
            postings[(dim, -1)].append((int(doc_index), value))
    for key, rows in postings.items():
        sign = key[1]
        if sign > 0:
            rows.sort(key=lambda item: item[1], reverse=True)
        else:
            rows.sort(key=lambda item: item[1])
    return dict(postings)


def capped_rankings(
    *,
    query_sparse: np.ndarray,
    doc_sparse: np.ndarray,
    postings: PostingList,
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    cap: int,
    top_k: int,
) -> tuple[dict[str, list[tuple[str, float]]], dict[str, float]]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    touched_counts = []
    for query_index, query_id in enumerate(query_ids):
        query_vector = query_sparse[query_index]
        dims = np.flatnonzero(query_vector)
        candidates: set[int] = set()
        for dim in dims.tolist():
            sign = 1 if float(query_vector[dim]) >= 0.0 else -1
            rows = postings.get((int(dim), sign), [])
            candidates.update(doc_index for doc_index, _value in rows[:cap])
        touched_counts.append(len(candidates))
        if not candidates:
            rankings[query_id] = []
            continue
        candidate_indices = np.asarray(sorted(candidates), dtype=np.int64)
        scores = doc_sparse[candidate_indices] @ query_vector
        order = np.argsort(-scores, kind='mergesort')[:top_k]
        rankings[query_id] = [
            (doc_ids[int(candidate_indices[index])], float(scores[index]))
            for index in order
        ]
    docs = float(doc_sparse.shape[0])
    return rankings, {
        'mean_touched_docs': mean([float(value) for value in touched_counts]),
        'mean_touched_ratio': (
            mean([float(value) for value in touched_counts]) / docs
            if docs else 0.0
        ),
        'max_touched_docs': float(max(touched_counts) if touched_counts else 0),
        'min_touched_docs': float(min(touched_counts) if touched_counts else 0),
    }


def run_config(
    *,
    source: str,
    rotated_docs: np.ndarray,
    rotated_queries: np.ndarray,
    dense_rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
    active_dims: int,
    cap: int,
    top_k: int,
) -> dict[str, Any]:
    doc_sparse = topk_sparse(rotated_docs, active_dims=active_dims)
    query_sparse = topk_sparse(rotated_queries, active_dims=active_dims)
    postings = build_postings(doc_sparse)
    rankings, fanout = capped_rankings(
        query_sparse=query_sparse,
        doc_sparse=doc_sparse,
        postings=postings,
        query_ids=query_ids,
        doc_ids=doc_ids,
        cap=cap,
        top_k=top_k,
    )
    return {
        'source': source,
        'active_dims': active_dims,
        'cap_per_dim': cap,
        'metrics': evaluate_rankings(rankings, qrels, top_k=top_k),
        'dense_overlap@10': ranking_overlap(rankings, dense_rankings, k=10),
        'dense_overlap@100': ranking_overlap(rankings, dense_rankings, k=100),
        'fanout': fanout,
    }


def run_dataset(
    dataset: str,
    *,
    data_root: Path,
    rotations: Sequence[str],
    active_dims: Sequence[int],
    caps: Sequence[int],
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
        'active_dims': int(doc_matrix.shape[1]),
        'cap_per_dim': 0,
        'metrics': dense_metrics,
        'dense_overlap@10': 1.0,
        'dense_overlap@100': 1.0,
        'fanout': {
            'mean_touched_docs': float(len(documents)),
            'mean_touched_ratio': 1.0,
            'max_touched_docs': float(len(documents)),
        },
    }]
    for rotation in rotations:
        rotated_docs, rotated_queries = apply_rotation(
            rotation,
            doc_matrix=doc_matrix,
            query_matrix=query_matrix,
        )
        for active in active_dims:
            for cap in caps:
                results.append(
                    run_config(
                        source=f'{rotation}_k{active}_cap{cap}',
                        rotated_docs=rotated_docs,
                        rotated_queries=rotated_queries,
                        dense_rankings=dense_rankings,
                        query_ids=query_ids,
                        doc_ids=doc_ids,
                        qrels=qrels,
                        active_dims=active,
                        cap=cap,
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
            'cap_per_dim': int(source_results[0]['cap_per_dim']),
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


def best_frontier_rows(
    rows: Sequence[dict[str, Any]],
    *,
    thresholds: Sequence[float],
) -> list[dict[str, Any]]:
    output = []
    for threshold in thresholds:
        candidates = [
            row for row in rows
            if row['source'] != 'dense_exact'
            and row['mean_touched_ratio'] <= threshold
        ]
        if not candidates:
            output.append({'threshold': threshold, 'source': None})
            continue
        best = max(
            candidates,
            key=lambda row: (
                row['metrics']['ndcg@10'],
                row['metrics']['recall@100'],
                row['metrics']['map@100'],
            ),
        )
        output.append({'threshold': threshold, **best})
    return output


def mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def render_report(path: Path, payload: dict[str, Any]) -> None:
    dense = next(row for row in payload['macro'] if row['source'] == 'dense_exact')
    lines = [
        '# II-42 M369 Coordinate Impact-Cap Report',
        '',
        'M369 tests product-like candidate generation over dense coordinates: '
        'for each active query coordinate, it opens only the top same-sign '
        'impact postings and scores the resulting candidate union.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: {len(payload['datasets'])}",
        f"- Rotations: `{payload['arguments']['rotations']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Caps per dim: `{payload['arguments']['caps']}`",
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
        '## Top Macro Rows',
        '',
        '| Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense O@10 | Dense O@100 | Mean touched ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    top_rows = sorted(
        [row for row in payload['macro'] if row['source'] != 'dense_exact'],
        key=lambda row: (
            row['metrics']['ndcg@10'],
            -row['mean_touched_ratio'],
        ),
        reverse=True,
    )[:24]
    for row in top_rows:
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
        '- This is a first-stage candidate-generation test, not a reranker.',
        '- A useful row must move the fanout/quality frontier beyond M368, '
        'not merely recover quality by opening most of the corpus.',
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
    active_dims = parse_int_csv(args.active_dims)
    caps = parse_int_csv(args.caps)
    started_at = time.perf_counter()
    rows = []
    for dataset in datasets:
        print(f'[m369] evaluating {dataset}', flush=True)
        rows.append(
            run_dataset(
                dataset,
                data_root=args.data_root,
                rotations=rotations,
                active_dims=active_dims,
                caps=caps,
                top_k=args.top_k,
            ),
        )
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m369.coordinate_impact_cap.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'datasets': rows,
        'macro': macro,
        'frontier': best_frontier_rows(
            macro,
            thresholds=(0.05, 0.10, 0.20, 0.35, 0.50, 0.85, 1.0),
        ),
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m369] wrote {json_path}', flush=True)
    print(f'[m369] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
