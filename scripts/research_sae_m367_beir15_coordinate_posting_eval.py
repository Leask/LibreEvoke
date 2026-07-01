#!/usr/bin/env python3
"""M367 BEIR15 dense-coordinate posting evaluation.

This dense-only diagnostic evaluates signed dense-coordinate postings on the
local shared BEIR15 artifact face. It compares exact dense retrieval with
top-k coordinate sparse retrieval, while filtering qrels to documents that are
actually present in each local sampled corpus.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_common import ensure_dir, write_json


DEFAULT_DATA_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared')
DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m367-beir15-coordinate-posting')
DEFAULT_DATASETS = (
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
)
DEFAULT_ACTIVE_DIMS = '128,192,256,384,512,768'


@dataclass(frozen=True)
class EmbeddingRow:
    row_id: str
    vector: list[float]
    text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate dense-coordinate postings on BEIR15 artifacts.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--active-dims', default=DEFAULT_ACTIVE_DIMS)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--report-name', default='m367_beir15_coordinate.md')
    parser.add_argument('--json-name', default='m367_beir15_coordinate.json')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def parse_active_dims(raw: str) -> list[int]:
    values = sorted({int(item) for item in parse_csv(raw)})
    if not values:
        raise ValueError('active dims must not be empty')
    return values


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_embedding_rows(path: Path) -> list[EmbeddingRow]:
    rows = []
    for row in iter_jsonl(path):
        raw_vector = row.get('embedding') or []
        if not isinstance(raw_vector, list) or not raw_vector:
            continue
        rows.append(
            EmbeddingRow(
                row_id=str(row.get('id') or row.get('record_id')),
                vector=[float(value) for value in raw_vector],
                text=str(row.get('text') or ''),
            ),
        )
    if not rows:
        raise ValueError(f'no embedding rows found: {path}')
    return rows


def rows_to_matrix(rows: Sequence[EmbeddingRow]) -> np.ndarray:
    dimensions = {len(row.vector) for row in rows}
    if len(dimensions) != 1:
        raise ValueError(f'inconsistent embedding dimensions: {dimensions}')
    matrix = np.asarray([row.vector for row in rows], dtype=np.float32)
    return l2_normalize(matrix)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: expected qrels object')
    output: dict[str, dict[str, float]] = {}
    for query_id, values in payload.items():
        if not isinstance(values, dict):
            continue
        output[str(query_id)] = {
            str(doc_id): float(score)
            for doc_id, score in values.items()
            if float(score) > 0.0
        }
    return output


def filter_qrels(
    qrels: dict[str, dict[str, float]],
    *,
    query_ids: set[str],
    doc_ids: set[str],
) -> dict[str, dict[str, float]]:
    filtered: dict[str, dict[str, float]] = {}
    for query_id, values in qrels.items():
        if query_id not in query_ids:
            continue
        present = {
            doc_id: score
            for doc_id, score in values.items()
            if doc_id in doc_ids and score > 0.0
        }
        if present:
            filtered[query_id] = present
    return filtered


def top_indices(scores: np.ndarray, *, top_k: int) -> np.ndarray:
    limit = min(top_k, scores.shape[0])
    if limit <= 0:
        return np.asarray([], dtype=np.int64)
    if limit == scores.shape[0]:
        candidates = np.arange(scores.shape[0])
    else:
        candidates = np.argpartition(-scores, limit - 1)[:limit]
    return np.asarray(
        sorted(
            (int(index) for index in candidates),
            key=lambda index: (-float(scores[index]), index),
        ),
        dtype=np.int64,
    )


def rank_all(
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    scores = query_matrix @ doc_matrix.T
    rankings: dict[str, list[tuple[str, float]]] = {}
    for row_index, query_id in enumerate(query_ids):
        indices = top_indices(scores[row_index], top_k=top_k)
        rankings[query_id] = [
            (doc_ids[int(index)], float(scores[row_index, int(index)]))
            for index in indices
        ]
    return rankings


def topk_sparse(matrix: np.ndarray, *, active_dims: int) -> np.ndarray:
    active = min(int(active_dims), matrix.shape[1])
    if active >= matrix.shape[1]:
        return matrix.copy()
    indices = np.argpartition(np.abs(matrix), -active, axis=1)[:, -active:]
    output = np.zeros_like(matrix)
    row_indices = np.arange(matrix.shape[0])[:, None]
    output[row_indices, indices] = matrix[row_indices, indices]
    return l2_normalize(output)


def topk_coordinate_indices(
    matrix: np.ndarray,
    *,
    active_dims: int,
) -> np.ndarray:
    active = min(int(active_dims), matrix.shape[1])
    if active >= matrix.shape[1]:
        return np.tile(np.arange(matrix.shape[1]), (matrix.shape[0], 1))
    return np.argpartition(np.abs(matrix), -active, axis=1)[:, -active:]


def evaluate_rankings(
    rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
    *,
    top_k: int,
) -> dict[str, float]:
    recalls = []
    mrrs = []
    ndcgs = []
    maps = []
    for query_id, rels in qrels.items():
        rows = rankings.get(query_id, [])
        retrieved = [doc_id for doc_id, _score in rows[:top_k]]
        rel_docs = set(rels)
        if not rel_docs:
            continue

        hits = [doc_id in rel_docs for doc_id in retrieved]
        recalls.append(sum(hits) / len(rel_docs))

        reciprocal = 0.0
        for rank, doc_id in enumerate(retrieved[:20], start=1):
            if doc_id in rel_docs:
                reciprocal = 1.0 / rank
                break
        mrrs.append(reciprocal)

        ndcgs.append(ndcg_at_10(retrieved[:10], rels))
        maps.append(average_precision(retrieved, rel_docs))

    return {
        'queries': float(len(qrels)),
        'recall@100': mean(recalls),
        'mrr@20': mean(mrrs),
        'ndcg@10': mean(ndcgs),
        'map@100': mean(maps),
    }


def ndcg_at_10(retrieved: Sequence[str], rels: dict[str, float]) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        grade = float(rels.get(doc_id, 0.0))
        if grade > 0.0:
            dcg += (math.pow(2.0, grade) - 1.0) / math.log2(rank + 1.0)
    ideal_grades = sorted(rels.values(), reverse=True)[:10]
    ideal = 0.0
    for rank, grade in enumerate(ideal_grades, start=1):
        ideal += (math.pow(2.0, grade) - 1.0) / math.log2(rank + 1.0)
    if ideal <= 0.0:
        return 0.0
    return dcg / ideal


def average_precision(retrieved: Sequence[str], rel_docs: set[str]) -> float:
    if not rel_docs:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(retrieved[:100], start=1):
        if doc_id in rel_docs:
            hits += 1
            total += hits / rank
    return total / len(rel_docs)


def mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def ranking_overlap(
    candidate: dict[str, list[tuple[str, float]]],
    dense: dict[str, list[tuple[str, float]]],
    *,
    k: int,
) -> float:
    overlaps = []
    for query_id, dense_rows in dense.items():
        dense_ids = {doc_id for doc_id, _score in dense_rows[:k]}
        if not dense_ids:
            continue
        candidate_ids = {
            doc_id
            for doc_id, _score in candidate.get(query_id, [])[:k]
        }
        overlaps.append(len(dense_ids & candidate_ids) / len(dense_ids))
    return mean(overlaps)


def fanout_stats(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    active_dims: int,
) -> dict[str, float]:
    dimension = doc_matrix.shape[1]
    active = min(int(active_dims), dimension)
    doc_indices = topk_coordinate_indices(doc_matrix, active_dims=active)
    query_indices = topk_coordinate_indices(query_matrix, active_dims=active)
    doc_active = np.zeros((doc_matrix.shape[0], dimension), dtype=np.bool_)
    row_indices = np.arange(doc_matrix.shape[0])[:, None]
    doc_active[row_indices, doc_indices] = True

    touched = []
    for query_row in query_indices:
        touched.append(int(np.count_nonzero(doc_active[:, query_row].any(axis=1))))
    mean_touched = mean([float(value) for value in touched])
    max_touched = max(touched) if touched else 0
    docs = float(doc_matrix.shape[0])
    return {
        'active_dims': float(active),
        'doc_postings': float(doc_matrix.shape[0] * active),
        'mean_posting_df': docs * active / float(dimension),
        'mean_touched_docs': mean_touched,
        'mean_touched_ratio': mean_touched / docs if docs else 0.0,
        'max_touched_docs': float(max_touched),
    }


def run_dataset(
    dataset: str,
    *,
    data_root: Path,
    active_dims: Sequence[int],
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
    if not qrels:
        raise ValueError(f'{dataset}: no query has present positive qrels')

    dense_rankings = rank_all(
        query_matrix=query_matrix,
        doc_matrix=doc_matrix,
        query_ids=query_ids,
        doc_ids=doc_ids,
        top_k=top_k,
    )
    dense_metrics = evaluate_rankings(dense_rankings, qrels, top_k=top_k)
    results = [{
        'source': 'dense_exact',
        'active_dims': doc_matrix.shape[1],
        'metrics': dense_metrics,
        'dense_overlap@10': 1.0,
        'dense_overlap@100': 1.0,
        'fanout': {
            'active_dims': float(doc_matrix.shape[1]),
            'doc_postings': float(doc_matrix.shape[0] * doc_matrix.shape[1]),
            'mean_posting_df': float(doc_matrix.shape[0]),
            'mean_touched_docs': float(doc_matrix.shape[0]),
            'mean_touched_ratio': 1.0,
            'max_touched_docs': float(doc_matrix.shape[0]),
        },
    }]

    for active in active_dims:
        sparse_docs = topk_sparse(doc_matrix, active_dims=active)
        sparse_queries = topk_sparse(query_matrix, active_dims=active)
        sparse_rankings = rank_all(
            query_matrix=sparse_queries,
            doc_matrix=sparse_docs,
            query_ids=query_ids,
            doc_ids=doc_ids,
            top_k=top_k,
        )
        results.append({
            'source': f'coordinate_k{active}',
            'active_dims': active,
            'metrics': evaluate_rankings(sparse_rankings, qrels, top_k=top_k),
            'dense_overlap@10': ranking_overlap(
                sparse_rankings,
                dense_rankings,
                k=10,
            ),
            'dense_overlap@100': ranking_overlap(
                sparse_rankings,
                dense_rankings,
                k=100,
            ),
            'fanout': fanout_stats(
                doc_matrix=doc_matrix,
                query_matrix=query_matrix,
                active_dims=active,
            ),
        })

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
    source_names = [
        result['source']
        for result in dataset_rows[0]['results']
    ]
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
            'active_dims': source_results[0]['active_dims'],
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


def average_metric_payloads(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
    return {key: mean([float(row[key]) for row in rows]) for key in keys}


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# II-42 M367 BEIR15 Dense Coordinate Posting Report',
        '',
        'M367 tests the M366 dense-coordinate posting baseline on the local '
        'shared BEIR15 artifact face. It is dense-only: no BM25, no qrel '
        'training, no learned SAE atoms, and no scorer reranking.',
        '',
        'Important scope note: this uses the local shared BEIR15 artifacts, '
        'where most datasets are sampled candidate faces rather than the full '
        'official BEIR corpora. Qrels are filtered to positives that actually '
        'exist in each local document set.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: {len(payload['datasets'])}",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Top-k metrics: {payload['arguments']['top_k']}",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Macro Results',
        '',
        '| Source | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense O@10 | Dense O@100 | Mean touched ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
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
        '## Per-Dataset Dense vs Coordinate k512',
        '',
        '| Dataset | Docs | Eval queries | Dense NDCG@10 | k512 NDCG@10 | '
        'Dense R@100 | k512 R@100 | k512 O@10 | k512 touched ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset in payload['datasets']:
        dense = next(
            row for row in dataset['results'] if row['source'] == 'dense_exact'
        )
        k512 = next(
            (
                row for row in dataset['results']
                if row['source'] == 'coordinate_k512'
            ),
            dataset['results'][-1],
        )
        dense_metrics = dense['metrics']
        k512_metrics = k512['metrics']
        lines.append(
            f"| {dataset['dataset']} | {dataset['documents']} | "
            f"{dataset['qrel_queries_present']} | "
            f"{dense_metrics['ndcg@10']:.4f} | "
            f"{k512_metrics['ndcg@10']:.4f} | "
            f"{dense_metrics['recall@100']:.4f} | "
            f"{k512_metrics['recall@100']:.4f} | "
            f"{k512['dense_overlap@10']:.4f} | "
            f"{k512['fanout']['mean_touched_ratio']:.4f} |",
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Coordinate postings preserve dense rankings well at high active-k; '
        'k512 is the important practical checkpoint before exact k768.',
        '- Quality is not the only constraint. At k512 the mean touched-doc '
        'ratio is near full scan on these sampled faces, so this is a quality '
        'baseline, not yet an efficient product index.',
        '- A learned or rotated atom route is only valuable if it matches this '
        'dense-coordinate quality at lower fanout.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    output = {}
    for key, value in vars(args).items():
        output[key] = str(value) if isinstance(value, Path) else value
    return output


def main() -> None:
    args = parse_args()
    datasets = parse_csv(args.datasets)
    active_dims = parse_active_dims(args.active_dims)
    started_at = time.perf_counter()
    rows = []
    for dataset in datasets:
        print(f'[m367] evaluating {dataset}', flush=True)
        rows.append(
            run_dataset(
                dataset,
                data_root=args.data_root,
                active_dims=active_dims,
                top_k=args.top_k,
            ),
        )
    payload = {
        'schema': 'ii42.m367.beir15_dense_coordinate_posting.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'datasets': rows,
        'macro': macro_rows(rows),
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m367] wrote {json_path}', flush=True)
    print(f'[m367] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
