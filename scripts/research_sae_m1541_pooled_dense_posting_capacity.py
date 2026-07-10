#!/usr/bin/env python3
"""Audit frozen pooled-dense coordinates as a bounded posting source."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audit_m1520_ursi_posting_surface import (
    load_qrels,
    load_rankings,
    mean_fields,
    percentile,
    quality_metrics,
)
from build_m1520_ursi_codebook import TextRow, batched, iter_text_rows
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    load_encoder,
    non_special_states,
    resolve_device,
)


SCHEMA = 'm1541_pooled_dense_posting_capacity_v1'


@dataclass(frozen=True)
class QuantizedSketch:
    values: np.ndarray
    scales: np.ndarray

    @property
    def logical_bytes(self) -> int:
        return int(self.values.size + self.scales.nbytes)

    def score(self, rows: np.ndarray, query: np.ndarray) -> np.ndarray:
        if len(rows) == 0:
            return np.empty((0,), dtype=np.float32)
        values = self.values[rows].astype(np.float32)
        return (values * self.scales[None, :]) @ query


@dataclass(frozen=True)
class CoordinateIndex:
    doc_ids: tuple[str, ...]
    doc_active: np.ndarray
    doc_sketch: QuantizedSketch
    projection: np.ndarray
    postings: dict[tuple[int, int], tuple[tuple[int, float], ...]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--document-active', type=int, default=128)
    parser.add_argument('--query-active', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--budgets', default='0.08,0.15')
    parser.add_argument('--historical-prefix', type=int, default=256)
    parser.add_argument('--historical-budget', type=float, default=0.08)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1541)
    parser.add_argument('--clearml-project', default='II42/M1541')
    parser.add_argument(
        '--clearml-task',
        default='m1541-pooled-dense-posting-capacity',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1541] {message}', flush=True)


def parse_float_csv(raw: str) -> list[float]:
    values = sorted({float(value.strip()) for value in raw.split(',') if value.strip()})
    if not values:
        raise ValueError('budget list must not be empty')
    if any(value <= 0.0 or value > 1.0 for value in values):
        raise ValueError('budgets must be in (0, 1]')
    return values


@torch.no_grad()
def encode_dense_rows(
    rows: Sequence[TextRow],
    *,
    kind: str,
    tokenizer: Any,
    encoder: Any,
    device: torch.device,
    batch_size: int,
    max_length: int,
    query_prefix: str,
) -> np.ndarray:
    vectors: list[torch.Tensor] = []
    for batch in batched(rows, batch_size):
        texts = [row.text for row in batch]
        if kind == 'query':
            texts = [f'{query_prefix}{text}' for text in texts]
        _hidden, _valid, dense = non_special_states(
            texts,
            tokenizer=tokenizer,
            model=encoder,
            device=device,
            max_length=max_length,
        )
        vectors.append(dense.cpu())
    if not vectors:
        raise ValueError(f'cannot encode empty {kind} rows')
    return torch.cat(vectors).numpy().astype(np.float32, copy=False)


def topk_sparse(matrix: np.ndarray, active: int) -> np.ndarray:
    if active <= 0:
        raise ValueError('active coordinates must be positive')
    if active >= matrix.shape[1]:
        return matrix.copy()
    indices = np.argpartition(np.abs(matrix), -active, axis=1)[:, -active:]
    output = np.zeros_like(matrix)
    output[np.arange(len(matrix))[:, None], indices] = matrix[
        np.arange(len(matrix))[:, None], indices
    ]
    return output


def document_rotation(matrix: np.ndarray) -> np.ndarray:
    _u, _s, vh = np.linalg.svd(matrix, full_matrices=False)
    return vh.T.astype(np.float32)


def tail_projection(tail: np.ndarray, dims: int) -> np.ndarray:
    if dims <= 0 or dims > tail.shape[1]:
        raise ValueError('invalid tail sketch dimensions')
    _u, _s, vh = np.linalg.svd(tail, full_matrices=False)
    return vh[:dims].T.astype(np.float32)


def quantize_int8(matrix: np.ndarray) -> QuantizedSketch:
    scales = np.max(np.abs(matrix), axis=0).astype(np.float32) / 127.0
    scales[scales <= 1.0e-12] = 1.0
    values = np.clip(np.round(matrix / scales[None, :]), -127, 127)
    return QuantizedSketch(values=values.astype(np.int8), scales=scales)


def build_postings(
    doc_active: np.ndarray,
) -> dict[tuple[int, int], tuple[tuple[int, float], ...]]:
    postings: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
    rows, columns = np.nonzero(doc_active)
    for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
        value = float(doc_active[row, column])
        sign = 1 if value > 0.0 else -1
        postings[(int(column), sign)].append((int(row), value))
    output: dict[tuple[int, int], tuple[tuple[int, float], ...]] = {}
    for key, values in postings.items():
        values.sort(key=lambda item: (-abs(item[1]), item[0]))
        output[key] = tuple(values)
    return output


def build_index(
    doc_ids: Sequence[str],
    rotated_docs: np.ndarray,
    *,
    active: int,
    sketch_dims: int,
) -> CoordinateIndex:
    doc_active = topk_sparse(rotated_docs, active)
    doc_tail = rotated_docs - doc_active
    projection = tail_projection(doc_tail, sketch_dims)
    sketch = quantize_int8(doc_tail @ projection)
    return CoordinateIndex(
        doc_ids=tuple(doc_ids),
        doc_active=doc_active,
        doc_sketch=sketch,
        projection=projection,
        postings=build_postings(doc_active),
    )


def budgeted_candidates(
    index: CoordinateIndex,
    query_sparse: np.ndarray,
    *,
    edge_budget: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Merge same-sign posting lists by next edge impact."""
    if edge_budget <= 0:
        raise ValueError('edge budget must be positive')
    heap: list[tuple[float, int, int, int, float]] = []
    for dimension in np.flatnonzero(query_sparse).tolist():
        query_value = float(query_sparse[dimension])
        sign = 1 if query_value > 0.0 else -1
        posting = index.postings.get((int(dimension), sign), ())
        if not posting:
            continue
        doc_index, doc_value = posting[0]
        impact = query_value * doc_value
        heapq.heappush(
            heap,
            (-impact, int(dimension), 0, int(doc_index), float(doc_value)),
        )
    scores: dict[int, float] = defaultdict(float)
    reads = 0
    while heap and reads < edge_budget:
        negative, dimension, offset, doc_index, doc_value = heapq.heappop(heap)
        impact = -negative
        scores[doc_index] += impact
        reads += 1
        query_value = float(query_sparse[dimension])
        sign = 1 if query_value > 0.0 else -1
        posting = index.postings[(dimension, sign)]
        next_offset = offset + 1
        if next_offset < len(posting):
            next_doc, next_value = posting[next_offset]
            next_impact = query_value * next_value
            heapq.heappush(
                heap,
                (
                    -next_impact,
                    dimension,
                    next_offset,
                    int(next_doc),
                    float(next_value),
                ),
            )
    indices = np.asarray(sorted(scores), dtype=np.int64)
    values = np.asarray([scores[int(index)] for index in indices], dtype=np.float32)
    return indices, values, reads


def historical_candidates(
    index: CoordinateIndex,
    query_sparse: np.ndarray,
    *,
    prefix: int,
    selection: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    candidates: set[int] = set()
    reads = 0
    for dimension in np.flatnonzero(query_sparse).tolist():
        query_value = float(query_sparse[dimension])
        sign = 1 if query_value > 0.0 else -1
        rows = index.postings.get((int(dimension), sign), ())[:prefix]
        reads += len(rows)
        candidates.update(int(row[0]) for row in rows)
    raw = np.asarray(sorted(candidates), dtype=np.int64)
    if len(raw) == 0:
        return raw, np.empty((0,), dtype=np.float32), reads, 0
    scores = index.doc_active[raw] @ query_sparse
    order = np.argsort(-scores, kind='mergesort')[:selection]
    selected = raw[order]
    return selected, scores[order].astype(np.float32), reads, len(raw)


def tail_scores(
    index: CoordinateIndex,
    doc_indices: np.ndarray,
    query_full: np.ndarray,
) -> np.ndarray:
    active = index.doc_active[doc_indices] @ query_full
    query_sketch = query_full @ index.projection
    tail = index.doc_sketch.score(doc_indices, query_sketch)
    return (active + tail).astype(np.float32)


def ordered_ids(
    doc_ids: Sequence[str],
    indices: np.ndarray,
    scores: np.ndarray,
    *,
    limit: int,
) -> list[str]:
    if len(indices) == 0:
        return []
    order = sorted(
        range(len(indices)),
        key=lambda offset: (-float(scores[offset]), doc_ids[int(indices[offset])]),
    )[:limit]
    return [doc_ids[int(indices[offset])] for offset in order]


def dense_rankings(
    documents: np.ndarray,
    queries: np.ndarray,
    doc_ids: Sequence[str],
    *,
    limit: int,
) -> list[list[str]]:
    rankings = []
    for query in queries:
        scores = documents @ query
        indices = np.arange(len(documents), dtype=np.int64)
        rankings.append(ordered_ids(doc_ids, indices, scores, limit=limit))
    return rankings


def overlap(left: Sequence[str], right: Sequence[str], depth: int) -> float:
    denominator = min(depth, len(left), len(right))
    if denominator == 0:
        return 0.0
    return len(set(left[:depth]) & set(right[:depth])) / denominator


def empty_accumulator() -> dict[str, Any]:
    return {
        'quality': [],
        'overlap_10': [],
        'overlap_100': [],
        'posting_read_ratio': [],
        'raw_union_ratio': [],
        'rerank_ratio': [],
    }


def record(
    accumulator: dict[str, Any],
    *,
    ranking: Sequence[str],
    touched: set[str],
    dense: Sequence[str],
    qrel: dict[str, float],
    posting_reads: int,
    raw_union: int,
    reranked: int,
    doc_count: int,
) -> None:
    accumulator['quality'].append(quality_metrics(ranking, touched, qrel))
    accumulator['overlap_10'].append(overlap(ranking, dense, 10))
    accumulator['overlap_100'].append(overlap(ranking, dense, 100))
    accumulator['posting_read_ratio'].append(posting_reads / doc_count)
    accumulator['raw_union_ratio'].append(raw_union / doc_count)
    accumulator['rerank_ratio'].append(reranked / doc_count)


def summarize(accumulator: Mapping[str, Any]) -> dict[str, Any]:
    return {
        'quality': mean_fields(accumulator['quality']),
        'dense_overlap_at_10': statistics.fmean(accumulator['overlap_10']),
        'dense_overlap_at_100': statistics.fmean(accumulator['overlap_100']),
        'posting_read_ratio_mean': statistics.fmean(
            accumulator['posting_read_ratio']
        ),
        'posting_read_ratio_p95': percentile(
            accumulator['posting_read_ratio'], 0.95
        ),
        'raw_union_ratio_mean': statistics.fmean(
            accumulator['raw_union_ratio']
        ),
        'raw_union_ratio_p95': percentile(
            accumulator['raw_union_ratio'], 0.95
        ),
        'rerank_ratio_mean': statistics.fmean(accumulator['rerank_ratio']),
        'rerank_ratio_p95': percentile(accumulator['rerank_ratio'], 0.95),
    }


def add_reference_row(
    rankings: Sequence[Sequence[str]],
    query_ids: Sequence[str],
    qrels: Mapping[str, dict[str, float]],
    dense: Sequence[Sequence[str]],
) -> dict[str, Any]:
    accumulator = empty_accumulator()
    for query_id, ranking, dense_row in zip(
        query_ids, rankings, dense, strict=True
    ):
        qrel = qrels[query_id]
        record(
            accumulator,
            ranking=ranking,
            touched=set(ranking),
            dense=dense_row,
            qrel=qrel,
            posting_reads=0,
            raw_union=len(ranking),
            reranked=len(ranking),
            doc_count=max(len(ranking), 1),
        )
    return summarize(accumulator)


def index_storage(index: CoordinateIndex) -> dict[str, float]:
    active_values = int(np.count_nonzero(index.doc_active))
    posting_edges = sum(len(rows) for rows in index.postings.values())
    active_bytes = active_values * 6
    posting_bytes = posting_edges * 8
    total = (
        active_bytes
        + posting_bytes
        + index.doc_sketch.logical_bytes
        + index.projection.nbytes
    )
    return {
        'active_values': float(active_values),
        'posting_edges': float(posting_edges),
        'active_bytes': float(active_bytes),
        'posting_bytes': float(posting_bytes),
        'sketch_bytes': float(index.doc_sketch.logical_bytes),
        'projection_bytes': float(index.projection.nbytes),
        'total_bytes': float(total),
        'bytes_per_document': float(total) / len(index.doc_ids),
    }


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    encoder: Any,
    device: torch.device,
    budgets: Sequence[float],
) -> dict[str, Any]:
    dataset_root = args.data_root / dataset
    reference_root = args.reference_root / dataset
    documents = list(
        iter_text_rows(dataset_root / 'documents.jsonl', allow_empty=True)
    )
    query_rows = list(iter_text_rows(dataset_root / 'queries.jsonl'))
    qrels = load_qrels(reference_root / 'quality_qrels.json', dataset)
    queries = [row for row in query_rows if row.row_id in qrels]
    reference_bm25 = load_rankings(
        reference_root / 'bm25_rankings.jsonl', dataset
    )
    log(f'encoding dataset={dataset} docs={len(documents)} queries={len(queries)}')
    doc_matrix = encode_dense_rows(
        documents,
        kind='document',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        query_prefix=args.query_prefix,
    )
    query_matrix = encode_dense_rows(
        queries,
        kind='query',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=args.batch_size,
        max_length=args.query_max_length,
        query_prefix=args.query_prefix,
    )
    doc_ids = [row.row_id for row in documents]
    query_ids = [row.row_id for row in queries]
    dense = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    rotation = document_rotation(doc_matrix)
    rotated_docs = doc_matrix @ rotation
    rotated_queries = query_matrix @ rotation
    index = build_index(
        doc_ids,
        rotated_docs,
        active=args.document_active,
        sketch_dims=args.sketch_dims,
    )
    query_sparse = topk_sparse(rotated_queries, args.query_active)
    variants = {
        'exact_bge_dense': empty_accumulator(),
        'reference_bm25': empty_accumulator(),
        'historical_sparse': empty_accumulator(),
        'historical_dense_upper': empty_accumulator(),
        'historical_tail256_int8': empty_accumulator(),
    }
    for budget in budgets:
        suffix = f'b{int(round(budget * 100)):02d}'
        variants[f'{suffix}_sparse'] = empty_accumulator()
        variants[f'{suffix}_dense_upper'] = empty_accumulator()
        variants[f'{suffix}_tail256_int8'] = empty_accumulator()
    doc_count = len(documents)
    historical_selection = max(
        100, int(math.ceil(doc_count * args.historical_budget))
    )
    for query_index, (query_id, dense_row) in enumerate(
        zip(query_ids, dense, strict=True)
    ):
        qrel = qrels[query_id]
        exact_scores = doc_matrix @ query_matrix[query_index]
        record(
            variants['exact_bge_dense'],
            ranking=dense_row,
            touched=set(dense_row),
            dense=dense_row,
            qrel=qrel,
            posting_reads=doc_count,
            raw_union=doc_count,
            reranked=doc_count,
            doc_count=doc_count,
        )
        bm25_row = reference_bm25[query_id]
        record(
            variants['reference_bm25'],
            ranking=bm25_row,
            touched=set(bm25_row),
            dense=dense_row,
            qrel=qrel,
            posting_reads=0,
            raw_union=len(bm25_row),
            reranked=len(bm25_row),
            doc_count=doc_count,
        )
        selected, sparse_scores, reads, raw_union = historical_candidates(
            index,
            query_sparse[query_index],
            prefix=args.historical_prefix,
            selection=historical_selection,
        )
        historical_rows = {
            'historical_sparse': sparse_scores,
            'historical_dense_upper': exact_scores[selected],
            'historical_tail256_int8': tail_scores(
                index, selected, rotated_queries[query_index]
            ),
        }
        for name, scores in historical_rows.items():
            ranking = ordered_ids(
                doc_ids, selected, scores, limit=args.candidate_k
            )
            record(
                variants[name],
                ranking=ranking,
                touched={doc_ids[int(value)] for value in selected},
                dense=dense_row,
                qrel=qrel,
                posting_reads=reads,
                raw_union=raw_union,
                reranked=len(selected),
                doc_count=doc_count,
            )
        for budget in budgets:
            suffix = f'b{int(round(budget * 100)):02d}'
            edge_budget = max(100, int(math.ceil(doc_count * budget)))
            candidates, sparse_scores, reads = budgeted_candidates(
                index,
                query_sparse[query_index],
                edge_budget=edge_budget,
            )
            candidate_rows = {
                f'{suffix}_sparse': sparse_scores,
                f'{suffix}_dense_upper': exact_scores[candidates],
                f'{suffix}_tail256_int8': tail_scores(
                    index, candidates, rotated_queries[query_index]
                ),
            }
            touched = {doc_ids[int(value)] for value in candidates}
            for name, scores in candidate_rows.items():
                ranking = ordered_ids(
                    doc_ids, candidates, scores, limit=args.candidate_k
                )
                record(
                    variants[name],
                    ranking=ranking,
                    touched=touched,
                    dense=dense_row,
                    qrel=qrel,
                    posting_reads=reads,
                    raw_union=len(candidates),
                    reranked=len(candidates),
                    doc_count=doc_count,
                )
    return {
        'dataset': dataset,
        'documents': doc_count,
        'queries': len(queries),
        'index_storage': index_storage(index),
        'variants': {name: summarize(value) for name, value in variants.items()},
    }


def ratio_at_least(value: float, baseline: float, floor: float) -> bool:
    if baseline <= 0.0:
        return value >= baseline
    return value >= floor * baseline


def gate_results(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    passes = 0
    no_catastrophic_regression = True
    for dataset in datasets:
        variants = dataset['variants']
        dense = variants['exact_bge_dense']['quality']
        upper = variants['b15_dense_upper']
        tail = variants['b15_tail256_int8']
        quality = tail['quality']
        recall_pass = ratio_at_least(
            quality['recall_at_100'], dense['recall_at_100'], 0.95
        )
        ndcg_pass = ratio_at_least(
            quality['ndcg_at_10'], dense['ndcg_at_10'], 0.95
        )
        cub_pass = ratio_at_least(
            quality['candidate_upper_bound'],
            dense['candidate_upper_bound'],
            0.95,
        )
        admission_pass = upper['dense_overlap_at_100'] >= 0.90
        cost_pass = (
            tail['posting_read_ratio_mean'] <= 0.151
            and tail['raw_union_ratio_mean'] <= 0.151
        )
        passed = all(
            (recall_pass, ndcg_pass, cub_pass, admission_pass, cost_pass)
        )
        passes += int(passed)
        row_safe = (
            ratio_at_least(
                quality['recall_at_100'], dense['recall_at_100'], 0.90
            )
            and ratio_at_least(
                quality['ndcg_at_10'], dense['ndcg_at_10'], 0.90
            )
        )
        no_catastrophic_regression &= row_safe
        rows.append(
            {
                'dataset': dataset['dataset'],
                'recall_pass': recall_pass,
                'ndcg_pass': ndcg_pass,
                'candidate_upper_bound_pass': cub_pass,
                'admission_overlap_pass': admission_pass,
                'cost_pass': cost_pass,
                'row_safe': row_safe,
                'pass': passed,
            }
        )
    scale = passes >= 2 and no_catastrophic_regression
    return {
        'dataset_passes': passes,
        'no_catastrophic_regression': no_catastrophic_regression,
        'scale_authorized': scale,
        'datasets': rows,
    }


def macro_rows(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    names = datasets[0]['variants']
    output = {}
    for name in names:
        rows = [dataset['variants'][name] for dataset in datasets]
        output[name] = {
            'quality': mean_fields([row['quality'] for row in rows]),
            'dense_overlap_at_10': statistics.fmean(
                row['dense_overlap_at_10'] for row in rows
            ),
            'dense_overlap_at_100': statistics.fmean(
                row['dense_overlap_at_100'] for row in rows
            ),
            'posting_read_ratio_mean': statistics.fmean(
                row['posting_read_ratio_mean'] for row in rows
            ),
            'raw_union_ratio_mean': statistics.fmean(
                row['raw_union_ratio_mean'] for row in rows
            ),
            'rerank_ratio_mean': statistics.fmean(
                row['rerank_ratio_mean'] for row in rows
            ),
        }
    return output


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1541 Pooled-Dense Posting Capacity Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Gate',
        '',
        f"- Dataset passes: `{payload['gate']['dataset_passes']}/3`",
        f"- Scale authorized: `{payload['gate']['scale_authorized']}`",
        '',
        '## Primary 15% Surface',
        '',
        '| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Reads | Union | Rerank |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        for source in (
            'exact_bge_dense',
            'reference_bm25',
            'b15_dense_upper',
            'b15_tail256_int8',
            'historical_tail256_int8',
        ):
            row = dataset['variants'][source]
            quality = row['quality']
            lines.append(
                f"| {dataset['dataset']} | {source} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['posting_read_ratio_mean']:.6f} | "
                f"{row['raw_union_ratio_mean']:.6f} | "
                f"{row['rerank_ratio_mean']:.6f} |"
            )
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            payload['interpretation'],
            '',
            'The historical row is a representation ceiling only. Its raw',
            'posting union is not hidden behind the 8% post-selection cap.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    budgets = parse_float_csv(args.budgets)
    if 0.15 not in budgets:
        raise ValueError('the predeclared gate requires a 0.15 budget')
    device = resolve_device(args.device)
    task = init_clearml(args)
    tokenizer, encoder = load_encoder(args.model_path, device)
    datasets = []
    for dataset in [value.strip() for value in args.datasets.split(',') if value.strip()]:
        datasets.append(
            evaluate_dataset(
                dataset,
                args=args,
                tokenizer=tokenizer,
                encoder=encoder,
                device=device,
                budgets=budgets,
            )
        )
    gate = gate_results(datasets)
    if gate['scale_authorized']:
        decision = 'pass_to_native_lexical_semantic_unified_test'
        interpretation = (
            'The deterministic pooled-dense posting source passed both the '
            'quality and exact traversal gates. The next experiment may add '
            'fixed lexical BM25 evidence in the same native index.'
        )
    else:
        decision = 'stop_pooled_coordinate_source_at_capacity_audit'
        interpretation = (
            'The deterministic source did not preserve enough exact BGE '
            'retrieval quality under an honest 15% traversal budget. Do not '
            'train a projection on this source; use the admission, tail, and '
            'historical rows to identify the failed structural component.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only',
        'datasets': datasets,
        'macro': macro_rows(datasets),
        'gate': gate,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1541-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
