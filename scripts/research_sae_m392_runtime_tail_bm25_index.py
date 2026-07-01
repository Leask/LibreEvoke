#!/usr/bin/env python3
"""M392 runtime tail-sketch index and BM25 unified-posting test.

This script turns the M386/M390 matrix experiment into an index-shaped
prototype:

- signed dense-coordinate postings provide candidate admission;
- a compact per-document joint-PCA tail sketch restores dense tail signal;
- optional BM25 postings are built from the same local corpus text and tested
  as a unified lexical+dense posting source.

The BM25 fusion variants are fixed, qrels-free policies. Qrels are used only
for final metric reporting.
"""

from __future__ import annotations

import argparse
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_common import ensure_dir, write_json
from research_sae_m367_beir15_coordinate_posting_eval import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    EmbeddingRow,
    average_metric_payloads,
    evaluate_rankings,
    load_embedding_rows,
    ranking_overlap,
)
from research_sae_m371_neural_posting_transcoder import (
    build_contexts,
    dense_rerank_rows,
    macro_rows as base_macro_rows,
    mean,
    parse_csv,
    rows_from_scores,
    select_budget,
)
from research_sae_m379_tail_sketch_dense_preservation import (
    dense_tail_components,
    projection_matrices,
    split_query_indices,
)


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m392-runtime-tail-bm25-index')
DEFAULT_SKETCH_DIMS = '192,256'
TOKEN_RE = re.compile(r'[a-z0-9]+')


@dataclass
class QuantizedSketch:
    mode: str
    values: np.ndarray
    scales: np.ndarray | None
    logical_bytes: int

    def rows_dot(self, rows: np.ndarray, query: np.ndarray) -> np.ndarray:
        if len(rows) == 0:
            return np.empty((0,), dtype=np.float32)
        selected = self.values[rows]
        if self.mode == 'none':
            return selected.astype(np.float32, copy=False) @ query
        if self.mode == 'fp16':
            return selected.astype(np.float32) @ query
        if self.scales is None:
            raise ValueError('quantized sketch is missing scales')
        dequantized = selected.astype(np.float32) * self.scales[None, :]
        return dequantized @ query


@dataclass
class RuntimeTailIndex:
    doc_ids: Sequence[str]
    doc_sparse: np.ndarray
    doc_active: np.ndarray
    doc_sketch: QuantizedSketch
    projection: np.ndarray
    postings: dict[tuple[int, int], list[tuple[int, float, int]]]
    active_dims: int
    prefix: int

    def candidate_scores(
        self,
        query_sparse: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        dims = np.flatnonzero(query_sparse)
        if len(dims) == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
            )
        candidates: set[int] = set()
        for dim in dims.tolist():
            query_value = float(query_sparse[int(dim)])
            sign = 1 if query_value >= 0.0 else -1
            for doc_index, _value, _rank in self.postings.get(
                (int(dim), sign),
                [],
            )[:self.prefix]:
                candidates.add(int(doc_index))
        if not candidates:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
            )
        doc_indices = np.asarray(sorted(candidates), dtype=np.int64)
        scores = self.doc_sparse[doc_indices] @ query_sparse
        return doc_indices, scores.astype(np.float32)

    def dense_tail_scores(
        self,
        doc_indices: np.ndarray,
        query_full: np.ndarray,
    ) -> np.ndarray:
        if len(doc_indices) == 0:
            return np.empty((0,), dtype=np.float32)
        active_scores = self.doc_active[doc_indices] @ query_full
        query_sketch = query_full @ self.projection
        sketch_scores = self.doc_sketch.rows_dot(doc_indices, query_sketch)
        return (active_scores + sketch_scores).astype(np.float32)


@dataclass
class BM25Index:
    doc_ids: Sequence[str]
    postings: dict[str, list[tuple[int, int]]]
    doc_lengths: np.ndarray
    idf: dict[str, float]
    avg_doc_length: float
    k1: float
    b: float

    def score_query(self, query_text: str) -> np.ndarray:
        tokens = tokenize(query_text)
        scores = np.zeros((len(self.doc_ids),), dtype=np.float32)
        if not tokens:
            return scores
        query_counts = Counter(tokens)
        for term, query_tf in query_counts.items():
            rows = self.postings.get(term)
            if not rows:
                continue
            idf = self.idf.get(term, 0.0)
            for doc_index, term_freq in rows:
                doc_len = float(self.doc_lengths[int(doc_index)])
                denom = (
                    term_freq
                    + self.k1
                    * (
                        1.0
                        - self.b
                        + self.b * doc_len / self.avg_doc_length
                    )
                )
                term_score = idf * (
                    term_freq * (self.k1 + 1.0) / max(denom, 1.0e-12)
                )
                scores[int(doc_index)] += float(query_tf) * term_score
        return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate runtime tail-sketch and BM25 unified postings.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', default=DEFAULT_SKETCH_DIMS)
    parser.add_argument(
        '--doc-sketch-quantization',
        choices=('none', 'fp16', 'int8', 'int4'),
        default='int8',
    )
    parser.add_argument('--budget', type=float, default=0.10)
    parser.add_argument('--bm25-budget', type=float, default=0.10)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--fusion-depth', type=int, default=1000)
    parser.add_argument(
        '--blend-alphas',
        default='0.05,0.10,0.20,0.35,0.50',
        help='BM25 weights for qrels-free z-score score blending.',
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=392)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument(
        '--skip-bm25',
        action='store_true',
        help='Run only dense-tail runtime parity rows.',
    )
    parser.add_argument(
        '--report-name',
        default='m392_runtime_tail_bm25_index.md',
    )
    parser.add_argument(
        '--json-name',
        default='m392_runtime_tail_bm25_index.json',
    )
    return parser.parse_args()


def parse_int_csv(raw: str) -> list[int]:
    values = sorted({int(item) for item in parse_csv(raw)})
    if not values:
        raise ValueError('integer csv must not be empty')
    return values


def parse_float_csv(raw: str) -> list[float]:
    values = sorted({float(item) for item in parse_csv(raw)})
    if not values:
        raise ValueError('float csv must not be empty')
    return values


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def top_indices(scores: np.ndarray, *, top_k: int) -> np.ndarray:
    limit = min(int(top_k), int(scores.shape[0]))
    if limit <= 0:
        return np.empty((0,), dtype=np.int64)
    if limit == scores.shape[0]:
        candidates = np.arange(scores.shape[0])
    else:
        candidates = np.argpartition(-scores, limit - 1)[:limit]
    return np.asarray(
        sorted(
            (int(index) for index in candidates.tolist()),
            key=lambda index: (-float(scores[index]), index),
        ),
        dtype=np.int64,
    )


def quantize_sketch(matrix: np.ndarray, *, mode: str) -> QuantizedSketch:
    if mode == 'none':
        values = matrix.astype(np.float32, copy=False)
        return QuantizedSketch(
            mode=mode,
            values=values,
            scales=None,
            logical_bytes=int(values.nbytes),
        )
    if mode == 'fp16':
        values = matrix.astype(np.float16)
        return QuantizedSketch(
            mode=mode,
            values=values,
            scales=None,
            logical_bytes=int(values.nbytes),
        )
    if mode == 'int8':
        values, scales = symmetric_quantize(matrix, qmax=127.0)
        return QuantizedSketch(
            mode=mode,
            values=values.astype(np.int8),
            scales=scales,
            logical_bytes=int(values.size + scales.nbytes),
        )
    if mode == 'int4':
        values, scales = symmetric_quantize(matrix, qmax=7.0)
        logical_bytes = int(math.ceil(values.size / 2.0) + scales.nbytes)
        return QuantizedSketch(
            mode=mode,
            values=values.astype(np.int8),
            scales=scales,
            logical_bytes=logical_bytes,
        )
    raise ValueError(f'unknown quantization mode: {mode}')


def symmetric_quantize(
    matrix: np.ndarray,
    *,
    qmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    scales = np.max(np.abs(matrix), axis=0).astype(np.float32) / float(qmax)
    scales[scales <= 1.0e-12] = 1.0
    values = np.clip(np.round(matrix / scales[None, :]), -qmax, qmax)
    return values.astype(np.int8), scales.astype(np.float32)


def load_text_rows(
    *,
    data_root: Path,
    dataset: str,
) -> tuple[list[EmbeddingRow], list[EmbeddingRow]]:
    dataset_dir = data_root / dataset
    return (
        load_embedding_rows(dataset_dir / 'documents.jsonl'),
        load_embedding_rows(dataset_dir / 'queries.jsonl'),
    )


def build_bm25_index(
    *,
    documents: Sequence[EmbeddingRow],
    k1: float,
    b: float,
) -> BM25Index:
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_lengths = np.zeros((len(documents),), dtype=np.float32)
    for doc_index, row in enumerate(documents):
        counts = Counter(tokenize(row.text))
        doc_lengths[doc_index] = float(sum(counts.values()))
        for term, term_freq in counts.items():
            postings[term].append((int(doc_index), int(term_freq)))
    avg_doc_length = float(np.mean(doc_lengths)) if len(doc_lengths) else 1.0
    avg_doc_length = max(avg_doc_length, 1.0)
    doc_count = float(max(len(documents), 1))
    idf = {
        term: math.log1p((doc_count - len(rows) + 0.5) / (len(rows) + 0.5))
        for term, rows in postings.items()
    }
    return BM25Index(
        doc_ids=[row.row_id for row in documents],
        postings=dict(postings),
        doc_lengths=doc_lengths,
        idf=idf,
        avg_doc_length=avg_doc_length,
        k1=float(k1),
        b=float(b),
    )


def rows_from_selected(
    *,
    doc_ids: Sequence[str],
    doc_indices: np.ndarray,
    scores: np.ndarray,
    top_k: int,
) -> list[tuple[str, float]]:
    if len(doc_indices) == 0:
        return []
    order = np.argsort(-scores, kind='mergesort')[:top_k]
    return [
        (doc_ids[int(doc_indices[int(index)])], float(scores[int(index)]))
        for index in order.tolist()
    ]


def rows_from_global_scores(
    *,
    doc_ids: Sequence[str],
    scores: np.ndarray,
    top_k: int,
) -> list[tuple[str, float]]:
    indices = top_indices(scores, top_k=top_k)
    return [(doc_ids[int(index)], float(scores[int(index)])) for index in indices]


def rrf_from_rankings(
    rankings: Sequence[Sequence[int]],
    *,
    k: float = 60.0,
) -> dict[int, float]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_index in enumerate(ranking, start=1):
            scores[int(doc_index)] += 1.0 / (k + float(rank))
    return dict(scores)


def rows_from_rrf(
    *,
    doc_ids: Sequence[str],
    rrf_scores: dict[int, float],
    top_k: int,
) -> list[tuple[str, float]]:
    ordered = sorted(
        rrf_scores,
        key=lambda doc_index: (-rrf_scores[int(doc_index)], int(doc_index)),
    )[:top_k]
    return [(doc_ids[int(doc_index)], float(rrf_scores[int(doc_index)]))
            for doc_index in ordered]


def zscore(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values.astype(np.float32)
    mean_value = float(np.mean(values))
    std_value = float(np.std(values))
    if std_value <= 1.0e-12:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - mean_value) / std_value).astype(np.float32)


def build_runtime_index(
    *,
    context: Any,
    components: dict[str, np.ndarray],
    projection: np.ndarray,
    quantization: str,
    prefix: int,
) -> RuntimeTailIndex:
    doc_sketch = quantize_sketch(
        components['doc_tail'] @ projection,
        mode=quantization,
    )
    return RuntimeTailIndex(
        doc_ids=context.doc_ids,
        doc_sparse=context.doc_sparse,
        doc_active=components['doc_active'],
        doc_sketch=doc_sketch,
        projection=projection.astype(np.float32, copy=False),
        postings=context.postings,
        active_dims=int(context.active_dims),
        prefix=int(prefix),
    )


def estimate_storage(
    *,
    index: RuntimeTailIndex,
    doc_count: int,
    sketch_dims: int,
) -> dict[str, float]:
    active_values = int(np.count_nonzero(index.doc_active))
    active_bytes = active_values * 6
    posting_edges = sum(len(rows) for rows in index.postings.values())
    posting_bytes = posting_edges * 8
    projection_bytes = int(index.projection.nbytes)
    sketch_bytes = int(index.doc_sketch.logical_bytes)
    total_bytes = active_bytes + posting_bytes + projection_bytes + sketch_bytes
    return {
        'active_values': float(active_values),
        'posting_edges': float(posting_edges),
        'sketch_dims': float(sketch_dims),
        'active_bytes': float(active_bytes),
        'posting_bytes': float(posting_bytes),
        'projection_bytes': float(projection_bytes),
        'sketch_bytes': float(sketch_bytes),
        'total_bytes': float(total_bytes),
        'bytes_per_doc': float(total_bytes) / float(max(doc_count, 1)),
    }


def evaluate_dataset(
    *,
    context: Any,
    args: argparse.Namespace,
    sketch_dims_values: Sequence[int],
) -> list[dict[str, Any]]:
    print(f'[m392] evaluating {context.dataset}', flush=True)
    documents, queries = load_text_rows(
        data_root=args.data_root,
        dataset=context.dataset,
    )
    query_text = {row.row_id: row.text for row in queries}
    bm25 = None
    if not args.skip_bm25:
        bm25 = build_bm25_index(
            documents=documents,
            k1=args.bm25_k1,
            b=args.bm25_b,
        )

    components = dense_tail_components(
        context=context,
        active_dims=context.active_dims,
    )
    dataset_seed = args.seed + sum(ord(char) for char in context.dataset)
    rng = np.random.default_rng(dataset_seed)
    projection_query_indices, eval_query_indices = split_query_indices(
        query_count=len(context.query_ids),
        fraction=args.projection_query_fraction,
        rng=rng,
    )
    eval_query_ids = {
        context.query_ids[int(index)]
        for index in eval_query_indices.tolist()
    }
    eval_qrels = {
        query_id: values
        for query_id, values in context.qrels.items()
        if query_id in eval_query_ids
    }
    eval_dense_rankings = {
        query_id: rows
        for query_id, rows in context.dense_rankings.items()
        if query_id in eval_query_ids
    }

    projections = projection_matrices(
        input_dims=context.doc_matrix.shape[1],
        sketch_dims_values=sketch_dims_values,
        rng=rng,
        mode='joint_pca',
        doc_tail=components['doc_tail'],
        query_full=components['query_full'][projection_query_indices],
    )
    indexes = {
        sketch_dims: build_runtime_index(
            context=context,
            components=components,
            projection=projection,
            quantization=args.doc_sketch_quantization,
            prefix=args.prefix,
        )
        for sketch_dims, projection in projections.items()
    }

    dense_metrics = evaluate_rankings(
        eval_dense_rankings,
        eval_qrels,
        top_k=args.top_k,
    )
    rows = [dense_row(context=context, metrics=dense_metrics)]
    blend_alphas = parse_float_csv(args.blend_alphas)
    runtime_payloads = build_payloads(
        sketch_dims_values,
        include_bm25=not args.skip_bm25,
        blend_alphas=blend_alphas,
    )
    storage_by_sketch = {
        sketch_dims: estimate_storage(
            index=index,
            doc_count=len(context.doc_ids),
            sketch_dims=sketch_dims,
        )
        for sketch_dims, index in indexes.items()
    }

    dense_budget_docs = max(
        args.top_k,
        int(math.ceil(len(context.doc_ids) * args.budget)),
    )
    bm25_budget_docs = max(
        args.top_k,
        int(math.ceil(len(context.doc_ids) * args.bm25_budget)),
    )
    primary_sketch = max(sketch_dims_values)
    primary_index = indexes[primary_sketch]

    for query_index in eval_query_indices.tolist():
        query_id = context.query_ids[int(query_index)]
        query_full = components['query_full'][int(query_index)]
        query_sparse = context.query_sparse[int(query_index)]
        doc_indices, sparse_scores = primary_index.candidate_scores(query_sparse)
        selected = select_budget(doc_indices, sparse_scores, dense_budget_docs)
        add_sparse_payload(
            runtime_payloads['m392_sparse_runtime'],
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            doc_indices=doc_indices,
            selected=selected,
            sparse_scores=sparse_scores,
            top_k=args.top_k,
        )
        upper_scores = context.doc_matrix[selected] @ context.query_matrix[int(query_index)]
        add_selected_payload(
            runtime_payloads['m392_dense_tail_upper'],
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            selected=selected,
            scores=upper_scores,
            top_k=args.top_k,
        )

        tail_rankings_by_sketch: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for sketch_dims, index in indexes.items():
            tail_scores = index.dense_tail_scores(selected, query_full)
            tail_rankings_by_sketch[sketch_dims] = (selected, tail_scores)
            add_selected_payload(
                runtime_payloads[f'm392_runtime_tail_{sketch_dims}'],
                context=context,
                query_index=int(query_index),
                query_id=query_id,
                selected=selected,
                scores=tail_scores,
                top_k=args.top_k,
            )

        if args.skip_bm25 or bm25 is None:
            continue
        bm25_scores = bm25.score_query(query_text.get(query_id, ''))
        bm25_selected = top_indices(bm25_scores, top_k=bm25_budget_docs)
        add_global_payload(
            runtime_payloads['m392_bm25'],
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            scores=bm25_scores,
            top_k=args.top_k,
            touched=len(bm25_selected),
        )
        union = np.asarray(
            sorted(set(selected.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        union_tail_scores = primary_index.dense_tail_scores(union, query_full)
        add_selected_payload(
            runtime_payloads['m392_bm25_tail_union_rerank'],
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            selected=union,
            scores=union_tail_scores,
            top_k=args.top_k,
        )
        add_rrf_payloads(
            payloads=runtime_payloads,
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            dense_selected=selected,
            dense_scores=tail_rankings_by_sketch[primary_sketch][1],
            union=union,
            union_tail_scores=union_tail_scores,
            bm25_scores=bm25_scores,
            top_k=args.top_k,
            fusion_depth=args.fusion_depth,
        )
        add_blend_payloads(
            payloads=runtime_payloads,
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            union=union,
            union_tail_scores=union_tail_scores,
            bm25_scores=bm25_scores,
            blend_alphas=blend_alphas,
            top_k=args.top_k,
        )

    for source, payload in runtime_payloads.items():
        row = eval_row(
            source=source,
            context=context,
            payload=payload,
            qrels=eval_qrels,
            dense_rankings=eval_dense_rankings,
            args=args,
        )
        if source.startswith('m392_runtime_tail_'):
            sketch_dims = int(source.rsplit('_', maxsplit=1)[-1])
            row['sketch_dims'] = sketch_dims
            row['storage'] = storage_by_sketch[sketch_dims]
        elif source in {
            'm392_bm25_tail_union_rerank',
            'm392_bm25_tail_rrf',
            'm392_bm25_tail_union_rrf',
        } or source.startswith('m392_bm25_tail_union_zblend_'):
            row['sketch_dims'] = primary_sketch
            row['storage'] = storage_by_sketch[primary_sketch]
        else:
            row['sketch_dims'] = 0
        rows.append(row)
    return rows


def build_payloads(
    sketch_dims_values: Sequence[int],
    *,
    include_bm25: bool,
    blend_alphas: Sequence[float],
) -> dict[str, dict[str, Any]]:
    sources = [
        'm392_sparse_runtime',
        'm392_dense_tail_upper',
        *[f'm392_runtime_tail_{value}' for value in sketch_dims_values],
    ]
    if include_bm25:
        sources.extend([
            'm392_bm25',
            'm392_bm25_dense_exact_rrf',
            'm392_bm25_tail_rerank_rrf',
            'm392_bm25_tail_union_rerank',
            'm392_bm25_tail_union_rrf',
        ])
        for alpha in blend_alphas:
            suffix = alpha_suffix(alpha)
            sources.extend([
                f'm392_bm25_dense_exact_zblend_{suffix}',
                f'm392_bm25_tail_union_zblend_{suffix}',
            ])
    return {
        source: {'rankings': {}, 'dense': {}, 'touched': []}
        for source in sources
    }
def alpha_suffix(alpha: float) -> str:
    return f'a{int(round(alpha * 100)):03d}'


def dense_row(*, context: Any, metrics: dict[str, float]) -> dict[str, Any]:
    return {
        'dataset': context.dataset,
        'source': 'dense_exact',
        'rotation': 'dense_exact',
        'active_dims': int(context.doc_matrix.shape[1]),
        'budget_ratio': 1.0,
        'sketch_dims': int(context.doc_matrix.shape[1]),
        'metrics': metrics,
        'dense_rerank_metrics': metrics,
        'dense_overlap@10': 1.0,
        'dense_overlap@100': 1.0,
        'dense_rerank_overlap@10': 1.0,
        'dense_rerank_overlap@100': 1.0,
        'fanout': {'mean_touched_ratio': 1.0},
    }


def add_sparse_payload(
    payload: dict[str, Any],
    *,
    context: Any,
    query_index: int,
    query_id: str,
    doc_indices: np.ndarray,
    selected: np.ndarray,
    sparse_scores: np.ndarray,
    top_k: int,
) -> None:
    payload['rankings'][query_id] = rows_from_scores(
        doc_ids=context.doc_ids,
        doc_indices=selected,
        scores=sparse_scores,
        original_doc_indices=doc_indices,
        top_k=top_k,
    )
    payload['dense'][query_id] = dense_rerank_rows(
        context=context,
        query_index=query_index,
        doc_indices=selected,
        top_k=top_k,
    )
    payload['touched'].append(len(selected))


def add_selected_payload(
    payload: dict[str, Any],
    *,
    context: Any,
    query_index: int,
    query_id: str,
    selected: np.ndarray,
    scores: np.ndarray,
    top_k: int,
) -> None:
    payload['rankings'][query_id] = rows_from_selected(
        doc_ids=context.doc_ids,
        doc_indices=selected,
        scores=scores,
        top_k=top_k,
    )
    payload['dense'][query_id] = dense_rerank_rows(
        context=context,
        query_index=query_index,
        doc_indices=selected,
        top_k=top_k,
    )
    payload['touched'].append(len(selected))


def add_global_payload(
    payload: dict[str, Any],
    *,
    context: Any,
    query_index: int,
    query_id: str,
    scores: np.ndarray,
    top_k: int,
    touched: int,
) -> None:
    payload['rankings'][query_id] = rows_from_global_scores(
        doc_ids=context.doc_ids,
        scores=scores,
        top_k=top_k,
    )
    selected = top_indices(scores, top_k=max(top_k, touched))
    payload['dense'][query_id] = dense_rerank_rows(
        context=context,
        query_index=query_index,
        doc_indices=selected,
        top_k=top_k,
    )
    payload['touched'].append(int(touched))


def add_rrf_payloads(
    *,
    payloads: dict[str, dict[str, Any]],
    context: Any,
    query_index: int,
    query_id: str,
    dense_selected: np.ndarray,
    dense_scores: np.ndarray,
    union: np.ndarray,
    union_tail_scores: np.ndarray,
    bm25_scores: np.ndarray,
    top_k: int,
    fusion_depth: int,
) -> None:
    dense_tail_order = dense_selected[
        np.argsort(-dense_scores, kind='mergesort')
    ][:fusion_depth]
    bm25_order = top_indices(bm25_scores, top_k=fusion_depth)
    dense_exact_order = top_indices(
        context.doc_matrix @ context.query_matrix[int(query_index)],
        top_k=fusion_depth,
    )
    union_tail_order = union[
        np.argsort(-union_tail_scores, kind='mergesort')
    ][:fusion_depth]

    add_rrf_payload(
        payloads['m392_bm25_dense_exact_rrf'],
        context=context,
        query_index=query_index,
        query_id=query_id,
        rankings=(dense_exact_order, bm25_order),
        touched=len(context.doc_ids),
        top_k=top_k,
    )
    add_rrf_payload(
        payloads['m392_bm25_tail_rerank_rrf'],
        context=context,
        query_index=query_index,
        query_id=query_id,
        rankings=(dense_tail_order, bm25_order),
        touched=len(set(dense_selected.tolist()) | set(bm25_order.tolist())),
        top_k=top_k,
    )
    add_rrf_payload(
        payloads['m392_bm25_tail_union_rrf'],
        context=context,
        query_index=query_index,
        query_id=query_id,
        rankings=(union_tail_order, bm25_order),
        touched=len(union),
        top_k=top_k,
    )


def add_blend_payloads(
    *,
    payloads: dict[str, dict[str, Any]],
    context: Any,
    query_index: int,
    query_id: str,
    union: np.ndarray,
    union_tail_scores: np.ndarray,
    bm25_scores: np.ndarray,
    blend_alphas: Sequence[float],
    top_k: int,
) -> None:
    dense_scores = context.doc_matrix @ context.query_matrix[int(query_index)]
    dense_z = zscore(dense_scores)
    bm25_z = zscore(bm25_scores)
    union_tail_z = zscore(union_tail_scores)
    union_bm25_z = zscore(bm25_scores[union])
    for alpha in blend_alphas:
        suffix = alpha_suffix(alpha)
        dense_blend = (1.0 - alpha) * dense_z + alpha * bm25_z
        add_global_payload(
            payloads[f'm392_bm25_dense_exact_zblend_{suffix}'],
            context=context,
            query_index=query_index,
            query_id=query_id,
            scores=dense_blend.astype(np.float32),
            top_k=top_k,
            touched=len(context.doc_ids),
        )
        union_blend = (1.0 - alpha) * union_tail_z + alpha * union_bm25_z
        add_selected_payload(
            payloads[f'm392_bm25_tail_union_zblend_{suffix}'],
            context=context,
            query_index=query_index,
            query_id=query_id,
            selected=union,
            scores=union_blend.astype(np.float32),
            top_k=top_k,
        )


def add_rrf_payload(
    payload: dict[str, Any],
    *,
    context: Any,
    query_index: int,
    query_id: str,
    rankings: Sequence[Sequence[int]],
    touched: int,
    top_k: int,
) -> None:
    scores = rrf_from_rankings(rankings)
    payload['rankings'][query_id] = rows_from_rrf(
        doc_ids=context.doc_ids,
        rrf_scores=scores,
        top_k=top_k,
    )
    selected = np.asarray(sorted(scores), dtype=np.int64)
    payload['dense'][query_id] = dense_rerank_rows(
        context=context,
        query_index=query_index,
        doc_indices=selected,
        top_k=top_k,
    )
    payload['touched'].append(int(touched))


def eval_row(
    *,
    source: str,
    context: Any,
    payload: dict[str, Any],
    qrels: dict[str, dict[str, float]],
    dense_rankings: dict[str, list[tuple[str, float]]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    touched = [float(value) for value in payload['touched']]
    budget_ratio = mean(touched) / float(max(len(context.doc_ids), 1))
    return {
        'dataset': context.dataset,
        'source': source,
        'rotation': context.rotation,
        'active_dims': int(context.active_dims),
        'budget_ratio': float(args.budget),
        'metrics': evaluate_rankings(
            payload['rankings'],
            qrels,
            top_k=args.top_k,
        ),
        'dense_rerank_metrics': evaluate_rankings(
            payload['dense'],
            qrels,
            top_k=args.top_k,
        ),
        'dense_overlap@10': ranking_overlap(
            payload['rankings'],
            dense_rankings,
            k=10,
        ),
        'dense_overlap@100': ranking_overlap(
            payload['rankings'],
            dense_rankings,
            k=100,
        ),
        'dense_rerank_overlap@10': ranking_overlap(
            payload['dense'],
            dense_rankings,
            k=10,
        ),
        'dense_rerank_overlap@100': ranking_overlap(
            payload['dense'],
            dense_rankings,
            k=100,
        ),
        'fanout': {
            'mean_touched_docs': mean(touched),
            'mean_touched_ratio': budget_ratio,
            'max_touched_docs': float(max(touched)) if touched else 0.0,
        },
    }


def macro_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output = base_macro_rows(rows)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[row['source']].append(row)
    for row in output:
        selected = by_source[row['source']]
        row['sketch_dims'] = int(selected[0].get('sketch_dims', 0))
        storage_rows = [item for item in selected if 'storage' in item]
        if storage_rows:
            row['storage'] = average_storage([
                item['storage'] for item in storage_rows
            ])
    return output


def average_storage(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {
        key: mean([float(row[key]) for row in rows if key in row])
        for key in keys
    }


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# II-42 M392 Runtime Tail-Sketch + BM25 Posting Report',
        '',
        'M392 validates that the joint-PCA dense-tail idea works through an '
        'index-shaped runtime path, then tests fixed BM25 posting fusion. '
        'Fusion policies do not use qrels or dataset id.',
        '',
        '## Setup',
        '',
        f"- Data root: `{payload['inputs']['data_root']}`",
        f"- Datasets: `{payload['arguments']['datasets']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Sketch dims: `{payload['arguments']['sketch_dims']}`",
        f"- Quantization: `{payload['arguments']['doc_sketch_quantization']}`",
        f"- Dense budget: {payload['arguments']['budget']:.2f}",
        f"- BM25 budget: {payload['arguments']['bm25_budget']:.2f}",
        f"- Projection query fraction: "
        f"{payload['arguments']['projection_query_fraction']:.2f}",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Macro',
        '',
        '| Source | Sketch | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense O@10 | Touch | Bytes/doc |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['macro']:
        metrics = row['metrics']
        storage = row.get('storage', {})
        bytes_per_doc = storage.get('bytes_per_doc', 0.0)
        lines.append(
            f"| {row['source']} | {row.get('sketch_dims', 0)} | "
            f"{metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
            f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} | "
            f"{bytes_per_doc:.1f} |",
        )
    lines.extend([
        '',
        '## Notes',
        '',
        '- `m392_runtime_tail_*` is the dense-only runtime parity target.',
        '- `m392_bm25_dense_exact_rrf` is the full dense+BM25 reference.',
        '- `m392_bm25_tail_union_rrf` is the closest unified-posting variant: '
        'dense-coordinate candidates plus BM25 candidates, reranked/fused '
        'without qrels-tuned weights.',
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
    started_at = time.perf_counter()
    sketch_dims_values = parse_int_csv(args.sketch_dims)
    contexts = build_contexts(
        data_root=args.data_root,
        datasets=parse_csv(args.datasets),
        rotations=['pca_doc'],
        active_dims_values=[int(args.active_dims)],
        top_k=args.top_k,
    )
    rows = []
    for context in contexts:
        rows.extend(evaluate_dataset(
            context=context,
            args=args,
            sketch_dims_values=sketch_dims_values,
        ))
    macro = macro_rows(rows)
    payload = {
        'schema': 'ii42.m392.runtime_tail_bm25_index.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'macro': macro,
        'frontier': [],
        'rows': rows,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m392] wrote {json_path}', flush=True)
    print(f'[m392] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
