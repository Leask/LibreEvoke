#!/usr/bin/env python3
"""M379 dense tail-sketch preservation.

This experiment keeps first-stage admission purely posting-based:
`pca_doc` signed-coordinate sparse postings at active-k. It then reranks the
same touched documents with a compact sketch of the dense tail omitted by the
active coordinates.

No BM25, no qrels training, no dataset id, and no learned dataset policy are
used. The question is whether restoring a small amount of dense residual
information closes the remaining ranking gap.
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
    evaluate_rankings,
    l2_normalize,
    ranking_overlap,
)
from research_sae_m371_neural_posting_transcoder import (
    apply_rotation,
    build_contexts,
    candidate_features_for_query,
    dense_rerank_rows,
    frontier_rows,
    macro_rows,
    mean,
    parse_csv,
    parse_int_csv,
    rows_from_scores,
    select_budget,
)
from research_sae_m377_query_corpus_router import dense_teacher_score


M379_OUTPUT_DIR = Path('/tmp/ii42-m379-tail-sketch-dense-preservation')
DEFAULT_SKETCH_DIMS = '0,8,16,32,64,128'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate dense residual tail sketches for posting rerank.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=M379_OUTPUT_DIR)
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--active-dims', default='128')
    parser.add_argument('--sketch-dims', default=DEFAULT_SKETCH_DIMS)
    parser.add_argument(
        '--sketch-mode',
        choices=('random', 'pca', 'query_pca', 'joint_pca'),
        default='random',
    )
    parser.add_argument(
        '--doc-sketch-quantization',
        choices=('none', 'fp16', 'int8', 'int4'),
        default='none',
    )
    parser.add_argument('--budget', type=float, default=0.10)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--projection-query-fraction', type=float, default=1.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=379)
    parser.add_argument(
        '--report-name',
        default='m379_tail_sketch_dense_preservation.md',
    )
    parser.add_argument(
        '--json-name',
        default='m379_tail_sketch_dense_preservation.json',
    )
    return parser.parse_args()


def split_query_indices(
    *,
    query_count: int,
    fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(query_count)
    if fraction >= 1.0:
        return indices, indices
    if fraction <= 0.0:
        raise ValueError('projection query fraction must be positive')
    shuffled = indices.copy()
    rng.shuffle(shuffled)
    projection_count = max(1, int(round(query_count * fraction)))
    projection_count = min(projection_count, query_count - 1)
    projection = np.asarray(sorted(shuffled[:projection_count]), dtype=np.int64)
    evaluation = np.asarray(sorted(shuffled[projection_count:]), dtype=np.int64)
    if len(evaluation) == 0:
        evaluation = projection.copy()
    return projection, evaluation


def topk_sparse_no_norm(matrix: np.ndarray, *, active_dims: int) -> np.ndarray:
    active = min(int(active_dims), matrix.shape[1])
    if active >= matrix.shape[1]:
        return matrix.copy()
    indices = np.argpartition(np.abs(matrix), -active, axis=1)[:, -active:]
    output = np.zeros_like(matrix)
    row_indices = np.arange(matrix.shape[0])[:, None]
    output[row_indices, indices] = matrix[row_indices, indices]
    return output


def projection_matrices(
    *,
    input_dims: int,
    sketch_dims_values: Sequence[int],
    rng: np.random.Generator,
    mode: str,
    doc_tail: np.ndarray,
    query_full: np.ndarray,
) -> dict[int, np.ndarray]:
    positive_dims = [int(value) for value in sketch_dims_values if value > 0]
    if not positive_dims:
        return {}
    max_dims = max(positive_dims)
    if max_dims <= 0:
        return {}
    if mode == 'random':
        scale = 1.0 / math.sqrt(float(max_dims))
        base = rng.normal(
            loc=0.0,
            scale=scale,
            size=(input_dims, max_dims),
        ).astype(np.float32)
    elif mode == 'pca':
        covariance = covariance_matrix(doc_tail)
        values, vectors = np.linalg.eigh(covariance.astype(np.float64))
        order = np.argsort(-values, kind='mergesort')[:max_dims]
        base = vectors[:, order].astype(np.float32)
    elif mode == 'query_pca':
        covariance = covariance_matrix(query_full)
        values, vectors = np.linalg.eigh(covariance.astype(np.float64))
        order = np.argsort(-values, kind='mergesort')[:max_dims]
        base = vectors[:, order].astype(np.float32)
    elif mode == 'joint_pca':
        covariance = (
            normalized_covariance(doc_tail)
            + normalized_covariance(query_full)
        )
        values, vectors = np.linalg.eigh(covariance.astype(np.float64))
        order = np.argsort(-values, kind='mergesort')[:max_dims]
        base = vectors[:, order].astype(np.float32)
    else:
        raise ValueError(f'unknown sketch mode: {mode}')
    return {
        int(sketch_dims): base[:, :int(sketch_dims)]
        for sketch_dims in sketch_dims_values
        if int(sketch_dims) > 0
    }


def covariance_matrix(matrix: np.ndarray) -> np.ndarray:
    return (matrix.T @ matrix) / float(max(len(matrix) - 1, 1))


def normalized_covariance(matrix: np.ndarray) -> np.ndarray:
    covariance = covariance_matrix(matrix)
    trace = float(np.trace(covariance))
    if trace <= 1.0e-12:
        return covariance
    return covariance / trace


def quantize_doc_sketch(matrix: np.ndarray, *, mode: str) -> np.ndarray:
    if mode == 'none':
        return matrix.astype(np.float32, copy=False)
    if mode == 'fp16':
        return matrix.astype(np.float16).astype(np.float32)
    if mode == 'int8':
        return symmetric_quantize_dequantize(matrix, qmax=127.0)
    if mode == 'int4':
        return symmetric_quantize_dequantize(matrix, qmax=7.0)
    raise ValueError(f'unknown quantization mode: {mode}')


def symmetric_quantize_dequantize(matrix: np.ndarray, *, qmax: float) -> np.ndarray:
    if matrix.size == 0:
        return matrix.astype(np.float32)
    scales = np.max(np.abs(matrix), axis=0, keepdims=True) / qmax
    scales[scales <= 1.0e-12] = 1.0
    quantized = np.clip(np.round(matrix / scales), -qmax, qmax)
    return (quantized * scales).astype(np.float32)


def rows_from_selected_scores(
    *,
    context: Any,
    selected: np.ndarray,
    scores: np.ndarray,
    top_k: int,
) -> list[tuple[str, float]]:
    if len(selected) == 0:
        return []
    order = np.argsort(-scores, kind='mergesort')[:top_k]
    return [
        (context.doc_ids[int(selected[index])], float(scores[index]))
        for index in order
    ]


def ranked_indices_from_candidate_scores(
    *,
    doc_indices: np.ndarray,
    selected: np.ndarray,
    scores: np.ndarray,
    top_k: int,
) -> list[int]:
    if len(selected) == 0:
        return []
    score_by_doc = {
        int(doc_index): float(score)
        for doc_index, score in zip(doc_indices.tolist(), scores.tolist())
    }
    ordered = sorted(
        (int(doc_index) for doc_index in selected.tolist()),
        key=lambda doc_index: (-score_by_doc[int(doc_index)], int(doc_index)),
    )
    return ordered[:top_k]


def ranked_indices_from_selected_scores(
    *,
    selected: np.ndarray,
    scores: np.ndarray,
    top_k: int,
) -> list[int]:
    if len(selected) == 0:
        return []
    order = np.argsort(-scores, kind='mergesort')[:top_k]
    return [int(selected[index]) for index in order.tolist()]


def dense_tail_components(
    *,
    context: Any,
    active_dims: int,
) -> dict[str, np.ndarray]:
    rotated_docs, rotated_queries = apply_rotation(
        context.rotation,
        doc_matrix=context.doc_matrix,
        query_matrix=context.query_matrix,
    )
    doc_active = topk_sparse_no_norm(rotated_docs, active_dims=active_dims)
    query_active = topk_sparse_no_norm(rotated_queries, active_dims=active_dims)
    return {
        'query_full': rotated_queries.astype(np.float32),
        'doc_active': doc_active.astype(np.float32),
        'query_active': query_active.astype(np.float32),
        'doc_tail': (rotated_docs - doc_active).astype(np.float32),
        'query_tail': (rotated_queries - query_active).astype(np.float32),
    }


def evaluate_dataset(
    *,
    context: Any,
    sketch_dims_values: Sequence[int],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    print(f'[m379] evaluating {context.dataset}', flush=True)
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
        mode=args.sketch_mode,
        doc_tail=components['doc_tail'],
        query_full=components['query_full'][projection_query_indices],
    )
    doc_sketches = {
        sketch_dims: quantize_doc_sketch(
            components['doc_tail'] @ projection,
            mode=args.doc_sketch_quantization,
        )
        for sketch_dims, projection in projections.items()
    }
    query_sketches = {
        sketch_dims: components['query_tail'] @ projection
        for sketch_dims, projection in projections.items()
    }
    query_full_sketches = {
        sketch_dims: components['query_full'] @ projection
        for sketch_dims, projection in projections.items()
    }

    dense_metrics = evaluate_rankings(
        eval_dense_rankings,
        eval_qrels,
        top_k=args.top_k,
    )
    rows = [{
        'dataset': context.dataset,
        'source': 'dense_exact',
        'rotation': 'dense_exact',
        'active_dims': int(context.doc_matrix.shape[1]),
        'budget_ratio': 1.0,
        'sketch_dims': int(context.doc_matrix.shape[1]),
        'metrics': dense_metrics,
        'dense_rerank_metrics': dense_metrics,
        'dense_overlap@10': 1.0,
        'dense_overlap@100': 1.0,
        'dense_rerank_overlap@10': 1.0,
        'dense_rerank_overlap@100': 1.0,
        'fanout': {'mean_touched_ratio': 1.0},
        'projection_queries': int(len(projection_query_indices)),
        'eval_queries': int(len(eval_query_indices)),
    }]

    payloads = {
        'm379_sparse_pca': {'rankings': {}, 'dense': {}, 'touched': []},
        'm379_active_unorm': {'rankings': {}, 'dense': {}, 'touched': []},
        'm379_tail_exact': {'rankings': {}, 'dense': {}, 'touched': []},
        'm379_fullq_tail_exact': {
            'rankings': {},
            'dense': {},
            'touched': [],
        },
        'm379_teacher_calibrated': {
            'rankings': {},
            'dense': {},
            'touched': [],
        },
    }
    for sketch_dims in sketch_dims_values:
        if sketch_dims <= 0:
            continue
        payloads[f'm379_tail_sketch_{sketch_dims}'] = {
            'rankings': {},
            'dense': {},
            'touched': [],
        }
        payloads[f'm379_fullq_tail_sketch_{sketch_dims}'] = {
            'rankings': {},
            'dense': {},
            'touched': [],
        }

    budget_docs = max(
        args.top_k,
        int(math.ceil(len(context.doc_ids) * args.budget)),
    )
    calibrated_source, calibration_scores = choose_teacher_calibrated_source(
        context=context,
        components=components,
        doc_sketches=doc_sketches,
        query_full_sketches=query_full_sketches,
        projection_query_indices=projection_query_indices,
        sketch_dims_values=sketch_dims_values,
        budget_docs=budget_docs,
        args=args,
    )
    calibrated_sketch_dims = sketch_dims_for_calibrated_source(
        calibrated_source,
    )
    for query_index in eval_query_indices.tolist():
        query_id = context.query_ids[int(query_index)]
        doc_indices, features = candidate_features_for_query(
            context=context,
            query_index=int(query_index),
            prefix=args.prefix,
        )
        sparse_scores = features[:, 0] if len(features) else np.empty((0,))
        selected = select_budget(doc_indices, sparse_scores, budget_docs)
        add_sparse_payload(
            payload=payloads['m379_sparse_pca'],
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            doc_indices=doc_indices,
            selected=selected,
            sparse_scores=sparse_scores,
            args=args,
        )
        if calibrated_source == 'm379_sparse_pca':
            add_sparse_payload(
                payload=payloads['m379_teacher_calibrated'],
                context=context,
                query_index=int(query_index),
                query_id=query_id,
                doc_indices=doc_indices,
                selected=selected,
                sparse_scores=sparse_scores,
                args=args,
            )
        active_scores = (
            components['doc_active'][selected]
            @ components['query_active'][query_index]
        )
        add_selected_payload(
            payload=payloads['m379_active_unorm'],
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            selected=selected,
            scores=active_scores,
            args=args,
        )
        exact_scores = (
            active_scores
            + components['doc_tail'][selected]
            @ components['query_tail'][query_index]
        )
        add_selected_payload(
            payload=payloads['m379_tail_exact'],
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            selected=selected,
            scores=exact_scores,
            args=args,
        )
        fullq_active_scores = (
            components['doc_active'][selected]
            @ components['query_full'][query_index]
        )
        fullq_exact_scores = (
            fullq_active_scores
            + components['doc_tail'][selected]
            @ components['query_full'][query_index]
        )
        add_selected_payload(
            payload=payloads['m379_fullq_tail_exact'],
            context=context,
            query_index=int(query_index),
            query_id=query_id,
            selected=selected,
            scores=fullq_exact_scores,
            args=args,
        )
        for sketch_dims in sketch_dims_values:
            if sketch_dims <= 0:
                continue
            sketch_scores = (
                active_scores
                + doc_sketches[sketch_dims][selected]
                @ query_sketches[sketch_dims][query_index]
            )
            add_selected_payload(
                payload=payloads[f'm379_tail_sketch_{sketch_dims}'],
                context=context,
                query_index=int(query_index),
                query_id=query_id,
                selected=selected,
                scores=sketch_scores,
                args=args,
            )
            fullq_sketch_scores = (
                fullq_active_scores
                + doc_sketches[sketch_dims][selected]
                @ query_full_sketches[sketch_dims][query_index]
            )
            add_selected_payload(
                payload=payloads[f'm379_fullq_tail_sketch_{sketch_dims}'],
                context=context,
                query_index=int(query_index),
                query_id=query_id,
                selected=selected,
                scores=fullq_sketch_scores,
                args=args,
            )
            if calibrated_source == f'm379_fullq_tail_sketch_{sketch_dims}':
                add_selected_payload(
                    payload=payloads['m379_teacher_calibrated'],
                    context=context,
                    query_index=int(query_index),
                    query_id=query_id,
                    selected=selected,
                    scores=fullq_sketch_scores,
                    args=args,
                )

    for source, payload in payloads.items():
        sketch_dims = sketch_dims_for_source(source, context)
        if source == 'm379_teacher_calibrated':
            sketch_dims = calibrated_sketch_dims
        rows.append(build_eval_row(
            source=source,
            dataset=context.dataset,
            context=context,
            payload=payload,
            sketch_dims=sketch_dims,
            qrels=eval_qrels,
            dense_rankings=eval_dense_rankings,
            args=args,
        ))
        if source == 'm379_teacher_calibrated':
            rows[-1]['calibrated_source'] = calibrated_source
            rows[-1]['calibration_scores'] = calibration_scores
    return rows


def choose_teacher_calibrated_source(
    *,
    context: Any,
    components: dict[str, np.ndarray],
    doc_sketches: dict[int, np.ndarray],
    query_full_sketches: dict[int, np.ndarray],
    projection_query_indices: np.ndarray,
    sketch_dims_values: Sequence[int],
    budget_docs: int,
    args: argparse.Namespace,
) -> tuple[str, dict[str, float]]:
    candidate_sources = ['m379_sparse_pca']
    candidate_sources.extend(
        f'm379_fullq_tail_sketch_{sketch_dims}'
        for sketch_dims in sketch_dims_values
        if sketch_dims > 0
    )
    scores = {source: [] for source in candidate_sources}
    for query_index in projection_query_indices.tolist():
        doc_indices, features = candidate_features_for_query(
            context=context,
            query_index=int(query_index),
            prefix=args.prefix,
        )
        if len(doc_indices) == 0:
            continue
        sparse_scores = features[:, 0]
        selected = select_budget(doc_indices, sparse_scores, budget_docs)
        dense_ranks = context.dense_rank_by_query[int(query_index)]
        sparse_ranked = ranked_indices_from_candidate_scores(
            doc_indices=doc_indices,
            selected=selected,
            scores=sparse_scores,
            top_k=args.top_k,
        )
        scores['m379_sparse_pca'].append(
            dense_teacher_score(sparse_ranked, dense_ranks, k=args.top_k),
        )
        fullq_active_scores = (
            components['doc_active'][selected]
            @ components['query_full'][int(query_index)]
        )
        for sketch_dims in sketch_dims_values:
            if sketch_dims <= 0:
                continue
            source = f'm379_fullq_tail_sketch_{sketch_dims}'
            sketch_scores = (
                fullq_active_scores
                + doc_sketches[sketch_dims][selected]
                @ query_full_sketches[sketch_dims][int(query_index)]
            )
            ranked = ranked_indices_from_selected_scores(
                selected=selected,
                scores=sketch_scores,
                top_k=args.top_k,
            )
            scores[source].append(
                dense_teacher_score(ranked, dense_ranks, k=args.top_k),
            )
    averages = {
        source: mean(values)
        for source, values in scores.items()
    }
    best = sorted(
        averages,
        key=lambda source: (-averages[source], sketch_dims_for_calibrated_source(source)),
    )[0]
    return best, {source: float(value) for source, value in averages.items()}


def sketch_dims_for_calibrated_source(source: str) -> int:
    if source == 'm379_sparse_pca':
        return 0
    if source.startswith('m379_fullq_tail_sketch_'):
        return int(source.rsplit('_', maxsplit=1)[-1])
    return -1


def add_sparse_payload(
    *,
    payload: dict[str, Any],
    context: Any,
    query_index: int,
    query_id: str,
    doc_indices: np.ndarray,
    selected: np.ndarray,
    sparse_scores: np.ndarray,
    args: argparse.Namespace,
) -> None:
    payload['rankings'][query_id] = rows_from_scores(
        doc_ids=context.doc_ids,
        doc_indices=selected,
        scores=sparse_scores,
        original_doc_indices=doc_indices,
        top_k=args.top_k,
    )
    payload['dense'][query_id] = dense_rerank_rows(
        context=context,
        query_index=query_index,
        doc_indices=selected,
        top_k=args.top_k,
    )
    payload['touched'].append(len(selected))


def add_selected_payload(
    *,
    payload: dict[str, Any],
    context: Any,
    query_index: int,
    query_id: str,
    selected: np.ndarray,
    scores: np.ndarray,
    args: argparse.Namespace,
) -> None:
    payload['rankings'][query_id] = rows_from_selected_scores(
        context=context,
        selected=selected,
        scores=scores,
        top_k=args.top_k,
    )
    payload['dense'][query_id] = dense_rerank_rows(
        context=context,
        query_index=query_index,
        doc_indices=selected,
        top_k=args.top_k,
    )
    payload['touched'].append(len(selected))


def sketch_dims_for_source(source: str, context: Any) -> int:
    if source == 'm379_sparse_pca':
        return 0
    if source == 'm379_teacher_calibrated':
        return -1
    if source == 'm379_active_unorm':
        return 0
    if source == 'm379_tail_exact':
        return int(context.doc_matrix.shape[1] - context.active_dims)
    if source == 'm379_fullq_tail_exact':
        return int(context.doc_matrix.shape[1] - context.active_dims)
    return int(source.rsplit('_', maxsplit=1)[-1])


def build_eval_row(
    *,
    source: str,
    dataset: str,
    context: Any,
    payload: dict[str, Any],
    sketch_dims: int,
    qrels: dict[str, dict[str, float]],
    dense_rankings: dict[str, list[tuple[str, float]]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    touched = [float(value) for value in payload['touched']]
    return {
        'dataset': dataset,
        'source': source,
        'rotation': 'pca_doc',
        'active_dims': context.active_dims,
        'budget_ratio': float(args.budget),
        'sketch_dims': int(sketch_dims),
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
            'mean_touched_ratio': mean(touched) / float(len(context.doc_ids)),
            'max_touched_docs': float(max(touched)),
        },
    }


def macro_rows_with_sketch(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output = macro_rows(rows)
    by_source = {}
    for row in rows:
        by_source.setdefault(row['source'], []).append(row)
    for row in output:
        selected = by_source[row['source']]
        row['sketch_dims'] = int(selected[0].get('sketch_dims', 0))
    return output


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# II-42 M379 Tail-Sketch Dense Preservation Report',
        '',
        'M379 keeps posting admission fixed at pca_doc/active-k and reranks '
        'the touched set with compact sketches of the omitted dense '
        'tail. This tests dense preservation, not BM25 or dataset tuning.',
        '',
        '## Setup',
        '',
        f"- Datasets: `{payload['arguments']['datasets']}`",
        f"- Active dims: `{payload['arguments']['active_dims']}`",
        f"- Sketch dims: `{payload['arguments']['sketch_dims']}`",
        f"- Sketch mode: `{payload['arguments']['sketch_mode']}`",
        f"- Doc sketch quantization: "
        f"`{payload['arguments']['doc_sketch_quantization']}`",
        f"- Budget: {payload['arguments']['budget']:.2f}",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        '',
        '## Macro',
        '',
        '| Source | Sketch | R@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Dense-rerank NDCG@10 | Dense O@10 | Touch |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['macro']:
        metrics = row['metrics']
        dense_metrics = row['dense_rerank_metrics']
        lines.append(
            f"| {row['source']} | {row.get('sketch_dims', 0)} | "
            f"{metrics['recall@100']:.4f} | {metrics['mrr@20']:.4f} | "
            f"{metrics['ndcg@10']:.4f} | {metrics['map@100']:.4f} | "
            f"{dense_metrics['ndcg@10']:.4f} | "
            f"{row['dense_overlap@10']:.4f} | "
            f"{row['mean_touched_ratio']:.4f} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If sketch rows approach tail_exact, the remaining gap is mainly dense '
        'tail preservation rather than admission.',
        '- The fullq variants are the correct dense approximation: selected '
        'doc active coordinates are scored against the full query, while the '
        'doc tail is approximated by a compact sketch.',
        '- If small sketches do not improve sparse_pca, the next step needs '
        'learned structured residuals instead of random projection.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    output = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            output[key] = str(value)
        else:
            output[key] = value
    return output


def main() -> None:
    args = parse_args()
    started_at = time.perf_counter()
    active_dims_values = parse_int_csv(args.active_dims)
    if len(active_dims_values) != 1:
        raise ValueError('M379 expects exactly one active-dims value')
    contexts = build_contexts(
        data_root=args.data_root,
        datasets=parse_csv(args.datasets),
        rotations=['pca_doc'],
        active_dims_values=active_dims_values,
        top_k=args.top_k,
    )
    rows = []
    sketch_dims_values = parse_int_csv(args.sketch_dims)
    for context in contexts:
        rows.extend(evaluate_dataset(
            context=context,
            sketch_dims_values=sketch_dims_values,
            args=args,
        ))
    macro = macro_rows_with_sketch(rows)
    payload = {
        'schema': 'ii42.m379.tail_sketch_dense_preservation.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started_at,
        'inputs': {'data_root': str(args.data_root)},
        'arguments': serializable_args(args),
        'macro': macro,
        'frontier': frontier_rows(macro),
        'rows': rows,
    }
    ensure_dir(args.output_dir)
    json_path = args.output_dir / args.json_name
    report_path = args.output_dir / args.report_name
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m379] wrote {json_path}', flush=True)
    print(f'[m379] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
