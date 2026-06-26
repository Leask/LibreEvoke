#!/usr/bin/env python3
"""M399 separated admission, ranking, and fusion canary.

M398 showed that a shared linear posting encoder with mild listwise/pairwise
dense-order loss improves BM25-free retrieval, but posthoc BM25 fusion still
lags PCA + BM25. M399 keeps that encoder as the admission surface and evaluates
ranking/fusion separately.

Training remains qrels-free. Dense teacher scores supervise both the posting
encoder and a small ridge calibrator. Qrels are used only for held-out eval.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    pca_rotation,
    rows_from_scores,
    score_source,
    select_budget,
    summarize,
    top_indices,
    topk_sparse,
    write_json,
    zscore,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    alpha_suffix,
    evaluate_exact_dense,
    parse_csv,
    parse_float_csv,
    split_queries,
)
from research_sae_m398_deep_posting_loss import (
    collect_training_groups,
    project_matrix,
    train_encoder,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m399-separated-admission-ranking')
DEFAULT_TASKS = 'FiQA2018'


@dataclass(frozen=True)
class Calibrator:
    coefficients: np.ndarray
    feature_means: np.ndarray
    feature_stds: np.ndarray

    def predict(self, features: np.ndarray) -> np.ndarray:
        scaled = (features - self.feature_means[None, :]) / self.feature_stds[None, :]
        with_bias = np.concatenate(
            [scaled, np.ones((scaled.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        return with_bias @ self.coefficients


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Separate posting admission from ranking/fusion.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--posting-dims', type=int, default=256)
    parser.add_argument('--hidden-dims', type=int, default=0)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--train-active-dims', type=int, default=0)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10,0.18')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--teacher-pool-k', type=int, default=128)
    parser.add_argument('--teacher-top-k', type=int, default=64)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.35)
    parser.add_argument('--listwise-weight', type=float, default=0.55)
    parser.add_argument('--pairwise-weight', type=float, default=0.15)
    parser.add_argument('--balance-weight', type=float, default=1.0e-3)
    parser.add_argument(
        '--score-loss-mode',
        choices=('standardized', 'raw'),
        default='standardized',
    )
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.10)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=10.0)
    parser.add_argument('--adapter-scale', type=float, default=0.10)
    parser.add_argument('--calibration-ridge', type=float, default=1.0e-2)
    parser.add_argument(
        '--feature-mode',
        choices=('base', 'poly'),
        default='base',
    )
    parser.add_argument('--seed', type=int, default=399)
    parser.add_argument('--report-name', default='m399_separated_admission_ranking.md')
    parser.add_argument('--json-name', default='m399_separated_admission_ranking.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m399] {message}', flush=True)


def source_scores(
    sparse_docs: np.ndarray,
    sparse_query: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    if len(candidates) == 0:
        return np.empty((0,), dtype=np.float32)
    return (sparse_docs[candidates] @ sparse_query).astype(np.float32)


def dense_scores_for(
    doc_matrix: np.ndarray,
    query_vector: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    if len(candidates) == 0:
        return np.empty((0,), dtype=np.float32)
    return (doc_matrix[candidates] @ query_vector).astype(np.float32)


def rank_feature(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return np.empty((0,), dtype=np.float32)
    order = np.argsort(-scores, kind='mergesort')
    ranks = np.empty((len(scores),), dtype=np.float32)
    ranks[order] = np.arange(len(scores), dtype=np.float32)
    return 1.0 / np.log2(ranks + 2.0)


def feature_matrix(
    *,
    learned_scores: np.ndarray,
    pca_scores: np.ndarray,
    bm25_scores: np.ndarray,
    mode: str,
) -> np.ndarray:
    learned_z = zscore(learned_scores).astype(np.float32)
    pca_z = zscore(pca_scores).astype(np.float32)
    bm25_z = zscore(bm25_scores).astype(np.float32)
    learned_rank = rank_feature(learned_scores)
    pca_rank = rank_feature(pca_scores)
    bm25_rank = rank_feature(bm25_scores)
    features = [
        learned_scores.astype(np.float32),
        learned_z,
        learned_rank,
        pca_scores.astype(np.float32),
        pca_z,
        pca_rank,
        bm25_scores.astype(np.float32),
        bm25_z,
        bm25_rank,
        (learned_z + bm25_z).astype(np.float32),
        (learned_z + pca_z).astype(np.float32),
    ]
    if mode == 'poly':
        features.extend([
            (learned_z * bm25_z).astype(np.float32),
            (learned_z * pca_z).astype(np.float32),
            (bm25_z * pca_z).astype(np.float32),
            np.maximum(learned_z, bm25_z).astype(np.float32),
            np.maximum(learned_z, pca_z).astype(np.float32),
            np.maximum(bm25_z, pca_z).astype(np.float32),
            (learned_rank * bm25_rank).astype(np.float32),
            (learned_rank * pca_rank).astype(np.float32),
        ])
    return np.stack(features, axis=1).astype(np.float32)


def fit_ridge(
    features: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    ridge: float,
) -> Calibrator:
    means = features.mean(axis=0).astype(np.float32)
    stds = features.std(axis=0).astype(np.float32)
    stds = np.maximum(stds, 1.0e-6)
    scaled = (features - means[None, :]) / stds[None, :]
    with_bias = np.concatenate(
        [scaled, np.ones((scaled.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    sqrt_w = np.sqrt(np.maximum(weights, 1.0e-6)).astype(np.float32)
    weighted_x = with_bias * sqrt_w[:, None]
    weighted_y = targets.astype(np.float32) * sqrt_w
    system = weighted_x.T @ weighted_x
    penalty = np.eye(system.shape[0], dtype=np.float32) * float(ridge)
    penalty[-1, -1] = 0.0
    rhs = weighted_x.T @ weighted_y
    coefficients = np.linalg.solve(system + penalty, rhs).astype(np.float32)
    return Calibrator(
        coefficients=coefficients,
        feature_means=means,
        feature_stds=stds,
    )


def train_calibrator(
    *,
    doc_ids: Sequence[str],
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    query_texts: Sequence[str],
    train_queries: np.ndarray,
    learned_doc_sparse: np.ndarray,
    learned_query_sparse: np.ndarray,
    pca_doc_sparse: np.ndarray,
    pca_query_sparse: np.ndarray,
    learned_heads: Any,
    bm25: Any,
    args: argparse.Namespace,
) -> tuple[Calibrator, dict[str, Any]]:
    doc_count = len(doc_ids)
    budget_docs = max(args.selection_min_k, int(math.ceil(doc_count * args.budget)))
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    feature_chunks = []
    target_chunks = []
    weight_chunks = []
    for query_index in train_queries.tolist():
        learned_candidates = learned_heads.candidates(
            learned_query_sparse[int(query_index)],
        )
        learned_scores = source_scores(
            learned_doc_sparse,
            learned_query_sparse[int(query_index)],
            learned_candidates,
        )
        admitted = select_budget(learned_candidates, learned_scores, budget_docs)
        bm25_full = bm25.score_query(query_texts[int(query_index)])
        bm25_selected = top_indices(bm25_full, top_k=bm25_budget_docs)
        union = np.asarray(
            sorted(set(admitted.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        if len(union) == 0:
            continue
        dense_targets = dense_scores_for(
            doc_matrix,
            query_matrix[int(query_index)],
            union,
        )
        features = feature_matrix(
            learned_scores=source_scores(
                learned_doc_sparse,
                learned_query_sparse[int(query_index)],
                union,
            ),
            pca_scores=source_scores(
                pca_doc_sparse,
                pca_query_sparse[int(query_index)],
                union,
            ),
            bm25_scores=bm25_full[union].astype(np.float32),
            mode=args.feature_mode,
        )
        normalized_targets = zscore(dense_targets).astype(np.float32)
        dense_order = np.argsort(-dense_targets, kind='mergesort')
        weights = np.full((len(union),), 0.25, dtype=np.float32)
        top_limit = min(128, len(dense_order))
        for rank, local_index in enumerate(dense_order[:top_limit].tolist()):
            weights[int(local_index)] = 1.0 + 4.0 / math.log2(float(rank) + 2.0)
        feature_chunks.append(features)
        target_chunks.append(normalized_targets)
        weight_chunks.append(weights)
    if not feature_chunks:
        raise ValueError('no calibration examples collected')
    features = np.concatenate(feature_chunks, axis=0)
    targets = np.concatenate(target_chunks, axis=0)
    weights = np.concatenate(weight_chunks, axis=0)
    calibrator = fit_ridge(
        features,
        targets,
        weights,
        ridge=args.calibration_ridge,
    )
    metadata = {
        'examples': int(len(targets)),
        'feature_count': int(features.shape[1]),
        'ridge': float(args.calibration_ridge),
    }
    return calibrator, metadata


def add_source_stats(
    *,
    source: str,
    rankings: dict[str, list[tuple[str, float]]],
    touched: list[int],
    overlaps: list[float],
    doc_count: int,
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    scored = score_source(rankings=rankings, qrels=qrels)
    mean_touched = float(sum(touched) / max(len(touched), 1))
    scored['fanout'] = {
        'mean_touched_docs': round(mean_touched, 5),
        'mean_touched_ratio': round(mean_touched / float(max(doc_count, 1)), 8),
    }
    scored['teacher_overlap'] = {
        'overlap_at_100': round(float(sum(overlaps) / max(len(overlaps), 1)), 5),
    }
    scored['source'] = source
    return scored


def evaluate_separated_sources(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    query_texts: Sequence[str],
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    learned_doc_sparse: np.ndarray,
    learned_query_sparse: np.ndarray,
    pca_doc_sparse: np.ndarray,
    pca_query_sparse: np.ndarray,
    learned_heads: Any,
    calibrator: Calibrator,
    bm25: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_count = len(doc_ids)
    budget_docs = max(args.selection_min_k, int(math.ceil(doc_count * args.budget)))
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    sources: dict[str, dict[str, list[tuple[str, float]]]] = {}
    touched: dict[str, list[int]] = {}
    overlaps: dict[str, list[float]] = {}
    source_names = [
        'm399_learned_posting_score',
        'm399_learned_admit_dense_rerank_upper',
        'm399_learned_admit_calibrated_dense_teacher',
        'm399_learned_admit_bm25_union_calibrated',
    ]
    for name in source_names:
        sources[name] = {}
        touched[name] = []
        overlaps[name] = []
    for alpha in parse_float_csv(args.bm25_alphas):
        name = f'm399_learned_admit_bm25_zblend_{alpha_suffix(alpha)}'
        sources[name] = {}
        touched[name] = []
        overlaps[name] = []
    for query_index in eval_queries.tolist():
        query_id = query_ids[int(query_index)]
        if query_id not in qrels:
            continue
        dense_full = doc_matrix @ query_matrix[int(query_index)]
        dense_top = set(int(i) for i in top_indices(dense_full, top_k=100).tolist())
        learned_candidates = learned_heads.candidates(
            learned_query_sparse[int(query_index)],
        )
        learned_candidate_scores = source_scores(
            learned_doc_sparse,
            learned_query_sparse[int(query_index)],
            learned_candidates,
        )
        admitted = select_budget(
            learned_candidates,
            learned_candidate_scores,
            budget_docs,
        )
        admitted_scores = source_scores(
            learned_doc_sparse,
            learned_query_sparse[int(query_index)],
            admitted,
        )
        add_ranking(
            source='m399_learned_posting_score',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=admitted,
            scores=admitted_scores,
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
        add_ranking(
            source='m399_learned_admit_dense_rerank_upper',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=admitted,
            scores=dense_full[admitted],
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
        bm25_full = bm25.score_query(query_texts[int(query_index)])
        admitted_features = feature_matrix(
            learned_scores=admitted_scores,
            pca_scores=source_scores(
                pca_doc_sparse,
                pca_query_sparse[int(query_index)],
                admitted,
            ),
            bm25_scores=bm25_full[admitted].astype(np.float32),
            mode=args.feature_mode,
        )
        calibrated_scores = calibrator.predict(admitted_features)
        add_ranking(
            source='m399_learned_admit_calibrated_dense_teacher',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=admitted,
            scores=calibrated_scores,
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
        bm25_selected = top_indices(bm25_full, top_k=bm25_budget_docs)
        union = np.asarray(
            sorted(set(admitted.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        union_learned = source_scores(
            learned_doc_sparse,
            learned_query_sparse[int(query_index)],
            union,
        )
        union_bm25 = bm25_full[union].astype(np.float32)
        for alpha in parse_float_csv(args.bm25_alphas):
            source = f'm399_learned_admit_bm25_zblend_{alpha_suffix(alpha)}'
            scores = (1.0 - alpha) * zscore(union_learned) + alpha * zscore(union_bm25)
            add_ranking(
                source=source,
                query_id=query_id,
                doc_ids=doc_ids,
                candidates=union,
                scores=scores,
                dense_top=dense_top,
                rankings=sources,
                touched=touched,
                overlaps=overlaps,
                top_k=args.top_k,
            )
        union_features = feature_matrix(
            learned_scores=union_learned,
            pca_scores=source_scores(
                pca_doc_sparse,
                pca_query_sparse[int(query_index)],
                union,
            ),
            bm25_scores=union_bm25,
            mode=args.feature_mode,
        )
        union_scores = calibrator.predict(union_features)
        add_ranking(
            source='m399_learned_admit_bm25_union_calibrated',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=union,
            scores=union_scores,
            dense_top=dense_top,
            rankings=sources,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
    scored_sources = {}
    for name in sources:
        scored_sources[name] = add_source_stats(
            source=name,
            rankings=sources[name],
            touched=touched[name],
            overlaps=overlaps[name],
            doc_count=doc_count,
            qrels=qrels,
        )
    return scored_sources


def add_ranking(
    *,
    source: str,
    query_id: str,
    doc_ids: Sequence[str],
    candidates: np.ndarray,
    scores: np.ndarray,
    dense_top: set[int],
    rankings: dict[str, dict[str, list[tuple[str, float]]]],
    touched: dict[str, list[int]],
    overlaps: dict[str, list[float]],
    top_k: int,
) -> None:
    rankings[source][query_id] = rows_from_scores(
        doc_ids=doc_ids,
        doc_indices=candidates,
        scores=scores,
        top_k=top_k,
    )
    touched[source].append(len(candidates))
    top = set(
        int(index)
        for index in candidates[
            np.argsort(-scores, kind='mergesort')[:100]
        ].tolist()
    )
    overlaps[source].append(len(dense_top & top) / float(max(len(dense_top), 1)))


def evaluate_pca_baseline(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    query_texts: Sequence[str],
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    pca_doc_sparse: np.ndarray,
    pca_query_sparse: np.ndarray,
    bm25: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    heads = build_coordinate_heads(pca_doc_sparse, prefix=args.prefix)
    doc_count = len(doc_ids)
    budget_docs = max(args.selection_min_k, int(math.ceil(doc_count * args.budget)))
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    rankings = {'m399_pca_doc_coord': {}}
    touched = {'m399_pca_doc_coord': []}
    overlaps = {'m399_pca_doc_coord': []}
    for alpha in parse_float_csv(args.bm25_alphas):
        name = f'm399_pca_doc_coord_bm25_zblend_{alpha_suffix(alpha)}'
        rankings[name] = {}
        touched[name] = []
        overlaps[name] = []
    for query_index in eval_queries.tolist():
        query_id = query_ids[int(query_index)]
        if query_id not in qrels:
            continue
        dense_top = set(
            int(i)
            for i in top_indices(
                doc_matrix @ query_matrix[int(query_index)],
                top_k=100,
            ).tolist()
        )
        candidates = heads.candidates(pca_query_sparse[int(query_index)])
        pca_scores = source_scores(
            pca_doc_sparse,
            pca_query_sparse[int(query_index)],
            candidates,
        )
        selected = select_budget(candidates, pca_scores, budget_docs)
        selected_scores = source_scores(
            pca_doc_sparse,
            pca_query_sparse[int(query_index)],
            selected,
        )
        add_ranking(
            source='m399_pca_doc_coord',
            query_id=query_id,
            doc_ids=doc_ids,
            candidates=selected,
            scores=selected_scores,
            dense_top=dense_top,
            rankings=rankings,
            touched=touched,
            overlaps=overlaps,
            top_k=args.top_k,
        )
        bm25_scores = bm25.score_query(query_texts[int(query_index)])
        bm25_selected = top_indices(bm25_scores, top_k=bm25_budget_docs)
        union = np.asarray(
            sorted(set(selected.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        union_pca = source_scores(
            pca_doc_sparse,
            pca_query_sparse[int(query_index)],
            union,
        )
        for alpha in parse_float_csv(args.bm25_alphas):
            name = f'm399_pca_doc_coord_bm25_zblend_{alpha_suffix(alpha)}'
            scores = (1.0 - alpha) * zscore(union_pca) + alpha * zscore(
                bm25_scores[union],
            )
            add_ranking(
                source=name,
                query_id=query_id,
                doc_ids=doc_ids,
                candidates=union,
                scores=scores,
                dense_top=dense_top,
                rankings=rankings,
                touched=touched,
                overlaps=overlaps,
                top_k=args.top_k,
            )
    return {
        name: add_source_stats(
            source=name,
            rankings=rankings[name],
            touched=touched[name],
            overlaps=overlaps[name],
            doc_count=doc_count,
            qrels=qrels,
        )
        for name in rankings
    }


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'load {task}')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    eval_qrels = {
        queries.ids[int(index)]: qrels[queries.ids[int(index)]]
        for index in eval_queries.tolist()
        if queries.ids[int(index)] in qrels
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_queries={len(train_queries)} eval_queries={len(eval_queries)}',
    )
    groups = collect_training_groups(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        seed=args.seed + len(task),
    )
    log(f'{task}: train posting admission encoder')
    model, training = train_encoder(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        groups=groups,
        variant='shared_deep',
        args=args,
    )
    log(f'{task}: project postings')
    learned_doc_postings = project_matrix(
        model,
        documents.matrix,
        kind='doc',
        batch_size=max(args.batch_size, 512),
    )
    learned_query_postings = project_matrix(
        model,
        queries.matrix,
        kind='query',
        batch_size=max(args.batch_size, 512),
    )
    learned_doc_sparse = topk_sparse(
        learned_doc_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    learned_query_sparse = topk_sparse(
        learned_query_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    rotation = pca_rotation(documents.matrix)
    pca_doc_sparse = topk_sparse(
        documents.matrix @ rotation,
        active_dims=args.active_dims,
        normalize=True,
    )
    pca_query_sparse = topk_sparse(
        queries.matrix @ rotation,
        active_dims=args.active_dims,
        normalize=True,
    )
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    learned_heads = build_coordinate_heads(learned_doc_sparse, prefix=args.prefix)
    log(f'{task}: train qrels-free ranking calibrator')
    calibrator, calibration = train_calibrator(
        doc_ids=documents.ids,
        query_matrix=queries.matrix,
        doc_matrix=documents.matrix,
        query_texts=queries.texts,
        train_queries=train_queries,
        learned_doc_sparse=learned_doc_sparse,
        learned_query_sparse=learned_query_sparse,
        pca_doc_sparse=pca_doc_sparse,
        pca_query_sparse=pca_query_sparse,
        learned_heads=learned_heads,
        bm25=bm25,
        args=args,
    )
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    log(f'{task}: evaluate pca baseline')
    sources.update(
        evaluate_pca_baseline(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            pca_doc_sparse=pca_doc_sparse,
            pca_query_sparse=pca_query_sparse,
            bm25=bm25,
            args=args,
        ),
    )
    log(f'{task}: evaluate separated surfaces')
    sources.update(
        evaluate_separated_sources(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            learned_doc_sparse=learned_doc_sparse,
            learned_query_sparse=learned_query_sparse,
            pca_doc_sparse=pca_doc_sparse,
            pca_query_sparse=pca_query_sparse,
            learned_heads=learned_heads,
            calibrator=calibrator,
            bm25=bm25,
            args=args,
        ),
    )
    return {
        'calibration': calibration,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
        'training': {'shared_deep': training},
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M399 Separated Admission and Ranking',
        '',
        'M399 trains the M398 best shared linear posting encoder, then separates',
        'admission, ranking, and BM25 fusion at evaluation time.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Posting dims: `{payload['config']['posting_dims']}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Epochs: `{payload['config']['epochs']}`",
        f"- BM25 alphas: `{', '.join(map(str, payload['config']['bm25_alphas']))}`",
        '',
        '## Macro Mean',
        '',
        '| Source | NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['main_score']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {float(row['main_score']):.5f} | "
            f"{int(row['tasks'])} |",
        )
    lines.extend([
        '',
        '## Unit Rows',
        '',
        '| Task | Source | NDCG@10 | Touch | Dense O@100 | Recall@100 | MRR@20 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        fanout = row.get('fanout', {})
        overlap = row.get('teacher_overlap', {})
        metrics = row.get('metrics', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{float(row['main_score']):.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(overlap.get('overlap_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
            f"{float(metrics.get('map_at_100', 0.0)):.5f} |",
        )
    lines.extend(['', '## Training', ''])
    for unit in payload['units']:
        train = unit['training']['shared_deep']
        lines.append(f"### `{unit['task']}`")
        lines.append(f"- losses: `{train['losses']}`")
        lines.append(f"- calibration: `{unit['calibration']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_names = parse_csv(args.tasks)
    units = [
        run_task(args.shared_root / task, args=args)
        for task in task_names
    ]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get('teacher_overlap', {})
                    break
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'bm25_alphas': parse_float_csv(args.bm25_alphas),
            'budget': args.budget,
            'epochs': args.epochs,
            'feature_mode': args.feature_mode,
            'posting_dims': args.posting_dims,
            'shared_root': str(args.shared_root),
            'tasks': task_names,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'units': units,
    }
    output_json = args.output_root / args.json_name
    output_md = args.output_root / args.report_name
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
