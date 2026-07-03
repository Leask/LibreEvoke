#!/usr/bin/env python3
"""Auditable M601 BM25/ranking rebuild over a fixed M549U surface.

M601 is a second-stage evaluator.  It must not change the first-stage M549U
encoder/compiler target.  The script replays the known fixed M550 BM25 blend,
runs a predeclared alpha sweep, and writes enough manifest data to audit the
root, compiler checkpoint, lexical scorer, score normalization, and qrel split.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_K_VALUES,
    DEFAULT_SHARED_ROOT,
    MatrixRows,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    score_ranking,
    score_source,
    top_indices,
    write_json,
    zscore,
)
from research_sae_m500_retrieval_aware_pplx_trim import parse_csv
from research_sae_m501_final_surface_compression import safe_normalize
from research_sae_m549_piecewise_monotonic_frontier import (
    TransformSpec,
    piecewise_monotonic_power,
)
from research_sae_m549u_encode_jsonl import (
    apply_trained_compiler,
    load_trained_compiler,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m601-stage2-audit-rebuild')
DEFAULT_TASKS = (
    'ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,'
    'HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3'
)
DEFAULT_ALPHAS = '0.00,0.025,0.05,0.075,0.10,0.125,0.15,0.175,0.20'
PRIMARY_METRICS = ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20')
SPLITS = ('all', 'train', 'heldout')
GATE_FEATURES = (
    'bm25_entropy_top100',
    'bm25_nonzero_frac',
    'bm25_top_gap',
    'bm25_variance',
    'score_correlation',
    'top100_overlap',
    'm549u_entropy_top100',
    'm549u_top_gap',
    'm549u_variance',
)
GATE_SOURCE = 'm601_conservative_alpha_gate'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M601 auditable M549U + BM25 alpha rebuild.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=601)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--alphas', default=DEFAULT_ALPHAS)
    parser.add_argument('--baseline-alpha', type=float, default=0.10)
    parser.add_argument('--heldout-fraction', type=float, default=0.5)
    parser.add_argument('--m549-tail-top-k', type=int, default=768)
    parser.add_argument('--m549-tail-gamma', type=float, default=1.02562527)
    parser.add_argument('--transform-block-size', type=int, default=4096)
    parser.add_argument('--compiler-checkpoint', type=Path, required=True)
    parser.add_argument('--compiler-name', default='m549u_active_locked')
    parser.add_argument('--compiler-device', default='cpu')
    parser.add_argument('--compiler-batch-size', type=int, default=2048)
    parser.add_argument('--json-name', default='m601_stage2_audit_rebuild.json')
    parser.add_argument('--report-name', default='m601_stage2_audit_rebuild.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m601] {message}', flush=True)


def parse_float_csv(raw: str) -> list[float]:
    values: list[float] = []
    for item in raw.split(','):
        item = item.strip()
        if item:
            values.append(float(item))
    if not values:
        raise ValueError('alpha list must not be empty')
    deduped: list[float] = []
    seen: set[str] = set()
    for value in values:
        key = f'{value:.8f}'
        if key not in seen:
            deduped.append(float(value))
            seen.add(key)
    return deduped


def alpha_label(alpha: float) -> str:
    scaled_100 = int(round(float(alpha) * 100.0))
    if abs(float(alpha) - scaled_100 / 100.0) <= 1.0e-9:
        return f'a{scaled_100:03d}'
    scaled_1000 = int(round(float(alpha) * 1000.0))
    return f'a{scaled_1000:04d}'


def file_metadata(path: Path, *, sha256: bool = False) -> dict[str, Any]:
    stat = path.stat()
    row: dict[str, Any] = {
        'mtime_ns': int(stat.st_mtime_ns),
        'path': str(path),
        'size_bytes': int(stat.st_size),
    }
    if sha256:
        row['sha256'] = sha256_file(path)
    return row


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def sample_rows(
    rows: MatrixRows,
    *,
    limit: int,
    rng: np.random.Generator,
) -> MatrixRows:
    if limit <= 0 or len(rows.ids) <= limit:
        return rows
    indices = np.asarray(
        sorted(rng.choice(len(rows.ids), size=limit, replace=False).tolist()),
        dtype=np.int64,
    )
    return MatrixRows(
        ids=[rows.ids[int(index)] for index in indices],
        matrix=rows.matrix[indices].copy(),
        texts=[rows.texts[int(index)] for index in indices],
    )


def m549_surface(
    matrix: np.ndarray,
    *,
    block_size: int,
    tail_gamma: float,
    tail_top_k: int,
) -> np.ndarray:
    spec = TransformSpec(
        kind='tail',
        name='tail768_1p025625',
        params=(float(tail_top_k), float(tail_gamma)),
    )
    return piecewise_monotonic_power(
        matrix,
        block_size=block_size,
        spec=spec,
    )


def ranking_from_scores(
    doc_ids: Sequence[str],
    scores: np.ndarray,
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    indices = top_indices(scores, top_k=top_k)
    return [
        (str(doc_ids[int(index)]), float(scores[int(index)]))
        for index in indices.tolist()
    ]


def fixed_blend_scores(
    base_scores: np.ndarray,
    bm25_scores: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    return zscore(base_scores) + float(alpha) * zscore(bm25_scores)


def score_entropy(values: np.ndarray, *, top_k: int = 100) -> float:
    if len(values) <= 1:
        return 0.0
    indices = top_indices(values, top_k=min(int(top_k), len(values)))
    top_values = values[indices].astype(np.float64, copy=False)
    top_values = top_values - float(np.max(top_values))
    weights = np.exp(np.clip(top_values, -50.0, 50.0))
    total = float(np.sum(weights))
    if total <= 0.0:
        return 0.0
    probs = weights / total
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1.0e-12))))
    return round(entropy / float(np.log(max(len(probs), 2))), 6)


def top_gap(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    indices = top_indices(values, top_k=2)
    return round(float(values[int(indices[0])] - values[int(indices[1])]), 6)


def score_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_std = float(np.std(left))
    right_std = float(np.std(right))
    if left_std <= 1.0e-12 or right_std <= 1.0e-12:
        return 0.0
    value = float(np.corrcoef(left.astype(np.float64), right.astype(np.float64))[0, 1])
    if not np.isfinite(value):
        return 0.0
    return round(value, 6)


def top_overlap(left: np.ndarray, right: np.ndarray, *, k: int = 100) -> float:
    left_indices = set(int(index) for index in top_indices(left, top_k=k).tolist())
    right_indices = set(int(index) for index in top_indices(right, top_k=k).tolist())
    if not left_indices:
        return 0.0
    return round(len(left_indices & right_indices) / float(len(left_indices)), 6)


def query_gate_features(
    *,
    bm25_scores: np.ndarray,
    compiler_scores: np.ndarray,
) -> dict[str, float]:
    return {
        'bm25_entropy_top100': score_entropy(bm25_scores, top_k=100),
        'bm25_nonzero_frac': round(float(np.mean(bm25_scores != 0.0)), 6),
        'bm25_top_gap': top_gap(bm25_scores),
        'bm25_variance': round(float(np.var(bm25_scores)), 6),
        'score_correlation': score_correlation(compiler_scores, bm25_scores),
        'top100_overlap': top_overlap(compiler_scores, bm25_scores, k=100),
        'm549u_entropy_top100': score_entropy(compiler_scores, top_k=100),
        'm549u_top_gap': top_gap(compiler_scores),
        'm549u_variance': round(float(np.var(compiler_scores)), 6),
    }


def split_qrels(
    qrels: dict[str, dict[str, float]],
    *,
    heldout_fraction: float,
    seed: int,
) -> dict[str, dict[str, dict[str, float]]]:
    query_ids = sorted(str(query_id) for query_id in qrels)
    if len(query_ids) < 2:
        return {'all': qrels, 'train': qrels, 'heldout': qrels}
    fraction = min(max(float(heldout_fraction), 0.0), 1.0)
    heldout_count = int(round(len(query_ids) * fraction))
    heldout_count = min(max(heldout_count, 1), len(query_ids) - 1)
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(query_ids, dtype=object)
    rng.shuffle(shuffled)
    heldout_ids = set(str(query_id) for query_id in shuffled[:heldout_count])
    train_ids = set(query_ids) - heldout_ids
    return {
        'all': qrels,
        'heldout': {
            query_id: qrels[query_id]
            for query_id in query_ids
            if query_id in heldout_ids
        },
        'train': {
            query_id: qrels[query_id]
            for query_id in query_ids
            if query_id in train_ids
        },
    }


def qrel_split_manifest(
    split_qrels_by_name: dict[str, dict[str, dict[str, float]]],
) -> dict[str, Any]:
    return {
        split_name: {
            'qrel_queries': len(values),
            'qrel_pairs': int(sum(len(rels) for rels in values.values())),
        }
        for split_name, values in split_qrels_by_name.items()
    }


def overlap_at_k(
    left: dict[str, list[tuple[str, float]]],
    right: dict[str, list[tuple[str, float]]],
    *,
    k: int,
) -> float:
    values = []
    for query_id, left_ranking in left.items():
        right_ranking = right.get(query_id, [])
        left_set = {doc_id for doc_id, _score in left_ranking[:k]}
        right_set = {doc_id for doc_id, _score in right_ranking[:k]}
        if left_set or right_set:
            values.append(len(left_set & right_set) / float(max(len(left_set), 1)))
    return round(float(np.mean(values)), 5) if values else 0.0


def metric_mean(rows: Sequence[dict[str, Any]], metric: str) -> float:
    return round(float(np.mean([
        float(row['metrics'].get(metric, 0.0))
        for row in rows
    ])), 5)


def scalar_mean(rows: Sequence[dict[str, Any]], key: str) -> float:
    return round(float(np.mean([float(row.get(key, 0.0)) for row in rows])), 5)


def build_macro(rows: Sequence[dict[str, Any]], *, split: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row['source']), []).append(row)
    macro: dict[str, Any] = {}
    for source, source_rows in sorted(grouped.items()):
        metrics_key = 'metrics' if split == 'all' else f'{split}_metrics'
        metric_rows = [
            {
                'metrics': row.get(metrics_key, {}),
                'dense_overlap_at_100': row.get('dense_overlap_at_100', 0.0),
            }
            for row in source_rows
        ]
        macro[source] = {
            'dense_overlap_at_100': scalar_mean(
                metric_rows,
                'dense_overlap_at_100',
            ),
            'map_at_100': metric_mean(metric_rows, 'map_at_100'),
            'mrr_at_20': metric_mean(metric_rows, 'mrr_at_20'),
            'ndcg_at_10': metric_mean(metric_rows, 'ndcg_at_10'),
            'recall_at_100': metric_mean(metric_rows, 'recall_at_100'),
            'tasks': len(source_rows),
        }
    exact = macro.get('exact_dense', {})
    exact_ndcg = float(exact.get('ndcg_at_10', 0.0))
    exact_recall = float(exact.get('recall_at_100', 0.0))
    for row in macro.values():
        row['delta_ndcg_at_10_vs_exact'] = round(
            float(row['ndcg_at_10']) - exact_ndcg,
            5,
        )
        row['delta_recall_at_100_vs_exact'] = round(
            float(row['recall_at_100']) - exact_recall,
            5,
        )
    return macro


def score_rows(
    *,
    exact_rankings: dict[str, list[tuple[str, float]]],
    qrels_by_split: dict[str, dict[str, dict[str, float]]],
    rankings_by_source: dict[str, dict[str, list[tuple[str, float]]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source, rankings in rankings_by_source.items():
        row = score_source(rankings=rankings, qrels=qrels_by_split['all'])
        row['source'] = source
        for split in ('train', 'heldout'):
            split_row = score_source(rankings=rankings, qrels=qrels_by_split[split])
            row[f'{split}_metrics'] = split_row['metrics']
            row[f'{split}_queries'] = split_row['queries']
        row['dense_overlap_at_100'] = overlap_at_k(
            rankings,
            exact_rankings,
            k=100,
        )
        rows.append(row)
    return rows


def add_ranking(
    rankings_by_source: dict[str, dict[str, list[tuple[str, float]]]],
    *,
    doc_ids: Sequence[str],
    query_id: str,
    scores: np.ndarray,
    source: str,
    top_k: int,
) -> None:
    rankings_by_source.setdefault(source, {})[str(query_id)] = (
        ranking_from_scores(doc_ids, scores, top_k=top_k)
    )


def build_rankings(
    *,
    alphas: Sequence[float],
    bm25_scores_by_query: list[np.ndarray],
    compiler_name: str,
    doc_ids: Sequence[str],
    doc_m549: np.ndarray,
    doc_compiler: np.ndarray,
    doc_dense: np.ndarray,
    query_ids: Sequence[str],
    query_m549: np.ndarray,
    query_compiler: np.ndarray,
    query_dense: np.ndarray,
    top_k: int,
) -> tuple[
    dict[str, dict[str, list[tuple[str, float]]]],
    dict[str, dict[str, float]],
]:
    rankings_by_source: dict[str, dict[str, list[tuple[str, float]]]] = {}
    features_by_query: dict[str, dict[str, float]] = {}
    dense_doc_t = doc_dense.T
    m549_doc_t = doc_m549.T
    compiler_doc_t = doc_compiler.T
    for query_index, query_id in enumerate(query_ids):
        bm25_scores = bm25_scores_by_query[int(query_index)]
        dense_scores = query_dense[int(query_index)] @ dense_doc_t
        m549_scores = query_m549[int(query_index)] @ m549_doc_t
        compiler_scores = query_compiler[int(query_index)] @ compiler_doc_t
        features_by_query[str(query_id)] = query_gate_features(
            bm25_scores=bm25_scores,
            compiler_scores=compiler_scores,
        )
        add_ranking(
            rankings_by_source,
            doc_ids=doc_ids,
            query_id=str(query_id),
            scores=dense_scores,
            source='exact_dense',
            top_k=top_k,
        )
        add_ranking(
            rankings_by_source,
            doc_ids=doc_ids,
            query_id=str(query_id),
            scores=m549_scores,
            source='m549_tail768',
            top_k=top_k,
        )
        add_ranking(
            rankings_by_source,
            doc_ids=doc_ids,
            query_id=str(query_id),
            scores=compiler_scores,
            source=str(compiler_name),
            top_k=top_k,
        )
        add_ranking(
            rankings_by_source,
            doc_ids=doc_ids,
            query_id=str(query_id),
            scores=bm25_scores,
            source='bm25',
            top_k=top_k,
        )
        for alpha in alphas:
            label = alpha_label(alpha)
            add_ranking(
                rankings_by_source,
                doc_ids=doc_ids,
                query_id=str(query_id),
                scores=fixed_blend_scores(m549_scores, bm25_scores, alpha=alpha),
                source=f'm549_bm25_zblend_{label}',
                top_k=top_k,
            )
            add_ranking(
                rankings_by_source,
                doc_ids=doc_ids,
                query_id=str(query_id),
                scores=fixed_blend_scores(
                    compiler_scores,
                    bm25_scores,
                    alpha=alpha,
                ),
                source=f'{compiler_name}_bm25_zblend_{label}',
                top_k=top_k,
            )
    return rankings_by_source, features_by_query


def compact_primary_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {
        metric: round(float(metrics.get(metric, 0.0)), 6)
        for metric in PRIMARY_METRICS
    }


def build_query_rows(
    *,
    alphas: Sequence[float],
    compiler_name: str,
    exact_rankings: dict[str, list[tuple[str, float]]],
    features_by_query: dict[str, dict[str, float]],
    qrels_by_split: dict[str, dict[str, dict[str, float]]],
    rankings_by_source: dict[str, dict[str, list[tuple[str, float]]]],
    task: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    heldout_ids = set(qrels_by_split['heldout'])
    train_ids = set(qrels_by_split['train'])
    for query_id, rels in qrels_by_split['all'].items():
        split = 'heldout' if query_id in heldout_ids else 'train'
        if query_id not in train_ids and query_id not in heldout_ids:
            split = 'all'
        metrics_by_alpha: dict[str, dict[str, float]] = {}
        overlap_by_alpha: dict[str, float] = {}
        for alpha in alphas:
            label = alpha_label(alpha)
            source = source_for_alpha(
                compiler_name=compiler_name,
                alpha=alpha,
            )
            ranking = rankings_by_source[source].get(query_id, [])
            metrics = score_ranking(
                ranking=ranking,
                qrels=rels,
                k_values=DEFAULT_K_VALUES,
            )
            metrics_by_alpha[label] = compact_primary_metrics(metrics)
            overlap_by_alpha[label] = round(
                overlap_at_k(
                    {query_id: ranking},
                    {query_id: exact_rankings.get(query_id, [])},
                    k=100,
                ),
                6,
            )
        rows.append({
            'features': features_by_query.get(query_id, {}),
            'metrics_by_alpha': metrics_by_alpha,
            'overlap_by_alpha': overlap_by_alpha,
            'query_id': str(query_id),
            'split': split,
            'task': task,
        })
    return rows


def apply_compiler_matrix(
    matrix: np.ndarray,
    *,
    batch_size: int,
    compiler: Any,
    device_name: str,
) -> np.ndarray:
    return safe_normalize(
        apply_trained_compiler(
            matrix,
            batch_size=batch_size,
            compiler=compiler,
            device_name=device_name,
        ),
    )


def task_manifest(
    task_root: Path,
    *,
    documents: MatrixRows,
    queries: MatrixRows,
    qrels_by_split: dict[str, dict[str, dict[str, float]]],
) -> dict[str, Any]:
    return {
        'documents': file_metadata(task_root / 'documents.jsonl'),
        'qrels': file_metadata(task_root / 'quality_qrels.json', sha256=True),
        'queries': file_metadata(task_root / 'queries.jsonl'),
        'sampled_doc_count': len(documents.ids),
        'sampled_query_count': len(queries.ids),
        'splits': qrel_split_manifest(qrels_by_split),
        'task': task_root.name,
    }


def run_task(
    task_root: Path,
    *,
    alphas: Sequence[float],
    args: argparse.Namespace,
    compiler: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_root.name))
    task = task_root.name
    log(f'{task}: load rows')
    documents = sample_rows(
        load_matrix_rows(task_root / 'documents.jsonl'),
        limit=args.doc_limit,
        rng=rng,
    )
    queries = sample_rows(
        load_matrix_rows(task_root / 'queries.jsonl'),
        limit=args.query_limit,
        rng=rng,
    )
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    if not qrels:
        raise ValueError(f'{task}: no qrels after optional limits')
    qrels_by_split = split_qrels(
        qrels,
        heldout_fraction=args.heldout_fraction,
        seed=args.seed + 17 + sum(ord(ch) for ch in task),
    )
    doc_dense = safe_normalize(documents.matrix.copy())
    query_dense = safe_normalize(queries.matrix.copy())
    log(f'{task}: build BM25 docs={len(documents.ids)} queries={len(qrels)}')
    bm25 = build_bm25(documents.texts, k1=args.bm25_k1, b=args.bm25_b)
    bm25_scores_by_query = [
        bm25.score_query(query_text)
        for query_text in queries.texts
    ]

    log(f'{task}: build M549 canonical surface')
    doc_m549 = m549_surface(
        doc_dense,
        block_size=args.transform_block_size,
        tail_gamma=args.m549_tail_gamma,
        tail_top_k=args.m549_tail_top_k,
    )
    query_m549 = m549_surface(
        query_dense,
        block_size=args.transform_block_size,
        tail_gamma=args.m549_tail_gamma,
        tail_top_k=args.m549_tail_top_k,
    )

    log(f'{task}: build active compiler surface')
    doc_compiler = apply_compiler_matrix(
        doc_dense,
        batch_size=args.compiler_batch_size,
        compiler=compiler,
        device_name=args.compiler_device,
    )
    query_compiler = apply_compiler_matrix(
        query_dense,
        batch_size=args.compiler_batch_size,
        compiler=compiler,
        device_name=args.compiler_device,
    )

    log(f'{task}: rank sources alphas={len(alphas)}')
    rankings_by_source, features_by_query = build_rankings(
        alphas=alphas,
        bm25_scores_by_query=bm25_scores_by_query,
        compiler_name=str(args.compiler_name),
        doc_ids=documents.ids,
        doc_m549=doc_m549,
        doc_compiler=doc_compiler,
        doc_dense=doc_dense,
        query_ids=queries.ids,
        query_m549=query_m549,
        query_compiler=query_compiler,
        query_dense=query_dense,
        top_k=args.top_k,
    )
    query_rows = build_query_rows(
        alphas=alphas,
        compiler_name=str(args.compiler_name),
        exact_rankings=rankings_by_source['exact_dense'],
        features_by_query=features_by_query,
        qrels_by_split=qrels_by_split,
        rankings_by_source=rankings_by_source,
        task=task,
    )
    rows = score_rows(
        exact_rankings=rankings_by_source['exact_dense'],
        qrels_by_split=qrels_by_split,
        rankings_by_source=rankings_by_source,
    )
    manifest = task_manifest(
        task_root,
        documents=documents,
        queries=queries,
        qrels_by_split=qrels_by_split,
    )
    del doc_dense, query_dense, doc_m549, query_m549
    del doc_compiler, query_compiler, rankings_by_source
    gc.collect()
    return {
        'doc_count': len(documents.ids),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'manifest': manifest,
        'query_count': len(queries.ids),
        'query_rows': query_rows,
        'qrel_queries': len(qrels),
        'rows': rows,
        'task': task,
    }


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    all_rows = [
        row
        for unit in units
        for row in unit['rows']
    ]
    return {
        'source_macro': build_macro(all_rows, split='all'),
        'source_macro_by_split': {
            split: build_macro(all_rows, split=split)
            for split in SPLITS
        },
    }


def source_for_alpha(*, compiler_name: str, alpha: float) -> str:
    return f'{compiler_name}_bm25_zblend_{alpha_label(alpha)}'


def summarize_alpha_decision(
    *,
    alphas: Sequence[float],
    baseline_alpha: float,
    compiler_name: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    all_macro = summary['source_macro_by_split']['all']
    heldout_macro = summary['source_macro_by_split']['heldout']
    alpha_rows = []
    for alpha in alphas:
        source = source_for_alpha(compiler_name=compiler_name, alpha=alpha)
        all_row = all_macro.get(source, {})
        heldout_row = heldout_macro.get(source, {})
        alpha_rows.append({
            'alpha': float(alpha),
            'all_mrr_at_20': all_row.get('mrr_at_20'),
            'all_ndcg_at_10': all_row.get('ndcg_at_10'),
            'all_recall_at_100': all_row.get('recall_at_100'),
            'heldout_mrr_at_20': heldout_row.get('mrr_at_20'),
            'heldout_ndcg_at_10': heldout_row.get('ndcg_at_10'),
            'heldout_recall_at_100': heldout_row.get('recall_at_100'),
            'source': source,
        })
    valid_rows = [
        row for row in alpha_rows
        if row['heldout_ndcg_at_10'] is not None
    ]
    best = None
    if valid_rows:
        best = sorted(
            valid_rows,
            key=lambda row: (
                -float(row['heldout_ndcg_at_10']),
                -float(row['heldout_recall_at_100']),
                abs(float(row['alpha']) - float(baseline_alpha)),
            ),
        )[0]
    baseline_source = source_for_alpha(
        compiler_name=compiler_name,
        alpha=baseline_alpha,
    )
    return {
        'alpha_rows': alpha_rows,
        'baseline_alpha': float(baseline_alpha),
        'baseline_source': baseline_source,
        'best_heldout': best,
    }


def iter_query_rows(units: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for unit in units
        for row in unit.get('query_rows', [])
    ]


def finite_feature_values(
    rows: Sequence[dict[str, Any]],
    feature: str,
) -> list[float]:
    values = []
    for row in rows:
        value = row.get('features', {}).get(feature)
        if value is None:
            continue
        value = float(value)
        if np.isfinite(value):
            values.append(value)
    return values


def choose_policy_alpha(
    row: dict[str, Any],
    policy: dict[str, Any],
) -> float:
    if policy['kind'] == 'constant':
        return float(policy['alpha'])
    feature = str(policy['feature'])
    value = float(row.get('features', {}).get(feature, 0.0))
    threshold = float(policy['threshold'])
    if str(policy['direction']) == 'ge':
        triggered = value >= threshold
    else:
        triggered = value < threshold
    if triggered:
        return float(policy['candidate_alpha'])
    return float(policy['fallback_alpha'])


def aggregate_policy_metrics(
    rows: Sequence[dict[str, Any]],
    policy: dict[str, Any],
) -> dict[str, Any]:
    selected: dict[str, int] = {}
    metric_values = {metric: [] for metric in PRIMARY_METRICS}
    overlaps = []
    for row in rows:
        alpha = choose_policy_alpha(row, policy)
        label = alpha_label(alpha)
        selected[label] = selected.get(label, 0) + 1
        metrics = row.get('metrics_by_alpha', {}).get(label, {})
        for metric in PRIMARY_METRICS:
            metric_values[metric].append(float(metrics.get(metric, 0.0)))
        overlaps.append(float(row.get('overlap_by_alpha', {}).get(label, 0.0)))
    output: dict[str, Any] = {
        'alpha_usage': selected,
        'dense_overlap_at_100': round(float(np.mean(overlaps)), 5)
        if overlaps else 0.0,
        'queries': len(rows),
    }
    for metric, values in metric_values.items():
        output[metric] = round(float(np.mean(values)), 5) if values else 0.0
    return output


def split_query_rows(
    rows: Sequence[dict[str, Any]],
    split: str,
) -> list[dict[str, Any]]:
    if split == 'all':
        return list(rows)
    return [row for row in rows if row.get('split') == split]


def policy_train_key(policy_row: dict[str, Any]) -> tuple[float, float, float, float]:
    metrics = policy_row['train_metrics']
    alpha_distance = abs(
        float(policy_row['policy'].get('candidate_alpha', 0.10)) - 0.10,
    )
    return (
        float(metrics['ndcg_at_10']),
        float(metrics['recall_at_100']),
        float(metrics['mrr_at_20']),
        -alpha_distance,
    )


def train_conservative_gate(
    *,
    alphas: Sequence[float],
    baseline_alpha: float,
    query_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    train_rows = split_query_rows(query_rows, 'train')
    heldout_rows = split_query_rows(query_rows, 'heldout')
    all_rows = split_query_rows(query_rows, 'all')
    baseline_policy = {'alpha': float(baseline_alpha), 'kind': 'constant'}
    baseline_metrics = {
        split: aggregate_policy_metrics(rows, baseline_policy)
        for split, rows in (
            ('all', all_rows),
            ('train', train_rows),
            ('heldout', heldout_rows),
        )
    }
    fixed_controls = {}
    for alpha in alphas:
        policy = {'alpha': float(alpha), 'kind': 'constant'}
        fixed_controls[alpha_label(alpha)] = {
            split: aggregate_policy_metrics(rows, policy)
            for split, rows in (
                ('all', all_rows),
                ('train', train_rows),
                ('heldout', heldout_rows),
            )
        }
    candidates: list[dict[str, Any]] = []
    candidate_alphas = [
        float(alpha)
        for alpha in alphas
        if alpha_label(alpha) != alpha_label(baseline_alpha)
    ]
    train_base = baseline_metrics['train']
    for feature in GATE_FEATURES:
        values = finite_feature_values(train_rows, feature)
        if len(values) < 8:
            continue
        thresholds = np.quantile(
            np.asarray(values, dtype=np.float64),
            [0.2, 0.4, 0.6, 0.8],
        )
        for threshold in sorted(set(float(value) for value in thresholds)):
            for direction in ('ge', 'lt'):
                for candidate_alpha in candidate_alphas:
                    policy = {
                        'candidate_alpha': float(candidate_alpha),
                        'direction': direction,
                        'fallback_alpha': float(baseline_alpha),
                        'feature': feature,
                        'kind': 'feature_threshold',
                        'threshold': round(float(threshold), 8),
                    }
                    train_metrics = aggregate_policy_metrics(train_rows, policy)
                    if train_metrics['ndcg_at_10'] <= train_base['ndcg_at_10']:
                        continue
                    if train_metrics['recall_at_100'] < train_base['recall_at_100']:
                        continue
                    if train_metrics['mrr_at_20'] < train_base['mrr_at_20']:
                        continue
                    candidates.append({
                        'policy': policy,
                        'train_metrics': train_metrics,
                    })
    selected = None
    if candidates:
        selected = sorted(candidates, key=policy_train_key, reverse=True)[0]
        policy = selected['policy']
        selected['all_metrics'] = aggregate_policy_metrics(all_rows, policy)
        selected['heldout_metrics'] = aggregate_policy_metrics(heldout_rows, policy)
    promotion = {
        'passed_vs_fixed_a010': False,
        'reason': 'no train-safe threshold policy found',
    }
    if selected is not None:
        heldout = selected['heldout_metrics']
        all_metrics = selected['all_metrics']
        base_heldout = baseline_metrics['heldout']
        base_all = baseline_metrics['all']
        ndcg_pass = heldout['ndcg_at_10'] > base_heldout['ndcg_at_10']
        recall_pass = heldout['recall_at_100'] >= base_heldout['recall_at_100']
        mrr_pass = all_metrics['mrr_at_20'] >= base_all['mrr_at_20']
        promotion = {
            'all_mrr_not_lower': bool(mrr_pass),
            'heldout_ndcg_higher': bool(ndcg_pass),
            'heldout_recall_not_lower': bool(recall_pass),
            'passed_vs_fixed_a010': bool(ndcg_pass and recall_pass and mrr_pass),
            'reason': 'heldout/a010 gate check',
        }
    return {
        'baseline_alpha': float(baseline_alpha),
        'baseline_metrics': baseline_metrics,
        'candidate_count': len(candidates),
        'feature_set': list(GATE_FEATURES),
        'fixed_controls': fixed_controls,
        'forbidden_inference_features': [
            'dataset_id',
            'doc_id',
            'qrel-derived values',
        ],
        'policy_family': 'single global feature threshold with a010 fallback',
        'promotion': promotion,
        'selected': selected,
        'source': GATE_SOURCE,
    }


def add_gate_rows(
    units: Sequence[dict[str, Any]],
    *,
    gate_decision: dict[str, Any],
) -> None:
    selected = gate_decision.get('selected')
    if selected is None:
        return
    policy = selected['policy']
    for unit in units:
        query_rows = unit.get('query_rows', [])
        if not query_rows:
            continue
        all_metrics = aggregate_policy_metrics(query_rows, policy)
        train_metrics = aggregate_policy_metrics(
            split_query_rows(query_rows, 'train'),
            policy,
        )
        heldout_metrics = aggregate_policy_metrics(
            split_query_rows(query_rows, 'heldout'),
            policy,
        )
        unit['rows'].append({
            'dense_overlap_at_100': all_metrics['dense_overlap_at_100'],
            'heldout_metrics': {
                metric: heldout_metrics[metric]
                for metric in PRIMARY_METRICS
            },
            'heldout_queries': heldout_metrics['queries'],
            'metrics': {
                metric: all_metrics[metric]
                for metric in PRIMARY_METRICS
            },
            'queries': all_metrics['queries'],
            'source': GATE_SOURCE,
            'train_metrics': {
                metric: train_metrics[metric]
                for metric in PRIMARY_METRICS
            },
            'train_queries': train_metrics['queries'],
        })


def finalize_gate_promotion(
    *,
    baseline_alpha: float,
    compiler_name: str,
    gate_decision: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    selected = gate_decision.get('selected')
    if selected is None:
        return gate_decision
    by_split = summary['source_macro_by_split']
    baseline_source = source_for_alpha(
        compiler_name=compiler_name,
        alpha=baseline_alpha,
    )
    gate_all = by_split['all'].get(GATE_SOURCE, {})
    gate_heldout = by_split['heldout'].get(GATE_SOURCE, {})
    baseline_all = by_split['all'].get(baseline_source, {})
    baseline_heldout = by_split['heldout'].get(baseline_source, {})
    ndcg_pass = (
        float(gate_heldout.get('ndcg_at_10', 0.0))
        > float(baseline_heldout.get('ndcg_at_10', 0.0))
    )
    recall_pass = (
        float(gate_heldout.get('recall_at_100', 0.0))
        >= float(baseline_heldout.get('recall_at_100', 0.0))
    )
    mrr_pass = (
        float(gate_all.get('mrr_at_20', 0.0))
        >= float(baseline_all.get('mrr_at_20', 0.0))
    )
    gate_decision['promotion'] = {
        'all_mrr_not_lower': bool(mrr_pass),
        'heldout_ndcg_higher': bool(ndcg_pass),
        'heldout_recall_not_lower': bool(recall_pass),
        'metric_scope': 'task_macro',
        'passed_vs_fixed_a010': bool(ndcg_pass and recall_pass and mrr_pass),
        'reason': 'heldout/a010 macro gate check',
    }
    return gate_decision


def build_manifest(
    *,
    alphas: Sequence[float],
    args: argparse.Namespace,
    gate_decision: dict[str, Any],
    units: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return {
        'bm25': {
            'b': float(args.bm25_b),
            'implementation': 'research_sae_m393_mteb_tail_bm25_eval.BM25Index',
            'k1': float(args.bm25_k1),
        },
        'candidate_top_k': int(args.top_k),
        'first_stage': {
            'compiler_checkpoint': file_metadata(args.compiler_checkpoint),
            'compiler_name': str(args.compiler_name),
            'root': str(args.shared_root),
            'transform': {
                'id': 'tail768_1p025625',
                'tail_gamma': float(args.m549_tail_gamma),
                'tail_top_k': int(args.m549_tail_top_k),
            },
        },
        'merge_source': 'single_run',
        'qrel_split': {
            'heldout_fraction': float(args.heldout_fraction),
            'seed': int(args.seed),
            'strategy': 'deterministic per-task query-id shuffle',
        },
        'schema_version': 'm601_stage2_audit_v1',
        'score_normalization': {
            'blend': 'zscore(first_stage_scores) + alpha * zscore(bm25_scores)',
            'scope': 'per query over the full sampled document set',
        },
        'stage2_gate': {
            'enabled': gate_decision.get('selected') is not None,
            'feature_set': list(GATE_FEATURES),
            'forbidden_inference_features': [
                'dataset_id',
                'doc_id',
                'qrel-derived values',
            ],
            'policy_family': gate_decision.get('policy_family'),
            'promotion': gate_decision.get('promotion'),
            'source': GATE_SOURCE,
            'training_split': 'train query groups only',
        },
        'sweep': {
            'alphas': [float(alpha) for alpha in alphas],
            'baseline_alpha': float(args.baseline_alpha),
            'per_dataset_tuning': False,
        },
        'task_manifests': [unit['manifest'] for unit in units],
    }


def fmt_float(value: Any) -> str:
    return f'{float(value):.5f}'


def macro_table_lines(
    *,
    macro: dict[str, Any],
    sources: Sequence[str],
) -> list[str]:
    lines = [
        '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | dNDCG | dR@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in sources:
        row = macro.get(source)
        if row is None:
            continue
        lines.append(
            f'| `{source}` | {fmt_float(row["ndcg_at_10"])} | '
            f'{fmt_float(row["map_at_100"])} | '
            f'{fmt_float(row["recall_at_100"])} | '
            f'{fmt_float(row["mrr_at_20"])} | '
            f'{fmt_float(row["dense_overlap_at_100"])} | '
            f'{fmt_float(row["delta_ndcg_at_10_vs_exact"])} | '
            f'{fmt_float(row["delta_recall_at_100_vs_exact"])} |',
        )
    return lines


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    config = payload['config']
    alphas = [float(alpha) for alpha in config['alphas']]
    compiler_name = str(config['compiler_name'])
    baseline_source = payload['alpha_decision']['baseline_source']
    alpha_sources = [
        source_for_alpha(compiler_name=compiler_name, alpha=alpha)
        for alpha in alphas
    ]
    main_sources = [
        'exact_dense',
        'm549_tail768',
        compiler_name,
        'bm25',
        f'm549_bm25_zblend_{alpha_label(float(config["baseline_alpha"]))}',
        baseline_source,
    ]
    if payload.get('gate_decision', {}).get('selected') is not None:
        main_sources.append(GATE_SOURCE)
    lines = [
        '# M601 Stage-2 Auditable BM25 Ranking Rebuild',
        '',
        'This report rebuilds the second-stage BM25/ranking surface on top of',
        'the fixed M549U first-stage encoder/compiler.  It does not train or',
        'modify the first-stage encoder.',
        '',
        '## Config',
        '',
        f"- Shared root: `{config['shared_root']}`",
        f"- Compiler checkpoint: `{config['compiler_checkpoint']}`",
        f"- BM25: `k1={config['bm25_k1']}`, `b={config['bm25_b']}`",
        f"- Alpha grid: `{', '.join(str(alpha) for alpha in alphas)}`",
        f"- Baseline alpha: `{config['baseline_alpha']}`",
        f"- Heldout fraction: `{config['heldout_fraction']}`",
        f"- Tasks: `{', '.join(config['tasks'])}`",
        '',
        '## All-Query Macro',
        '',
    ]
    lines.extend(macro_table_lines(
        macro=payload['summary']['source_macro_by_split']['all'],
        sources=main_sources,
    ))
    lines.extend([
        '',
        '## Heldout Macro',
        '',
    ])
    lines.extend(macro_table_lines(
        macro=payload['summary']['source_macro_by_split']['heldout'],
        sources=main_sources,
    ))
    lines.extend([
        '',
        '## Alpha Sweep Heldout',
        '',
        '| Alpha | Source | Heldout NDCG@10 | Heldout R@100 | Heldout MRR@20 | All NDCG@10 | All R@100 |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['alpha_decision']['alpha_rows']:
        lines.append(
            f'| {float(row["alpha"]):.4f} | `{row["source"]}` | '
            f'{fmt_float(row["heldout_ndcg_at_10"])} | '
            f'{fmt_float(row["heldout_recall_at_100"])} | '
            f'{fmt_float(row["heldout_mrr_at_20"])} | '
            f'{fmt_float(row["all_ndcg_at_10"])} | '
            f'{fmt_float(row["all_recall_at_100"])} |',
        )
    best = payload['alpha_decision'].get('best_heldout')
    if best is not None:
        lines.extend([
            '',
            f"Heldout alpha winner: `{best['source']}` "
            f"with NDCG@10 `{fmt_float(best['heldout_ndcg_at_10'])}`.",
        ])
    gate_decision = payload.get('gate_decision', {})
    lines.extend([
        '',
        '## Conservative Gate',
        '',
        f"- Policy family: `{gate_decision.get('policy_family', 'n/a')}`",
        f"- Candidate policies passing train floors: "
        f"`{gate_decision.get('candidate_count', 0)}`",
    ])
    selected = gate_decision.get('selected')
    if selected is None:
        lines.append('- Selected policy: none.')
    else:
        policy = selected['policy']
        lines.extend([
            f"- Selected policy: `{json.dumps(policy, sort_keys=True)}`",
            f"- Promotion: `{json.dumps(gate_decision['promotion'], sort_keys=True)}`",
            '',
            '| Split | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | Alpha usage |',
            '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
        ])
        for split, key in (
            ('train', 'train_metrics'),
            ('heldout', 'heldout_metrics'),
            ('all', 'all_metrics'),
        ):
            metrics = selected[key]
            lines.append(
                f'| `{split}` | {fmt_float(metrics["ndcg_at_10"])} | '
                f'{fmt_float(metrics["map_at_100"])} | '
                f'{fmt_float(metrics["recall_at_100"])} | '
                f'{fmt_float(metrics["mrr_at_20"])} | '
                f'{fmt_float(metrics["dense_overlap_at_100"])} | '
                f'`{json.dumps(metrics["alpha_usage"], sort_keys=True)}` |',
            )
    lines.extend([
        '',
        '## Per-Task All Metrics',
        '',
        '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    per_task_sources = list(dict.fromkeys(main_sources + alpha_sources))
    for unit in payload['units']:
        rows_by_source = {str(row['source']): row for row in unit['rows']}
        for source in per_task_sources:
            row = rows_by_source.get(source)
            if row is None:
                continue
            metrics = row['metrics']
            lines.append(
                f'| `{unit["task"]}` | `{source}` | '
                f'{fmt_float(metrics["ndcg_at_10"])} | '
                f'{fmt_float(metrics["map_at_100"])} | '
                f'{fmt_float(metrics["recall_at_100"])} | '
                f'{fmt_float(metrics["mrr_at_20"])} | '
                f'{fmt_float(row["dense_overlap_at_100"])} |',
            )
    lines.extend([
        '',
        '## Audit Manifest',
        '',
        '- Schema: `m601_stage2_audit_v1`',
        '- Score normalization: per-query z-score over full sampled document set.',
        '- Split strategy: deterministic per-task query-id shuffle.',
        '- Per-dataset alpha tuning: disabled.',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def validate_args(args: argparse.Namespace, alphas: Sequence[float]) -> None:
    if not args.compiler_checkpoint.exists():
        raise FileNotFoundError(
            f'compiler checkpoint does not exist: {args.compiler_checkpoint}',
        )
    if not 0.0 <= float(args.heldout_fraction) <= 1.0:
        raise ValueError('--heldout-fraction must be in [0, 1]')
    labels = [alpha_label(alpha) for alpha in alphas]
    if len(labels) != len(set(labels)):
        raise ValueError(f'alpha labels collide: {labels}')
    baseline_label = alpha_label(args.baseline_alpha)
    if baseline_label not in labels:
        raise ValueError(
            '--alphas must include --baseline-alpha; '
            f'missing label {baseline_label}',
        )


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    alphas = parse_float_csv(args.alphas)
    validate_args(args, alphas)
    task_roots = [args.shared_root / task for task in parse_csv(args.tasks)]
    for root in task_roots:
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
    compiler, _checkpoint = load_trained_compiler(
        args.compiler_checkpoint,
        device_name=args.compiler_device,
    )
    units = [
        run_task(root, alphas=alphas, args=args, compiler=compiler)
        for root in task_roots
    ]
    query_rows = iter_query_rows(units)
    gate_decision = train_conservative_gate(
        alphas=alphas,
        baseline_alpha=args.baseline_alpha,
        query_rows=query_rows,
    )
    add_gate_rows(units, gate_decision=gate_decision)
    summary = summarize(units)
    gate_decision = finalize_gate_promotion(
        baseline_alpha=args.baseline_alpha,
        compiler_name=str(args.compiler_name),
        gate_decision=gate_decision,
        summary=summary,
    )
    payload = {
        'alpha_decision': summarize_alpha_decision(
            alphas=alphas,
            baseline_alpha=args.baseline_alpha,
            compiler_name=str(args.compiler_name),
            summary=summary,
        ),
        'config': {
            'alphas': [float(alpha) for alpha in alphas],
            'baseline_alpha': float(args.baseline_alpha),
            'bm25_b': float(args.bm25_b),
            'bm25_k1': float(args.bm25_k1),
            'compiler_checkpoint': str(args.compiler_checkpoint),
            'compiler_name': str(args.compiler_name),
            'doc_limit': int(args.doc_limit),
            'heldout_fraction': float(args.heldout_fraction),
            'm549_tail_gamma': float(args.m549_tail_gamma),
            'm549_tail_top_k': int(args.m549_tail_top_k),
            'query_limit': int(args.query_limit),
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'tasks': parse_csv(args.tasks),
            'top_k': int(args.top_k),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'gate_decision': gate_decision,
        'manifest': build_manifest(
            alphas=alphas,
            args=args,
            gate_decision=gate_decision,
            units=units,
        ),
        'summary': summary,
        'units': units,
    }
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    log(f'wrote {args.output_root / args.json_name}')
    log(f'wrote {args.output_root / args.report_name}')


if __name__ == '__main__':
    main()
