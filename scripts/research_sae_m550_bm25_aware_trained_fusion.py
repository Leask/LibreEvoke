#!/usr/bin/env python3
"""M550 BM25-aware trained fusion over the dense-equivalent surface.

M550 starts after M549.  The dense-equivalent surface is strong enough that
BM25 adaptation must be judged against a very strong fixed-blend baseline.
This script evaluates fixed z-blends and two trained variants over M549 +
lexical BM25 candidates:

    score = m549_z + residual_scale * linear(runtime_safe_features)

The free residual is kept as a negative control.  The safer trained path is a
query-level gate that decides whether to use a fixed BM25 alpha.  Models see
qrels only for train queries.  Promotion is decided on heldout queries.
Features intentionally avoid dataset identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import (
    BM25Index,
    DEFAULT_SHARED_ROOT,
    MatrixRows,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    score_ranking,
    score_source,
    tokenize,
    top_indices,
    write_json,
    zscore,
)
from research_sae_m500_retrieval_aware_pplx_trim import parse_csv
from research_sae_m501_final_surface_compression import (
    quantize_symmetric,
    safe_normalize,
)
from research_sae_m549_piecewise_monotonic_frontier import (
    TransformSpec,
    piecewise_monotonic_power,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m550-bm25-aware-trained-fusion')
DEFAULT_TASKS = (
    'ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,'
    'HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3'
)
DEFAULT_ALPHAS = '0.05,0.10,0.15,0.18,0.20,0.30'
FEATURE_NAMES = (
    'base_z',
    'bm25_z',
    'base_rr',
    'bm25_rr',
    'base_log_rank',
    'bm25_log_rank',
    'base_top10',
    'bm25_top10',
    'base_top100',
    'bm25_top100',
    'base_bm25_product',
    'bm25_minus_base',
    'bm25_abs_gap',
    'bm25_z_overlap100',
    'base_z_overlap100',
    'bm25_z_margin_delta',
    'base_z_margin_delta',
    'bm25_z_query_len',
    'base_z_query_len',
)
GATE_FEATURE_NAMES = (
    'overlap100',
    'base_margin',
    'bm25_margin',
    'margin_delta',
    'query_len',
    'base_top20_max_z',
    'bm25_top20_max_z',
    'base_top20_mean_z',
    'bm25_top20_mean_z',
)


@dataclass
class QueryExample:
    base_scores: np.ndarray
    bm25_scores: np.ndarray
    candidate_indices: np.ndarray
    context_features: np.ndarray
    features: np.ndarray
    qid: str
    relevance: np.ndarray
    split: str
    task: str


@dataclass
class TaskData:
    bm25_index: BM25Index
    doc_ids: list[str]
    doc_m549: np.ndarray
    doc_matrix: np.ndarray
    qrels: dict[str, dict[str, float]]
    query_ids: list[str]
    query_m549: np.ndarray
    query_matrix: np.ndarray
    query_texts: list[str]
    task: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M550 BM25-aware trained fusion.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--candidate-top-k', type=int, default=1000)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--seed', type=int, default=550)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--fixed-alphas', default=DEFAULT_ALPHAS)
    parser.add_argument('--gate-alpha', type=float, default=0.10)
    parser.add_argument('--gate-epochs', type=int, default=200)
    parser.add_argument('--gate-learning-rate', type=float, default=0.05)
    parser.add_argument('--residual-scale', type=float, default=0.25)
    parser.add_argument('--learning-rate', type=float, default=0.08)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--l2', type=float, default=1.0e-3)
    parser.add_argument('--max-positives-per-query', type=int, default=8)
    parser.add_argument('--max-negatives-per-query', type=int, default=32)
    parser.add_argument('--negative-rng-fraction', type=float, default=0.25)
    parser.add_argument('--m549-tail-top-k', type=int, default=768)
    parser.add_argument('--m549-tail-gamma', type=float, default=1.02562527)
    parser.add_argument('--transform-block-size', type=int, default=4096)
    parser.add_argument('--report-name', default='m550_bm25_aware_trained_fusion.md')
    parser.add_argument('--json-name', default='m550_bm25_aware_trained_fusion.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m550] {message}', flush=True)


def stable_split_value(task: str, qid: str, *, seed: int) -> float:
    raw = f'{seed}:{task}:{qid}'.encode('utf-8')
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest, 'little') / float(2 ** 64)


def parse_float_csv(raw: str) -> list[float]:
    values = []
    for item in raw.split(','):
        item = item.strip()
        if item:
            values.append(float(item))
    if not values:
        raise ValueError('expected at least one float')
    return values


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
        name='tail',
        params=(float(tail_top_k), float(tail_gamma)),
    )
    return piecewise_monotonic_power(matrix, block_size=block_size, spec=spec)


def rank_array(top: np.ndarray, *, doc_count: int) -> np.ndarray:
    ranks = np.full((doc_count,), len(top) + 1, dtype=np.int32)
    ranks[top] = np.arange(1, len(top) + 1, dtype=np.int32)
    return ranks


def score_margin(values: np.ndarray, *, top_k: int = 20) -> float:
    if len(values) <= 1:
        return 0.0
    limit = min(top_k, len(values))
    top = np.partition(values, -limit)[-limit:]
    ordered = np.sort(top)[::-1]
    std = float(np.std(values))
    if std <= 1.0e-12:
        return 0.0
    return float(ordered[0] - ordered[-1]) / std


def build_features(
    *,
    base_scores: np.ndarray,
    bm25_scores: np.ndarray,
    candidate_indices: np.ndarray,
    candidate_top_k: int,
    query_text: str,
) -> np.ndarray:
    base_z = zscore(base_scores)
    bm25_z = zscore(bm25_scores)
    base_top = top_indices(base_scores, top_k=candidate_top_k)
    bm25_top = top_indices(bm25_scores, top_k=candidate_top_k)
    base_ranks = rank_array(base_top, doc_count=len(base_scores))
    bm25_ranks = rank_array(bm25_top, doc_count=len(base_scores))
    c_base_rank = base_ranks[candidate_indices].astype(np.float32)
    c_bm25_rank = bm25_ranks[candidate_indices].astype(np.float32)
    c_base_z = base_z[candidate_indices]
    c_bm25_z = bm25_z[candidate_indices]
    base_top100 = set(int(index) for index in base_top[:100].tolist())
    bm25_top100 = set(int(index) for index in bm25_top[:100].tolist())
    overlap100 = len(base_top100 & bm25_top100) / float(
        max(min(len(base_top100), len(bm25_top100)), 1),
    )
    base_margin = score_margin(base_scores[base_top], top_k=20)
    bm25_margin = score_margin(bm25_scores[bm25_top], top_k=20)
    margin_delta = bm25_margin - base_margin
    query_len = min(len(tokenize(query_text)), 64) / 64.0
    base_rr = 1.0 / np.maximum(c_base_rank, 1.0)
    bm25_rr = 1.0 / np.maximum(c_bm25_rank, 1.0)
    base_log_rank = 1.0 / np.log2(c_base_rank + 2.0)
    bm25_log_rank = 1.0 / np.log2(c_bm25_rank + 2.0)
    features = np.stack(
        [
            c_base_z,
            c_bm25_z,
            base_rr,
            bm25_rr,
            base_log_rank,
            bm25_log_rank,
            (c_base_rank <= 10).astype(np.float32),
            (c_bm25_rank <= 10).astype(np.float32),
            (c_base_rank <= 100).astype(np.float32),
            (c_bm25_rank <= 100).astype(np.float32),
            c_base_z * c_bm25_z,
            c_bm25_z - c_base_z,
            np.abs(c_bm25_z - c_base_z),
            c_bm25_z * overlap100,
            c_base_z * overlap100,
            c_bm25_z * margin_delta,
            c_base_z * margin_delta,
            c_bm25_z * query_len,
            c_base_z * query_len,
        ],
        axis=1,
    )
    return np.nan_to_num(features.astype(np.float32), copy=False)


def query_context_features(
    *,
    base_scores: np.ndarray,
    bm25_scores: np.ndarray,
    candidate_top_k: int,
    query_text: str,
) -> np.ndarray:
    base_top = top_indices(base_scores, top_k=candidate_top_k)
    bm25_top = top_indices(bm25_scores, top_k=candidate_top_k)
    base_top100 = set(int(index) for index in base_top[:100].tolist())
    bm25_top100 = set(int(index) for index in bm25_top[:100].tolist())
    overlap100 = len(base_top100 & bm25_top100) / float(
        max(min(len(base_top100), len(bm25_top100)), 1),
    )
    base_margin = score_margin(base_scores[base_top], top_k=20)
    bm25_margin = score_margin(bm25_scores[bm25_top], top_k=20)
    query_len = min(len(tokenize(query_text)), 64) / 64.0
    base_z = zscore(base_scores)
    bm25_z = zscore(bm25_scores)
    return np.asarray(
        [
            overlap100,
            base_margin,
            bm25_margin,
            bm25_margin - base_margin,
            query_len,
            float(np.max(base_z[base_top[:20]])) if len(base_top) else 0.0,
            float(np.max(bm25_z[bm25_top[:20]])) if len(bm25_top) else 0.0,
            float(np.mean(base_z[base_top[:20]])) if len(base_top) else 0.0,
            float(np.mean(bm25_z[bm25_top[:20]])) if len(bm25_top) else 0.0,
        ],
        dtype=np.float32,
    )


def load_task(task_root: Path, *, args: argparse.Namespace) -> TaskData:
    rng = np.random.default_rng(args.seed)
    task = task_root.name
    log(f'{task}: load rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    documents = sample_rows(documents, limit=args.doc_limit, rng=rng)
    queries = sample_rows(queries, limit=args.query_limit, rng=rng)
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    if not qrels:
        raise ValueError(f'{task}: no qrels after optional limits')
    doc_matrix = safe_normalize(documents.matrix.copy())
    query_matrix = safe_normalize(queries.matrix.copy())
    doc_m549 = m549_surface(
        doc_matrix,
        block_size=args.transform_block_size,
        tail_gamma=args.m549_tail_gamma,
        tail_top_k=args.m549_tail_top_k,
    )
    query_m549 = m549_surface(
        query_matrix,
        block_size=args.transform_block_size,
        tail_gamma=args.m549_tail_gamma,
        tail_top_k=args.m549_tail_top_k,
    )
    log(f'{task}: build BM25 docs={len(documents.ids)} queries={len(qrels)}')
    bm25_index = build_bm25(
        documents.texts,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    return TaskData(
        bm25_index=bm25_index,
        doc_ids=list(documents.ids),
        doc_m549=doc_m549,
        doc_matrix=doc_matrix,
        qrels=qrels,
        query_ids=list(queries.ids),
        query_m549=query_m549,
        query_matrix=query_matrix,
        query_texts=list(queries.texts),
        task=task,
    )


def query_example(
    data: TaskData,
    *,
    args: argparse.Namespace,
    query_index: int,
) -> QueryExample:
    qid = str(data.query_ids[query_index])
    base_scores = data.query_m549[query_index] @ data.doc_m549.T
    bm25_scores = data.bm25_index.score_query(data.query_texts[query_index])
    base_top = top_indices(base_scores, top_k=args.candidate_top_k)
    bm25_top = top_indices(bm25_scores, top_k=args.candidate_top_k)
    candidates = np.asarray(
        sorted(set(base_top.tolist()) | set(bm25_top.tolist())),
        dtype=np.int64,
    )
    features = build_features(
        base_scores=base_scores,
        bm25_scores=bm25_scores,
        candidate_indices=candidates,
        candidate_top_k=args.candidate_top_k,
        query_text=data.query_texts[query_index],
    )
    context_features = query_context_features(
        base_scores=base_scores,
        bm25_scores=bm25_scores,
        candidate_top_k=args.candidate_top_k,
        query_text=data.query_texts[query_index],
    )
    id_to_index = {doc_id: index for index, doc_id in enumerate(data.doc_ids)}
    relevance = np.zeros((len(candidates),), dtype=np.float32)
    rels = data.qrels.get(qid, {})
    candidate_pos = {
        int(doc_index): offset
        for offset, doc_index in enumerate(candidates.tolist())
    }
    for doc_id, score in rels.items():
        doc_index = id_to_index.get(doc_id)
        if doc_index is None:
            continue
        offset = candidate_pos.get(int(doc_index))
        if offset is not None:
            relevance[int(offset)] = float(score)
    split = (
        'train'
        if stable_split_value(data.task, qid, seed=args.seed) < args.train_fraction
        else 'heldout'
    )
    return QueryExample(
        base_scores=base_scores,
        bm25_scores=bm25_scores,
        candidate_indices=candidates,
        context_features=context_features,
        features=features,
        qid=qid,
        relevance=relevance,
        split=split,
        task=data.task,
    )


def collect_pair_diffs_from_example(
    example: QueryExample,
    *,
    args: argparse.Namespace,
) -> tuple[list[np.ndarray], list[float]]:
    rng_seed = args.seed + sum(ord(ch) for ch in f'{example.task}:{example.qid}')
    rng = np.random.default_rng(rng_seed)
    diffs = []
    anchor_diffs = []
    if example.split != 'train':
        return diffs, anchor_diffs
    positive = np.flatnonzero(example.relevance > 0.0)
    negative = np.flatnonzero(example.relevance <= 0.0)
    if len(positive) == 0 or len(negative) == 0:
        return diffs, anchor_diffs
    base_z = example.features[:, 0]
    bm25_z = example.features[:, 1]
    hard_order = np.argsort(
        -(base_z[negative] + bm25_z[negative]),
        kind='mergesort',
    )
    max_neg = min(args.max_negatives_per_query, len(negative))
    hard_count = int(round(max_neg * (1.0 - args.negative_rng_fraction)))
    hard_count = min(max_neg, max(1, hard_count))
    chosen_neg = negative[hard_order[:hard_count]]
    random_count = max_neg - len(chosen_neg)
    if random_count > 0 and len(negative) > len(chosen_neg):
        pool = negative[hard_order[hard_count:]]
        if len(pool) > 0:
            extra = rng.choice(
                pool,
                size=min(random_count, len(pool)),
                replace=False,
            )
            chosen_neg = np.concatenate([chosen_neg, extra])
    pos_order = np.argsort(-example.relevance[positive], kind='mergesort')
    chosen_pos = positive[pos_order[:args.max_positives_per_query]]
    for pos in chosen_pos.tolist():
        for neg in chosen_neg.tolist():
            diffs.append(example.features[int(pos)] - example.features[int(neg)])
            anchor_diffs.append(float(base_z[int(pos)] - base_z[int(neg)]))
    return diffs, anchor_diffs


def ranking_from_full_scores(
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


def score_query_scores(
    data: TaskData,
    example: QueryExample,
    scores: np.ndarray,
    *,
    top_k: int,
) -> dict[str, float]:
    ranking = ranking_from_full_scores(data.doc_ids, scores, top_k=top_k)
    return score_ranking(
        ranking=ranking,
        qrels=data.qrels.get(example.qid, {}),
        k_values=(10, 20, 100),
    )


def gate_record_from_example(
    data: TaskData,
    example: QueryExample,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    base_scores = example.base_scores
    blend_scores = zscore(example.base_scores) + (
        float(args.gate_alpha) * zscore(example.bm25_scores)
    )
    base_metrics = score_query_scores(
        data,
        example,
        base_scores,
        top_k=args.top_k,
    )
    blend_metrics = score_query_scores(
        data,
        example,
        blend_scores,
        top_k=args.top_k,
    )
    base_ndcg = float(base_metrics.get('ndcg_at_10', 0.0))
    blend_ndcg = float(blend_metrics.get('ndcg_at_10', 0.0))
    return {
        'base_metrics': base_metrics,
        'blend_metrics': blend_metrics,
        'features': [float(value) for value in example.context_features],
        'label': int(blend_ndcg > base_ndcg + 1.0e-12),
        'qid': example.qid,
        'split': example.split,
        'task': example.task,
    }


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def train_query_gate(
    records: Sequence[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    train_records = [row for row in records if row['split'] == 'train']
    if not train_records:
        raise ValueError('no train records for query gate')
    x_raw = np.asarray([row['features'] for row in train_records], dtype=np.float32)
    y = np.asarray([row['label'] for row in train_records], dtype=np.float32)
    mean = np.mean(x_raw, axis=0)
    std = np.std(x_raw, axis=0)
    std = np.where(std < 1.0e-6, 1.0, std)
    x = (x_raw - mean[None, :]) / std[None, :]
    weights = np.zeros((x.shape[1],), dtype=np.float32)
    positive_rate = float(np.mean(y))
    bias = math.log(max(positive_rate, 1.0e-6) / max(1.0 - positive_rate, 1.0e-6))
    losses = []
    lr = float(args.gate_learning_rate)
    l2 = float(args.l2)
    for epoch in range(1, int(args.gate_epochs) + 1):
        logits = x @ weights + bias
        probs = sigmoid(logits)
        grad = (probs - y) / max(len(y), 1)
        grad_w = x.T @ grad + l2 * weights
        grad_b = float(np.sum(grad))
        weights = (weights - lr * grad_w).astype(np.float32)
        bias = float(bias - lr * grad_b)
        if epoch == 1 or epoch == args.gate_epochs or epoch % 25 == 0:
            loss = -np.mean(
                y * np.log(np.clip(probs, 1.0e-9, 1.0))
                + (1.0 - y) * np.log(np.clip(1.0 - probs, 1.0e-9, 1.0)),
            )
            loss += 0.5 * l2 * float(weights @ weights)
            losses.append({'epoch': epoch, 'loss': round(float(loss), 6)})
    probs = sigmoid(x @ weights + bias)
    base_ndcg = np.asarray([
        float(row['base_metrics'].get('ndcg_at_10', 0.0))
        for row in train_records
    ])
    blend_ndcg = np.asarray([
        float(row['blend_metrics'].get('ndcg_at_10', 0.0))
        for row in train_records
    ])
    base_recall = np.asarray([
        float(row['base_metrics'].get('recall_at_100', 0.0))
        for row in train_records
    ])
    blend_recall = np.asarray([
        float(row['blend_metrics'].get('recall_at_100', 0.0))
        for row in train_records
    ])
    threshold_rows = []
    best_row = None
    for threshold in np.linspace(0.0, 1.0, 101):
        selected = probs >= float(threshold)
        selected_ndcg = np.where(selected, blend_ndcg, base_ndcg)
        selected_recall = np.where(selected, blend_recall, base_recall)
        row = {
            'selected_fraction': round(float(np.mean(selected)), 5),
            'threshold': round(float(threshold), 5),
            'train_ndcg_at_10': round(float(np.mean(selected_ndcg)), 6),
            'train_recall_at_100': round(float(np.mean(selected_recall)), 6),
        }
        threshold_rows.append(row)
        if best_row is None:
            best_row = row
            continue
        best_key = (
            best_row['train_ndcg_at_10'],
            best_row['train_recall_at_100'],
            -abs(best_row['selected_fraction'] - 0.5),
        )
        row_key = (
            row['train_ndcg_at_10'],
            row['train_recall_at_100'],
            -abs(row['selected_fraction'] - 0.5),
        )
        if row_key > best_key:
            best_row = row
    assert best_row is not None
    return {
        'alpha': float(args.gate_alpha),
        'bias': float(bias),
        'feature_names': list(GATE_FEATURE_NAMES),
        'losses': losses,
        'mean': [float(value) for value in mean.tolist()],
        'positive_rate': round(positive_rate, 6),
        'record_count': len(records),
        'std': [float(value) for value in std.tolist()],
        'threshold': float(best_row['threshold']),
        'threshold_search': threshold_rows,
        'train_record_count': len(train_records),
        'train_selection': best_row,
        'weights': [float(value) for value in weights.tolist()],
    }


def gate_probability(features: np.ndarray, gate_model: dict[str, Any]) -> float:
    mean = np.asarray(gate_model['mean'], dtype=np.float32)
    std = np.asarray(gate_model['std'], dtype=np.float32)
    weights = np.asarray(gate_model['weights'], dtype=np.float32)
    x = (features.astype(np.float32) - mean) / std
    logit = float(x @ weights + float(gate_model['bias']))
    return float(sigmoid(np.asarray([logit], dtype=np.float32))[0])


def collect_task_pair_diffs(
    data: TaskData,
    *,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, int]]:
    qid_to_index = {qid: index for index, qid in enumerate(data.query_ids)}
    diffs: list[np.ndarray] = []
    gate_records: list[dict[str, Any]] = []
    anchor_diffs: list[float] = []
    counts = {'heldout_queries': 0, 'qrels': len(data.qrels), 'train_queries': 0}
    for qid in data.qrels:
        query_index = qid_to_index.get(qid)
        if query_index is None:
            continue
        example = query_example(data, args=args, query_index=query_index)
        counts[f'{example.split}_queries'] += 1
        gate_records.append(gate_record_from_example(data, example, args=args))
        one_diffs, one_anchor_diffs = collect_pair_diffs_from_example(
            example,
            args=args,
        )
        diffs.extend(one_diffs)
        anchor_diffs.extend(one_anchor_diffs)
    if not diffs:
        return (
            np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            gate_records,
            counts,
        )
    return (
        np.asarray(diffs, dtype=np.float32),
        np.asarray(anchor_diffs, dtype=np.float32),
        gate_records,
        counts,
    )


def train_residual(
    diffs: np.ndarray,
    anchor_diffs: np.ndarray,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    weights = np.zeros((diffs.shape[1],), dtype=np.float32)
    losses = []
    lr = float(args.learning_rate)
    scale = float(args.residual_scale)
    l2 = float(args.l2)
    for epoch in range(1, int(args.epochs) + 1):
        logits = anchor_diffs + scale * (diffs @ weights)
        losses_epoch = np.logaddexp(0.0, -logits)
        probs = 1.0 / (1.0 + np.exp(np.clip(logits, -50.0, 50.0)))
        grad = -scale * np.mean(diffs * probs[:, None], axis=0)
        grad = grad + l2 * weights
        weights = (weights - lr * grad).astype(np.float32)
        loss = float(np.mean(losses_epoch) + 0.5 * l2 * float(weights @ weights))
        if epoch == 1 or epoch == args.epochs or epoch % 10 == 0:
            losses.append({'epoch': epoch, 'loss': round(loss, 6)})
    return {
        'feature_names': list(FEATURE_NAMES),
        'losses': losses,
        'pair_count': int(len(diffs)),
        'weights': [float(value) for value in weights.tolist()],
    }


def ranking_from_scores(
    doc_ids: Sequence[str],
    indices: np.ndarray,
    scores: np.ndarray,
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    if len(indices) == 0:
        return []
    order = np.argsort(-scores, kind='mergesort')[:top_k]
    return [
        (str(doc_ids[int(indices[int(offset)])]), float(scores[int(offset)]))
        for offset in order.tolist()
    ]


def fixed_zblend_ranking(
    data: TaskData,
    example: QueryExample,
    *,
    alpha: float,
    top_k: int,
) -> list[tuple[str, float]]:
    scores = zscore(example.base_scores) + float(alpha) * zscore(example.bm25_scores)
    return ranking_from_full_scores(data.doc_ids, scores, top_k=top_k)


def trained_ranking(
    data: TaskData,
    example: QueryExample,
    *,
    args: argparse.Namespace,
    weights: np.ndarray,
) -> list[tuple[str, float]]:
    scores = (
        example.features[:, 0]
        + float(args.residual_scale) * (example.features @ weights)
    )
    return ranking_from_scores(
        data.doc_ids,
        example.candidate_indices,
        scores,
        top_k=args.top_k,
    )


def gated_ranking(
    data: TaskData,
    example: QueryExample,
    *,
    args: argparse.Namespace,
    gate_model: dict[str, Any],
) -> list[tuple[str, float]]:
    probability = gate_probability(example.context_features, gate_model)
    threshold = float(gate_model['threshold'])
    alpha = float(args.gate_alpha) if probability >= threshold else 0.0
    return fixed_zblend_ranking(data, example, alpha=alpha, top_k=args.top_k)


def full_source_rankings(
    data: TaskData,
    *,
    args: argparse.Namespace,
    query_index: int,
    source: str,
) -> list[tuple[str, float]]:
    if source == 'exact_dense':
        scores = data.query_matrix[query_index] @ data.doc_matrix.T
    elif source == 'm549_tail768':
        scores = data.query_m549[query_index] @ data.doc_m549.T
    elif source == 'row_int8':
        doc = quantize_symmetric(data.doc_matrix, qmax=127)
        query = quantize_symmetric(data.query_matrix[[query_index]], qmax=127)[0]
        scores = query @ doc.T
    elif source == 'bm25':
        scores = data.bm25_index.score_query(data.query_texts[query_index])
    else:
        raise ValueError(f'unknown full source: {source}')
    indices = top_indices(scores, top_k=args.top_k)
    return [
        (str(data.doc_ids[int(index)]), float(scores[int(index)]))
        for index in indices.tolist()
    ]


def split_qrels(
    qrels: dict[str, dict[str, float]],
    query_splits: dict[str, str],
    split: str,
) -> dict[str, dict[str, float]]:
    if split == 'all':
        return qrels
    return {
        query_id: rels
        for query_id, rels in qrels.items()
        if query_splits.get(query_id) == split
    }


def score_split_sources(
    *,
    data: TaskData,
    query_splits: dict[str, str],
    rankings_by_source: dict[str, dict[str, list[tuple[str, float]]]],
) -> list[dict[str, Any]]:
    rows = []
    for split in ['train', 'heldout', 'all']:
        split_rels = split_qrels(data.qrels, query_splits, split)
        if not split_rels:
            continue
        for source, rankings in rankings_by_source.items():
            row = score_source(rankings=rankings, qrels=split_rels)
            row['source'] = source
            row['split'] = split
            row['queries'] = len(split_rels)
            rows.append(row)
    return rows


def evaluate_task(
    data: TaskData,
    *,
    args: argparse.Namespace,
    gate_model: dict[str, Any],
    weights: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    qid_to_index = {qid: index for index, qid in enumerate(data.query_ids)}
    query_splits: dict[str, str] = {}
    counts = {'heldout_queries': 0, 'qrels': len(data.qrels), 'train_queries': 0}
    gate_source = f'm550_trained_gate_a{int(round(args.gate_alpha * 100)):03d}'
    rankings_by_source: dict[str, dict[str, list[tuple[str, float]]]] = {
        'exact_dense': {},
        'm549_tail768': {},
        'bm25': {},
        gate_source: {},
        'm550_trained_residual': {},
    }
    for alpha in parse_float_csv(args.fixed_alphas):
        rankings_by_source[f'm549_bm25_zblend_a{int(round(alpha * 100)):03d}'] = {}
    for qid in data.qrels:
        query_index = qid_to_index.get(qid)
        if query_index is None:
            continue
        example = query_example(data, args=args, query_index=query_index)
        query_splits[qid] = example.split
        counts[f'{example.split}_queries'] += 1
        rankings_by_source['exact_dense'][qid] = full_source_rankings(
            data,
            args=args,
            query_index=query_index,
            source='exact_dense',
        )
        rankings_by_source['m549_tail768'][qid] = full_source_rankings(
            data,
            args=args,
            query_index=query_index,
            source='m549_tail768',
        )
        rankings_by_source['bm25'][qid] = full_source_rankings(
            data,
            args=args,
            query_index=query_index,
            source='bm25',
        )
        for alpha in parse_float_csv(args.fixed_alphas):
            source = f'm549_bm25_zblend_a{int(round(alpha * 100)):03d}'
            rankings_by_source[source][qid] = fixed_zblend_ranking(
                data,
                example,
                alpha=alpha,
                top_k=args.top_k,
            )
        rankings_by_source['m550_trained_residual'][qid] = trained_ranking(
            data,
            example,
            args=args,
            weights=weights,
        )
        rankings_by_source[gate_source][qid] = gated_ranking(
            data,
            example,
            args=args,
            gate_model=gate_model,
        )
    rows = score_split_sources(
        data=data,
        query_splits=query_splits,
        rankings_by_source=rankings_by_source,
    )
    return rows, counts


def metric_mean(rows: Sequence[dict[str, Any]], metric: str) -> float:
    return round(float(np.mean([
        float(row['metrics'].get(metric, 0.0))
        for row in rows
    ])), 5)


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for unit in units:
        for row in unit['rows']:
            grouped.setdefault((row['split'], row['source']), []).append(row)
    macro = {}
    for (split, source), rows in sorted(grouped.items()):
        macro.setdefault(split, {})[source] = {
            'map_at_100': metric_mean(rows, 'map_at_100'),
            'mrr_at_20': metric_mean(rows, 'mrr_at_20'),
            'ndcg_at_10': metric_mean(rows, 'ndcg_at_10'),
            'recall_at_100': metric_mean(rows, 'recall_at_100'),
            'tasks': len(rows),
        }
    for split, rows in macro.items():
        exact = rows.get('exact_dense', {})
        exact_ndcg = float(exact.get('ndcg_at_10', 0.0))
        exact_recall = float(exact.get('recall_at_100', 0.0))
        for row in rows.values():
            row['delta_ndcg_at_10_vs_exact'] = round(
                row['ndcg_at_10'] - exact_ndcg,
                5,
            )
            row['delta_recall_at_100_vs_exact'] = round(
                row['recall_at_100'] - exact_recall,
                5,
            )
    return macro


def selected_heldout(summary: dict[str, Any]) -> dict[str, Any] | None:
    heldout = summary.get('heldout', {})
    if not heldout:
        return None
    candidates = [
        {'source': source, **row}
        for source, row in heldout.items()
        if source != 'exact_dense'
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (
            float(row['ndcg_at_10']),
            float(row['recall_at_100']),
            float(row['map_at_100']),
        ),
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']['macro']
    selected = payload['summary'].get('selected_heldout')
    lines = [
        '# M550 BM25-Aware Trained Fusion',
        '',
        'M550 evaluates fixed BM25 z-blends plus trained BM25-aware',
        'adaptation over M549 candidate unions.  The free residual is kept',
        'as a negative control; the safer trained path is a query-level gate.',
        'It uses qrels only for train queries; heldout queries are the',
        'promotion surface.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Train fraction: `{payload['config']['train_fraction']}`",
        f"- Candidate top-k: `{payload['config']['candidate_top_k']}`",
        f"- Residual scale: `{payload['config']['residual_scale']}`",
        f"- Epochs: `{payload['config']['epochs']}`",
        f"- Pair count: `{payload['training']['pair_count']}`",
        f"- Gate alpha: `{payload['config']['gate_alpha']}`",
        f"- Gate threshold: `{payload['query_gate']['threshold']:.5f}`",
        (
            '- Gate train selected fraction: '
            f"`{payload['query_gate']['train_selection']['selected_fraction']:.5f}`"
        ),
        '',
        '## Heldout Selection',
        '',
    ]
    if selected:
        lines.extend([
            f"- Best heldout source: `{selected['source']}`",
            f"- Heldout NDCG@10: `{selected['ndcg_at_10']:.5f}`",
            (
                '- Heldout delta NDCG@10 vs exact dense: '
                f"`{selected['delta_ndcg_at_10_vs_exact']:.5f}`"
            ),
            (
                '- Heldout delta Recall@100 vs exact dense: '
                f"`{selected['delta_recall_at_100_vs_exact']:.5f}`"
            ),
        ])
    else:
        lines.append('- No heldout rows were produced.')
    for split in ['heldout', 'train', 'all']:
        rows = summary.get(split, {})
        if not rows:
            continue
        lines.extend([
            '',
            f'## {split.title()} Macro',
            '',
            '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | dNDCG | dR@100 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for source, row in sorted(rows.items()):
            lines.append(
                f'| `{source}` | {row["ndcg_at_10"]:.5f} | '
                f'{row["map_at_100"]:.5f} | {row["recall_at_100"]:.5f} | '
                f'{row["mrr_at_20"]:.5f} | '
                f'{row["delta_ndcg_at_10_vs_exact"]:.5f} | '
                f'{row["delta_recall_at_100_vs_exact"]:.5f} |',
            )
    lines.extend([
        '',
        '## Residual Weights',
        '',
        '| Feature | Weight |',
        '| --- | ---: |',
    ])
    weights = payload['training']['weights']
    for name, weight in zip(FEATURE_NAMES, weights, strict=True):
        lines.append(f'| `{name}` | {float(weight):.6f} |')
    lines.extend([
        '',
        '## Query Gate Weights',
        '',
        '| Feature | Weight |',
        '| --- | ---: |',
    ])
    gate_weights = payload['query_gate']['weights']
    for name, weight in zip(GATE_FEATURE_NAMES, gate_weights, strict=True):
        lines.append(f'| `{name}` | {float(weight):.6f} |')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    task_roots = [args.shared_root / task for task in parse_csv(args.tasks)]
    for root in task_roots:
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')

    diff_chunks = []
    gate_records = []
    anchor_chunks = []
    first_pass_units = []
    for root in task_roots:
        data = load_task(root, args=args)
        task_diffs, task_anchor_diffs, task_gate_records, counts = (
            collect_task_pair_diffs(
                data,
                args=args,
            )
        )
        if len(task_diffs):
            diff_chunks.append(task_diffs)
            anchor_chunks.append(task_anchor_diffs)
        gate_records.extend(task_gate_records)
        first_pass_units.append({'task': data.task, **counts})
    if not diff_chunks:
        raise ValueError('no training pairs collected')
    diffs = np.concatenate(diff_chunks, axis=0)
    anchor_diffs = np.concatenate(anchor_chunks, axis=0)
    training = train_residual(diffs, anchor_diffs, args=args)
    query_gate = train_query_gate(gate_records, args=args)
    weights = np.asarray(training['weights'], dtype=np.float32)

    units = []
    for root in task_roots:
        data = load_task(root, args=args)
        rows, counts = evaluate_task(
            data,
            args=args,
            gate_model=query_gate,
            weights=weights,
        )
        units.append({
            **counts,
            'rows': rows,
            'task': data.task,
        })
    macro = summarize(units)
    payload = {
        'config': {
            'bm25_b': float(args.bm25_b),
            'bm25_k1': float(args.bm25_k1),
            'candidate_top_k': int(args.candidate_top_k),
            'doc_limit': int(args.doc_limit),
            'epochs': int(args.epochs),
            'fixed_alphas': args.fixed_alphas,
            'gate_alpha': float(args.gate_alpha),
            'gate_epochs': int(args.gate_epochs),
            'gate_learning_rate': float(args.gate_learning_rate),
            'l2': float(args.l2),
            'learning_rate': float(args.learning_rate),
            'm549_tail_gamma': float(args.m549_tail_gamma),
            'm549_tail_top_k': int(args.m549_tail_top_k),
            'query_limit': int(args.query_limit),
            'residual_scale': float(args.residual_scale),
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'tasks': parse_csv(args.tasks),
            'top_k': int(args.top_k),
            'train_fraction': float(args.train_fraction),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'first_pass_units': first_pass_units,
        'summary': {
            'macro': macro,
            'selected_heldout': selected_heldout(macro),
        },
        'query_gate': query_gate,
        'training': training,
        'units': units,
    }
    output_root = args.output_root
    write_json(output_root / args.json_name, payload)
    render_markdown(output_root / args.report_name, payload)
    log(f'wrote {output_root / args.json_name}')
    log(f'wrote {output_root / args.report_name}')


if __name__ == '__main__':
    main()
