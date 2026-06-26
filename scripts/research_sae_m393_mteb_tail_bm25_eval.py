#!/usr/bin/env python3
"""Evaluate the M392 tail-sketch + BM25 route on materialized MTEB tasks.

This is a read-only MTEB-side evaluator. It reuses existing
``documents.jsonl``, ``queries.jsonl`` and ``quality_qrels.json`` task roots,
then scores the current best dense-coordinate runtime route:

- pca-doc rotated signed-coordinate admission;
- active coordinate dot + joint-PCA dense-tail sketch rerank;
- BM25 candidate union;
- fixed z-score blend with a small BM25 weight.

No qrels are used for projection, admission, or fusion-policy selection.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


DEFAULT_SHARED_ROOT = Path(
    '/home/huoju/leask/runs/'
    'mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks',
)
DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m393-mteb-tail-bm25-eval')
DEFAULT_TASKS = (
    'ArguAna',
    'CQADupstackGamingRetrieval',
    'CQADupstackUnixRetrieval',
    'ClimateFEVERHardNegatives',
    'FEVERHardNegatives',
    'FiQA2018',
    'HotpotQAHardNegatives',
    'SCIDOCS',
    'TRECCOVID',
    'Touche2020Retrieval.v3',
)
DEFAULT_K_VALUES = (1, 3, 5, 10, 20, 100, 1000)
TOKEN_RE = re.compile(r'[a-z0-9]+')


@dataclass
class MatrixRows:
    ids: list[str]
    matrix: np.ndarray
    texts: list[str]


@dataclass
class QuantizedSketch:
    values: np.ndarray
    scales: np.ndarray
    logical_bytes: int

    def rows_dot(self, rows: np.ndarray, query: np.ndarray) -> np.ndarray:
        if len(rows) == 0:
            return np.empty((0,), dtype=np.float32)
        selected = self.values[rows].astype(np.float32)
        return (selected * self.scales[None, :]) @ query


@dataclass
class CoordinateHeads:
    positive: np.ndarray
    negative: np.ndarray
    prefix: int

    def candidates(self, query_sparse: np.ndarray) -> np.ndarray:
        dims = np.flatnonzero(query_sparse)
        if len(dims) == 0:
            return np.empty((0,), dtype=np.int64)
        chunks = []
        for dim in dims.tolist():
            if float(query_sparse[int(dim)]) >= 0.0:
                chunks.append(self.positive[int(dim)])
            else:
                chunks.append(self.negative[int(dim)])
        if not chunks:
            return np.empty((0,), dtype=np.int64)
        return np.unique(np.concatenate(chunks).astype(np.int64))


@dataclass
class BM25Index:
    postings: dict[str, list[tuple[int, int]]]
    doc_lengths: np.ndarray
    idf: dict[str, float]
    avg_doc_length: float
    doc_count: int
    k1: float
    b: float

    def score_query(self, query_text: str) -> np.ndarray:
        scores = np.zeros((self.doc_count,), dtype=np.float32)
        tokens = tokenize(query_text)
        if not tokens:
            return scores
        for term, query_tf in Counter(tokens).items():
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
        description='Run M392 best route on materialized MTEB retrieval tasks.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', nargs='+', default=list(DEFAULT_TASKS))
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--blend-alpha', type=float, default=0.10)
    parser.add_argument(
        '--blend-alphas',
        default='',
        help=(
            'Comma-separated BM25 alpha sweep. When empty, --blend-alpha is '
            'used for backward-compatible single-alpha output.'
        ),
    )
    parser.add_argument(
        '--gate-policies',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Evaluate qrels-free query/candidate alpha gates.',
    )
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--seed', type=int, default=393)
    parser.add_argument('--report-name', default='m393_mteb_tail_bm25.md')
    parser.add_argument('--json-name', default='m393_mteb_tail_bm25.json')
    parser.add_argument(
        '--max-tasks',
        type=int,
        default=0,
        help='Debug limit after task filtering.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m393] {message}', flush=True)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def parse_float_csv(raw: str) -> list[float]:
    values = []
    for item in raw.split(','):
        item = item.strip()
        if item:
            values.append(float(item))
    if not values:
        raise ValueError('float csv must not be empty')
    return values


def alpha_suffix(alpha: float) -> str:
    return f'a{int(round(alpha * 100)):03d}'


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def inspect_jsonl(path: Path) -> tuple[int, int]:
    count = 0
    dim = 0
    for row in iter_jsonl(path):
        vector = row.get('embedding') or []
        if not isinstance(vector, list) or not vector:
            continue
        if dim == 0:
            dim = len(vector)
        elif len(vector) != dim:
            raise ValueError(f'{path}: inconsistent embedding dims')
        count += 1
    if count == 0 or dim == 0:
        raise ValueError(f'{path}: no embedding rows')
    return count, dim


def load_matrix_rows(path: Path) -> MatrixRows:
    count, dim = inspect_jsonl(path)
    matrix = np.empty((count, dim), dtype=np.float32)
    ids: list[str] = []
    texts: list[str] = []
    row_index = 0
    for row in iter_jsonl(path):
        vector = row.get('embedding') or []
        if not isinstance(vector, list) or not vector:
            continue
        ids.append(str(row.get('id') or row.get('record_id')))
        texts.append(str(row.get('text') or ''))
        matrix[row_index] = np.asarray(vector, dtype=np.float32)
        row_index += 1
    return MatrixRows(ids=ids, matrix=l2_normalize(matrix), texts=texts)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms <= 0.0] = 1.0
    matrix /= norms
    return matrix


def load_qrels(path: Path, *, query_ids: set[str], doc_ids: set[str]) -> dict[str, dict[str, float]]:
    payload = read_json(path)
    qrels: dict[str, dict[str, float]] = {}
    for query_id, values in payload.items():
        if str(query_id) not in query_ids or not isinstance(values, dict):
            continue
        present = {
            str(doc_id): float(score)
            for doc_id, score in values.items()
            if str(doc_id) in doc_ids and float(score) > 0.0
        }
        if present:
            qrels[str(query_id)] = present
    return qrels


def top_indices(scores: np.ndarray, *, top_k: int) -> np.ndarray:
    limit = min(int(top_k), int(scores.shape[0]))
    if limit <= 0:
        return np.empty((0,), dtype=np.int64)
    if limit == scores.shape[0]:
        selected = np.arange(scores.shape[0])
    else:
        selected = np.argpartition(-scores, limit - 1)[:limit]
    return np.asarray(
        sorted(
            (int(index) for index in selected.tolist()),
            key=lambda index: (-float(scores[index]), index),
        ),
        dtype=np.int64,
    )


def pca_rotation(doc_matrix: np.ndarray) -> np.ndarray:
    covariance = (doc_matrix.T @ doc_matrix) / float(max(len(doc_matrix) - 1, 1))
    values, vectors = np.linalg.eigh(covariance.astype(np.float64))
    order = np.argsort(-values, kind='mergesort')
    return vectors[:, order].astype(np.float32)


def topk_sparse(matrix: np.ndarray, *, active_dims: int, normalize: bool) -> np.ndarray:
    active = min(int(active_dims), matrix.shape[1])
    if active >= matrix.shape[1]:
        output = matrix.astype(np.float32, copy=True)
    else:
        indices = np.argpartition(np.abs(matrix), -active, axis=1)[:, -active:]
        output = np.zeros_like(matrix, dtype=np.float32)
        rows = np.arange(matrix.shape[0])[:, None]
        output[rows, indices] = matrix[rows, indices]
    if normalize:
        return l2_normalize(output)
    return output


def covariance_matrix(matrix: np.ndarray) -> np.ndarray:
    return (matrix.T @ matrix) / float(max(len(matrix) - 1, 1))


def normalized_covariance(matrix: np.ndarray) -> np.ndarray:
    covariance = covariance_matrix(matrix)
    trace = float(np.trace(covariance))
    if trace <= 1.0e-12:
        return covariance
    return covariance / trace


def split_projection_queries(
    query_count: int,
    *,
    fraction: float,
    seed: int,
) -> np.ndarray:
    if fraction >= 1.0:
        return np.arange(query_count, dtype=np.int64)
    if fraction <= 0.0:
        raise ValueError('projection query fraction must be positive')
    rng = np.random.default_rng(seed)
    shuffled = np.arange(query_count, dtype=np.int64)
    rng.shuffle(shuffled)
    selected_count = max(1, int(round(query_count * fraction)))
    return np.asarray(sorted(shuffled[:selected_count]), dtype=np.int64)


def joint_projection(
    *,
    doc_tail: np.ndarray,
    query_full: np.ndarray,
    sketch_dims: int,
) -> np.ndarray:
    covariance = (
        normalized_covariance(doc_tail)
        + normalized_covariance(query_full)
    )
    values, vectors = np.linalg.eigh(covariance.astype(np.float64))
    order = np.argsort(-values, kind='mergesort')[:sketch_dims]
    return vectors[:, order].astype(np.float32)


def quantize_sketch(matrix: np.ndarray) -> QuantizedSketch:
    scales = np.max(np.abs(matrix), axis=0).astype(np.float32) / 127.0
    scales[scales <= 1.0e-12] = 1.0
    values = np.clip(np.round(matrix / scales[None, :]), -127.0, 127.0)
    values_i8 = values.astype(np.int8)
    return QuantizedSketch(
        values=values_i8,
        scales=scales,
        logical_bytes=int(values_i8.size + scales.nbytes),
    )


def build_coordinate_heads(
    doc_sparse: np.ndarray,
    *,
    prefix: int,
) -> CoordinateHeads:
    dims = doc_sparse.shape[1]
    positive = np.empty((dims, prefix), dtype=np.int32)
    negative = np.empty((dims, prefix), dtype=np.int32)
    all_indices = np.arange(doc_sparse.shape[0], dtype=np.int32)
    for dim in range(dims):
        column = doc_sparse[:, dim]
        positive[dim] = signed_head(
            column,
            prefix=prefix,
            positive=True,
            fallback=all_indices,
        )
        negative[dim] = signed_head(
            column,
            prefix=prefix,
            positive=False,
            fallback=all_indices,
        )
    return CoordinateHeads(positive=positive, negative=negative, prefix=prefix)


def signed_head(
    column: np.ndarray,
    *,
    prefix: int,
    positive: bool,
    fallback: np.ndarray,
) -> np.ndarray:
    if positive:
        candidate = np.flatnonzero(column > 0.0)
        values = column[candidate]
        order_sign = -1.0
    else:
        candidate = np.flatnonzero(column < 0.0)
        values = column[candidate]
        order_sign = 1.0
    if len(candidate) == 0:
        return fallback[:prefix]
    limit = min(prefix, len(candidate))
    if limit == len(candidate):
        selected = np.arange(len(candidate))
    else:
        selected = np.argpartition(order_sign * values, limit - 1)[:limit]
    ordered = sorted(
        selected.tolist(),
        key=lambda index: (
            order_sign * float(values[int(index)]),
            int(candidate[int(index)]),
        ),
    )
    head = candidate[np.asarray(ordered, dtype=np.int64)]
    if len(head) < prefix:
        pad = np.resize(head, prefix - len(head))
        head = np.concatenate([head, pad])
    return head[:prefix].astype(np.int32)


def build_bm25(texts: Sequence[str], *, k1: float, b: float) -> BM25Index:
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_lengths = np.zeros((len(texts),), dtype=np.float32)
    for doc_index, text in enumerate(texts):
        counts = Counter(tokenize(text))
        doc_lengths[doc_index] = float(sum(counts.values()))
        for term, freq in counts.items():
            postings[term].append((int(doc_index), int(freq)))
    avg_doc_length = float(np.mean(doc_lengths)) if len(doc_lengths) else 1.0
    avg_doc_length = max(avg_doc_length, 1.0)
    doc_count = float(max(len(texts), 1))
    idf = {
        term: math.log1p((doc_count - len(rows) + 0.5) / (len(rows) + 0.5))
        for term, rows in postings.items()
    }
    return BM25Index(
        postings=dict(postings),
        doc_lengths=doc_lengths,
        idf=idf,
        avg_doc_length=avg_doc_length,
        doc_count=len(texts),
        k1=float(k1),
        b=float(b),
    )


def zscore(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values.astype(np.float32)
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std <= 1.0e-12:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - mean) / std).astype(np.float32)


def topk_set(
    doc_indices: np.ndarray,
    scores: np.ndarray,
    *,
    top_k: int,
) -> set[int]:
    if len(doc_indices) == 0:
        return set()
    limit = min(top_k, len(doc_indices))
    order = np.argsort(-scores, kind='mergesort')[:limit]
    return {int(doc_indices[int(index)]) for index in order.tolist()}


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


def choose_gate_alpha(
    *,
    dense_selected: np.ndarray,
    tail_scores: np.ndarray,
    bm25_selected: np.ndarray,
    bm25_scores: np.ndarray,
    policy: str,
) -> float:
    tail_top = topk_set(dense_selected, tail_scores, top_k=50)
    bm25_top = set(int(index) for index in bm25_selected[:50].tolist())
    overlap = (
        len(tail_top & bm25_top) / float(max(min(len(tail_top), len(bm25_top)), 1))
    )
    bm25_margin = score_margin(bm25_scores[bm25_selected], top_k=20)
    tail_margin = score_margin(tail_scores, top_k=20)
    if policy == 'm395_gate_overlap_margin':
        if overlap >= 0.20 or bm25_margin >= tail_margin * 1.15:
            return 0.10
        if overlap <= 0.04 and tail_margin >= bm25_margin:
            return 0.00
        return 0.05
    if policy == 'm395_gate_rescue':
        if bm25_margin >= 1.40 and overlap >= 0.08:
            return 0.15
        if bm25_margin >= 1.10:
            return 0.10
        if tail_margin >= bm25_margin * 1.25:
            return 0.00
        return 0.03
    raise ValueError(f'unknown gate policy: {policy}')


def rows_from_scores(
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


def score_ranking(
    *,
    ranking: Sequence[tuple[str, float]],
    qrels: dict[str, float],
    k_values: Sequence[int],
) -> dict[str, float]:
    relevant = {
        doc_id: float(score)
        for doc_id, score in qrels.items()
        if float(score) > 0.0
    }
    rel_count = len(relevant)
    ordered_docs = [doc_id for doc_id, _score in ranking]
    ideal_scores = sorted(relevant.values(), reverse=True)
    output: dict[str, float] = {}
    for k in k_values:
        top_docs = ordered_docs[:k]
        hits = 0
        precision_sum = 0.0
        dcg = 0.0
        rr = 0.0
        for rank, doc_id in enumerate(top_docs, start=1):
            rel = relevant.get(doc_id, 0.0)
            if rel > 0.0:
                hits += 1
                precision_sum += hits / rank
                if rr == 0.0:
                    rr = 1.0 / rank
            dcg += rel / math.log2(rank + 1)
        idcg = sum(
            score / math.log2(rank + 1)
            for rank, score in enumerate(ideal_scores[:k], start=1)
        )
        output[f'ndcg_at_{k}'] = dcg / idcg if idcg > 0.0 else 0.0
        output[f'map_at_{k}'] = precision_sum / rel_count if rel_count else 0.0
        output[f'recall_at_{k}'] = hits / rel_count if rel_count else 0.0
        output[f'precision_at_{k}'] = hits / k if k else 0.0
        output[f'mrr_at_{k}'] = rr
        output[f'hit_rate_at_{k}'] = 1.0 if hits else 0.0
    output['accuracy'] = output.get('recall_at_1', 0.0)
    return output


def score_source(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    query_scores = [
        score_ranking(
            ranking=rankings.get(query_id, []),
            qrels=rels,
            k_values=DEFAULT_K_VALUES,
        )
        for query_id, rels in qrels.items()
    ]
    metric_names = sorted(query_scores[0]) if query_scores else []
    return {
        'metrics': {
            name: average([row[name] for row in query_scores])
            for name in metric_names
        },
        'queries': len(query_scores),
    }


def average(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 5) if values else 0.0


def mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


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
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'qrel_queries={len(qrels)}',
    )

    log(f'{task}: pca rotation')
    rotation = pca_rotation(documents.matrix)
    doc_rot = documents.matrix @ rotation
    query_rot = queries.matrix @ rotation

    log(f'{task}: sparse active matrices')
    doc_sparse = topk_sparse(
        doc_rot,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        query_rot,
        active_dims=args.active_dims,
        normalize=True,
    )
    doc_active = topk_sparse(
        doc_rot,
        active_dims=args.active_dims,
        normalize=False,
    )
    doc_tail = doc_rot - doc_active

    projection_indices = split_projection_queries(
        len(queries.ids),
        fraction=args.projection_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    log(f'{task}: joint tail projection')
    projection = joint_projection(
        doc_tail=doc_tail,
        query_full=query_rot[projection_indices],
        sketch_dims=args.sketch_dims,
    )
    doc_sketch = quantize_sketch(doc_tail @ projection)
    del doc_tail

    log(f'{task}: coordinate heads')
    heads = build_coordinate_heads(doc_sparse, prefix=args.prefix)

    log(f'{task}: bm25')
    bm25 = build_bm25(
        documents.texts,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )

    doc_count = len(documents.ids)
    dense_budget = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.budget)),
    )
    bm25_budget = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    blend_alphas = (
        parse_float_csv(args.blend_alphas)
        if args.blend_alphas
        else [float(args.blend_alpha)]
    )
    if not args.blend_alphas and abs(float(args.blend_alpha) - 0.10) < 1.0e-12:
        blend_sources = [(float(args.blend_alpha), 'm393_bm25_tail_union_zblend_a010')]
    else:
        blend_sources = [
            (float(alpha), f'm394_bm25_tail_union_zblend_{alpha_suffix(alpha)}')
            for alpha in blend_alphas
        ]
    gate_sources = (
        ['m395_gate_overlap_margin', 'm395_gate_rescue']
        if args.gate_policies
        else []
    )
    rankings: dict[str, dict[str, list[tuple[str, float]]]] = {
        'm393_runtime_tail_256': {},
        'm393_bm25': {},
    }
    for _alpha, source in blend_sources:
        rankings[source] = {}
    for source in gate_sources:
        rankings[source] = {}
    touched: dict[str, list[int]] = defaultdict(list)
    gate_alpha_values: dict[str, list[float]] = defaultdict(list)

    log(f'{task}: query loop')
    for query_index, query_id in enumerate(queries.ids):
        if query_id not in qrels:
            continue
        candidates = heads.candidates(query_sparse[query_index])
        sparse_scores = doc_sparse[candidates] @ query_sparse[query_index]
        selected = select_budget(candidates, sparse_scores, dense_budget)
        tail_scores = dense_tail_scores(
            doc_active=doc_active,
            doc_sketch=doc_sketch,
            projection=projection,
            doc_indices=selected,
            query_full=query_rot[query_index],
        )
        rankings['m393_runtime_tail_256'][query_id] = rows_from_scores(
            doc_ids=documents.ids,
            doc_indices=selected,
            scores=tail_scores,
            top_k=args.top_k,
        )
        touched['m393_runtime_tail_256'].append(len(selected))

        bm25_scores = bm25.score_query(queries.texts[query_index])
        bm25_selected = top_indices(bm25_scores, top_k=bm25_budget)
        rankings['m393_bm25'][query_id] = rows_from_scores(
            doc_ids=documents.ids,
            doc_indices=bm25_selected,
            scores=bm25_scores[bm25_selected],
            top_k=args.top_k,
        )
        touched['m393_bm25'].append(len(bm25_selected))

        union = np.asarray(
            sorted(set(selected.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        union_tail_scores = dense_tail_scores(
            doc_active=doc_active,
            doc_sketch=doc_sketch,
            projection=projection,
            doc_indices=union,
            query_full=query_rot[query_index],
        )
        union_tail_z = zscore(union_tail_scores)
        union_bm25_z = zscore(bm25_scores[union])
        for alpha, source in blend_sources:
            union_scores = (1.0 - alpha) * union_tail_z + alpha * union_bm25_z
            rankings[source][query_id] = rows_from_scores(
                doc_ids=documents.ids,
                doc_indices=union,
                scores=union_scores.astype(np.float32),
                top_k=args.top_k,
            )
            touched[source].append(len(union))

        for source in gate_sources:
            alpha = choose_gate_alpha(
                dense_selected=selected,
                tail_scores=tail_scores,
                bm25_selected=bm25_selected,
                bm25_scores=bm25_scores,
                policy=source,
            )
            union_scores = (1.0 - alpha) * union_tail_z + alpha * union_bm25_z
            rankings[source][query_id] = rows_from_scores(
                doc_ids=documents.ids,
                doc_indices=union,
                scores=union_scores.astype(np.float32),
                top_k=args.top_k,
            )
            touched[source].append(len(union))
            gate_alpha_values[source].append(float(alpha))

    sources = {}
    for source, source_rankings in rankings.items():
        scored = score_source(rankings=source_rankings, qrels=qrels)
        source_touched = [float(value) for value in touched[source]]
        scored['fanout'] = {
            'mean_touched_docs': mean(source_touched),
            'mean_touched_ratio': mean(source_touched) / float(max(doc_count, 1)),
            'max_touched_docs': float(max(source_touched)) if source_touched else 0.0,
        }
        if source in gate_alpha_values:
            values = gate_alpha_values[source]
            scored['gate'] = {
                'mean_alpha': mean(values),
                'alpha_counts': {
                    f'{alpha:.2f}': values.count(alpha)
                    for alpha in sorted(set(values))
                },
            }
        sources[source] = scored

    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': read_json(task_root / 'mteb_retrieval_prepare_summary.json').get(
            'split',
            'test',
        ),
        'subset': read_json(task_root / 'mteb_retrieval_prepare_summary.json').get(
            'subset',
            'default',
        ),
        'task': task,
        'task_root': str(task_root),
    }


def dense_tail_scores(
    *,
    doc_active: np.ndarray,
    doc_sketch: QuantizedSketch,
    projection: np.ndarray,
    doc_indices: np.ndarray,
    query_full: np.ndarray,
) -> np.ndarray:
    if len(doc_indices) == 0:
        return np.empty((0,), dtype=np.float32)
    active_scores = doc_active[doc_indices] @ query_full
    query_sketch = query_full @ projection
    sketch_scores = doc_sketch.rows_dot(doc_indices, query_sketch)
    return (active_scores + sketch_scores).astype(np.float32)


def select_budget(
    doc_indices: np.ndarray,
    scores: np.ndarray,
    budget_docs: int,
) -> np.ndarray:
    if len(doc_indices) <= budget_docs:
        return doc_indices
    order = np.argpartition(-scores, budget_docs - 1)[:budget_docs]
    selected = doc_indices[order]
    selected_scores = scores[order]
    ordered = np.argsort(-selected_scores, kind='mergesort')
    return selected[ordered]


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    task_rows = []
    unit_rows = []
    macro_values: dict[str, list[float]] = defaultdict(list)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            metrics = source_payload['metrics']
            main_score = float(metrics.get('ndcg_at_10', 0.0))
            macro_values[source].append(main_score)
            task_rows.append({
                'main_score': round(main_score, 5),
                'source': source,
                'task': unit['task'],
                'units': 1,
            })
            unit_rows.append({
                'fanout': source_payload.get('fanout', {}),
                'main_metric': 'ndcg_at_10',
                'main_score': round(main_score, 5),
                'metrics': metrics,
                'source': source,
                'split': unit['split'],
                'subset': unit['subset'],
                'task': unit['task'],
            })
    source_macro = {
        source: {
            'main_score': average(values),
            'tasks': len(values),
        }
        for source, values in sorted(macro_values.items())
    }
    return {
        'source_macro': source_macro,
        'task_rows': sorted(task_rows, key=lambda row: (row['task'], row['source'])),
        'unit_rows': sorted(unit_rows, key=lambda row: (row['task'], row['source'])),
    }


def fmt_float(value: Any) -> str:
    if value is None:
        return 'pending'
    return f'{float(value):.5f}'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M393 MTEB Tail-Sketch + BM25 Matrix',
        '',
        'This report scores the current M392 best runtime route on the '
        'materialized MTEB English retrieval tasks.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Sketch dims: `{payload['config']['sketch_dims']}`",
        f"- Dense budget: `{payload['config']['budget']}`",
        f"- BM25 budget: `{payload['config']['bm25_budget']}`",
        f"- Blend alpha: `{payload['config']['blend_alpha']}`",
        f"- Projection query fraction: "
        f"`{payload['config']['projection_query_fraction']}`",
        '',
        '## Macro Mean',
        '',
        '| Source | Main NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in payload['summary']['source_macro'].items():
        lines.append(
            f"| `{source}` | {fmt_float(row['main_score'])} | "
            f"{row['tasks']} |",
        )
    lines.extend([
        '',
        '## Task Mean',
        '',
        '| Task | Source | Main | NDCG@10 | MAP@100 | R@100 | MRR@10 | Touch |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        metrics = row['metrics']
        fanout = row.get('fanout', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{fmt_float(row['main_score'])} | "
            f"{fmt_float(metrics.get('ndcg_at_10'))} | "
            f"{fmt_float(metrics.get('map_at_100'))} | "
            f"{fmt_float(metrics.get('recall_at_100'))} | "
            f"{fmt_float(metrics.get('mrr_at_10'))} | "
            f"{fmt_float(fanout.get('mean_touched_ratio'))} |",
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    tasks = args.tasks[: args.max_tasks] if args.max_tasks > 0 else args.tasks
    units = []
    for task in tasks:
        task_root = args.shared_root / task
        if not task_root.exists():
            raise FileNotFoundError(task_root)
        unit = run_task(task_root, args=args)
        write_json(
            args.output_root / 'tasks' / task / 'm393_mteb_tail_bm25_scores.json',
            unit,
        )
        units.append(unit)

    payload = {
        'config': {
            'active_dims': args.active_dims,
            'blend_alpha': args.blend_alpha,
            'blend_alphas': args.blend_alphas,
            'bm25_b': args.bm25_b,
            'bm25_budget': args.bm25_budget,
            'bm25_k1': args.bm25_k1,
            'budget': args.budget,
            'prefix': args.prefix,
            'projection_query_fraction': args.projection_query_fraction,
            'gate_policies': args.gate_policies,
            'seed': args.seed,
            'selection_min_k': args.selection_min_k,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': tasks,
            'top_k': args.top_k,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize(units),
        'units': units,
    }
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(json.dumps(payload['summary']['source_macro'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
