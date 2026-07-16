#!/usr/bin/env python3
"""M1970 compact-dense cascade representation oracle.

This experiment keeps the M190 and BM25 candidate sources fixed, reranks their
union with exact dense scores, and asks how small a dense payload can reproduce
that reranking. It deliberately performs no supervised training: qrels are used
only for final metrics and never for projection or candidate construction.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import pickle
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import sparse


TOKEN_RE = re.compile(r'[A-Za-z0-9]+')
METRIC_NAMES = ('ndcg@10', 'map@100', 'recall@100', 'mrr@20')
POPCOUNT_TABLE = np.asarray(
    [int(value).bit_count() for value in range(256)],
    dtype=np.uint8,
)
SIGN_TABLE = (
    2.0
    * (
        (
            np.arange(256, dtype=np.uint16)[:, None]
            >> np.arange(8, dtype=np.uint16)[None, :]
        )
        & 1
    )
    - 1.0
).astype(np.float32)


@dataclass(frozen=True)
class EmbeddingRows:
    ids: tuple[str, ...]
    vectors: np.ndarray
    texts: tuple[str, ...]


@dataclass(frozen=True)
class QuantizedRows:
    values: np.ndarray
    scales: np.ndarray
    dimensions: int
    bits: int
    bytes_per_row: int


@dataclass(frozen=True)
class BinaryRows:
    values: np.ndarray
    scales: np.ndarray | None
    dimensions: int
    bytes_per_row: int


class BM25Index:
    """Read-only wrapper for the M110 full-corpus BM25 cache contract."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.avgdl = float(payload['avgdl'])
        self.b = float(payload['b'])
        self.doc_count = int(payload['doc_count'])
        self.doc_ids = tuple(str(value) for value in payload['doc_ids'])
        self.doc_len = np.asarray(payload['doc_len'], dtype=np.float32)
        self.idf = {
            str(key): float(value)
            for key, value in payload['idf'].items()
        }
        self.k1 = float(payload['k1'])
        self.postings = payload['postings']

    @classmethod
    def load(cls, path: Path) -> 'BM25Index':
        with path.open('rb') as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict):
            raise ValueError(f'{path}: BM25 cache must contain an object')
        return cls(payload)

    @classmethod
    def build(
        cls,
        *,
        doc_ids: Sequence[str],
        doc_texts: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> 'BM25Index':
        from collections import Counter, defaultdict

        if len(doc_ids) != len(doc_texts):
            raise ValueError('BM25 document IDs and texts differ in length')
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_len: list[int] = []
        document_frequency: Counter[str] = Counter()
        for doc_index, text in enumerate(doc_texts):
            counts = Counter(tokenize(text))
            doc_len.append(sum(counts.values()))
            for term, term_frequency in counts.items():
                document_frequency[term] += 1
                postings[term].append((doc_index, int(term_frequency)))
        doc_count = len(doc_ids)
        payload = {
            'avgdl': sum(doc_len) / max(doc_count, 1),
            'b': float(b),
            'doc_count': doc_count,
            'doc_ids': list(doc_ids),
            'doc_len': doc_len,
            'idf': {
                term: math.log(
                    1.0
                    + (doc_count - count + 0.5) / (count + 0.5)
                )
                for term, count in document_frequency.items()
            },
            'k1': float(k1),
            'postings': dict(postings),
        }
        return cls(payload)

    def save(self, path: Path) -> None:
        payload = {
            'avgdl': self.avgdl,
            'b': self.b,
            'doc_count': self.doc_count,
            'doc_ids': list(self.doc_ids),
            'doc_len': self.doc_len.astype(np.int64).tolist(),
            'idf': self.idf,
            'k1': self.k1,
            'postings': dict(self.postings),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        with temporary.open('wb') as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)

    @classmethod
    def load_or_build(
        cls,
        path: Path,
        *,
        doc_ids: Sequence[str],
        doc_texts: Sequence[str],
    ) -> 'BM25Index':
        if path.exists():
            index = cls.load(path)
            if index.doc_ids == tuple(doc_ids):
                log(f'using ID-bound BM25 cache: {path}')
                return index
            log(
                f'ignoring stale BM25 cache with {len(index.doc_ids)} rows: '
                f'{path}'
            )
        log(f'building qrels-free BM25 cache for {len(doc_ids)} documents')
        index = cls.build(doc_ids=doc_ids, doc_texts=doc_texts)
        index.save(path)
        return index

    def search_scored(
        self,
        query: str,
        *,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        scores: dict[int, float] = {}
        for term in tokenize(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for raw_doc_index, raw_tf in self.postings.get(term, ()):
                doc_index = int(raw_doc_index)
                tf = float(raw_tf)
                denominator = tf + self.k1 * (
                    1.0
                    - self.b
                    + self.b * float(self.doc_len[doc_index]) / self.avgdl
                )
                impact = idf * (tf * (self.k1 + 1.0)) / denominator
                scores[doc_index] = scores.get(doc_index, 0.0) + impact
        best = heapq.nlargest(
            int(top_k),
            scores.items(),
            key=lambda item: (item[1], -item[0]),
        )
        return (
            np.asarray([index for index, _score in best], dtype=np.int64),
            np.asarray([score for _index, score in best], dtype=np.float32),
        )

    def search_indices(self, query: str, *, top_k: int) -> np.ndarray:
        indices, _scores = self.search_scored(query, top_k=top_k)
        return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate compact dense reranking over M190+BM25 recall.',
    )
    parser.add_argument('--dataset', default='fiqa')
    parser.add_argument('--dense-documents', type=Path, required=True)
    parser.add_argument('--dense-queries', type=Path, required=True)
    parser.add_argument('--bm25-cache', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--m190-documents', type=Path, required=True)
    parser.add_argument('--m190-queries', type=Path, required=True)
    parser.add_argument('--m190-document-ids', type=Path, required=True)
    parser.add_argument('--m190-query-ids', type=Path, required=True)
    parser.add_argument('--projection-basis', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dimensions', default='32,64,96,128,192,256')
    parser.add_argument('--candidate-depths', default='256,1000')
    parser.add_argument('--quantization', default='float32,float16,int8_row')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--seed', type=int, default=1970)
    parser.add_argument('--clearml-project', default='II42/M1970')
    parser.add_argument(
        '--clearml-task',
        default='m1970a-fiqa-compact-dense-cascade-oracle',
    )
    parser.add_argument('--no-clearml', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[M1970] {message}', flush=True)


def parse_int_csv(raw: str) -> tuple[int, ...]:
    values = tuple(sorted({int(value) for value in raw.split(',') if value}))
    if not values or min(values) <= 0:
        raise ValueError('integer list must contain positive values')
    return values


def parse_str_csv(raw: str) -> tuple[str, ...]:
    values = tuple(value.strip() for value in raw.split(',') if value.strip())
    if not values:
        raise ValueError('string list must not be empty')
    return values


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def load_ids(path: Path) -> tuple[str, ...]:
    values = tuple(
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    )
    if not values or len(values) != len(set(values)):
        raise ValueError(f'{path}: IDs must be non-empty and unique')
    return values


def load_embeddings(path: Path, *, include_texts: bool) -> EmbeddingRows:
    ids: list[str] = []
    vectors: list[np.ndarray] = []
    texts: list[str] = []
    with path.open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row['id'])
            vector = np.asarray(row['embedding'], dtype=np.float32)
            if vector.ndim != 1 or not vector.size:
                raise ValueError(f'{path}:{line_number}: invalid embedding')
            if not np.isfinite(vector).all():
                raise ValueError(f'{path}:{line_number}: non-finite embedding')
            ids.append(row_id)
            vectors.append(vector)
            texts.append(str(row.get('text') or '') if include_texts else '')
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'{path}: embedding IDs must be non-empty and unique')
    dimensions = {vector.shape[0] for vector in vectors}
    if len(dimensions) != 1:
        raise ValueError(f'{path}: inconsistent embedding dimensions')
    return EmbeddingRows(
        ids=tuple(ids),
        vectors=np.stack(vectors).astype(np.float32, copy=False),
        texts=tuple(texts),
    )


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms <= 1.0e-12] = 1.0
    return (matrix / norms).astype(np.float32, copy=False)


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: qrels must contain an object')
    output: dict[str, dict[str, float]] = {}
    for query_id, raw_rels in payload.items():
        if not isinstance(raw_rels, dict):
            continue
        rels = {
            str(doc_id): float(score)
            for doc_id, score in raw_rels.items()
            if float(score) > 0.0
        }
        if rels:
            output[str(query_id)] = rels
    if not output:
        raise ValueError(f'{path}: no positive qrels')
    return output


def top_indices(scores: np.ndarray, *, top_k: int) -> np.ndarray:
    limit = min(int(top_k), int(scores.shape[0]))
    if limit <= 0:
        return np.empty(0, dtype=np.int64)
    if limit == scores.shape[0]:
        candidates = np.arange(scores.shape[0], dtype=np.int64)
    else:
        candidates = np.argpartition(-scores, limit - 1)[:limit]
    return np.asarray(
        sorted(
            (int(index) for index in candidates),
            key=lambda index: (-float(scores[index]), index),
        ),
        dtype=np.int64,
    )


def rank_candidates(
    candidate_indices: Sequence[np.ndarray],
    score_rows: Sequence[np.ndarray],
    *,
    top_k: int,
) -> list[np.ndarray]:
    rankings: list[np.ndarray] = []
    for candidates, scores in zip(candidate_indices, score_rows):
        local = top_indices(np.asarray(scores), top_k=top_k)
        rankings.append(np.asarray(candidates, dtype=np.int64)[local])
    return rankings


def ndcg_at_10(retrieved: Sequence[str], rels: dict[str, float]) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:10], start=1):
        grade = float(rels.get(doc_id, 0.0))
        if grade > 0.0:
            dcg += (math.pow(2.0, grade) - 1.0) / math.log2(rank + 1.0)
    ideal = sum(
        (math.pow(2.0, grade) - 1.0) / math.log2(rank + 1.0)
        for rank, grade in enumerate(
            sorted(rels.values(), reverse=True)[:10],
            start=1,
        )
    )
    return dcg / ideal if ideal > 0.0 else 0.0


def average_precision(retrieved: Sequence[str], rel_docs: set[str]) -> float:
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(retrieved[:100], start=1):
        if doc_id in rel_docs:
            hits += 1
            total += hits / rank
    return total / len(rel_docs) if rel_docs else 0.0


def evaluate_rankings(
    rankings: Sequence[np.ndarray],
    *,
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
) -> dict[str, float]:
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    maps: list[float] = []
    for query_id, ranking in zip(query_ids, rankings):
        rels = qrels[query_id]
        rel_docs = set(rels)
        retrieved = [doc_ids[int(index)] for index in ranking[:100]]
        recalls.append(len(set(retrieved) & rel_docs) / len(rel_docs))
        reciprocal = 0.0
        for rank, doc_id in enumerate(retrieved[:20], start=1):
            if doc_id in rel_docs:
                reciprocal = 1.0 / rank
                break
        mrrs.append(reciprocal)
        ndcgs.append(ndcg_at_10(retrieved, rels))
        maps.append(average_precision(retrieved, rel_docs))
    return {
        'queries': float(len(query_ids)),
        'ndcg@10': statistics.fmean(ndcgs),
        'map@100': statistics.fmean(maps),
        'recall@100': statistics.fmean(recalls),
        'mrr@20': statistics.fmean(mrrs),
    }


def candidate_upper_bound(
    candidates: Sequence[np.ndarray],
    *,
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
) -> float:
    values: list[float] = []
    for query_id, indices in zip(query_ids, candidates):
        candidate_ids = {doc_ids[int(index)] for index in indices}
        rel_docs = set(qrels[query_id])
        values.append(len(candidate_ids & rel_docs) / len(rel_docs))
    return statistics.fmean(values)


def mean_overlap(
    left: Sequence[np.ndarray],
    right: Sequence[np.ndarray],
    *,
    k: int,
) -> float:
    values: list[float] = []
    for left_row, right_row in zip(left, right):
        reference = set(int(value) for value in right_row[:k])
        candidate = set(int(value) for value in left_row[:k])
        if reference:
            values.append(len(candidate & reference) / len(reference))
    return statistics.fmean(values) if values else 0.0


def quantize_rows(matrix: np.ndarray, *, bits: int = 8) -> QuantizedRows:
    if bits not in (4, 8):
        raise ValueError('row quantization supports 4 or 8 bits')
    max_code = (1 << (bits - 1)) - 1
    scales = np.max(np.abs(matrix), axis=1).astype(np.float32) / max_code
    scales[scales <= 1.0e-12] = 1.0
    codes = np.clip(
        np.rint(matrix / scales[:, None]),
        -max_code,
        max_code,
    ).astype(np.int8)
    if bits == 4:
        unsigned = (codes + max_code).astype(np.uint8)
        low = unsigned[:, 0::2]
        high = np.zeros_like(low)
        high[:, :unsigned[:, 1::2].shape[1]] = unsigned[:, 1::2]
        values = low | (high << 4)
    else:
        values = codes
    return QuantizedRows(
        values=values,
        scales=scales,
        dimensions=int(matrix.shape[1]),
        bits=bits,
        bytes_per_row=int(math.ceil(matrix.shape[1] * bits / 8.0) + 4),
    )


def binarize_rows(matrix: np.ndarray, *, scaled: bool) -> BinaryRows:
    values = np.packbits(matrix >= 0.0, axis=1, bitorder='little')
    scales = None
    if scaled:
        scales = np.mean(np.abs(matrix), axis=1).astype(np.float32)
        scales[scales <= 1.0e-12] = 1.0
    return BinaryRows(
        values=values,
        scales=scales,
        dimensions=int(matrix.shape[1]),
        bytes_per_row=int(values.shape[1] + (4 if scaled else 0)),
    )


def binary_hamming_scores(
    documents: BinaryRows,
    query: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    query_bits = np.packbits(query >= 0.0, bitorder='little')
    differences = np.bitwise_xor(documents.values[candidates], query_bits)
    hamming = POPCOUNT_TABLE[differences].sum(axis=1, dtype=np.int32)
    return (
        documents.dimensions - 2.0 * hamming.astype(np.float32)
    )


def binary_scaled_scores(
    documents: BinaryRows,
    query: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    if documents.scales is None:
        raise TypeError('scaled binary rows require document scales')
    byte_count = documents.values.shape[1]
    padded = np.zeros(byte_count * 8, dtype=np.float32)
    padded[:documents.dimensions] = query[:documents.dimensions]
    query_blocks = padded.reshape(byte_count, 8)
    score_table = query_blocks @ SIGN_TABLE.transpose()
    selected = documents.values[candidates]
    positions = np.arange(byte_count, dtype=np.int64)[None, :]
    signed_sum = score_table[positions, selected].sum(axis=1)
    return signed_sum * documents.scales[candidates]


def packed_int4_scores(
    documents: QuantizedRows,
    query: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    if documents.bits != 4:
        raise TypeError('packed INT4 scoring requires four-bit rows')
    byte_count = documents.values.shape[1]
    padded = np.zeros(byte_count * 2, dtype=np.float32)
    padded[:documents.dimensions] = query[:documents.dimensions]
    query_pairs = padded.reshape(byte_count, 2)
    packed_codes = np.arange(256, dtype=np.uint16)
    low_codes = (packed_codes & 0x0F).astype(np.float32) - 7.0
    high_codes = (packed_codes >> 4).astype(np.float32) - 7.0
    score_table = (
        query_pairs[:, 0, None] * low_codes[None, :]
        + query_pairs[:, 1, None] * high_codes[None, :]
    )
    selected = documents.values[candidates]
    positions = np.arange(byte_count, dtype=np.int64)[None, :]
    quantized_sum = score_table[positions, selected].sum(axis=1)
    return quantized_sum * documents.scales[candidates]


def compact_scores(
    documents: np.ndarray | QuantizedRows | BinaryRows,
    query: np.ndarray,
    candidates: np.ndarray,
    *,
    mode: str,
) -> np.ndarray:
    if mode == 'float32':
        selected = np.asarray(documents)[candidates].astype(
            np.float32,
            copy=False,
        )
    elif mode == 'float16':
        selected = np.asarray(documents)[candidates].astype(np.float32)
    elif mode == 'int4_row':
        if not isinstance(documents, QuantizedRows):
            raise TypeError('int4_row requires QuantizedRows')
        return packed_int4_scores(documents, query, candidates)
    elif mode == 'int8_row':
        if not isinstance(documents, QuantizedRows):
            raise TypeError('int8_row requires QuantizedRows')
        if documents.bits != 8:
            raise TypeError('int8_row requires eight-bit rows')
        selected = (
            documents.values[candidates].astype(np.float32)
            * documents.scales[candidates, None]
        )
    elif mode == 'binary_hamming':
        if not isinstance(documents, BinaryRows):
            raise TypeError('binary_hamming requires BinaryRows')
        return binary_hamming_scores(documents, query, candidates)
    elif mode == 'binary_scaled':
        if not isinstance(documents, BinaryRows):
            raise TypeError('binary_scaled requires BinaryRows')
        return binary_scaled_scores(documents, query, candidates)
    else:
        raise ValueError(f'unsupported quantization: {mode}')
    return selected @ query.astype(np.float32, copy=False)


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = left - float(np.mean(left))
    right_centered = right - float(np.mean(right))
    denominator = float(
        np.linalg.norm(left_centered) * np.linalg.norm(right_centered)
    )
    if denominator <= 1.0e-12:
        return 1.0 if np.allclose(left, right) else 0.0
    return float(np.dot(left_centered, right_centered) / denominator)


def exact_principal_basis(
    documents: np.ndarray,
    *,
    dimensions: int,
    report_dimensions: Sequence[int],
    device: str,
) -> tuple[np.ndarray, dict[str, float]]:
    import torch

    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    actual_device = (
        'cuda'
        if device == 'auto' and torch.cuda.is_available()
        else 'cpu' if device == 'auto' else device
    )
    log(f'computing exact uncentered PCA basis on {actual_device}')
    tensor = torch.from_numpy(documents).to(actual_device)
    covariance = tensor.transpose(0, 1) @ tensor
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order]
    basis = eigenvectors[:, order[:dimensions]]
    energy = torch.cumsum(eigenvalues, dim=0) / torch.sum(eigenvalues)
    diagnostics = {
        str(value): float(energy[value - 1].detach().cpu())
        for value in report_dimensions
        if value <= dimensions
    }
    return basis.detach().cpu().numpy().astype(np.float32), diagnostics


def load_principal_basis(
    path: Path,
    *,
    dimensions: int,
    report_dimensions: Sequence[int],
) -> tuple[np.ndarray, dict[str, float]]:
    payload = np.load(path, allow_pickle=False)
    if 'basis' not in payload or 'eigenvalues' not in payload:
        raise ValueError(f'{path}: shared basis is missing arrays')
    basis = np.asarray(payload['basis'], dtype=np.float32)
    eigenvalues = np.asarray(payload['eigenvalues'], dtype=np.float64)
    if basis.ndim != 2 or basis.shape[1] < dimensions:
        raise ValueError(
            f'{path}: basis shape {basis.shape} cannot serve {dimensions}d'
        )
    if eigenvalues.ndim != 1 or eigenvalues.shape[0] < dimensions:
        raise ValueError(f'{path}: invalid eigenvalue vector')
    negative_tolerance = max(float(eigenvalues[0]), 1.0) * 1.0e-7
    if float(np.min(eigenvalues)) < -negative_tolerance:
        raise ValueError(f'{path}: covariance eigenvalues must be non-negative')
    energy = np.cumsum(np.maximum(eigenvalues, 0.0))
    energy /= max(float(energy[-1]), 1.0e-12)
    diagnostics = {
        str(value): float(energy[value - 1])
        for value in report_dimensions
        if value <= dimensions
    }
    return basis[:, :dimensions], diagnostics


def dense_score_matrix(
    queries: np.ndarray,
    documents: np.ndarray,
    *,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    import torch

    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    actual_device = (
        'cuda'
        if device == 'auto' and torch.cuda.is_available()
        else 'cpu' if device == 'auto' else device
    )
    doc_tensor = torch.from_numpy(documents).to(actual_device)
    output = np.empty(
        (queries.shape[0], documents.shape[0]),
        dtype=np.float32,
    )
    for start in range(0, queries.shape[0], batch_size):
        query = torch.from_numpy(queries[start:start + batch_size]).to(
            actual_device,
        )
        output[start:start + query.shape[0]] = (
            query @ doc_tensor.transpose(0, 1)
        ).detach().cpu().numpy()
    return output


def init_clearml(args: argparse.Namespace) -> Any | None:
    if args.no_clearml or not args.clearml_project:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect(
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        )
        return task
    except Exception as exc:  # pragma: no cover - optional service.
        log(f'ClearML unavailable: {exc}')
        return None


def prepare_inputs(
    args: argparse.Namespace,
) -> tuple[
    EmbeddingRows,
    EmbeddingRows,
    sparse.csr_matrix,
    sparse.csr_matrix,
    BM25Index,
    dict[str, dict[str, float]],
]:
    log('loading dense documents')
    dense_documents = load_embeddings(
        args.dense_documents,
        include_texts=True,
    )
    log('loading dense queries')
    dense_queries_all = load_embeddings(
        args.dense_queries,
        include_texts=True,
    )
    m190_document_ids = load_ids(args.m190_document_ids)
    m190_query_ids = load_ids(args.m190_query_ids)
    if dense_documents.ids != m190_document_ids:
        raise ValueError('M190 and dense document IDs/order differ')
    dense_query_by_id = {
        query_id: index
        for index, query_id in enumerate(dense_queries_all.ids)
    }
    missing_queries = set(m190_query_ids) - set(dense_query_by_id)
    if missing_queries:
        raise ValueError(f'dense queries miss IDs: {sorted(missing_queries)[:3]}')
    query_rows = [dense_query_by_id[query_id] for query_id in m190_query_ids]
    dense_queries = EmbeddingRows(
        ids=m190_query_ids,
        vectors=dense_queries_all.vectors[query_rows],
        texts=tuple(dense_queries_all.texts[index] for index in query_rows),
    )
    m190_documents = sparse.load_npz(args.m190_documents).tocsr()
    m190_queries = sparse.load_npz(args.m190_queries).tocsr()
    if m190_documents.shape[0] != len(m190_document_ids):
        raise ValueError('M190 document matrix row count differs from IDs')
    if m190_queries.shape[0] != len(m190_query_ids):
        raise ValueError('M190 query matrix row count differs from IDs')
    bm25 = BM25Index.load_or_build(
        args.bm25_cache,
        doc_ids=dense_documents.ids,
        doc_texts=dense_documents.texts,
    )
    qrels = load_qrels(args.qrels)
    if set(m190_query_ids) != set(qrels):
        missing = sorted(set(m190_query_ids) - set(qrels))[:3]
        extra = sorted(set(qrels) - set(m190_query_ids))[:3]
        raise ValueError(f'M190/qrels query IDs differ: {missing=} {extra=}')
    doc_id_set = set(dense_documents.ids)
    missing_docs = {
        doc_id
        for rels in qrels.values()
        for doc_id in rels
        if doc_id not in doc_id_set
    }
    if missing_docs:
        raise ValueError(f'qrels miss documents: {sorted(missing_docs)[:3]}')
    return (
        dense_documents,
        dense_queries,
        m190_documents,
        m190_queries,
        bm25,
        qrels,
    )


def build_candidate_sources(
    *,
    m190_documents: sparse.csr_matrix,
    m190_queries: sparse.csr_matrix,
    bm25: BM25Index,
    query_texts: Sequence[str],
    max_depth: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    m190_rankings: list[np.ndarray] = []
    bm25_rankings: list[np.ndarray] = []
    for row, query_text in enumerate(query_texts):
        scores = (m190_documents @ m190_queries.getrow(row).transpose())
        dense_scores = np.asarray(scores.toarray()).reshape(-1)
        m190_rankings.append(top_indices(dense_scores, top_k=max_depth))
        bm25_rankings.append(
            bm25.search_indices(query_text, top_k=max_depth),
        )
        if (row + 1) % 100 == 0:
            log(f'candidate queries={row + 1}/{len(query_texts)}')
    return m190_rankings, bm25_rankings


def source_metrics(
    rankings: Sequence[np.ndarray],
    *,
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
) -> dict[str, float]:
    return evaluate_rankings(
        [np.asarray(row[:100], dtype=np.int64) for row in rankings],
        query_ids=query_ids,
        doc_ids=doc_ids,
        qrels=qrels,
    )


def metric_retention(
    candidate: dict[str, float],
    reference: dict[str, float],
) -> dict[str, float]:
    output: dict[str, float] = {}
    for name in METRIC_NAMES:
        baseline = float(reference[name])
        output[name] = (
            float(candidate[name]) / baseline if baseline > 0.0 else 1.0
        )
    return output


def passes_gate(row: dict[str, Any]) -> bool:
    return bool(
        row['overlap_vs_full_rerank@10'] >= 0.98
        and row['overlap_vs_full_rerank@100'] >= 0.98
        and min(row['metric_retention'].values()) >= 0.99
    )


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M1970 compact dense cascade oracle',
        '',
        '## Scope',
        '',
        (
            'This is a zero-training full-corpus representation test. '
            'M190 and BM25 produce a fixed candidate union; qrels are used '
            'only for final metrics. Exact uncentered PCA is fitted on '
            'normalized document embeddings without labels.'
        ),
        '',
        '## Source baselines',
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, metrics in payload['source_baselines'].items():
        lines.append(
            f"| {name} | {metrics['ndcg@10']:.6f} | "
            f"{metrics['map@100']:.6f} | {metrics['recall@100']:.6f} | "
            f"{metrics['mrr@20']:.6f} |"
        )
    lines.extend(
        [
            '',
            '## Candidate and dense-rerank ceilings',
            '',
            '| Source depth | Mean candidates | CUB | NDCG@10 | MAP@100 | Recall@100 | MRR@20 |',
            '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in payload['candidate_depths']:
        metrics = row['full_dense_rerank']
        lines.append(
            f"| {row['source_depth']} | {row['mean_candidates']:.1f} | "
            f"{row['candidate_upper_bound']:.6f} | "
            f"{metrics['ndcg@10']:.6f} | {metrics['map@100']:.6f} | "
            f"{metrics['recall@100']:.6f} | {metrics['mrr@20']:.6f} |"
        )
    lines.extend(
        [
            '',
            '## Compact rerank matrix',
            '',
            '| Depth | Dim | Storage | O@10 | O@100 | NDCG | MAP | Recall | MRR | p95 ms | Bytes/query | Gate |',
            '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
        ],
    )
    for row in payload['variants']:
        metrics = row['metrics']
        lines.append(
            f"| {row['source_depth']} | {row['dimension']} | "
            f"{row['quantization']} | "
            f"{row['overlap_vs_full_rerank@10']:.6f} | "
            f"{row['overlap_vs_full_rerank@100']:.6f} | "
            f"{metrics['ndcg@10']:.6f} | {metrics['map@100']:.6f} | "
            f"{metrics['recall@100']:.6f} | {metrics['mrr@20']:.6f} | "
            f"{row['rerank_latency_ms']['p95']:.4f} | "
            f"{row['mean_payload_bytes_per_query']:.1f} | "
            f"{'PASS' if row['gate_pass'] else 'FAIL'} |"
        )
    decision = payload['decision']
    lines.extend(
        [
            '',
            '## Decision',
            '',
            f"- Decision: `{decision['status']}`",
            f"- Primary source depth: `{decision['primary_source_depth']}`",
            f"- Smallest passing variant: `{decision['smallest_passing_variant']}`",
            '',
            '## Mathematical interpretation',
            '',
            (
                'For normalized document matrix D, the leading eigenvectors '
                'of D^T D are the optimal rank-d linear reconstruction '
                'subspace under squared error (Eckart-Young). The experiment '
                'then measures whether preserving this geometry is sufficient '
                'at the actual candidate boundary, rather than assuming that '
                'a lower reconstruction loss implies ranking fidelity.'
            ),
            '',
            (
                'This canary does not yet prove a small text encoder or a '
                'single physical unified index. It proves or rejects the '
                'compact ranking representation before paying training cost.'
            ),
            '',
            '## Related work',
            '',
            '- Matryoshka Representation Learning: https://arxiv.org/abs/2205.13147',
            '- ColBERTv2 residual compression: https://arxiv.org/abs/2112.01488',
            '',
        ],
    )
    return '\n'.join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    dimensions = parse_int_csv(args.dimensions)
    candidate_depths = parse_int_csv(args.candidate_depths)
    quantization = parse_str_csv(args.quantization)
    allowed_modes = {
        'binary_hamming',
        'binary_scaled',
        'float16',
        'float32',
        'int4_row',
        'int8_row',
    }
    if set(quantization) - allowed_modes:
        raise ValueError(f'unsupported modes: {set(quantization) - allowed_modes}')
    if max(dimensions) > 1024:
        raise ValueError('dimension exceeds expected dense width')
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    task = init_clearml(args)
    started = time.perf_counter()
    (
        dense_documents_raw,
        dense_queries_raw,
        m190_documents,
        m190_queries,
        bm25,
        qrels,
    ) = prepare_inputs(args)
    dense_documents = l2_normalize(dense_documents_raw.vectors)
    dense_queries = l2_normalize(dense_queries_raw.vectors)
    log('building fixed M190 and BM25 candidate rankings')
    m190_rankings, bm25_rankings = build_candidate_sources(
        m190_documents=m190_documents,
        m190_queries=m190_queries,
        bm25=bm25,
        query_texts=dense_queries_raw.texts,
        max_depth=max(candidate_depths),
    )
    log('computing exact full-corpus dense score matrix')
    full_dense_scores = dense_score_matrix(
        dense_queries,
        dense_documents,
        device=args.device,
    )
    full_dense_rankings = [
        top_indices(row, top_k=args.top_k)
        for row in full_dense_scores
    ]
    source_baselines = {
        'bm25': source_metrics(
            bm25_rankings,
            query_ids=dense_queries_raw.ids,
            doc_ids=dense_documents_raw.ids,
            qrels=qrels,
        ),
        'm190': source_metrics(
            m190_rankings,
            query_ids=dense_queries_raw.ids,
            doc_ids=dense_documents_raw.ids,
            qrels=qrels,
        ),
        'full_corpus_dense': evaluate_rankings(
            full_dense_rankings,
            query_ids=dense_queries_raw.ids,
            doc_ids=dense_documents_raw.ids,
            qrels=qrels,
        ),
    }
    if args.projection_basis is None:
        basis, explained_energy = exact_principal_basis(
            dense_documents,
            dimensions=max(dimensions),
            report_dimensions=dimensions,
            device=args.device,
        )
        projection_method = 'exact_uncentered_pca_on_normalized_documents'
    else:
        log(f'loading shared projection basis: {args.projection_basis}')
        basis, explained_energy = load_principal_basis(
            args.projection_basis,
            dimensions=max(dimensions),
            report_dimensions=dimensions,
        )
        if basis.shape[0] != dense_documents.shape[1]:
            raise ValueError('shared basis and dense embedding widths differ')
        projection_method = 'shared_uncentered_pca_on_normalized_documents'
    doc_projected = (dense_documents @ basis).astype(np.float32, copy=False)
    query_projected = (dense_queries @ basis).astype(np.float32, copy=False)
    candidate_rows: list[dict[str, Any]] = []
    candidate_context: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for depth in candidate_depths:
        candidates = [
            np.unique(
                np.concatenate((m190[:depth], bm25_row[:depth])),
            ).astype(np.int64)
            for m190, bm25_row in zip(m190_rankings, bm25_rankings)
        ]
        full_score_rows = [
            full_dense_scores[row, indices]
            for row, indices in enumerate(candidates)
        ]
        full_rerank = rank_candidates(
            candidates,
            full_score_rows,
            top_k=args.top_k,
        )
        full_metrics = evaluate_rankings(
            full_rerank,
            query_ids=dense_queries_raw.ids,
            doc_ids=dense_documents_raw.ids,
            qrels=qrels,
        )
        candidate_rows.append(
            {
                'source_depth': depth,
                'mean_candidates': statistics.fmean(
                    float(len(row)) for row in candidates
                ),
                'candidate_upper_bound': candidate_upper_bound(
                    candidates,
                    query_ids=dense_queries_raw.ids,
                    doc_ids=dense_documents_raw.ids,
                    qrels=qrels,
                ),
                'full_dense_rerank': full_metrics,
                'overlap_vs_full_corpus_dense@10': mean_overlap(
                    full_rerank,
                    full_dense_rankings,
                    k=10,
                ),
                'overlap_vs_full_corpus_dense@100': mean_overlap(
                    full_rerank,
                    full_dense_rankings,
                    k=100,
                ),
            },
        )
        candidate_context[depth] = (candidates, full_rerank)

    variants: list[dict[str, Any]] = []
    for dimension in dimensions:
        doc_float32 = doc_projected[:, :dimension]
        query_float32 = query_projected[:, :dimension]
        storage_by_mode: dict[
            str,
            np.ndarray | QuantizedRows | BinaryRows,
        ] = {
            'binary_hamming': binarize_rows(doc_float32, scaled=False),
            'binary_scaled': binarize_rows(doc_float32, scaled=True),
            'float32': doc_float32,
            'float16': doc_float32.astype(np.float16),
            'int4_row': quantize_rows(doc_float32, bits=4),
            'int8_row': quantize_rows(doc_float32, bits=8),
        }
        bytes_per_doc = {
            mode: int(
                storage.bytes_per_row
                if isinstance(storage, (BinaryRows, QuantizedRows))
                else np.asarray(storage).dtype.itemsize * dimension
            )
            for mode, storage in storage_by_mode.items()
        }
        for mode in quantization:
            storage = storage_by_mode[mode]
            for depth in candidate_depths:
                candidates, full_rerank = candidate_context[depth]
                score_rows: list[np.ndarray] = []
                latencies: list[float] = []
                correlations: list[float] = []
                for row, indices in enumerate(candidates):
                    before = time.perf_counter_ns()
                    scores = compact_scores(
                        storage,
                        query_float32[row],
                        indices,
                        mode=mode,
                    )
                    latencies.append(
                        (time.perf_counter_ns() - before) / 1_000_000.0,
                    )
                    score_rows.append(scores)
                    correlations.append(
                        pearson(scores, full_dense_scores[row, indices]),
                    )
                rankings = rank_candidates(
                    candidates,
                    score_rows,
                    top_k=args.top_k,
                )
                metrics = evaluate_rankings(
                    rankings,
                    query_ids=dense_queries_raw.ids,
                    doc_ids=dense_documents_raw.ids,
                    qrels=qrels,
                )
                reference = next(
                    row['full_dense_rerank']
                    for row in candidate_rows
                    if row['source_depth'] == depth
                )
                mean_candidates = statistics.fmean(
                    float(len(row)) for row in candidates
                )
                variant = {
                    'source_depth': depth,
                    'dimension': dimension,
                    'quantization': mode,
                    'explained_document_energy': explained_energy[
                        str(dimension)
                    ],
                    'metrics': metrics,
                    'metric_retention': metric_retention(metrics, reference),
                    'overlap_vs_full_rerank@10': mean_overlap(
                        rankings,
                        full_rerank,
                        k=10,
                    ),
                    'overlap_vs_full_rerank@100': mean_overlap(
                        rankings,
                        full_rerank,
                        k=100,
                    ),
                    'mean_candidate_score_pearson': statistics.fmean(
                        correlations,
                    ),
                    'rerank_latency_ms': {
                        'p50': float(np.percentile(latencies, 50)),
                        'p95': float(np.percentile(latencies, 95)),
                    },
                    'bytes_per_document_payload': bytes_per_doc[mode],
                    'mean_payload_bytes_per_query': (
                        mean_candidates * bytes_per_doc[mode]
                    ),
                    'mean_multiply_accumulates_per_query': (
                        0.0
                        if mode == 'binary_hamming'
                        else mean_candidates * dimension
                    ),
                    'mean_binary_byte_lookups_per_query': (
                        mean_candidates * math.ceil(dimension / 8.0)
                        if mode.startswith('binary_')
                        else 0.0
                    ),
                }
                variant['gate_pass'] = passes_gate(variant)
                variants.append(variant)
                log(
                    f'depth={depth} dim={dimension} mode={mode} '
                    f"O100={variant['overlap_vs_full_rerank@100']:.4f} "
                    f"gate={variant['gate_pass']}"
                )
    primary_depth = max(candidate_depths)
    passing = sorted(
        (
            row
            for row in variants
            if row['source_depth'] == primary_depth and row['gate_pass']
        ),
        key=lambda row: (
            row['bytes_per_document_payload'],
            row['dimension'],
            row['quantization'],
        ),
    )
    smallest = (
        f"{passing[0]['dimension']}d/{passing[0]['quantization']}"
        if passing
        else None
    )
    payload = {
        'schema': 'm1970_compact_dense_cascade_oracle_v1',
        'dataset': args.dataset,
        'qrels_usage': 'final metrics only',
        'projection': {
            'method': projection_method,
            'basis_path': (
                str(args.projection_basis)
                if args.projection_basis is not None
                else None
            ),
            'supervision': 'none',
            'explained_document_energy': explained_energy,
        },
        'counts': {
            'documents': len(dense_documents_raw.ids),
            'queries': len(dense_queries_raw.ids),
            'dense_dimensions': dense_documents.shape[1],
        },
        'source_baselines': source_baselines,
        'candidate_depths': candidate_rows,
        'variants': variants,
        'gate': {
            'overlap@10_floor': 0.98,
            'overlap@100_floor': 0.98,
            'minimum_metric_retention': 0.99,
        },
        'decision': {
            'status': (
                'representation_oracle_pass'
                if passing
                else 'representation_oracle_fail'
            ),
            'primary_source_depth': primary_depth,
            'smallest_passing_variant': smallest,
            'next_step': (
                'distill_query_and_document compact heads at the selected dim'
                if passing
                else 'do not train; revise compact representation family'
            ),
        },
        'elapsed_seconds': time.perf_counter() - started,
    }
    json_path = args.output_dir / 'summary.json'
    markdown_path = args.output_dir / 'summary.md'
    args.output_dir.mkdir(parents=False, exist_ok=False)
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    markdown_path.write_text(markdown_report(payload), encoding='utf-8')
    if task is not None:
        task.upload_artifact('m1970-summary', artifact_object=payload)
        logger = task.get_logger()
        for row in variants:
            logger.report_scalar(
                title=f"depth-{row['source_depth']}/{row['quantization']}",
                series='overlap@100',
                value=row['overlap_vs_full_rerank@100'],
                iteration=row['dimension'],
            )
        task.close()
    return payload


def main() -> None:
    args = parse_args()
    payload = run(args)
    print(json.dumps(payload['decision'], sort_keys=True))


if __name__ == '__main__':
    main()
