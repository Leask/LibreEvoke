#!/usr/bin/env python3
"""Rabitq8-style vector entry source for BM25v experiments.

This is intentionally small and self-contained. It models the entry-source
contract we want from VectorChord/rabitq8 without depending on VectorChord
internals in the Python research harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


RABITQ8_SCALE = 127.0


@dataclass(frozen=True)
class Rabitq8Hit:
    doc_id: int
    score: int
    rank: int


def normalize_matrix(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError('vectors must be a two-dimensional array')
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def normalize_vector(vector: Iterable[float]) -> np.ndarray:
    values = np.asarray(tuple(vector), dtype=np.float32)
    if values.ndim != 1:
        raise ValueError('query vector must be one-dimensional')
    norm = float(np.linalg.norm(values))
    if norm > 0.0:
        values = values / norm
    return values


def quantize_normalized(values: np.ndarray) -> np.ndarray:
    quantized = np.rint(values * RABITQ8_SCALE)
    return np.clip(quantized, -127, 127).astype(np.int8)


class Rabitq8EntryIndex:
    """Immutable int8 code index used to source vector entry candidates."""

    def __init__(
        self,
        doc_ids: Iterable[int],
        vectors: np.ndarray,
        *,
        score_chunk_size: int = 8192,
    ) -> None:
        self.doc_ids = tuple(int(doc_id) for doc_id in doc_ids)
        matrix = normalize_matrix(np.asarray(vectors, dtype=np.float32))
        if len(self.doc_ids) != matrix.shape[0]:
            raise ValueError('doc_ids length must match vector row count')
        self.codes = quantize_normalized(matrix)
        self.dimensions = int(self.codes.shape[1])
        self.score_chunk_size = max(int(score_chunk_size), 1)

    @classmethod
    def from_vectors(
        cls,
        doc_ids: Iterable[int],
        vectors: np.ndarray,
    ) -> 'Rabitq8EntryIndex':
        return cls(doc_ids, vectors)

    @property
    def row_count(self) -> int:
        return len(self.doc_ids)

    @property
    def bytes(self) -> int:
        return int(self.codes.nbytes)

    @property
    def bytes_per_doc(self) -> float:
        if not self.doc_ids:
            return 0.0
        return self.bytes / float(len(self.doc_ids))

    def query_code(self, query_vector: Iterable[float]) -> np.ndarray:
        normalized = normalize_vector(query_vector)
        if normalized.shape[0] != self.dimensions:
            raise ValueError('query vector dimensions do not match index')
        return quantize_normalized(normalized)

    def score_all(self, query_vector: Iterable[float]) -> np.ndarray:
        query_code = self.query_code(query_vector).astype(np.int32)
        scores = np.empty(self.row_count, dtype=np.int32)
        for start in range(0, self.row_count, self.score_chunk_size):
            end = min(start + self.score_chunk_size, self.row_count)
            codes = self.codes[start:end].astype(np.int32)
            scores[start:end] = codes @ query_code
        return scores

    def topk(self, query_vector: Iterable[float], k: int) -> list[Rabitq8Hit]:
        limit = min(max(int(k), 0), self.row_count)
        if limit == 0:
            return []
        scores = self.score_all(query_vector)
        top_rows = np.argpartition(-scores, limit - 1)[:limit]
        ordered = sorted(
            (int(row) for row in top_rows),
            key=lambda row: (-int(scores[row]), self.doc_ids[row]),
        )
        return [
            Rabitq8Hit(
                doc_id=self.doc_ids[row],
                score=int(scores[row]),
                rank=rank,
            )
            for rank, row in enumerate(ordered, start=1)
        ]
