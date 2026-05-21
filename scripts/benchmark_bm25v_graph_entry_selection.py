#!/usr/bin/env python3
"""Benchmark source-aware BM25v graph entry selection."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import benchmark_bm25v_deep_engine_exploration as deep
import bm25v_rabitq8_entry as rabitq8_entry
import benchmark_bm25v_graph_segment as phase1
import bm25v_hybrid_graph_segment as graph_segment


DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k',
)
DEFAULT_BEIR_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/beir_official',
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-graph-entry-selection-phase2-current.json',
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'
DEFAULT_MODEL = 'snowflake-256'
DEFAULT_DOCS_LIMIT = 2000
DEFAULT_QUERY_LIMIT = 25
DEFAULT_TOP_K = 100
DEFAULT_VISIT_BUDGET = 500
DEFAULT_ENTRY_LIMIT = 384
DEFAULT_SOURCE_PROBE_LIMIT = 256
DEFAULT_QUERY_CLASSES = 'hybrid,lexical,vector'
DEFAULT_ENTRY_HUB_COUNT = 1024
DEFAULT_TERM_HUBS_PER_TOKEN = 96
DEFAULT_VECTOR_HUB_PROBE_LIMIT = 512
DEFAULT_VECTOR_IVF_CELL_COUNT = 128
DEFAULT_VECTOR_IVF_PROBES = 24
DEFAULT_VECTOR_IVF_DOC_BUDGET = 1024
DEFAULT_VECTOR_GRAPH_SEED_LIMIT = 128
DEFAULT_VECTOR_GRAPH_DOC_BUDGET = 1024
DEFAULT_VECTOR_KNN_NEIGHBORS = 32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark BM25v graph source-aware entry selection.',
    )
    parser.add_argument('--fixture-root', type=Path, default=DEFAULT_FIXTURE_ROOT)
    parser.add_argument('--beir-dir', type=Path, default=DEFAULT_BEIR_DIR)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--docs-limit', type=int, default=DEFAULT_DOCS_LIMIT)
    parser.add_argument('--query-limit', type=int, default=DEFAULT_QUERY_LIMIT)
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    parser.add_argument('--visit-budget', type=int, default=DEFAULT_VISIT_BUDGET)
    parser.add_argument('--entry-limit', type=int, default=DEFAULT_ENTRY_LIMIT)
    parser.add_argument(
        '--source-probe-limit',
        type=int,
        default=DEFAULT_SOURCE_PROBE_LIMIT,
    )
    parser.add_argument(
        '--entry-hub-count',
        type=int,
        default=DEFAULT_ENTRY_HUB_COUNT,
    )
    parser.add_argument(
        '--term-hubs-per-token',
        type=int,
        default=DEFAULT_TERM_HUBS_PER_TOKEN,
    )
    parser.add_argument(
        '--vector-hub-probe-limit',
        type=int,
        default=DEFAULT_VECTOR_HUB_PROBE_LIMIT,
    )
    parser.add_argument(
        '--vector-ivf-cell-count',
        type=int,
        default=DEFAULT_VECTOR_IVF_CELL_COUNT,
    )
    parser.add_argument(
        '--vector-ivf-probes',
        type=int,
        default=DEFAULT_VECTOR_IVF_PROBES,
    )
    parser.add_argument(
        '--vector-ivf-doc-budget',
        type=int,
        default=DEFAULT_VECTOR_IVF_DOC_BUDGET,
    )
    parser.add_argument(
        '--vector-graph-seed-limit',
        type=int,
        default=DEFAULT_VECTOR_GRAPH_SEED_LIMIT,
    )
    parser.add_argument(
        '--vector-graph-doc-budget',
        type=int,
        default=DEFAULT_VECTOR_GRAPH_DOC_BUDGET,
    )
    parser.add_argument(
        '--vector-knn-neighbors',
        type=int,
        default=DEFAULT_VECTOR_KNN_NEIGHBORS,
    )
    parser.add_argument('--query-classes', default=DEFAULT_QUERY_CLASSES)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


@dataclass(frozen=True)
class EntryHubIndex:
    """Query-independent entry metadata for stored-entry diagnostics."""

    hub_doc_ids: tuple[int, ...]
    hub_vectors: np.ndarray
    term_hubs: dict[str, tuple[tuple[int, float], ...]]
    graph_hub_vectors: np.ndarray
    graph_term_hubs: dict[str, tuple[tuple[int, float], ...]]

    @property
    def bytes(self) -> int:
        term_bytes = sum(
            len(entries) * 12
            for entries in self.term_hubs.values()
        )
        graph_term_bytes = sum(
            len(entries) * 12
            for entries in self.graph_term_hubs.values()
        )
        return (
            int(self.hub_vectors.nbytes) +
            int(self.graph_hub_vectors.nbytes) +
            term_bytes +
            graph_term_bytes
        )

    @property
    def bytes_per_doc(self) -> float:
        if not self.hub_doc_ids:
            return 0.0
        return self.bytes / float(len(self.hub_doc_ids))


@dataclass(frozen=True)
class VectorIvfEntryIndex:
    """Small IVF entry source used to bound vector seed work."""

    doc_ids: tuple[int, ...]
    vectors: np.ndarray
    centroids: np.ndarray
    cell_rows: tuple[np.ndarray, ...]

    @property
    def cell_count(self) -> int:
        return len(self.cell_rows)

    @property
    def bytes(self) -> int:
        rows_bytes = sum(int(rows.nbytes) for rows in self.cell_rows)
        return (
            int(self.vectors.nbytes) +
            int(self.centroids.nbytes) +
            rows_bytes
        )

    @property
    def bytes_per_doc(self) -> float:
        if not self.doc_ids:
            return 0.0
        return self.bytes / float(len(self.doc_ids))


@dataclass(frozen=True)
class VectorKnnEntryIndex:
    """Pure vector kNN graph used as an HNSW-like entry source prototype."""

    doc_ids: tuple[int, ...]
    vectors: np.ndarray
    neighbors: tuple[np.ndarray, ...]

    @property
    def neighbor_count(self) -> int:
        if not self.neighbors:
            return 0
        return max((len(row) for row in self.neighbors), default=0)

    @property
    def bytes(self) -> int:
        neighbor_bytes = sum(int(row.nbytes) for row in self.neighbors)
        return int(self.vectors.nbytes) + neighbor_bytes

    @property
    def bytes_per_doc(self) -> float:
        if not self.doc_ids:
            return 0.0
        return self.bytes / float(len(self.doc_ids))


def average(values: list[float]) -> float:
    if not values:
        return 0.0
    return statistics.fmean(values)


def average_optional(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return statistics.fmean(present)


def query_variant(
    query: deep.oracle.QuerySpec,
    query_class: str,
) -> deep.oracle.QuerySpec:
    if query_class == 'hybrid':
        return query
    if query_class == 'lexical':
        return replace(query, vector_weight=0.0)
    if query_class == 'vector':
        return replace(query, bm25_weight=0.0, query_tokens=())
    raise ValueError(f'unknown query class: {query_class}')


def add_static_entries(
    context: deep.DatasetContext,
    priorities: Counter[int],
) -> None:
    anchors = [
        context.docs[0].doc_id,
        context.docs[len(context.docs) // 3].doc_id,
        context.docs[(2 * len(context.docs)) // 3].doc_id,
        context.docs[-1].doc_id,
    ]
    for anchor in anchors:
        priorities[anchor] += 0.25


def add_lexical_entries(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
) -> int:
    touched = 0
    for token in deep.rare_query_tokens(context, query, 12):
        weight = max(context.idf.get(token, 0.0), 0.1)
        for doc_id in context.inverted.get(token, [])[:384]:
            priorities[doc_id] += weight
            touched += 1
        for doc_id in context.title_inverted.get(token, [])[:192]:
            priorities[doc_id] += 1.75 * weight
            touched += 1
    return touched


def posting_union_doc_ids(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
) -> set[int]:
    candidate_ids: set[int] = set()
    for token in deep.rare_query_tokens(context, query, 16):
        candidate_ids.update(context.inverted.get(token, ()))
        candidate_ids.update(context.title_inverted.get(token, ()))
    return candidate_ids


def add_lexical_probe_entries(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    probe_limit: int,
) -> int:
    if not deep.oracle.has_lexical_component(query):
        return 0
    candidate_ids = posting_union_doc_ids(context, query)
    scored: list[tuple[float, int]] = []
    for doc_id in candidate_ids:
        doc = context.docs[context.doc_index_by_id[doc_id]]
        bm25_score, _title_score, _body_score = deep.oracle.bm25_components(
            doc,
            query,
            context.stats,
        )
        if bm25_score > 0.0:
            scored.append((bm25_score, doc_id))
    for rank, (score, doc_id) in enumerate(
        sorted(scored, reverse=True)[:probe_limit],
        start=1,
    ):
        priorities[doc_id] += 3.0 + score + 1.0 / rank
    return len(candidate_ids)


def add_vector_entries(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
) -> int:
    if not deep.oracle.has_vector_component(query):
        return 0
    query_matrix = deep.normalize_vectors([query.query_vector])
    signature = deep.lsh_signature(query_matrix[0])
    touched = 0
    for doc_id in context.lsh_buckets.get(signature, ())[:384]:
        priorities[doc_id] += 1.25
        touched += 1
    for bit in range(16):
        for doc_id in context.lsh_buckets.get(signature ^ (1 << bit), ())[:96]:
            priorities[doc_id] += 0.60
            touched += 1
    return touched


def add_vector_probe_entries(
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    probe_limit: int,
) -> int:
    if not deep.oracle.has_vector_component(query):
        return 0
    for hit in entry_index.topk(query.query_vector, probe_limit):
        normalized_score = hit.score / float(
            entry_index.dimensions * rabitq8_entry.RABITQ8_SCALE ** 2,
        )
        priorities[hit.doc_id] += 3.0 + normalized_score + 1.0 / hit.rank
    return entry_index.row_count


def squared_distances_to_centroids(
    vectors: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    squared_norms = np.einsum('ij,ij->i', vectors, vectors)[:, None]
    centroid_norms = np.einsum('ij,ij->i', centroids, centroids)[None, :]
    return squared_norms + centroid_norms - 2.0 * vectors @ centroids.T


def choose_farthest_first_seeds(
    vectors: np.ndarray,
    cell_count: int,
) -> np.ndarray:
    if vectors.shape[0] == 0:
        raise ValueError('cannot seed an empty vector set')
    target = min(max(int(cell_count), 1), vectors.shape[0])
    seed_indices = [0]
    delta = vectors - vectors[0]
    min_distances = np.einsum('ij,ij->i', delta, delta)
    while len(seed_indices) < target:
        next_index = int(np.argmax(min_distances))
        seed_indices.append(next_index)
        delta = vectors - vectors[next_index]
        min_distances = np.minimum(
            min_distances,
            np.einsum('ij,ij->i', delta, delta),
        )
    return vectors[seed_indices].copy()


def build_vector_ivf_entry_index(
    context: deep.DatasetContext,
    cell_count: int,
) -> VectorIvfEntryIndex:
    vectors = np.asarray(context.vectors, dtype=np.float32)
    centroids = choose_farthest_first_seeds(vectors, cell_count)
    for _ in range(2):
        assignments = np.argmin(
            squared_distances_to_centroids(vectors, centroids),
            axis=1,
        )
        next_centroids = centroids.copy()
        for cell_id in range(centroids.shape[0]):
            mask = assignments == cell_id
            if np.any(mask):
                next_centroids[cell_id] = vectors[mask].mean(axis=0)
        centroids = next_centroids
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        centroids = centroids / norms
    assignments = np.argmin(
        squared_distances_to_centroids(vectors, centroids),
        axis=1,
    )
    cell_rows = tuple(
        np.flatnonzero(assignments == cell_id).astype(np.int32)
        for cell_id in range(centroids.shape[0])
    )
    return VectorIvfEntryIndex(
        doc_ids=tuple(doc.doc_id for doc in context.docs),
        vectors=vectors,
        centroids=centroids.astype(np.float32),
        cell_rows=cell_rows,
    )


def build_vector_knn_entry_index(
    context: deep.DatasetContext,
    neighbor_count: int,
) -> VectorKnnEntryIndex:
    vectors = np.asarray(context.vectors, dtype=np.float32)
    doc_ids = tuple(doc.doc_id for doc in context.docs)
    count = min(max(int(neighbor_count), 1), max(vectors.shape[0] - 1, 1))
    neighbors: list[np.ndarray] = []
    for row in range(vectors.shape[0]):
        similarities = vectors @ vectors[row]
        similarities[row] = -np.inf
        top_rows = np.argpartition(-similarities, count - 1)[:count]
        ordered = sorted(
            (int(item) for item in top_rows),
            key=lambda item: (-float(similarities[item]), doc_ids[item]),
        )
        neighbors.append(np.asarray(ordered, dtype=np.int32))
    return VectorKnnEntryIndex(
        doc_ids=doc_ids,
        vectors=vectors,
        neighbors=tuple(neighbors),
    )


def vector_ivf_scores(
    ivf_index: VectorIvfEntryIndex,
    query: deep.oracle.QuerySpec,
    probe_cells: int,
    doc_budget: int,
    result_limit: int,
) -> tuple[dict[int, float], dict[str, int]]:
    if not deep.oracle.has_vector_component(query):
        return {}, {
            'vector_ivf_cells_touched': 0,
            'vector_ivf_docs_scored': 0,
        }
    query_vector = deep.normalize_vectors([query.query_vector])[0]
    centroid_scores = ivf_index.centroids @ query_vector
    cell_limit = min(
        max(int(probe_cells), 1),
        ivf_index.centroids.shape[0],
    )
    cell_rows = np.argpartition(-centroid_scores, cell_limit - 1)[:cell_limit]
    ordered_cells = sorted(
        (int(row) for row in cell_rows),
        key=lambda row: (-float(centroid_scores[row]), row),
    )
    candidate_rows: list[int] = []
    budget = max(int(doc_budget), 1)
    for cell_id in ordered_cells:
        candidate_rows.extend(int(row) for row in ivf_index.cell_rows[cell_id])
        if len(candidate_rows) >= budget:
            break
    if not candidate_rows:
        return {}, {
            'vector_ivf_cells_touched': len(ordered_cells),
            'vector_ivf_docs_scored': 0,
        }
    candidate_rows = candidate_rows[:budget]
    candidate_matrix = ivf_index.vectors[candidate_rows]
    scores = candidate_matrix @ query_vector
    limit = min(max(int(result_limit), 1), len(candidate_rows))
    top_rows = np.argpartition(-scores, limit - 1)[:limit]
    ordered = sorted(
        (int(row) for row in top_rows),
        key=lambda row: (
            -float(scores[row]),
            ivf_index.doc_ids[candidate_rows[row]],
        ),
    )
    return {
        ivf_index.doc_ids[candidate_rows[row]]: float(scores[row])
        for row in ordered
    }, {
        'vector_ivf_cells_touched': len(ordered_cells),
        'vector_ivf_docs_scored': len(candidate_rows),
    }


def vector_graph_scores(
    context: deep.DatasetContext,
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
    seed_limit: int,
    doc_budget: int,
    result_limit: int,
) -> tuple[dict[int, float], dict[str, int]]:
    if not deep.oracle.has_vector_component(query):
        return {}, {
            'vector_hub_touched': 0,
            'vector_graph_seeds': 0,
            'vector_graph_docs_scored': 0,
        }
    seed_scores, hub_touched = vector_hub_scores(
        hub_index,
        query,
        seed_limit,
    )
    query_vector = deep.normalize_vectors([query.query_vector])[0]
    frontier: list[tuple[float, int]] = []
    score_cache: dict[int, float] = dict(seed_scores)
    visited: set[int] = set()
    for doc_id, score in seed_scores.items():
        frontier.append((-score, doc_id))
    if not frontier:
        for doc in (
            context.docs[0],
            context.docs[len(context.docs) // 2],
            context.docs[-1],
        ):
            frontier.append((0.0, doc.doc_id))
    import heapq
    heapq.heapify(frontier)
    budget = max(int(doc_budget), 1)
    while frontier and len(score_cache) < budget:
        _priority, doc_id = heapq.heappop(frontier)
        if doc_id in visited:
            continue
        row = context.doc_index_by_id.get(doc_id)
        if row is None:
            continue
        visited.add(doc_id)
        if doc_id not in score_cache:
            score_cache[doc_id] = float(context.vectors[row] @ query_vector)
        for neighbor_id in context.all_in_one_graph.get(doc_id, ())[:32]:
            if neighbor_id in visited:
                continue
            if len(score_cache) >= budget:
                break
            neighbor_row = context.doc_index_by_id.get(neighbor_id)
            if neighbor_row is None:
                continue
            neighbor_score = score_cache.get(neighbor_id)
            if neighbor_score is None:
                neighbor_score = float(
                    context.vectors[neighbor_row] @ query_vector,
                )
                score_cache[neighbor_id] = neighbor_score
            heapq.heappush(frontier, (-neighbor_score, neighbor_id))
    limit = min(max(int(result_limit), 1), len(score_cache))
    ranked = sorted(
        score_cache.items(),
        key=lambda item: (-item[1], item[0]),
    )[:limit]
    return dict(ranked), {
        'vector_hub_touched': hub_touched,
        'vector_graph_seeds': len(seed_scores),
        'vector_graph_docs_scored': len(score_cache),
    }


def vector_knn_graph_scores(
    knn_index: VectorKnnEntryIndex,
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
    seed_limit: int,
    doc_budget: int,
    result_limit: int,
) -> tuple[dict[int, float], dict[str, int]]:
    if not deep.oracle.has_vector_component(query):
        return {}, {
            'vector_hub_touched': 0,
            'vector_knn_seeds': 0,
            'vector_knn_docs_scored': 0,
        }
    seed_scores, hub_touched = vector_hub_scores(
        hub_index,
        query,
        seed_limit,
    )
    doc_row_by_id = {
        doc_id: row for row, doc_id in enumerate(knn_index.doc_ids)
    }
    query_vector = deep.normalize_vectors([query.query_vector])[0]
    frontier: list[tuple[float, int]] = []
    score_cache: dict[int, float] = dict(seed_scores)
    visited: set[int] = set()
    for doc_id, score in seed_scores.items():
        if doc_id in doc_row_by_id:
            frontier.append((-score, doc_id))
    if not frontier:
        for doc_id in (
            knn_index.doc_ids[0],
            knn_index.doc_ids[len(knn_index.doc_ids) // 2],
            knn_index.doc_ids[-1],
        ):
            frontier.append((0.0, doc_id))
    import heapq
    heapq.heapify(frontier)
    budget = max(int(doc_budget), 1)
    while frontier and len(score_cache) < budget:
        _priority, doc_id = heapq.heappop(frontier)
        if doc_id in visited:
            continue
        row = doc_row_by_id.get(doc_id)
        if row is None:
            continue
        visited.add(doc_id)
        if doc_id not in score_cache:
            score_cache[doc_id] = float(knn_index.vectors[row] @ query_vector)
        for neighbor_row in knn_index.neighbors[row]:
            neighbor_id = knn_index.doc_ids[int(neighbor_row)]
            if neighbor_id in visited:
                continue
            if len(score_cache) >= budget:
                break
            neighbor_score = score_cache.get(neighbor_id)
            if neighbor_score is None:
                neighbor_score = float(
                    knn_index.vectors[int(neighbor_row)] @ query_vector,
                )
                score_cache[neighbor_id] = neighbor_score
            heapq.heappush(frontier, (-neighbor_score, neighbor_id))
    limit = min(max(int(result_limit), 1), len(score_cache))
    ranked = sorted(
        score_cache.items(),
        key=lambda item: (-item[1], item[0]),
    )[:limit]
    return dict(ranked), {
        'vector_hub_touched': hub_touched,
        'vector_knn_seeds': len(seed_scores),
        'vector_knn_docs_scored': len(score_cache),
    }


def doc_entry_mass(
    context: deep.DatasetContext,
    doc: deep.oracle.Document,
    reverse_degree: Counter[int],
) -> float:
    title_mass = sum(context.idf.get(token, 0.0) for token in doc.title_tokens)
    body_mass = sum(
        context.idf.get(token, 0.0)
        for token in sorted(set(doc.body_tokens))[:64]
    )
    return (
        float(reverse_degree.get(doc.doc_id, 0)) +
        0.30 * title_mass +
        0.05 * body_mass
    )


def build_entry_hub_doc_ids(
    context: deep.DatasetContext,
    hub_count: int,
) -> tuple[int, ...]:
    limit = min(max(int(hub_count), 1), len(context.docs))
    reverse_degree: Counter[int] = Counter()
    for neighbors in context.all_in_one_graph.values():
        reverse_degree.update(neighbors)
    doc_mass = {
        doc.doc_id: doc_entry_mass(context, doc, reverse_degree)
        for doc in context.docs
    }
    selected: list[int] = []
    seen: set[int] = set()
    bucket_best: dict[int, tuple[float, int]] = {}
    for row, doc in enumerate(context.docs):
        signature = deep.lsh_signature(context.vectors[row], dims=12)
        candidate = (doc_mass[doc.doc_id], doc.doc_id)
        current = bucket_best.get(signature)
        if current is None or candidate > current:
            bucket_best[signature] = candidate
    for _score, doc_id in sorted(bucket_best.values(), reverse=True):
        if doc_id not in seen:
            selected.append(doc_id)
            seen.add(doc_id)
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        ranked = sorted(
            ((score, doc_id) for doc_id, score in doc_mass.items()),
            reverse=True,
        )
        for _score, doc_id in ranked:
            if doc_id not in seen:
                selected.append(doc_id)
                seen.add(doc_id)
            if len(selected) >= limit:
                break
    return tuple(selected)


def build_term_hubs(
    context: deep.DatasetContext,
    per_token_limit: int,
) -> dict[str, tuple[tuple[int, float], ...]]:
    limit = max(int(per_token_limit), 1)
    term_hubs: dict[str, tuple[tuple[int, float], ...]] = {}
    for token, doc_ids in context.inverted.items():
        idf = context.idf.get(token, 0.0)
        scored: list[tuple[float, int]] = []
        for doc_id in doc_ids:
            doc = context.docs[context.doc_index_by_id[doc_id]]
            title_tf = doc.title_tokens.count(token)
            body_tf = doc.body_tokens.count(token)
            if title_tf == 0 and body_tf == 0:
                continue
            score = idf * (2.0 * title_tf + body_tf)
            scored.append((score, doc_id))
        term_hubs[token] = tuple(
            (doc_id, score)
            for score, doc_id in sorted(scored, reverse=True)[:limit]
        )
    return term_hubs


def build_graph_hub_vectors(
    context: deep.DatasetContext,
    hub_doc_ids: tuple[int, ...],
) -> np.ndarray:
    rows: list[np.ndarray] = []
    for hub_doc_id in hub_doc_ids:
        doc_ids = [hub_doc_id]
        doc_ids.extend(context.all_in_one_graph.get(hub_doc_id, ())[:32])
        vector_rows = [
            context.doc_index_by_id[doc_id]
            for doc_id in doc_ids
            if doc_id in context.doc_index_by_id
        ]
        centroid = np.mean(context.vectors[vector_rows], axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 0.0:
            centroid = centroid / norm
        rows.append(np.asarray(centroid, dtype=np.float32))
    if not rows:
        return np.empty((0, context.vectors.shape[1]), dtype=np.float32)
    return np.vstack(rows).astype(np.float32)


def build_graph_term_hubs(
    context: deep.DatasetContext,
    hub_doc_ids: tuple[int, ...],
    per_token_limit: int,
) -> dict[str, tuple[tuple[int, float], ...]]:
    limit = max(int(per_token_limit), 1)
    token_scores: dict[str, Counter[int]] = {}
    for hub_doc_id in hub_doc_ids:
        neighborhood = [hub_doc_id]
        neighborhood.extend(context.all_in_one_graph.get(hub_doc_id, ())[:32])
        for position, doc_id in enumerate(neighborhood):
            row = context.doc_index_by_id.get(doc_id)
            if row is None:
                continue
            doc = context.docs[row]
            decay = 1.0 / (1.0 + 0.08 * float(position))
            for token in set(doc.title_tokens):
                if not token:
                    continue
                token_scores.setdefault(token, Counter())[hub_doc_id] += (
                    2.0 * decay * context.idf.get(token, 0.0)
                )
            for token in set(doc.body_tokens):
                if not token:
                    continue
                token_scores.setdefault(token, Counter())[hub_doc_id] += (
                    decay * context.idf.get(token, 0.0)
                )
    return {
        token: tuple(
            (doc_id, score)
            for doc_id, score in scores.most_common(limit)
        )
        for token, scores in token_scores.items()
    }


def build_entry_hub_index(
    context: deep.DatasetContext,
    hub_count: int,
    term_hubs_per_token: int,
) -> EntryHubIndex:
    hub_doc_ids = build_entry_hub_doc_ids(context, hub_count)
    hub_rows = [context.doc_index_by_id[doc_id] for doc_id in hub_doc_ids]
    hub_vectors = context.vectors[hub_rows]
    return EntryHubIndex(
        hub_doc_ids=hub_doc_ids,
        hub_vectors=np.asarray(hub_vectors, dtype=np.float32),
        term_hubs=build_term_hubs(context, term_hubs_per_token),
        graph_hub_vectors=build_graph_hub_vectors(context, hub_doc_ids),
        graph_term_hubs=build_graph_term_hubs(
            context,
            hub_doc_ids,
            term_hubs_per_token,
        ),
    )


def vector_hub_scores(
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
    probe_limit: int,
) -> tuple[dict[int, float], int]:
    if not deep.oracle.has_vector_component(query):
        return {}, 0
    if len(hub_index.hub_doc_ids) == 0:
        return {}, 0
    query_vector = deep.normalize_vectors([query.query_vector])[0]
    scores = hub_index.hub_vectors @ query_vector
    limit = min(max(int(probe_limit), 0), len(hub_index.hub_doc_ids))
    if limit == 0:
        return {}, len(hub_index.hub_doc_ids)
    top_rows = np.argpartition(-scores, limit - 1)[:limit]
    ordered = sorted(
        (int(row) for row in top_rows),
        key=lambda row: (-float(scores[row]), hub_index.hub_doc_ids[row]),
    )
    return {
        hub_index.hub_doc_ids[row]: float(scores[row])
        for row in ordered
    }, len(hub_index.hub_doc_ids)


def vector_graph_hub_scores(
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
    probe_limit: int,
) -> tuple[dict[int, float], int]:
    if not deep.oracle.has_vector_component(query):
        return {}, 0
    if len(hub_index.hub_doc_ids) == 0:
        return {}, 0
    query_vector = deep.normalize_vectors([query.query_vector])[0]
    scores = hub_index.graph_hub_vectors @ query_vector
    limit = min(max(int(probe_limit), 0), len(hub_index.hub_doc_ids))
    if limit == 0:
        return {}, len(hub_index.hub_doc_ids)
    top_rows = np.argpartition(-scores, limit - 1)[:limit]
    ordered = sorted(
        (int(row) for row in top_rows),
        key=lambda row: (-float(scores[row]), hub_index.hub_doc_ids[row]),
    )
    return {
        hub_index.hub_doc_ids[row]: float(scores[row])
        for row in ordered
    }, len(hub_index.hub_doc_ids)


def lexical_hub_scores(
    context: deep.DatasetContext,
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
) -> tuple[dict[int, float], int]:
    lexical_scores: dict[int, float] = {}
    lexical_touched = 0
    if deep.oracle.has_lexical_component(query):
        for token in deep.rare_query_tokens(context, query, 16):
            entries = hub_index.term_hubs.get(token, ())
            lexical_touched += len(entries)
            for doc_id, score in entries:
                lexical_scores[doc_id] = lexical_scores.get(doc_id, 0.0) + score
    return lexical_scores, lexical_touched


def lexical_graph_hub_scores(
    context: deep.DatasetContext,
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
) -> tuple[dict[int, float], int]:
    lexical_scores: dict[int, float] = {}
    lexical_touched = 0
    if deep.oracle.has_lexical_component(query):
        for token in deep.rare_query_tokens(context, query, 16):
            entries = hub_index.graph_term_hubs.get(token, ())
            lexical_touched += len(entries)
            for doc_id, score in entries:
                lexical_scores[doc_id] = lexical_scores.get(doc_id, 0.0) + score
    return lexical_scores, lexical_touched


def apply_fused_entry_scores(
    query: deep.oracle.QuerySpec,
    lexical_scores: dict[int, float],
    vector_scores: dict[int, float],
    priorities: Counter[int],
    entry_limit: int,
) -> int:
    candidate_ids = set(lexical_scores) | set(vector_scores)
    if not candidate_ids:
        return 0
    bm25_norm = deep.oracle.normalize_minmax(
        {
            doc_id: lexical_scores.get(doc_id, 0.0)
            for doc_id in candidate_ids
        },
        higher_is_better=True,
    )
    vector_norm = deep.oracle.normalize_minmax(
        {
            doc_id: vector_scores.get(doc_id, 0.0)
            for doc_id in candidate_ids
        },
        higher_is_better=True,
    )
    ranked: list[tuple[float, int]] = []
    for doc_id in candidate_ids:
        score = (
            query.bm25_weight * bm25_norm.get(doc_id, 0.0) +
            query.vector_weight * vector_norm.get(doc_id, 0.0)
        )
        if doc_id in lexical_scores and doc_id in vector_scores:
            score += 0.15
        ranked.append((score, doc_id))
    for rank, (score, doc_id) in enumerate(
        sorted(ranked, reverse=True)[:entry_limit],
        start=1,
    ):
        priorities[doc_id] += score + 1.0 / rank
    return len(candidate_ids)


def add_stored_entry_hub_entries(
    context: deep.DatasetContext,
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    entry_limit: int,
    vector_hub_probe_limit: int,
) -> dict[str, int]:
    lexical_scores, lexical_touched = lexical_hub_scores(
        context,
        hub_index,
        query,
    )
    vector_scores, vector_touched = vector_hub_scores(
        hub_index,
        query,
        vector_hub_probe_limit,
    )
    hub_candidates = apply_fused_entry_scores(
        query,
        lexical_scores,
        vector_scores,
        priorities,
        entry_limit,
    )
    return {
        'lexical_hub_touched': lexical_touched,
        'vector_hub_touched': vector_touched,
        'hub_candidates': hub_candidates,
    }


def lexical_probe_scores(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    probe_limit: int,
) -> tuple[dict[int, float], int]:
    if not deep.oracle.has_lexical_component(query):
        return {}, 0
    candidate_ids = posting_union_doc_ids(context, query)
    scored: list[tuple[float, int]] = []
    for doc_id in candidate_ids:
        doc = context.docs[context.doc_index_by_id[doc_id]]
        bm25_score, _title_score, _body_score = deep.oracle.bm25_components(
            doc,
            query,
            context.stats,
        )
        if bm25_score > 0.0:
            scored.append((bm25_score, doc_id))
    return dict(
        (doc_id, score)
        for score, doc_id in sorted(scored, reverse=True)[:probe_limit]
    ), len(candidate_ids)


def vector_probe_scores(
    context: deep.DatasetContext,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: deep.oracle.QuerySpec,
    probe_limit: int,
) -> tuple[dict[int, float], int]:
    if not deep.oracle.has_vector_component(query):
        return {}, 0
    scores: dict[int, float] = {}
    for hit in entry_index.topk(query.query_vector, probe_limit):
        doc = context.docs[context.doc_index_by_id[hit.doc_id]]
        scores[hit.doc_id] = deep.oracle.vector_raw_value(
            doc.vector,
            query.query_vector,
            deep.oracle.DEFAULT_VECTOR_METRIC,
        )
    return scores, entry_index.row_count


def add_fused_probe_entries(
    context: deep.DatasetContext,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    entry_limit: int,
    probe_limit: int,
) -> dict[str, int]:
    lexical_scores, lexical_touched = lexical_probe_scores(
        context,
        query,
        probe_limit,
    )
    vector_scores, vector_touched = vector_probe_scores(
        context,
        entry_index,
        query,
        probe_limit,
    )
    candidate_ids = set(lexical_scores) | set(vector_scores)
    if not candidate_ids:
        return {
            'lexical_probe_touched': lexical_touched,
            'vector_probe_touched': vector_touched,
        }

    bm25_norm = deep.oracle.normalize_minmax(
        {
            doc_id: lexical_scores.get(doc_id, 0.0)
            for doc_id in candidate_ids
        },
        higher_is_better=True,
    )
    vector_norm = deep.oracle.normalize_minmax(
        {
            doc_id: vector_scores.get(doc_id, 0.0)
            for doc_id in candidate_ids
        },
        higher_is_better=deep.oracle.vector_metric_higher_is_better(
            deep.oracle.DEFAULT_VECTOR_METRIC,
        ),
    )
    ranked: list[tuple[float, int]] = []
    for doc_id in candidate_ids:
        score = (
            query.bm25_weight * bm25_norm.get(doc_id, 0.0) +
            query.vector_weight * vector_norm.get(doc_id, 0.0)
        )
        if doc_id in lexical_scores and doc_id in vector_scores:
            score += 0.15
        ranked.append((score, doc_id))
    for rank, (score, doc_id) in enumerate(
        sorted(ranked, reverse=True)[:entry_limit],
        start=1,
    ):
        priorities[doc_id] += score + 1.0 / rank
    return {
        'lexical_probe_touched': lexical_touched,
        'vector_probe_touched': vector_touched,
    }


def add_mixed_fused_entries(
    context: deep.DatasetContext,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    selector: str,
    entry_limit: int,
    source_probe_limit: int,
    vector_hub_probe_limit: int,
) -> dict[str, int]:
    if selector == 'fused_lexhub_vector_probe':
        lexical_scores, lexical_hub_touched = lexical_hub_scores(
            context,
            hub_index,
            query,
        )
        vector_scores, vector_probe_touched = vector_probe_scores(
            context,
            entry_index,
            query,
            source_probe_limit,
        )
        hub_candidates = apply_fused_entry_scores(
            query,
            lexical_scores,
            vector_scores,
            priorities,
            entry_limit,
        )
        return {
            'lexical_hub_touched': lexical_hub_touched,
            'vector_probe_touched': vector_probe_touched,
            'hub_candidates': hub_candidates,
        }
    if selector == 'fused_lexprobe_vector_hub':
        lexical_scores, lexical_probe_touched = lexical_probe_scores(
            context,
            query,
            source_probe_limit,
        )
        vector_scores, vector_hub_touched = vector_hub_scores(
            hub_index,
            query,
            vector_hub_probe_limit,
        )
        hub_candidates = apply_fused_entry_scores(
            query,
            lexical_scores,
            vector_scores,
            priorities,
            entry_limit,
        )
        return {
            'lexical_probe_touched': lexical_probe_touched,
            'vector_hub_touched': vector_hub_touched,
            'hub_candidates': hub_candidates,
        }
    raise ValueError(f'unknown mixed selector: {selector}')


def add_ivf_fused_entries(
    context: deep.DatasetContext,
    ivf_index: VectorIvfEntryIndex,
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    selector: str,
    entry_limit: int,
    source_probe_limit: int,
    vector_ivf_probes: int,
    vector_ivf_doc_budget: int,
) -> dict[str, int]:
    if selector == 'fused_lexprobe_vector_ivf':
        lexical_scores, lexical_probe_touched = lexical_probe_scores(
            context,
            query,
            source_probe_limit,
        )
        lexical_counts = {
            'lexical_probe_touched': lexical_probe_touched,
        }
    elif selector == 'fused_lexhub_vector_ivf':
        lexical_scores, lexical_hub_touched = lexical_hub_scores(
            context,
            hub_index,
            query,
        )
        lexical_counts = {
            'lexical_hub_touched': lexical_hub_touched,
        }
    else:
        raise ValueError(f'unknown IVF selector: {selector}')
    vector_scores, vector_counts = vector_ivf_scores(
        ivf_index,
        query,
        vector_ivf_probes,
        vector_ivf_doc_budget,
        source_probe_limit,
    )
    hub_candidates = apply_fused_entry_scores(
        query,
        lexical_scores,
        vector_scores,
        priorities,
        entry_limit,
    )
    return {
        **lexical_counts,
        **vector_counts,
        'hub_candidates': hub_candidates,
    }


def add_graph_fused_entries(
    context: deep.DatasetContext,
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    selector: str,
    entry_limit: int,
    source_probe_limit: int,
    vector_graph_seed_limit: int,
    vector_graph_doc_budget: int,
) -> dict[str, int]:
    if selector == 'fused_lexprobe_vector_graph':
        lexical_scores, lexical_probe_touched = lexical_probe_scores(
            context,
            query,
            source_probe_limit,
        )
        lexical_counts = {
            'lexical_probe_touched': lexical_probe_touched,
        }
    elif selector == 'fused_lexhub_vector_graph':
        lexical_scores, lexical_hub_touched = lexical_hub_scores(
            context,
            hub_index,
            query,
        )
        lexical_counts = {
            'lexical_hub_touched': lexical_hub_touched,
        }
    else:
        raise ValueError(f'unknown graph selector: {selector}')
    vector_scores, vector_counts = vector_graph_scores(
        context,
        hub_index,
        query,
        vector_graph_seed_limit,
        vector_graph_doc_budget,
        source_probe_limit,
    )
    hub_candidates = apply_fused_entry_scores(
        query,
        lexical_scores,
        vector_scores,
        priorities,
        entry_limit,
    )
    return {
        **lexical_counts,
        **vector_counts,
        'hub_candidates': hub_candidates,
    }


def add_knn_graph_fused_entries(
    context: deep.DatasetContext,
    hub_index: EntryHubIndex,
    knn_index: VectorKnnEntryIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    selector: str,
    entry_limit: int,
    source_probe_limit: int,
    vector_graph_seed_limit: int,
    vector_graph_doc_budget: int,
) -> dict[str, int]:
    if selector == 'fused_lexprobe_vector_knn':
        lexical_scores, lexical_probe_touched = lexical_probe_scores(
            context,
            query,
            source_probe_limit,
        )
        lexical_counts = {
            'lexical_probe_touched': lexical_probe_touched,
        }
    elif selector == 'fused_lexhub_vector_knn':
        lexical_scores, lexical_hub_touched = lexical_hub_scores(
            context,
            hub_index,
            query,
        )
        lexical_counts = {
            'lexical_hub_touched': lexical_hub_touched,
        }
    else:
        raise ValueError(f'unknown kNN selector: {selector}')
    vector_scores, vector_counts = vector_knn_graph_scores(
        knn_index,
        hub_index,
        query,
        vector_graph_seed_limit,
        vector_graph_doc_budget,
        source_probe_limit,
    )
    hub_candidates = apply_fused_entry_scores(
        query,
        lexical_scores,
        vector_scores,
        priorities,
        entry_limit,
    )
    return {
        **lexical_counts,
        **vector_counts,
        'hub_candidates': hub_candidates,
    }


def add_stored_graph_hub_entries(
    context: deep.DatasetContext,
    hub_index: EntryHubIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    entry_limit: int,
    vector_hub_probe_limit: int,
) -> dict[str, int]:
    lexical_scores, lexical_touched = lexical_graph_hub_scores(
        context,
        hub_index,
        query,
    )
    vector_scores, vector_touched = vector_graph_hub_scores(
        hub_index,
        query,
        vector_hub_probe_limit,
    )
    hub_candidates = apply_fused_entry_scores(
        query,
        lexical_scores,
        vector_scores,
        priorities,
        entry_limit,
    )
    return {
        'lexical_hub_touched': lexical_touched,
        'vector_hub_touched': vector_touched,
        'hub_candidates': hub_candidates,
    }


def entry_priorities(
    context: deep.DatasetContext,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    hub_index: EntryHubIndex | None,
    ivf_index: VectorIvfEntryIndex | None,
    knn_index: VectorKnnEntryIndex | None,
    query: deep.oracle.QuerySpec,
    selector: str,
    entry_limit: int,
    source_probe_limit: int,
    vector_hub_probe_limit: int,
    vector_ivf_probes: int,
    vector_ivf_doc_budget: int,
    vector_graph_seed_limit: int,
    vector_graph_doc_budget: int,
) -> tuple[dict[int, float], dict[str, int]]:
    priorities: Counter[int] = Counter()
    source_counts = {
        'lexical_touched': 0,
        'lexical_probe_touched': 0,
        'lexical_hub_touched': 0,
        'vector_touched': 0,
        'vector_probe_touched': 0,
        'vector_hub_touched': 0,
        'vector_ivf_cells_touched': 0,
        'vector_ivf_docs_scored': 0,
        'vector_graph_seeds': 0,
        'vector_graph_docs_scored': 0,
        'vector_knn_seeds': 0,
        'vector_knn_docs_scored': 0,
        'hub_candidates': 0,
        'static_touched': 0,
    }
    if selector in ('lexical_postings_only',):
        source_counts['lexical_touched'] = add_lexical_entries(
            context,
            query,
            priorities,
        )
    if selector in ('lexical_probe_only', 'source_aware'):
        source_counts['lexical_probe_touched'] = add_lexical_probe_entries(
            context,
            query,
            priorities,
            source_probe_limit,
        )
    if selector in ('vector_lsh_only',):
        source_counts['vector_touched'] = add_vector_entries(
            context,
            query,
            priorities,
        )
    if selector in ('vector_probe_only', 'source_aware'):
        source_counts['vector_probe_touched'] = add_vector_probe_entries(
            entry_index,
            query,
            priorities,
            source_probe_limit,
        )
    if selector == 'fused_probe':
        fused_counts = add_fused_probe_entries(
            context,
            entry_index,
            query,
            priorities,
            entry_limit,
            source_probe_limit,
        )
        source_counts.update(fused_counts)
    if selector == 'stored_entry_hubs':
        if hub_index is None:
            raise ValueError('stored_entry_hubs requires an entry hub index')
        hub_counts = add_stored_entry_hub_entries(
            context,
            hub_index,
            query,
            priorities,
            entry_limit,
            vector_hub_probe_limit,
        )
        source_counts.update(hub_counts)
    if selector in ('fused_lexhub_vector_probe', 'fused_lexprobe_vector_hub'):
        if hub_index is None:
            raise ValueError(f'{selector} requires an entry hub index')
        mixed_counts = add_mixed_fused_entries(
            context,
            entry_index,
            hub_index,
            query,
            priorities,
            selector,
            entry_limit,
            source_probe_limit,
            vector_hub_probe_limit,
        )
        source_counts.update(mixed_counts)
    if selector in ('fused_lexprobe_vector_ivf', 'fused_lexhub_vector_ivf'):
        if hub_index is None:
            raise ValueError(f'{selector} requires an entry hub index')
        if ivf_index is None:
            raise ValueError(f'{selector} requires a vector IVF index')
        ivf_counts = add_ivf_fused_entries(
            context,
            ivf_index,
            hub_index,
            query,
            priorities,
            selector,
            entry_limit,
            source_probe_limit,
            vector_ivf_probes,
            vector_ivf_doc_budget,
        )
        source_counts.update(ivf_counts)
    if selector in ('fused_lexprobe_vector_graph', 'fused_lexhub_vector_graph'):
        if hub_index is None:
            raise ValueError(f'{selector} requires an entry hub index')
        graph_counts = add_graph_fused_entries(
            context,
            hub_index,
            query,
            priorities,
            selector,
            entry_limit,
            source_probe_limit,
            vector_graph_seed_limit,
            vector_graph_doc_budget,
        )
        source_counts.update(graph_counts)
    if selector in ('fused_lexprobe_vector_knn', 'fused_lexhub_vector_knn'):
        if hub_index is None:
            raise ValueError(f'{selector} requires an entry hub index')
        if knn_index is None:
            raise ValueError(f'{selector} requires a vector kNN index')
        knn_counts = add_knn_graph_fused_entries(
            context,
            hub_index,
            knn_index,
            query,
            priorities,
            selector,
            entry_limit,
            source_probe_limit,
            vector_graph_seed_limit,
            vector_graph_doc_budget,
        )
        source_counts.update(knn_counts)
    if selector == 'stored_graph_hubs':
        if hub_index is None:
            raise ValueError('stored_graph_hubs requires an entry hub index')
        graph_hub_counts = add_stored_graph_hub_entries(
            context,
            hub_index,
            query,
            priorities,
            entry_limit,
            vector_hub_probe_limit,
        )
        source_counts.update(graph_hub_counts)
    if selector in ('static_only', 'source_aware'):
        before = len(priorities)
        add_static_entries(context, priorities)
        source_counts['static_touched'] = max(len(priorities) - before, 0)
    if not priorities:
        add_static_entries(context, priorities)
        source_counts['static_touched'] = len(priorities)
    selected = dict(priorities.most_common(entry_limit))
    return selected, source_counts


def edge_score_hints(
    context: deep.DatasetContext,
    graph: dict[int, list[int]],
) -> dict[tuple[int, int], float]:
    hints: dict[tuple[int, int], float] = {}
    for source_doc_id, neighbors in graph.items():
        source_row = context.doc_index_by_id[source_doc_id]
        source_vector = context.vectors[source_row]
        source_tokens = context.token_sets[source_doc_id]
        source_title = set(context.docs[source_row].title_tokens)
        for target_doc_id in neighbors:
            target_row = context.doc_index_by_id[target_doc_id]
            target_vector = context.vectors[target_row]
            target_tokens = context.token_sets[target_doc_id]
            target_title = set(context.docs[target_row].title_tokens)
            lexical = sum(
                context.idf.get(token, 0.0)
                for token in source_tokens & target_tokens
            )
            title = sum(
                context.idf.get(token, 0.0)
                for token in source_title & target_title
            )
            dense = max(float(source_vector @ target_vector), 0.0)
            hints[(source_doc_id, target_doc_id)] = dense + 0.10 * lexical + 0.20 * title
    return hints


def rerank_candidates(
    candidate_ids: list[int],
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    top_k: int,
) -> list[int]:
    ranked = sorted(
        (
            hits_by_doc_id[doc_id]
            for doc_id in candidate_ids
            if doc_id in hits_by_doc_id
        ),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return [hit.doc_id for hit in ranked[:top_k]]


def build_segment(
    context: deep.DatasetContext,
    path: Path,
) -> graph_segment.HybridGraphSegment:
    doc_ids = [doc.doc_id for doc in context.docs]
    edge_classes = phase1.build_edge_classes(context, context.all_in_one_graph)
    lexical_hints, vector_hints = phase1.build_hints(context)
    graph_segment.write_hybrid_graph_segment(
        path,
        doc_ids,
        context.all_in_one_graph,
        edge_classes=edge_classes,
        lexical_hints=lexical_hints,
        vector_hints=vector_hints,
        score_hints=edge_score_hints(context, context.all_in_one_graph),
    )
    return graph_segment.HybridGraphSegment.open(path)


def evaluate_selector(
    context: deep.DatasetContext,
    segment: graph_segment.HybridGraphSegment,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    hub_index: EntryHubIndex | None,
    ivf_index: VectorIvfEntryIndex | None,
    knn_index: VectorKnnEntryIndex | None,
    query: deep.oracle.QuerySpec,
    exact_ids: list[int],
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    selector: str,
    entry_limit: int,
    source_probe_limit: int,
    vector_hub_probe_limit: int,
    vector_ivf_probes: int,
    vector_ivf_doc_budget: int,
    vector_graph_seed_limit: int,
    vector_graph_doc_budget: int,
    visit_budget: int,
    top_k: int,
) -> dict[str, Any]:
    priorities, source_counts = entry_priorities(
        context,
        entry_index,
        hub_index,
        ivf_index,
        knn_index,
        query,
        selector,
        entry_limit,
        source_probe_limit,
        vector_hub_probe_limit,
        vector_ivf_probes,
        vector_ivf_doc_budget,
        vector_graph_seed_limit,
        vector_graph_doc_budget,
    )
    started = time.perf_counter()
    traversal = segment.traverse_source_aware(
        priorities,
        visit_budget=visit_budget,
        top_k=top_k,
    )
    traversal_ms = (time.perf_counter() - started) * 1000.0
    rerank_started = time.perf_counter()
    ranked = rerank_candidates(
        traversal.visited_doc_ids,
        hits_by_doc_id,
        top_k,
    )
    rerank_ms = (time.perf_counter() - rerank_started) * 1000.0
    exact_set = set(exact_ids)
    ranked_set = set(ranked)
    missed = sorted(exact_set - ranked_set)[:10]
    return {
        'entry_count': len(priorities),
        'candidate_count': traversal.candidate_count,
        'exact_rerank_count': len(traversal.visited_doc_ids),
        'traversal_ms': traversal_ms,
        'rerank_ms': rerank_ms,
        'topk_overlap_vs_exact': len(ranked_set & exact_set) / float(top_k),
        'qrels': deep.qrels_metrics(context, query, ranked, top_k),
        'source_counts': source_counts,
        'missed_exact_doc_ids_sample': missed,
    }


def evaluate_exact_guided_control(
    segment: graph_segment.HybridGraphSegment,
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    exact_ids: list[int],
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    top_k: int,
    visit_budget: int,
) -> dict[str, Any]:
    score_by_doc_id = {
        doc_id: hit.score for doc_id, hit in hits_by_doc_id.items()
    }
    entries = phase1.graph_entries(context, query)
    started = time.perf_counter()
    traversal = segment.traverse(
        entries,
        score_by_doc_id,
        visit_budget=visit_budget,
        top_k=top_k,
    )
    traversal_ms = (time.perf_counter() - started) * 1000.0
    ranked = traversal.ranked_doc_ids
    exact_set = set(exact_ids)
    ranked_set = set(ranked)
    return {
        'entry_count': len(set(entries)),
        'candidate_count': traversal.candidate_count,
        'exact_rerank_count': traversal.candidate_count,
        'traversal_ms': traversal_ms,
        'rerank_ms': 0.0,
        'topk_overlap_vs_exact': len(ranked_set & exact_set) / float(top_k),
        'qrels': deep.qrels_metrics(context, query, ranked, top_k),
        'source_counts': {
            'lexical_touched': 0,
            'lexical_probe_touched': 0,
            'lexical_hub_touched': 0,
            'vector_touched': 0,
            'vector_probe_touched': 0,
            'vector_hub_touched': 0,
            'vector_ivf_cells_touched': 0,
            'vector_ivf_docs_scored': 0,
            'vector_graph_seeds': 0,
            'vector_graph_docs_scored': 0,
            'vector_knn_seeds': 0,
            'vector_knn_docs_scored': 0,
            'hub_candidates': 0,
            'static_touched': 0,
        },
        'missed_exact_doc_ids_sample': sorted(exact_set - ranked_set)[:10],
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'queries': len(rows),
        'entry_count': average([row['entry_count'] for row in rows]),
        'candidate_count': average([row['candidate_count'] for row in rows]),
        'exact_rerank_count': average([
            row['exact_rerank_count'] for row in rows
        ]),
        'topk_overlap_vs_exact': average([
            row['topk_overlap_vs_exact'] for row in rows
        ]),
        'qrels_recall@100': average_optional([
            row['qrels']['recall@100'] for row in rows
        ]),
        'qrels_ndcg@10': average_optional([
            row['qrels']['ndcg@10'] for row in rows
        ]),
        'traversal_ms': average([row['traversal_ms'] for row in rows]),
        'rerank_ms': average([row['rerank_ms'] for row in rows]),
        'lexical_touched': average([
            row['source_counts']['lexical_touched'] for row in rows
        ]),
        'lexical_probe_touched': average([
            row['source_counts']['lexical_probe_touched'] for row in rows
        ]),
        'lexical_hub_touched': average([
            row['source_counts']['lexical_hub_touched'] for row in rows
        ]),
        'vector_touched': average([
            row['source_counts']['vector_touched'] for row in rows
        ]),
        'vector_probe_touched': average([
            row['source_counts']['vector_probe_touched'] for row in rows
        ]),
        'vector_hub_touched': average([
            row['source_counts']['vector_hub_touched'] for row in rows
        ]),
        'vector_ivf_cells_touched': average([
            row['source_counts']['vector_ivf_cells_touched'] for row in rows
        ]),
        'vector_ivf_docs_scored': average([
            row['source_counts']['vector_ivf_docs_scored'] for row in rows
        ]),
        'vector_graph_seeds': average([
            row['source_counts']['vector_graph_seeds'] for row in rows
        ]),
        'vector_graph_docs_scored': average([
            row['source_counts']['vector_graph_docs_scored'] for row in rows
        ]),
        'vector_knn_seeds': average([
            row['source_counts']['vector_knn_seeds'] for row in rows
        ]),
        'vector_knn_docs_scored': average([
            row['source_counts']['vector_knn_docs_scored'] for row in rows
        ]),
        'hub_candidates': average([
            row['source_counts']['hub_candidates'] for row in rows
        ]),
    }


def evaluate_dataset(
    args: argparse.Namespace,
    dataset: str,
    query_classes: list[str],
    work_dir: Path,
) -> dict[str, Any]:
    context = deep.load_context(
        args.fixture_root,
        args.beir_dir,
        dataset,
        args.model,
        args.docs_limit,
        args.query_limit,
        args.top_k,
    )
    entry_index = rabitq8_entry.Rabitq8EntryIndex.from_vectors(
        [doc.doc_id for doc in context.docs],
        context.vectors,
    )
    hub_index = build_entry_hub_index(
        context,
        args.entry_hub_count,
        args.term_hubs_per_token,
    )
    ivf_index = build_vector_ivf_entry_index(
        context,
        args.vector_ivf_cell_count,
    )
    knn_index = build_vector_knn_entry_index(
        context,
        args.vector_knn_neighbors,
    )
    segment = build_segment(context, work_dir / f'{dataset}.bm25v-graph')
    selectors = [
        'exact_guided_control',
        'static_only',
        'lexical_postings_only',
        'lexical_probe_only',
        'vector_lsh_only',
        'vector_probe_only',
        'fused_probe',
        'fused_lexprobe_vector_ivf',
        'fused_lexhub_vector_ivf',
        'fused_lexprobe_vector_graph',
        'fused_lexhub_vector_graph',
        'fused_lexprobe_vector_knn',
        'fused_lexhub_vector_knn',
        'fused_lexhub_vector_probe',
        'fused_lexprobe_vector_hub',
        'stored_entry_hubs',
        'stored_graph_hubs',
        'source_aware',
    ]
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        query_class: {selector: [] for selector in selectors}
        for query_class in query_classes
    }
    for base_query in context.queries:
        for query_class in query_classes:
            query = query_variant(base_query, query_class)
            exact_ids, hits_by_doc_id, _exact_ms = deep.exact_rank_map(
                context,
                query,
                args.top_k,
            )
            rows[query_class]['exact_guided_control'].append(
                evaluate_exact_guided_control(
                    segment,
                    context,
                    query,
                    exact_ids,
                    hits_by_doc_id,
                    args.top_k,
                    args.visit_budget,
                )
            )
            for selector in selectors[1:]:
                rows[query_class][selector].append(
                    evaluate_selector(
                        context,
                        segment,
                        entry_index,
                        hub_index,
                        ivf_index,
                        knn_index,
                        query,
                        exact_ids,
                        hits_by_doc_id,
                        selector,
                        args.entry_limit,
                        args.source_probe_limit,
                        args.vector_hub_probe_limit,
                        args.vector_ivf_probes,
                        args.vector_ivf_doc_budget,
                        args.vector_graph_seed_limit,
                        args.vector_graph_doc_budget,
                        args.visit_budget,
                        args.top_k,
                    )
                )
    return {
        'dataset': dataset,
        'model': args.model,
        'documents': len(context.docs),
        'queries': len(context.queries),
        'vector_entry_index': {
            'kind': 'rabitq8_int8_scan',
            'dimensions': entry_index.dimensions,
            'rows': entry_index.row_count,
            'bytes': entry_index.bytes,
            'bytes_per_doc': entry_index.bytes_per_doc,
        },
        'entry_hub_index': {
            'kind': 'stored_entry_hubs',
            'hub_docs': len(hub_index.hub_doc_ids),
            'term_count': len(hub_index.term_hubs),
            'graph_term_count': len(hub_index.graph_term_hubs),
            'bytes': hub_index.bytes,
            'bytes_per_hub': hub_index.bytes_per_doc,
        },
        'vector_ivf_entry_index': {
            'kind': 'vector_ivf_entry',
            'cell_count': ivf_index.cell_count,
            'bytes': ivf_index.bytes,
            'bytes_per_doc': ivf_index.bytes_per_doc,
        },
        'vector_knn_entry_index': {
            'kind': 'vector_knn_graph',
            'neighbor_count': knn_index.neighbor_count,
            'bytes': knn_index.bytes,
            'bytes_per_doc': knn_index.bytes_per_doc,
        },
        'query_classes': {
            query_class: {
                selector: {
                    'summary': summarize(selector_rows),
                    'queries': selector_rows,
                }
                for selector, selector_rows in selector_map.items()
            }
            for query_class, selector_map in rows.items()
        },
    }


def cross_dataset_summary(
    results: dict[str, Any],
    query_classes: list[str],
) -> dict[str, Any]:
    selectors = [
        'exact_guided_control',
        'static_only',
        'lexical_postings_only',
        'lexical_probe_only',
        'vector_lsh_only',
        'vector_probe_only',
        'fused_probe',
        'fused_lexprobe_vector_ivf',
        'fused_lexhub_vector_ivf',
        'fused_lexprobe_vector_graph',
        'fused_lexhub_vector_graph',
        'fused_lexprobe_vector_knn',
        'fused_lexhub_vector_knn',
        'fused_lexhub_vector_probe',
        'fused_lexprobe_vector_hub',
        'stored_entry_hubs',
        'stored_graph_hubs',
        'source_aware',
    ]
    summary: dict[str, Any] = {}
    metric_keys = [
        'entry_count',
        'candidate_count',
        'exact_rerank_count',
        'topk_overlap_vs_exact',
        'qrels_recall@100',
        'qrels_ndcg@10',
        'traversal_ms',
        'rerank_ms',
        'lexical_touched',
        'lexical_probe_touched',
        'lexical_hub_touched',
        'vector_touched',
        'vector_probe_touched',
        'vector_hub_touched',
        'vector_ivf_cells_touched',
        'vector_ivf_docs_scored',
        'vector_graph_seeds',
        'vector_graph_docs_scored',
        'vector_knn_seeds',
        'vector_knn_docs_scored',
        'hub_candidates',
    ]
    for query_class in query_classes:
        summary[query_class] = {}
        for selector in selectors:
            selector_summaries = [
                result['query_classes'][query_class][selector]['summary']
                for result in results.values()
            ]
            summary[query_class][selector] = {
                key: average_optional([item[key] for item in selector_summaries])
                for key in metric_keys
            }
    return summary


def main() -> None:
    args = parse_args()
    datasets = deep.split_csv(args.datasets)
    query_classes = deep.split_csv(args.query_classes)
    with tempfile.TemporaryDirectory(prefix='bm25v-entry-selection-') as tmpdir:
        work_dir = Path(tmpdir)
        results = {
            dataset: evaluate_dataset(args, dataset, query_classes, work_dir)
            for dataset in datasets
        }
    output = {
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'fixture_root': str(args.fixture_root),
        'beir_dir': str(args.beir_dir),
        'datasets': datasets,
        'model': args.model,
        'docs_limit': args.docs_limit,
        'query_limit': args.query_limit,
        'query_classes': query_classes,
        'top_k': args.top_k,
        'visit_budget': args.visit_budget,
        'entry_limit': args.entry_limit,
        'source_probe_limit': args.source_probe_limit,
        'entry_hub_count': args.entry_hub_count,
        'term_hubs_per_token': args.term_hubs_per_token,
        'vector_hub_probe_limit': args.vector_hub_probe_limit,
        'vector_ivf_cell_count': args.vector_ivf_cell_count,
        'vector_ivf_probes': args.vector_ivf_probes,
        'vector_ivf_doc_budget': args.vector_ivf_doc_budget,
        'vector_graph_seed_limit': args.vector_graph_seed_limit,
        'vector_graph_doc_budget': args.vector_graph_doc_budget,
        'vector_knn_neighbors': args.vector_knn_neighbors,
        'summary': cross_dataset_summary(results, query_classes),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
