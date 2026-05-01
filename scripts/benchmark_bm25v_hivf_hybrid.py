#!/usr/bin/env python3

from __future__ import annotations

import argparse
import heapq
import json
import math
import platform
import statistics
import subprocess
import time
import uuid
import zlib
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import Any

import benchmark_bm25v_hivf_gate as hivf
import benchmark_bm25v_oracle as oracle


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-hivf-hybrid-scifact-bge-m3-current.json'
)
DEFAULT_TERM_FAMILY_BUCKETS = 128


@dataclass(frozen=True)
class NodeMetadata:
    title_term_upper: dict[str, float]
    body_term_upper: dict[str, float]
    pivot_min_distances: hivf.np.ndarray | None = None
    pivot_max_distances: hivf.np.ndarray | None = None
    vector_min_values: hivf.np.ndarray | None = None
    vector_max_values: hivf.np.ndarray | None = None
    subvector_radii: hivf.np.ndarray | None = None
    vector_ball_centroids: hivf.np.ndarray | None = None
    vector_ball_radii: hivf.np.ndarray | None = None


@dataclass(frozen=True)
class HybridTree:
    label: str
    index: hivf.HivfIndex
    metadata: dict[int, NodeMetadata]
    pivot_vectors: hivf.np.ndarray | None = None


@dataclass(frozen=True)
class BoundComponents:
    bm25_upper: float
    vector_upper: float
    fused_upper: float


@dataclass(frozen=True)
class LexicalUpperOptions:
    mode: str
    family_buckets: int
    topn: int
    exact_terms_by_field: dict[str, set[str]]
    term_centric_query_upper: dict[int, float] | None = None


@dataclass(frozen=True)
class TermCentricUpperIndex:
    title_postings: dict[str, tuple[tuple[int, int, float], ...]]
    body_postings: dict[str, tuple[tuple[int, int, float], ...]]
    node_count: int


@dataclass(frozen=True)
class HybridHivfResult:
    query_name: str
    k: int
    hits: list[oracle.Hit]
    elapsed_ms: float
    nodes_total: int
    nodes_popped: int
    leaves_total: int
    leaves_opened: int
    scored_documents: int
    filtered_documents: int
    duplicate_documents: int
    frontier_upper_bound: float | None
    topk_threshold: float | None
    certified: bool
    stop_reason: str
    tree_explain: list[dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark fixed-normalization hybrid hIVF pruning.',
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=(
            oracle.DEFAULT_FIXTURE_DIR /
            'beir-scifact-bge-m3' /
            'docs.jsonl'
        ),
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=(
            oracle.DEFAULT_FIXTURE_DIR /
            'beir-scifact-bge-m3' /
            'queries.jsonl'
        ),
    )
    parser.add_argument('--docs', type=int, default=500)
    parser.add_argument('--query-limit', type=int, default=25)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument(
        '--configs',
        type=hivf.parse_configs,
        default=tuple(hivf.parse_config(item) for item in ('16x3x8',)),
        help='Comma-separated branchxdepthxleaf_size configs.',
    )
    parser.add_argument('--iterations', type=int, default=2)
    parser.add_argument(
        '--hivf-bound-mode',
        choices=('centroid_radius', 'pivot_range'),
        default='centroid_radius',
    )
    parser.add_argument(
        '--vector-upper-mode',
        choices=(
            'centroid-radius',
            'aabb',
            'subvector-balls',
            'multi-balls',
            'quantized-multi-balls',
            'node-exact',
        ),
        default='centroid-radius',
        help=(
            'Vector upper-bound model for source-scheduler diagnostics. '
            'aabb uses per-node vector min/max boxes. '
            'subvector-balls uses one radius per centroid subvector. '
            'multi-balls covers each node with several vector balls. '
            'quantized-multi-balls stores decoded scalar-quantized ball '
            'centers with inflated radii for exact-safe diagnostics. '
            'node-exact scans every vector owned by the node to compute the '
            'exact best vector score upper bound; it is an oracle control, '
            'not a production implementation.'
        ),
    )
    parser.add_argument(
        '--vector-upper-subvectors',
        type=int,
        default=16,
        help='Subvector count for --vector-upper-mode subvector-balls.',
    )
    parser.add_argument(
        '--vector-upper-balls',
        type=int,
        default=4,
        help='Covering ball count for --vector-upper-mode multi-balls.',
    )
    parser.add_argument(
        '--vector-upper-quantization-bits',
        type=int,
        choices=(8, 16),
        default=8,
        help='Center quantization bits for quantized-multi-balls.',
    )
    parser.add_argument(
        '--vector-upper-quantization-scope',
        choices=('tree', 'global'),
        default='tree',
        help='Quantization codebook scope for quantized-multi-balls.',
    )
    parser.add_argument('--hivf-pivot-count', type=int, default=8)
    parser.add_argument(
        '--layout-mode',
        choices=(
            'vector_hivf',
            'term_shard_hivf',
            'static_field_term_hivf',
            'field_term_family_hivf',
            'adaptive_field_term_family_hivf',
            'workload_adaptive_field_term_family_hivf',
            'value_adaptive_field_term_family_hivf',
            'overlap_field_term_family_hivf',
            'workload_overlap_field_term_family_hivf',
            'workload_query_field_term_family_hivf',
            'query_field_term_hivf',
        ),
        default='vector_hivf',
        help=(
            'Physical layout to test. vector_hivf builds one vector tree; '
            'term_shard_hivf builds a small forest partitioned by a primary '
            'lexical term; static_field_term_hivf builds a disjoint static '
            'field/term shard directory; field_term_family_hivf splits rare '
            'field/term residuals into bounded stable family buckets; '
            'adaptive_field_term_family_hivf chooses that split from '
            'generation label statistics; '
            'workload_adaptive_field_term_family_hivf uses query workload '
            'statistics to select explicit field/term labels; '
            'value_adaptive_field_term_family_hivf combines label frequency, '
            'label value, query distribution, and selectivity; '
            'overlap_field_term_family_hivf allows bounded multi-shard '
            'document membership with query-time doc-id deduplication; '
            'workload_overlap_field_term_family_hivf keeps overlap '
            'memberships and forces query labels into explicit shards when '
            'possible; '
            'workload_query_field_term_family_hivf assigns bounded '
            'memberships from the workload query field/term labels that '
            'actually match each document; '
            'query_field_term_hivf is an oracle probe that partitions '
            'documents by the strongest query field/term signal.'
        ),
    )
    parser.add_argument(
        '--term-shards',
        type=int,
        default=256,
        help='Maximum lexical shards for term-aware layout probes.',
    )
    parser.add_argument(
        '--term-family-buckets',
        type=int,
        default=DEFAULT_TERM_FAMILY_BUCKETS,
        help=(
            'Residual family bucket count for field_term_family_hivf. '
            'The total shard count remains bounded by --term-shards.'
        ),
    )
    parser.add_argument(
        '--field-term-overlap',
        type=int,
        default=2,
        help=(
            'Maximum field/term shard memberships per document for '
            'overlap_field_term_family_hivf.'
        ),
    )
    parser.add_argument(
        '--query-label-overlap',
        type=int,
        default=1,
        help=(
            'Maximum workload query field/term label memberships per '
            'document for workload_query_field_term_family_hivf.'
        ),
    )
    parser.add_argument(
        '--query-label-boost',
        type=float,
        default=8.0,
        help=(
            'Query-distribution boost for '
            'workload_adaptive_field_term_family_hivf label selection.'
        ),
    )
    parser.add_argument(
        '--query-label-min-idf',
        type=float,
        default=4.0,
        help=(
            'Minimum field-specific IDF for workload query field/term labels. '
            'This keeps common terms from dominating static query-label '
            'layout probes.'
        ),
    )
    parser.add_argument(
        '--label-value-weight',
        type=float,
        default=2.0,
        help='Allocator-v2 weight for generation-local field/term value.',
    )
    parser.add_argument(
        '--label-query-weight',
        type=float,
        default=8.0,
        help='Allocator-v2 weight for query-distribution label value.',
    )
    parser.add_argument(
        '--label-tightness-weight',
        type=float,
        default=2.0,
        help='Allocator-v2 weight for label selectivity/tightness.',
    )
    parser.add_argument(
        '--vector-metric',
        choices=('l2',),
        default='l2',
        help='Hybrid hIVF bound prototype currently certifies L2 only.',
    )
    parser.add_argument(
        '--source-scheduler-mode',
        choices=(
            'fused_upper',
            'lexical_first',
            'vector_first',
            'query_match_first',
            'source_balanced',
            'bm25_dominance_first',
        ),
        default='fused_upper',
        help=(
            'Frontier expansion priority. Certification still uses the true '
            'maximum fused upper bound, so non-fused priorities are exact-safe '
            'scheduler experiments.'
        ),
    )
    parser.add_argument(
        '--lexical-upper-mode',
        choices=(
            'node-exact',
            'term-centric-exact',
            'topn-residual',
            'family',
            'workload-exact-family',
            'half-workload-exact-family',
        ),
        default='node-exact',
        help=(
            'Lexical upper-bound representation used by the hybrid scheduler. '
            'term-centric-exact has the same exact upper values as node-exact '
            'but reports term-posting access costs. Family and top-N modes '
            'are safe compressed-bound experiments.'
        ),
    )
    parser.add_argument(
        '--upper-family-buckets',
        type=int,
        default=DEFAULT_TERM_FAMILY_BUCKETS,
        help='Family bucket count for compressed lexical upper experiments.',
    )
    parser.add_argument(
        '--upper-topn',
        type=int,
        default=64,
        help='Top-N entries per node and field for topn-residual upper.',
    )
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def git_text(args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ['git', *args],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ''
    return completed.stdout.strip()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def flatten_hivf_nodes(root: Any) -> list[Any]:
    nodes: list[Any] = []

    def visit(node: Any) -> None:
        nodes.append(node)
        for child in node.children:
            visit(child)

    visit(root)
    return nodes


def squared_l2_to_seed(
    vectors: hivf.np.ndarray,
    seed: hivf.np.ndarray,
) -> hivf.np.ndarray:
    deltas = vectors - seed
    return hivf.np.einsum('ij,ij->i', deltas, deltas)


def choose_pivot_vectors(
    vectors: hivf.np.ndarray,
    pivot_count: int,
) -> hivf.np.ndarray:
    if pivot_count <= 0:
        return hivf.np.empty((0, vectors.shape[1]), dtype=hivf.np.float32)
    target = min(pivot_count, vectors.shape[0])
    seed_indices = [0]
    min_distances = squared_l2_to_seed(vectors, vectors[0])
    while len(seed_indices) < target:
        next_index = int(hivf.np.argmax(min_distances))
        seed_indices.append(next_index)
        min_distances = hivf.np.minimum(
            min_distances,
            squared_l2_to_seed(vectors, vectors[next_index]),
        )
    return vectors[seed_indices].copy()


def build_vector_covering_balls(
    vectors: hivf.np.ndarray,
    ball_count: int,
) -> tuple[hivf.np.ndarray, hivf.np.ndarray]:
    if ball_count <= 0:
        raise ValueError('--vector-upper-balls must be positive')
    target = min(ball_count, vectors.shape[0])
    center_indices = [0]
    min_distances = squared_l2_to_seed(vectors, vectors[0])
    while len(center_indices) < target:
        next_index = int(hivf.np.argmax(min_distances))
        center_indices.append(next_index)
        min_distances = hivf.np.minimum(
            min_distances,
            squared_l2_to_seed(vectors, vectors[next_index]),
        )

    centroids = vectors[center_indices].copy()
    deltas = vectors[:, None, :] - centroids[None, :, :]
    distances = hivf.np.sqrt(hivf.np.einsum('ijk,ijk->ij', deltas, deltas))
    assignments = hivf.np.argmin(distances, axis=1)
    radii = hivf.np.zeros(target, dtype=hivf.np.float32)
    for ball in range(target):
        mask = assignments == ball
        if bool(mask.any()):
            radii[ball] = float(distances[mask, ball].max())
    return centroids.astype(hivf.np.float32), radii


def vector_quantization_params(
    vectors: hivf.np.ndarray,
    bits: int,
) -> tuple[hivf.np.ndarray, hivf.np.ndarray]:
    levels = float((1 << bits) - 1)
    min_values = vectors.min(axis=0).astype(hivf.np.float32)
    max_values = vectors.max(axis=0).astype(hivf.np.float32)
    steps = (max_values - min_values) / levels
    safe_steps = hivf.np.where(steps > 0.0, steps, 1.0).astype(hivf.np.float32)
    return min_values, safe_steps


def quantize_vector_ball_centers(
    centers: hivf.np.ndarray,
    radii: hivf.np.ndarray,
    min_values: hivf.np.ndarray,
    steps: hivf.np.ndarray,
    bits: int,
) -> tuple[hivf.np.ndarray, hivf.np.ndarray]:
    levels = float((1 << bits) - 1)
    codes = hivf.np.rint((centers - min_values) / steps)
    codes = hivf.np.clip(codes, 0.0, levels)
    decoded = (min_values + codes * steps).astype(hivf.np.float32)
    errors = decoded - centers
    center_errors = hivf.np.sqrt(hivf.np.einsum('ij,ij->i', errors, errors))
    inflated_radii = (radii + center_errors).astype(hivf.np.float32)
    return decoded, inflated_radii


def build_node_metadata(
    index: hivf.HivfIndex,
    stats: oracle.Bm25Stats,
    pivot_vectors: hivf.np.ndarray | None,
    vector_upper_mode: str,
    vector_upper_subvectors: int,
    vector_upper_balls: int,
    vector_upper_quantization_bits: int,
    quantization_params: tuple[hivf.np.ndarray, hivf.np.ndarray] | None = None,
) -> dict[int, NodeMetadata]:
    metadata: dict[int, NodeMetadata] = {}
    quantization_min_values = None
    quantization_steps = None
    if vector_upper_mode == 'quantized-multi-balls':
        if quantization_params is not None:
            quantization_min_values, quantization_steps = quantization_params
        else:
            quantization_min_values, quantization_steps = (
                vector_quantization_params(
                    index.vectors,
                    vector_upper_quantization_bits,
                )
            )
    for node in flatten_hivf_nodes(index.root):
        title_upper: dict[str, float] = {}
        body_upper: dict[str, float] = {}
        docs = [index.docs[int(row)] for row in node.doc_indices]
        for doc in docs:
            oracle.update_term_upper(
                title_upper,
                doc.title_tokens,
                stats.fields['title'],
                stats.num_docs,
            )
            oracle.update_term_upper(
                body_upper,
                doc.body_tokens,
                stats.fields['body'],
                stats.num_docs,
            )
        pivot_mins = None
        pivot_maxes = None
        vector_min_values = None
        vector_max_values = None
        subvector_radii = None
        vector_ball_centroids = None
        vector_ball_radii = None
        node_vectors = None
        if pivot_vectors is not None and pivot_vectors.shape[0] > 0:
            node_vectors = index.vectors[node.doc_indices]
            deltas = node_vectors[:, None, :] - pivot_vectors[None, :, :]
            distances = hivf.np.sqrt(
                hivf.np.einsum('ijk,ijk->ij', deltas, deltas),
            )
            pivot_mins = distances.min(axis=0)
            pivot_maxes = distances.max(axis=0)
        if vector_upper_mode == 'aabb':
            if node_vectors is None:
                node_vectors = index.vectors[node.doc_indices]
            vector_min_values = node_vectors.min(axis=0)
            vector_max_values = node_vectors.max(axis=0)
        if vector_upper_mode == 'subvector-balls':
            if vector_upper_subvectors <= 0:
                raise ValueError('--vector-upper-subvectors must be positive')
            if index.vectors.shape[1] % vector_upper_subvectors != 0:
                raise ValueError(
                    '--vector-upper-subvectors must divide vector dimensions'
                )
            if node_vectors is None:
                node_vectors = index.vectors[node.doc_indices]
            width = index.vectors.shape[1] // vector_upper_subvectors
            radii = []
            for part in range(vector_upper_subvectors):
                start = part * width
                end = start + width
                deltas = (
                    node_vectors[:, start:end] -
                    node.centroid[start:end]
                )
                distances = hivf.np.sqrt(
                    hivf.np.einsum('ij,ij->i', deltas, deltas),
                )
                radii.append(float(distances.max()))
            subvector_radii = hivf.np.asarray(radii, dtype=hivf.np.float32)
        if vector_upper_mode in ('multi-balls', 'quantized-multi-balls'):
            if node_vectors is None:
                node_vectors = index.vectors[node.doc_indices]
            vector_ball_centroids, vector_ball_radii = (
                build_vector_covering_balls(
                    node_vectors,
                    vector_upper_balls,
                )
            )
            if vector_upper_mode == 'quantized-multi-balls':
                if (
                    quantization_min_values is None or
                    quantization_steps is None
                ):
                    raise ValueError('vector quantization params are missing')
                vector_ball_centroids, vector_ball_radii = (
                    quantize_vector_ball_centers(
                        vector_ball_centroids,
                        vector_ball_radii,
                        quantization_min_values,
                        quantization_steps,
                        vector_upper_quantization_bits,
                    )
                )
        metadata[int(node.node_id)] = NodeMetadata(
            title_term_upper=title_upper,
            body_term_upper=body_upper,
            pivot_min_distances=pivot_mins,
            pivot_max_distances=pivot_maxes,
            vector_min_values=vector_min_values,
            vector_max_values=vector_max_values,
            subvector_radii=subvector_radii,
            vector_ball_centroids=vector_ball_centroids,
            vector_ball_radii=vector_ball_radii,
        )
    return metadata


def primary_term_for_doc(
    doc: oracle.Document,
    stats: oracle.Bm25Stats,
) -> str:
    best_term = '__empty__'
    best_idf = -1.0
    for token in set((*doc.title_tokens, *doc.body_tokens)):
        title_df = stats.fields['title'].dfs.get(token, 0)
        body_df = stats.fields['body'].dfs.get(token, 0)
        idf = max(
            oracle.bm25_idf(stats.num_docs, title_df),
            oracle.bm25_idf(stats.num_docs, body_df),
        )
        if idf > best_idf or (idf == best_idf and token < best_term):
            best_term = token
            best_idf = idf
    return best_term


def partition_term_shards(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
    shard_count: int,
) -> list[tuple[str, list[oracle.Document]]]:
    active = oracle.active_documents(docs)
    if shard_count <= 1 or len(active) <= 1:
        return [('all', active)]

    doc_terms = [(doc, primary_term_for_doc(doc, stats)) for doc in active]
    term_counts: dict[str, int] = {}
    for _, term in doc_terms:
        term_counts[term] = term_counts.get(term, 0) + 1

    kept_terms = {
        term
        for term, _ in sorted(
            term_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:max(shard_count - 1, 1)]
    }
    shards: dict[str, list[oracle.Document]] = {
        term: [] for term in sorted(kept_terms)
    }
    shards['__other__'] = []
    for doc, term in doc_terms:
        label = term if term in kept_terms else '__other__'
        shards[label].append(doc)

    return [
        (label, shard_docs)
        for label, shard_docs in sorted(shards.items())
        if shard_docs
    ]


def primary_field_term_for_doc(
    doc: oracle.Document,
    stats: oracle.Bm25Stats,
) -> str:
    labels = field_term_labels_for_doc(doc, stats, 1)
    return labels[0] if labels else '__empty__'


def field_term_scores_for_doc(
    doc: oracle.Document,
    stats: oracle.Bm25Stats,
) -> list[tuple[float, str]]:
    scores: list[tuple[float, str]] = []
    for field_name, tokens, field_weight in (
        ('title', doc.title_tokens, 2.0),
        ('body', doc.body_tokens, 1.0),
    ):
        if not tokens:
            continue
        term_freqs: dict[str, int] = {}
        for token in tokens:
            term_freqs[token] = term_freqs.get(token, 0) + 1
        for token, term_freq in term_freqs.items():
            score = field_weight * oracle.bm25_term_contribution(
                term_freq,
                len(tokens),
                token,
                stats.fields[field_name],
                stats.num_docs,
            )
            label = f'{field_name}:{token}'
            scores.append((score, label))
    return sorted(scores, key=lambda item: (-item[0], item[1]))


def field_term_labels_for_doc(
    doc: oracle.Document,
    stats: oracle.Bm25Stats,
    max_labels: int,
) -> list[str]:
    if max_labels <= 0:
        raise ValueError('--field-term-overlap must be positive')
    labels: list[str] = []
    seen: set[str] = set()
    for _, label in field_term_scores_for_doc(doc, stats):
        if label in seen:
            continue
        labels.append(label)
        seen.add(label)
        if len(labels) >= max_labels:
            break
    return labels or ['__empty__']


def partition_static_field_term_shards(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
    shard_count: int,
) -> list[tuple[str, list[oracle.Document]]]:
    active = oracle.active_documents(docs)
    if shard_count <= 1 or len(active) <= 1:
        return [('all', active)]

    doc_labels = [
        (doc, primary_field_term_for_doc(doc, stats))
        for doc in active
    ]
    label_counts: dict[str, int] = {}
    for _, label in doc_labels:
        label_counts[label] = label_counts.get(label, 0) + 1

    kept_labels = {
        label
        for label, _ in sorted(
            label_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:max(shard_count - 1, 1)]
    }
    shards: dict[str, list[oracle.Document]] = {
        label: [] for label in sorted(kept_labels)
    }
    shards['__other__'] = []
    for doc, label in doc_labels:
        shard_label = label if label in kept_labels else '__other__'
        shards[shard_label].append(doc)

    return [
        (label, shard_docs)
        for label, shard_docs in sorted(shards.items())
        if shard_docs
    ]


def stable_family_label(label: str, bucket_count: int) -> str:
    if bucket_count <= 0:
        raise ValueError('--term-family-buckets must be positive')
    bucket = zlib.crc32(label.encode('utf-8')) % bucket_count
    return f'__family_{bucket:03d}'


def shannon_entropy(values: list[int]) -> float:
    total = sum(values)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for value in values:
        if value <= 0:
            continue
        probability = value / total
        entropy -= probability * math.log2(probability)
    return entropy


def field_term_doc_labels(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
) -> list[tuple[oracle.Document, str]]:
    return [
        (doc, primary_field_term_for_doc(doc, stats))
        for doc in oracle.active_documents(docs)
    ]


def workload_field_term_doc_labels(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    max_query_label_docs: int | None = None,
) -> list[tuple[oracle.Document, str]]:
    query_weights = query_label_weights(queries, stats)
    candidates: list[tuple[oracle.Document, str, str, float]] = []
    candidates_by_label: dict[str, list[int]] = {}
    for doc in oracle.active_documents(docs):
        best_query_value = 0.0
        best_query_label = ''
        fallback_label = '__empty__'
        for score, label in field_term_scores_for_doc(doc, stats):
            if fallback_label == '__empty__':
                fallback_label = label
            query_weight = query_weights.get(label, 0.0)
            query_value = score * query_weight
            if (
                query_value > best_query_value or
                (
                    query_value == best_query_value and
                    query_value > 0.0 and
                    label < best_query_label
                )
            ):
                best_query_value = query_value
                best_query_label = label
        index = len(candidates)
        candidates.append((
            doc,
            fallback_label,
            best_query_label,
            best_query_value,
        ))
        if best_query_value > 0.0:
            candidates_by_label.setdefault(best_query_label, []).append(index)

    kept_query_doc_indexes: set[int] | None = None
    if max_query_label_docs is not None:
        kept_query_doc_indexes = set()
        limit = max(0, max_query_label_docs)
        for label, indexes in candidates_by_label.items():
            indexes.sort(
                key=lambda index: (
                    -candidates[index][3],
                    candidates[index][0].doc_id,
                    label,
                ),
            )
            kept_query_doc_indexes.update(indexes[:limit])

    doc_labels: list[tuple[oracle.Document, str]] = []
    for index, (doc, fallback_label, best_query_label, best_query_value) in (
        enumerate(candidates)
    ):
        use_query_label = best_query_value > 0.0 and (
            kept_query_doc_indexes is None or index in kept_query_doc_indexes
        )
        doc_labels.append((
            doc,
            best_query_label if use_query_label else fallback_label,
        ))
    return doc_labels


def overlap_field_term_doc_labels(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
    max_labels: int,
) -> list[tuple[oracle.Document, str]]:
    doc_labels: list[tuple[oracle.Document, str]] = []
    for doc in oracle.active_documents(docs):
        for label in field_term_labels_for_doc(doc, stats, max_labels):
            doc_labels.append((doc, label))
    return doc_labels


def top_labels_by_count(
    labels: list[str],
    kept_label_count: int,
) -> set[str]:
    label_counts: dict[str, int] = {}
    for label in labels:
        label_counts[label] = label_counts.get(label, 0) + 1
    return {
        label
        for label, _ in sorted(
            label_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:kept_label_count]
    }


def label_priority_sort_key(
    label: str,
    label_counts: dict[str, int],
    priorities: dict[str, float] | None,
) -> tuple[float, int, str]:
    priority = priorities.get(label, 1.0) if priorities is not None else 1.0
    count = label_counts.get(label, 0)
    return (-(priority * count), -count, label)


def select_kept_field_term_labels(
    labels: list[str],
    kept_label_count: int,
    priorities: dict[str, float] | None,
    forced_labels: set[str] | None,
) -> tuple[set[str], dict[str, Any]]:
    label_counts: dict[str, int] = {}
    for label in labels:
        label_counts[label] = label_counts.get(label, 0) + 1

    forced_available = sorted(
        (forced_labels or set()) & set(label_counts),
        key=lambda label: label_priority_sort_key(
            label,
            label_counts,
            priorities,
        ),
    )
    forced_kept = forced_available[:kept_label_count]
    kept_labels = set(forced_kept)

    remaining = max(kept_label_count - len(kept_labels), 0)
    if remaining > 0:
        candidates = [
            label for label in label_counts
            if label not in kept_labels
        ]
        candidates.sort(
            key=lambda label: label_priority_sort_key(
                label,
                label_counts,
                priorities,
            ),
        )
        kept_labels.update(candidates[:remaining])

    return kept_labels, {
        'forced_query_labels': len(forced_labels or set()),
        'forced_query_labels_available': len(forced_available),
        'forced_query_labels_kept': len(forced_kept),
        'forced_query_labels_dropped': (
            max(len(forced_available) - len(forced_kept), 0)
        ),
        'top_forced_query_labels_kept': forced_kept[:16],
    }


def query_label_weights(
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    min_idf: float = 0.0,
) -> dict[str, float]:
    weights: dict[str, float] = {}
    for query in queries:
        lexical_weight = query.bm25_weight
        if lexical_weight <= 0.0:
            continue
        for token in dict.fromkeys(query.query_tokens):
            for field_name, field_weight in (
                ('title', query.title_weight),
                ('body', query.body_weight),
            ):
                label = f'{field_name}:{token}'
                field_stats = stats.fields[field_name]
                idf = oracle.bm25_idf(
                    stats.num_docs,
                    field_stats.dfs.get(token, 0),
                )
                if idf < min_idf:
                    continue
                weights[label] = (
                    weights.get(label, 0.0) +
                    lexical_weight * field_weight * idf
                )
    if not weights:
        return {}
    max_weight = max(weights.values())
    if max_weight <= 0.0:
        return {}
    return {
        label: weight / max_weight
        for label, weight in weights.items()
        if weight > 0.0
    }


def query_label_priorities(
    doc_labels: list[tuple[oracle.Document, str]],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    boost: float,
    min_idf: float = 0.0,
) -> dict[str, float]:
    labels = {label for _, label in doc_labels}
    weights = query_label_weights(queries, stats, min_idf)
    return {
        label: 1.0 + max(boost, 0.0) * weights.get(label, 0.0)
        for label in labels
    }


def normalize_positive(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    max_value = max(values.values())
    if max_value <= 0.0:
        return {}
    return {
        label: max(value, 0.0) / max_value
        for label, value in values.items()
    }


def generation_label_values(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
) -> dict[str, float]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for doc in oracle.active_documents(docs):
        scores = field_term_scores_for_doc(doc, stats)
        if not scores:
            label = '__empty__'
            value = 0.0
        else:
            value, label = scores[0]
        totals[label] = totals.get(label, 0.0) + value
        counts[label] = counts.get(label, 0) + 1
    return {
        label: totals[label] / max(counts[label], 1)
        for label in totals
    }


def label_selectivity_values(labels: list[str]) -> dict[str, float]:
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    total = max(len(labels), 1)
    return {
        label: math.log1p(total / max(count, 1))
        for label, count in counts.items()
    }


def value_adaptive_label_priorities(
    docs: list[oracle.Document],
    doc_labels: list[tuple[oracle.Document, str]],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    value_weight: float,
    query_weight: float,
    tightness_weight: float,
) -> dict[str, float]:
    labels = [label for _, label in doc_labels]
    label_set = set(labels)
    generation_values = normalize_positive(generation_label_values(docs, stats))
    query_values = query_label_weights(queries, stats)
    tightness_values = normalize_positive(label_selectivity_values(labels))
    return {
        label: (
            1.0 +
            max(value_weight, 0.0) * generation_values.get(label, 0.0) +
            max(query_weight, 0.0) * query_values.get(label, 0.0) +
            max(tightness_weight, 0.0) * tightness_values.get(label, 0.0)
        )
        for label in label_set
    }


def routed_field_term_memberships(
    doc_labels: list[tuple[oracle.Document, str]],
    kept_labels: set[str],
    family_buckets: int,
) -> list[tuple[oracle.Document, str, str]]:
    memberships: list[tuple[oracle.Document, str, str]] = []
    seen: set[tuple[str, int]] = set()
    for doc, label in doc_labels:
        shard_label = (
            label if label in kept_labels else
            stable_family_label(label, family_buckets)
        )
        key = (shard_label, doc.doc_id)
        if key in seen:
            continue
        seen.add(key)
        memberships.append((doc, label, shard_label))
    return memberships


def partition_field_term_labels(
    doc_labels: list[tuple[oracle.Document, str]],
    kept_labels: set[str],
    family_buckets: int,
) -> list[tuple[str, list[oracle.Document]]]:
    shards: dict[str, list[oracle.Document]] = {
        label: [] for label in sorted(kept_labels)
    }
    for doc, _, shard_label in routed_field_term_memberships(
        doc_labels,
        kept_labels,
        family_buckets,
    ):
        shards.setdefault(shard_label, []).append(doc)

    return [
        (label, shard_docs)
        for label, shard_docs in sorted(shards.items())
        if shard_docs
    ]


def field_term_layout_metadata(
    doc_labels: list[tuple[oracle.Document, str]],
    kept_labels: set[str],
    family_buckets: int,
    partitions: list[tuple[str, list[oracle.Document]]],
    selection_reason: str,
    target_max_family_size: int | None = None,
) -> dict[str, Any]:
    active_doc_ids = {doc.doc_id for doc, _ in doc_labels}
    routed = routed_field_term_memberships(
        doc_labels,
        kept_labels,
        family_buckets,
    )
    total_memberships = len(routed)
    explicit_memberships = sum(
        1 for _, label, _ in routed if label in kept_labels
    )
    family_bucket_counts: dict[str, int] = {}
    for _, label, shard_label in routed:
        if label in kept_labels:
            continue
        family_bucket_counts[shard_label] = (
            family_bucket_counts.get(shard_label, 0) + 1
        )
    family_sizes = list(family_bucket_counts.values())
    shard_sizes = [len(shard_docs) for _, shard_docs in partitions]
    active_count = len(active_doc_ids)
    family_entropy = shannon_entropy(family_sizes)
    normalized_family_entropy = (
        family_entropy / math.log2(len(family_sizes))
        if len(family_sizes) > 1 else 0.0
    )
    return {
        'selection_reason': selection_reason,
        'effective_term_family_buckets': family_buckets,
        'kept_explicit_labels': len(kept_labels),
        'unique_candidate_labels': len({label for _, label in doc_labels}),
        'active_documents': active_count,
        'total_shard_memberships': total_memberships,
        'membership_duplication_ratio': (
            total_memberships / max(active_count, 1)
        ),
        'explicit_membership_ratio': (
            explicit_memberships / max(total_memberships, 1)
        ),
        'family_bucket_count_used': len(family_sizes),
        'largest_family_bucket_size': max(family_sizes, default=0),
        'target_max_family_bucket_size': target_max_family_size,
        'family_entropy': family_entropy,
        'normalized_family_entropy': normalized_family_entropy,
        'largest_shard_size': max(shard_sizes, default=0),
        'largest_shard_ratio': (
            max(shard_sizes, default=0) / max(active_count, 1)
        ),
    }


def build_field_term_family_partitions(
    doc_labels: list[tuple[oracle.Document, str]],
    shard_count: int,
    family_buckets: int,
    selection_reason: str,
    target_max_family_size: int | None = None,
    label_priorities: dict[str, float] | None = None,
    forced_labels: set[str] | None = None,
) -> tuple[list[tuple[str, list[oracle.Document]]], dict[str, Any]]:
    family_buckets = max(1, min(family_buckets, shard_count - 1))
    kept_label_count = max(shard_count - family_buckets, 1)
    kept_labels, forced_metadata = select_kept_field_term_labels(
        [label for _, label in doc_labels],
        kept_label_count,
        label_priorities,
        forced_labels,
    )
    partitions = partition_field_term_labels(
        doc_labels,
        kept_labels,
        family_buckets,
    )
    metadata = field_term_layout_metadata(
        doc_labels,
        kept_labels,
        family_buckets,
        partitions,
        selection_reason,
        target_max_family_size=target_max_family_size,
    )
    if forced_labels is not None:
        metadata.update(forced_metadata)
    if label_priorities is not None:
        prioritized = [
            label for label in kept_labels
            if label_priorities.get(label, 1.0) > 1.0
        ]
        metadata['query_prioritized_kept_labels'] = len(prioritized)
        metadata['top_query_prioritized_labels'] = sorted(
            prioritized,
            key=lambda label: (-label_priorities.get(label, 0.0), label),
        )[:16]
    return partitions, metadata


def partition_field_term_family_shards(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
    shard_count: int,
    family_buckets: int,
) -> tuple[list[tuple[str, list[oracle.Document]]], dict[str, Any]]:
    doc_labels = field_term_doc_labels(docs, stats)
    if shard_count <= 1 or len(doc_labels) <= 1:
        partitions = [('all', [doc for doc, _ in doc_labels])]
        return partitions, {'selection_reason': 'single_shard'}

    return build_field_term_family_partitions(
        doc_labels,
        shard_count,
        family_buckets,
        'fixed_family_buckets',
    )


def candidate_family_bucket_counts(shard_count: int) -> list[int]:
    upper_bound = max(1, shard_count // 2)
    candidates = [16, 32, 64, 128]
    return sorted({max(1, min(item, upper_bound)) for item in candidates})


def max_family_bucket_size(
    labels: list[str],
    kept_labels: set[str],
    family_buckets: int,
) -> int:
    bucket_counts: dict[str, int] = {}
    for label in labels:
        if label in kept_labels:
            continue
        family_label = stable_family_label(label, family_buckets)
        bucket_counts[family_label] = bucket_counts.get(family_label, 0) + 1
    return max(bucket_counts.values(), default=0)


def choose_adaptive_family_buckets(
    labels: list[str],
    shard_count: int,
) -> tuple[int, int]:
    if not labels:
        return 1, 1
    target_max_bucket = max(8, int(len(labels) ** 0.5))
    best_candidate = 1
    best_overflow = None
    for family_buckets in candidate_family_bucket_counts(shard_count):
        kept_label_count = max(shard_count - family_buckets, 1)
        kept_labels = top_labels_by_count(labels, kept_label_count)
        max_bucket = max_family_bucket_size(
            labels,
            kept_labels,
            family_buckets,
        )
        overflow = max(0, max_bucket - target_max_bucket)
        if overflow == 0:
            return family_buckets, target_max_bucket
        if best_overflow is None or overflow < best_overflow:
            best_candidate = family_buckets
            best_overflow = overflow
    return best_candidate, target_max_bucket


def partition_adaptive_field_term_family_shards(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
    shard_count: int,
) -> tuple[list[tuple[str, list[oracle.Document]]], dict[str, Any]]:
    doc_labels = field_term_doc_labels(docs, stats)
    if shard_count <= 1 or len(doc_labels) <= 1:
        partitions = [('all', [doc for doc, _ in doc_labels])]
        return partitions, {'selection_reason': 'single_shard'}

    labels = [label for _, label in doc_labels]
    family_buckets, target_max_family_size = choose_adaptive_family_buckets(
        labels,
        shard_count,
    )
    return build_field_term_family_partitions(
        doc_labels,
        shard_count,
        family_buckets,
        'adaptive_sqrt_residual_family_size',
        target_max_family_size=target_max_family_size,
    )


def partition_workload_adaptive_field_term_family_shards(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    shard_count: int,
    query_label_boost: float,
) -> tuple[list[tuple[str, list[oracle.Document]]], dict[str, Any]]:
    active_count = len(oracle.active_documents(docs))
    query_label_doc_cap = max(8, int(active_count ** 0.5))
    doc_labels = workload_field_term_doc_labels(
        docs,
        queries,
        stats,
        max_query_label_docs=query_label_doc_cap,
    )
    if shard_count <= 1 or len(doc_labels) <= 1:
        partitions = [('all', [doc for doc, _ in doc_labels])]
        return partitions, {'selection_reason': 'single_shard'}

    labels = [label for _, label in doc_labels]
    family_buckets, target_max_family_size = choose_adaptive_family_buckets(
        labels,
        shard_count,
    )
    label_priorities = query_label_priorities(
        doc_labels,
        queries,
        stats,
        query_label_boost,
    )
    query_weights = query_label_weights(queries, stats)
    forced_labels = set(query_weights) & set(labels)
    partitions, metadata = build_field_term_family_partitions(
        doc_labels,
        shard_count,
        family_buckets,
        'workload_adaptive_query_label_priority',
        target_max_family_size=target_max_family_size,
        label_priorities=label_priorities,
        forced_labels=forced_labels,
    )
    metadata['query_label_boost'] = query_label_boost
    metadata['query_label_weight_count'] = len(query_weights)
    metadata['query_routed_documents'] = sum(
        1 for _, label in doc_labels
        if label in query_weights
    )
    metadata['query_label_doc_cap'] = query_label_doc_cap
    return partitions, metadata


def partition_value_adaptive_field_term_family_shards(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    shard_count: int,
    value_weight: float,
    query_weight: float,
    tightness_weight: float,
) -> tuple[list[tuple[str, list[oracle.Document]]], dict[str, Any]]:
    active_count = len(oracle.active_documents(docs))
    query_label_doc_cap = max(8, int(active_count ** 0.5))
    doc_labels = workload_field_term_doc_labels(
        docs,
        queries,
        stats,
        max_query_label_docs=query_label_doc_cap,
    )
    if shard_count <= 1 or len(doc_labels) <= 1:
        partitions = [('all', [doc for doc, _ in doc_labels])]
        return partitions, {'selection_reason': 'single_shard'}

    labels = [label for _, label in doc_labels]
    family_buckets, target_max_family_size = choose_adaptive_family_buckets(
        labels,
        shard_count,
    )
    label_priorities = value_adaptive_label_priorities(
        docs,
        doc_labels,
        queries,
        stats,
        value_weight,
        query_weight,
        tightness_weight,
    )
    query_weights = query_label_weights(queries, stats)
    forced_labels = set(query_weights) & set(labels)
    partitions, metadata = build_field_term_family_partitions(
        doc_labels,
        shard_count,
        family_buckets,
        'value_adaptive_label_value_query_tightness',
        target_max_family_size=target_max_family_size,
        label_priorities=label_priorities,
        forced_labels=forced_labels,
    )
    metadata['label_value_weight'] = value_weight
    metadata['label_query_weight'] = query_weight
    metadata['label_tightness_weight'] = tightness_weight
    metadata['priority_mean'] = statistics.fmean(
        label_priorities.values()
    ) if label_priorities else 0.0
    metadata['priority_max'] = max(label_priorities.values(), default=0.0)
    metadata['query_routed_documents'] = sum(
        1 for _, label in doc_labels
        if label in query_weights
    )
    metadata['query_label_doc_cap'] = query_label_doc_cap
    return partitions, metadata


def partition_overlap_field_term_family_shards(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
    shard_count: int,
    max_labels: int,
) -> tuple[list[tuple[str, list[oracle.Document]]], dict[str, Any]]:
    doc_labels = overlap_field_term_doc_labels(docs, stats, max_labels)
    if shard_count <= 1 or len(doc_labels) <= 1:
        partitions = [('all', [doc for doc, _ in doc_labels])]
        return partitions, {'selection_reason': 'single_shard'}

    labels = [label for _, label in doc_labels]
    family_buckets, target_max_family_size = choose_adaptive_family_buckets(
        labels,
        shard_count,
    )
    partitions, metadata = build_field_term_family_partitions(
        doc_labels,
        shard_count,
        family_buckets,
        'adaptive_overlap_sqrt_residual_family_size',
        target_max_family_size=target_max_family_size,
    )
    metadata['field_term_overlap'] = max_labels
    return partitions, metadata


def partition_workload_overlap_field_term_family_shards(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    shard_count: int,
    query_label_boost: float,
    max_labels: int,
) -> tuple[list[tuple[str, list[oracle.Document]]], dict[str, Any]]:
    doc_labels = overlap_field_term_doc_labels(docs, stats, max_labels)
    if shard_count <= 1 or len(doc_labels) <= 1:
        partitions = [('all', [doc for doc, _ in doc_labels])]
        return partitions, {'selection_reason': 'single_shard'}

    labels = [label for _, label in doc_labels]
    family_buckets, target_max_family_size = choose_adaptive_family_buckets(
        labels,
        shard_count,
    )
    label_priorities = query_label_priorities(
        doc_labels,
        queries,
        stats,
        query_label_boost,
    )
    query_weights = query_label_weights(queries, stats)
    forced_labels = set(query_weights) & set(labels)
    partitions, metadata = build_field_term_family_partitions(
        doc_labels,
        shard_count,
        family_buckets,
        'workload_overlap_query_label_priority',
        target_max_family_size=target_max_family_size,
        label_priorities=label_priorities,
        forced_labels=forced_labels,
    )
    metadata['field_term_overlap'] = max_labels
    metadata['query_label_boost'] = query_label_boost
    metadata['query_label_weight_count'] = len(query_weights)
    return partitions, metadata


def matching_workload_query_labels_for_doc(
    doc: oracle.Document,
    stats: oracle.Bm25Stats,
    query_weights: dict[str, float],
    max_labels: int,
) -> list[str]:
    candidates: list[tuple[float, str]] = []
    for label, query_weight in query_weights.items():
        if ':' not in label:
            continue
        field_name, token = label.split(':', 1)
        tokens = oracle.tokens_for_field(doc, field_name)
        if not tokens:
            continue
        term_freq = 0
        for item in tokens:
            if item == token:
                term_freq += 1
        if term_freq <= 0:
            continue
        contribution = oracle.bm25_term_contribution(
            term_freq,
            len(tokens),
            token,
            stats.fields[field_name],
            stats.num_docs,
        )
        value = query_weight * contribution
        if value > 0.0:
            candidates.append((value, label))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return [label for _, label in candidates[:max_labels]]


def workload_query_field_term_doc_labels(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    max_labels: int,
    min_idf: float,
) -> tuple[list[tuple[oracle.Document, str]], dict[str, Any]]:
    if max_labels <= 0:
        raise ValueError('--field-term-overlap must be positive')
    query_weights = query_label_weights(queries, stats, min_idf)
    doc_labels: list[tuple[oracle.Document, str]] = []
    matched_docs = 0
    matched_memberships = 0
    fallback_memberships = 0
    for doc in oracle.active_documents(docs):
        labels = matching_workload_query_labels_for_doc(
            doc,
            stats,
            query_weights,
            max_labels,
        )
        if labels:
            matched_docs += 1
            matched_memberships += len(labels)
            for label in labels:
                doc_labels.append((doc, label))
        else:
            fallback_memberships += 1
            doc_labels.append((doc, primary_field_term_for_doc(doc, stats)))
    metadata = {
        'query_label_weight_count': len(query_weights),
        'query_label_min_idf': min_idf,
        'query_matching_documents': matched_docs,
        'query_matching_memberships': matched_memberships,
        'fallback_memberships': fallback_memberships,
        'field_term_overlap': max_labels,
    }
    return doc_labels, metadata


def partition_workload_query_field_term_family_shards(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    shard_count: int,
    query_label_boost: float,
    max_labels: int,
    min_idf: float,
) -> tuple[list[tuple[str, list[oracle.Document]]], dict[str, Any]]:
    doc_labels, query_metadata = workload_query_field_term_doc_labels(
        docs,
        queries,
        stats,
        max_labels,
        min_idf,
    )
    if shard_count <= 1 or len(doc_labels) <= 1:
        partitions = [('all', [doc for doc, _ in doc_labels])]
        return partitions, {'selection_reason': 'single_shard'}

    labels = [label for _, label in doc_labels]
    family_buckets, target_max_family_size = choose_adaptive_family_buckets(
        labels,
        shard_count,
    )
    label_priorities = query_label_priorities(
        doc_labels,
        queries,
        stats,
        query_label_boost,
        min_idf,
    )
    query_weights = query_label_weights(queries, stats, min_idf)
    forced_labels = set(query_weights) & set(labels)
    partitions, metadata = build_field_term_family_partitions(
        doc_labels,
        shard_count,
        family_buckets,
        'workload_query_matching_field_term_membership',
        target_max_family_size=target_max_family_size,
        label_priorities=label_priorities,
        forced_labels=forced_labels,
    )
    metadata.update(query_metadata)
    metadata['query_label_boost'] = query_label_boost
    return partitions, metadata


def query_field_term_label(
    doc: oracle.Document,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
) -> str:
    best_label = '__vector_only__'
    best_score = 0.0
    query_tokens = tuple(dict.fromkeys(query.query_tokens))
    if not query_tokens:
        return best_label
    for field_name, tokens, field_weight in (
        ('title', doc.title_tokens, query.title_weight),
        ('body', doc.body_tokens, query.body_weight),
    ):
        if not tokens:
            continue
        term_freqs: dict[str, int] = {}
        for token in tokens:
            term_freqs[token] = term_freqs.get(token, 0) + 1
        for token in query_tokens:
            term_freq = term_freqs.get(token, 0)
            if term_freq <= 0:
                continue
            contribution = field_weight * oracle.bm25_term_contribution(
                term_freq,
                len(tokens),
                token,
                stats.fields[field_name],
                stats.num_docs,
            )
            label = f'{field_name}:{token}'
            if (
                contribution > best_score or
                (contribution == best_score and label < best_label)
            ):
                best_label = label
                best_score = contribution
    return best_label


def partition_query_field_term_shards(
    docs: list[oracle.Document],
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
) -> list[tuple[str, list[oracle.Document]]]:
    active = oracle.active_documents(docs)
    if not oracle.has_lexical_component(query) or len(active) <= 1:
        return [('all', active)]
    shards: dict[str, list[oracle.Document]] = {}
    for doc in active:
        label = query_field_term_label(doc, query, stats)
        shards.setdefault(label, []).append(doc)
    return [
        (label, shard_docs)
        for label, shard_docs in sorted(shards.items())
        if shard_docs
    ]


def build_hybrid_tree(
    label: str,
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
    config: hivf.HivfConfig,
    args: argparse.Namespace,
    quantization_params: tuple[hivf.np.ndarray, hivf.np.ndarray] | None = None,
) -> HybridTree:
    index = hivf.build_hivf_index(docs, config, args.iterations)
    pivot_vectors = (
        choose_pivot_vectors(index.vectors, args.hivf_pivot_count)
        if args.hivf_bound_mode == 'pivot_range' else None
    )
    metadata = build_node_metadata(
        index,
        stats,
        pivot_vectors,
        args.vector_upper_mode,
        args.vector_upper_subvectors,
        args.vector_upper_balls,
        args.vector_upper_quantization_bits,
        quantization_params,
    )
    return HybridTree(
        label=label,
        index=index,
        metadata=metadata,
        pivot_vectors=pivot_vectors,
    )


def build_hybrid_trees(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
    config: hivf.HivfConfig,
    args: argparse.Namespace,
    query: oracle.QuerySpec | None = None,
    workload_queries: list[oracle.QuerySpec] | None = None,
) -> tuple[list[HybridTree], float, dict[str, Any]]:
    started = time.perf_counter()
    layout_metadata: dict[str, Any] = {}
    if args.layout_mode == 'query_field_term_hivf':
        if query is None:
            raise ValueError('query_field_term_hivf requires a query')
        partitions = partition_query_field_term_shards(docs, query, stats)
    elif args.layout_mode == 'static_field_term_hivf':
        partitions = partition_static_field_term_shards(
            docs,
            stats,
            args.term_shards,
        )
    elif args.layout_mode == 'field_term_family_hivf':
        partitions, layout_metadata = partition_field_term_family_shards(
            docs,
            stats,
            args.term_shards,
            args.term_family_buckets,
        )
    elif args.layout_mode == 'adaptive_field_term_family_hivf':
        partitions, layout_metadata = partition_adaptive_field_term_family_shards(
            docs,
            stats,
            args.term_shards,
        )
    elif args.layout_mode == 'workload_adaptive_field_term_family_hivf':
        if workload_queries is None:
            raise ValueError(
                'workload_adaptive_field_term_family_hivf requires queries'
            )
        partitions, layout_metadata = (
            partition_workload_adaptive_field_term_family_shards(
                docs,
                workload_queries,
                stats,
                args.term_shards,
                args.query_label_boost,
            )
        )
    elif args.layout_mode == 'value_adaptive_field_term_family_hivf':
        if workload_queries is None:
            raise ValueError(
                'value_adaptive_field_term_family_hivf requires queries'
            )
        partitions, layout_metadata = (
            partition_value_adaptive_field_term_family_shards(
                docs,
                workload_queries,
                stats,
                args.term_shards,
                args.label_value_weight,
                args.label_query_weight,
                args.label_tightness_weight,
            )
        )
    elif args.layout_mode == 'overlap_field_term_family_hivf':
        partitions, layout_metadata = partition_overlap_field_term_family_shards(
            docs,
            stats,
            args.term_shards,
            args.field_term_overlap,
        )
    elif args.layout_mode == 'workload_overlap_field_term_family_hivf':
        if workload_queries is None:
            raise ValueError(
                'workload_overlap_field_term_family_hivf requires queries'
            )
        partitions, layout_metadata = (
            partition_workload_overlap_field_term_family_shards(
                docs,
                workload_queries,
                stats,
                args.term_shards,
                args.query_label_boost,
                args.field_term_overlap,
            )
        )
    elif args.layout_mode == 'workload_query_field_term_family_hivf':
        if workload_queries is None:
            raise ValueError(
                'workload_query_field_term_family_hivf requires queries'
            )
        partitions, layout_metadata = (
            partition_workload_query_field_term_family_shards(
                docs,
                workload_queries,
                stats,
                args.term_shards,
                args.query_label_boost,
                args.query_label_overlap,
                args.query_label_min_idf,
            )
        )
    elif args.layout_mode == 'term_shard_hivf':
        partitions = partition_term_shards(docs, stats, args.term_shards)
    else:
        partitions = [('all', oracle.active_documents(docs))]
    quantization_params = None
    if (
        args.vector_upper_mode == 'quantized-multi-balls' and
        args.vector_upper_quantization_scope == 'global'
    ):
        active_vectors = hivf.np.asarray(
            [doc.vector for doc in oracle.active_documents(docs)],
            dtype=hivf.np.float32,
        )
        quantization_params = vector_quantization_params(
            active_vectors,
            args.vector_upper_quantization_bits,
        )
    trees = [
        build_hybrid_tree(
            label,
            shard_docs,
            stats,
            config,
            args,
            quantization_params,
        )
        for label, shard_docs in partitions
    ]
    return trees, (time.perf_counter() - started) * 1000.0, layout_metadata


def metadata_bm25_upper(
    metadata: NodeMetadata,
    query: oracle.QuerySpec,
) -> float:
    title_upper = sum(
        metadata.title_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    body_upper = sum(
        metadata.body_term_upper.get(token, 0.0)
        for token in query.query_tokens
    )
    return query.title_weight * title_upper + query.body_weight * body_upper


def metadata_bm25_upper_with_options(
    metadata: NodeMetadata,
    query: oracle.QuerySpec,
    options: LexicalUpperOptions,
) -> float:
    if (
        options.mode == 'term-centric-exact' and
        options.term_centric_query_upper is not None
    ):
        return options.term_centric_query_upper.get(id(metadata), 0.0)
    if options.mode == 'topn-residual':
        title_upper = topn_residual_field_upper(
            metadata.title_term_upper,
            query.query_tokens,
            options.topn,
        )
        body_upper = topn_residual_field_upper(
            metadata.body_term_upper,
            query.query_tokens,
            options.topn,
        )
    elif options.mode in {
        'family',
        'workload-exact-family',
        'half-workload-exact-family',
    }:
        title_upper = field_family_upper(
            metadata.title_term_upper,
            query.query_tokens,
            options.family_buckets,
            options.exact_terms_by_field.get('title', set()),
        )
        body_upper = field_family_upper(
            metadata.body_term_upper,
            query.query_tokens,
            options.family_buckets,
            options.exact_terms_by_field.get('body', set()),
        )
    else:
        title_upper = sum(
            metadata.title_term_upper.get(token, 0.0)
            for token in query.query_tokens
        )
        body_upper = sum(
            metadata.body_term_upper.get(token, 0.0)
            for token in query.query_tokens
        )
    return query.title_weight * title_upper + query.body_weight * body_upper


def pivot_lower_bound(
    metadata: NodeMetadata,
    pivot_query_distances: hivf.np.ndarray | None,
) -> float:
    if (
        pivot_query_distances is None or
        metadata.pivot_min_distances is None or
        metadata.pivot_max_distances is None
    ):
        return 0.0
    candidates = hivf.np.maximum(
        hivf.np.maximum(
            metadata.pivot_min_distances - pivot_query_distances,
            pivot_query_distances - metadata.pivot_max_distances,
        ),
        0.0,
    )
    return float(candidates.max())


def node_vector_lower_bound(
    node: Any,
    query_vector: hivf.np.ndarray,
    vectors: hivf.np.ndarray,
    metadata: NodeMetadata,
    pivot_query_distances: hivf.np.ndarray | None,
    vector_upper_mode: str,
) -> float:
    if vector_upper_mode == 'node-exact':
        node_vectors = vectors[node.doc_indices]
        deltas = node_vectors - query_vector
        distances = hivf.np.sqrt(hivf.np.einsum('ij,ij->i', deltas, deltas))
        return float(distances.min())
    base_lower_bound = max(
        hivf.node_lower_bound(node, query_vector),
        pivot_lower_bound(metadata, pivot_query_distances),
    )
    if vector_upper_mode == 'aabb':
        if (
            metadata.vector_min_values is None or
            metadata.vector_max_values is None
        ):
            raise ValueError('aabb vector upper metadata is missing')
        below = hivf.np.maximum(metadata.vector_min_values - query_vector, 0.0)
        above = hivf.np.maximum(query_vector - metadata.vector_max_values, 0.0)
        deltas = hivf.np.maximum(below, above)
        aabb_lower_bound = math.sqrt(float(hivf.np.dot(deltas, deltas)))
        return max(base_lower_bound, aabb_lower_bound)
    if vector_upper_mode == 'subvector-balls':
        if metadata.subvector_radii is None:
            raise ValueError('subvector vector upper metadata is missing')
        subvector_count = int(metadata.subvector_radii.shape[0])
        if query_vector.shape[0] % subvector_count != 0:
            raise ValueError('subvector count must divide query dimensions')
        width = query_vector.shape[0] // subvector_count
        squared = 0.0
        for part in range(subvector_count):
            start = part * width
            end = start + width
            delta = query_vector[start:end] - node.centroid[start:end]
            distance = math.sqrt(float(hivf.np.dot(delta, delta)))
            slack = max(distance - float(metadata.subvector_radii[part]), 0.0)
            squared += slack * slack
        return max(base_lower_bound, math.sqrt(squared))
    if vector_upper_mode in ('multi-balls', 'quantized-multi-balls'):
        if (
            metadata.vector_ball_centroids is None or
            metadata.vector_ball_radii is None
        ):
            raise ValueError('cover-ball vector upper metadata is missing')
        deltas = metadata.vector_ball_centroids - query_vector
        distances = hivf.np.sqrt(hivf.np.einsum('ij,ij->i', deltas, deltas))
        ball_lower_bounds = hivf.np.maximum(
            distances - metadata.vector_ball_radii,
            0.0,
        )
        multi_ball_lower_bound = float(ball_lower_bounds.min())
        return max(base_lower_bound, multi_ball_lower_bound)
    return base_lower_bound


def node_bound_components(
    node: Any,
    metadata: NodeMetadata,
    query: oracle.QuerySpec,
    query_vector: hivf.np.ndarray,
    vectors: hivf.np.ndarray,
    pivot_query_distances: hivf.np.ndarray | None,
    lexical_upper_options: LexicalUpperOptions,
    vector_upper_mode: str,
) -> BoundComponents:
    bm25_upper = 0.0
    if oracle.has_lexical_component(query):
        bm25_upper = oracle.fixed_bm25_norm(
            metadata_bm25_upper_with_options(
                metadata,
                query,
                lexical_upper_options,
            ),
            oracle.DEFAULT_BM25_FIXED_PIVOT,
        )
    vector_upper = 0.0
    if oracle.has_vector_component(query):
        vector_upper = oracle.fixed_vector_norm(
            node_vector_lower_bound(
                node,
                query_vector,
                vectors,
                metadata,
                pivot_query_distances,
                vector_upper_mode,
            ),
            'l2',
        )
    fused_upper = (
        query.bm25_weight * bm25_upper +
        query.vector_weight * vector_upper
    )
    return BoundComponents(
        bm25_upper=query.bm25_weight * bm25_upper,
        vector_upper=query.vector_weight * vector_upper,
        fused_upper=fused_upper,
    )


def scheduler_priority(
    components: BoundComponents,
    mode: str,
    query_affinity: float = 0.0,
) -> tuple[float, ...]:
    if mode == 'query_match_first':
        return (
            -query_affinity,
            -components.fused_upper,
            -components.bm25_upper,
            -components.vector_upper,
        )
    if mode == 'source_balanced':
        return (
            -min(components.bm25_upper, components.vector_upper),
            -components.fused_upper,
            -max(components.bm25_upper, components.vector_upper),
        )
    if mode == 'bm25_dominance_first':
        bm25_dominates = components.bm25_upper >= components.vector_upper
        return (
            0.0 if bm25_dominates else 1.0,
            -components.fused_upper,
            -components.bm25_upper,
            -components.vector_upper,
        )
    if mode == 'lexical_first':
        return (
            -components.bm25_upper,
            -components.fused_upper,
            -components.vector_upper,
        )
    if mode == 'vector_first':
        return (
            -components.vector_upper,
            -components.fused_upper,
            -components.bm25_upper,
        )
    return (
        -components.fused_upper,
        -components.bm25_upper,
        -components.vector_upper,
    )


def tree_query_affinity(
    label: str,
    query: oracle.QuerySpec,
    components: BoundComponents,
) -> float:
    if not oracle.has_lexical_component(query):
        return 0.0
    tokens = set(query.query_tokens)
    if ':' in label:
        field_name, token = label.split(':', 1)
        if token in tokens:
            if field_name == 'title':
                return query.title_weight
            if field_name == 'body':
                return query.body_weight
            return 1.0
    if components.bm25_upper > 0.0:
        return 0.25
    return 0.0


def frontier_certification_upper(
    frontier: list[
        tuple[tuple[float, ...], int, int, int, Any, BoundComponents]
    ],
    mode: str,
) -> float:
    if not frontier:
        return -float('inf')
    if mode == 'fused_upper':
        return frontier[0][5].fused_upper
    return max(item[5].fused_upper for item in frontier)


def query_hivf_hybrid(
    trees: list[HybridTree],
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    scheduler_mode: str,
    lexical_upper_options: LexicalUpperOptions,
    vector_upper_mode: str,
) -> HybridHivfResult:
    started = time.perf_counter()
    query_vector = hivf.np.asarray(query.query_vector, dtype=hivf.np.float32)
    pivot_distances_by_tree: list[hivf.np.ndarray | None] = []
    for tree in trees:
        pivot_query_distances = None
        if tree.pivot_vectors is not None and tree.pivot_vectors.shape[0] > 0:
            pivot_deltas = tree.pivot_vectors - query_vector
            pivot_query_distances = hivf.np.sqrt(
                hivf.np.einsum('ij,ij->i', pivot_deltas, pivot_deltas),
            )
        pivot_distances_by_tree.append(pivot_query_distances)

    frontier: list[
        tuple[
            tuple[float, ...],
            int,
            int,
            int,
            Any,
            BoundComponents,
        ]
    ] = []
    frontier_counter = 0
    for tree_index, tree in enumerate(trees):
        root = tree.index.root
        root_components = node_bound_components(
            root,
            tree.metadata[int(root.node_id)],
            query,
            query_vector,
            tree.index.vectors,
            pivot_distances_by_tree[tree_index],
            lexical_upper_options,
            vector_upper_mode,
        )
        query_affinity = tree_query_affinity(
            tree.label,
            query,
            root_components,
        )
        heapq.heappush(
            frontier,
            (
                scheduler_priority(
                    root_components,
                    scheduler_mode,
                    query_affinity,
                ),
                frontier_counter,
                tree_index,
                int(root.node_id),
                root,
                root_components,
            ),
        )
        frontier_counter += 1
    heap: list[tuple[tuple[float, int], oracle.Hit]] = []
    nodes_popped = 0
    leaves_opened = 0
    scored_documents = 0
    filtered_documents = 0
    duplicate_documents = 0
    nodes_popped_by_tree = [0 for _ in trees]
    leaves_opened_by_tree = [0 for _ in trees]
    scored_documents_by_tree = [0 for _ in trees]
    duplicate_documents_by_tree = [0 for _ in trees]
    seen_doc_ids: set[int] = set()
    frontier_upper_bound: float | None = None
    topk_threshold: float | None = None
    stop_reason = 'all_nodes_scored'
    lexical_enabled = oracle.has_lexical_component(query)
    vector_enabled = oracle.has_vector_component(query)

    while frontier:
        threshold = oracle.heap_topk_threshold(heap, query.k)
        max_frontier_upper = frontier_certification_upper(
            frontier,
            scheduler_mode,
        )
        if len(heap) >= query.k and max_frontier_upper < threshold:
            frontier_upper_bound = max_frontier_upper
            topk_threshold = threshold
            stop_reason = 'hivf_hybrid_bound_certified'
            break

        _, _, tree_index, _, node, _ = heapq.heappop(frontier)
        tree = trees[tree_index]
        nodes_popped += 1
        nodes_popped_by_tree[tree_index] += 1
        if node.children:
            for child in node.children:
                child_components = node_bound_components(
                    child,
                    tree.metadata[int(child.node_id)],
                    query,
                    query_vector,
                    tree.index.vectors,
                    pivot_distances_by_tree[tree_index],
                    lexical_upper_options,
                    vector_upper_mode,
                )
                query_affinity = tree_query_affinity(
                    tree.label,
                    query,
                    child_components,
                )
                heapq.heappush(
                    frontier,
                    (
                        scheduler_priority(
                            child_components,
                            scheduler_mode,
                            query_affinity,
                        ),
                        frontier_counter,
                        tree_index,
                        int(child.node_id),
                        child,
                        child_components,
                    ),
                )
                frontier_counter += 1
            continue

        leaves_opened += 1
        leaves_opened_by_tree[tree_index] += 1
        for local_index in node.doc_indices:
            doc = tree.index.docs[int(local_index)]
            if not oracle.passes_filter(doc, query):
                continue
            filtered_documents += 1
            if doc.doc_id in seen_doc_ids:
                duplicate_documents += 1
                duplicate_documents_by_tree[tree_index] += 1
                continue
            seen_doc_ids.add(doc.doc_id)
            scored_documents += 1
            scored_documents_by_tree[tree_index] += 1
            bm25_score, vector_score, title_score, body_score = (
                oracle.raw_components_for_doc(
                    doc,
                    query,
                    stats,
                    'l2',
                    lexical_enabled=lexical_enabled,
                    vector_enabled=vector_enabled,
                )
            )
            hit = oracle.make_fixed_hit_from_raw_components(
                doc,
                query,
                bm25_score,
                vector_score,
                title_score,
                body_score,
                'l2',
                oracle.DEFAULT_BM25_FIXED_PIVOT,
            )
            heap_key = (hit.score, -doc.doc_id)
            if len(heap) < query.k:
                heapq.heappush(heap, (heap_key, hit))
            elif heap_key > heap[0][0]:
                heapq.heapreplace(heap, (heap_key, hit))

    else:
        threshold = oracle.heap_topk_threshold(heap, query.k)
        topk_threshold = threshold if threshold > -float('inf') else None

    hits = sorted(
        (item[1] for item in heap),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    tree_explain = [
        {
            'label': tree.label,
            'docs': len(tree.index.docs),
            'nodes_popped': nodes_popped_by_tree[index],
            'leaves_opened': leaves_opened_by_tree[index],
            'scored_documents': scored_documents_by_tree[index],
            'duplicate_documents': duplicate_documents_by_tree[index],
        }
        for index, tree in enumerate(trees)
        if (
            nodes_popped_by_tree[index] > 0 or
            leaves_opened_by_tree[index] > 0 or
            scored_documents_by_tree[index] > 0
        )
    ]
    tree_explain.sort(
        key=lambda item: (
            -int(item['scored_documents']),
            -int(item['leaves_opened']),
            str(item['label']),
        )
    )
    return HybridHivfResult(
        query_name=query.name,
        k=query.k,
        hits=hits,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        nodes_total=sum(tree.index.root.subtree_node_count for tree in trees),
        nodes_popped=nodes_popped,
        leaves_total=sum(tree.index.root.leaf_count for tree in trees),
        leaves_opened=leaves_opened,
        scored_documents=scored_documents,
        filtered_documents=filtered_documents,
        duplicate_documents=duplicate_documents,
        frontier_upper_bound=frontier_upper_bound,
        topk_threshold=topk_threshold,
        certified=True,
        stop_reason=stop_reason,
        tree_explain=tree_explain[:12],
    )


def result_candidate(
    result: HybridHivfResult,
) -> oracle.CandidateWindowResult:
    returned_ids = [hit.doc_id for hit in result.hits]
    return oracle.CandidateWindowResult(
        query_name=result.query_name,
        candidate_k=result.scored_documents,
        k=result.k,
        hits=result.hits,
        candidate_ids=returned_ids,
        bm25_candidate_ids=[],
        vector_candidate_ids=[],
        elapsed_ms=result.elapsed_ms,
        candidate_count=result.scored_documents,
    )


def aggregate_results(
    results: list[HybridHivfResult],
    metrics: list[dict[str, Any]],
    latencies: list[float],
    docs_total: int,
) -> dict[str, Any]:
    failures = sum(
        1 for metric in metrics if metric['oracle_miss_count'] > 0
    )
    scored = statistics.fmean(r.scored_documents for r in results)
    return {
        'query_ms': oracle.summarize_latencies(latencies),
        'executor': {
            'mean_nodes_total': statistics.fmean(r.nodes_total for r in results),
            'mean_nodes_popped': statistics.fmean(r.nodes_popped for r in results),
            'mean_leaves_total': statistics.fmean(r.leaves_total for r in results),
            'mean_leaves_opened': statistics.fmean(r.leaves_opened for r in results),
            'mean_scored_documents': scored,
            'mean_scored_doc_ratio': scored / max(docs_total, 1),
            'mean_filtered_documents': statistics.fmean(
                r.filtered_documents for r in results
            ),
            'mean_duplicate_documents': statistics.fmean(
                r.duplicate_documents for r in results
            ),
            'bound_certified_count': sum(
                1 for r in results
                if r.stop_reason == 'hivf_hybrid_bound_certified'
            ),
            'all_nodes_scored_count': sum(
                1 for r in results
                if r.stop_reason == 'all_nodes_scored'
            ),
        },
        'quality': oracle.aggregate_quality(metrics),
        'certification': {
            'certified_count': sum(1 for r in results if r.certified),
            'certification_failure_count': failures,
            'certification_rate': (
                sum(1 for r in results if r.certified) /
                max(len(results), 1)
            ),
        },
    }


def percentile(values: list[int], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(math.ceil(quantile * len(ordered))) - 1
    index = max(0, min(index, len(ordered) - 1))
    return float(ordered[index])


def percentile_float(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(math.ceil(quantile * len(ordered))) - 1
    index = max(0, min(index, len(ordered) - 1))
    return float(ordered[index])


def topn_residual_field_upper(
    term_upper: dict[str, float],
    tokens: tuple[str, ...],
    top_n: int,
) -> float:
    if not term_upper:
        return 0.0
    ordered = sorted(
        term_upper.items(),
        key=lambda item: (-item[1], item[0]),
    )
    kept = dict(ordered[:top_n])
    residual = max((value for _, value in ordered[top_n:]), default=0.0)
    return sum(kept.get(token, residual) for token in tokens)


def topn_residual_compression_summary(
    trees: list[HybridTree],
    queries: list[oracle.QuerySpec],
    top_ns: tuple[int, ...] = (4, 8, 16, 32, 64),
) -> list[dict[str, Any]]:
    metadata_items = [
        metadata
        for tree in trees
        for metadata in tree.metadata.values()
    ]
    summaries: list[dict[str, Any]] = []
    node_count = len(metadata_items)

    for top_n in top_ns:
        additive_slack: list[float] = []
        ratios: list[float] = []
        false_positive_bounds = 0
        kept_entries = 0

        for metadata in metadata_items:
            kept_entries += min(top_n, len(metadata.title_term_upper))
            kept_entries += min(top_n, len(metadata.body_term_upper))
            for query in queries:
                exact = metadata_bm25_upper(metadata, query)
                compressed = (
                    query.title_weight * topn_residual_field_upper(
                        metadata.title_term_upper,
                        query.query_tokens,
                        top_n,
                    ) +
                    query.body_weight * topn_residual_field_upper(
                        metadata.body_term_upper,
                        query.query_tokens,
                        top_n,
                    )
                )
                slack = max(0.0, compressed - exact)
                additive_slack.append(slack)
                if exact > 0.0:
                    ratios.append(compressed / exact)
                elif compressed > 0.0:
                    false_positive_bounds += 1

        compact_bytes = kept_entries * 8 + (node_count + 1) * 8
        compact_bytes += node_count * 8
        summaries.append({
            'top_n_per_field': top_n,
            'kept_entries': kept_entries,
            'compact_u32_f32_bytes_excluding_vocab': compact_bytes,
            'mean_additive_slack': (
                statistics.fmean(additive_slack) if additive_slack else 0.0
            ),
            'p95_additive_slack': percentile_float(additive_slack, 0.95),
            'max_additive_slack': max(additive_slack, default=0.0),
            'mean_ratio_when_exact_positive': (
                statistics.fmean(ratios) if ratios else 0.0
            ),
            'p95_ratio_when_exact_positive': percentile_float(ratios, 0.95),
            'false_positive_bound_count': false_positive_bounds,
            'bound_cases': node_count * len(queries),
            'encoding_model': (
                'top-N (term_id u32, upper f32) entries per field plus one '
                'residual f32 per field and node'
            ),
        })

    return summaries


def field_family_upper(
    term_upper: dict[str, float],
    tokens: tuple[str, ...],
    family_buckets: int,
    exact_terms: set[str] | None = None,
) -> float:
    if not term_upper:
        return 0.0
    exact_terms = exact_terms or set()
    bucket_upper: dict[str, float] = {}
    for term, value in term_upper.items():
        if term in exact_terms:
            continue
        family = stable_family_label(term, family_buckets)
        bucket_upper[family] = max(bucket_upper.get(family, 0.0), value)

    total = 0.0
    for token in tokens:
        if token in exact_terms:
            total += term_upper.get(token, 0.0)
        else:
            total += bucket_upper.get(
                stable_family_label(token, family_buckets),
                0.0,
            )
    return total


def workload_exact_terms_by_field(
    queries: list[oracle.QuerySpec],
    query_limit: int | None = None,
) -> dict[str, set[str]]:
    exact = {'title': set(), 'body': set()}
    training_queries = queries[:query_limit] if query_limit is not None else queries
    for query in training_queries:
        tokens = set(query.query_tokens)
        if query.title_weight > 0.0:
            exact['title'].update(tokens)
        if query.body_weight > 0.0:
            exact['body'].update(tokens)
    return exact


def make_lexical_upper_options(
    args: argparse.Namespace,
    queries: list[oracle.QuerySpec],
) -> LexicalUpperOptions:
    if args.upper_family_buckets <= 0:
        raise ValueError('--upper-family-buckets must be positive')
    if args.upper_topn <= 0:
        raise ValueError('--upper-topn must be positive')

    if args.lexical_upper_mode == 'workload-exact-family':
        exact_terms_by_field = workload_exact_terms_by_field(queries)
    elif args.lexical_upper_mode == 'half-workload-exact-family':
        exact_terms_by_field = workload_exact_terms_by_field(
            queries,
            max(1, len(queries) // 2),
        )
    else:
        exact_terms_by_field = {'title': set(), 'body': set()}

    return LexicalUpperOptions(
        mode=args.lexical_upper_mode,
        family_buckets=args.upper_family_buckets,
        topn=args.upper_topn,
        exact_terms_by_field=exact_terms_by_field,
    )


def family_upper_model_size(
    metadata_items: list[NodeMetadata],
    family_buckets: int,
    exact_terms_by_field: dict[str, set[str]] | None = None,
) -> tuple[int, int]:
    exact_terms_by_field = exact_terms_by_field or {
        'title': set(),
        'body': set(),
    }
    entries = 0
    node_count = len(metadata_items)

    for metadata in metadata_items:
        for field_name, term_upper in (
            ('title', metadata.title_term_upper),
            ('body', metadata.body_term_upper),
        ):
            exact_terms = exact_terms_by_field.get(field_name, set())
            buckets = {
                stable_family_label(term, family_buckets)
                for term in term_upper
                if term not in exact_terms
            }
            exact_present = set(term_upper) & exact_terms
            entries += len(buckets) + len(exact_present)

    compact_bytes = entries * 8 + (node_count + 1) * 8
    return entries, compact_bytes


def family_upper_compression_summary(
    trees: list[HybridTree],
    queries: list[oracle.QuerySpec],
    family_bucket_counts: tuple[int, ...] = (16, 32, 64, 128, 256),
) -> list[dict[str, Any]]:
    metadata_items = [
        metadata
        for tree in trees
        for metadata in tree.metadata.values()
    ]
    summaries: list[dict[str, Any]] = []

    for mode, exact_terms_by_field in (
        ('family_only', {'title': set(), 'body': set()}),
        ('workload_exact_family', workload_exact_terms_by_field(queries)),
        (
            'half_workload_exact_family',
            workload_exact_terms_by_field(
                queries,
                max(1, len(queries) // 2),
            ),
        ),
    ):
        for family_buckets in family_bucket_counts:
            additive_slack: list[float] = []
            ratios: list[float] = []
            false_positive_bounds = 0
            entries, compact_bytes = family_upper_model_size(
                metadata_items,
                family_buckets,
                exact_terms_by_field,
            )
            for metadata in metadata_items:
                for query in queries:
                    exact = metadata_bm25_upper(metadata, query)
                    compressed = (
                        query.title_weight * field_family_upper(
                            metadata.title_term_upper,
                            query.query_tokens,
                            family_buckets,
                            exact_terms_by_field['title'],
                        ) +
                        query.body_weight * field_family_upper(
                            metadata.body_term_upper,
                            query.query_tokens,
                            family_buckets,
                            exact_terms_by_field['body'],
                        )
                    )
                    slack = max(0.0, compressed - exact)
                    additive_slack.append(slack)
                    if exact > 0.0:
                        ratios.append(compressed / exact)
                    elif compressed > 0.0:
                        false_positive_bounds += 1

            summaries.append({
                'mode': mode,
                'family_buckets_per_field': family_buckets,
                'entries': entries,
                'compact_u32_f32_bytes_excluding_vocab': compact_bytes,
                'mean_additive_slack': (
                    statistics.fmean(additive_slack)
                    if additive_slack else 0.0
                ),
                'p95_additive_slack': percentile_float(additive_slack, 0.95),
                'max_additive_slack': max(additive_slack, default=0.0),
                'mean_ratio_when_exact_positive': (
                    statistics.fmean(ratios) if ratios else 0.0
                ),
                'p95_ratio_when_exact_positive': percentile_float(ratios, 0.95),
                'false_positive_bound_count': false_positive_bounds,
                'bound_cases': len(metadata_items) * len(queries),
                'workload_exact_title_terms': len(
                    exact_terms_by_field.get('title', set())
                ),
                'workload_exact_body_terms': len(
                    exact_terms_by_field.get('body', set())
                ),
                'encoding_model': (
                    'per-field family bucket upper entries; '
                    'workload_exact_family stores exact workload query terms '
                    'and hashes the remaining terms into safe family buckets'
                ),
            })

    return summaries


def varint_u32_bytes(value: int) -> int:
    if value < 0:
        raise ValueError('varint value must be non-negative')
    size = 1
    while value >= 128:
        value >>= 7
        size += 1
    return size


def build_term_centric_upper_index(
    trees: list[HybridTree],
) -> TermCentricUpperIndex:
    title_mutable: dict[str, list[tuple[int, int, float]]] = {}
    body_mutable: dict[str, list[tuple[int, int, float]]] = {}
    node_ord = 0
    for tree in trees:
        for node_id in sorted(tree.metadata):
            metadata = tree.metadata[node_id]
            metadata_id = id(metadata)
            for term, upper in metadata.title_term_upper.items():
                title_mutable.setdefault(term, []).append(
                    (node_ord, metadata_id, upper)
                )
            for term, upper in metadata.body_term_upper.items():
                body_mutable.setdefault(term, []).append(
                    (node_ord, metadata_id, upper)
                )
            node_ord += 1

    title_postings = {
        term: tuple(sorted(postings))
        for term, postings in title_mutable.items()
    }
    body_postings = {
        term: tuple(sorted(postings))
        for term, postings in body_mutable.items()
    }
    return TermCentricUpperIndex(
        title_postings=title_postings,
        body_postings=body_postings,
        node_count=node_ord,
    )


def query_term_centric_upper(
    index: TermCentricUpperIndex,
    query: oracle.QuerySpec,
) -> dict[int, float]:
    upper_by_metadata_id: dict[int, float] = {}
    token_counts: dict[str, int] = {}
    for token in query.query_tokens:
        token_counts[token] = token_counts.get(token, 0) + 1
    if query.title_weight > 0.0:
        for token, token_count in token_counts.items():
            for _, metadata_id, upper in index.title_postings.get(token, ()):
                weighted = query.title_weight * token_count * upper
                upper_by_metadata_id[metadata_id] = (
                    upper_by_metadata_id.get(metadata_id, 0.0) + weighted
                )
    if query.body_weight > 0.0:
        for token, token_count in token_counts.items():
            for _, metadata_id, upper in index.body_postings.get(token, ()):
                weighted = query.body_weight * token_count * upper
                upper_by_metadata_id[metadata_id] = (
                    upper_by_metadata_id.get(metadata_id, 0.0) + weighted
                )
    return upper_by_metadata_id


def postings_delta_varint_bytes(
    postings: tuple[tuple[int, int, float], ...],
) -> int:
    previous = 0
    total = 0
    for offset, (node_ord, _, _) in enumerate(postings):
        delta = node_ord if offset == 0 else node_ord - previous
        total += varint_u32_bytes(delta) + 4
        previous = node_ord
    return total


def term_posting_encoding_summary(
    index: TermCentricUpperIndex,
    queries: list[oracle.QuerySpec],
) -> dict[str, Any]:
    posting_lists = (
        list(index.title_postings.values()) +
        list(index.body_postings.values())
    )
    total_postings = sum(len(postings) for postings in posting_lists)
    unique_field_terms = len(posting_lists)
    fixed_bytes = total_postings * 8 + (unique_field_terms + 1) * 8
    delta_varint_bytes = sum(
        postings_delta_varint_bytes(postings)
        for postings in posting_lists
    ) + (unique_field_terms + 1) * 8

    accessed_entries: list[int] = []
    accessed_field_terms: list[int] = []
    accessed_delta_varint_bytes: list[int] = []
    for query in queries:
        tokens = tuple(dict.fromkeys(query.query_tokens))
        lists: list[tuple[tuple[int, int, float], ...]] = []
        field_terms = 0
        if query.title_weight > 0.0:
            field_terms += len(tokens)
            lists.extend(
                index.title_postings.get(token, ())
                for token in tokens
            )
        if query.body_weight > 0.0:
            field_terms += len(tokens)
            lists.extend(
                index.body_postings.get(token, ())
                for token in tokens
            )
        accessed_field_terms.append(field_terms)
        accessed_entries.append(sum(len(postings) for postings in lists))
        accessed_delta_varint_bytes.append(
            sum(postings_delta_varint_bytes(postings) for postings in lists)
        )

    mean_accessed = (
        statistics.fmean(accessed_entries) if accessed_entries else 0.0
    )
    mean_accessed_varint = (
        statistics.fmean(accessed_delta_varint_bytes)
        if accessed_delta_varint_bytes else 0.0
    )
    return {
        'encoding_model': (
            'field+term -> sorted postings over node ordinals; exact upper '
            'queries merge only the postings for query terms'
        ),
        'exact_upper_semantics': True,
        'node_count': index.node_count,
        'unique_field_terms': unique_field_terms,
        'total_postings': total_postings,
        'fixed_u32_f32_total_bytes_excluding_vocab': fixed_bytes,
        'delta_varint_node_f32_total_bytes_excluding_vocab': (
            delta_varint_bytes
        ),
        'delta_varint_total_saving_ratio': (
            1.0 - delta_varint_bytes / fixed_bytes
            if fixed_bytes else 0.0
        ),
        'mean_query_field_terms': (
            statistics.fmean(accessed_field_terms)
            if accessed_field_terms else 0.0
        ),
        'mean_query_postings_accessed': mean_accessed,
        'p95_query_postings_accessed': percentile(
            accessed_entries,
            0.95,
        ),
        'max_query_postings_accessed': max(accessed_entries, default=0),
        'mean_query_fixed_access_bytes_excluding_vocab': mean_accessed * 8,
        'p95_query_fixed_access_bytes_excluding_vocab': (
            percentile(accessed_entries, 0.95) * 8
        ),
        'mean_query_delta_varint_access_bytes_excluding_vocab': (
            mean_accessed_varint
        ),
        'p95_query_delta_varint_access_bytes_excluding_vocab': percentile(
            accessed_delta_varint_bytes,
            0.95,
        ),
    }


def term_centric_posting_summary(
    trees: list[HybridTree],
    queries: list[oracle.QuerySpec],
) -> dict[str, Any]:
    return term_posting_encoding_summary(
        build_term_centric_upper_index(trees),
        queries,
    )


def lexical_upper_metadata_summary(
    trees: list[HybridTree],
    queries: list[oracle.QuerySpec],
) -> dict[str, Any]:
    title_terms: set[str] = set()
    body_terms: set[str] = set()
    entries_per_node: list[int] = []
    title_entries = 0
    body_entries = 0

    for tree in trees:
        for metadata in tree.metadata.values():
            title_count = len(metadata.title_term_upper)
            body_count = len(metadata.body_term_upper)

            title_entries += title_count
            body_entries += body_count
            entries_per_node.append(title_count + body_count)
            title_terms.update(metadata.title_term_upper)
            body_terms.update(metadata.body_term_upper)

    node_count = len(entries_per_node)
    total_entries = title_entries + body_entries
    compact_bytes = total_entries * 8 + (node_count + 1) * 8
    return {
        'nodes_total': node_count,
        'title_entries': title_entries,
        'body_entries': body_entries,
        'total_entries': total_entries,
        'unique_title_terms': len(title_terms),
        'unique_body_terms': len(body_terms),
        'mean_entries_per_node': (
            statistics.fmean(entries_per_node) if entries_per_node else 0.0
        ),
        'p95_entries_per_node': percentile(entries_per_node, 0.95),
        'max_entries_per_node': max(entries_per_node, default=0),
        'compact_u32_f32_bytes_excluding_vocab': compact_bytes,
        'compact_bytes_per_node': (
            compact_bytes / node_count if node_count else 0.0
        ),
        'encoding_model': (
            'per-node offset table plus compact (term_id u32, upper f32) '
            'entries; vocabulary dictionary is assumed to be shared with '
            'the BM25 term dictionary'
        ),
        'topn_residual_models': topn_residual_compression_summary(
            trees,
            queries,
        ),
        'term_family_models': family_upper_compression_summary(
            trees,
            queries,
        ),
        'term_centric_postings': term_centric_posting_summary(
            trees,
            queries,
        ),
    }


def vector_upper_metadata_summary(
    trees: list[HybridTree],
    args: argparse.Namespace,
) -> dict[str, Any]:
    node_count = 0
    total_balls = 0
    total_centers = 0
    center_bytes = 0
    radius_bytes = 0
    box_bytes = 0
    subvector_bytes = 0
    codebook_bytes = 0
    mode = args.vector_upper_mode

    for tree in trees:
        dimensions = int(tree.index.vectors.shape[1])
        if (
            mode == 'quantized-multi-balls' and
            args.vector_upper_quantization_scope == 'tree'
        ):
            codebook_bytes += dimensions * 8
        for metadata in tree.metadata.values():
            node_count += 1
            if (
                metadata.vector_min_values is not None and
                metadata.vector_max_values is not None
            ):
                box_bytes += dimensions * 2 * 4
            if metadata.subvector_radii is not None:
                subvector_bytes += int(metadata.subvector_radii.shape[0]) * 4
            if (
                metadata.vector_ball_centroids is not None and
                metadata.vector_ball_radii is not None
            ):
                balls = int(metadata.vector_ball_centroids.shape[0])
                total_balls += balls
                total_centers += balls * dimensions
                if mode == 'quantized-multi-balls':
                    center_bytes += (
                        balls *
                        dimensions *
                        (args.vector_upper_quantization_bits // 8)
                    )
                else:
                    center_bytes += balls * dimensions * 4
                radius_bytes += balls * 4

    total_bytes = (
        center_bytes +
        radius_bytes +
        box_bytes +
        subvector_bytes +
        codebook_bytes
    )
    if (
        mode == 'quantized-multi-balls' and
        args.vector_upper_quantization_scope == 'global' and
        trees
    ):
        dimensions = int(trees[0].index.vectors.shape[1])
        codebook_bytes = dimensions * 8
        total_bytes = (
            center_bytes +
            radius_bytes +
            box_bytes +
            subvector_bytes +
            codebook_bytes
        )
    return {
        'mode': mode,
        'nodes_total': node_count,
        'total_balls': total_balls,
        'mean_balls_per_node': (
            total_balls / node_count if node_count else 0.0
        ),
        'total_center_values': total_centers,
        'center_bytes': center_bytes,
        'radius_bytes': radius_bytes,
        'box_bytes': box_bytes,
        'subvector_bytes': subvector_bytes,
        'codebook_bytes': codebook_bytes,
        'estimated_total_bytes': total_bytes,
        'estimated_bytes_per_node': (
            total_bytes / node_count if node_count else 0.0
        ),
        'quantization_bits': (
            args.vector_upper_quantization_bits
            if mode == 'quantized-multi-balls' else None
        ),
        'quantization_scope': (
            args.vector_upper_quantization_scope
            if mode == 'quantized-multi-balls' else None
        ),
        'encoding_model': (
            'diagnostic estimate only; quantized-multi-balls stores one '
            'generation-local min/step codebook per tree, scalar-quantized '
            'ball centers, and f32 inflated radii'
        ),
    }


def run_config(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    exact_results: dict[str, oracle.QueryResult],
    config: hivf.HivfConfig,
    args: argparse.Namespace,
) -> dict[str, Any]:
    print(
        f'building hybrid hIVF config={hivf.config_label(config)} '
        f'mode={args.hivf_bound_mode} layout={args.layout_mode} '
        f'scheduler={args.source_scheduler_mode}',
        flush=True,
    )
    static_trees: list[HybridTree] | None = None
    static_build_and_metadata_ms = 0.0
    static_layout_metadata: dict[str, Any] = {}
    lexical_metadata_summary: dict[str, Any] = {}
    lexical_upper_options = make_lexical_upper_options(args, queries)
    if args.layout_mode != 'query_field_term_hivf':
        (
            static_trees,
            static_build_and_metadata_ms,
            static_layout_metadata,
        ) = build_hybrid_trees(
            docs,
            stats,
            config,
            args,
            workload_queries=queries,
        )
        lexical_metadata_summary = lexical_upper_metadata_summary(
            static_trees,
            queries,
        )
    static_term_centric_index = (
        build_term_centric_upper_index(static_trees)
        if (
            static_trees is not None and
            lexical_upper_options.mode == 'term-centric-exact'
        )
        else None
    )
    results: list[HybridHivfResult] = []
    metrics: list[dict[str, Any]] = []
    latencies: list[float] = []
    query_layout_build_ms: list[float] = []
    query_tree_counts: list[int] = []
    query_nodes_total: list[int] = []
    query_leaves_total: list[int] = []
    tree_doc_counts: list[dict[str, int | str]] = []
    query_layout_metadata: list[dict[str, Any]] = []
    query_payload: dict[str, Any] = {}
    for query in queries:
        if static_trees is None:
            trees, layout_ms, layout_metadata = build_hybrid_trees(
                docs,
                stats,
                config,
                args,
                query=query,
                workload_queries=queries,
            )
        else:
            trees = static_trees
            layout_ms = 0.0
            layout_metadata = static_layout_metadata
        if not lexical_metadata_summary:
            lexical_metadata_summary = lexical_upper_metadata_summary(
                trees,
                queries,
            )
        query_layout_metadata.append(layout_metadata)
        query_layout_build_ms.append(layout_ms)
        query_tree_counts.append(len(trees))
        query_nodes_total.append(
            sum(tree.index.root.subtree_node_count for tree in trees)
        )
        query_leaves_total.append(
            sum(tree.index.root.leaf_count for tree in trees)
        )
        if not tree_doc_counts:
            tree_doc_counts = [
                {
                    'label': tree.label,
                    'docs': len(tree.index.docs),
                }
                for tree in trees[:16]
            ]
        query_lexical_upper_options = lexical_upper_options
        if lexical_upper_options.mode == 'term-centric-exact':
            current_index = static_term_centric_index
            if current_index is None:
                current_index = build_term_centric_upper_index(trees)
            query_lexical_upper_options = replace(
                lexical_upper_options,
                term_centric_query_upper=query_term_centric_upper(
                    current_index,
                    query,
                ),
            )
        result = query_hivf_hybrid(
            trees,
            query,
            stats,
            args.source_scheduler_mode,
            query_lexical_upper_options,
            args.vector_upper_mode,
        )
        candidate = result_candidate(result)
        metric = oracle.quality_metrics(exact_results[query.name], candidate)
        results.append(result)
        metrics.append(metric)
        latencies.append(result.elapsed_ms)
        for _ in range(max(args.repeats - 1, 0)):
            latencies.append(
                query_hivf_hybrid(
                    trees,
                    query,
                    stats,
                    args.source_scheduler_mode,
                    query_lexical_upper_options,
                    args.vector_upper_mode,
                ).elapsed_ms
            )
        query_payload[query.name] = {
            'elapsed_ms': result.elapsed_ms,
            'nodes_popped': result.nodes_popped,
            'leaves_opened': result.leaves_opened,
            'scored_documents': result.scored_documents,
            'duplicate_documents': result.duplicate_documents,
            'frontier_upper_bound': result.frontier_upper_bound,
            'topk_threshold': result.topk_threshold,
            'stop_reason': result.stop_reason,
            'tree_explain': result.tree_explain,
            'quality': metric,
        }
    summary = aggregate_results(results, metrics, latencies, len(docs))
    summary.update({
        'config': {
            'label': hivf.config_label(config),
            'branch_factor': config.branch_factor,
            'max_depth': config.max_depth,
            'leaf_size': config.leaf_size,
            'iterations': args.iterations,
            'hivf_bound_mode': args.hivf_bound_mode,
            'layout_mode': args.layout_mode,
            'term_shards': args.term_shards,
            'term_family_buckets': args.term_family_buckets,
            'field_term_overlap': args.field_term_overlap,
            'query_label_boost': args.query_label_boost,
            'label_value_weight': args.label_value_weight,
            'label_query_weight': args.label_query_weight,
            'label_tightness_weight': args.label_tightness_weight,
            'source_scheduler_mode': args.source_scheduler_mode,
            'lexical_upper_mode': args.lexical_upper_mode,
            'vector_upper_mode': args.vector_upper_mode,
            'vector_upper_subvectors': args.vector_upper_subvectors,
            'vector_upper_balls': args.vector_upper_balls,
            'vector_upper_quantization_bits': (
                args.vector_upper_quantization_bits
            ),
            'vector_upper_quantization_scope': (
                args.vector_upper_quantization_scope
            ),
            'upper_family_buckets': args.upper_family_buckets,
            'upper_topn': args.upper_topn,
            'pivot_count': (
                max(
                    (
                        int(tree.pivot_vectors.shape[0])
                        for tree in trees
                        if tree.pivot_vectors is not None
                    ),
                    default=0,
                )
            ),
        },
        'metadata': {
            'static_build_and_metadata_ms': static_build_and_metadata_ms,
            'mean_query_layout_build_ms': statistics.fmean(
                query_layout_build_ms
            ),
            'max_query_layout_build_ms': max(query_layout_build_ms),
            'mean_tree_count': statistics.fmean(query_tree_counts),
            'max_tree_count': max(query_tree_counts),
            'tree_doc_counts': tree_doc_counts,
            'layout_metadata': query_layout_metadata[0],
            'mean_nodes_total': statistics.fmean(query_nodes_total),
            'mean_leaves_total': statistics.fmean(query_leaves_total),
            'hivf_build_ms': (
                sum(tree.index.build_ms for tree in static_trees)
                if static_trees is not None else 0.0
            ),
            'normalization': 'fixed_monotonic',
            'bm25_bound_source': args.lexical_upper_mode,
            'vector_bound_source': args.hivf_bound_mode,
            'lexical_upper_metadata': lexical_metadata_summary,
            'vector_upper_metadata': vector_upper_metadata_summary(
                trees,
                args,
            ),
        },
        'queries': query_payload,
    })
    return summary


def main() -> int:
    args = parse_args()
    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        args.fixture_docs,
        args.fixture_queries,
        args.docs,
        args.query_limit,
        args.k,
    )
    docs, queries, dataset_name, vector_metric = oracle.validate_dataset(
        docs,
        queries,
        dataset_name,
        args.vector_metric,
    )
    stats = oracle.build_bm25_stats(docs)
    exact_results = {
        query.name: oracle.fixed_oracle(docs, query, stats, vector_metric)
        for query in queries
    }
    started = time.perf_counter()
    configs = [
        run_config(docs, queries, stats, exact_results, config, args)
        for config in args.configs
    ]
    payload: dict[str, Any] = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'elapsed_ms': (time.perf_counter() - started) * 1000.0,
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'git_branch': git_text(['branch', '--show-current']),
        'dataset': oracle.dataset_payload(
            docs,
            queries,
            dataset_name,
            vector_metric,
        ),
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'system': platform.system(),
            'release': platform.release(),
            'python': platform.python_version(),
        },
        'configs': configs,
    }
    write_json(args.output, payload)
    print(json.dumps({
        'output': str(args.output),
        'configs': [
            {
                'label': item['config']['label'],
                'mode': item['config']['hivf_bound_mode'],
                'layout': item['config']['layout_mode'],
                'scheduler': item['config']['source_scheduler_mode'],
                'query_ms': item['query_ms'],
                'executor': item['executor'],
                'quality': item['quality'],
                'certification': item['certification'],
            }
            for item in configs
        ],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
