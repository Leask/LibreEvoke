#!/usr/bin/env python3

from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_pq_gate as pq
import bm25v_segment_format as segment_format
import numpy as np


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


class SingleLeafHivfNode:
    def __init__(self, vectors: np.ndarray) -> None:
        self.node_id = 0
        self.depth = 0
        self.children: tuple[SingleLeafHivfNode, ...] = ()
        self.doc_indices = np.arange(vectors.shape[0], dtype=np.int64)
        self.centroid = vectors.mean(axis=0).astype(np.float32)
        deltas = vectors - self.centroid
        distances = np.sqrt(np.einsum('ij,ij->i', deltas, deltas))
        self.radius = float(np.max(distances)) if distances.size else 0.0
        self.subtree_node_count = 1
        self.leaf_count = 1


class SingleLeafHivfIndex:
    def __init__(self, docs: list[oracle.Document]) -> None:
        self.vectors = np.asarray([doc.vector for doc in docs], dtype=np.float32)
        self.root = SingleLeafHivfNode(self.vectors)


def field_term_row_postings(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
) -> dict[str, list[tuple[int, float]]]:
    field_term_postings: dict[str, list[tuple[int, float]]] = {}
    for row, doc in enumerate(docs):
        for field_name, tokens in (
            ('title', doc.title_tokens),
            ('body', doc.body_tokens),
        ):
            field_stats = stats.fields[field_name]
            for token, term_freq in pq.term_freqs(tokens).items():
                contribution = oracle.bm25_term_contribution(
                    term_freq,
                    len(tokens),
                    token,
                    field_stats,
                    stats.num_docs,
                )
                if contribution > 0.0:
                    field_term_postings.setdefault(
                        f'{field_name}:{token}',
                        [],
                    ).append((row, float(contribution)))
    return field_term_postings


def pack_lexical_row_scores(
    docs: list[oracle.Document],
    stats: oracle.Bm25Stats,
) -> bytes:
    return segment_format.pack_lexical_row_metadata(
        field_term_row_postings(docs, stats),
        len(docs),
    )


def decoded_bm25_ranked_candidates(
    index: pq.PqIndex,
    postings_by_label: dict[str, tuple[tuple[int, float], ...]],
    query: oracle.QuerySpec,
) -> tuple[tuple[float, int], ...]:
    if not oracle.has_lexical_component(query):
        return ()
    query_counts = pq.term_freqs(query.query_tokens)
    scores: dict[int, float] = {}
    for field_name, field_weight in (
        ('title', query.title_weight),
        ('body', query.body_weight),
    ):
        if field_weight <= 0.0:
            continue
        for token, query_freq in query_counts.items():
            label = f'{field_name}:{token}'
            for row, contribution in postings_by_label.get(label, ()):
                scores[row] = (
                    scores.get(row, 0.0) +
                    field_weight * query_freq * contribution
                )
    ranked = sorted(
        (
            (score, -index.docs[row].doc_id, row)
            for row, score in scores.items()
            if score > 0.0
        ),
        reverse=True,
    )
    return tuple((score, row) for score, _, row in ranked)


def write_segment_with_source_metadata(
    index: pq.PqIndex,
    stats: oracle.Bm25Stats,
    path: Path,
) -> segment_format.SegmentHeader:
    docs = index.docs
    generation = oracle.build_quantized_vector_generation(
        docs,
        [],
        levels=256,
        generation_id=42,
    )
    hivf_index = SingleLeafHivfIndex(docs)
    hivf_blob = segment_format.pack_hivf_metadata(
        hivf_index,
        generation.base_index.dimensions,
        len(docs),
        row_map={row: row for row in range(len(docs))},
        leaf_contiguous=True,
    )
    lexical_upper = segment_format.pack_lexical_upper_metadata({
        'title:alpha': [(0, 1.0)],
    })
    field_term_postings = field_term_row_postings(docs, stats)
    lexical_row = segment_format.pack_lexical_row_metadata(
        field_term_postings,
        len(docs),
    )
    lexical_row_block = segment_format.pack_lexical_row_block_metadata(
        field_term_postings,
        len(docs),
        block_rows=8,
    )
    tail_compact = segment_format.pack_tail_compact_metadata(
        field_term_postings,
        len(docs),
    )
    vector_pq = segment_format.pack_vector_pq_metadata(
        [subspace.centroids for subspace in index.subspaces],
        index.codes,
    )
    full_vector = segment_format.pack_full_vector_metadata(
        np.asarray([doc.vector for doc in docs], dtype=np.float32),
    )
    shard_forest = segment_format.pack_shard_forest_metadata(
        [
            {
                'label': '__all__',
                'row_start': 0,
                'row_count': len(docs),
                'hivf_metadata': hivf_blob,
                'node_count': hivf_index.root.subtree_node_count,
                'leaf_count': hivf_index.root.leaf_count,
                'dimensions': generation.base_index.dimensions,
            },
        ],
        len(docs),
        lexical_upper_metadata=lexical_upper,
        lexical_row_metadata=lexical_row,
        lexical_row_block_metadata=lexical_row_block,
        tail_compact_metadata=tail_compact,
        vector_pq_metadata=vector_pq,
        full_vector_metadata=full_vector,
    )
    return segment_format.write_generation_segment(
        generation,
        path,
        record_order=list(range(len(docs))),
        shard_forest_metadata=shard_forest,
    )


def read_section(
    data: bytes,
    header: segment_format.SegmentHeader,
    tag: bytes,
) -> tuple[int, int]:
    section = segment_format.find_shard_forest_section(
        data,
        header.shard_forest_metadata_offset,
        header.shard_forest_metadata_bytes,
        tag,
    )
    if section is None:
        raise AssertionError(f'missing shard forest section: {tag!r}')
    return section


def decoded_pq_index(
    original: pq.PqIndex,
    centroids: tuple[np.ndarray, ...],
    codes: np.ndarray,
) -> pq.PqIndex:
    subspaces = tuple(
        replace(subspace, centroids=centroids[index])
        for index, subspace in enumerate(original.subspaces)
    )
    return replace(
        original,
        subspaces=subspaces,
        codes=codes,
        code_bytes_per_record=int(codes.shape[1] * codes.dtype.itemsize),
    )


def main() -> None:
    docs = oracle.make_fixture(256, oracle.DEFAULT_SEED)
    query = oracle.make_queries(k=10)[0]
    index = pq.build_pq_index(
        docs,
        subvector_count=1,
        centroid_count=32,
        iterations=2,
        seed=oracle.DEFAULT_SEED,
    )
    stats = oracle.build_bm25_stats(index.docs)
    posting_index = pq.build_bm25_posting_index(index)

    with tempfile.TemporaryDirectory() as temp_dir:
        segment_path = Path(temp_dir) / 'source-union.bm25vseg'
        header = write_segment_with_source_metadata(index, stats, segment_path)
        data = segment_path.read_bytes()

    vector_offset, vector_bytes = read_section(
        data,
        header,
        segment_format.VECTOR_PQ_MAGIC,
    )
    _, centroids, codes = segment_format.read_vector_pq_metadata_arrays_from_blob(
        data,
        vector_offset,
        vector_bytes,
        len(index.docs),
    )
    decoded_index = decoded_pq_index(index, centroids, codes)
    original_distances = pq.pq_adc_distances(index, query.query_vector)
    decoded_distances = pq.pq_adc_distances(decoded_index, query.query_vector)
    assert_true(
        np.allclose(original_distances, decoded_distances),
        'decoded BM25VP1 ADC distances must match in-memory PQ index',
    )

    full_vector_offset, full_vector_bytes = read_section(
        data,
        header,
        segment_format.FULL_VECTOR_MAGIC,
    )
    _, full_vectors = (
        segment_format.read_full_vector_metadata_arrays_from_blob(
            data,
            full_vector_offset,
            full_vector_bytes,
            len(index.docs),
        )
    )
    assert_true(
        np.allclose(full_vectors, np.asarray([doc.vector for doc in docs])),
        'decoded BM25VV1 vectors must match original float32 vectors',
    )

    lexical_offset, lexical_bytes = read_section(
        data,
        header,
        segment_format.LEXICAL_ROW_MAGIC,
    )
    postings = segment_format.read_lexical_row_metadata_postings_from_blob(
        data,
        lexical_offset,
        lexical_bytes,
        len(index.docs),
    )
    tail_offset, tail_bytes = read_section(
        data,
        header,
        segment_format.TAIL_COMPACT_MAGIC,
    )
    tail = segment_format.read_tail_compact_metadata_summary_from_blob(
        data,
        tail_offset,
        tail_bytes,
        len(index.docs),
    )
    assert_true(tail['label_count'] > 0, 'tail compact label count')
    assert_true(tail['row_ref_count'] > 0, 'tail compact row ref count')
    original_bm25 = pq.bm25_postings_ranked_candidates(
        index,
        posting_index,
        query,
        stats,
    )
    decoded_bm25 = decoded_bm25_ranked_candidates(index, postings, query)
    assert_true(
        [row for _, row in decoded_bm25[:64]] ==
        [row for _, row in original_bm25[:64]],
        'decoded BM25VR2 candidate order must match in-memory postings',
    )

    original_result = pq.cached_source_union_result_from_orders(
        index,
        query,
        stats,
        'l2',
        np.argsort(original_distances),
        np.asarray([row for _, row in original_bm25], dtype=np.int64),
        4.0,
        4.0,
        time.perf_counter(),
        {},
    )
    decoded_result = pq.cached_source_union_result_from_orders(
        decoded_index,
        query,
        stats,
        'l2',
        np.argsort(decoded_distances),
        np.asarray([row for _, row in decoded_bm25], dtype=np.int64),
        4.0,
        4.0,
        time.perf_counter(),
        {},
    )
    assert_true(
        pq.hit_signature(decoded_result) == pq.hit_signature(original_result),
        'segment-owned source union must match in-memory source union top-k',
    )
    print('bm25v source-union segment oracle tests passed')


if __name__ == '__main__':
    main()
