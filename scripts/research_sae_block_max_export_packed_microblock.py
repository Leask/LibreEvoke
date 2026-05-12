#!/usr/bin/env python3

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import BinaryIO, NamedTuple

from research_sae_block_max_sql_sidecar import build_artifact
from research_sae_common import (
    load_embedding_records,
    load_latent_records,
    write_json,
)


MAGIC = b'SBMXM001'
VERSION = 1
SUPER_BLOCK_VERSION = 2
DOC_VECTOR_VERSION = 3
IMPACT_HEAD_VERSION = 4
MAX_MICRO_BLOCK_SIZE = 8


class PackedDimension(NamedTuple):
    global_dim_id: int
    entry_start: int
    entry_count: int
    posting_start: int
    super_entry_start: int
    super_entry_count: int


class PackedEntry(NamedTuple):
    block_delta: int
    doc_mask: int
    posting_count: int


class PackedSuperEntry(NamedTuple):
    super_block_id: int
    first_block_id: int
    entry_start: int
    entry_count: int
    posting_start: int
    max_impact: float


class PackedDocVectorPair(NamedTuple):
    global_dim_id: int
    impact: float


class PackedImpactHeadPair(NamedTuple):
    doc_ord: int
    impact: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export an exact packed SAE micro-block test payload.',
    )
    parser.add_argument('--run-id', default='default')
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--payload', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--layout', default='sae_overlap_greedy')
    parser.add_argument('--micro-block-size', type=int, default=1)
    parser.add_argument('--doc-super-block-size', type=int, default=0)
    parser.add_argument('--include-doc-vectors', action='store_true')
    parser.add_argument('--impact-head-size', type=int, default=0)
    parser.add_argument('--query-active-dims', type=int, default=0)
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--signature-dims', type=int, default=4)
    parser.add_argument('--simhash-bits', type=int, default=16)
    parser.add_argument('--tree-min-balance', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def write_u32(handle: BinaryIO, value: int) -> None:
    handle.write(struct.pack('<I', value))


def write_f32(handle: BinaryIO, value: float) -> None:
    handle.write(struct.pack('<f', value))


def write_string(handle: BinaryIO, value: str) -> None:
    data = value.encode('utf-8')
    write_u32(handle, len(data))
    handle.write(data)


def query_dimensions_by_id(artifact) -> dict[str, list[tuple[int, float]]]:
    by_id: dict[str, list[tuple[int, float]]] = {}
    for _run_id, query_id, global_dim_id, query_weight in (
        artifact.query_dimensions
    ):
        by_id.setdefault(query_id, []).append((global_dim_id, query_weight))
    return {
        query_id: sorted(rows)
        for query_id, rows in by_id.items()
    }


def expected_doc_ords_by_query(artifact) -> dict[str, list[int]]:
    doc_id_to_ord = {
        document_id: doc_ord
        for _run_id, doc_ord, _doc_index, document_id, _block_id in (
            artifact.doc_table
        )
    }
    return {
        query_id: [
            doc_id_to_ord[document_id]
            for document_id, _score in rows
        ]
        for query_id, rows in artifact.expected_rankings.items()
    }


def pack_dimensions_and_entries(
    *,
    artifact,
    micro_block_size: int,
    doc_super_block_size: int,
) -> tuple[
    list[PackedDimension],
    list[PackedSuperEntry],
    list[PackedEntry],
    list[float],
]:
    entries_by_dim: dict[int, list[tuple[int, list[tuple[int, float]]]]] = {}
    for row in artifact.dimension_block_entries:
        (
            _run_id,
            global_dim_id,
            block_id,
            _max_impact,
            posting_start,
            posting_count,
        ) = row
        postings = artifact.impact_postings[
            posting_start:posting_start + posting_count
        ]
        local_rows: list[tuple[int, float]] = []
        for posting in postings:
            (
                _posting_run_id,
                posting_global_dim_id,
                posting_block_id,
                doc_ord,
                impact,
                _posting_ord,
            ) = posting
            if posting_global_dim_id != global_dim_id:
                raise ValueError('posting dimension does not match entry')
            if posting_block_id != block_id:
                raise ValueError('posting block does not match entry')
            local_doc_ord = doc_ord - (block_id * micro_block_size)
            if local_doc_ord < 0 or local_doc_ord >= micro_block_size:
                raise ValueError('posting falls outside its micro-block')
            local_rows.append((local_doc_ord, impact))
        entries_by_dim.setdefault(global_dim_id, []).append(
            (block_id, sorted(local_rows))
        )

    dimensions: list[PackedDimension] = []
    packed_super_entries: list[PackedSuperEntry] = []
    packed_entries: list[PackedEntry] = []
    packed_impacts: list[float] = []
    use_super_blocks = micro_block_size == 1 and doc_super_block_size > 0
    for dimension in artifact.dimension_dictionary:
        (
            _run_id,
            global_dim_id,
            _source,
            _source_dim_id,
            _dim_key,
            _doc_freq,
            _posting_count,
            _block_entry_count,
        ) = dimension
        rows = sorted(entries_by_dim.get(global_dim_id, []))
        entry_start = len(packed_entries)
        posting_start = len(packed_impacts)
        super_entry_start = len(packed_super_entries)
        previous_block = 0
        current_super_id: int | None = None
        current_super_first_block = 0
        current_super_entry_start = 0
        current_super_posting_start = 0
        current_super_entry_count = 0
        current_super_max_impact = 0.0

        def flush_super_entry() -> None:
            nonlocal current_super_id
            nonlocal current_super_entry_count
            nonlocal current_super_max_impact
            if current_super_id is None or current_super_entry_count == 0:
                return
            packed_super_entries.append(
                PackedSuperEntry(
                    super_block_id=current_super_id,
                    first_block_id=current_super_first_block,
                    entry_start=current_super_entry_start,
                    entry_count=current_super_entry_count,
                    posting_start=current_super_posting_start,
                    max_impact=current_super_max_impact,
                )
            )
            current_super_id = None
            current_super_entry_count = 0
            current_super_max_impact = 0.0

        for entry_index, (block_id, local_rows) in enumerate(rows):
            delta = block_id if entry_index == 0 else block_id - previous_block
            if delta < 0 or delta > 0xffff:
                raise ValueError('micro-block delta does not fit uint16')
            if len(local_rows) > 0xff:
                raise ValueError('micro-block posting count does not fit uint8')
            doc_mask = 0
            entry_posting_start = len(packed_impacts)
            entry_max_impact = 0.0
            for local_doc_ord, impact in local_rows:
                doc_mask |= 1 << local_doc_ord
                packed_impacts.append(impact)
                entry_max_impact = max(entry_max_impact, impact)
            packed_entries.append(
                PackedEntry(
                    block_delta=delta,
                    doc_mask=doc_mask,
                    posting_count=len(local_rows),
                )
            )
            if use_super_blocks:
                super_id = block_id // doc_super_block_size
                if current_super_id is not None and super_id != current_super_id:
                    flush_super_entry()
                if current_super_id is None:
                    current_super_id = super_id
                    current_super_first_block = block_id
                    current_super_entry_start = len(packed_entries) - 1
                    current_super_posting_start = entry_posting_start
                current_super_entry_count += 1
                current_super_max_impact = max(
                    current_super_max_impact,
                    entry_max_impact,
                )
            previous_block = block_id
        flush_super_entry()
        dimensions.append(
            PackedDimension(
                global_dim_id=global_dim_id,
                entry_start=entry_start,
                entry_count=len(rows),
                posting_start=posting_start,
                super_entry_start=super_entry_start,
                super_entry_count=len(packed_super_entries) - super_entry_start,
            )
        )
    return dimensions, packed_super_entries, packed_entries, packed_impacts


def pack_doc_vectors(artifact) -> tuple[list[int], list[PackedDocVectorPair]]:
    doc_count = len(artifact.doc_table)
    rows_by_doc: list[list[PackedDocVectorPair]] = [
        []
        for _ in range(doc_count)
    ]
    for row in artifact.impact_postings:
        (
            _run_id,
            global_dim_id,
            _block_id,
            doc_ord,
            impact,
            _posting_ord,
        ) = row
        rows_by_doc[doc_ord].append(
            PackedDocVectorPair(
                global_dim_id=global_dim_id,
                impact=impact,
            )
        )

    starts: list[int] = []
    pairs: list[PackedDocVectorPair] = []
    for rows in rows_by_doc:
        starts.append(len(pairs))
        pairs.extend(sorted(rows))
    starts.append(len(pairs))
    return starts, pairs


def pack_impact_heads(
    artifact,
    *,
    max_global_dim_id: int,
    head_size: int,
) -> tuple[list[int], list[PackedImpactHeadPair]]:
    rows_by_dim: list[list[PackedImpactHeadPair]] = [
        []
        for _ in range(max_global_dim_id + 1)
    ]
    tie_ord_by_doc_ord = {
        doc_ord: tie_ord
        for tie_ord, (_run_id, doc_ord, _doc_index, document_id, _block_id) in (
            enumerate(sorted(artifact.doc_table, key=lambda row: row[3]))
        )
    }
    for row in artifact.impact_postings:
        (
            _run_id,
            global_dim_id,
            _block_id,
            doc_ord,
            impact,
            _posting_ord,
        ) = row
        rows_by_dim[global_dim_id].append(
            PackedImpactHeadPair(
                doc_ord=doc_ord,
                impact=impact,
            )
        )

    starts: list[int] = []
    pairs: list[PackedImpactHeadPair] = []
    for rows in rows_by_dim:
        starts.append(len(pairs))
        rows.sort(key=lambda row: (-row.impact, tie_ord_by_doc_ord[row.doc_ord]))
        pairs.extend(rows[:head_size])
    starts.append(len(pairs))
    return starts, pairs


def write_packed_payload(
    *,
    payload_path: Path,
    artifact,
    top_k: int,
    micro_block_size: int,
    doc_super_block_size: int,
    include_doc_vectors: bool,
    impact_head_size: int,
) -> dict[str, int]:
    dimensions, super_entries, entries, impacts = pack_dimensions_and_entries(
        artifact=artifact,
        micro_block_size=micro_block_size,
        doc_super_block_size=doc_super_block_size,
    )
    if include_doc_vectors and super_entries:
        raise ValueError('doc vectors and super blocks are not combined yet')
    doc_vector_starts: list[int] = []
    doc_vector_pairs: list[PackedDocVectorPair] = []
    if include_doc_vectors:
        doc_vector_starts, doc_vector_pairs = pack_doc_vectors(artifact)
    super_block_size = doc_super_block_size if super_entries else 0
    super_block_count = (
        (len(artifact.doc_table) + super_block_size - 1) // super_block_size
        if super_block_size > 0
        else 0
    )
    doc_id_to_ord = {
        document_id: doc_ord
        for _run_id, doc_ord, _doc_index, document_id, _block_id in (
            artifact.doc_table
        )
    }
    tie_ord_by_document_id = {
        document_id: tie_ord
        for tie_ord, document_id in enumerate(
            sorted(row[3] for row in artifact.doc_table)
        )
    }
    expected_count = sum(
        len(rows)
        for rows in artifact.expected_rankings.values()
    )
    max_global_dim_id = max(
        [0]
        + [dimension.global_dim_id for dimension in dimensions]
    )
    impact_head_starts: list[int] = []
    impact_head_pairs: list[PackedImpactHeadPair] = []
    if impact_head_size > 0:
        if not include_doc_vectors:
            raise ValueError('impact heads require doc vectors')
        impact_head_starts, impact_head_pairs = pack_impact_heads(
            artifact,
            max_global_dim_id=max_global_dim_id,
            head_size=impact_head_size,
        )
    version = (
        IMPACT_HEAD_VERSION
        if impact_head_pairs
        else DOC_VECTOR_VERSION
        if include_doc_vectors
        else SUPER_BLOCK_VERSION
        if super_entries
        else VERSION
    )
    dims_by_query = query_dimensions_by_id(artifact)

    payload_path.parent.mkdir(parents=True, exist_ok=True)
    with payload_path.open('wb') as handle:
        handle.write(MAGIC)
        for value in [
            version,
            top_k,
            micro_block_size,
            len(artifact.doc_table),
            len(artifact.block_directory),
            len(dimensions),
            len(entries),
            len(impacts),
            len(artifact.query_dimensions),
            len(artifact.query_latents),
            expected_count,
            max_global_dim_id,
        ]:
            write_u32(handle, value)
        if version == SUPER_BLOCK_VERSION:
            write_u32(handle, super_block_size)
            write_u32(handle, super_block_count)
            write_u32(handle, len(super_entries))
        elif version == DOC_VECTOR_VERSION:
            write_u32(handle, len(doc_vector_pairs))
        elif version == IMPACT_HEAD_VERSION:
            write_u32(handle, len(doc_vector_pairs))
            write_u32(handle, len(impact_head_pairs))
            write_u32(handle, impact_head_size)

        for _run_id, doc_ord, _doc_index, document_id, block_id in (
            artifact.doc_table
        ):
            write_u32(handle, doc_ord)
            write_u32(handle, block_id)
            write_u32(handle, tie_ord_by_document_id[document_id])

        for dimension in dimensions:
            write_u32(handle, dimension.global_dim_id)
            write_u32(handle, dimension.entry_start)
            write_u32(handle, dimension.entry_count)
            write_u32(handle, dimension.posting_start)
            if version == SUPER_BLOCK_VERSION:
                write_u32(handle, dimension.super_entry_start)
                write_u32(handle, dimension.super_entry_count)

        if version == SUPER_BLOCK_VERSION:
            for entry in super_entries:
                write_u32(handle, entry.super_block_id)
                write_u32(handle, entry.first_block_id)
                write_u32(handle, entry.entry_start)
                write_u32(handle, entry.entry_count)
                write_u32(handle, entry.posting_start)
                write_f32(handle, entry.max_impact)

        for entry in entries:
            handle.write(
                struct.pack(
                    '<HBB',
                    entry.block_delta,
                    entry.doc_mask,
                    entry.posting_count,
                )
            )

        for impact in impacts:
            write_f32(handle, impact)

        if version in {DOC_VECTOR_VERSION, IMPACT_HEAD_VERSION}:
            for start in doc_vector_starts:
                write_u32(handle, start)
            for pair in doc_vector_pairs:
                write_u32(handle, pair.global_dim_id)
                write_f32(handle, pair.impact)

        if version == IMPACT_HEAD_VERSION:
            for start in impact_head_starts:
                write_u32(handle, start)
            for pair in impact_head_pairs:
                write_u32(handle, pair.doc_ord)
                write_f32(handle, pair.impact)

        for query in artifact.query_latents:
            dims = dims_by_query.get(query.record_id, [])
            expected = artifact.expected_rankings.get(query.record_id, [])
            write_string(handle, query.record_id)
            write_u32(handle, len(dims))
            write_u32(handle, len(expected))
            for global_dim_id, query_weight in dims:
                write_u32(handle, global_dim_id)
                write_f32(handle, query_weight)
            for document_id, score in expected:
                write_u32(handle, doc_id_to_ord[document_id])
                write_f32(handle, score)

    header_bytes = len(MAGIC) + (12 * 4)
    if version == SUPER_BLOCK_VERSION:
        header_bytes += 3 * 4
    elif version == DOC_VECTOR_VERSION:
        header_bytes += 4
    elif version == IMPACT_HEAD_VERSION:
        header_bytes += 3 * 4
    dimension_bytes = len(dimensions) * (
        24 if version == SUPER_BLOCK_VERSION else 16
    )
    generation_bytes = (
        header_bytes
        + len(artifact.doc_table) * 12
        + dimension_bytes
        + len(super_entries) * 24
        + len(entries) * 4
        + len(impacts) * 4
        + len(doc_vector_starts) * 4
        + len(doc_vector_pairs) * 8
        + len(impact_head_starts) * 4
        + len(impact_head_pairs) * 8
    )
    return {
        'version': version,
        'payload_bytes': payload_path.stat().st_size,
        'generation_bytes': generation_bytes,
        'query_harness_bytes': payload_path.stat().st_size - generation_bytes,
        'dimensions': len(dimensions),
        'super_block_size': super_block_size,
        'super_block_count': super_block_count,
        'super_entries': len(super_entries),
        'doc_vector_pairs': len(doc_vector_pairs),
        'impact_head_size': impact_head_size if impact_head_pairs else 0,
        'impact_head_pairs': len(impact_head_pairs),
        'entries': len(entries),
        'impacts': len(impacts),
        'max_global_dim_id': max_global_dim_id,
    }


def main() -> int:
    args = parse_args()
    if args.micro_block_size <= 0:
        raise ValueError('--micro-block-size must be positive.')
    if args.micro_block_size > MAX_MICRO_BLOCK_SIZE:
        raise ValueError('--micro-block-size must be <= 8 for doc-mask v1.')
    if args.doc_super_block_size < 0:
        raise ValueError('--doc-super-block-size must be non-negative.')
    if args.include_doc_vectors and args.doc_super_block_size > 0:
        raise ValueError(
            '--include-doc-vectors cannot be combined with super blocks yet.'
        )
    if args.impact_head_size < 0:
        raise ValueError('--impact-head-size must be non-negative.')
    if args.impact_head_size > 0 and not args.include_doc_vectors:
        raise ValueError('--impact-head-size requires --include-doc-vectors.')
    if args.query_active_dims < 0:
        raise ValueError('--query-active-dims must be non-negative.')
    if not 0.0 < args.sae_query_max_df_ratio <= 1.0:
        raise ValueError('--sae-query-max-df-ratio must be in (0, 1].')

    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    artifact = build_artifact(
        run_id=args.run_id,
        documents=documents,
        queries=queries,
        doc_latents=doc_latents,
        query_latents=query_latents,
        score_mode=args.score_mode,
        layout_name=args.layout,
        block_size=args.micro_block_size,
        query_active_dims=args.query_active_dims,
        sae_query_max_df_ratio=args.sae_query_max_df_ratio,
        signature_dims=args.signature_dims,
        simhash_bits=args.simhash_bits,
        tree_min_balance=args.tree_min_balance,
        seed=args.seed,
        top_k=args.top_k,
    )
    packed = write_packed_payload(
        payload_path=args.payload,
        artifact=artifact,
        top_k=args.top_k,
        micro_block_size=args.micro_block_size,
        doc_super_block_size=args.doc_super_block_size,
        include_doc_vectors=args.include_doc_vectors,
        impact_head_size=args.impact_head_size,
    )
    write_json(
        args.summary,
        {
            'payload': str(args.payload),
            'top_k': args.top_k,
            'micro_block_size': args.micro_block_size,
            'index': artifact.stats,
            'queries': len(artifact.query_latents),
            'expected_rows': sum(
                len(rows)
                for rows in artifact.expected_rankings.values()
            ),
            'packed': packed,
            'query_dimensions': {
                query_id: [
                    {'global_dim_id': dim, 'query_weight': weight}
                    for dim, weight in rows
                ]
                for query_id, rows in query_dimensions_by_id(artifact).items()
            },
            'expected_doc_ords': expected_doc_ords_by_query(artifact),
        },
    )
    print(f'wrote packed SAE micro-block payload -> {args.payload}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
