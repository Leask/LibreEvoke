#!/usr/bin/env python3

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import BinaryIO

from research_sae_block_max_sql_sidecar import build_artifact
from research_sae_common import (
    load_embedding_records,
    load_latent_records,
    write_json,
)


MAGIC = b'SBMXP001'
VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export a native-shaped SAE block-max binary payload.',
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
    parser.add_argument('--layout', default='sae_tree')
    parser.add_argument('--block-size', type=int, default=8)
    parser.add_argument('--query-active-dims', type=int, default=0)
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--signature-dims', type=int, default=4)
    parser.add_argument('--simhash-bits', type=int, default=16)
    parser.add_argument('--tree-min-balance', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def write_u32(handle: BinaryIO, value: int) -> None:
    handle.write(struct.pack('<I', value))


def write_u64(handle: BinaryIO, value: int) -> None:
    handle.write(struct.pack('<Q', value))


def write_f32(handle: BinaryIO, value: float) -> None:
    handle.write(struct.pack('<f', value))


def write_string(handle: BinaryIO, value: str) -> None:
    data = value.encode('utf-8')
    write_u32(handle, len(data))
    handle.write(data)


def write_payload(
    *,
    payload_path: Path,
    artifact,
    top_k: int,
) -> None:
    doc_id_to_ord = {
        document_id: doc_ord
        for _, doc_ord, _, document_id, _ in artifact.doc_table
    }
    expected_count = sum(
        len(rows)
        for rows in artifact.expected_rankings.values()
    )
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    with payload_path.open('wb') as handle:
        handle.write(MAGIC)
        for value in [
            VERSION,
            top_k,
            len(artifact.doc_table),
            len(artifact.block_directory),
            len(artifact.dimension_dictionary),
            len(artifact.dimension_block_entries),
            len(artifact.impact_postings),
            len(artifact.query_dimensions),
            len(artifact.query_latents),
            expected_count,
        ]:
            write_u32(handle, value)

        for _, doc_ord, _, document_id, block_id in artifact.doc_table:
            write_u32(handle, doc_ord)
            write_u32(handle, block_id)
            write_string(handle, document_id)

        for _, block_id, first_doc_ord, doc_count in artifact.block_directory:
            write_u32(handle, block_id)
            write_u32(handle, first_doc_ord)
            write_u32(handle, doc_count)

        for row in artifact.dimension_dictionary:
            (
                _run_id,
                global_dim_id,
                _source,
                source_dim_id,
                _dim_key,
                doc_freq,
                posting_count,
                block_entry_count,
            ) = row
            write_u32(handle, global_dim_id)
            write_u32(handle, source_dim_id)
            write_u32(handle, doc_freq)
            write_u32(handle, posting_count)
            write_u32(handle, block_entry_count)

        for row in artifact.dimension_block_entries:
            (
                _run_id,
                global_dim_id,
                block_id,
                max_impact,
                posting_start,
                posting_count,
            ) = row
            write_u32(handle, global_dim_id)
            write_u32(handle, block_id)
            write_f32(handle, max_impact)
            write_u64(handle, posting_start)
            write_u32(handle, posting_count)

        for row in artifact.impact_postings:
            (
                _run_id,
                global_dim_id,
                block_id,
                doc_ord,
                impact,
                posting_ord,
            ) = row
            write_u32(handle, global_dim_id)
            write_u32(handle, block_id)
            write_u32(handle, doc_ord)
            write_f32(handle, impact)
            write_u64(handle, posting_ord)

        dims_by_query: dict[str, list[tuple[int, float]]] = {}
        for _run_id, query_id, global_dim_id, query_weight in (
            artifact.query_dimensions
        ):
            dims_by_query.setdefault(query_id, []).append(
                (global_dim_id, query_weight)
            )

        for query in artifact.query_latents:
            expected = artifact.expected_rankings.get(query.record_id, [])
            dims = sorted(dims_by_query.get(query.record_id, []))
            write_string(handle, query.record_id)
            write_u32(handle, len(dims))
            write_u32(handle, len(expected))
            for global_dim_id, query_weight in dims:
                write_u32(handle, global_dim_id)
                write_f32(handle, query_weight)
            for document_id, score in expected:
                write_u32(handle, doc_id_to_ord[document_id])
                write_f32(handle, score)


def main() -> int:
    args = parse_args()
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
        block_size=args.block_size,
        query_active_dims=args.query_active_dims,
        sae_query_max_df_ratio=args.sae_query_max_df_ratio,
        signature_dims=args.signature_dims,
        simhash_bits=args.simhash_bits,
        tree_min_balance=args.tree_min_balance,
        seed=args.seed,
        top_k=args.top_k,
    )
    write_payload(payload_path=args.payload, artifact=artifact, top_k=args.top_k)
    write_json(
        args.summary,
        {
            'payload': str(args.payload),
            'top_k': args.top_k,
            'index': artifact.stats,
            'queries': len(artifact.query_latents),
            'expected_rows': sum(
                len(rows)
                for rows in artifact.expected_rankings.values()
            ),
        },
    )
    print(f'wrote block-max binary payload -> {args.payload}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
