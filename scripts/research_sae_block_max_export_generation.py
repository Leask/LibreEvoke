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


MAGIC = b'SBMXG001'
VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export a compact read-only SAE block-max generation.',
    )
    parser.add_argument('--run-id', default='default')
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--generation', type=Path, required=True)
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


def write_generation(
    *,
    generation_path: Path,
    artifact,
) -> None:
    tie_ord_by_document_id = {
        document_id: tie_ord
        for tie_ord, document_id in enumerate(
            sorted(row[3] for row in artifact.doc_table)
        )
    }
    max_global_dim_id = max(
        [0]
        + [
            global_dim_id
            for _run_id, global_dim_id, *_rest in (
                artifact.dimension_dictionary
            )
        ]
    )
    generation_path.parent.mkdir(parents=True, exist_ok=True)
    with generation_path.open('wb') as handle:
        handle.write(MAGIC)
        for value in [
            VERSION,
            len(artifact.doc_table),
            len(artifact.block_directory),
            len(artifact.dimension_block_entries),
            len(artifact.impact_postings),
            max_global_dim_id,
        ]:
            write_u32(handle, value)

        for _run_id, doc_ord, _doc_index, _document_id, block_id in (
            artifact.doc_table
        ):
            write_u32(handle, doc_ord)
            write_u32(handle, block_id)
            write_u32(handle, tie_ord_by_document_id[_document_id])

        for _run_id, block_id, first_doc_ord, doc_count in (
            artifact.block_directory
        ):
            write_u32(handle, block_id)
            write_u32(handle, first_doc_ord)
            write_u32(handle, doc_count)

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
    write_generation(generation_path=args.generation, artifact=artifact)
    write_json(
        args.summary,
        {
            'generation': str(args.generation),
            'generation_bytes': args.generation.stat().st_size,
            'top_k': args.top_k,
            'index': artifact.stats,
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
    print(f'wrote compact SAE generation -> {args.generation}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
