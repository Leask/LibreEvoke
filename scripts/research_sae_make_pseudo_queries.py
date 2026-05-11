#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from research_sae_common import (
    EmbeddingRecord,
    load_embedding_records,
    write_embedding_records,
    write_json,
)
from research_sae_export_embeddings import (
    DEFAULT_SNOWFLAKE_MODEL,
    embed_texts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Create query-prefixed pseudo-query embeddings from documents.'
        ),
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--embedding-model', default=DEFAULT_SNOWFLAKE_MODEL)
    parser.add_argument('--embedding-dim', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit', type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    documents = load_embedding_records(args.documents)
    if args.limit > 0:
        documents = documents[:args.limit]
    if not documents:
        raise ValueError('No documents loaded.')

    embedding_dim = args.embedding_dim or len(documents[0].embedding)
    texts = [document.text for document in documents]
    vectors = embed_texts(
        texts,
        model_name=args.embedding_model,
        batch_size=args.batch_size,
        query=True,
        output_dim=embedding_dim,
    )
    records = [
        EmbeddingRecord(
            record_id=f'pseudo:{document.record_id}',
            text=document.text,
            embedding=vector,
            relevant_ids=[document.record_id],
            metadata={
                **(document.metadata or {}),
                'pseudo_query_source': 'document_text_with_query_prefix',
            },
        )
        for document, vector in zip(documents, vectors)
    ]
    count = write_embedding_records(args.output, records)
    write_json(
        args.output.with_suffix('.metadata.json'),
        {
            'documents': str(args.documents),
            'output': str(args.output),
            'embedding_model': args.embedding_model,
            'embedding_dimensions': embedding_dim,
            'query_prefix': 'query: ',
            'records': count,
        },
    )
    print(f'wrote pseudo queries -> {args.output} ({count} records)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
