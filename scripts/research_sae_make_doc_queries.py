#!/usr/bin/env python3

from __future__ import annotations

import argparse
import random
from pathlib import Path

from research_sae_common import (
    EmbeddingRecord,
    load_embedding_records,
    tokenize,
    write_embedding_records,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build self-retrieval queries from exported documents.',
    )
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--qrels-output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--seed', type=int, default=13)
    parser.add_argument(
        '--max-query-tokens',
        type=int,
        default=32,
        help='Use the first N normalized tokens as query text.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_embedding_records(args.documents)
    rng = random.Random(args.seed)
    selected = records[:]
    rng.shuffle(selected)
    selected = selected[:min(args.count, len(selected))]

    queries: list[EmbeddingRecord] = []
    for index, record in enumerate(selected):
        tokens = tokenize(record.text)[:args.max_query_tokens]
        query_text = ' '.join(tokens) or record.text[:512]
        queries.append(
            EmbeddingRecord(
                record_id=f'query-{index:05d}',
                text=query_text,
                embedding=record.embedding,
                relevant_ids=[record.record_id],
                metadata={
                    'source_document_id': record.record_id,
                    'query_type': 'self_retrieval',
                },
            )
        )

    write_embedding_records(args.output, queries)
    write_jsonl(
        args.qrels_output,
        (
            {
                'query_id': query.record_id,
                'relevant_ids': query.relevant_ids,
            }
            for query in queries
        ),
    )
    print(f'wrote {len(queries)} self-retrieval queries -> {args.output}')


if __name__ == '__main__':
    main()
