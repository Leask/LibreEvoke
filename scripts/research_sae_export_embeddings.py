#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import psycopg

from research_sae_common import (
    EmbeddingRecord,
    ensure_dir,
    generate_synthetic_records,
    parse_vector,
    write_embedding_records,
    write_json,
)


DEFAULT_SNOWFLAKE_MODEL = 'Snowflake/snowflake-arctic-embed-m-v2.0'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export dense embeddings for SAE latent sparse research.',
    )
    parser.add_argument(
        '--source',
        choices=('synthetic', 'postgres', 'jsonl'),
        required=True,
        help='Data source to export.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Directory receiving documents.jsonl and metadata files.',
    )

    parser.add_argument('--documents', type=int, default=300)
    parser.add_argument('--queries', type=int, default=30)
    parser.add_argument('--embedding-dim', type=int, default=256)
    parser.add_argument('--clusters', type=int, default=12)
    parser.add_argument('--seed', type=int, default=13)

    parser.add_argument('--input-jsonl', type=Path)
    parser.add_argument(
        '--dsn',
        default=os.environ.get('SAE_RESEARCH_DSN'),
        help='PostgreSQL DSN for --source postgres.',
    )
    parser.add_argument('--table', help='PostgreSQL table name.')
    parser.add_argument('--id-column', default='id')
    parser.add_argument(
        '--text-columns',
        default='title,abstract',
        help='Comma-separated text columns to concatenate.',
    )
    parser.add_argument('--vector-column', default='vector')
    parser.add_argument(
        '--dequantize-vector',
        action='store_true',
        help='Use dequantize_to_vector(vector_column)::text.',
    )
    parser.add_argument('--where', default='')
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument(
        '--embed-missing',
        action='store_true',
        help='Use SentenceTransformers when rows have no vector.',
    )
    parser.add_argument(
        '--embedding-model',
        default=DEFAULT_SNOWFLAKE_MODEL,
        help='SentenceTransformers model used with --embed-missing.',
    )
    return parser.parse_args()


def load_sentence_transformer(model_name: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            'sentence-transformers is required for --embed-missing.'
        ) from exc

    attention = os.environ.get('SAE_ATTENTION_IMPLEMENTATION', 'eager')

    model_kwargs = {'attn_implementation': attention}
    config_kwargs = {}
    if attention == 'eager':
        # MPS jobs used eager attention because memory-efficient attention could
        # over-allocate on long BEIR rows. CUDA/Spark should use FlashAttention
        # when available, but the local fallback must stay deterministic.
        config_kwargs['use_memory_efficient_attention'] = False

    try:
        return SentenceTransformer(
            model_name,
            trust_remote_code=True,
            model_kwargs=model_kwargs,
            config_kwargs=config_kwargs,
        )
    except Exception:
        if attention == 'eager':
            raise
        return SentenceTransformer(
            model_name,
            trust_remote_code=True,
            model_kwargs={'attn_implementation': 'eager'},
            config_kwargs={'use_memory_efficient_attention': False},
        )


def embed_texts(
    texts: list[str],
    *,
    model_name: str,
    batch_size: int = 32,
    query: bool = False,
    output_dim: int = 256,
    max_seq_length: int = 512,
    max_chars: int = 12000,
) -> list[list[float]]:
    model = load_sentence_transformer(model_name)
    if hasattr(model, 'max_seq_length'):
        # Some BEIR rows contain very long StackExchange answers. Without a
        # hard model-side cap, eager attention can allocate tens of GiB on MPS.
        current = int(getattr(model, 'max_seq_length') or max_seq_length)
        model.max_seq_length = min(current, max_seq_length)

    clipped = [text[:max_chars] for text in texts]
    values = [f'query: {text}' for text in clipped] if query else clipped
    embeddings = model.encode(
        values,
        batch_size=batch_size,
        normalize_embeddings=False,
        show_progress_bar=True,
    )
    vectors = np.asarray(embeddings, dtype=np.float32)
    if output_dim <= 0 or output_dim > vectors.shape[1]:
        raise ValueError(
            f'output_dim must be between 1 and {vectors.shape[1]}: '
            f'{output_dim}'
        )
    truncated = vectors[:, :output_dim]
    norms = np.linalg.norm(truncated, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    normalized = truncated / norms
    return [[float(value) for value in vector] for vector in normalized]


def export_jsonl(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_jsonl is None:
        raise ValueError('--input-jsonl is required for --source jsonl.')
    rows = []
    for line in args.input_jsonl.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            rows.append(line)
    ensure_dir(args.output_dir)
    target = args.output_dir / 'documents.jsonl'
    target.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    inventory = {
        'source': 'jsonl',
        'input': str(args.input_jsonl),
        'documents': len(rows),
        'paths': {'documents': str(target)},
    }
    write_json(args.output_dir / 'data_inventory.json', inventory)
    return inventory


def export_postgres(args: argparse.Namespace) -> dict[str, Any]:
    if not args.dsn:
        raise ValueError('--dsn or SAE_RESEARCH_DSN is required.')
    if not args.table:
        raise ValueError('--table is required for --source postgres.')
    text_columns = [
        column.strip()
        for column in args.text_columns.split(',')
        if column.strip()
    ]
    if not text_columns:
        raise ValueError('--text-columns must name at least one column.')

    vector_expr = f'{args.vector_column}::text'
    if args.dequantize_vector:
        vector_expr = f'dequantize_to_vector({args.vector_column})::text'
    text_expr = " || E'\\n' || ".join(
        f"COALESCE({column}::text, '')"
        for column in text_columns
    )
    where_sql = f'WHERE {args.where}' if args.where else ''
    query = f"""
        SELECT
            {args.id_column}::text AS id,
            ({text_expr}) AS text,
            {vector_expr} AS embedding
        FROM {args.table}
        {where_sql}
        LIMIT %s
    """

    records: list[EmbeddingRecord] = []
    with psycopg.connect(args.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (args.limit,))
            for row_id, text, vector in cur.fetchall():
                embedding = parse_vector(vector)
                records.append(
                    EmbeddingRecord(
                        record_id=str(row_id),
                        text=str(text or ''),
                        embedding=embedding,
                    )
                )

    missing = [index for index, record in enumerate(records) if not record.embedding]
    if missing and not args.embed_missing:
        raise ValueError(
            f'{len(missing)} rows have no embedding; use --embed-missing.'
        )
    if missing:
        vectors = embed_texts(
            [records[index].text for index in missing],
            model_name=args.embedding_model,
            output_dim=args.embedding_dim,
        )
        for index, vector in zip(missing, vectors):
            records[index].embedding = vector

    ensure_dir(args.output_dir)
    documents_path = args.output_dir / 'documents.jsonl'
    write_embedding_records(documents_path, records)
    inventory = {
        'source': 'postgres',
        'table': args.table,
        'id_column': args.id_column,
        'text_columns': text_columns,
        'vector_column': args.vector_column,
        'dequantize_vector': args.dequantize_vector,
        'limit': args.limit,
        'documents': len(records),
        'embedding_model': args.embedding_model if missing else None,
        'paths': {'documents': str(documents_path)},
    }
    write_json(args.output_dir / 'data_inventory.json', inventory)
    return inventory


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    if args.source == 'synthetic':
        inventory = generate_synthetic_records(
            output_dir=args.output_dir,
            documents=args.documents,
            queries=args.queries,
            embedding_dim=args.embedding_dim,
            clusters=args.clusters,
            seed=args.seed,
        )
    elif args.source == 'jsonl':
        inventory = export_jsonl(args)
    else:
        inventory = export_postgres(args)
    print(f'exported: {inventory}')


if __name__ == '__main__':
    main()
