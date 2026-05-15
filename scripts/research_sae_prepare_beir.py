#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
import zipfile
from pathlib import Path

from research_sae_common import (
    EmbeddingRecord,
    ensure_dir,
    write_embedding_records,
    write_json,
    write_jsonl,
)
from research_sae_export_embeddings import (
    DEFAULT_SNOWFLAKE_MODEL,
    embed_texts,
)


BEIR_BASE_URL = (
    'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets'
)

BEIR_DATASETS = {
    'scifact': f'{BEIR_BASE_URL}/scifact.zip',
    'scidocs': f'{BEIR_BASE_URL}/scidocs.zip',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Prepare BEIR data with Snowflake dense embeddings.',
    )
    parser.add_argument(
        '--dataset',
        choices=sorted(BEIR_DATASETS),
        default='scifact',
    )
    parser.add_argument(
        '--cache-dir',
        type=Path,
        default=Path('/Volumes/Betty/Tmp/beir'),
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--embedding-model', default=DEFAULT_SNOWFLAKE_MODEL)
    parser.add_argument('--embedding-dim', type=int, default=256)
    parser.add_argument('--max-docs', type=int, default=2000)
    parser.add_argument('--max-queries', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=13)
    return parser.parse_args()


def ensure_dataset(dataset: str, cache_dir: Path) -> Path:
    ensure_dir(cache_dir)
    zip_path = cache_dir / f'{dataset}.zip'
    dataset_dir = cache_dir / dataset
    if not zip_path.exists():
        print(f'downloading {BEIR_DATASETS[dataset]} -> {zip_path}')
        urllib.request.urlretrieve(BEIR_DATASETS[dataset], zip_path)
    if not dataset_dir.exists():
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(cache_dir)
    return dataset_dir


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def combine_doc(row: dict) -> str:
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or '').strip()
    if title and text:
        return f'{title}\n{text}'
    return title or text


def load_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with path.open('r', encoding='utf-8') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        for row in reader:
            score = int(row.get('score') or 0)
            if score <= 0:
                continue
            query_id = str(row['query-id'])
            corpus_id = str(row['corpus-id'])
            qrels.setdefault(query_id, set()).add(corpus_id)
    return qrels


def select_queries(
    queries: list[dict],
    qrels: dict[str, set[str]],
    *,
    limit: int,
) -> list[dict]:
    selected = [
        query for query in queries
        if str(query['_id']) in qrels
    ]
    return selected[:limit]


def select_docs(
    corpus: list[dict],
    required_ids: set[str],
    *,
    limit: int,
    seed: int,
) -> list[dict]:
    by_id = {str(row['_id']): row for row in corpus}
    selected_ids = [doc_id for doc_id in required_ids if doc_id in by_id]
    remaining = [
        str(row['_id'])
        for row in corpus
        if str(row['_id']) not in required_ids
    ]
    rng = random.Random(seed)
    rng.shuffle(remaining)
    target = max(limit, len(selected_ids))
    selected_ids.extend(remaining[:max(0, target - len(selected_ids))])
    return [by_id[doc_id] for doc_id in selected_ids if doc_id in by_id]


def main() -> None:
    args = parse_args()
    dataset_dir = ensure_dataset(args.dataset, args.cache_dir)
    corpus = load_jsonl(dataset_dir / 'corpus.jsonl')
    queries = load_jsonl(dataset_dir / 'queries.jsonl')
    qrels = load_qrels(dataset_dir / 'qrels' / 'test.tsv')
    selected_queries = select_queries(
        queries,
        qrels,
        limit=args.max_queries,
    )
    required_doc_ids = {
        doc_id
        for query in selected_queries
        for doc_id in qrels[str(query['_id'])]
    }
    selected_docs = select_docs(
        corpus,
        required_doc_ids,
        limit=args.max_docs,
        seed=args.seed,
    )
    selected_doc_ids = {str(row['_id']) for row in selected_docs}

    doc_texts = [combine_doc(row) for row in selected_docs]
    query_texts = [str(row.get('text') or '') for row in selected_queries]
    print(
        f'embedding docs={len(doc_texts)} queries={len(query_texts)} '
        f'with {args.embedding_model}'
    )
    doc_vectors = embed_texts(
        doc_texts,
        model_name=args.embedding_model,
        batch_size=args.batch_size,
        query=False,
        output_dim=args.embedding_dim,
    )
    query_vectors = embed_texts(
        query_texts,
        model_name=args.embedding_model,
        batch_size=args.batch_size,
        query=True,
        output_dim=args.embedding_dim,
    )

    doc_records = [
        EmbeddingRecord(
            record_id=str(row['_id']),
            text=text,
            embedding=vector,
            metadata={'dataset': args.dataset},
        )
        for row, text, vector in zip(selected_docs, doc_texts, doc_vectors)
    ]
    query_records = []
    qrel_rows = []
    for row, text, vector in zip(selected_queries, query_texts, query_vectors):
        query_id = str(row['_id'])
        relevant = sorted(qrels.get(query_id, set()) & selected_doc_ids)
        if not relevant:
            continue
        query_records.append(
            EmbeddingRecord(
                record_id=query_id,
                text=text,
                embedding=vector,
                relevant_ids=relevant,
                metadata={'dataset': args.dataset},
            )
        )
        qrel_rows.append({'query_id': query_id, 'relevant_ids': relevant})

    ensure_dir(args.output_dir)
    write_embedding_records(args.output_dir / 'documents.jsonl', doc_records)
    write_embedding_records(args.output_dir / 'queries.jsonl', query_records)
    write_jsonl(args.output_dir / 'qrels.jsonl', qrel_rows)
    write_json(
        args.output_dir / 'data_inventory.json',
        {
            'source': 'beir',
            'dataset': args.dataset,
            'embedding_model': args.embedding_model,
            'embedding_dimensions': args.embedding_dim,
            'query_prefix': 'query: ',
            'documents': len(doc_records),
            'queries': len(query_records),
            'qrels': sum(len(row['relevant_ids']) for row in qrel_rows),
            'max_docs': args.max_docs,
            'max_queries': args.max_queries,
            'paths': {
                'documents': str(args.output_dir / 'documents.jsonl'),
                'queries': str(args.output_dir / 'queries.jsonl'),
                'qrels': str(args.output_dir / 'qrels.jsonl'),
            },
        },
    )
    print(f'wrote BEIR research data -> {args.output_dir}')


if __name__ == '__main__':
    main()
