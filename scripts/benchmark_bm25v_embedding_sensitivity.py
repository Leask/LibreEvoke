#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
from benchmark_beir_official import download_and_unpack_dataset


DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_5k'
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-embedding-sensitivity-current.json'
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'
DEFAULT_MODELS = 'snowflake-256,bge-m3-256'
METRICS = ('ndcg@10', 'map@100', 'recall@100', 'precision@10')
DEFAULT_RABITQ8_DSN = os.environ.get('BM25V_RABITQ8_DSN', 'dbname=postgres')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Compare BM25v qrels quality across embedding model fixtures.'
        )
    )
    parser.add_argument(
        '--fixture-root',
        type=Path,
        default=DEFAULT_FIXTURE_ROOT,
        help='Root containing beir-<dataset>-<model>/ fixture directories.',
    )
    parser.add_argument(
        '--beir-dir',
        type=Path,
        default=oracle.DEFAULT_BEIR_DIR,
        help='BEIR cache root used for qrels lookup.',
    )
    parser.add_argument(
        '--datasets',
        default=DEFAULT_DATASETS,
        help='Comma-separated BEIR dataset names.',
    )
    parser.add_argument(
        '--models',
        default=DEFAULT_MODELS,
        help='Comma-separated model slugs used in fixture directory names.',
    )
    parser.add_argument(
        '--docs-limit',
        type=int,
        default=oracle.DEFAULT_DOCS,
        help='Maximum fixture documents loaded per model.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=100,
        help='Maximum fixture queries loaded per model.',
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=100,
        help='Ranking depth used before qrels metrics are computed.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    parser.add_argument(
        '--include-rabitq8',
        action='store_true',
        help=(
            'Also evaluate a VectorChord rabitq8(dim) quantized full-scan '
            'oracle. This isolates quantization quality before ANN recall.'
        ),
    )
    parser.add_argument(
        '--rabitq8-dsn',
        default=DEFAULT_RABITQ8_DSN,
        help='PostgreSQL DSN with vector and vchord available.',
    )
    parser.add_argument(
        '--rabitq8-dim',
        type=int,
        default=0,
        help='rabitq8 dimension. 0 means infer from fixture vectors.',
    )
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if limit is not None and len(rows) >= limit:
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_qrels(path: Path) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with path.open('r', encoding='utf-8') as handle:
        header = next(handle, '').rstrip('\n').split('\t')
        if len(header) < 3:
            raise ValueError(f'Invalid qrels header in {path}')
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            query_id, corpus_id, score_text = parts[:3]
            score = float(score_text)
            qrels.setdefault(query_id, {})
            current = qrels[query_id].get(corpus_id)
            if current is None or score > current:
                qrels[query_id][corpus_id] = score
    return qrels


def dcg(relevances: list[float]) -> float:
    return sum(
        ((2.0 ** relevance) - 1.0) / math.log2(rank + 2.0)
        for rank, relevance in enumerate(relevances)
    )


def ndcg_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    k: int,
) -> float | None:
    positives = [score for score in qrel.values() if score > 0.0]
    if not positives:
        return None
    observed = [qrel.get(doc_id, 0.0) for doc_id in ranked_ids[:k]]
    ideal = sorted(positives, reverse=True)[:k]
    ideal_score = dcg(ideal)
    if ideal_score <= 0.0:
        return None
    return dcg(observed) / ideal_score


def average_precision_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id not in relevant:
            continue
        hits += 1
        precision_sum += hits / rank
    return precision_sum / min(len(relevant), k)


def recall_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def precision_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    return len(set(ranked_ids[:k]) & relevant) / k


def vector_literal(values: tuple[float, ...]) -> str:
    return '[' + ','.join(repr(float(value)) for value in values) + ']'


def source_id_maps(
    docs_path: Path,
    queries_path: Path,
    docs_limit: int,
    query_limit: int,
) -> tuple[dict[int, str], list[str]]:
    docs = read_jsonl(docs_path, docs_limit)
    queries = read_jsonl(queries_path, query_limit)
    doc_source_ids = {
        int(row.get('doc_id') or index): str(row.get('source_doc_id'))
        for index, row in enumerate(docs, start=1)
    }
    query_source_ids = [
        str(row.get('source_query_id') or row.get('name') or index)
        for index, row in enumerate(queries, start=1)
    ]
    return doc_source_ids, query_source_ids


def evaluate_rankings(
    query_source_ids: list[str],
    qrels: dict[str, dict[str, float]],
    ranked_source_ids: list[list[str]],
) -> dict[str, Any]:
    sums = {metric: 0.0 for metric in METRICS}
    counts = {metric: 0 for metric in METRICS}
    for query_id, ranked_ids in zip(query_source_ids, ranked_source_ids):
        qrel = qrels.get(query_id)
        if not qrel:
            continue
        values = {
            'ndcg@10': ndcg_at(ranked_ids, qrel, 10),
            'map@100': average_precision_at(ranked_ids, qrel, 100),
            'recall@100': recall_at(ranked_ids, qrel, 100),
            'precision@10': precision_at(ranked_ids, qrel, 10),
        }
        for metric, value in values.items():
            if value is None:
                continue
            sums[metric] += value
            counts[metric] += 1
    return {
        'metrics': {
            metric: (
                sums[metric] / counts[metric]
                if counts[metric]
                else math.nan
            )
            for metric in METRICS
        },
        'metric_query_counts': counts,
        'evaluated_queries': max(counts.values()) if counts else 0,
    }


def rank_fixture(
    docs_path: Path,
    queries_path: Path,
    docs_limit: int,
    query_limit: int,
    top_k: int,
    *,
    lexical_only: bool,
) -> tuple[list[str], list[list[str]], dict[str, Any]]:
    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
        top_k,
    )
    doc_source_ids, query_source_ids = source_id_maps(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
    )
    stats = oracle.build_bm25_stats(docs)
    ranked_source_ids: list[list[str]] = []
    started = time.perf_counter()
    for query in queries:
        if lexical_only:
            query = replace(query, vector_weight=0.0, k=top_k)
        else:
            query = replace(query, k=top_k)
        result = oracle.exact_oracle(
            docs,
            query,
            stats,
            oracle.DEFAULT_VECTOR_METRIC,
        )
        ranked_source_ids.append([
            doc_source_ids[hit.doc_id]
            for hit in result.hits
            if hit.doc_id in doc_source_ids
        ])
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return query_source_ids, ranked_source_ids, {
        'dataset_name': dataset_name,
        'documents': len(docs),
        'queries': len(queries),
        'elapsed_ms': elapsed_ms,
    }


def rabitq8_result_from_distances(
    docs: list[oracle.Document],
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    distances: dict[int, float],
) -> oracle.QueryResult:
    started = time.perf_counter()
    filtered_docs = [doc for doc in docs if oracle.passes_filter(doc, query)]
    lexical_enabled = oracle.has_lexical_component(query)
    vector_enabled = oracle.has_vector_component(query)

    bm25_raw: dict[int, float] = {}
    vector_raw: dict[int, float] = {}
    title_raw: dict[int, float] = {}
    body_raw: dict[int, float] = {}
    by_doc_id: dict[int, oracle.Document] = {}

    for doc in filtered_docs:
        if lexical_enabled:
            bm25_score, title_score, body_score = oracle.bm25_components(
                doc,
                query,
                stats,
            )
        else:
            bm25_score = 0.0
            title_score = 0.0
            body_score = 0.0
        vector_score = (
            distances.get(doc.doc_id, math.inf)
            if vector_enabled
            else 0.0
        )
        bm25_raw[doc.doc_id] = bm25_score
        vector_raw[doc.doc_id] = vector_score
        title_raw[doc.doc_id] = title_score
        body_raw[doc.doc_id] = body_score
        by_doc_id[doc.doc_id] = doc

    bm25_norm = oracle.normalize_minmax(bm25_raw, higher_is_better=True)
    vector_norm = oracle.normalize_minmax(
        vector_raw,
        higher_is_better=False,
    )
    all_hits: list[oracle.Hit] = []
    for doc_id, doc in by_doc_id.items():
        final_score = (
            query.bm25_weight * bm25_norm.get(doc_id, 0.0) +
            query.vector_weight * vector_norm.get(doc_id, 0.0)
        )
        all_hits.append(
            oracle.Hit(
                doc_id=doc_id,
                score=final_score,
                bm25_score=bm25_raw[doc_id],
                vector_score=vector_raw[doc_id],
                bm25_norm=bm25_norm.get(doc_id, 0.0),
                vector_norm=vector_norm.get(doc_id, 0.0),
                title_score=title_raw[doc_id],
                body_score=body_raw[doc_id],
                year=doc.year,
                category=doc.category,
            )
        )

    ranked = oracle.rank_hits(all_hits)
    return oracle.QueryResult(
        query_name=query.name,
        k=query.k,
        hits=ranked[:query.k],
        all_hits=ranked,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
    )


def rank_fixture_rabitq8(
    docs_path: Path,
    queries_path: Path,
    docs_limit: int,
    query_limit: int,
    top_k: int,
    dsn: str,
    dimension: int,
) -> tuple[list[str], list[list[str]], dict[str, Any]]:
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            'rabitq8 evaluation requires psycopg to be installed'
        ) from exc

    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
        top_k,
    )
    if not docs or not docs[0].vector:
        raise ValueError('rabitq8 evaluation requires fixture vectors')
    inferred_dimension = len(docs[0].vector)
    if dimension <= 0:
        dimension = inferred_dimension
    if dimension != inferred_dimension:
        raise ValueError(
            f'rabitq8 dimension {dimension} does not match fixture '
            f'dimension {inferred_dimension}'
        )

    doc_source_ids, query_source_ids = source_id_maps(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
    )
    stats = oracle.build_bm25_stats(docs)
    ranked_source_ids: list[list[str]] = []
    started = time.perf_counter()
    table_name = 'bm25v_rabitq8_docs'

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute('CREATE EXTENSION IF NOT EXISTS vector')
            cur.execute('CREATE EXTENSION IF NOT EXISTS vchord CASCADE')
            cur.execute(f'DROP TABLE IF EXISTS {table_name}')
            cur.execute(
                f"""
                CREATE TEMP TABLE {table_name} (
                    doc_id integer PRIMARY KEY,
                    embedding rabitq8({dimension}) NOT NULL
                )
                """
            )
            cur.executemany(
                f"""
                INSERT INTO {table_name} (doc_id, embedding)
                VALUES (%s, quantize_to_rabitq8(%s::vector))
                """,
                [
                    (doc.doc_id, vector_literal(doc.vector))
                    for doc in docs
                    if not doc.deleted
                ],
            )
            for query in queries:
                query = replace(query, k=top_k)
                cur.execute(
                    f"""
                    SELECT doc_id,
                           (
                               embedding <->
                               quantize_to_rabitq8(%s::vector)
                           )::float8 AS distance
                    FROM {table_name}
                    ORDER BY doc_id
                    """,
                    (vector_literal(query.query_vector),),
                )
                distances = {
                    int(row[0]): float(row[1])
                    for row in cur.fetchall()
                }
                result = rabitq8_result_from_distances(
                    docs,
                    query,
                    stats,
                    distances,
                )
                ranked_source_ids.append([
                    doc_source_ids[hit.doc_id]
                    for hit in result.hits
                    if hit.doc_id in doc_source_ids
                ])

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return query_source_ids, ranked_source_ids, {
        'dataset_name': dataset_name,
        'documents': len(docs),
        'queries': len(queries),
        'elapsed_ms': elapsed_ms,
        'rabitq8_dimension': dimension,
        'distance': 'l2_over_quantized_normalized_vectors',
    }


def load_metadata(fixture_dir: Path) -> dict[str, Any]:
    metadata_path = fixture_dir / 'metadata.json'
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text(encoding='utf-8'))


def compare_dataset_model(
    fixture_root: Path,
    beir_dir: Path,
    dataset: str,
    model_slug: str,
    docs_limit: int,
    query_limit: int,
    top_k: int,
    include_rabitq8: bool,
    rabitq8_dsn: str,
    rabitq8_dim: int,
) -> dict[str, Any]:
    fixture_dir = fixture_root / f'beir-{dataset}-{model_slug}'
    docs_path = fixture_dir / 'docs.jsonl'
    queries_path = fixture_dir / 'queries.jsonl'
    if not docs_path.exists() or not queries_path.exists():
        raise FileNotFoundError(f'Missing fixture: {fixture_dir}')

    dataset_dir = download_and_unpack_dataset(dataset, beir_dir)
    qrels = read_qrels(dataset_dir / 'qrels' / 'test.tsv')
    query_ids, lexical_rankings, lexical_info = rank_fixture(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
        top_k,
        lexical_only=True,
    )
    _, hybrid_rankings, hybrid_info = rank_fixture(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
        top_k,
        lexical_only=False,
    )
    lexical_quality = evaluate_rankings(query_ids, qrels, lexical_rankings)
    hybrid_quality = evaluate_rankings(query_ids, qrels, hybrid_rankings)
    result: dict[str, Any] = {
        'fixture_dir': str(fixture_dir),
        'metadata': load_metadata(fixture_dir),
        'lexical': {
            **lexical_info,
            **lexical_quality,
        },
        'hybrid': {
            **hybrid_info,
            **hybrid_quality,
        },
        'delta_vs_lexical': {
            metric: (
                hybrid_quality['metrics'][metric] -
                lexical_quality['metrics'][metric]
            )
            for metric in METRICS
        },
    }
    if include_rabitq8:
        _, rabitq8_rankings, rabitq8_info = rank_fixture_rabitq8(
            docs_path,
            queries_path,
            docs_limit,
            query_limit,
            top_k,
            rabitq8_dsn,
            rabitq8_dim,
        )
        rabitq8_quality = evaluate_rankings(
            query_ids,
            qrels,
            rabitq8_rankings,
        )
        result['rabitq8_hybrid_fullscan'] = {
            **rabitq8_info,
            **rabitq8_quality,
        }
        result['delta_rabitq8_vs_float'] = {
            metric: (
                rabitq8_quality['metrics'][metric] -
                hybrid_quality['metrics'][metric]
            )
            for metric in METRICS
        }
    return result


def main() -> None:
    args = parse_args()
    datasets = split_csv(args.datasets)
    models = split_csv(args.models)
    payload: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'fixture_root': str(args.fixture_root),
        'datasets': datasets,
        'models': models,
        'top_k': args.top_k,
        'include_rabitq8': args.include_rabitq8,
        'rabitq8_dsn': args.rabitq8_dsn if args.include_rabitq8 else None,
        'rabitq8_dim': args.rabitq8_dim if args.include_rabitq8 else None,
        'results': {},
    }
    for dataset in datasets:
        payload['results'][dataset] = {}
        for model_slug in models:
            payload['results'][dataset][model_slug] = compare_dataset_model(
                args.fixture_root,
                args.beir_dir,
                dataset,
                model_slug,
                args.docs_limit,
                args.query_limit,
                args.top_k,
                args.include_rabitq8,
                args.rabitq8_dsn,
                args.rabitq8_dim,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
