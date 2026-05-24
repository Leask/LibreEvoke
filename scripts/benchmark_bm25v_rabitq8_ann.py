#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import benchmark_bm25v_embedding_sensitivity as sensitivity
import benchmark_bm25v_oracle as oracle
import psycopg
from psycopg import sql


DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k'
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-rabitq8-ann-balanced2k-current.json'
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'
DEFAULT_MODELS = 'snowflake-256,bge-m3-256'
DEFAULT_DSN = os.environ.get('BM25V_RABITQ8_DSN', 'dbname=postgres')
DEFAULT_CANDIDATE_KS = '50,100,300'
DEFAULT_PROBES = '16,32,64,128'
DEFAULT_LISTS = 256
METRICS = sensitivity.METRICS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Measure VectorChord vchordrq ANN candidate recall against a '
            'rabitq8 full-scan oracle for BM25v fixtures.'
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
        help='Comma-separated fixture model slugs.',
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
        help='Final top-k used by hybrid exact and candidate rerank.',
    )
    parser.add_argument(
        '--candidate-ks',
        default=DEFAULT_CANDIDATE_KS,
        help='Comma-separated vector/BM25 candidate windows to evaluate.',
    )
    parser.add_argument(
        '--probes',
        default=DEFAULT_PROBES,
        help='Comma-separated vchordrq probe counts to evaluate.',
    )
    parser.add_argument(
        '--lists',
        type=int,
        default=DEFAULT_LISTS,
        help='vchordrq list count used when building the test index.',
    )
    parser.add_argument(
        '--dsn',
        default=DEFAULT_DSN,
        help='PostgreSQL DSN with vector and vchord available.',
    )
    parser.add_argument(
        '--schema',
        default='bm25v_rabitq8_ann',
        help='Scratch schema name. It is dropped and recreated.',
    )
    parser.add_argument(
        '--keep-schema',
        action='store_true',
        help='Keep the scratch schema after the run for inspection.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def parse_int_csv(value: str, name: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise ValueError(f'{name} must contain positive integers')
    return sorted(set(values))


def vector_literal(values: tuple[float, ...]) -> str:
    return '[' + ','.join(repr(float(value)) for value in values) + ']'


def create_schema_and_table(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    dimension: int,
) -> None:
    cur.execute('CREATE EXTENSION IF NOT EXISTS vector')
    cur.execute('CREATE EXTENSION IF NOT EXISTS vchord CASCADE')
    cur.execute(
        sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
            sql.Identifier(schema_name),
        )
    )
    cur.execute(
        sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema_name))
    )
    cur.execute(
        sql.SQL(
            """
            CREATE TABLE {}.docs (
                doc_id integer PRIMARY KEY,
                embedding rabitq8({}) NOT NULL
            )
            """
        ).format(sql.Identifier(schema_name), sql.Literal(dimension))
    )


def insert_vectors(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    docs: list[oracle.Document],
) -> None:
    cur.executemany(
        sql.SQL(
            """
            INSERT INTO {}.docs (doc_id, embedding)
            VALUES (%s, quantize_to_rabitq8(%s::vector))
            """
        ).format(sql.Identifier(schema_name)),
        [
            (doc.doc_id, vector_literal(doc.vector))
            for doc in docs
            if not doc.deleted
        ],
    )


def build_index(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    lists: int,
    probes: int,
) -> dict[str, Any]:
    options = f"""
        [build.internal]
        lists = [{lists}]
        build_threads = 4
        spherical_centroids = false
    """
    started = time.perf_counter()
    cur.execute(
        sql.SQL(
            """
            CREATE INDEX docs_embedding_vchordrq_idx
            ON {}.docs USING vchordrq (embedding rabitq8_l2_ops)
            WITH (options = {}, probes = {})
            """
        ).format(
            sql.Identifier(schema_name),
            sql.Literal(options),
            sql.Literal(str(probes)),
        )
    )
    build_ms = (time.perf_counter() - started) * 1000.0
    cur.execute(
        sql.SQL(
            """
            SELECT pg_relation_size(
                {}::regclass
            )
            """
        ).format(
            sql.Literal(f'{schema_name}.docs_embedding_vchordrq_idx'),
        )
    )
    index_bytes = int(cur.fetchone()[0])
    cur.execute(sql.SQL('ANALYZE {}.docs').format(sql.Identifier(schema_name)))
    return {
        'build_ms': build_ms,
        'index_bytes': index_bytes,
        'lists': lists,
        'initial_probes': probes,
    }


def alter_probes(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    probes: int,
) -> None:
    cur.execute(
        sql.SQL(
            """
            ALTER INDEX {}.docs_embedding_vchordrq_idx
            SET (probes = {})
            """
        ).format(sql.Identifier(schema_name), sql.Literal(str(probes)))
    )
    cur.execute(sql.SQL('SET vchordrq.probes = {}').format(
        sql.Literal(str(probes)),
    ))
    cur.execute("SET vchordrq.epsilon = '1.9'")
    cur.execute('SET enable_seqscan = off')


def fetch_all_distances(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    query_vector: tuple[float, ...],
) -> dict[int, float]:
    cur.execute(
        sql.SQL(
            """
            SELECT doc_id,
                   (
                       embedding <->
                       quantize_to_rabitq8(%s::vector)
                   )::float8 AS distance
            FROM {}.docs
            ORDER BY doc_id
            """
        ).format(sql.Identifier(schema_name)),
        (vector_literal(query_vector),),
    )
    return {int(row[0]): float(row[1]) for row in cur.fetchall()}


def fetch_ann_ids(
    cur: psycopg.Cursor[Any],
    schema_name: str,
    query_vector: tuple[float, ...],
    limit: int,
) -> tuple[list[int], float]:
    started = time.perf_counter()
    cur.execute(
        sql.SQL(
            """
            SELECT doc_id
            FROM {}.docs
            ORDER BY embedding <-> quantize_to_rabitq8(%s::vector)
            LIMIT %s
            """
        ).format(sql.Identifier(schema_name)),
        (vector_literal(query_vector), limit),
    )
    ids = [int(row[0]) for row in cur.fetchall()]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return ids, elapsed_ms


def bm25_candidate_ids(
    docs: list[oracle.Document],
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
    candidate_k: int,
) -> list[int]:
    if not oracle.has_lexical_component(query):
        return []
    scored: list[tuple[float, int]] = []
    for doc in docs:
        if not oracle.passes_filter(doc, query):
            continue
        score, _, _ = oracle.bm25_components(doc, query, stats)
        scored.append((score, doc.doc_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for _, doc_id in scored[:candidate_k]]


def exact_vector_ids(
    distances: dict[int, float],
    candidate_k: int,
) -> list[int]:
    ranked = sorted(distances.items(), key=lambda item: (item[1], item[0]))
    return [doc_id for doc_id, _ in ranked[:candidate_k]]


def overlap_ratio(left: list[int], right: list[int]) -> float:
    if not left:
        return 1.0
    return len(set(left) & set(right)) / len(left)


def candidate_rerank_quality(
    exact: oracle.QueryResult,
    bm25_ids: list[int],
    ann_ids: list[int],
) -> dict[str, Any]:
    candidate_ids = set(bm25_ids) | set(ann_ids)
    hits = [hit for hit in exact.all_hits if hit.doc_id in candidate_ids]
    candidate = oracle.CandidateWindowResult(
        query_name=exact.query_name,
        candidate_k=len(candidate_ids),
        k=exact.k,
        hits=hits[:exact.k],
        candidate_ids=sorted(candidate_ids),
        bm25_candidate_ids=bm25_ids,
        vector_candidate_ids=ann_ids,
        elapsed_ms=0.0,
        candidate_count=len(candidate_ids),
    )
    return oracle.quality_metrics(exact, candidate)


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def summarize_metric_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    keys = sorted({key for item in items for key in item})
    return {
        key: mean([item[key] for item in items if key in item])
        for key in keys
    }


def evaluate_dataset_model(
    conn: psycopg.Connection[Any],
    fixture_root: Path,
    beir_dir: Path,
    dataset: str,
    model_slug: str,
    docs_limit: int,
    query_limit: int,
    top_k: int,
    candidate_ks: list[int],
    probes_values: list[int],
    lists: int,
    schema_name: str,
) -> dict[str, Any]:
    fixture_dir = fixture_root / f'beir-{dataset}-{model_slug}'
    docs_path = fixture_dir / 'docs.jsonl'
    queries_path = fixture_dir / 'queries.jsonl'
    if not docs_path.exists() or not queries_path.exists():
        raise FileNotFoundError(f'Missing fixture: {fixture_dir}')

    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
        top_k,
    )
    queries = [replace(query, k=top_k) for query in queries]
    if not docs or not docs[0].vector:
        raise ValueError('rabitq8 ANN benchmark requires fixture vectors')
    dimension = len(docs[0].vector)
    stats = oracle.build_bm25_stats(docs)
    doc_source_ids, query_source_ids = sensitivity.source_id_maps(
        docs_path,
        queries_path,
        docs_limit,
        query_limit,
    )
    qrels_dir = sensitivity.download_and_unpack_dataset(dataset, beir_dir)
    qrels = sensitivity.read_qrels(qrels_dir / 'qrels' / 'test.tsv')
    bm25_candidates_by_query: dict[str, dict[int, list[int]]] = {
        query.name: {
            candidate_k: bm25_candidate_ids(
                docs,
                query,
                stats,
                candidate_k,
            )
            for candidate_k in candidate_ks
        }
        for query in queries
    }

    exact_by_query: dict[str, oracle.QueryResult] = {}
    exact_vector_by_query: dict[str, dict[int, float]] = {}
    exact_vector_ids_by_query: dict[str, dict[int, list[int]]] = {}
    with conn.cursor() as cur:
        create_schema_and_table(cur, schema_name, dimension)
        insert_vectors(cur, schema_name, docs)
        setup = build_index(cur, schema_name, lists, probes_values[0])
        for query in queries:
            distances = fetch_all_distances(cur, schema_name, query.query_vector)
            exact_vector_by_query[query.name] = distances
            exact_vector_ids_by_query[query.name] = {
                candidate_k: exact_vector_ids(distances, candidate_k)
                for candidate_k in candidate_ks
            }
            exact_by_query[query.name] = (
                sensitivity.rabitq8_result_from_distances(
                    docs,
                    query,
                    stats,
                    distances,
                )
            )

        by_probe: dict[str, Any] = {}
        max_candidate_k = max(candidate_ks)
        for probes in probes_values:
            alter_probes(cur, schema_name, probes)
            per_k: dict[int, dict[str, Any]] = {
                candidate_k: {
                    'vector_recall': [],
                    'hybrid_quality': [],
                    'qrels_rankings': [],
                }
                for candidate_k in candidate_ks
            }
            ann_latencies_ms: list[float] = []
            for query in queries:
                ann_ids, elapsed_ms = fetch_ann_ids(
                    cur,
                    schema_name,
                    query.query_vector,
                    max_candidate_k,
                )
                ann_latencies_ms.append(elapsed_ms)
                distances = exact_vector_by_query[query.name]
                exact = exact_by_query[query.name]
                for candidate_k in candidate_ks:
                    exact_ids = (
                        exact_vector_ids_by_query[query.name][candidate_k]
                    )
                    ann_slice = ann_ids[:candidate_k]
                    bm25_ids = (
                        bm25_candidates_by_query[query.name][candidate_k]
                    )
                    quality = candidate_rerank_quality(
                        exact,
                        bm25_ids,
                        ann_slice,
                    )
                    ranked_source_ids = [
                        doc_source_ids[doc_id]
                        for doc_id in quality['returned_ids']
                        if doc_id in doc_source_ids
                    ]
                    per_k[candidate_k]['vector_recall'].append(
                        overlap_ratio(exact_ids, ann_slice)
                    )
                    per_k[candidate_k]['hybrid_quality'].append({
                        'topk_overlap': float(quality['topk_overlap']),
                        'ndcg_at_k': float(quality['ndcg_at_k']),
                        'oracle_miss_count': float(
                            quality['oracle_miss_count']
                        ),
                        'candidate_count': float(quality['candidate_count']),
                    })
                    per_k[candidate_k]['qrels_rankings'].append(
                        ranked_source_ids
                    )

            summarized: dict[str, Any] = {}
            for candidate_k, values in per_k.items():
                qrels_quality = sensitivity.evaluate_rankings(
                    query_source_ids,
                    qrels,
                    values['qrels_rankings'],
                )
                summarized[str(candidate_k)] = {
                    'vector_candidate_recall': mean(
                        values['vector_recall'],
                    ),
                    'hybrid_vs_quantized_exact': summarize_metric_dicts(
                        values['hybrid_quality'],
                    ),
                    'qrels': qrels_quality,
                }
            by_probe[str(probes)] = {
                'ann_latency_ms': oracle.summarize_latencies(
                    ann_latencies_ms,
                ),
                'candidate_windows': summarized,
            }

    return {
        'fixture_dir': str(fixture_dir),
        'metadata': sensitivity.load_metadata(fixture_dir),
        'dataset_name': dataset_name,
        'documents': len(docs),
        'queries': len(queries),
        'setup': setup,
        'dimension': dimension,
        'candidate_ks': candidate_ks,
        'probes': probes_values,
        'by_probe': by_probe,
    }


def main() -> None:
    args = parse_args()
    datasets = split_csv(args.datasets)
    models = split_csv(args.models)
    candidate_ks = parse_int_csv(args.candidate_ks, '--candidate-ks')
    probes_values = parse_int_csv(args.probes, '--probes')

    payload: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'fixture_root': str(args.fixture_root),
        'datasets': datasets,
        'models': models,
        'docs_limit': args.docs_limit,
        'query_limit': args.query_limit,
        'top_k': args.top_k,
        'candidate_ks': candidate_ks,
        'probes': probes_values,
        'lists': args.lists,
        'results': {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with psycopg.connect(args.dsn, autocommit=True) as conn:
            for dataset in datasets:
                payload['results'][dataset] = {}
                for model_slug in models:
                    print(
                        (
                            '[bm25v-rabitq8] start '
                            f'dataset={dataset} model={model_slug} '
                            f'docs={args.docs_limit} '
                            f'queries={args.query_limit}'
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                    started = time.perf_counter()
                    payload['results'][dataset][model_slug] = (
                        evaluate_dataset_model(
                            conn,
                            args.fixture_root,
                            args.beir_dir,
                            dataset,
                            model_slug,
                            args.docs_limit,
                            args.query_limit,
                            args.top_k,
                            candidate_ks,
                            probes_values,
                            args.lists,
                            args.schema,
                        )
                    )
                    elapsed = time.perf_counter() - started
                    print(
                        (
                            '[bm25v-rabitq8] done '
                            f'dataset={dataset} model={model_slug} '
                            f'elapsed={elapsed:.1f}s'
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                    args.output.write_text(
                        json.dumps(payload, indent=2, sort_keys=True) + '\n',
                        encoding='utf-8',
                    )
    finally:
        if not args.keep_schema:
            with psycopg.connect(args.dsn, autocommit=True) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
                            sql.Identifier(args.schema),
                        )
                    )

    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
