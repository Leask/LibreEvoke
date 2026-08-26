#!/usr/bin/env python3
"""Benchmark the bounded essential-term semantic BMP executor."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import time
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import psycopg
from psycopg import sql

from benchmark_page_native_block_cost import expand_query
from ii42_test_support import create_short_socket_root, extension_control_root
from test_convergent_sae_lifecycle_smoke import (
    configure_cluster,
    connect,
    is_converged,
    pg_config_value,
    reserve_port,
    run,
    semantic_accelerator_is_ready,
    start_cluster,
    stop_cluster,
)


DEFAULT_PG_BIN = Path('/opt/homebrew/opt/postgresql@18/bin')
DEFAULT_MODEL_PATH = Path(
    '/opt/homebrew/share/postgresql@18/ii42/models/default'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--qrels', type=Path)
    parser.add_argument('--document-limit', type=int, default=5_000)
    parser.add_argument('--query-limit', type=int, default=25)
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument(
        '--essential-terms',
        type=int,
        action='append',
        default=None,
    )
    parser.add_argument(
        '--exact-only',
        action='store_true',
        help='Evaluate only the exact native route for index-profile A/B.',
    )
    parser.add_argument(
        '--product-route',
        action='store_true',
        help=(
            'Allow the current semantic accelerator instead of forcing the '
            'page-native exact route.'
        ),
    )
    parser.add_argument(
        '--boundary-budget-ratio',
        type=float,
        action='append',
        default=None,
    )
    parser.add_argument('--pg-bin', type=Path, default=DEFAULT_PG_BIN)
    parser.add_argument('--extension-libdir', type=Path, required=True)
    parser.add_argument('--extension-control-dir', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--runtime-max-batch-size', type=int, default=32)
    parser.add_argument(
        '--runtime-accelerator',
        action='append',
        default=[],
        help='Remote document runtime URL; may be repeated.',
    )
    parser.add_argument(
        '--runtime-accelerator-weight',
        type=int,
        default=1,
    )
    parser.add_argument(
        '--runtime-document-pipeline-depth',
        type=int,
        default=16,
    )
    parser.add_argument(
        '--build-alpha-mass',
        type=float,
        default=1.0,
        help=(
            'Hidden index-time semantic document alpha-mass profile used '
            'only by this isolated benchmark.'
        ),
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--keep-cluster', action='store_true')
    return parser.parse_args()


def percentile(values: Iterable[float], ratio: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = math.ceil(len(ordered) * ratio) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def load_jsonl(
    path: Path,
    limit: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}: expected JSON object rows')
            rows.append(row)
            if len(rows) >= limit:
                break
    return rows


def row_text(
    row: dict[str, Any],
    *,
    allow_empty: bool = False,
) -> str:
    value = row.get('text')
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError('corpus row has no non-empty text')
    return value


def row_id(row: dict[str, Any]) -> str:
    value = row.get('id')
    if not isinstance(value, str) or not value:
        raise ValueError('corpus row has no id')
    return value


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / 'manifest.json').read_text())
    runtime_output = manifest.get('runtime_output')
    if not isinstance(runtime_output, dict):
        raise ValueError('model manifest has no runtime_output')
    return manifest


def setup_database(
    connection: psycopg.Connection[Any],
    model_path: Path,
    documents: list[dict[str, Any]],
) -> list[str]:
    with connection.cursor() as cursor:
        cursor.execute('CREATE EXTENSION ii42')
        cursor.execute('CREATE SCHEMA bench')
        cursor.execute(
            'CREATE TABLE bench.docs ('
            'external_id text PRIMARY KEY, body text NOT NULL)'
        )
        with cursor.copy(
            'COPY bench.docs (external_id, body) FROM STDIN'
        ) as copy:
            for row in documents:
                copy.write_row((
                    row_id(row),
                    row_text(row, allow_empty=True),
                ))
        cursor.execute(sql.SQL(
            'CREATE INDEX docs_idx ON bench.docs USING ii42 (body) '
            'WITH (sae = true, auto_preload = 0, model_path = {})'
        ).format(sql.Literal(str(model_path.resolve()))))
        cursor.execute(
            'CREATE FUNCTION bench.test_query_topk('
            'regclass, int4[], real[], int4, boolean) RETURNS jsonb '
            "AS '$libdir/ii42', 'ii42_test_query_page_native_topk' "
            'LANGUAGE C STRICT'
        )
        cursor.execute('SELECT external_id FROM bench.docs ORDER BY ctid')
        return [str(row[0]) for row in cursor.fetchall()]


def fetch_status(connection: psycopg.Connection[Any]) -> dict[str, Any]:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT ii42_index_status('bench.docs_idx'::regclass)"
        )
        row = cursor.fetchone()
    if row is None or not isinstance(row[0], dict):
        raise RuntimeError('ii42_index_status returned no object')
    return row[0]


def wait_until_converged(
    connection: psycopg.Connection[Any],
    expected_docs: int,
    timeout_seconds: float = 1_800.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_phase = ''
    while time.monotonic() < deadline:
        status = fetch_status(connection)
        if (
            is_converged(status)
            and semantic_accelerator_is_ready(status)
            and int(status['generation']['docs']) == expected_docs
        ):
            return status
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT ii42_index_maintain('bench.docs_idx'::regclass)"
            )
            row = cursor.fetchone()
        phase = str(row[0]) if row is not None else 'no_result'
        if phase != last_phase:
            print(phase, flush=True)
            last_phase = phase
        time.sleep(0.05)
    raise TimeoutError('semantic index did not converge before timeout')


def index_size_bytes(
    connection: psycopg.Connection[Any],
) -> int:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT pg_relation_size('bench.docs_idx'::regclass)"
        )
        row = cursor.fetchone()
    if row is None:
        raise RuntimeError('could not read benchmark index size')
    return int(row[0])


def encode_queries(
    connection: psycopg.Connection[Any],
    queries: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    runtime_output = manifest['runtime_output']
    lexical_dims = int(runtime_output['lexical_dims'])
    semantic_dims = int(runtime_output['semantic_dims'])
    encoded_queries: list[dict[str, Any]] = []
    with connection.cursor() as cursor:
        for query in queries:
            text = row_text(query)
            cursor.execute(
                "SELECT ii42_encode_text_internal("
                "'bench.docs_idx'::regclass, %s)",
                (text,),
            )
            encoded = cursor.fetchone()[0]
            ids, weights = expand_query(
                encoded,
                lexical_dims,
                semantic_dims,
                1,
            )
            encoded_queries.append(
                {
                    'id': row_id(query),
                    'text': text,
                    'ids': ids,
                    'weights': weights,
                }
            )
    return encoded_queries


def set_route(
    cursor: psycopg.Cursor[Any],
    essential_terms: int,
    boundary_budget_ratio: float,
    product_route: bool,
) -> None:
    settings = {
        'ii42.test_disable_semantic_accelerator': (
            'off' if product_route else 'on'
        ),
        'ii42.test_query_max_df_ratio': '1',
        'ii42.test_query_semantic_error_budget_ratio': '0',
        'ii42.test_query_semantic_impact_floor_ratio': '0',
        'ii42.test_query_semantic_essential_terms': str(essential_terms),
        'ii42.test_query_semantic_essential_boundary_budget_ratio': (
            str(boundary_budget_ratio)
        ),
        'ii42.test_disable_semantic_bmp': (
            'on' if essential_terms == 0 else 'off'
        ),
        'ii42.test_force_semantic_bmp': (
            'off' if essential_terms == 0 else 'on'
        ),
    }
    for name, value in settings.items():
        cursor.execute('SELECT set_config(%s, %s, false)', (name, value))


def route_key(essential_terms: int, boundary_budget_ratio: float) -> str:
    if essential_terms == 0:
        return 'exact'
    return f'n{essential_terms}-b{boundary_budget_ratio:g}'


def query_once(
    cursor: psycopg.Cursor[Any],
    query: dict[str, Any],
    k: int,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    cursor.execute(
        'SELECT bench.test_query_topk('
        "'bench.docs_idx'::regclass, %s::int4[], %s::real[], %s, true)",
        (query['ids'], query['weights'], k),
    )
    stats = cursor.fetchone()[0]
    elapsed_ms = (time.perf_counter() - started) * 1_000.0
    if not isinstance(stats, dict):
        raise RuntimeError('query probe returned no object')
    return stats, elapsed_ms


def overlap(left: list[int], right: list[int], k: int) -> float:
    left_set = set(left[:k])
    right_set = set(right[:k])
    if not left_set:
        return 1.0 if not right_set else 0.0
    return len(left_set & right_set) / len(left_set)


def score_error(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> tuple[float, float]:
    baseline_scores = dict(zip(
        baseline['page_native_doc_ids'],
        baseline['page_native_scores'],
        strict=True,
    ))
    errors = [
        abs(float(score) - float(baseline_scores[doc_id]))
        for doc_id, score in zip(
            candidate['page_native_doc_ids'],
            candidate['page_native_scores'],
            strict=True,
        )
        if doc_id in baseline_scores
    ]
    if not errors:
        return 0.0, 0.0
    return statistics.mean(errors), max(errors)


def retrieval_metrics(
    doc_ids: list[str],
    relevant: dict[str, float],
) -> dict[str, float]:
    positive = {doc_id for doc_id, score in relevant.items() if score > 0}
    if not positive:
        return {
            'recall_100': 0.0,
            'map_100': 0.0,
            'mrr_20': 0.0,
            'ndcg_10': 0.0,
        }
    recall = len(set(doc_ids[:100]) & positive) / len(positive)
    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(doc_ids[:20], 1):
        if doc_id in positive:
            reciprocal_rank = 1.0 / rank
            break
    relevant_seen = 0
    average_precision = 0.0
    for rank, doc_id in enumerate(doc_ids[:100], 1):
        if doc_id in positive:
            relevant_seen += 1
            average_precision += relevant_seen / rank
    average_precision /= min(len(positive), 100)
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(doc_ids[:10], 1)
        if doc_id in positive
    )
    ideal = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(10, len(positive)) + 1)
    )
    return {
        'recall_100': recall,
        'map_100': average_precision,
        'mrr_20': reciprocal_rank,
        'ndcg_10': dcg / ideal if ideal else 0.0,
    }


def mean_integer_stat(
    rows: list[dict[str, Any]],
    name: str,
) -> float:
    return statistics.mean(int(row['stats'][name]) for row in rows)


def evaluate(
    connection: psycopg.Connection[Any],
    queries: list[dict[str, Any]],
    document_ids: list[str],
    qrels: dict[str, dict[str, float]],
    essential_terms: list[int],
    boundary_budget_ratios: list[float],
    k: int,
    repetitions: int,
    exact_only: bool,
    product_route: bool,
) -> dict[str, Any]:
    route_specs = [(0, 0.0)]
    if not exact_only:
        route_specs.extend(product(
            essential_terms,
            boundary_budget_ratios,
        ))
    per_route: dict[str, list[dict[str, Any]]] = {
        route_key(terms, budget): [] for terms, budget in route_specs
    }
    with connection.cursor() as cursor:
        for query in queries:
            route_stats: dict[str, dict[str, Any]] = {}
            route_latencies: dict[str, list[float]] = {}
            for terms, budget in route_specs:
                key = route_key(terms, budget)
                set_route(cursor, terms, budget, product_route)
                query_once(cursor, query, k)
                samples: list[float] = []
                stats: dict[str, Any] | None = None
                for _ in range(repetitions):
                    stats, elapsed_ms = query_once(cursor, query, k)
                    samples.append(elapsed_ms)
                assert stats is not None
                route_stats[key] = stats
                route_latencies[key] = samples

            baseline = route_stats['exact']
            baseline_postings = (
                int(baseline['semantic_bmp_postings_examined'])
                + int(baseline['postings_examined'])
            )
            baseline_latency = statistics.median(route_latencies['exact'])
            for terms, budget in route_specs:
                key = route_key(terms, budget)
                stats = route_stats[key]
                candidate_postings = (
                    int(stats['semantic_bmp_postings_examined'])
                    + int(stats['postings_examined'])
                )
                candidate_latency = statistics.median(
                    route_latencies[key]
                )
                slots = [int(value) for value in stats['page_native_doc_ids']]
                external_ids = [document_ids[slot] for slot in slots]
                relevant = qrels.get(query['id'], {})
                mean_error, max_error = score_error(baseline, stats)
                per_route[key].append(
                    {
                        'essential_terms': terms,
                        'boundary_budget_ratio': budget,
                        'query_id': query['id'],
                        'query_text': query['text'],
                        'doc_ids': external_ids,
                        'o10': overlap(
                            baseline['page_native_doc_ids'],
                            stats['page_native_doc_ids'],
                            10,
                        ),
                        'o100': overlap(
                            baseline['page_native_doc_ids'],
                            stats['page_native_doc_ids'],
                            min(100, k),
                        ),
                        'score_mean_absolute_error': mean_error,
                        'score_max_absolute_error': max_error,
                        'retrieval': retrieval_metrics(external_ids, relevant),
                        'latency_ms': route_latencies[key],
                        'latency_fraction': (
                            candidate_latency / baseline_latency
                            if baseline_latency > 0.0
                            else 0.0
                        ),
                        'posting_fraction': (
                            candidate_postings / baseline_postings
                            if baseline_postings > 0
                            else 0.0
                        ),
                        'stats': stats,
                    }
                )

    summaries: dict[str, Any] = {}
    for key, rows in per_route.items():
        latencies = [value for row in rows for value in row['latency_ms']]
        postings = [
            int(row['stats']['semantic_bmp_postings_examined'])
            + int(row['stats']['postings_examined'])
            for row in rows
        ]
        summaries[key] = {
            'essential_terms': rows[0]['essential_terms'],
            'boundary_budget_ratio': rows[0]['boundary_budget_ratio'],
            'query_count': len(rows),
            'o10_mean': statistics.mean(row['o10'] for row in rows),
            'o10_min': min(row['o10'] for row in rows),
            'o100_mean': statistics.mean(row['o100'] for row in rows),
            'o100_min': min(row['o100'] for row in rows),
            'score_mean_absolute_error': statistics.mean(
                row['score_mean_absolute_error'] for row in rows
            ),
            'score_max_absolute_error': max(
                row['score_max_absolute_error'] for row in rows
            ),
            'recall_100': statistics.mean(
                row['retrieval']['recall_100'] for row in rows
            ),
            'map_100': statistics.mean(
                row['retrieval']['map_100'] for row in rows
            ),
            'mrr_20': statistics.mean(
                row['retrieval']['mrr_20'] for row in rows
            ),
            'ndcg_10': statistics.mean(
                row['retrieval']['ndcg_10'] for row in rows
            ),
            'latency_p50_ms': statistics.median(latencies),
            'latency_p95_ms': percentile(latencies, 0.95),
            'postings_mean': statistics.mean(postings),
            'posting_fraction_mean': statistics.mean(
                row['posting_fraction'] for row in rows
            ),
            'latency_fraction_mean': statistics.mean(
                row['latency_fraction'] for row in rows
            ),
            'essential_postings_mean': statistics.mean(
                int(row['stats']['semantic_bmp_essential_postings_examined'])
                for row in rows
            ),
            'candidate_blocks_mean': statistics.mean(
                int(row['stats']['semantic_bmp_essential_candidate_blocks'])
                for row in rows
            ),
            'route_activation_rate': statistics.mean(
                1.0
                if row['stats']['semantic_bmp_essential_query_path']
                else 0.0
                for row in rows
            ),
            'active_posting_fraction_mean': statistics.mean(
                row['posting_fraction']
                for row in rows
                if row['stats']['semantic_bmp_essential_query_path']
            ) if any(
                row['stats']['semantic_bmp_essential_query_path']
                for row in rows
            ) else 0.0,
            'active_latency_fraction_mean': statistics.mean(
                row['latency_fraction']
                for row in rows
                if row['stats']['semantic_bmp_essential_query_path']
            ) if any(
                row['stats']['semantic_bmp_essential_query_path']
                for row in rows
            ) else 0.0,
            'accelerator_activation_rate': statistics.mean(
                1.0 if row['stats']['semantic_accelerator_query_path'] else 0.0
                for row in rows
            ),
            'accelerator_clusters_opened_mean': mean_integer_stat(
                rows,
                'accelerator_clusters_opened',
            ),
            'accelerator_document_refs_examined_mean': mean_integer_stat(
                rows,
                'accelerator_document_refs_examined',
            ),
            'accelerator_documents_scored_mean': mean_integer_stat(
                rows,
                'accelerator_documents_scored',
            ),
            'accelerator_forward_bytes_mean': mean_integer_stat(
                rows,
                'accelerator_forward_bytes',
            ),
            'accelerator_owned_index_bytes_mean': mean_integer_stat(
                rows,
                'accelerator_owned_index_bytes',
            ),
        }
    return {'summary': summaries, 'queries': per_route}


def main() -> int:
    args = parse_args()
    if args.document_limit <= 0 or args.query_limit <= 0:
        raise SystemExit('document and query limits must be positive')
    if args.k <= 0 or args.repetitions <= 0:
        raise SystemExit('k and repetitions must be positive')
    if args.runtime_max_batch_size <= 0:
        raise SystemExit('runtime max batch size must be positive')
    if args.runtime_accelerator_weight <= 0:
        raise SystemExit('runtime accelerator weight must be positive')
    if args.runtime_document_pipeline_depth <= 0:
        raise SystemExit('runtime document pipeline depth must be positive')
    if args.build_alpha_mass <= 0.0 or args.build_alpha_mass > 1.0:
        raise SystemExit('build alpha mass must be in (0, 1]')
    if args.product_route and not args.exact_only:
        raise SystemExit('product route requires exact-only evaluation')
    essential_terms = args.essential_terms or [24, 32, 48, 56]
    boundary_budget_ratios = args.boundary_budget_ratio or [0.0]
    if any(value <= 0 for value in essential_terms):
        raise SystemExit('essential term counts must be positive')
    if any(value < 0.0 or value > 1.0 for value in boundary_budget_ratios):
        raise SystemExit('boundary budget ratios must be in [0, 1]')
    boundary_budget_ratios = list(dict.fromkeys(
        [0.0, *boundary_budget_ratios]
    ))

    documents = load_jsonl(args.documents, args.document_limit)
    queries = load_jsonl(args.queries, args.query_limit)
    qrels = (
        json.loads(args.qrels.read_text())
        if args.qrels is not None
        else {}
    )
    manifest = load_manifest(args.model_path)
    extension_libdir = args.extension_libdir.resolve()
    control_dir = extension_control_root(args.extension_control_dir)
    pg_bin = args.pg_bin.resolve()
    root = create_short_socket_root('ii42-essential-')
    data_dir = root / 'data'
    socket_dir = root / 's'
    log_path = root / 'postgres.log'
    socket_dir.mkdir()
    port = reserve_port()
    started = False
    connection: psycopg.Connection[Any] | None = None
    try:
        run([
            str(pg_bin / 'initdb'),
            '-D',
            str(data_dir),
            '-A',
            'trust',
            '-U',
            'postgres',
        ])
        configure_cluster(
            data_dir,
            socket_dir,
            port,
            extension_libdir=extension_libdir,
            system_libdir=pg_config_value(pg_bin, '--pkglibdir'),
            extension_control_dir=control_dir,
            system_sharedir=pg_config_value(pg_bin, '--sharedir'),
        )
        with (data_dir / 'postgresql.conf').open(
            'a',
            encoding='utf-8',
        ) as config:
            accelerators = json.dumps([
                {
                    'url': url,
                    'weight': args.runtime_accelerator_weight,
                    'max_batch_size': args.runtime_max_batch_size,
                }
                for url in args.runtime_accelerator
            ], separators=(',', ':'))
            accelerators = accelerators.replace("'", "''")
            config.write(
                'ii42.runtime_max_batch_size = '
                f'{args.runtime_max_batch_size}\n'
            )
            config.write(
                'ii42.runtime_document_pipeline_depth = '
                f'{args.runtime_document_pipeline_depth}\n'
            )
            config.write(
                "ii42.runtime_accelerators = '"
                f"{accelerators}'\n"
            )
            config.write(
                'ii42.test_build_semantic_document_alpha_mass = '
                f'{args.build_alpha_mass}\n'
            )
        start_cluster(pg_bin / 'pg_ctl', data_dir, log_path)
        started = True
        connection = connect(socket_dir, port)
        build_started = time.monotonic()
        document_ids = setup_database(
            connection,
            args.model_path,
            documents,
        )
        status = wait_until_converged(connection, len(documents))
        build_seconds = time.monotonic() - build_started
        built_index_size_bytes = index_size_bytes(connection)
        encoded_queries = encode_queries(connection, queries, manifest)
        results = evaluate(
            connection,
            encoded_queries,
            document_ids,
            qrels,
            essential_terms,
            boundary_budget_ratios,
            min(args.k, len(documents)),
            args.repetitions,
            args.exact_only,
            args.product_route,
        )
        output = {
            'document_count': len(documents),
            'query_count': len(encoded_queries),
            'k': min(args.k, len(documents)),
            'repetitions': args.repetitions,
            'essential_terms': essential_terms,
            'exact_only': args.exact_only,
            'product_route': args.product_route,
            'boundary_budget_ratios': boundary_budget_ratios,
            'build_alpha_mass': args.build_alpha_mass,
            'build_seconds': build_seconds,
            'index_size_bytes': built_index_size_bytes,
            'runtime_accelerator_count': len(args.runtime_accelerator),
            'runtime_accelerator_weight': args.runtime_accelerator_weight,
            'runtime_document_pipeline_depth': (
                args.runtime_document_pipeline_depth
            ),
            'index_status': status,
            **results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(output, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        print(json.dumps(output['summary'], indent=2, sort_keys=True))
        return 0
    finally:
        if connection is not None:
            connection.close()
        if started and not args.keep_cluster:
            stop_cluster(pg_bin / 'pg_ctl', data_dir)
        if not args.keep_cluster:
            shutil.rmtree(root, ignore_errors=True)
        else:
            print(f'kept isolated cluster at {root}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
