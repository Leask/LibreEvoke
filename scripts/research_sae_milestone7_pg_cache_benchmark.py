#!/usr/bin/env python3

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from research_sae_bm25_sae_matrix_report import DEFAULT_DATA_ROOT
from research_sae_common import write_json
from research_sae_milestone2_deep_fusion import base_query_atoms
from research_sae_milestone2_followup_experiments import format_float
from research_sae_milestone4_evidence_payload import (
    EvidencePayload,
    build_payload,
    build_rows_for_dataset,
    limit_bundle_queries,
)
from test_research_sae_block_max_pg_readonly import TempPostgres
from test_research_sae_evidence_atom_pg_generation import register_functions


DEFAULT_OUTPUT_DIR = (
    Path('results') / 'sae' / 'milestone7' / 'pg-generation-cache'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark PostgreSQL EATMH001 parsed generation cache.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--dataset', default='scifact')
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--head-size', type=int, default=16)
    parser.add_argument('--max-queries', type=int, default=50)
    parser.add_argument('--doc-expansion-factor', type=int, default=1)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--library', type=Path)
    parser.add_argument('--schema', default='sae_evidence_atom_pg_cache_bench')
    parser.add_argument(
        '--temp-postgres',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument('--keep-output', action='store_true')
    return parser.parse_args()


def expand_doc_rows(
    rows: list[dict[str, float]],
    doc_ids: list[str],
    factor: int,
) -> tuple[list[dict[str, float]], list[str]]:
    if factor < 1:
        raise ValueError('doc expansion factor must be >= 1')
    if factor == 1:
        return rows, doc_ids

    expanded_rows: list[dict[str, float]] = []
    expanded_doc_ids: list[str] = []
    for copy_index in range(factor):
        suffix = f'#copy{copy_index}'
        for doc_id, row in zip(doc_ids, rows):
            expanded_doc_ids.append(f'{doc_id}{suffix}')
            expanded_rows.append(row)
    return expanded_rows, expanded_doc_ids


def query_rows(
    payload: EvidencePayload,
    bundle: Any,
) -> list[tuple[str, list[int], list[float]]]:
    atom_to_ord = payload.atom_to_ord
    rows: list[tuple[str, list[int], list[float]]] = []
    for query in bundle.queries:
        query_atoms = base_query_atoms(bundle, query)
        terms = sorted(
            (
                atom_to_ord[atom],
                float(weight),
            )
            for atom, weight in query_atoms.items()
            if atom in atom_to_ord and weight != 0.0
        )
        if not terms:
            continue
        rows.append((
            query.record_id,
            [atom_ord for atom_ord, _weight in terms],
            [weight for _atom_ord, weight in terms],
        ))
    return rows


def fetch_direct(
    conn: psycopg.Connection,
    schema: str,
    generation: bytes,
    dims: list[int],
    weights: list[float],
    top_k: int,
) -> list[int]:
    rows = conn.execute(
        sql.SQL(
            """
            SELECT r.doc_ord
            FROM {}.psql_bm25s_evidence_atom_query(
                %s::bytea,
                %s::int4[],
                %s::real[],
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (generation, dims, weights, top_k),
    ).fetchall()
    return [int(row[0]) for row in rows]


def fetch_by_id(
    conn: psycopg.Connection,
    schema: str,
    dims: list[int],
    weights: list[float],
    top_k: int,
) -> list[int]:
    rows = conn.execute(
        sql.SQL(
            """
            SELECT r.doc_ord
            FROM {}.psql_bm25s_evidence_atom_query_by_id(
                'evidence_generations'::regclass,
                %s::text,
                %s::int4[],
                %s::real[],
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        ('bench', dims, weights, top_k),
    ).fetchall()
    return [int(row[0]) for row in rows]


def fetch_by_id_trace(
    conn: psycopg.Connection,
    schema: str,
    dims: list[int],
    weights: list[float],
    top_k: int,
) -> tuple[int, int, int, int, int, int] | None:
    row = conn.execute(
        sql.SQL(
            """
            SELECT
                r.selected_terms,
                r.candidate_docs,
                r.scored_docs,
                r.candidate_postings,
                r.rerank_score_terms,
                r.rerank_doc_terms
            FROM {}.psql_bm25s_evidence_atom_query_by_id(
                'evidence_generations'::regclass,
                %s::text,
                %s::int4[],
                %s::real[],
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            LIMIT 1
            """
        ).format(sql.Identifier(schema)),
        ('bench', dims, weights, top_k),
    ).fetchone()
    if row is None:
        return None
    return tuple(int(value) for value in row)


def trace_summary(
    conn: psycopg.Connection,
    schema: str,
    query_terms: list[tuple[str, list[int], list[float]]],
    top_k: int,
) -> dict[str, float]:
    labels = [
        'selected_terms',
        'candidate_docs',
        'scored_docs',
        'candidate_postings',
        'rerank_score_terms',
        'rerank_doc_terms',
    ]
    totals = {label: 0.0 for label in labels}
    count = 0
    for _query_id, dims, weights in query_terms:
        row = fetch_by_id_trace(conn, schema, dims, weights, top_k)
        if row is None:
            continue
        for label, value in zip(labels, row):
            totals[label] += float(value)
        count += 1
    if count == 0:
        return {label: 0.0 for label in labels}
    return {
        label: value / count
        for label, value in totals.items()
    }


def clear_cache(conn: psycopg.Connection, schema: str) -> None:
    conn.execute(
        sql.SQL('SELECT {}.psql_bm25s_sae_generation_cache_clear()')
        .format(sql.Identifier(schema))
    )


def cache_state(conn: psycopg.Connection, schema: str) -> list[tuple]:
    return conn.execute(
        sql.SQL(
            """
            SELECT generation_id, payload_kind, hits, memory_bytes, doc_count
            FROM {}.psql_bm25s_sae_generation_cache_state()
            ORDER BY generation_id, payload_kind
            """
        ).format(sql.Identifier(schema))
    ).fetchall()


def time_queries(
    label: str,
    query_terms: list[tuple[str, list[int], list[float]]],
    runner: Any,
) -> dict[str, float]:
    started = time.perf_counter()
    checksum = 0
    for _query_id, dims, weights in query_terms:
        rows = runner(dims, weights)
        checksum += sum(rows[:10])
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    calls = len(query_terms)
    return {
        'label': label,
        'calls': float(calls),
        'total_ms': elapsed_ms,
        'mean_ms': elapsed_ms / max(1, calls),
        'checksum': float(checksum),
    }


def render_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE Milestone 7 PostgreSQL Generation Cache Results',
        '',
        '## Configuration',
        '',
        f"- `dataset`: `{summary['config']['dataset']}`",
        f"- `queries`: `{summary['config']['queries']}`",
        f"- `head_size`: `{summary['config']['head_size']}`",
        f"- `doc_expansion_factor`: "
        f"`{summary['config']['doc_expansion_factor']}`",
        f"- `docs`: `{summary['config']['docs']}`",
        f"- `payload_bytes`: `{summary['config']['payload_bytes']}`",
        '',
        '## Query Timing',
        '',
        '| Path | Calls | Mean ms | Total ms |',
        '| --- | ---: | ---: | ---: |',
    ]
    for row in summary['timings']:
        lines.append(
            f"| `{row['label']}` | "
            f"{int(row['calls'])} | "
            f"{format_float(row['mean_ms'])} | "
            f"{format_float(row['total_ms'])} |"
        )
    lines.extend([
        '',
        '## Trace Means',
        '',
        '| Counter | Mean |',
        '| --- | ---: |',
    ])
    for key, value in summary.get('trace_means', {}).items():
        lines.append(f"| `{key}` | {format_float(float(value))} |")
    lines.extend([
        '',
        '## Cache State',
        '',
        '```text',
        str(summary['cache_state']),
        '```',
        '',
        '## Parity',
        '',
        f"- `direct_vs_cached_exact`: `{summary['direct_vs_cached_exact']}`",
        f"- `cold_vs_cached_exact`: `{summary['cold_vs_cached_exact']}`",
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def run_benchmark(base: Path, repo_root: Path, args: argparse.Namespace, dsn: str) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload_path = base / 'evidence_head.bin'
    bundle, rows, _config = build_rows_for_dataset(args.dataset, args)
    rows, doc_ids = expand_doc_rows(
        rows,
        bundle.doc_ids,
        args.doc_expansion_factor,
    )
    query_bundle = limit_bundle_queries(bundle, args.max_queries)
    payload = build_payload(
        rows=rows,
        doc_ids=doc_ids,
        head_size=args.head_size,
    )
    payload.write(payload_path)
    generation = payload_path.read_bytes()
    terms = query_rows(payload, query_bundle)
    library = args.library or repo_root / 'psql_bm25s.dylib'
    if not library.exists():
        raise SystemExit(f'extension library does not exist: {library}')

    with psycopg.connect(dsn, autocommit=True) as conn:
        register_functions(conn, args.schema, library.resolve())
        conn.execute(
            sql.SQL('SET search_path TO {}, pg_temp').format(
                sql.Identifier(args.schema),
            )
        )
        conn.execute(
            sql.SQL('SELECT {}.psql_bm25s_sae_generation_create_table(%s, %s)')
            .format(sql.Identifier(args.schema)),
            (args.schema, 'evidence_generations'),
        )
        conn.execute(
            sql.SQL(
                'SELECT {}.psql_bm25s_sae_generation_upsert('
                '%s::regclass, %s, %s, %s::jsonb)'
            ).format(sql.Identifier(args.schema)),
            (
                f'{args.schema}.evidence_generations',
                'bench',
                generation,
                '{"purpose": "cache-benchmark"}',
            ),
        )

        direct_expected = [
            fetch_direct(conn, args.schema, generation, dims, weights, args.top_k)
            for _query_id, dims, weights in terms
        ]
        clear_cache(conn, args.schema)
        cold_expected = []
        cold_started = time.perf_counter()
        for _query_id, dims, weights in terms:
            clear_cache(conn, args.schema)
            cold_expected.append(
                fetch_by_id(conn, args.schema, dims, weights, args.top_k)
            )
        cold_elapsed = (time.perf_counter() - cold_started) * 1000.0
        clear_cache(conn, args.schema)
        if terms:
            _query_id, dims, weights = terms[0]
            fetch_by_id(conn, args.schema, dims, weights, args.top_k)
        cached_timing = time_queries(
            'by_id_cached',
            terms,
            lambda dims, weights: fetch_by_id(
                conn,
                args.schema,
                dims,
                weights,
                args.top_k,
            ),
        )
        cached_expected = [
            fetch_by_id(conn, args.schema, dims, weights, args.top_k)
            for _query_id, dims, weights in terms
        ]
        direct_timing = time_queries(
            'direct_bytea',
            terms,
            lambda dims, weights: fetch_direct(
                conn,
                args.schema,
                generation,
                dims,
                weights,
                args.top_k,
            ),
        )
        cold_timing = {
            'label': 'by_id_cold_clear_each',
            'calls': float(len(terms)),
            'total_ms': cold_elapsed,
            'mean_ms': cold_elapsed / max(1, len(terms)),
            'checksum': float(sum(sum(rows[:10]) for rows in cold_expected)),
        }
        final_cache_state = cache_state(conn, args.schema)
        final_trace_summary = trace_summary(
            conn,
            args.schema,
            terms,
            args.top_k,
        )

    summary = {
        'config': {
            'dataset': args.dataset,
            'queries': len(terms),
            'head_size': args.head_size,
            'doc_expansion_factor': args.doc_expansion_factor,
            'docs': len(doc_ids),
            'payload_bytes': len(generation),
        },
        'timings': [direct_timing, cold_timing, cached_timing],
        'trace_means': final_trace_summary,
        'direct_vs_cached_exact': direct_expected == cached_expected,
        'cold_vs_cached_exact': cold_expected == cached_expected,
        'cache_state': [
            tuple(row)
            for row in final_cache_state
        ],
    }
    write_json(args.output_dir / 'milestone7_pg_generation_cache.json', summary)
    render_markdown(summary, args.output_dir / 'summary.md')
    return summary


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.keep_output:
        base = Path(tempfile.mkdtemp(prefix='sae_pg_cache_bench_'))
        print(f'keeping benchmark output in {base}')
        temp_pg = TempPostgres(base) if args.temp_postgres else None
        try:
            if temp_pg is not None:
                temp_pg.start()
            summary = run_benchmark(
                base,
                repo_root,
                args,
                temp_pg.dsn if temp_pg else args.dsn,
            )
        finally:
            if temp_pg is not None:
                temp_pg.stop()
    else:
        with tempfile.TemporaryDirectory(prefix='sae_pg_cache_bench_') as tmp:
            base = Path(tmp)
            temp_pg = TempPostgres(base) if args.temp_postgres else None
            try:
                if temp_pg is not None:
                    temp_pg.start()
                summary = run_benchmark(
                    base,
                    repo_root,
                    args,
                    temp_pg.dsn if temp_pg else args.dsn,
                )
            finally:
                if temp_pg is not None:
                    temp_pg.stop()
    print(f"wrote PostgreSQL cache benchmark -> {args.output_dir}")
    print(summary['timings'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
