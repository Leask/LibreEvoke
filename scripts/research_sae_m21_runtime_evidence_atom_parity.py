#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import psycopg
from psycopg import sql

from research_sae_common import write_json
from research_sae_milestone2_deep_fusion import (
    QueryAtoms,
    base_query_atoms,
    evaluate_run,
)
from research_sae_milestone2_followup_experiments import format_float
from research_sae_milestone4_evidence_payload import (
    COMPACT_MAGIC,
    EvidencePayload,
    MAGIC,
    build_payload,
    build_rows_for_dataset,
    limit_bundle_queries,
    payload_summary,
    prune_doc_rows,
    run_payload_queries,
    write_query_file,
)
from research_sae_milestone5_evidence_c_reader import (
    compile_reader,
    run_reader,
)
from test_research_sae_block_max_pg_readonly import TempPostgres
from test_research_sae_evidence_atom_pg_generation import register_functions


DEFAULT_DATA_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_beir15_shared'
)
DEFAULT_DATASETS = [
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
]
DEFAULT_OUTPUT_DIR = (
    Path('results') / 'sae' / 'm21' / 'runtime-evidence-atom-parity'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Compare Python, standalone C, and PostgreSQL by-id runtime '
            'query_atoms[] execution for EATMH001/EATMH002 payloads.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='shared_sae_8192_64')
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
    parser.add_argument('--head-sizes', default='16')
    parser.add_argument('--doc-row-budgets', default='128')
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--strategies', default='scan')
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--library', type=Path)
    parser.add_argument('--schema', default='sae_m21_runtime_parity')
    parser.add_argument('--temp-postgres', action='store_true')
    parser.add_argument('--skip-pg', action='store_true')
    parser.add_argument('--score-tolerance', type=float, default=1.0e-4)
    parser.add_argument('--tie-tolerance', type=float, default=1.0e-5)
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one integer')
    return rows


def parse_optional_int_csv(value: str) -> list[int]:
    if not value.strip():
        return []
    return parse_int_csv(value)


def parse_str_csv(value: str) -> list[str]:
    rows = [part.strip() for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one strategy')
    return rows


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def query_terms(
    *,
    payload: EvidencePayload,
    query_atoms: QueryAtoms,
) -> tuple[list[int], list[float]]:
    atom_to_ord = payload.atom_to_ord
    terms = sorted(
        (
            atom_to_ord[atom],
            float(weight),
        )
        for atom, weight in query_atoms.items()
        if atom in atom_to_ord and weight != 0.0
    )
    return [atom for atom, _weight in terms], [weight for _atom, weight in terms]


def doc_ord_rows(
    *,
    payload: EvidencePayload,
    ranking: list[tuple[str, float]],
) -> list[tuple[int, float]]:
    doc_ord_by_id = {
        doc_id: doc_ord
        for doc_ord, doc_id in enumerate(payload.doc_ids)
    }
    return [
        (doc_ord_by_id[doc_id], float(score))
        for doc_id, score in ranking
    ]


def compare_rows(
    *,
    expected: list[tuple[int, float]],
    actual: list[tuple[int, float]],
    score_tolerance: float,
    tie_tolerance: float,
) -> dict[str, Any]:
    expected_docs = [doc_ord for doc_ord, _score in expected]
    actual_docs = [doc_ord for doc_ord, _score in actual]
    max_score_delta = 0.0
    expected_scores = dict(expected)
    actual_scores = dict(actual)

    for doc_ord in set(expected_scores) & set(actual_scores):
        max_score_delta = max(
            max_score_delta,
            abs(expected_scores[doc_ord] - actual_scores[doc_ord]),
        )

    strict = expected_docs == actual_docs and max_score_delta <= score_tolerance
    tie_ok = strict
    max_order_tie_gap = 0.0
    if not strict and set(expected_docs) == set(actual_docs):
        for expected_doc, actual_doc in zip(expected_docs, actual_docs):
            if expected_doc == actual_doc:
                continue
            if expected_doc not in expected_scores or actual_doc not in expected_scores:
                max_order_tie_gap = float('inf')
                break
            if expected_doc not in actual_scores or actual_doc not in actual_scores:
                max_order_tie_gap = float('inf')
                break
            max_order_tie_gap = max(
                max_order_tie_gap,
                abs(expected_scores[expected_doc] - expected_scores[actual_doc]),
                abs(actual_scores[expected_doc] - actual_scores[actual_doc]),
            )
        tie_ok = max_order_tie_gap <= tie_tolerance

    return {
        'strict': strict,
        'tie_tolerated': tie_ok,
        'max_score_delta': max_score_delta,
        'max_order_tie_gap': max_order_tie_gap,
    }


def setup_pg(
    *,
    conn: psycopg.Connection,
    schema: str,
    library: Path,
) -> None:
    register_functions(conn, schema, library)
    conn.execute(
        sql.SQL('SET search_path TO {}, pg_temp').format(
            sql.Identifier(schema),
        )
    )
    conn.execute(
        sql.SQL('SELECT {}.psql_bm25s_sae_generation_create_table(%s, %s)')
        .format(sql.Identifier(schema)),
        (schema, 'evidence_generations'),
    )


def cache_state(
    *,
    conn: psycopg.Connection,
    schema: str,
    generation_id: str,
) -> dict[str, Any]:
    rows = conn.execute(
        sql.SQL(
            """
            SELECT generation_id, payload_kind, hits, memory_bytes, doc_count
            FROM {}.psql_bm25s_sae_generation_cache_state()
            WHERE generation_id = %s
            ORDER BY payload_kind
            """
        ).format(sql.Identifier(schema)),
        (generation_id,),
    ).fetchall()
    return {
        'cache_rows': len(rows),
        'hits': sum(int(row[2]) for row in rows),
        'memory_bytes': sum(int(row[3]) for row in rows),
        'doc_count': max((int(row[4]) for row in rows), default=0),
        'payload_kinds': [str(row[1]) for row in rows],
    }


def query_pg_by_id(
    *,
    conn: psycopg.Connection,
    schema: str,
    generation_regclass: str,
    generation_id: str,
    dims: list[int],
    weights: list[float],
    top_k: int,
) -> tuple[list[tuple[int, float]], dict[str, float]]:
    started = time.perf_counter()
    rows = conn.execute(
        sql.SQL(
            """
            SELECT
                r.doc_ord,
                r.score,
                r.candidate_docs,
                r.scored_docs,
                r.candidate_postings,
                r.rerank_doc_terms,
                r.rerank_score_terms,
                r.memory_bytes
            FROM {}.psql_bm25s_evidence_atom_query_by_id(
                %s::regclass,
                %s::text,
                %s::int4[],
                %s::real[],
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (generation_regclass, generation_id, dims, weights, top_k),
    ).fetchall()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    diagnostics = {
        'ms': elapsed_ms,
        'candidate_docs': float(rows[0][2]) if rows else 0.0,
        'scored_docs': float(rows[0][3]) if rows else 0.0,
        'candidate_postings': float(rows[0][4]) if rows else 0.0,
        'rerank_doc_terms': float(rows[0][5]) if rows else 0.0,
        'rerank_score_terms': float(rows[0][6]) if rows else 0.0,
        'memory_bytes': float(rows[0][7]) if rows else 0.0,
    }
    ranking = [
        (int(row[0]), float(row[1]))
        for row in rows
    ]
    return ranking, diagnostics


def run_pg_payload(
    *,
    conn: psycopg.Connection,
    schema: str,
    generation_id: str,
    payload: EvidencePayload,
    generation: bytes,
    bundle: Any,
    python_rankings: dict[str, list[tuple[str, float]]],
    top_k: int,
    score_tolerance: float,
    tie_tolerance: float,
) -> dict[str, Any]:
    generation_regclass = f'{schema}.evidence_generations'
    conn.execute(
        sql.SQL(
            'SELECT {}.psql_bm25s_sae_generation_upsert('
            '%s::regclass, %s, %s, %s::jsonb)'
        ).format(sql.Identifier(schema)),
        (
            generation_regclass,
            generation_id,
            generation,
            json.dumps({'purpose': 'm21-runtime-evidence-atom-parity'}),
        ),
    )

    counters: dict[str, list[float]] = defaultdict(list)
    strict = 0
    tied = 0
    max_score_delta = 0.0
    max_order_tie_gap = 0.0
    for query in bundle.queries:
        dims, weights = query_terms(
            payload=payload,
            query_atoms=base_query_atoms(bundle, query),
        )
        pg_ranking, diagnostics = query_pg_by_id(
            conn=conn,
            schema=schema,
            generation_regclass=generation_regclass,
            generation_id=generation_id,
            dims=dims,
            weights=weights,
            top_k=top_k,
        )
        expected = doc_ord_rows(
            payload=payload,
            ranking=python_rankings.get(query.record_id, []),
        )
        comparison = compare_rows(
            expected=expected,
            actual=pg_ranking,
            score_tolerance=score_tolerance,
            tie_tolerance=tie_tolerance,
        )
        strict += 1 if comparison['strict'] else 0
        tied += 1 if comparison['tie_tolerated'] else 0
        max_score_delta = max(max_score_delta, comparison['max_score_delta'])
        max_order_tie_gap = max(
            max_order_tie_gap,
            comparison['max_order_tie_gap'],
        )
        for key, value in diagnostics.items():
            counters[key].append(float(value))

    cache = cache_state(
        conn=conn,
        schema=schema,
        generation_id=generation_id,
    )
    query_count = len(bundle.queries)
    summary = {
        'queries': query_count,
        'strict_exact': strict,
        'strict_exact_ratio': strict / max(1, query_count),
        'tie_tolerated_exact': tied,
        'tie_tolerated_exact_ratio': tied / max(1, query_count),
        'max_score_delta': max_score_delta,
        'max_order_tie_gap': max_order_tie_gap,
        'cache_hits': cache['hits'],
        'cache_rows': cache['cache_rows'],
        'cache_memory_bytes': cache['memory_bytes'],
    }
    summary.update({
        f'mean_{key}': mean(values)
        for key, values in sorted(counters.items())
    })
    return summary


def summarize_numeric(rows: list[dict[str, Any]]) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (int, float)):
                values[key].append(float(value))
    return {
        key: mean(items)
        for key, items in sorted(values.items())
    }


def run_dataset(
    *,
    dataset: str,
    args: argparse.Namespace,
    reader: Path,
    conn: psycopg.Connection | None,
) -> dict[str, Any]:
    dataset_dir = args.output_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    bundle, rows, config = build_rows_for_dataset(dataset, args)
    query_bundle = limit_bundle_queries(bundle, args.max_queries)

    payloads: dict[str, Any] = {}
    python_runs: dict[str, Any] = {}
    c_runs: dict[str, Any] = {}
    pg_runs: dict[str, Any] = {}
    for head_size in sorted(parse_int_csv(args.head_sizes)):
        configs: list[tuple[str, Any, int, bytes]] = [
            (f'head{head_size}', rows, 0, MAGIC),
        ]
        for budget in sorted(parse_optional_int_csv(args.doc_row_budgets)):
            configs.append((
                f'head{head_size}_doc{budget}',
                prune_doc_rows(rows, budget),
                budget,
                COMPACT_MAGIC,
            ))
        for payload_name, score_rows, doc_budget, magic in configs:
            payload = build_payload(
                rows=score_rows,
                candidate_rows=rows,
                doc_ids=bundle.doc_ids,
                head_size=head_size,
                doc_row_budget=doc_budget,
                magic=magic,
            )
            payload_path = dataset_dir / f'evidence_{payload_name}.bin'
            query_path = dataset_dir / f'evidence_{payload_name}_queries.bin'
            payload.write(payload_path)
            decoded = EvidencePayload.read(payload_path)
            decoded = replace(decoded, doc_row_budget=doc_budget)
            write_query_file(
                path=query_path,
                payload=decoded,
                bundle=query_bundle,
                top_k=args.top_k,
            )
            python_rankings, performance, profile = run_payload_queries(
                bundle=query_bundle,
                payload=decoded,
                top_k=args.top_k,
            )
            evaluated = evaluate_run(
                bundle=query_bundle,
                rankings=python_rankings,
                performance=performance,
                top_k=args.top_k,
            )
            python_runs[payload_name] = {
                'metrics': evaluated.metrics,
                'performance': evaluated.performance,
                'profile': profile,
            }
            payloads[payload_name] = payload_summary(decoded, payload_path)

            for strategy in parse_str_csv(args.strategies):
                c_runs[f'{payload_name}_{strategy}'] = run_reader(
                    reader=reader,
                    payload_path=payload_path,
                    query_path=query_path,
                    strategy=strategy,
                )

            if conn is not None:
                pg_runs[payload_name] = run_pg_payload(
                    conn=conn,
                    schema=args.schema,
                    generation_id=f'{dataset}-{payload_name}',
                    payload=decoded,
                    generation=payload_path.read_bytes(),
                    bundle=query_bundle,
                    python_rankings=python_rankings,
                    top_k=args.top_k,
                    score_tolerance=args.score_tolerance,
                    tie_tolerance=args.tie_tolerance,
                )

    return {
        'dataset': dataset,
        'config': {
            'documents': len(bundle.documents),
            'queries': len(query_bundle.queries),
            **config,
        },
        'payloads': payloads,
        'python_runs': python_runs,
        'c_runs': c_runs,
        'pg_runs': pg_runs,
    }


def summarize_python(results: dict[str, Any]) -> dict[str, Any]:
    names = sorted({
        name
        for result in results.values()
        for name in result['python_runs']
    })
    summary: dict[str, Any] = {}
    for name in names:
        metric_rows: dict[str, list[float]] = defaultdict(list)
        perf_rows: dict[str, list[float]] = defaultdict(list)
        for result in results.values():
            row = result['python_runs'].get(name)
            if row is None:
                continue
            for key, value in row['metrics'].items():
                metric_rows[key].append(float(value))
            for key, value in row['performance'].items():
                perf_rows[key].append(float(value))
        summary[name] = {
            'metrics': {
                key: mean(values)
                for key, values in sorted(metric_rows.items())
            },
            'performance': {
                key: mean(values)
                for key, values in sorted(perf_rows.items())
            },
        }
    return summary


def summarize_named(results: dict[str, Any], section: str) -> dict[str, Any]:
    names = sorted({
        name
        for result in results.values()
        for name in result[section]
    })
    return {
        name: summarize_numeric([
            result[section][name]
            for result in results.values()
            if name in result[section]
        ])
        for name in names
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M21 Runtime Evidence-Atom Parity Report',
        '',
        '## Configuration',
        '',
        f"- `data_root`: `{payload['config']['data_root']}`",
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        f"- `head_sizes`: `{payload['config']['head_sizes']}`",
        f"- `doc_row_budgets`: `{payload['config']['doc_row_budgets']}`",
        f"- `max_queries`: `{payload['config']['max_queries']}`",
        f"- `pg_enabled`: `{payload['config']['pg_enabled']}`",
        '',
        '## Python Quality Guardrail',
        '',
        '| Payload | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Candidates | Rerank terms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['python_summary'].items():
        metrics = row['metrics']
        perf = row['performance']
        lines.append(
            f'| `{name}` | '
            f"{format_float(metrics.get('recall_at_100', 0.0))} | "
            f"{format_float(metrics.get('mrr_at_20', 0.0))} | "
            f"{format_float(metrics.get('ndcg_at_10', 0.0))} | "
            f"{format_float(metrics.get('map_at_100', 0.0))} | "
            f"{format_float(perf.get('mean_candidate_docs', 0.0))} | "
            f"{format_float(perf.get('mean_rerank_doc_terms', 0.0))} |"
        )

    lines.extend([
        '',
        '## C Runtime Query Parity',
        '',
        '| Run | Exact ratio | Mean ms | Postings | Candidates | Rerank terms | Max score delta |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['c_summary'].items():
        lines.append(
            f'| `{name}` | '
            f"{format_float(row.get('exact_ratio', 0.0))} | "
            f"{format_float(row.get('mean_ms', 0.0))} | "
            f"{format_float(row.get('mean_postings_touched', 0.0))} | "
            f"{format_float(row.get('mean_candidate_docs', 0.0))} | "
            f"{format_float(row.get('mean_rerank_doc_terms', 0.0))} | "
            f"{format_float(row.get('max_score_delta', 0.0))} |"
        )

    lines.extend([
        '',
        '## PostgreSQL By-Id Runtime Query Parity',
        '',
        '| Payload | Strict exact | Tie-tolerated | Mean ms | Candidates | Candidate postings | Rerank terms | Cache hits | Memory bytes |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['pg_summary'].items():
        lines.append(
            f'| `{name}` | '
            f"{format_float(row.get('strict_exact_ratio', 0.0))} | "
            f"{format_float(row.get('tie_tolerated_exact_ratio', 0.0))} | "
            f"{format_float(row.get('mean_ms', 0.0))} | "
            f"{format_float(row.get('mean_candidate_docs', 0.0))} | "
            f"{format_float(row.get('mean_candidate_postings', 0.0))} | "
            f"{format_float(row.get('mean_rerank_doc_terms', 0.0))} | "
            f"{format_float(row.get('cache_hits', 0.0))} | "
            f"{format_float(row.get('mean_memory_bytes', 0.0))} |"
        )

    lines.extend(['', '## Dataset Details', ''])
    for dataset, result in payload['results'].items():
        lines.extend([
            f'### `{dataset}`',
            '',
            '| Payload | PG strict | PG tied | PG mean ms | C exact |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        payload_names = sorted(result['python_runs'])
        for name in payload_names:
            pg = result['pg_runs'].get(name, {})
            c = result['c_runs'].get(f'{name}_scan', {})
            lines.append(
                f'| `{name}` | '
                f"{format_float(pg.get('strict_exact_ratio', 0.0))} | "
                f"{format_float(pg.get('tie_tolerated_exact_ratio', 0.0))} | "
                f"{format_float(pg.get('mean_ms', 0.0))} | "
                f"{format_float(c.get('exact_ratio', 0.0))} |"
            )
        lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reader = args.output_dir / 'research_sae_evidence_payload_reader'
    compile_reader(repo_root=repo_root, output_path=reader)

    library = args.library or repo_root / 'psql_bm25s.dylib'
    temp_root = tempfile.TemporaryDirectory(
        prefix='m21_runtime_pg_',
    ) if args.temp_postgres else None
    temp_pg = TempPostgres(Path(temp_root.name)) if temp_root is not None else None
    conn: psycopg.Connection | None = None
    try:
        if not args.skip_pg:
            if not library.exists():
                raise SystemExit(f'extension library does not exist: {library}')
            if temp_pg is not None:
                temp_pg.start()
                dsn = temp_pg.dsn
            else:
                dsn = args.dsn
            conn = psycopg.connect(dsn, autocommit=True)
            setup_pg(conn=conn, schema=args.schema, library=library.resolve())

        results: dict[str, Any] = {}
        for dataset in args.datasets:
            print(f'[{dataset}] M21 runtime parity start', flush=True)
            results[dataset] = run_dataset(
                dataset=dataset,
                args=args,
                reader=reader,
                conn=conn,
            )

        payload = {
            'config': {
                'data_root': str(args.data_root),
                'datasets': list(args.datasets),
                'run_name': args.run_name,
                'top_k': args.top_k,
                'head_sizes': args.head_sizes,
                'doc_row_budgets': args.doc_row_budgets,
                'strategies': args.strategies,
                'max_queries': args.max_queries,
                'pg_enabled': conn is not None,
                'schema': args.schema,
            },
            'results': results,
            'python_summary': summarize_python(results),
            'c_summary': summarize_named(results, 'c_runs'),
            'pg_summary': summarize_named(results, 'pg_runs'),
        }
        write_json(
            args.output_dir / 'm21_runtime_evidence_atom_parity.json',
            payload,
        )
        render_markdown(payload, args.output_dir / 'summary.md')
        print(f'wrote M21 runtime evidence-atom parity -> {args.output_dir}')
    finally:
        if conn is not None:
            conn.close()
        if temp_pg is not None:
            temp_pg.stop()
        if temp_root is not None:
            temp_root.cleanup()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
