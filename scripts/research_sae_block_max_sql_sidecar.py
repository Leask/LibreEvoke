#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import psycopg
from psycopg import sql

from research_sae_block_max_sim import (
    BlockLayout,
    build_block_max,
    build_layout,
    doc_impacts,
    exact_scores,
    latent_df,
    query_terms,
    simulate_query,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    write_json,
    write_rankings_jsonl,
)


@dataclass(frozen=True)
class NativeBlockMaxArtifact:
    documents: list[EmbeddingRecord]
    query_latents: list[LatentRecord]
    layout: BlockLayout
    doc_table: list[tuple[str, int, int, str, int]]
    block_directory: list[tuple[str, int, int, int]]
    dimension_dictionary: list[
        tuple[str, int, str, int, str, int, int, int]
    ]
    dimension_block_entries: list[tuple[str, int, int, float, int, int]]
    impact_postings: list[tuple[str, int, int, int, float, int]]
    query_dimensions: list[tuple[str, str, int, float]]
    expected_rankings: dict[str, list[tuple[str, float]]]
    python_rankings: dict[str, list[tuple[str, float]]]
    python_traces: list[dict[str, Any]]
    stats: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Load a native-shaped SAE block-max sparse-impact sidecar into '
            'PostgreSQL and verify SQL traversal parity.'
        ),
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='sae_research_block_max')
    parser.add_argument('--run-id', default='default')
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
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
    parser.add_argument('--reset', action='store_true')
    return parser.parse_args()


def db_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode('utf-8')
    return str(value)


def table_name(schema: str, name: str) -> sql.Composed:
    return sql.SQL('{}.{}').format(sql.Identifier(schema), sql.Identifier(name))


def build_exact_rankings(
    *,
    documents: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    impacts: Sequence[dict[int, float]],
    df: dict[int, int],
    max_df: int,
    query_active_dims: int,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    for query in query_latents:
        terms = query_terms(
            query,
            df=df,
            max_df=max_df,
            active_dims=query_active_dims,
        )
        scores = exact_scores(terms, impacts)
        rows = sorted(
            (
                (documents[doc_index].record_id, score)
                for doc_index, score in scores.items()
            ),
            key=lambda item: (-item[1], item[0]),
        )
        rankings[query.record_id] = rows[:top_k]
    return rankings


def build_artifact(
    *,
    run_id: str,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    doc_latents: Sequence[LatentRecord],
    query_latents: Sequence[LatentRecord],
    score_mode: str,
    layout_name: str,
    block_size: int,
    query_active_dims: int,
    sae_query_max_df_ratio: float,
    signature_dims: int,
    simhash_bits: int,
    tree_min_balance: float,
    seed: int,
    top_k: int,
) -> NativeBlockMaxArtifact:
    del queries
    impacts = doc_impacts(doc_latents, score_mode=score_mode)
    df = latent_df(doc_latents)
    max_df = max(1, int(len(documents) * sae_query_max_df_ratio))
    layout = build_layout(
        name=layout_name,
        documents=documents,
        doc_latents=doc_latents,
        block_size=block_size,
        seed=seed,
        signature_dims=signature_dims,
        simhash_bits=simhash_bits,
        tree_min_balance=tree_min_balance,
    )
    block_max = build_block_max(impacts, layout)
    expected_rankings = build_exact_rankings(
        documents=documents,
        query_latents=query_latents,
        impacts=impacts,
        df=df,
        max_df=max_df,
        query_active_dims=query_active_dims,
        top_k=top_k,
    )

    doc_index_to_ord = {
        doc_index: doc_ord
        for doc_ord, doc_index in enumerate(layout.doc_order)
    }
    doc_table = [
        (
            run_id,
            doc_index_to_ord[doc_index],
            doc_index,
            documents[doc_index].record_id,
            layout.doc_to_block[doc_index],
        )
        for doc_index in layout.doc_order
    ]
    block_directory = [
        (
            run_id,
            block_id,
            block_id * block_size,
            len(block_docs),
        )
        for block_id, block_docs in enumerate(layout.block_docs)
    ]

    dimensions = sorted({dim for row in impacts for dim in row})
    dim_to_global = {
        dim: index + 1
        for index, dim in enumerate(dimensions)
    }
    query_dimensions: list[tuple[str, str, int, float]] = []
    for query in query_latents:
        terms = query_terms(
            query,
            df=df,
            max_df=max_df,
            active_dims=query_active_dims,
        )
        for dim, query_weight in terms:
            global_dim_id = dim_to_global.get(dim)
            if global_dim_id is not None:
                query_dimensions.append(
                    (run_id, query.record_id, global_dim_id, query_weight)
                )

    dimension_block_entries: list[tuple[str, int, int, float, int, int]] = []
    impact_postings: list[tuple[str, int, int, int, float, int]] = []
    dimension_dictionary: list[
        tuple[str, int, str, int, str, int, int, int]
    ] = []
    posting_start = 0
    posting_ord = 0
    for dim in dimensions:
        global_dim_id = dim_to_global[dim]
        dim_posting_count = 0
        block_entry_count = 0
        for block_id in sorted(block_max.get(dim, {})):
            rows: list[tuple[int, float]] = []
            for doc_index in layout.block_docs[block_id]:
                impact = impacts[doc_index].get(dim, 0.0)
                if impact > 0.0:
                    rows.append((doc_index_to_ord[doc_index], impact))
            rows.sort(key=lambda item: item[0])
            if not rows:
                continue
            block_entry_count += 1
            dimension_block_entries.append(
                (
                    run_id,
                    global_dim_id,
                    block_id,
                    block_max[dim][block_id],
                    posting_start,
                    len(rows),
                )
            )
            for doc_ord, impact in rows:
                impact_postings.append(
                    (
                        run_id,
                        global_dim_id,
                        block_id,
                        doc_ord,
                        impact,
                        posting_ord,
                    )
                )
                posting_ord += 1
            posting_start += len(rows)
            dim_posting_count += len(rows)
        dimension_dictionary.append(
            (
                run_id,
                global_dim_id,
                'sae',
                dim,
                str(dim),
                df.get(dim, 0),
                dim_posting_count,
                block_entry_count,
            )
        )

    python_rankings: dict[str, list[tuple[str, float]]] = {}
    python_traces: list[dict[str, Any]] = []
    for query in query_latents:
        rows, trace = simulate_query(
            query,
            documents=documents,
            impacts=impacts,
            df=df,
            max_df=max_df,
            query_active_dims=query_active_dims,
            layout=layout,
            block_max=block_max,
            exact=expected_rankings.get(query.record_id, []),
            top_k=top_k,
        )
        python_rankings[query.record_id] = rows
        python_traces.append(trace)
        exact_ids = [
            doc_id
            for doc_id, _ in expected_rankings.get(query.record_id, [])
        ]
        python_ids = [doc_id for doc_id, _ in rows]
        if python_ids != exact_ids:
            raise RuntimeError(
                f'Python block-max mismatch for query {query.record_id}'
            )

    stats = {
        'documents': len(documents),
        'queries': len(query_latents),
        'dimensions': len(dimensions),
        'postings': len(impact_postings),
        'blocks': len(layout.block_docs),
        'block_entries': len(dimension_block_entries),
        'query_dimensions': len(query_dimensions),
        'score_mode': score_mode,
        'layout': layout.name,
        'block_size': layout.block_size,
        'max_df': max_df,
    }
    return NativeBlockMaxArtifact(
        documents=list(documents),
        query_latents=list(query_latents),
        layout=layout,
        doc_table=doc_table,
        block_directory=block_directory,
        dimension_dictionary=dimension_dictionary,
        dimension_block_entries=dimension_block_entries,
        impact_postings=impact_postings,
        query_dimensions=query_dimensions,
        expected_rankings=expected_rankings,
        python_rankings=python_rankings,
        python_traces=python_traces,
        stats=stats,
    )


def create_schema(
    cur: psycopg.Cursor[Any],
    *,
    schema: str,
    reset: bool,
) -> None:
    if reset:
        cur.execute(
            sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(
                sql.Identifier(schema)
            )
        )
    cur.execute(
        sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(
            sql.Identifier(schema)
        )
    )
    statements = [
        """
        CREATE TABLE IF NOT EXISTS {doc_table} (
            run_id text NOT NULL,
            doc_ord integer NOT NULL,
            doc_index integer NOT NULL,
            document_id text NOT NULL,
            block_id integer NOT NULL,
            PRIMARY KEY (run_id, doc_ord)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS {block_directory} (
            run_id text NOT NULL,
            block_id integer NOT NULL,
            first_doc_ord integer NOT NULL,
            doc_count integer NOT NULL,
            PRIMARY KEY (run_id, block_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS {dimension_dictionary} (
            run_id text NOT NULL,
            global_dim_id integer NOT NULL,
            source text NOT NULL,
            source_dim_id integer NOT NULL,
            dim_key text NOT NULL,
            doc_freq integer NOT NULL,
            posting_count integer NOT NULL,
            block_entry_count integer NOT NULL,
            PRIMARY KEY (run_id, global_dim_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS {dimension_block_entries} (
            run_id text NOT NULL,
            global_dim_id integer NOT NULL,
            block_id integer NOT NULL,
            max_impact real NOT NULL,
            posting_start bigint NOT NULL,
            posting_count integer NOT NULL,
            PRIMARY KEY (run_id, global_dim_id, block_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS {impact_postings} (
            run_id text NOT NULL,
            global_dim_id integer NOT NULL,
            block_id integer NOT NULL,
            doc_ord integer NOT NULL,
            impact real NOT NULL,
            posting_ord bigint NOT NULL,
            PRIMARY KEY (run_id, global_dim_id, block_id, doc_ord)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS {query_dimensions} (
            run_id text NOT NULL,
            query_id text NOT NULL,
            global_dim_id integer NOT NULL,
            query_weight real NOT NULL,
            PRIMARY KEY (run_id, query_id, global_dim_id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS {expected_rankings} (
            run_id text NOT NULL,
            query_id text NOT NULL,
            rank integer NOT NULL,
            document_id text NOT NULL,
            score real NOT NULL,
            PRIMARY KEY (run_id, query_id, rank)
        )
        """,
    ]
    names = {
        'doc_table': table_name(schema, 'doc_table'),
        'block_directory': table_name(schema, 'block_directory'),
        'dimension_dictionary': table_name(schema, 'dimension_dictionary'),
        'dimension_block_entries': table_name(
            schema,
            'dimension_block_entries',
        ),
        'impact_postings': table_name(schema, 'impact_postings'),
        'query_dimensions': table_name(schema, 'query_dimensions'),
        'expected_rankings': table_name(schema, 'expected_rankings'),
    }
    for statement in statements:
        cur.execute(sql.SQL(statement).format(**names))
    for statement in [
        """
        CREATE INDEX IF NOT EXISTS doc_table_block_idx
        ON {doc_table} (run_id, block_id, doc_ord)
        """,
        """
        CREATE INDEX IF NOT EXISTS block_entries_dim_idx
        ON {dimension_block_entries} (run_id, global_dim_id, block_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS impact_postings_lookup_idx
        ON {impact_postings} (run_id, global_dim_id, block_id, doc_ord)
        """,
        """
        CREATE INDEX IF NOT EXISTS query_dimensions_lookup_idx
        ON {query_dimensions} (run_id, query_id, global_dim_id)
        """,
    ]:
        cur.execute(sql.SQL(statement).format(**names))


def clear_run(
    cur: psycopg.Cursor[Any],
    *,
    schema: str,
    run_id: str,
) -> None:
    for name in [
        'expected_rankings',
        'query_dimensions',
        'impact_postings',
        'dimension_block_entries',
        'dimension_dictionary',
        'block_directory',
        'doc_table',
    ]:
        cur.execute(
            sql.SQL('DELETE FROM {} WHERE run_id = %s').format(
                table_name(schema, name)
            ),
            (run_id,),
        )


def load_artifact(
    cur: psycopg.Cursor[Any],
    *,
    schema: str,
    run_id: str,
    artifact: NativeBlockMaxArtifact,
) -> None:
    clear_run(cur, schema=schema, run_id=run_id)
    inserts: list[tuple[str, Sequence[tuple[Any, ...]]]] = [
        (
            """
            INSERT INTO {doc_table}
                (run_id, doc_ord, doc_index, document_id, block_id)
            VALUES (%s, %s, %s, %s, %s)
            """,
            artifact.doc_table,
        ),
        (
            """
            INSERT INTO {block_directory}
                (run_id, block_id, first_doc_ord, doc_count)
            VALUES (%s, %s, %s, %s)
            """,
            artifact.block_directory,
        ),
        (
            """
            INSERT INTO {dimension_dictionary}
                (
                    run_id,
                    global_dim_id,
                    source,
                    source_dim_id,
                    dim_key,
                    doc_freq,
                    posting_count,
                    block_entry_count
                )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            artifact.dimension_dictionary,
        ),
        (
            """
            INSERT INTO {dimension_block_entries}
                (
                    run_id,
                    global_dim_id,
                    block_id,
                    max_impact,
                    posting_start,
                    posting_count
                )
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            artifact.dimension_block_entries,
        ),
        (
            """
            INSERT INTO {impact_postings}
                (
                    run_id,
                    global_dim_id,
                    block_id,
                    doc_ord,
                    impact,
                    posting_ord
                )
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            artifact.impact_postings,
        ),
        (
            """
            INSERT INTO {query_dimensions}
                (run_id, query_id, global_dim_id, query_weight)
            VALUES (%s, %s, %s, %s)
            """,
            artifact.query_dimensions,
        ),
    ]
    names = {
        'doc_table': table_name(schema, 'doc_table'),
        'block_directory': table_name(schema, 'block_directory'),
        'dimension_dictionary': table_name(schema, 'dimension_dictionary'),
        'dimension_block_entries': table_name(
            schema,
            'dimension_block_entries',
        ),
        'impact_postings': table_name(schema, 'impact_postings'),
        'query_dimensions': table_name(schema, 'query_dimensions'),
    }
    for statement, rows in inserts:
        if rows:
            cur.executemany(sql.SQL(statement).format(**names), rows)

    expected_rows = []
    for query_id, rows in artifact.expected_rankings.items():
        for rank, (document_id, score) in enumerate(rows, start=1):
            expected_rows.append((run_id, query_id, rank, document_id, score))
    if expected_rows:
        cur.executemany(
            sql.SQL(
                """
                INSERT INTO {expected_rankings}
                    (run_id, query_id, rank, document_id, score)
                VALUES (%s, %s, %s, %s, %s)
                """
            ).format(
                expected_rankings=table_name(schema, 'expected_rankings')
            ),
            expected_rows,
        )


def block_max_cte(schema: str, final_select: str) -> sql.Composed:
    # This CTE is intentionally a correctness bridge, not a fast executor. It
    # models the native prefix-stop condition before the same traversal is
    # implemented in a standalone C reader.
    names = {
        'doc_table': table_name(schema, 'doc_table'),
        'block_directory': table_name(schema, 'block_directory'),
        'dimension_block_entries': table_name(
            schema,
            'dimension_block_entries',
        ),
        'impact_postings': table_name(schema, 'impact_postings'),
        'query_dimensions': table_name(schema, 'query_dimensions'),
    }
    return sql.SQL(
        """
        WITH qdims AS (
            SELECT global_dim_id, query_weight::double precision
            FROM {query_dimensions}
            WHERE run_id = %(run_id)s
              AND query_id = %(query_id)s
        ),
        block_bounds AS (
            SELECT
                e.block_id,
                SUM(
                    q.query_weight * e.max_impact::double precision
                ) AS upper_bound
            FROM qdims AS q
            JOIN {dimension_block_entries} AS e
              ON e.run_id = %(run_id)s
             AND e.global_dim_id = q.global_dim_id
            GROUP BY e.block_id
            HAVING SUM(q.query_weight * e.max_impact::double precision) > 0.0
        ),
        ordered_blocks AS (
            SELECT
                block_id,
                upper_bound,
                ROW_NUMBER() OVER (
                    ORDER BY upper_bound DESC, block_id
                )::integer AS block_pos,
                LEAD(upper_bound, 1, 0.0) OVER (
                    ORDER BY upper_bound DESC, block_id
                ) AS next_upper
            FROM block_bounds
        ),
        doc_scores AS (
            SELECT
                ob.block_pos,
                p.block_id,
                p.doc_ord,
                SUM(q.query_weight * p.impact::double precision) AS score
            FROM ordered_blocks AS ob
            JOIN {impact_postings} AS p
              ON p.run_id = %(run_id)s
             AND p.block_id = ob.block_id
            JOIN qdims AS q
              ON q.global_dim_id = p.global_dim_id
            GROUP BY ob.block_pos, p.block_id, p.doc_ord
            HAVING SUM(q.query_weight * p.impact::double precision) > 0.0
        ),
        prefix_ranked AS (
            SELECT
                ob.block_pos AS prefix_pos,
                ds.doc_ord,
                ds.score,
                ROW_NUMBER() OVER (
                    PARTITION BY ob.block_pos
                    ORDER BY ds.score DESC, d.document_id
                ) AS score_rank
            FROM ordered_blocks AS ob
            JOIN doc_scores AS ds
              ON ds.block_pos <= ob.block_pos
            JOIN {doc_table} AS d
              ON d.run_id = %(run_id)s
             AND d.doc_ord = ds.doc_ord
        ),
        prefix_thresholds AS (
            SELECT
                ob.block_pos,
                ob.next_upper,
                COUNT(pr.doc_ord) FILTER (
                    WHERE pr.score_rank <= %(top_k)s
                ) AS top_count,
                MIN(pr.score) FILTER (
                    WHERE pr.score_rank <= %(top_k)s
                ) AS kth_score
            FROM ordered_blocks AS ob
            LEFT JOIN prefix_ranked AS pr
              ON pr.prefix_pos = ob.block_pos
            GROUP BY ob.block_pos, ob.next_upper
        ),
        stop_pos AS (
            SELECT COALESCE(
                (
                    SELECT block_pos
                    FROM prefix_thresholds
                    WHERE top_count >= %(top_k)s
                      AND next_upper <= kth_score
                    ORDER BY block_pos
                    LIMIT 1
                ),
                (SELECT MAX(block_pos) FROM ordered_blocks),
                0
            )::integer AS block_pos
        ),
        opened_scores AS (
            SELECT ds.*
            FROM doc_scores AS ds
            CROSS JOIN stop_pos AS s
            WHERE ds.block_pos <= s.block_pos
        ),
        opened_blocks AS (
            SELECT ob.*
            FROM ordered_blocks AS ob
            CROSS JOIN stop_pos AS s
            WHERE ob.block_pos <= s.block_pos
        )
        """
        + final_select
    ).format(**names)


def query_sql_rankings(
    cur: psycopg.Cursor[Any],
    *,
    schema: str,
    run_id: str,
    query_ids: Sequence[str],
    top_k: int,
) -> tuple[dict[str, list[tuple[str, float]]], list[dict[str, Any]]]:
    rank_sql = block_max_cte(
        schema,
        """
        , ranked AS (
            SELECT
                d.document_id,
                os.score,
                ROW_NUMBER() OVER (
                    ORDER BY os.score DESC, d.document_id
                ) AS rank
            FROM opened_scores AS os
            JOIN {doc_table} AS d
              ON d.run_id = %(run_id)s
             AND d.doc_ord = os.doc_ord
        )
        SELECT document_id, score
        FROM ranked
        WHERE rank <= %(top_k)s
        ORDER BY rank
        """,
    )
    trace_sql = block_max_cte(
        schema,
        """
        SELECT
            %(query_id)s::text AS query_id,
            (SELECT COUNT(*) FROM qdims)::integer AS query_terms,
            (SELECT COUNT(*) FROM ordered_blocks)::integer AS positive_blocks,
            (SELECT block_pos FROM stop_pos)::integer AS opened_blocks,
            COALESCE(
                (
                    SELECT SUM(b.doc_count)
                    FROM opened_blocks AS ob
                    JOIN {block_directory} AS b
                      ON b.run_id = %(run_id)s
                     AND b.block_id = ob.block_id
                ),
                0
            )::integer AS opened_docs,
            (SELECT COUNT(*) FROM opened_scores)::integer AS scored_docs,
            (SELECT COUNT(*) FROM doc_scores)::integer
                AS exact_candidate_docs,
            COALESCE(
                (
                    SELECT COUNT(*)
                    FROM opened_blocks AS ob
                    JOIN {impact_postings} AS p
                      ON p.run_id = %(run_id)s
                     AND p.block_id = ob.block_id
                    JOIN qdims AS q
                      ON q.global_dim_id = p.global_dim_id
                ),
                0
            )::integer AS decoded_postings
        """,
    )
    rankings: dict[str, list[tuple[str, float]]] = {}
    traces: list[dict[str, Any]] = []
    for query_id in query_ids:
        params = {
            'run_id': run_id,
            'query_id': query_id,
            'top_k': top_k,
        }
        cur.execute(rank_sql, params)
        rankings[query_id] = [
            (db_text(document_id), float(score))
            for document_id, score in cur.fetchall()
        ]
        cur.execute(trace_sql, params)
        row = cur.fetchone()
        if row is None:
            raise RuntimeError(f'Missing trace row for query {query_id}')
        columns = [desc.name for desc in cur.description]
        traces.append(dict(zip(columns, row)))
    return rankings, traces


def mean_trace(traces: Sequence[dict[str, Any]], key: str) -> float:
    values = [float(trace[key]) for trace in traces]
    return statistics.fmean(values) if values else 0.0


def compare_rankings(
    left: dict[str, list[tuple[str, float]]],
    right: dict[str, list[tuple[str, float]]],
) -> dict[str, Any]:
    mismatches = []
    for query_id, left_rows in left.items():
        left_ids = [document_id for document_id, _ in left_rows]
        right_ids = [
            document_id
            for document_id, _ in right.get(query_id, [])
        ]
        if left_ids != right_ids:
            mismatches.append(
                {
                    'query_id': query_id,
                    'expected': left_ids,
                    'actual': right_ids,
                }
            )
    return {
        'exact_matches': len(left) - len(mismatches),
        'queries': len(left),
        'mismatches': mismatches,
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    summary = payload['summary']
    lines = [
        '# SAE Native-Shaped Block-Max SQL Sidecar',
        '',
        'This verifies the Phase 0/1 native sparse-impact contract with SQL '
        'tables that mirror the planned payload layout.',
        '',
        '## Parity',
        '',
        f"- Queries: `{summary['queries']}`",
        f"- SQL exact matches: `{summary['sql_exact_matches']}`",
        f"- Python block-max exact matches: "
        f"`{summary['python_exact_matches']}`",
        '',
        '## Traversal',
        '',
        f"- Mean query terms: `{summary['mean_query_terms']:.2f}`",
        f"- Mean positive blocks: `{summary['mean_positive_blocks']:.2f}`",
        f"- Mean opened blocks: `{summary['mean_opened_blocks']:.2f}`",
        f"- Mean opened docs: `{summary['mean_opened_docs']:.2f}`",
        f"- Mean scored docs: `{summary['mean_scored_docs']:.2f}`",
        f"- Mean decoded postings: `{summary['mean_decoded_postings']:.2f}`",
        '',
        '## Index Shape',
        '',
    ]
    for key, value in payload['index'].items():
        lines.append(f'- {key}: `{value}`')
    lines.append('')
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.query_active_dims < 0:
        raise ValueError('--query-active-dims must be non-negative.')
    if not 0.0 < args.sae_query_max_df_ratio <= 1.0:
        raise ValueError('--sae-query-max-df-ratio must be in (0, 1].')
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    qrels = qrels_from_queries(queries)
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
    query_ids = [query.record_id for query in query_latents]
    with psycopg.connect(args.dsn) as conn:
        with conn.cursor() as cur:
            create_schema(cur, schema=args.schema, reset=args.reset)
            load_artifact(
                cur,
                schema=args.schema,
                run_id=args.run_id,
                artifact=artifact,
            )
            sql_rankings, sql_traces = query_sql_rankings(
                cur,
                schema=args.schema,
                run_id=args.run_id,
                query_ids=query_ids,
                top_k=args.top_k,
            )
            conn.commit()

    sql_comparison = compare_rankings(artifact.expected_rankings, sql_rankings)
    python_comparison = compare_rankings(
        artifact.expected_rankings,
        artifact.python_rankings,
    )
    if sql_comparison['mismatches']:
        first = sql_comparison['mismatches'][0]
        raise RuntimeError(
            'SQL block-max mismatch for query '
            f"{first['query_id']}: {first}"
        )
    metrics = {
        'config': {
            'schema': args.schema,
            'run_id': args.run_id,
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'layout': args.layout,
            'block_size': args.block_size,
            'query_active_dims': args.query_active_dims,
            'sae_query_max_df_ratio': args.sae_query_max_df_ratio,
        },
        'index': artifact.stats,
        'summary': {
            'queries': len(query_ids),
            'sql_exact_matches': sql_comparison['exact_matches'],
            'python_exact_matches': python_comparison['exact_matches'],
            'mean_query_terms': mean_trace(sql_traces, 'query_terms'),
            'mean_positive_blocks': mean_trace(sql_traces, 'positive_blocks'),
            'mean_opened_blocks': mean_trace(sql_traces, 'opened_blocks'),
            'mean_opened_docs': mean_trace(sql_traces, 'opened_docs'),
            'mean_scored_docs': mean_trace(sql_traces, 'scored_docs'),
            'mean_decoded_postings': mean_trace(
                sql_traces,
                'decoded_postings',
            ),
            'elapsed_seconds': time.perf_counter() - started,
        },
        'rankings': {
            'sql_block_max': evaluate_rankings(
                sql_rankings,
                qrels,
                ks=(20, args.top_k),
            ),
            'python_block_max': evaluate_rankings(
                artifact.python_rankings,
                qrels,
                ks=(20, args.top_k),
            ),
        },
        'sql_traces': sql_traces,
        'python_traces': artifact.python_traces,
    }
    write_json(
        args.output_dir / 'block_max_sql_sidecar_metrics.json',
        metrics,
    )
    write_rankings_jsonl(
        args.output_dir / 'sql_block_max_rankings.jsonl',
        sql_rankings,
    )
    render_markdown(metrics, args.output_dir / 'summary.md')
    print(f'wrote block-max SQL sidecar report -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
