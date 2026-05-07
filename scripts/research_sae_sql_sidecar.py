#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from research_sae_common import (
    compute_idf,
    evaluate_rankings,
    load_latent_records,
    load_qrels,
    render_summary_markdown,
    write_json,
    write_rankings_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Load SAE latents into PostgreSQL and run exact SQL top-k.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='sae_research')
    parser.add_argument('--run-id', default='default')
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--qrels', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='idf_dot')
    parser.add_argument('--reset', action='store_true')
    return parser.parse_args()


def create_schema(
    cur: psycopg.Cursor[Any],
    *,
    schema: str,
    reset: bool,
) -> None:
    identifier = sql.Identifier(schema)
    if reset:
        cur.execute(
            sql.SQL('DROP SCHEMA IF EXISTS {} CASCADE').format(identifier)
        )
    cur.execute(sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(identifier))
    cur.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {}.sparse_latent_postings (
                run_id text NOT NULL,
                dim_id integer NOT NULL,
                document_id text NOT NULL,
                weight real NOT NULL,
                PRIMARY KEY (run_id, dim_id, document_id)
            )
            """
        ).format(identifier)
    )
    cur.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {}.sparse_latent_stats (
                run_id text NOT NULL,
                dim_id integer NOT NULL,
                doc_freq integer NOT NULL,
                idf real NOT NULL,
                PRIMARY KEY (run_id, dim_id)
            )
            """
        ).format(identifier)
    )


def db_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode('utf-8')
    return str(value)


def load_records(
    cur: psycopg.Cursor[Any],
    *,
    schema: str,
    run_id: str,
    doc_latents_path: Path,
    score_mode: str,
) -> dict[str, Any]:
    if score_mode not in {
        'dot',
        'idf_dot',
        'normalized_dot',
        'normalized_idf_dot',
    }:
        raise ValueError(f'Unsupported score mode: {score_mode}')
    docs = load_latent_records(doc_latents_path)
    idf = compute_idf(docs)
    doc_freq: dict[int, int] = {}
    posting_rows: list[tuple[str, int, str, float]] = []
    for doc in docs:
        norm = doc.norm or 1.0
        for dim in set(doc.dimensions):
            doc_freq[dim] = doc_freq.get(dim, 0) + 1
        for dim, weight in zip(doc.dimensions, doc.weights):
            adjusted = weight
            if score_mode in {'normalized_dot', 'normalized_idf_dot'}:
                adjusted = adjusted / norm
            posting_rows.append((run_id, dim, doc.record_id, adjusted))

    cur.execute(
        sql.SQL(
            'DELETE FROM {}.sparse_latent_postings WHERE run_id = %s'
        ).format(sql.Identifier(schema)),
        (run_id,),
    )
    cur.execute(
        sql.SQL(
            'DELETE FROM {}.sparse_latent_stats WHERE run_id = %s'
        ).format(sql.Identifier(schema)),
        (run_id,),
    )
    cur.executemany(
        sql.SQL(
            """
            INSERT INTO {}.sparse_latent_postings
                (run_id, dim_id, document_id, weight)
            VALUES (%s, %s, %s, %s)
            """
        ).format(sql.Identifier(schema)),
        posting_rows,
    )
    cur.executemany(
        sql.SQL(
            """
            INSERT INTO {}.sparse_latent_stats
                (run_id, dim_id, doc_freq, idf)
            VALUES (%s, %s, %s, %s)
            """
        ).format(sql.Identifier(schema)),
        [
            (run_id, dim, doc_freq[dim], idf[dim])
            for dim in sorted(idf)
        ],
    )
    return {
        'documents': len(docs),
        'postings': len(posting_rows),
        'dimensions': len(idf),
        'score_mode': score_mode,
    }


def query_sql_rankings(
    cur: psycopg.Cursor[Any],
    *,
    schema: str,
    run_id: str,
    query_latents_path: Path,
    top_k: int,
    score_mode: str,
) -> dict[str, list[tuple[str, float]]]:
    if score_mode in {'idf_dot', 'normalized_idf_dot'}:
        idf_expr = sql.SQL('s.idf')
    elif score_mode in {'dot', 'normalized_dot'}:
        idf_expr = sql.SQL('1.0::real')
    else:
        raise ValueError(f'Unsupported score mode: {score_mode}')

    query = sql.SQL(
        """
        WITH query_dims AS (
            SELECT *
            FROM unnest(
                %s::integer[],
                %s::real[]
            ) AS q(dim_id, query_weight)
        ),
        candidate_scores AS (
            SELECT
                p.document_id,
                SUM(q.query_weight * p.weight * {})::real AS score
            FROM query_dims AS q
            JOIN {}.sparse_latent_postings AS p
              ON p.run_id = %s
             AND p.dim_id = q.dim_id
            JOIN {}.sparse_latent_stats AS s
              ON s.run_id = p.run_id
             AND s.dim_id = p.dim_id
            GROUP BY p.document_id
        )
        SELECT document_id, score
        FROM candidate_scores
        ORDER BY score DESC, document_id
        LIMIT %s
        """
    ).format(idf_expr, sql.Identifier(schema), sql.Identifier(schema))

    rankings: dict[str, list[tuple[str, float]]] = {}
    for latent in load_latent_records(query_latents_path):
        cur.execute(
            query,
            (latent.dimensions, latent.weights, run_id, top_k),
        )
        rankings[latent.record_id] = [
            (db_text(document_id), float(score))
            for document_id, score in cur.fetchall()
        ]
    return rankings


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(args.dsn) as conn:
        with conn.cursor() as cur:
            create_schema(cur, schema=args.schema, reset=args.reset)
            load_summary = load_records(
                cur,
                schema=args.schema,
                run_id=args.run_id,
                doc_latents_path=args.doc_latents,
                score_mode=args.score_mode,
            )
            rankings = query_sql_rankings(
                cur,
                schema=args.schema,
                run_id=args.run_id,
                query_latents_path=args.query_latents,
                top_k=args.top_k,
                score_mode=args.score_mode,
            )
            conn.commit()

    metrics = {
        'load': load_summary,
        'sql_sparse_latent': evaluate_rankings(
            rankings,
            load_qrels(args.qrels),
            ks=(20, 100, min(args.top_k, 1000)),
        ),
    }
    write_json(args.output_dir / 'sql_sidecar_metrics.json', metrics)
    write_rankings_jsonl(args.output_dir / 'sql_rankings.jsonl', rankings)
    render_summary_markdown(
        title='SAE SQL Sidecar Retrieval Report',
        metrics=metrics,
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote SQL sidecar report -> {args.output_dir}')


if __name__ == '__main__':
    main()
