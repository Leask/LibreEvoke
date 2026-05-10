#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import psycopg
from psycopg import sql

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    render_summary_markdown,
    tokenize,
    write_json,
    write_rankings_jsonl,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Load a unified BM25+SAE sparse sidecar into PostgreSQL.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='sae_research_unified')
    parser.add_argument('--run-id', default='default')
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--doc-latents', type=Path, required=True)
    parser.add_argument('--query-latents', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=1.0)
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--title-weight', type=float, default=2.0)
    parser.add_argument('--body-weight', type=float, default=1.0)
    parser.add_argument('--reset', action='store_true')
    return parser.parse_args()


def db_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode('utf-8')
    return str(value)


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
            CREATE TABLE IF NOT EXISTS {}.unified_sparse_postings (
                run_id text NOT NULL,
                source text NOT NULL,
                dim_key text NOT NULL,
                document_id text NOT NULL,
                impact real NOT NULL
            )
            """
        ).format(identifier)
    )
    cur.execute(
        sql.SQL(
            """
            CREATE INDEX IF NOT EXISTS unified_sparse_postings_lookup_idx
            ON {}.unified_sparse_postings
                (run_id, source, dim_key)
            """
        ).format(identifier)
    )


def load_postings(
    cur: psycopg.Cursor[Any],
    *,
    schema: str,
    run_id: str,
    documents: Sequence[EmbeddingRecord],
    doc_latents: Sequence[LatentRecord],
    score_mode: str,
    bm25_mode: str,
) -> dict[str, Any]:
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, sae_stats = build_sae_postings(
        doc_latents,
        score_mode=score_mode,
    )
    doc_ids = [record.record_id for record in documents]
    rows: list[tuple[str, str, str, str, float]] = []
    for postings in (bm25_postings, sae_postings):
        for (source, dim_key), posting_rows in postings.items():
            for doc_index, impact in posting_rows:
                rows.append(
                    (
                        run_id,
                        source,
                        dim_key,
                        doc_ids[doc_index],
                        impact,
                    )
                )

    cur.execute(
        sql.SQL(
            'DELETE FROM {}.unified_sparse_postings WHERE run_id = %s'
        ).format(sql.Identifier(schema)),
        (run_id,),
    )
    cur.executemany(
        sql.SQL(
            """
            INSERT INTO {}.unified_sparse_postings
                (run_id, source, dim_key, document_id, impact)
            VALUES (%s, %s, %s, %s, %s)
            """
        ).format(sql.Identifier(schema)),
        rows,
    )
    return {
        'documents': len(documents),
        'bm25': bm25_stats,
        'sae': sae_stats,
        'dimensions': bm25_stats['dimensions'] + sae_stats['dimensions'],
        'postings': len(rows),
    }


def query_dims(
    query: EmbeddingRecord,
    latent: LatentRecord,
    *,
    bm25_mode: str,
    title_weight: float,
    body_weight: float,
) -> tuple[list[str], list[str], list[float]]:
    sources: list[str] = []
    dim_keys: list[str] = []
    weights: list[float] = []
    for term in sorted(set(tokenize(query.text))):
        if bm25_mode == 'plain':
            query_dims = [(term, 1.0)]
        elif bm25_mode == 'field_aware':
            query_dims = [
                (f'title:{term}', title_weight),
                (f'body:{term}', body_weight),
            ]
        else:
            raise ValueError(f'Unsupported BM25 mode: {bm25_mode}')
        for dim_key, query_weight in query_dims:
            sources.append('bm25')
            dim_keys.append(dim_key)
            weights.append(query_weight)
    for dim, weight in zip(latent.dimensions, latent.weights):
        sources.append('sae')
        dim_keys.append(str(dim))
        weights.append(weight)
    return sources, dim_keys, weights


def query_sql_rankings(
    cur: psycopg.Cursor[Any],
    *,
    schema: str,
    run_id: str,
    queries: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    bm25_weight: float,
    sae_weight: float,
    top_k: int,
    bm25_mode: str,
    title_weight: float,
    body_weight: float,
) -> dict[str, list[tuple[str, float]]]:
    query_latents_by_id = {
        latent.record_id: latent
        for latent in query_latents
    }
    statement = sql.SQL(
        """
        WITH query_dims AS (
            SELECT *
            FROM unnest(
                %s::text[],
                %s::text[],
                %s::real[]
            ) AS q(source, dim_key, query_weight)
        ),
        raw_scores AS (
            SELECT
                p.document_id,
                p.source,
                SUM(q.query_weight * p.impact)::real AS raw_score
            FROM query_dims AS q
            JOIN {}.unified_sparse_postings AS p
              ON p.run_id = %s
             AND p.source = q.source
             AND p.dim_key = q.dim_key
            GROUP BY p.document_id, p.source
        ),
        source_max AS (
            SELECT source, MAX(raw_score)::real AS max_score
            FROM raw_scores
            GROUP BY source
        ),
        combined AS (
            SELECT
                r.document_id,
                SUM(
                    CASE r.source
                        WHEN 'bm25' THEN %s::double precision
                        WHEN 'sae' THEN %s::double precision
                        ELSE 0.0::double precision
                    END
                    * r.raw_score::double precision
                    / NULLIF(m.max_score, 0.0)::double precision
                ) AS score
            FROM raw_scores AS r
            JOIN source_max AS m ON m.source = r.source
            GROUP BY r.document_id
        )
        SELECT document_id, score
        FROM combined
        WHERE score > 0.0
        ORDER BY score DESC, document_id
        LIMIT %s
        """
    ).format(sql.Identifier(schema))

    rankings: dict[str, list[tuple[str, float]]] = {}
    for query in queries:
        latent = query_latents_by_id.get(query.record_id)
        if latent is None:
            continue
        sources, dim_keys, weights = query_dims(
            query,
            latent,
            bm25_mode=bm25_mode,
            title_weight=title_weight,
            body_weight=body_weight,
        )
        cur.execute(
            statement,
            (
                sources,
                dim_keys,
                weights,
                run_id,
                bm25_weight,
                sae_weight,
                top_k,
            ),
        )
        rankings[query.record_id] = [
            (db_text(document_id), float(score))
            for document_id, score in cur.fetchall()
        ]
    return rankings


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    documents = load_embedding_records(args.documents)
    queries = load_embedding_records(args.queries)
    doc_latents = load_latent_records(args.doc_latents)
    query_latents = load_latent_records(args.query_latents)
    qrels = qrels_from_queries(queries)

    with psycopg.connect(args.dsn) as conn:
        with conn.cursor() as cur:
            create_schema(cur, schema=args.schema, reset=args.reset)
            load_summary = load_postings(
                cur,
                schema=args.schema,
                run_id=args.run_id,
                documents=documents,
                doc_latents=doc_latents,
                score_mode=args.score_mode,
                bm25_mode=args.bm25_mode,
            )
            rankings = query_sql_rankings(
                cur,
                schema=args.schema,
                run_id=args.run_id,
                queries=queries,
                query_latents=query_latents,
                bm25_weight=args.bm25_weight,
                sae_weight=args.sae_weight,
                top_k=args.top_k,
                bm25_mode=args.bm25_mode,
                title_weight=args.title_weight,
                body_weight=args.body_weight,
            )
            conn.commit()

    metrics = {
        'config': {
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'bm25_mode': args.bm25_mode,
            'title_weight': args.title_weight,
            'body_weight': args.body_weight,
            'weights': {
                'bm25': args.bm25_weight,
                'sae': args.sae_weight,
            },
        },
        'index': load_summary,
        'rankings': {
            'bm25+sae': evaluate_rankings(
                rankings,
                qrels,
                ks=(20, args.top_k),
            ),
        },
    }
    write_json(args.output_dir / 'unified_sql_sidecar_metrics.json', metrics)
    write_rankings_jsonl(
        args.output_dir / 'sql_rankings_bm25_sae.jsonl',
        rankings,
    )
    render_summary_markdown(
        title='Unified BM25 + SAE SQL Sidecar Report',
        metrics=metrics,
        output_path=args.output_dir / 'summary.md',
    )
    print(f'wrote unified SQL sidecar report -> {args.output_dir}')


if __name__ == '__main__':
    main()
