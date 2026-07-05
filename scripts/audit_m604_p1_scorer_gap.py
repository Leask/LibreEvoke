#!/usr/bin/env python3
"""Export native P1/BM25 candidate evidence for scorer-gap auditing.

M604 is intentionally an audit/export step.  It keeps the P1 encoder and atom
publisher frozen, uses native PostgreSQL candidate generation, and records the
per-candidate features needed to decide whether P1-a0125 loses because of true
candidate misses or because positives are present but under-ranked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import psycopg
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_p1_native_atoms_pg import DEFAULT_BASE_SCHEMA
from evaluate_p1_native_atoms_pg import DEFAULT_DSN
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import default_postings_doc_relation
from evaluate_p1_native_atoms_pg import default_postings_relation
from evaluate_p1_native_atoms_pg import ensure_temp_semantic_hits
from evaluate_p1_native_atoms_pg import ensure_atom_postings_table
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import load_temp_semantic_hits
from evaluate_p1_native_atoms_pg import parse_generation_ids
from evaluate_p1_native_atoms_pg import parse_query_atoms
from evaluate_p1_native_atoms_pg import parse_relation
from evaluate_p1_native_atoms_pg import qident
from evaluate_p1_native_atoms_pg import query_generation_shards_index
from ii42_plain_query import plain_text_to_raw_terms


DEFAULT_OUTPUT_ROOT = Path('runs/m604_p1_scorer_gap_audit_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit P1 scorer gaps through native DB candidate paths.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument(
        '--semantic-backend',
        choices=('table', 'postings', 'generation_shards'),
        default='table',
    )
    parser.add_argument('--doc-atom-table', required=True)
    parser.add_argument('--query-atoms-jsonl', type=Path, required=True)
    parser.add_argument('--query-id-field', default='id')
    parser.add_argument('--docs-table', required=True)
    parser.add_argument('--bm25-index-regclass', required=True)
    parser.add_argument('--generation-table', default='ii42_p1.generations')
    parser.add_argument('--generation-ids', default='')
    parser.add_argument('--generation-id-file', type=Path)
    parser.add_argument('--ensure-atom-postings-table', action='store_true')
    parser.add_argument('--atom-postings-table', default='')
    parser.add_argument('--atom-index-tablespace', default='')
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--fusion', default='score')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--query-ids-file', type=Path)
    parser.add_argument('--sample-queries', type=int, default=0)
    parser.add_argument('--sample-salt', default='m604-v1')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-jsonl', type=Path)
    parser.add_argument('--output-summary-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank is not None and rank > 0 else 0.0


def stable_query_sample(
    queries: list[QueryAtoms],
    *,
    sample_queries: int,
    sample_salt: str,
) -> list[QueryAtoms]:
    if sample_queries <= 0 or sample_queries >= len(queries):
        return queries
    ranked = sorted(
        queries,
        key=lambda query: hashlib.sha256(
            f'{sample_salt}\0{query.query_id}'.encode('utf-8'),
        ).hexdigest(),
    )
    return ranked[:sample_queries]


def read_query_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    query_ids = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            query_ids.add(stripped)
    return query_ids


def filter_query_ids(
    queries: list[QueryAtoms],
    *,
    query_ids: set[str],
) -> list[QueryAtoms]:
    if not query_ids:
        return queries
    return [
        query
        for query in queries
        if query.query_id in query_ids
    ]


def zscore_by_key(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = [
        float(row[key])
        for row in rows
        if row.get(key) is not None
    ]
    if not values:
        return {}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = variance ** 0.5
    if std <= 0.0:
        return {
            str(row['doc_id']): 0.0
            for row in rows
            if row.get(key) is not None
        }
    return {
        str(row['doc_id']): (float(row[key]) - mean) / std
        for row in rows
        if row.get(key) is not None
    }


def enrich_candidate_rows(
    rows: list[dict[str, Any]],
    *,
    dataset: str,
    query_id: str,
    qrels: dict[str, float],
) -> list[dict[str, Any]]:
    semantic_z = zscore_by_key(rows, 'p1_score')
    bm25_z = zscore_by_key(rows, 'bm25_score')
    fused_z = zscore_by_key(rows, 'fused_score')
    enriched = []
    for row in rows:
        doc_id = str(row['doc_id'])
        p1_rank = row.get('p1_rank')
        bm25_rank = row.get('bm25_rank')
        fused_rank = row.get('fused_rank')
        enriched.append({
            'dataset': dataset,
            'query_id': query_id,
            'doc_id': doc_id,
            'candidate_present': True,
            'label': 1 if doc_id in qrels else 0,
            'rel_score': float(qrels.get(doc_id, 0.0)),
            'fused_rank': fused_rank,
            'fused_score': row.get('fused_score'),
            'fused_zscore': fused_z.get(doc_id),
            'p1_rank': p1_rank,
            'p1_score': row.get('p1_score'),
            'p1_zscore': semantic_z.get(doc_id),
            'p1_rr': reciprocal_rank(p1_rank),
            'bm25_rank': bm25_rank,
            'bm25_score': row.get('bm25_score'),
            'bm25_zscore': bm25_z.get(doc_id),
            'bm25_rr': reciprocal_rank(bm25_rank),
            'source_count': row.get('source_count'),
            'source_names': row.get('source_names'),
            'raw_values': row.get('raw_values'),
            'normalized_scores': row.get('normalized_scores'),
            'weighted_scores': row.get('weighted_scores'),
            'source_ranks': row.get('source_ranks'),
        })
    return enriched


def missing_positive_rows(
    *,
    dataset: str,
    query_id: str,
    present_rows: list[dict[str, Any]],
    qrels: dict[str, float],
) -> list[dict[str, Any]]:
    present_doc_ids = {str(row['doc_id']) for row in present_rows}
    rows = []
    for doc_id, rel_score in qrels.items():
        if doc_id in present_doc_ids:
            continue
        rows.append({
            'dataset': dataset,
            'query_id': query_id,
            'doc_id': doc_id,
            'candidate_present': False,
            'label': 1,
            'rel_score': float(rel_score),
            'fused_rank': None,
            'fused_score': None,
            'fused_zscore': None,
            'p1_rank': None,
            'p1_score': None,
            'p1_zscore': None,
            'p1_rr': 0.0,
            'bm25_rank': None,
            'bm25_score': None,
            'bm25_zscore': None,
            'bm25_rr': 0.0,
            'source_count': None,
            'source_names': None,
            'raw_values': None,
            'normalized_scores': None,
            'weighted_scores': None,
            'source_ranks': None,
        })
    return rows


def positive_gap_category(
    row: dict[str, Any] | None,
    *,
    top_k: int,
) -> str:
    if row is None:
        return 'candidate_miss'
    if row.get('candidate_present') is False:
        return 'candidate_miss'
    fused_rank = row.get('fused_rank')
    if isinstance(fused_rank, int) and fused_rank <= top_k:
        return 'top100_hit'
    return 'candidate_present_under_ranked'


def summarize_positive_gaps(
    *,
    candidate_rows_by_query: dict[str, list[dict[str, Any]]],
    qrels_by_query: dict[str, dict[str, float]],
    top_k: int,
) -> dict[str, Any]:
    category_counter: Counter[str] = Counter()
    query_counter: Counter[str] = Counter()
    bm25_rescue_only = 0
    semantic_only = 0
    positive_count = 0
    example_rows: list[dict[str, Any]] = []

    for query_id, qrels in qrels_by_query.items():
        row_by_doc = {
            str(row['doc_id']): row
            for row in candidate_rows_by_query.get(query_id, [])
        }
        query_categories: set[str] = set()
        for doc_id, rel_score in qrels.items():
            positive_count += 1
            row = row_by_doc.get(doc_id)
            category = positive_gap_category(row, top_k=top_k)
            category_counter[category] += 1
            query_categories.add(category)
            if row is not None:
                if row.get('bm25_rank') is not None and row.get('p1_rank') is None:
                    bm25_rescue_only += 1
                if row.get('p1_rank') is not None and row.get('bm25_rank') is None:
                    semantic_only += 1
            if len(example_rows) < 50:
                example_rows.append({
                    'query_id': query_id,
                    'doc_id': doc_id,
                    'rel_score': rel_score,
                    'category': category,
                    'fused_rank': row.get('fused_rank') if row else None,
                    'p1_rank': row.get('p1_rank') if row else None,
                    'bm25_rank': row.get('bm25_rank') if row else None,
                })
        for category in query_categories:
            query_counter[category] += 1

    return {
        'positive_count': positive_count,
        'positive_categories': dict(sorted(category_counter.items())),
        'query_categories': dict(sorted(query_counter.items())),
        'bm25_rescue_only_positives': bm25_rescue_only,
        'semantic_only_positives': semantic_only,
        'under_ranked_positive_rate': (
            category_counter['candidate_present_under_ranked'] / positive_count
            if positive_count else 0.0
        ),
        'candidate_miss_positive_rate': (
            category_counter['candidate_miss'] / positive_count
            if positive_count else 0.0
        ),
        'top100_hit_positive_rate': (
            category_counter['top100_hit'] / positive_count
            if positive_count else 0.0
        ),
        'examples': example_rows,
    }


def query_table_candidate_features(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
) -> list[dict[str, Any]]:
    atom_schema, atom_table = parse_relation(args.doc_atom_table)
    docs_schema, docs_table = parse_relation(args.docs_table)
    rows = conn.execute(
        sql.SQL("""
            WITH query_atoms AS (
                SELECT atom_id, query_weight
                FROM unnest(%s::int4[], %s::real[])
                     AS q(atom_id, query_weight)
            ),
            semantic_scored AS (
                SELECT
                    a.doc_id,
                    sum(q.query_weight * p.impact)::float8 AS score
                FROM {}.{} a
                JOIN LATERAL unnest(a.atom_ids, a.atom_impacts)
                     AS p(atom_id, impact) ON true
                JOIN query_atoms q ON q.atom_id = p.atom_id
                WHERE a.atom_ids && %s::int4[]
                GROUP BY a.doc_id
            ),
            semantic_ranked AS (
                SELECT
                    doc_id,
                    score,
                    row_number() OVER (
                        ORDER BY score DESC, doc_id
                    )::int4 AS source_rank
                FROM semantic_scored
                ORDER BY score DESC, doc_id
                LIMIT %s
            ),
            semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    d.ctid,
                    sr.score::real,
                    sr.source_rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM semantic_ranked sr
                JOIN {}.{} d ON d.doc_id = sr.doc_id
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25',
                    {}::regclass,
                    %s,
                    %s::real,
                    %s,
                    %s
                ) AS c
            ),
            bm25_ranked AS (
                SELECT
                    d.doc_id,
                    (c).raw_value::float8 AS score,
                    (c).source_rank AS source_rank
                FROM bm25_candidates
                JOIN {}.{} d ON d.ctid = (c).ctid
            ),
            fused_hits AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    %s,
                    %s::real
                )
            ),
            fused_ranked AS (
                SELECT
                    d.doc_id,
                    f.score::float8 AS score,
                    f.source_count,
                    f.source_names,
                    f.raw_values,
                    f.normalized_scores,
                    f.weighted_scores,
                    f.ranks,
                    row_number() OVER (
                        ORDER BY f.score DESC, d.doc_id
                    )::int4 AS fused_rank
                FROM fused_hits f
                JOIN {}.{} d ON d.ctid = f.ctid
            ),
            all_docs AS (
                SELECT doc_id FROM semantic_ranked
                UNION
                SELECT doc_id FROM bm25_ranked
                UNION
                SELECT doc_id FROM fused_ranked
            )
            SELECT
                a.doc_id,
                fr.fused_rank,
                fr.score AS fused_score,
                sr.source_rank AS p1_rank,
                sr.score AS p1_score,
                br.source_rank AS bm25_rank,
                br.score AS bm25_score,
                fr.source_count,
                fr.source_names,
                fr.raw_values,
                fr.normalized_scores,
                fr.weighted_scores,
                fr.ranks
            FROM all_docs a
            LEFT JOIN fused_ranked fr USING (doc_id)
            LEFT JOIN semantic_ranked sr USING (doc_id)
            LEFT JOIN bm25_ranked br USING (doc_id)
            ORDER BY fr.fused_rank NULLS LAST, a.doc_id
        """).format(
            qident(atom_schema),
            qident(atom_table),
            qident(docs_schema),
            qident(docs_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            query.atom_ids,
            args.semantic_candidate_k,
            args.semantic_weight,
            args.semantic_normalizer,
            plain_text_to_raw_terms(query.text),
            args.bm25_weight,
            args.bm25_candidate_k,
            args.bm25_normalizer,
            args.candidate_k,
            args.fusion,
            args.rrf_k,
        ),
    ).fetchall()
    return rows_to_candidate_dicts(rows)


def query_temp_semantic_candidate_features(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
) -> list[dict[str, Any]]:
    docs_schema, docs_table = parse_relation(args.docs_table)
    rows = conn.execute(
        sql.SQL("""
            WITH semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    d.ctid,
                    s.score,
                    s.rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM m603_semantic_hits s
                JOIN {}.{} d ON d.doc_id = s.doc_id
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25',
                    {}::regclass,
                    %s,
                    %s::real,
                    %s,
                    %s
                ) AS c
            ),
            bm25_ranked AS (
                SELECT
                    d.doc_id,
                    (c).raw_value::float8 AS score,
                    (c).source_rank AS source_rank
                FROM bm25_candidates
                JOIN {}.{} d ON d.ctid = (c).ctid
            ),
            fused_hits AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    %s,
                    %s::real
                )
            ),
            fused_ranked AS (
                SELECT
                    d.doc_id,
                    f.score::float8 AS score,
                    f.source_count,
                    f.source_names,
                    f.raw_values,
                    f.normalized_scores,
                    f.weighted_scores,
                    f.ranks,
                    row_number() OVER (
                        ORDER BY f.score DESC, d.doc_id
                    )::int4 AS fused_rank
                FROM fused_hits f
                JOIN {}.{} d ON d.ctid = f.ctid
            ),
            all_docs AS (
                SELECT doc_id FROM m603_semantic_hits
                UNION
                SELECT doc_id FROM bm25_ranked
                UNION
                SELECT doc_id FROM fused_ranked
            )
            SELECT
                a.doc_id,
                fr.fused_rank,
                fr.score AS fused_score,
                s.rank AS p1_rank,
                s.score AS p1_score,
                br.source_rank AS bm25_rank,
                br.score AS bm25_score,
                fr.source_count,
                fr.source_names,
                fr.raw_values,
                fr.normalized_scores,
                fr.weighted_scores,
                fr.ranks
            FROM all_docs a
            LEFT JOIN fused_ranked fr USING (doc_id)
            LEFT JOIN m603_semantic_hits s USING (doc_id)
            LEFT JOIN bm25_ranked br USING (doc_id)
            ORDER BY fr.fused_rank NULLS LAST, a.doc_id
        """).format(
            qident(docs_schema),
            qident(docs_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            args.semantic_weight,
            args.semantic_normalizer,
            plain_text_to_raw_terms(query.text),
            args.bm25_weight,
            args.bm25_candidate_k,
            args.bm25_normalizer,
            args.candidate_k,
            args.fusion,
            args.rrf_k,
        ),
    ).fetchall()
    return rows_to_candidate_dicts(rows)


def query_postings_candidate_features(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    postings_relation: str,
    query: QueryAtoms,
) -> list[dict[str, Any]]:
    postings_schema, postings_table = parse_relation(postings_relation)
    postings_doc_schema, postings_doc_table = parse_relation(
        default_postings_doc_relation(postings_relation),
    )
    docs_schema, docs_table = parse_relation(args.docs_table)
    rows = conn.execute(
        sql.SQL("""
            WITH query_atoms AS (
                SELECT atom_id, query_weight
                FROM unnest(%s::int4[], %s::real[])
                     AS q(atom_id, query_weight)
            ),
            semantic_scored AS (
                SELECT
                    p.doc_ord,
                    sum(q.query_weight * p.impact)::float8 AS score
                FROM {}.{} p
                JOIN query_atoms q ON q.atom_id = p.atom_id
                GROUP BY p.doc_ord
            ),
            semantic_ranked AS (
                SELECT
                    doc_ord,
                    score,
                    row_number() OVER (
                        ORDER BY score DESC, doc_ord
                    )::int4 AS source_rank
                FROM semantic_scored
                ORDER BY score DESC, doc_ord
                LIMIT %s
            ),
            semantic_docs AS (
                SELECT
                    m.doc_id,
                    sr.score,
                    sr.source_rank
                FROM semantic_ranked sr
                JOIN {}.{} m ON m.doc_ord = sr.doc_ord
            ),
            semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    d.ctid,
                    sd.score::real,
                    sd.source_rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM semantic_docs sd
                JOIN {}.{} d ON d.doc_id = sd.doc_id
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25',
                    {}::regclass,
                    %s,
                    %s::real,
                    %s,
                    %s
                ) AS c
            ),
            bm25_ranked AS (
                SELECT
                    d.doc_id,
                    (c).raw_value::float8 AS score,
                    (c).source_rank AS source_rank
                FROM bm25_candidates
                JOIN {}.{} d ON d.ctid = (c).ctid
            ),
            fused_hits AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    %s,
                    %s::real
                )
            ),
            fused_ranked AS (
                SELECT
                    d.doc_id,
                    f.score::float8 AS score,
                    f.source_count,
                    f.source_names,
                    f.raw_values,
                    f.normalized_scores,
                    f.weighted_scores,
                    f.ranks,
                    row_number() OVER (
                        ORDER BY f.score DESC, d.doc_id
                    )::int4 AS fused_rank
                FROM fused_hits f
                JOIN {}.{} d ON d.ctid = f.ctid
            ),
            all_docs AS (
                SELECT doc_id FROM semantic_docs
                UNION
                SELECT doc_id FROM bm25_ranked
                UNION
                SELECT doc_id FROM fused_ranked
            )
            SELECT
                a.doc_id,
                fr.fused_rank,
                fr.score AS fused_score,
                sd.source_rank AS p1_rank,
                sd.score AS p1_score,
                br.source_rank AS bm25_rank,
                br.score AS bm25_score,
                fr.source_count,
                fr.source_names,
                fr.raw_values,
                fr.normalized_scores,
                fr.weighted_scores,
                fr.ranks
            FROM all_docs a
            LEFT JOIN fused_ranked fr USING (doc_id)
            LEFT JOIN semantic_docs sd USING (doc_id)
            LEFT JOIN bm25_ranked br USING (doc_id)
            ORDER BY fr.fused_rank NULLS LAST, a.doc_id
        """).format(
            qident(postings_schema),
            qident(postings_table),
            qident(postings_doc_schema),
            qident(postings_doc_table),
            qident(docs_schema),
            qident(docs_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            args.semantic_candidate_k,
            args.semantic_weight,
            args.semantic_normalizer,
            plain_text_to_raw_terms(query.text),
            args.bm25_weight,
            args.bm25_candidate_k,
            args.bm25_normalizer,
            args.candidate_k,
            args.fusion,
            args.rrf_k,
        ),
    ).fetchall()
    return rows_to_candidate_dicts(rows)


def rows_to_candidate_dicts(rows: Iterable[Any]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        result.append({
            'doc_id': str(row[0]),
            'fused_rank': int(row[1]) if row[1] is not None else None,
            'fused_score': float(row[2]) if row[2] is not None else None,
            'p1_rank': int(row[3]) if row[3] is not None else None,
            'p1_score': float(row[4]) if row[4] is not None else None,
            'bm25_rank': int(row[5]) if row[5] is not None else None,
            'bm25_score': float(row[6]) if row[6] is not None else None,
            'source_count': int(row[7]) if row[7] is not None else None,
            'source_names': list(row[8]) if row[8] is not None else None,
            'raw_values': list(row[9]) if row[9] is not None else None,
            'normalized_scores': list(row[10]) if row[10] is not None else None,
            'weighted_scores': list(row[11]) if row[11] is not None else None,
            'source_ranks': list(row[12]) if row[12] is not None else None,
        })
    return result


def query_candidate_features(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    generation_ids: list[str],
    postings_relation: str,
    query: QueryAtoms,
) -> list[dict[str, Any]]:
    if args.semantic_backend == 'table':
        return query_table_candidate_features(conn, args=args, query=query)
    if args.semantic_backend == 'postings':
        return query_postings_candidate_features(
            conn,
            args=args,
            postings_relation=postings_relation,
            query=query,
        )
    semantic_rows = query_generation_shards_index(
        conn,
        generation_ids=generation_ids,
        generation_table=args.generation_table,
        k=args.semantic_candidate_k,
        query=query,
    )
    load_temp_semantic_hits(conn, semantic_rows)
    return query_temp_semantic_candidate_features(conn, args=args, query=query)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def render_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        '# M604 P1 Scorer Gap Audit',
        '',
        f"- Dataset: `{summary['dataset']}`",
        f"- Semantic backend: `{summary['semantic_backend']}`",
        f"- Query count: `{summary['query_count']}`",
        f"- Positive qrels: `{summary['positive_count']}`",
        f"- Candidate rows exported: `{summary['candidate_rows']}`",
        '',
        '| Category | Count | Rate |',
        '| --- | ---: | ---: |',
    ]
    categories = summary['positive_categories']
    total = max(1, int(summary['positive_count']))
    for key in (
        'top100_hit',
        'candidate_present_under_ranked',
        'candidate_miss',
    ):
        count = int(categories.get(key, 0))
        lines.append(f'| `{key}` | {count} | {count / total:.6f} |')
    lines.extend([
        '',
        '| Secondary Signal | Count |',
        '| --- | ---: |',
        f"| `bm25_rescue_only_positives` | {summary['bm25_rescue_only_positives']} |",
        f"| `semantic_only_positives` | {summary['semantic_only_positives']} |",
        '',
        'Stop-rule readout:',
        '',
    ])
    if summary['candidate_miss_positive_rate'] >= summary['under_ranked_positive_rate']:
        lines.append(
            '- Candidate miss is at least as large as under-ranking; do not '
            'start M605 until this is reviewed.',
        )
    else:
        lines.append(
            '- Under-ranked positives exceed candidate misses; M605 global '
            'reranker is eligible for the next probe.',
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def output_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    stem = f'{args.dataset}_m604_p1_scorer_gap'
    jsonl = args.output_jsonl or args.output_root / f'{stem}.jsonl'
    summary = args.output_summary_json or args.output_root / f'{stem}.json'
    markdown = args.output_md or args.output_root / f'{stem}.md'
    return jsonl, summary, markdown


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.candidate_k <= 0 or args.top_k <= 0:
        raise ValueError('candidate and top cutoffs must be positive')
    if args.semantic_candidate_k <= 0 or args.bm25_candidate_k <= 0:
        raise ValueError('candidate k values must be positive')
    started = time.monotonic()
    queries = parse_query_atoms(
        args.query_atoms_jsonl,
        id_field=args.query_id_field,
    )
    queries = filter_query_ids(
        queries,
        query_ids=read_query_ids(args.query_ids_file),
    )
    queries = stable_query_sample(
        queries,
        sample_queries=args.sample_queries,
        sample_salt=args.sample_salt,
    )
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]
    generation_ids = parse_generation_ids(
        generation_id_file=args.generation_id_file,
        generation_ids=args.generation_ids,
    )
    postings_relation = (
        args.atom_postings_table
        or default_postings_relation(args.doc_atom_table)
    )
    candidate_rows: list[dict[str, Any]] = []
    candidate_rows_by_query: dict[str, list[dict[str, Any]]] = {}
    complete_qrels: dict[str, dict[str, float]] = {}

    with psycopg.connect(args.dsn) as conn:
        if args.semantic_backend == 'generation_shards':
            if not generation_ids:
                raise ValueError('generation_shards requires generation ids')
            ensure_temp_semantic_hits(conn)
        if args.semantic_backend == 'postings':
            if args.ensure_atom_postings_table:
                ensure_atom_postings_table(
                    conn,
                    atom_relation=args.doc_atom_table,
                    postings_relation=postings_relation,
                    tablespace=args.atom_index_tablespace,
                )
            elif conn.execute(
                'SELECT to_regclass(%s) IS NOT NULL',
                (postings_relation,),
            ).fetchone()[0] is not True:
                raise ValueError(
                    'postings backend requires '
                    '--ensure-atom-postings-table or existing postings table: '
                    f'{postings_relation}'
                )
        qrels = load_qrels(conn, schema=args.base_schema, dataset=args.dataset)
        for query in queries:
            query_qrels = qrels.get(query.query_id)
            if not query_qrels:
                continue
            complete_qrels[query.query_id] = query_qrels
            raw_rows = query_candidate_features(
                conn,
                args=args,
                generation_ids=generation_ids,
                postings_relation=postings_relation,
                query=query,
            )
            enriched = enrich_candidate_rows(
                raw_rows,
                dataset=args.dataset,
                query_id=query.query_id,
                qrels=query_qrels,
            )
            enriched.extend(missing_positive_rows(
                dataset=args.dataset,
                query_id=query.query_id,
                present_rows=enriched,
                qrels=query_qrels,
            ))
            candidate_rows.extend(enriched)
            candidate_rows_by_query[query.query_id] = enriched

    summary = summarize_positive_gaps(
        candidate_rows_by_query=candidate_rows_by_query,
        qrels_by_query=complete_qrels,
        top_k=args.top_k,
    )
    summary.update({
        'candidate_rows': len(candidate_rows),
        'created_at_unix': time.time(),
        'dataset': args.dataset,
        'elapsed_seconds': time.monotonic() - started,
        'semantic_backend': args.semantic_backend,
        'query_count': len(candidate_rows_by_query),
        'config': {
            'bm25_candidate_k': args.bm25_candidate_k,
            'bm25_weight': args.bm25_weight,
            'candidate_k': args.candidate_k,
            'fusion': args.fusion,
            'postings_relation': postings_relation,
            'semantic_candidate_k': args.semantic_candidate_k,
            'semantic_weight': args.semantic_weight,
            'sample_queries': args.sample_queries,
            'sample_salt': args.sample_salt,
            'query_ids_file': (
                str(args.query_ids_file) if args.query_ids_file else None
            ),
            'top_k': args.top_k,
        },
    })
    jsonl_path, summary_path, markdown_path = output_paths(args)
    write_jsonl(jsonl_path, candidate_rows)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(markdown_path, summary)
    return {
        'candidate_jsonl': str(jsonl_path),
        'summary_json': str(summary_path),
        'summary_md': str(markdown_path),
        'summary': summary,
    }


def main() -> int:
    result = run(parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
