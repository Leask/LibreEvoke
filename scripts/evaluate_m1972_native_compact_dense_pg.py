#!/usr/bin/env python3
"""Evaluate fixed compact-dense correction over native M190+BM25 recall."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import psycopg
from psycopg import sql

import evaluate_p1_native_atoms_pg as native
import research_sae_m1970_compact_dense_cascade_oracle as compact
import research_sae_m1971_compact_dense_fusion_oracle as fusion
from ii42_plain_query import plain_text_to_raw_terms
from publish_m1972_compact_dense_pg import validate_artifact


METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M1972 native fixed-policy compact correction.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--base-schema', default='ii42_beir15')
    parser.add_argument('--query-atoms-jsonl', type=Path, required=True)
    parser.add_argument('--postings-relation', required=True)
    parser.add_argument('--docs-table', required=True)
    parser.add_argument('--bm25-index-regclass', required=True)
    parser.add_argument('--payload-relation', required=True)
    parser.add_argument('--artifact-dir', type=Path, required=True)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=0.5)
    parser.add_argument('--compact-weight', type=float, default=0.5)
    parser.add_argument('--protected-head', type=int, default=20)
    parser.add_argument(
        '--correction-depth',
        type=int,
        default=0,
        help='Baseline prefix eligible for compact correction; 0 means all.',
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def parse_relation(value: str) -> tuple[str, str]:
    return native.parse_relation(value)


def load_query_vectors(
    artifact_dir: Path,
    *,
    dataset: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    artifact = validate_artifact(artifact_dir, dataset=dataset)
    dimensions = int(artifact['dimensions'])
    query_ids = artifact['query_ids']
    values = np.memmap(
        artifact['paths']['query_vectors'],
        dtype='<f4',
        mode='r',
        shape=(len(query_ids), dimensions),
    )
    return (
        {query_id: values[offset] for offset, query_id in enumerate(query_ids)},
        artifact,
    )


def query_native_candidates(
    conn: psycopg.Connection[Any],
    *,
    query: native.QueryAtoms,
    query_text: str,
    postings_relation: str,
    docs_table: str,
    bm25_index_regclass: str,
    semantic_candidate_k: int,
    bm25_candidate_k: int,
    semantic_weight: float,
    bm25_weight: float,
) -> list[tuple[str, float]]:
    postings_schema, postings_table = parse_relation(postings_relation)
    map_schema, map_table = parse_relation(
        native.default_postings_doc_relation(postings_relation),
    )
    docs_schema, docs_table_name = parse_relation(docs_table)
    fusion_k = semantic_candidate_k + bm25_candidate_k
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
                    )::int4 AS rank
                FROM semantic_scored
                ORDER BY score DESC, doc_ord
                LIMIT %s
            ),
            semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae', d.ctid, sr.score::real, sr.rank,
                    %s::real, 'minmax', 'higher_is_better'
                ) AS c
                FROM semantic_ranked sr
                JOIN {}.{} m ON m.doc_ord = sr.doc_ord
                JOIN {}.{} d ON d.doc_id = m.doc_id
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25', {}::regclass, %s, %s::real,
                    %s, 'minmax'
                ) AS c
            ),
            fused AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    'score',
                    60.0::real
                )
            )
            SELECT d.doc_id, f.score
            FROM fused f
            JOIN {}.{} d ON d.ctid = f.ctid
            ORDER BY f.score DESC, d.doc_id
        """).format(
            native.qident(postings_schema),
            native.qident(postings_table),
            native.qident(map_schema),
            native.qident(map_table),
            native.qident(docs_schema),
            native.qident(docs_table_name),
            sql.Literal(bm25_index_regclass),
            native.qident(docs_schema),
            native.qident(docs_table_name),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            semantic_candidate_k,
            semantic_weight,
            plain_text_to_raw_terms(query_text),
            bm25_weight,
            bm25_candidate_k,
            fusion_k,
        ),
    ).fetchall()
    return [(str(doc_id), float(score)) for doc_id, score in rows]


def load_query_texts(
    conn: psycopg.Connection[Any],
    *,
    base_schema: str,
    dataset: str,
) -> dict[str, str]:
    rows = conn.execute(
        sql.SQL("""
            SELECT query_id, text_content
            FROM {}.queries
            WHERE dataset = %s
        """).format(native.qident(base_schema)),
        (dataset,),
    ).fetchall()
    return {str(query_id): str(text) for query_id, text in rows}


def fetch_payloads(
    conn: psycopg.Connection[Any],
    *,
    relation: str,
    doc_ids: Sequence[str],
    dimensions: int,
) -> compact.QuantizedRows:
    schema, table = parse_relation(relation)
    rows = conn.execute(
        sql.SQL("""
            SELECT doc_id, scale, codes
            FROM {}.{}
            WHERE doc_id = ANY(%s::text[])
        """).format(native.qident(schema), native.qident(table)),
        (list(doc_ids),),
    ).fetchall()
    by_id = {
        str(doc_id): (float(scale), bytes(codes))
        for doc_id, scale, codes in rows
    }
    missing = [doc_id for doc_id in doc_ids if doc_id not in by_id]
    if missing:
        raise ValueError(f'compact payload missing {len(missing)} candidates')
    code_bytes = dimensions // 2
    values = np.frombuffer(
        b''.join(by_id[doc_id][1] for doc_id in doc_ids),
        dtype=np.uint8,
    ).reshape(len(doc_ids), code_bytes)
    scales = np.asarray(
        [by_id[doc_id][0] for doc_id in doc_ids],
        dtype=np.float32,
    )
    return compact.QuantizedRows(
        values=values,
        scales=scales,
        dimensions=dimensions,
        bits=4,
        bytes_per_row=code_bytes + 4,
    )


def corrected_order(
    doc_ids: Sequence[str],
    baseline_scores: np.ndarray,
    compact_scores: np.ndarray,
    *,
    weight: float,
    protected_head: int,
    correction_indices: np.ndarray | None = None,
) -> list[str]:
    if len(doc_ids) != len(baseline_scores):
        raise ValueError('candidate and baseline score row lengths differ')
    baseline_order = compact.top_indices(
        np.asarray(baseline_scores, dtype=np.float32),
        top_k=len(doc_ids),
    )
    if correction_indices is None:
        if len(doc_ids) != len(compact_scores):
            raise ValueError('candidate and compact score row lengths differ')
        correction_indices = baseline_order
        correction_scores = np.asarray(compact_scores)[correction_indices]
    else:
        correction_indices = np.asarray(correction_indices, dtype=np.int64)
        correction_scores = np.asarray(compact_scores, dtype=np.float32)
        if len(correction_indices) != len(correction_scores):
            raise ValueError('correction index and score row lengths differ')
        expected = baseline_order[:len(correction_indices)]
        if not np.array_equal(correction_indices, expected):
            raise ValueError('correction indices must be a baseline prefix')
    head_size = min(protected_head, len(doc_ids))
    protected = baseline_order[:head_size]
    if len(correction_indices) <= head_size:
        return [str(doc_ids[int(offset)]) for offset in baseline_order]
    combined = np.asarray(
        baseline_scores[correction_indices],
        dtype=np.float32,
    ) + (weight * fusion.minmax(correction_scores))
    correction_tail = correction_indices[head_size:]
    tail_order = compact.top_indices(
        combined[head_size:],
        top_k=len(correction_tail),
    )
    untouched = baseline_order[len(correction_indices):]
    order = np.concatenate(
        (protected, correction_tail[tail_order], untouched),
    )
    return [str(doc_ids[int(offset)]) for offset in order]


def summarize_metrics(rows: Sequence[dict[str, Any]], variant: str) -> dict[str, float]:
    return {
        metric: statistics.fmean(
            float(row['variants'][variant][metric]) for row in rows
        )
        for metric in METRICS
    }


def metric_delta(
    candidate: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {name: candidate[name] - baseline[name] for name in METRICS}


def render_markdown(payload: dict[str, Any]) -> str:
    baseline = payload['summary']['baseline']
    corrected = payload['summary']['corrected']
    delta = payload['summary']['delta_vs_baseline']
    lines = [
        f"# M1972 Native Compact Dense: {payload['dataset']}",
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Variant | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in (('M190+BM25', baseline), ('+256d INT4', corrected)):
        lines.append(
            f"| {name} | {row['ndcg_at_10']:.6f} | "
            f"{row['map_at_100']:.6f} | {row['recall_at_100']:.6f} | "
            f"{row['mrr_at_20']:.6f} | {row['candidate_upper_bound']:.6f} |"
        )
    lines.extend([
        '',
        '## Delta',
        '',
        f"- Recall@100: `{delta['recall_at_100']:+.6f}`",
        f"- MAP@100: `{delta['map_at_100']:+.6f}`",
        f"- NDCG@10: `{delta['ndcg_at_10']:+.6f}`",
        f"- MRR@20: `{delta['mrr_at_20']:+.6f}`",
        '',
        '## Latency',
        '',
        '| Stage | p50 ms | p95 ms |',
        '| --- | ---: | ---: |',
    ])
    for stage, row in payload['summary']['latency_ms'].items():
        lines.append(f"| {stage} | {row['p50']:.3f} | {row['p95']:.3f} |")
    return '\n'.join(lines) + '\n'


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if min(
        args.semantic_candidate_k,
        args.bm25_candidate_k,
        args.top_k,
    ) <= 0:
        raise ValueError('candidate and result depths must be positive')
    if args.protected_head < 0:
        raise ValueError('--protected-head must be nonnegative')
    if args.correction_depth < 0:
        raise ValueError('--correction-depth must be nonnegative')
    if 0 < args.correction_depth <= args.protected_head:
        raise ValueError('--correction-depth must exceed --protected-head')
    queries = native.parse_query_atoms(args.query_atoms_jsonl, id_field='id')
    query_vectors, artifact = load_query_vectors(
        args.artifact_dir,
        dataset=args.dataset,
    )
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]
    query_ids = {query.query_id for query in queries}
    if query_ids - set(query_vectors):
        raise ValueError('query artifact does not cover native query surface')

    per_query: list[dict[str, Any]] = []
    candidate_ms: list[float] = []
    payload_ms: list[float] = []
    score_ms: list[float] = []
    total_ms: list[float] = []
    with psycopg.connect(args.dsn) as conn:
        qrels = native.load_qrels(
            conn,
            schema=args.base_schema,
            dataset=args.dataset,
        )
        query_texts = load_query_texts(
            conn,
            base_schema=args.base_schema,
            dataset=args.dataset,
        )
        for offset, query in enumerate(queries, start=1):
            if query.query_id not in qrels:
                continue
            query_text = query.text or query_texts.get(query.query_id, '')
            if not query_text:
                raise ValueError(f'missing query text: {query.query_id}')
            total_started = time.perf_counter_ns()
            stage_started = time.perf_counter_ns()
            candidates = query_native_candidates(
                conn,
                query=query,
                query_text=query_text,
                postings_relation=args.postings_relation,
                docs_table=args.docs_table,
                bm25_index_regclass=args.bm25_index_regclass,
                semantic_candidate_k=args.semantic_candidate_k,
                bm25_candidate_k=args.bm25_candidate_k,
                semantic_weight=args.semantic_weight,
                bm25_weight=args.bm25_weight,
            )
            candidate_elapsed = (time.perf_counter_ns() - stage_started) / 1.0e6
            doc_ids = [doc_id for doc_id, _score in candidates]
            baseline_scores = np.asarray(
                [score for _doc_id, score in candidates],
                dtype=np.float32,
            )
            baseline_order = compact.top_indices(
                baseline_scores,
                top_k=len(doc_ids),
            )
            correction_count = len(doc_ids)
            if args.correction_depth > 0:
                correction_count = min(args.correction_depth, len(doc_ids))
            correction_indices = baseline_order[:correction_count]
            correction_doc_ids = [
                doc_ids[int(index)] for index in correction_indices
            ]
            stage_started = time.perf_counter_ns()
            payloads = fetch_payloads(
                conn,
                relation=args.payload_relation,
                doc_ids=correction_doc_ids,
                dimensions=artifact['dimensions'],
            )
            payload_elapsed = (time.perf_counter_ns() - stage_started) / 1.0e6
            stage_started = time.perf_counter_ns()
            compact_scores = compact.packed_int4_scores(
                payloads,
                np.asarray(query_vectors[query.query_id]),
                np.arange(correction_count, dtype=np.int64),
            )
            corrected = corrected_order(
                doc_ids,
                baseline_scores,
                compact_scores,
                weight=args.compact_weight,
                protected_head=args.protected_head,
                correction_indices=correction_indices,
            )
            score_elapsed = (time.perf_counter_ns() - stage_started) / 1.0e6
            total_elapsed = (time.perf_counter_ns() - total_started) / 1.0e6
            baseline = list(doc_ids)
            per_query.append({
                'query_id': query.query_id,
                'candidate_count': len(doc_ids),
                'variants': {
                    'baseline': native.metrics_for_query(
                        baseline,
                        qrels[query.query_id],
                        candidate_k=len(baseline),
                    ),
                    'corrected': native.metrics_for_query(
                        corrected,
                        qrels[query.query_id],
                        candidate_k=len(corrected),
                    ),
                },
                'latency_ms': {
                    'candidate': candidate_elapsed,
                    'payload': payload_elapsed,
                    'score': score_elapsed,
                    'total': total_elapsed,
                },
            })
            candidate_ms.append(candidate_elapsed)
            payload_ms.append(payload_elapsed)
            score_ms.append(score_elapsed)
            total_ms.append(total_elapsed)
            if offset % 100 == 0:
                print(
                    f'[M1972] {args.dataset} {offset}/{len(queries)}',
                    flush=True,
                )
    baseline = summarize_metrics(per_query, 'baseline')
    corrected = summarize_metrics(per_query, 'corrected')
    delta = metric_delta(corrected, baseline)
    gate = (
        delta['recall_at_100'] > 0.0
        and delta['map_at_100'] >= 0.0
        and delta['ndcg_at_10'] >= -1.0e-12
        and delta['mrr_at_20'] >= -1.0e-12
    )
    payload = {
        'schema': 'm1972_native_compact_dense_eval_v1',
        'dataset': args.dataset,
        'decision': 'native_canary_pass' if gate else 'native_canary_reject',
        'policy': {
            'semantic': 'M190 latent postings top1000',
            'bm25': 'ii42 native BM25 top1000',
            'fusion': 'native per-source minmax score sum',
            'semantic_weight': args.semantic_weight,
            'bm25_weight': args.bm25_weight,
            'compact': 'shared PCA 256d row-scaled packed INT4',
            'compact_weight': args.compact_weight,
            'protected_head': args.protected_head,
            'correction_depth': (
                args.correction_depth if args.correction_depth > 0 else 'all'
            ),
            'selection': 'fixed before native evaluation; qrels metrics only',
        },
        'relations': {
            'postings': args.postings_relation,
            'documents': args.docs_table,
            'bm25_index': args.bm25_index_regclass,
            'compact_payload': args.payload_relation,
        },
        'artifact_manifest_sha256': artifact['manifest_sha256'],
        'queries': len(per_query),
        'summary': {
            'baseline': baseline,
            'corrected': corrected,
            'delta_vs_baseline': delta,
            'latency_ms': {
                'candidate': native.latency_summary_ms(candidate_ms),
                'payload': native.latency_summary_ms(payload_ms),
                'score': native.latency_summary_ms(score_ms),
                'total': native.latency_summary_ms(total_ms),
            },
            'mean_candidates': statistics.fmean(
                float(row['candidate_count']) for row in per_query
            ),
        },
        'query_rows': per_query,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    return payload


def main() -> None:
    payload = evaluate(parse_args())
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
