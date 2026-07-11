#!/usr/bin/env python3
"""Audit a cost-derived lexical background channel for unified postings."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from build_m1520_ursi_codebook import iter_text_rows
from research_sae_m1540_latent_terms_reproduction import init_clearml
from research_sae_m1541_pooled_dense_posting_capacity import (
    dense_rankings,
    ordered_ids,
)
from research_sae_m1542_corpus_route_posting_capacity import route_candidates
from research_sae_m1560_dense_neighborhood_posting import (
    build_assigned_route_index,
    new_accumulator,
    record_variant,
    summarize_variant,
)
from research_sae_m1561_query_document_route_source import evaluate_exact_dense
from research_sae_m1563_soar_spilled_route import load_matching_qrels
from audit_m1566_hi2_unified_source import (
    average_term_impacts,
    build_full_bm25,
    capacity_checks,
    combine,
    file_sha256,
    oracle_scored,
    query_term_counts,
    row_delta,
    save_surface,
    score_terms,
    top_scored,
)
from research_sae_m393_mteb_tail_bm25_eval import BM25Index


SCHEMA = 'm1567_df_background_source_v1'
VARIANTS = (
    'route1000',
    'df_term256',
    'route_df_term256',
    'route_df_term_oracle256',
)
MAX_DF_RATIO = 0.25 / 32.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', type=Path, required=True)
    parser.add_argument('--basis-sha256', required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--m1565-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa')
    parser.add_argument('--route-budget', type=int, default=1000)
    parser.add_argument('--lexical-reserve', type=int, default=256)
    parser.add_argument('--query-terms', type=int, default=32)
    parser.add_argument('--max-df-ratio', type=float, default=MAX_DF_RATIO)
    parser.add_argument('--bm25-k1', type=float, default=0.82)
    parser.add_argument('--bm25-b', type=float, default=0.68)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--clearml-project', default='II42/M1567')
    parser.add_argument(
        '--clearml-task',
        default='m1567a-df-background-source',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1567] {message}', flush=True)


def filter_by_df(
    full: BM25Index,
    *,
    max_df_ratio: float,
) -> tuple[BM25Index, dict[str, Any]]:
    postings = {
        term: rows
        for term, rows in full.postings.items()
        if len(rows) / float(max(full.doc_count, 1)) <= max_df_ratio
    }
    dfs = [len(rows) for rows in postings.values()]
    return BM25Index(
        postings=postings,
        doc_lengths=full.doc_lengths,
        idf=full.idf,
        avg_doc_length=full.avg_doc_length,
        doc_count=full.doc_count,
        k1=full.k1,
        b=full.b,
    ), {
        'dimensions': len(postings),
        'postings': sum(dfs),
        'postings_per_document_mean': sum(dfs) / float(full.doc_count),
        'max_df_ratio': max(dfs, default=0) / float(full.doc_count),
        'declared_max_df_ratio': max_df_ratio,
    }


def evaluate_gate(
    *,
    variants: dict[str, Any],
    exact: dict[str, Any],
    route_parity: dict[str, Any],
    document_count: int,
) -> dict[str, Any]:
    maximum_union = 1256.0 / float(document_count)
    deployable = capacity_checks(
        variants['route_df_term256'],
        exact,
        oracle=False,
        max_union_ratio=maximum_union,
    )
    oracle = capacity_checks(
        variants['route_df_term_oracle256'],
        exact,
        oracle=True,
        max_union_ratio=maximum_union,
    )
    integrity = {
        'route1000_parity': route_parity['maximum_absolute_delta'] <= 1.0e-9,
    }
    if all(integrity.values()) and all(deployable.values()):
        decision = 'authorize_df_source_protected_tail_replay'
    elif all(integrity.values()) and all(oracle.values()):
        decision = 'authorize_df_source_selector_distillation'
    elif all(integrity.values()):
        decision = 'stop_df_background_source_capacity'
    else:
        decision = 'stop_m1567_integrity_failure'
    return {
        'decision': decision,
        'integrity': integrity,
        'deployable': deployable,
        'oracle': oracle,
    }


def write_report(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M1567 DF-Bounded Background Source',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Variant | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | '
        'MAP@100 | MRR@20 | CUB | Union | Reads |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for variant in VARIANTS:
        row = payload['variants'][variant]
        quality = row['quality']
        lines.append(
            f'| {variant} | {row["dense_overlap_at_10"]:.6f} | '
            f'{row["dense_overlap_at_100"]:.6f} | '
            f'{row["dense_overlap_at_256"]:.6f} | '
            f'{quality["recall_at_100"]:.6f} | '
            f'{quality["ndcg_at_10"]:.6f} | '
            f'{quality["map_at_100"]:.6f} | '
            f'{quality["mrr_at_20"]:.6f} | '
            f'{quality["candidate_upper_bound"]:.6f} | '
            f'{row["raw_union_ratio_mean"]:.6f} | '
            f'{row["posting_read_ratio_mean"]:.6f} |'
        )
    lines.extend([
        '',
        '## Gate',
        '',
        '```json',
        json.dumps(payload['gate'], indent=2, sort_keys=True),
        '```',
        '',
        '## Source Statistics',
        '',
        '```json',
        json.dumps(payload['source_stats'], indent=2, sort_keys=True),
        '```',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.time()
    if args.datasets != 'fiqa':
        raise ValueError('M1567 is fixed to official FiQA')
    if (
        args.route_budget != 1000
        or args.lexical_reserve != 256
        or args.query_terms != 32
        or args.max_df_ratio != MAX_DF_RATIO
        or args.bm25_k1 != 0.82
        or args.bm25_b != 0.68
    ):
        raise ValueError('M1567 frozen source configuration changed')
    if file_sha256(args.basis) != args.basis_sha256:
        raise ValueError('M1567 route basis SHA-256 mismatch')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task = init_clearml(args)

    basis = np.load(args.basis, allow_pickle=False)
    doc_matrix = basis['doc_matrix'].astype(np.float32, copy=False)
    query_matrix = basis['query_matrix'].astype(np.float32, copy=False)
    centroids = basis['centroids'].astype(np.float32, copy=False)
    assignments = basis['assignments'].astype(np.int64, copy=False)
    weights = basis['weights'].astype(np.float32, copy=False)
    doc_ids = [str(value) for value in basis['doc_ids'].tolist()]
    query_ids = [str(value) for value in basis['query_ids'].tolist()]
    route_index = build_assigned_route_index(centroids, assignments, weights)

    root = args.data_root / 'fiqa'
    reference_root = args.reference_root / 'fiqa'
    documents = list(iter_text_rows(root / 'documents.jsonl', allow_empty=True))
    queries = list(iter_text_rows(root / 'queries.jsonl'))
    if [row.row_id for row in documents] != doc_ids:
        raise ValueError('M1567 document IDs do not match the route basis')
    if [row.row_id for row in queries] != query_ids:
        raise ValueError('M1567 query IDs do not match the route basis')

    log('building full lexical postings')
    full = build_full_bm25(documents, k1=args.bm25_k1, b=args.bm25_b)
    filtered, source_stats = filter_by_df(
        full,
        max_df_ratio=args.max_df_ratio,
    )
    averages = average_term_impacts(filtered)
    log(
        f"retained dimensions={source_stats['dimensions']} "
        f"postings={source_stats['postings']}"
    )

    dense_rows = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    id_to_document = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    dense_neighbors = np.asarray(
        [
            [id_to_document[doc_id] for doc_id in row[:256]]
            for row in dense_rows
        ],
        dtype=np.int64,
    )
    score_matrix = query_matrix @ doc_matrix.T

    surfaces: dict[str, list[np.ndarray]] = {name: [] for name in VARIANTS}
    costs: dict[str, list[tuple[int, int]]] = {name: [] for name in VARIANTS}
    term_counts = []
    for query_index, query in enumerate(queries):
        route, _scores, route_reads, route_probes = route_candidates(
            route_index,
            query_matrix[query_index],
            candidate_budget=args.route_budget,
        )
        route_set = set(route.tolist())
        terms = query_term_counts(
            query.text,
            averages,
            limit=args.query_terms,
        )
        scores, lexical_reads = score_terms(filtered, terms)
        lexical = top_scored(scores, limit=args.lexical_reserve)
        lexical_unique = top_scored(
            scores,
            limit=args.lexical_reserve,
            exclude=route_set,
        )
        lexical_oracle = oracle_scored(
            scores,
            dense_neighbors[query_index],
            limit=args.lexical_reserve,
            exclude=route_set,
        )
        rows = {
            'route1000': route,
            'df_term256': lexical,
            'route_df_term256': combine(route, lexical_unique),
            'route_df_term_oracle256': combine(route, lexical_oracle),
        }
        for variant, candidates in rows.items():
            surfaces[variant].append(candidates)
        costs['route1000'].append((route_reads, route_probes))
        costs['df_term256'].append((lexical_reads, len(terms)))
        combined_cost = (
            route_reads + lexical_reads,
            route_probes + len(terms),
        )
        costs['route_df_term256'].append(combined_cost)
        costs['route_df_term_oracle256'].append(combined_cost)
        term_counts.append(len(terms))

    surface_artifact = save_surface(
        args.output_dir / 'candidate_surface.npz',
        surfaces,
    )
    qrels, qrels_identity = load_matching_qrels(
        reference_root / 'quality_qrels.json',
        dataset='fiqa',
        query_ids=query_ids,
        doc_ids=doc_ids,
    )
    qrel_indices = [
        index for index, query_id in enumerate(query_ids) if query_id in qrels
    ]
    accumulators = {name: new_accumulator() for name in VARIANTS}
    for query_index in qrel_indices:
        query_id = query_ids[query_index]
        for variant in VARIANTS:
            candidates = surfaces[variant][query_index]
            reads, probes = costs[variant][query_index]
            ranking = ordered_ids(
                doc_ids,
                candidates,
                score_matrix[query_index, candidates],
                limit=args.candidate_k,
            )
            record_variant(
                accumulators[variant],
                ranking=ranking,
                candidates=candidates,
                dense=dense_rows[query_index],
                qrel=qrels[query_id],
                posting_reads=reads,
                probes=probes,
                doc_ids=doc_ids,
            )
    variants = {
        name: summarize_variant(accumulator)
        for name, accumulator in accumulators.items()
    }
    exact = evaluate_exact_dense(
        qrel_indices,
        dense_rows=dense_rows,
        query_ids=query_ids,
        doc_ids=doc_ids,
        qrels=qrels,
    )
    m1565 = json.loads(args.m1565_summary.read_text(encoding='utf-8'))
    route_parity = row_delta(
        variants['route1000'],
        m1565['frontier']['1000']['centroid'],
    )
    gate = evaluate_gate(
        variants=variants,
        exact=exact,
        route_parity=route_parity,
        document_count=len(documents),
    )
    source_stats['query_terms_mean'] = statistics.fmean(term_counts)
    source_stats['query_terms_p95'] = float(np.percentile(term_counts, 95))
    payload = {
        'schema': SCHEMA,
        'decision': gate['decision'],
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'dataset': {
            'dataset': 'fiqa',
            'documents': len(documents),
            'queries': len(queries),
            'qrel_queries': len(qrel_indices),
            'qrels_identity': qrels_identity,
        },
        'candidate_surface': surface_artifact,
        'source_stats': source_stats,
        'route1000_parity': route_parity,
        'exact_dense': exact,
        'variants': variants,
        'gate': gate,
    }
    summary_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1567_summary', artifact_object=summary_path)
        task.upload_artifact('m1567_report', artifact_object=report_path)
        task.close()
    log(f"decision={payload['decision']} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
