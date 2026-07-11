#!/usr/bin/env python3
"""Audit HI2-style semantic and lexical lists in one candidate source."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from build_m1520_ursi_codebook import TextRow, iter_text_rows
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
from research_sae_m393_mteb_tail_bm25_eval import BM25Index, tokenize


SCHEMA = 'm1566_hi2_unified_source_v1'
VARIANTS = (
    'route1000',
    'full_term256',
    'term15_256',
    'route_full_term256',
    'route_full_term_oracle256',
    'route_term15_256',
    'route_term15_oracle256',
)
ROW_METRICS = (
    'dense_overlap_at_10',
    'dense_overlap_at_100',
    'dense_overlap_at_256',
    'posting_read_ratio_mean',
    'raw_union_ratio_mean',
    'route_probes_mean',
)
QUALITY_METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
    'touched_upper_bound',
)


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
    parser.add_argument('--document-terms', type=int, default=15)
    parser.add_argument('--query-terms', type=int, default=32)
    parser.add_argument('--bm25-k1', type=float, default=0.82)
    parser.add_argument('--bm25-b', type=float, default=0.68)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--clearml-project', default='II42/M1566')
    parser.add_argument(
        '--clearml-task',
        default='m1566a-hi2-unified-source',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1566] {message}', flush=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_full_bm25(
    documents: Sequence[TextRow],
    *,
    k1: float,
    b: float,
) -> BM25Index:
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    lengths = np.zeros((len(documents),), dtype=np.float32)
    for document, row in enumerate(documents):
        counts = Counter(tokenize(row.text))
        lengths[document] = float(sum(counts.values()))
        for term, frequency in counts.items():
            postings[term].append((document, int(frequency)))
    average = max(float(np.mean(lengths)), 1.0)
    count = float(max(len(documents), 1))
    idf = {
        term: math.log1p((count - len(rows) + 0.5) / (len(rows) + 0.5))
        for term, rows in postings.items()
    }
    return BM25Index(
        postings=dict(postings),
        doc_lengths=lengths,
        idf=idf,
        avg_doc_length=average,
        doc_count=len(documents),
        k1=k1,
        b=b,
    )


def term_impact(
    index: BM25Index,
    *,
    term: str,
    document: int,
    frequency: int,
) -> float:
    length = float(index.doc_lengths[document])
    denominator = (
        frequency
        + index.k1
        * (1.0 - index.b + index.b * length / index.avg_doc_length)
    )
    return index.idf[term] * (
        frequency * (index.k1 + 1.0) / max(denominator, 1.0e-12)
    )


def select_document_terms(
    full: BM25Index,
    *,
    count: int,
) -> tuple[BM25Index, dict[str, float], dict[str, Any]]:
    by_document: list[list[tuple[str, int, float]]] = [
        [] for _ in range(full.doc_count)
    ]
    for term, posting in full.postings.items():
        for document, frequency in posting:
            by_document[document].append((
                term,
                frequency,
                term_impact(
                    full,
                    term=term,
                    document=document,
                    frequency=frequency,
                ),
            ))
    selected: dict[str, list[tuple[int, int]]] = defaultdict(list)
    impact_sum: dict[str, float] = defaultdict(float)
    impact_count: dict[str, int] = defaultdict(int)
    counts = []
    for document, rows in enumerate(by_document):
        rows.sort(key=lambda item: (-item[2], item[0]))
        chosen = rows[:count]
        counts.append(len(chosen))
        for term, frequency, impact in chosen:
            selected[term].append((document, frequency))
            impact_sum[term] += impact
            impact_count[term] += 1
    averages = {
        term: impact_sum[term] / impact_count[term]
        for term in impact_sum
    }
    output = BM25Index(
        postings=dict(selected),
        doc_lengths=full.doc_lengths,
        idf=full.idf,
        avg_doc_length=full.avg_doc_length,
        doc_count=full.doc_count,
        k1=full.k1,
        b=full.b,
    )
    dfs = [len(rows) for rows in selected.values()]
    return output, averages, {
        'dimensions': len(selected),
        'postings': sum(dfs),
        'postings_per_document_mean': statistics.fmean(counts),
        'postings_per_document_p95': float(np.percentile(counts, 95)),
        'max_df_ratio': max(dfs, default=0) / float(max(full.doc_count, 1)),
    }


def average_term_impacts(index: BM25Index) -> dict[str, float]:
    averages = {}
    for term, posting in index.postings.items():
        values = [
            term_impact(
                index,
                term=term,
                document=document,
                frequency=frequency,
            )
            for document, frequency in posting
        ]
        averages[term] = statistics.fmean(values)
    return averages


def query_term_counts(
    text: str,
    averages: Mapping[str, float],
    *,
    limit: int,
) -> Counter[str]:
    counts = Counter(tokenize(text))
    if len(counts) <= limit:
        return counts
    terms = sorted(
        counts,
        key=lambda term: (-float(averages.get(term, 0.0)), term),
    )[:limit]
    return Counter({term: counts[term] for term in terms})


def score_terms(
    index: BM25Index,
    terms: Mapping[str, int],
) -> tuple[np.ndarray, int]:
    scores = np.zeros((index.doc_count,), dtype=np.float32)
    reads = 0
    for term, query_frequency in terms.items():
        posting = index.postings.get(term, ())
        reads += len(posting)
        for document, frequency in posting:
            scores[document] += float(query_frequency) * term_impact(
                index,
                term=term,
                document=document,
                frequency=frequency,
            )
    return scores, reads


def top_scored(
    scores: np.ndarray,
    *,
    limit: int,
    exclude: set[int] | None = None,
) -> np.ndarray:
    candidates = np.flatnonzero(scores > 0.0)
    if exclude:
        candidates = np.asarray(
            [value for value in candidates.tolist() if int(value) not in exclude],
            dtype=np.int64,
        )
    ordered = sorted(
        candidates.tolist(),
        key=lambda value: (-float(scores[int(value)]), int(value)),
    )[:limit]
    return np.asarray(ordered, dtype=np.int64)


def oracle_scored(
    scores: np.ndarray,
    dense_neighbors: np.ndarray,
    *,
    limit: int,
    exclude: set[int] | None = None,
) -> np.ndarray:
    candidates = np.flatnonzero(scores > 0.0)
    if exclude:
        candidates = np.asarray(
            [value for value in candidates.tolist() if int(value) not in exclude],
            dtype=np.int64,
        )
    ranks = {int(value): rank for rank, value in enumerate(dense_neighbors)}
    ordered = sorted(
        candidates.tolist(),
        key=lambda value: (
            ranks.get(int(value), 1_000_000_000),
            -float(scores[int(value)]),
            int(value),
        ),
    )[:limit]
    return np.asarray(ordered, dtype=np.int64)


def combine(
    semantic: np.ndarray,
    lexical: np.ndarray,
) -> np.ndarray:
    return np.asarray(
        sorted(set(semantic.tolist()) | set(lexical.tolist())),
        dtype=np.int64,
    )


def pad_candidates(
    rows: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray([len(row) for row in rows], dtype=np.int32)
    width = int(counts.max(initial=0))
    padded = np.full((len(rows), width), -1, dtype=np.int32)
    for index, row in enumerate(rows):
        padded[index, :len(row)] = row.astype(np.int32, copy=False)
    return padded, counts


def save_surface(
    path: Path,
    surfaces: Mapping[str, Sequence[np.ndarray]],
) -> dict[str, Any]:
    arrays = {}
    for variant, rows in surfaces.items():
        padded, counts = pad_candidates(rows)
        arrays[f'{variant}__candidates'] = padded
        arrays[f'{variant}__counts'] = counts
    np.savez_compressed(path, **arrays)
    return {
        'path': str(path),
        'bytes': path.stat().st_size,
        'sha256': file_sha256(path),
        'qrels_free': True,
    }


def row_delta(
    observed: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    fields = {}
    for metric in ROW_METRICS:
        fields[metric] = abs(float(observed[metric]) - float(reference[metric]))
    for metric in QUALITY_METRICS:
        fields[f'quality.{metric}'] = abs(
            float(observed['quality'][metric])
            - float(reference['quality'][metric])
        )
    return {
        'maximum_absolute_delta': max(fields.values(), default=0.0),
        'fields': fields,
    }


def metric_ratio(value: float, reference: float) -> float:
    return value / max(reference, 1.0e-12)


def capacity_checks(
    row: Mapping[str, Any],
    exact: Mapping[str, Any],
    *,
    oracle: bool,
    max_union_ratio: float,
) -> dict[str, bool]:
    common = {
        'union': float(row['raw_union_ratio_mean']) <= max_union_ratio + 1.0e-12,
        'reads': float(row['posting_read_ratio_mean']) <= 0.30,
    }
    if oracle:
        return {
            **common,
            'o100': float(row['dense_overlap_at_100']) >= 0.98,
            'o256': float(row['dense_overlap_at_256']) >= 0.95,
        }
    quality = row['quality']
    exact_quality = exact['quality']
    return {
        **common,
        'o10': float(row['dense_overlap_at_10']) >= 0.99,
        'o100': float(row['dense_overlap_at_100']) >= 0.95,
        'o256': float(row['dense_overlap_at_256']) >= 0.90,
        'recall_ratio': metric_ratio(
            float(quality['recall_at_100']),
            float(exact_quality['recall_at_100']),
        ) >= 0.98,
        'ndcg_ratio': metric_ratio(
            float(quality['ndcg_at_10']),
            float(exact_quality['ndcg_at_10']),
        ) >= 0.995,
        'map_ratio': metric_ratio(
            float(quality['map_at_100']),
            float(exact_quality['map_at_100']),
        ) >= 0.995,
        'mrr_ratio': metric_ratio(
            float(quality['mrr_at_20']),
            float(exact_quality['mrr_at_20']),
        ) >= 0.995,
    }


def evaluate_gate(
    *,
    variants: Mapping[str, Any],
    exact: Mapping[str, Any],
    route_parity: Mapping[str, Any],
    document_count: int,
) -> dict[str, Any]:
    max_union_ratio = 1256.0 / float(document_count)
    checks = {
        'term15': capacity_checks(
            variants['route_term15_256'],
            exact,
            oracle=False,
            max_union_ratio=max_union_ratio,
        ),
        'full': capacity_checks(
            variants['route_full_term256'],
            exact,
            oracle=False,
            max_union_ratio=max_union_ratio,
        ),
        'term15_oracle': capacity_checks(
            variants['route_term15_oracle256'],
            exact,
            oracle=True,
            max_union_ratio=max_union_ratio,
        ),
        'full_oracle': capacity_checks(
            variants['route_full_term_oracle256'],
            exact,
            oracle=True,
            max_union_ratio=max_union_ratio,
        ),
    }
    integrity = {'route1000_parity': route_parity['maximum_absolute_delta'] <= 1e-9}
    passed = {name: all(values.values()) for name, values in checks.items()}
    if all(integrity.values()) and passed['term15']:
        decision = 'authorize_term15_protected_tail_replay'
    elif all(integrity.values()) and passed['full']:
        decision = 'authorize_full_term_protected_tail_replay'
    elif all(integrity.values()) and passed['term15_oracle']:
        decision = 'authorize_term15_selector_distillation'
    elif all(integrity.values()) and passed['full_oracle']:
        decision = 'authorize_full_term_selector_distillation'
    elif all(integrity.values()):
        decision = 'stop_hi2_unified_source_capacity'
    else:
        decision = 'stop_m1566_integrity_failure'
    return {
        'decision': decision,
        'integrity': integrity,
        'checks': checks,
        'passed': passed,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1566 HI2 Unified Source Capacity',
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
        raise ValueError('M1566 is fixed to official FiQA')
    if (
        args.route_budget != 1000
        or args.lexical_reserve != 256
        or args.document_terms != 15
        or args.query_terms != 32
        or args.bm25_k1 != 0.82
        or args.bm25_b != 0.68
    ):
        raise ValueError('M1566 frozen source configuration changed')
    if file_sha256(args.basis) != args.basis_sha256:
        raise ValueError('M1566 route basis SHA-256 mismatch')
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
        raise ValueError('M1566 document IDs do not match the route basis')
    if [row.row_id for row in queries] != query_ids:
        raise ValueError('M1566 query IDs do not match the route basis')

    log('building full lexical postings')
    full_index = build_full_bm25(
        documents,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    full_averages = average_term_impacts(full_index)
    log('building term15 lexical postings')
    term15_index, term15_averages, term15_stats = select_document_terms(
        full_index,
        count=args.document_terms,
    )
    full_dfs = [len(rows) for rows in full_index.postings.values()]
    full_stats = {
        'dimensions': len(full_index.postings),
        'postings': sum(full_dfs),
        'postings_per_document_mean': sum(full_dfs) / len(documents),
        'max_df_ratio': max(full_dfs, default=0) / float(len(documents)),
    }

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
    query_term_stats = {'full': [], 'term15': []}
    for query_index, query in enumerate(queries):
        route, _scores, route_reads, route_probes = route_candidates(
            route_index,
            query_matrix[query_index],
            candidate_budget=args.route_budget,
        )
        route_set = set(route.tolist())
        full_terms = query_term_counts(
            query.text,
            full_averages,
            limit=args.query_terms,
        )
        term15_terms = query_term_counts(
            query.text,
            term15_averages,
            limit=args.query_terms,
        )
        full_scores, full_reads = score_terms(full_index, full_terms)
        term15_scores, term15_reads = score_terms(term15_index, term15_terms)
        full = top_scored(full_scores, limit=args.lexical_reserve)
        term15 = top_scored(term15_scores, limit=args.lexical_reserve)
        full_unique = top_scored(
            full_scores,
            limit=args.lexical_reserve,
            exclude=route_set,
        )
        term15_unique = top_scored(
            term15_scores,
            limit=args.lexical_reserve,
            exclude=route_set,
        )
        full_oracle = oracle_scored(
            full_scores,
            dense_neighbors[query_index],
            limit=args.lexical_reserve,
            exclude=route_set,
        )
        term15_oracle = oracle_scored(
            term15_scores,
            dense_neighbors[query_index],
            limit=args.lexical_reserve,
            exclude=route_set,
        )
        rows = {
            'route1000': route,
            'full_term256': full,
            'term15_256': term15,
            'route_full_term256': combine(route, full_unique),
            'route_full_term_oracle256': combine(route, full_oracle),
            'route_term15_256': combine(route, term15_unique),
            'route_term15_oracle256': combine(route, term15_oracle),
        }
        for variant, candidates in rows.items():
            surfaces[variant].append(candidates)
        costs['route1000'].append((route_reads, route_probes))
        costs['full_term256'].append((full_reads, len(full_terms)))
        costs['term15_256'].append((term15_reads, len(term15_terms)))
        for variant in ('route_full_term256', 'route_full_term_oracle256'):
            costs[variant].append((
                route_reads + full_reads,
                route_probes + len(full_terms),
            ))
        for variant in ('route_term15_256', 'route_term15_oracle256'):
            costs[variant].append((
                route_reads + term15_reads,
                route_probes + len(term15_terms),
            ))
        query_term_stats['full'].append(len(full_terms))
        query_term_stats['term15'].append(len(term15_terms))
        if (query_index + 1) % 100 == 0:
            log(f'candidate surfaces {query_index + 1}/{len(queries)}')

    surface_artifact = save_surface(
        args.output_dir / 'candidate_surface.npz',
        surfaces,
    )
    log(f"saved qrels-free surface bytes={surface_artifact['bytes']}")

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
    payload = {
        'schema': SCHEMA,
        'decision': gate['decision'],
        'elapsed_seconds': time.time() - started,
        'literature_basis': 'arXiv:2210.05521',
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
        'basis': {
            'path': str(args.basis),
            'sha256': args.basis_sha256,
        },
        'candidate_surface': surface_artifact,
        'source_stats': {
            'full': full_stats,
            'term15': term15_stats,
            'query_terms': {
                name: {
                    'mean': statistics.fmean(values),
                    'p95': float(np.percentile(values, 95)),
                }
                for name, values in query_term_stats.items()
            },
        },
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
        task.upload_artifact('m1566_summary', artifact_object=summary_path)
        task.upload_artifact('m1566_report', artifact_object=report_path)
        task.close()
    log(f"decision={payload['decision']} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
