#!/usr/bin/env python3
"""Audit exact impact-ordered access over the frozen M1568 source."""

from __future__ import annotations

import argparse
import heapq
import json
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from audit_m1566_hi2_unified_source import (
    build_full_bm25,
    combine,
    file_sha256,
    query_term_counts,
    score_terms,
    term_impact,
    top_scored,
)
from audit_m1568_document_term_admission import (
    document_term_rows,
    teacher_term_index,
)
from build_m1520_ursi_codebook import iter_text_rows
from research_sae_m1540_latent_terms_reproduction import init_clearml
from research_sae_m1541_pooled_dense_posting_capacity import (
    dense_rankings,
)
from research_sae_m1542_corpus_route_posting_capacity import route_candidates
from research_sae_m1560_dense_neighborhood_posting import (
    build_assigned_route_index,
)
from research_sae_m1561_query_document_route_source import split_query_indices


SCHEMA = 'm1569_impact_ordered_access_v1'
SPLIT_SEEDS = (1568, 2568, 3568)
M1568_SURFACE_SHA256 = (
    '960f53e488444704dc6c7f54921354ef4f3606571529224b192a60ab131dad20'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', type=Path, required=True)
    parser.add_argument('--basis-sha256', required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--m1568-summary', type=Path, required=True)
    parser.add_argument('--m1568-surface', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa')
    parser.add_argument('--route-budget', type=int, default=1000)
    parser.add_argument('--lexical-reserve', type=int, default=256)
    parser.add_argument('--document-terms', type=int, default=15)
    parser.add_argument('--query-terms', type=int, default=32)
    parser.add_argument('--teacher-k', type=int, default=256)
    parser.add_argument('--train-fraction', type=float, default=0.5)
    parser.add_argument('--split-seeds', default='1568,2568,3568')
    parser.add_argument('--check-stride', type=int, default=256)
    parser.add_argument('--bm25-k1', type=float, default=0.82)
    parser.add_argument('--bm25-b', type=float, default=0.68)
    parser.add_argument('--clearml-project', default='II42/M1569')
    parser.add_argument(
        '--clearml-task',
        default='m1569a-impact-ordered-access',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1569] {message}', flush=True)


def parse_seeds(raw: str) -> tuple[int, ...]:
    seeds = tuple(int(value.strip()) for value in raw.split(',') if value)
    if seeds != SPLIT_SEEDS:
        raise ValueError(f'M1569 split seeds must be {SPLIT_SEEDS}')
    return seeds


def impact_postings(
    index: Any,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    output = {}
    for term, posting in index.postings.items():
        rows = sorted(
            (
                (
                    int(document),
                    term_impact(
                        index,
                        term=term,
                        document=int(document),
                        frequency=int(frequency),
                    ),
                )
                for document, frequency in posting
            ),
            key=lambda row: (-row[1], row[0]),
        )
        output[term] = (
            np.asarray([row[0] for row in rows], dtype=np.int32),
            np.asarray([row[1] for row in rows], dtype=np.float32),
        )
    return output


def stable_top_set(
    scores: np.ndarray,
    masks: np.ndarray,
    seen_documents: Sequence[int],
    frontiers: np.ndarray,
    excluded: np.ndarray,
    *,
    limit: int,
) -> bool:
    if len(seen_documents) < limit:
        return False
    documents = np.asarray(seen_documents, dtype=np.int64)
    eligible = ~excluded[documents]
    documents = documents[eligible]
    if documents.size < limit:
        return False
    values = scores[documents]
    boundary = float(np.partition(values, values.size - limit)[-limit])
    higher = values > boundary
    equal_documents = np.sort(documents[values == boundary])
    equal_needed = limit - int(np.count_nonzero(higher))
    top_equal = equal_documents[:equal_needed]
    top = higher | (
        (values == boundary) & np.isin(documents, top_equal, assume_unique=False)
    )

    outside_documents = documents[~top]
    unseen_upper = float(np.sum(frontiers, dtype=np.float64))
    outside_upper = unseen_upper
    if outside_documents.size:
        upper = scores[outside_documents].astype(np.float64, copy=True)
        outside_masks = masks[outside_documents]
        for term_index, frontier in enumerate(frontiers.tolist()):
            if frontier <= 0.0:
                continue
            missing = (outside_masks & (np.uint32(1) << term_index)) == 0
            upper[missing] += float(frontier)
        outside_upper = max(outside_upper, float(np.max(upper)))
    return boundary > outside_upper + 1.0e-12


def impact_top_scored(
    postings: Mapping[str, tuple[np.ndarray, np.ndarray]],
    terms: Mapping[str, int],
    *,
    document_count: int,
    limit: int,
    exclude: set[int],
    check_stride: int,
) -> tuple[np.ndarray, int, bool]:
    active = []
    for term in sorted(terms):
        posting = postings.get(term)
        if posting is None or posting[0].size == 0:
            continue
        documents, impacts = posting
        query_frequency = float(terms[term])
        active.append((documents, impacts * query_frequency))
    if not active:
        return np.empty((0,), dtype=np.int64), 0, True
    if len(active) > 32:
        raise ValueError('M1569 supports at most 32 active query terms')

    scores = np.zeros((document_count,), dtype=np.float32)
    masks = np.zeros((document_count,), dtype=np.uint32)
    seen = np.zeros((document_count,), dtype=bool)
    seen_documents: list[int] = []
    excluded = np.zeros((document_count,), dtype=bool)
    if exclude:
        excluded[np.asarray(sorted(exclude), dtype=np.int64)] = True
    positions = np.zeros((len(active),), dtype=np.int64)
    frontiers = np.asarray(
        [float(impacts[0]) for _documents, impacts in active],
        dtype=np.float64,
    )
    heap = [
        (-float(impacts[0]), term_index)
        for term_index, (_documents, impacts) in enumerate(active)
    ]
    heapq.heapify(heap)
    reads = 0
    stopped_early = False
    next_check = max(limit, check_stride)
    while heap:
        negative_impact, term_index = heapq.heappop(heap)
        documents, impacts = active[term_index]
        position = int(positions[term_index])
        document = int(documents[position])
        impact = -negative_impact
        if not seen[document]:
            seen[document] = True
            seen_documents.append(document)
        scores[document] += impact
        masks[document] |= np.uint32(1) << term_index
        reads += 1

        position += 1
        positions[term_index] = position
        if position < impacts.size:
            next_impact = float(impacts[position])
            frontiers[term_index] = next_impact
            heapq.heappush(heap, (-next_impact, term_index))
        else:
            frontiers[term_index] = 0.0

        if reads < next_check:
            continue
        if stable_top_set(
            scores,
            masks,
            seen_documents,
            frontiers,
            excluded,
            limit=limit,
        ):
            stopped_early = True
            break
        next_check += check_stride

    return (
        top_scored(scores, limit=limit, exclude=exclude),
        reads,
        stopped_early,
    )


def exact_set_delta(left: np.ndarray, right: np.ndarray) -> int:
    return len(set(left.tolist()) ^ set(right.tolist()))


def percentile(values: Sequence[int], quantile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), quantile))


def audit_source(
    *,
    name: str,
    index: Any,
    averages: Mapping[str, float],
    queries: Sequence[Any],
    query_indices: Sequence[int],
    route_rows: Sequence[np.ndarray],
    route_costs: Sequence[tuple[int, int]],
    expected_surface: np.ndarray,
    expected_counts: np.ndarray,
    query_term_limit: int,
    lexical_reserve: int,
    check_stride: int,
) -> tuple[dict[str, Any], np.ndarray]:
    log(f'building impact order for {name}')
    postings = impact_postings(index)
    document_count = index.doc_count
    scan_reads = []
    impact_reads = []
    combined_reads = []
    lexical_deltas = []
    surface_deltas = []
    early_stops = 0
    read_rows = []
    for offset, raw_query_index in enumerate(query_indices):
        query_index = int(raw_query_index)
        route = route_rows[query_index]
        route_set = set(route.tolist())
        terms = query_term_counts(
            queries[query_index].text,
            averages,
            limit=query_term_limit,
        )
        full_scores, full_reads = score_terms(index, terms)
        full = top_scored(
            full_scores,
            limit=lexical_reserve,
            exclude=route_set,
        )
        impact, decoded, stopped_early = impact_top_scored(
            postings,
            terms,
            document_count=document_count,
            limit=lexical_reserve,
            exclude=route_set,
            check_stride=check_stride,
        )
        expected = expected_surface[offset, :int(expected_counts[offset])]
        lexical_delta = exact_set_delta(full, impact)
        surface_delta = exact_set_delta(combine(route, impact), expected)
        route_reads = int(route_costs[query_index][0])
        scan_reads.append(route_reads + int(full_reads))
        impact_reads.append(int(decoded))
        combined_reads.append(route_reads + int(decoded))
        lexical_deltas.append(lexical_delta)
        surface_deltas.append(surface_delta)
        early_stops += int(stopped_early)
        read_rows.append((query_index, int(full_reads), int(decoded)))
    result = {
        'queries': len(query_indices),
        'lexical_set_max_symmetric_difference': max(lexical_deltas, default=0),
        'surface_set_max_symmetric_difference': max(surface_deltas, default=0),
        'early_stop_fraction': early_stops / float(max(len(query_indices), 1)),
        'scan_combined_read_ratio_mean': (
            statistics.fmean(scan_reads) / float(document_count)
        ),
        'scan_combined_read_ratio_p95': (
            percentile(scan_reads, 95) / float(document_count)
        ),
        'impact_combined_read_ratio_mean': (
            statistics.fmean(combined_reads) / float(document_count)
        ),
        'impact_combined_read_ratio_p95': (
            percentile(combined_reads, 95) / float(document_count)
        ),
        'impact_lexical_reads_mean': statistics.fmean(impact_reads),
        'impact_lexical_reads_p95': percentile(impact_reads, 95),
        'mean_read_reduction': 1.0 - (
            statistics.fmean(combined_reads) / statistics.fmean(scan_reads)
        ),
    }
    return result, np.asarray(read_rows, dtype=np.int32)


def evaluate_gate(scopes: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    parity = {
        name: (
            row['lexical_set_max_symmetric_difference'] == 0
            and row['surface_set_max_symmetric_difference'] == 0
        )
        for name, row in scopes.items()
    }
    cost = {
        name: row['impact_combined_read_ratio_mean'] <= 0.30
        for name, row in scopes.items()
    }
    if not all(parity.values()):
        decision = 'stop_m1569_integrity_failure'
    elif not all(cost.values()):
        decision = 'stop_impact_ordered_exact_term_source_cost'
    else:
        decision = 'authorize_document_term_budget_frontier'
    return {
        'decision': decision,
        'parity': parity,
        'cost': cost,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1569 Exact Impact-Ordered Access',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Scopes',
        '',
        '```json',
        json.dumps(payload['scopes'], indent=2, sort_keys=True),
        '```',
        '',
        '## Gate',
        '',
        '```json',
        json.dumps(payload['gate'], indent=2, sort_keys=True),
        '```',
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.time()
    seeds = parse_seeds(args.split_seeds)
    if args.datasets != 'fiqa':
        raise ValueError('M1569 is fixed to official FiQA')
    if (
        args.route_budget != 1000
        or args.lexical_reserve != 256
        or args.document_terms != 15
        or args.query_terms != 32
        or args.teacher_k != 256
        or args.train_fraction != 0.5
        or args.check_stride != 256
        or args.bm25_k1 != 0.82
        or args.bm25_b != 0.68
    ):
        raise ValueError('M1569 frozen access configuration changed')
    if file_sha256(args.basis) != args.basis_sha256:
        raise ValueError('M1569 route basis SHA-256 mismatch')
    if file_sha256(args.m1568_surface) != M1568_SURFACE_SHA256:
        raise ValueError('M1569 M1568 candidate surface SHA-256 mismatch')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task = init_clearml(args)

    m1568 = json.loads(args.m1568_summary.read_text(encoding='utf-8'))
    if m1568['schema'] != 'm1568_document_term_admission_v1':
        raise ValueError('M1569 requires the frozen M1568 summary')
    persisted = np.load(args.m1568_surface, allow_pickle=False)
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
    documents = list(iter_text_rows(root / 'documents.jsonl', allow_empty=True))
    queries = list(iter_text_rows(root / 'queries.jsonl'))
    if [row.row_id for row in documents] != doc_ids:
        raise ValueError('M1569 document IDs do not match the route basis')
    if [row.row_id for row in queries] != query_ids:
        raise ValueError('M1569 query IDs do not match the route basis')

    full = build_full_bm25(documents, k1=args.bm25_k1, b=args.bm25_b)
    document_terms = document_term_rows(full)
    dense_rows = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.teacher_k,
    )
    id_to_document = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    dense_neighbors = np.asarray(
        [
            [id_to_document[doc_id] for doc_id in row]
            for row in dense_rows
        ],
        dtype=np.int64,
    )
    route_rows = []
    route_costs = []
    for query_index in range(len(queries)):
        route, _scores, reads, probes = route_candidates(
            route_index,
            query_matrix[query_index],
            candidate_budget=args.route_budget,
        )
        route_rows.append(route)
        route_costs.append((reads, probes))

    scopes = {}
    read_surfaces = {}
    all_queries = np.arange(len(queries), dtype=np.int64)
    trans_index, trans_averages, _stats = teacher_term_index(
        full,
        document_terms,
        queries,
        dense_neighbors,
        all_queries,
        query_term_limit=args.query_terms,
        document_term_limit=args.document_terms,
    )
    scopes['transductive'], read_surfaces['transductive'] = audit_source(
        name='transductive',
        index=trans_index,
        averages=trans_averages,
        queries=queries,
        query_indices=all_queries,
        route_rows=route_rows,
        route_costs=route_costs,
        expected_surface=persisted['teacher_det_all__candidates'],
        expected_counts=persisted['teacher_det_all__counts'],
        query_term_limit=args.query_terms,
        lexical_reserve=args.lexical_reserve,
        check_stride=args.check_stride,
    )

    for seed in seeds:
        train, heldout = split_query_indices(
            len(queries),
            train_fraction=args.train_fraction,
            seed=seed,
        )
        index, averages, _stats = teacher_term_index(
            full,
            document_terms,
            queries,
            dense_neighbors,
            train,
            query_term_limit=args.query_terms,
            document_term_limit=args.document_terms,
        )
        name = f'heldout_{seed}'
        prefix = f'split_{seed}_teacher_det'
        scopes[name], read_surfaces[name] = audit_source(
            name=name,
            index=index,
            averages=averages,
            queries=queries,
            query_indices=heldout,
            route_rows=route_rows,
            route_costs=route_costs,
            expected_surface=persisted[f'{prefix}__candidates'],
            expected_counts=persisted[f'{prefix}__counts'],
            query_term_limit=args.query_terms,
            lexical_reserve=args.lexical_reserve,
            check_stride=args.check_stride,
        )

    read_surface_path = args.output_dir / 'read_surface.npz'
    np.savez_compressed(read_surface_path, **read_surfaces)
    gate = evaluate_gate(scopes)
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
        },
        'm1568': {
            'decision': m1568['decision'],
            'candidate_surface_sha256': M1568_SURFACE_SHA256,
        },
        'read_surface': {
            'path': str(read_surface_path),
            'sha256': file_sha256(read_surface_path),
            'qrels_free': True,
        },
        'scopes': scopes,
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
        logger = task.get_logger()
        for scope, row in scopes.items():
            logger.report_scalar(
                'impact_read_ratio',
                scope,
                iteration=0,
                value=row['impact_combined_read_ratio_mean'],
            )
            logger.report_scalar(
                'read_reduction',
                scope,
                iteration=0,
                value=row['mean_read_reduction'],
            )
        task.upload_artifact('summary', artifact_object=summary_path)
        task.upload_artifact('read_surface', artifact_object=read_surface_path)
        task.close()
    log(f"decision={payload['decision']}")
    log(f'wrote {summary_path}')


if __name__ == '__main__':
    main()
