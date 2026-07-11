#!/usr/bin/env python3
"""Audit dense-teacher document-term admission on held-out queries."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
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
from research_sae_m1561_query_document_route_source import split_query_indices
from research_sae_m1563_soar_spilled_route import load_matching_qrels
from audit_m1566_hi2_unified_source import (
    build_full_bm25,
    combine,
    file_sha256,
    oracle_scored,
    query_term_counts,
    row_delta,
    save_surface,
    score_terms,
    select_document_terms,
    term_impact,
    top_scored,
)
from research_sae_m393_mteb_tail_bm25_eval import BM25Index


SCHEMA = 'm1568_document_term_admission_v1'
SPLIT_SEEDS = (1568, 2568, 3568)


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
    parser.add_argument('--teacher-k', type=int, default=256)
    parser.add_argument('--train-fraction', type=float, default=0.5)
    parser.add_argument('--split-seeds', default='1568,2568,3568')
    parser.add_argument('--bm25-k1', type=float, default=0.82)
    parser.add_argument('--bm25-b', type=float, default=0.68)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--clearml-project', default='II42/M1568')
    parser.add_argument(
        '--clearml-task',
        default='m1568a-document-term-admission',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1568] {message}', flush=True)


def parse_seeds(raw: str) -> tuple[int, ...]:
    seeds = tuple(int(value.strip()) for value in raw.split(',') if value)
    if seeds != SPLIT_SEEDS:
        raise ValueError(f'M1568 split seeds must be {SPLIT_SEEDS}')
    return seeds


def document_term_rows(
    index: BM25Index,
) -> list[dict[str, tuple[int, float]]]:
    rows: list[dict[str, tuple[int, float]]] = [
        {} for _ in range(index.doc_count)
    ]
    for term, posting in index.postings.items():
        for document, frequency in posting:
            rows[document][term] = (
                frequency,
                term_impact(
                    index,
                    term=term,
                    document=document,
                    frequency=frequency,
                ),
            )
    return rows


def teacher_term_index(
    full: BM25Index,
    document_terms: Sequence[Mapping[str, tuple[int, float]]],
    queries: Sequence[TextRow],
    dense_neighbors: np.ndarray,
    source_queries: Sequence[int],
    *,
    query_term_limit: int,
    document_term_limit: int,
) -> tuple[BM25Index, dict[str, float], dict[str, Any]]:
    averages = {
        term: statistics.fmean(
            term_impact(
                full,
                term=term,
                document=document,
                frequency=frequency,
            )
            for document, frequency in posting
        )
        for term, posting in full.postings.items()
    }
    mass: list[dict[str, float]] = [defaultdict(float) for _ in document_terms]
    teacher_pairs = 0
    teacher_term_edges = 0
    for query_index in source_queries:
        query_terms = query_term_counts(
            queries[int(query_index)].text,
            averages,
            limit=query_term_limit,
        )
        for rank, document in enumerate(
            dense_neighbors[int(query_index), :].tolist()
        ):
            weight = 1.0 / math.log2(rank + 2.0)
            available = document_terms[int(document)]
            matched = 0
            for term in query_terms:
                if term not in available:
                    continue
                mass[int(document)][term] += weight
                matched += 1
            teacher_pairs += 1
            teacher_term_edges += matched

    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    impact_sum: dict[str, float] = defaultdict(float)
    impact_count: dict[str, int] = defaultdict(int)
    observed_documents = 0
    selected_teacher_edges = 0
    for document, terms in enumerate(document_terms):
        ranked = sorted(
            terms.items(),
            key=lambda item: (
                -mass[document].get(item[0], 0.0),
                -item[1][1],
                item[0],
            ),
        )[:document_term_limit]
        if mass[document]:
            observed_documents += 1
        for term, (frequency, impact) in ranked:
            postings[term].append((document, frequency))
            impact_sum[term] += impact
            impact_count[term] += 1
            selected_teacher_edges += int(mass[document].get(term, 0.0) > 0.0)
    selected_averages = {
        term: impact_sum[term] / impact_count[term]
        for term in impact_sum
    }
    dfs = [len(posting) for posting in postings.values()]
    index = BM25Index(
        postings=dict(postings),
        doc_lengths=full.doc_lengths,
        idf=full.idf,
        avg_doc_length=full.avg_doc_length,
        doc_count=full.doc_count,
        k1=full.k1,
        b=full.b,
    )
    return index, selected_averages, {
        'source_queries': len(source_queries),
        'teacher_pairs': teacher_pairs,
        'teacher_term_edges': teacher_term_edges,
        'observed_documents': observed_documents,
        'observed_document_fraction': observed_documents / float(full.doc_count),
        'selected_teacher_edges': selected_teacher_edges,
        'dimensions': len(postings),
        'postings': sum(dfs),
        'max_df_ratio': max(dfs, default=0) / float(full.doc_count),
    }


def source_candidates(
    index: BM25Index,
    averages: Mapping[str, float],
    queries: Sequence[TextRow],
    dense_neighbors: np.ndarray,
    route_rows: Sequence[np.ndarray],
    route_costs: Sequence[tuple[int, int]],
    query_indices: Sequence[int],
    *,
    query_term_limit: int,
    lexical_reserve: int,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[tuple[int, int]],
]:
    deterministic = []
    oracle = []
    costs = []
    for query_index in query_indices:
        query_index = int(query_index)
        route = route_rows[query_index]
        route_set = set(route.tolist())
        terms = query_term_counts(
            queries[query_index].text,
            averages,
            limit=query_term_limit,
        )
        scores, lexical_reads = score_terms(index, terms)
        lexical = top_scored(
            scores,
            limit=lexical_reserve,
            exclude=route_set,
        )
        lexical_oracle = oracle_scored(
            scores,
            dense_neighbors[query_index],
            limit=lexical_reserve,
            exclude=route_set,
        )
        deterministic.append(combine(route, lexical))
        oracle.append(combine(route, lexical_oracle))
        route_reads, route_probes = route_costs[query_index]
        costs.append((
            route_reads + lexical_reads,
            route_probes + len(terms),
        ))
    return deterministic, oracle, costs


def evaluate_candidates(
    candidates: Sequence[np.ndarray],
    costs: Sequence[tuple[int, int]],
    query_indices: Sequence[int],
    *,
    score_matrix: np.ndarray,
    dense_rows: Sequence[Sequence[str]],
    query_ids: Sequence[str],
    doc_ids: Sequence[str],
    qrels: Mapping[str, dict[str, float]],
    candidate_k: int,
) -> dict[str, Any]:
    accumulator = new_accumulator()
    for offset, query_index in enumerate(query_indices):
        query_index = int(query_index)
        query_id = query_ids[query_index]
        if query_id not in qrels:
            continue
        selected = candidates[offset]
        reads, probes = costs[offset]
        ranking = ordered_ids(
            doc_ids,
            selected,
            score_matrix[query_index, selected],
            limit=candidate_k,
        )
        record_variant(
            accumulator,
            ranking=ranking,
            candidates=selected,
            dense=dense_rows[query_index],
            qrel=qrels[query_id],
            posting_reads=reads,
            probes=probes,
            doc_ids=doc_ids,
        )
    return summarize_variant(accumulator)


def mean_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output = {}
    for key, value in rows[0].items():
        if isinstance(value, Mapping):
            output[key] = mean_rows([row[key] for row in rows])
        elif isinstance(value, (int, float)):
            output[key] = statistics.fmean(float(row[key]) for row in rows)
    return output


def evaluate_gate(
    *,
    transductive: Mapping[str, Any],
    splits: Sequence[Mapping[str, Any]],
    route_parity: Mapping[str, Any],
    document_count: int,
) -> dict[str, Any]:
    trans_base = transductive['unsup_oracle']
    trans_teacher = transductive['teacher_oracle']
    trans_checks = {
        'o100': trans_teacher['dense_overlap_at_100'] >= 0.98,
        'o256': trans_teacher['dense_overlap_at_256'] >= 0.95,
        'reads': trans_teacher['posting_read_ratio_mean'] <= 0.30,
        'union': (
            trans_teacher['raw_union_ratio_mean']
            <= 1256.0 / float(document_count) + 1.0e-12
        ),
        'o100_gain': (
            trans_teacher['dense_overlap_at_100']
            - trans_base['dense_overlap_at_100']
        ) >= 0.08,
        'o256_gain': (
            trans_teacher['dense_overlap_at_256']
            - trans_base['dense_overlap_at_256']
        ) >= 0.10,
    }
    mean_base = mean_rows([row['variants']['unsup_oracle'] for row in splits])
    mean_teacher = mean_rows([
        row['variants']['teacher_oracle'] for row in splits
    ])
    split_gains = [
        {
            'seed': row['seed'],
            'o100': (
                row['variants']['teacher_oracle']['dense_overlap_at_100']
                - row['variants']['unsup_oracle']['dense_overlap_at_100']
            ),
            'o256': (
                row['variants']['teacher_oracle']['dense_overlap_at_256']
                - row['variants']['unsup_oracle']['dense_overlap_at_256']
            ),
        }
        for row in splits
    ]
    heldout_checks = {
        'o100': mean_teacher['dense_overlap_at_100'] >= 0.95,
        'o256': mean_teacher['dense_overlap_at_256'] >= 0.90,
        'reads': all(
            row['variants']['teacher_oracle']['posting_read_ratio_mean'] <= 0.30
            for row in splits
        ),
        'union': all(
            row['variants']['teacher_oracle']['raw_union_ratio_mean']
            <= 1256.0 / float(document_count) + 1.0e-12
            for row in splits
        ),
        'o100_gain': (
            mean_teacher['dense_overlap_at_100']
            - mean_base['dense_overlap_at_100']
        ) >= 0.08,
        'o256_gain': (
            mean_teacher['dense_overlap_at_256']
            - mean_base['dense_overlap_at_256']
        ) >= 0.10,
        'all_splits_o100_positive': all(row['o100'] > 0.0 for row in split_gains),
        'all_splits_o256_positive': all(row['o256'] > 0.0 for row in split_gains),
    }
    integrity = {
        'route1000_parity': route_parity['maximum_absolute_delta'] <= 1.0e-9,
    }
    if not all(integrity.values()):
        decision = 'stop_m1568_integrity_failure'
    elif not all(trans_checks.values()):
        decision = 'stop_document_term_admission_capacity'
    elif not all(heldout_checks.values()):
        decision = 'stop_document_term_admission_transfer'
    else:
        decision = 'authorize_cross_corpus_term_selector_training'
    return {
        'decision': decision,
        'integrity': integrity,
        'transductive': trans_checks,
        'heldout': heldout_checks,
        'heldout_mean': {
            'unsup_oracle': mean_base,
            'teacher_oracle': mean_teacher,
        },
        'split_gains': split_gains,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1568 Document-Term Admission',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Transductive Ceiling',
        '',
        '```json',
        json.dumps(payload['transductive'], indent=2, sort_keys=True),
        '```',
        '',
        '## Held-Out Splits',
        '',
        '```json',
        json.dumps(payload['splits'], indent=2, sort_keys=True),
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
        raise ValueError('M1568 is fixed to official FiQA')
    if (
        args.route_budget != 1000
        or args.lexical_reserve != 256
        or args.document_terms != 15
        or args.query_terms != 32
        or args.teacher_k != 256
        or args.train_fraction != 0.5
        or args.bm25_k1 != 0.82
        or args.bm25_b != 0.68
    ):
        raise ValueError('M1568 frozen source configuration changed')
    if file_sha256(args.basis) != args.basis_sha256:
        raise ValueError('M1568 route basis SHA-256 mismatch')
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
        raise ValueError('M1568 document IDs do not match the route basis')
    if [row.row_id for row in queries] != query_ids:
        raise ValueError('M1568 query IDs do not match the route basis')

    log('building full and unsupervised term15 indexes')
    full = build_full_bm25(documents, k1=args.bm25_k1, b=args.bm25_b)
    document_terms = document_term_rows(full)
    unsup_index, unsup_averages, unsup_stats = select_document_terms(
        full,
        count=args.document_terms,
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
            [id_to_document[doc_id] for doc_id in row[:args.teacher_k]]
            for row in dense_rows
        ],
        dtype=np.int64,
    )
    score_matrix = query_matrix @ doc_matrix.T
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

    all_queries = np.arange(len(queries), dtype=np.int64)
    unsup_det_all, unsup_oracle_all, unsup_costs_all = source_candidates(
        unsup_index,
        unsup_averages,
        queries,
        dense_neighbors,
        route_rows,
        route_costs,
        all_queries,
        query_term_limit=args.query_terms,
        lexical_reserve=args.lexical_reserve,
    )
    log('building transductive dense-teacher term index')
    trans_index, trans_averages, trans_stats = teacher_term_index(
        full,
        document_terms,
        queries,
        dense_neighbors,
        all_queries,
        query_term_limit=args.query_terms,
        document_term_limit=args.document_terms,
    )
    trans_det, trans_oracle, trans_costs = source_candidates(
        trans_index,
        trans_averages,
        queries,
        dense_neighbors,
        route_rows,
        route_costs,
        all_queries,
        query_term_limit=args.query_terms,
        lexical_reserve=args.lexical_reserve,
    )

    surface_rows: dict[str, list[np.ndarray]] = {
        'unsup_det_all': unsup_det_all,
        'unsup_oracle_all': unsup_oracle_all,
        'teacher_det_all': trans_det,
        'teacher_oracle_all': trans_oracle,
    }
    split_sources = []
    for seed in seeds:
        train, heldout = split_query_indices(
            len(queries),
            train_fraction=args.train_fraction,
            seed=seed,
        )
        log(f'building split={seed} train={len(train)} heldout={len(heldout)}')
        teacher_index, teacher_averages, teacher_stats = teacher_term_index(
            full,
            document_terms,
            queries,
            dense_neighbors,
            train,
            query_term_limit=args.query_terms,
            document_term_limit=args.document_terms,
        )
        teacher_det, teacher_oracle, teacher_costs = source_candidates(
            teacher_index,
            teacher_averages,
            queries,
            dense_neighbors,
            route_rows,
            route_costs,
            heldout,
            query_term_limit=args.query_terms,
            lexical_reserve=args.lexical_reserve,
        )
        unsup_det = [unsup_det_all[int(index)] for index in heldout]
        unsup_oracle = [unsup_oracle_all[int(index)] for index in heldout]
        unsup_costs = [unsup_costs_all[int(index)] for index in heldout]
        prefix = f'split_{seed}'
        surface_rows[f'{prefix}_unsup_det'] = unsup_det
        surface_rows[f'{prefix}_unsup_oracle'] = unsup_oracle
        surface_rows[f'{prefix}_teacher_det'] = teacher_det
        surface_rows[f'{prefix}_teacher_oracle'] = teacher_oracle
        split_sources.append({
            'seed': seed,
            'train_indices': train,
            'heldout_indices': heldout,
            'teacher_stats': teacher_stats,
            'candidates': {
                'unsup_det': unsup_det,
                'unsup_oracle': unsup_oracle,
                'teacher_det': teacher_det,
                'teacher_oracle': teacher_oracle,
            },
            'costs': {
                'unsup': unsup_costs,
                'teacher': teacher_costs,
            },
        })

    surface_artifact = save_surface(
        args.output_dir / 'candidate_surface.npz',
        surface_rows,
    )
    qrels, qrels_identity = load_matching_qrels(
        reference_root / 'quality_qrels.json',
        dataset='fiqa',
        query_ids=query_ids,
        doc_ids=doc_ids,
    )
    transductive = {
        'unsup_det': evaluate_candidates(
            unsup_det_all,
            unsup_costs_all,
            all_queries,
            score_matrix=score_matrix,
            dense_rows=dense_rows,
            query_ids=query_ids,
            doc_ids=doc_ids,
            qrels=qrels,
            candidate_k=args.candidate_k,
        ),
        'unsup_oracle': evaluate_candidates(
            unsup_oracle_all,
            unsup_costs_all,
            all_queries,
            score_matrix=score_matrix,
            dense_rows=dense_rows,
            query_ids=query_ids,
            doc_ids=doc_ids,
            qrels=qrels,
            candidate_k=args.candidate_k,
        ),
        'teacher_det': evaluate_candidates(
            trans_det,
            trans_costs,
            all_queries,
            score_matrix=score_matrix,
            dense_rows=dense_rows,
            query_ids=query_ids,
            doc_ids=doc_ids,
            qrels=qrels,
            candidate_k=args.candidate_k,
        ),
        'teacher_oracle': evaluate_candidates(
            trans_oracle,
            trans_costs,
            all_queries,
            score_matrix=score_matrix,
            dense_rows=dense_rows,
            query_ids=query_ids,
            doc_ids=doc_ids,
            qrels=qrels,
            candidate_k=args.candidate_k,
        ),
    }
    splits = []
    for source in split_sources:
        heldout = source['heldout_indices']
        variants = {
            'unsup_det': evaluate_candidates(
                source['candidates']['unsup_det'],
                source['costs']['unsup'],
                heldout,
                score_matrix=score_matrix,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
                candidate_k=args.candidate_k,
            ),
            'unsup_oracle': evaluate_candidates(
                source['candidates']['unsup_oracle'],
                source['costs']['unsup'],
                heldout,
                score_matrix=score_matrix,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
                candidate_k=args.candidate_k,
            ),
            'teacher_det': evaluate_candidates(
                source['candidates']['teacher_det'],
                source['costs']['teacher'],
                heldout,
                score_matrix=score_matrix,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
                candidate_k=args.candidate_k,
            ),
            'teacher_oracle': evaluate_candidates(
                source['candidates']['teacher_oracle'],
                source['costs']['teacher'],
                heldout,
                score_matrix=score_matrix,
                dense_rows=dense_rows,
                query_ids=query_ids,
                doc_ids=doc_ids,
                qrels=qrels,
                candidate_k=args.candidate_k,
            ),
        }
        splits.append({
            'seed': source['seed'],
            'train_queries': len(source['train_indices']),
            'heldout_queries': len(heldout),
            'teacher_stats': source['teacher_stats'],
            'variants': variants,
        })

    m1565 = json.loads(args.m1565_summary.read_text(encoding='utf-8'))
    route_accumulator = new_accumulator()
    for query_index, route in enumerate(route_rows):
        reads, probes = route_costs[query_index]
        ranking = ordered_ids(
            doc_ids,
            route,
            score_matrix[query_index, route],
            limit=args.candidate_k,
        )
        record_variant(
            route_accumulator,
            ranking=ranking,
            candidates=route,
            dense=dense_rows[query_index],
            qrel=qrels[query_ids[query_index]],
            posting_reads=reads,
            probes=probes,
            doc_ids=doc_ids,
        )
    route_parity = row_delta(
        summarize_variant(route_accumulator),
        m1565['frontier']['1000']['centroid'],
    )
    gate = evaluate_gate(
        transductive=transductive,
        splits=splits,
        route_parity=route_parity,
        document_count=len(documents),
    )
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
            'qrel_queries': len(qrels),
            'qrels_identity': qrels_identity,
        },
        'candidate_surface': surface_artifact,
        'source_stats': {
            'unsup_term15': unsup_stats,
            'transductive_teacher': trans_stats,
        },
        'route1000_parity': route_parity,
        'transductive': transductive,
        'splits': splits,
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
        task.upload_artifact('m1568_summary', artifact_object=summary_path)
        task.upload_artifact('m1568_report', artifact_object=report_path)
        task.close()
    log(f"decision={payload['decision']} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
