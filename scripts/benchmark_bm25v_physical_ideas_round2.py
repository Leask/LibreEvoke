#!/usr/bin/env python3
"""Explore BM25v round-2 physical ideas before choosing a route."""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import benchmark_bm25v_deep_engine_exploration as deep
import benchmark_bm25v_graph_entry_selection as phase2
import bm25v_rabitq8_entry as rabitq8_entry


DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/'
    'bm25v_snowflake_pg_phase4_15x20k_q300',
)
DEFAULT_BEIR_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/beir_official',
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-physical-ideas-round2-q20-current.json',
)
DEFAULT_DATASETS = 'scifact,scidocs,fiqa,nfcorpus,quora'
DEFAULT_MODEL = 'snowflake-256'
DEFAULT_DOCS_LIMIT = 5000
DEFAULT_QUERY_LIMIT = 20
DEFAULT_TOP_K = 100
DEFAULT_LEXICAL_PROBE_LIMIT = 2048
DEFAULT_VECTOR_PROBE_LIMIT = 2048
DEFAULT_ACTIVE_LIMITS = '128,256,512,1024,2048'
DEFAULT_BLOCK_SIZE = 128
DEFAULT_ESCAPE_ROOTS = 128
DEFAULT_VECTOR_HUB_COUNT = 1024
DEFAULT_VECTOR_KNN_NEIGHBORS = 32


@dataclass(frozen=True)
class CandidateResult:
    ranked_doc_ids: list[int]
    candidate_count: int
    lexical_work: int
    vector_work: int
    active_docs: int


@dataclass(frozen=True)
class EscapeSources:
    rabitq8_index: rabitq8_entry.Rabitq8EntryIndex
    knn_index: phase2.VectorKnnEntryIndex
    knn_hub_index: phase2.EntryHubIndex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark BM25v round-2 physical idea upper bounds.',
    )
    parser.add_argument('--fixture-root', type=Path, default=DEFAULT_FIXTURE_ROOT)
    parser.add_argument('--beir-dir', type=Path, default=DEFAULT_BEIR_DIR)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--docs-limit', type=int, default=DEFAULT_DOCS_LIMIT)
    parser.add_argument('--query-limit', type=int, default=DEFAULT_QUERY_LIMIT)
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        '--lexical-probe-limit',
        type=int,
        default=DEFAULT_LEXICAL_PROBE_LIMIT,
    )
    parser.add_argument(
        '--vector-probe-limit',
        type=int,
        default=DEFAULT_VECTOR_PROBE_LIMIT,
    )
    parser.add_argument('--active-limits', default=DEFAULT_ACTIVE_LIMITS)
    parser.add_argument('--block-size', type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument(
        '--escape-roots',
        type=int,
        default=DEFAULT_ESCAPE_ROOTS,
    )
    parser.add_argument(
        '--vector-hub-count',
        type=int,
        default=DEFAULT_VECTOR_HUB_COUNT,
    )
    parser.add_argument(
        '--vector-knn-neighbors',
        type=int,
        default=DEFAULT_VECTOR_KNN_NEIGHBORS,
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def average(values: list[float]) -> float:
    if not values:
        return 0.0
    return statistics.fmean(values)


def average_optional(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return statistics.fmean(present)


def top_vector_scores(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    doc_ids: set[int],
    limit: int,
) -> dict[int, float]:
    if not deep.oracle.has_vector_component(query) or not doc_ids:
        return {}
    query_vector = deep.normalize_vectors([query.query_vector])[0]
    ordered_ids = sorted(doc_ids)
    rows = np.asarray(
        [context.doc_index_by_id[doc_id] for doc_id in ordered_ids],
        dtype=np.int32,
    )
    scores = context.vectors[rows] @ query_vector
    limit = min(max(int(limit), 1), len(ordered_ids))
    top_rows = np.argpartition(-scores, limit - 1)[:limit]
    ranked = sorted(
        (int(row) for row in top_rows),
        key=lambda row: (-float(scores[row]), ordered_ids[row]),
    )
    return {
        ordered_ids[row]: float(scores[row])
        for row in ranked[:limit]
    }


def build_vector_hub_index(
    context: deep.DatasetContext,
    hub_count: int,
) -> phase2.EntryHubIndex:
    hub_doc_ids = phase2.build_entry_hub_doc_ids(context, hub_count)
    hub_rows = [context.doc_index_by_id[doc_id] for doc_id in hub_doc_ids]
    return phase2.EntryHubIndex(
        hub_doc_ids=hub_doc_ids,
        hub_vectors=np.asarray(context.vectors[hub_rows], dtype=np.float32),
        term_hubs={},
        graph_hub_vectors=np.empty(
            (0, context.vectors.shape[1]),
            dtype=np.float32,
        ),
        graph_term_hubs={},
    )


def escape_root_doc_ids(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    escape_sources: EscapeSources | None,
    escape_roots: int,
    mode: str,
) -> tuple[set[int], int]:
    if escape_roots <= 0:
        return set(), 0
    if mode == 'oracle':
        scores = top_vector_scores(
            context,
            query,
            {doc.doc_id for doc in context.docs},
            escape_roots,
        )
        return set(scores), len(context.docs)
    if escape_sources is None:
        raise ValueError(f'{mode} escape roots require escape sources')
    if mode == 'rabitq8':
        hits = escape_sources.rabitq8_index.topk(query.query_vector, escape_roots)
        return {hit.doc_id for hit in hits}, escape_sources.rabitq8_index.row_count
    if mode == 'knn':
        vector_scores, counts = phase2.vector_knn_graph_scores(
            escape_sources.knn_index,
            escape_sources.knn_hub_index,
            query,
            min(escape_roots, len(context.docs)),
            max(escape_roots * 8, escape_roots),
            escape_roots,
        )
        work = (
            counts.get('vector_hub_touched', 0) +
            counts.get('vector_knn_docs_scored', 0)
        )
        return set(vector_scores), work
    raise ValueError(f'unknown escape root mode: {mode}')


def top_doc_ids(scores: dict[int, float], limit: int) -> list[int]:
    return list(scores)[:max(int(limit), 0)]


def graph_expand(
    context: deep.DatasetContext,
    doc_ids: set[int],
) -> set[int]:
    expanded = set(doc_ids)
    for doc_id in doc_ids:
        expanded.update(context.all_in_one_graph.get(doc_id, ()))
    return expanded


def block_for_doc(
    context: deep.DatasetContext,
    doc_id: int,
    block_size: int,
) -> int:
    return context.doc_index_by_id[doc_id] // block_size


def docs_in_blocks(
    context: deep.DatasetContext,
    blocks: set[int],
    block_size: int,
) -> set[int]:
    doc_ids: set[int] = set()
    for doc in context.docs:
        if block_for_doc(context, doc.doc_id, block_size) in blocks:
            doc_ids.add(doc.doc_id)
    return doc_ids


def lexical_active_blocks(
    context: deep.DatasetContext,
    lexical_scores: dict[int, float],
    target_docs: int,
    block_size: int,
) -> set[int]:
    block_scores: dict[int, float] = {}
    for doc_id, score in lexical_scores.items():
        block_id = block_for_doc(context, doc_id, block_size)
        block_scores[block_id] = max(block_scores.get(block_id, 0.0), score)
    block_count = max(1, int(np.ceil(max(target_docs, 1) / float(block_size))))
    ranked_blocks = sorted(
        block_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return {block_id for block_id, _score in ranked_blocks[:block_count]}


def rerank(
    candidate_ids: set[int],
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    top_k: int,
) -> list[int]:
    return deep.rerank_candidates(candidate_ids, hits_by_doc_id, top_k)


def source_union_full_probe(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    lexical_limit: int,
    vector_limit: int,
    top_k: int,
) -> CandidateResult:
    lexical_scores, lexical_work = phase2.lexical_probe_scores(
        context,
        query,
        lexical_limit,
    )
    vector_scores = top_vector_scores(
        context,
        query,
        {doc.doc_id for doc in context.docs},
        vector_limit,
    )
    candidate_ids = set(lexical_scores) | set(vector_scores)
    return CandidateResult(
        ranked_doc_ids=rerank(candidate_ids, hits_by_doc_id, top_k),
        candidate_count=len(candidate_ids),
        lexical_work=lexical_work,
        vector_work=len(context.docs),
        active_docs=len(context.docs),
    )


def lexical_active_vector_probe(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    lexical_limit: int,
    vector_limit: int,
    top_k: int,
    *,
    active_limit: int | None,
    expand_graph_neighbors: bool,
) -> CandidateResult:
    lexical_scores, lexical_work = phase2.lexical_probe_scores(
        context,
        query,
        lexical_limit,
    )
    if active_limit is None:
        active_doc_ids = phase2.posting_union_doc_ids(context, query)
    else:
        active_doc_ids = set(list(lexical_scores)[:active_limit])
    if expand_graph_neighbors:
        expanded = set(active_doc_ids)
        for doc_id in active_doc_ids:
            expanded.update(context.all_in_one_graph.get(doc_id, ()))
        active_doc_ids = expanded
    vector_scores = top_vector_scores(
        context,
        query,
        active_doc_ids,
        vector_limit,
    )
    candidate_ids = set(lexical_scores) | set(vector_scores)
    return CandidateResult(
        ranked_doc_ids=rerank(candidate_ids, hits_by_doc_id, top_k),
        candidate_count=len(candidate_ids),
        lexical_work=lexical_work,
        vector_work=len(active_doc_ids),
        active_docs=len(active_doc_ids),
    )


def block_active_vector_probe(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    lexical_limit: int,
    vector_limit: int,
    top_k: int,
    *,
    active_limit: int,
    block_size: int,
    expand_neighbor_blocks: bool,
) -> CandidateResult:
    lexical_scores, lexical_work = phase2.lexical_probe_scores(
        context,
        query,
        lexical_limit,
    )
    active_blocks = lexical_active_blocks(
        context,
        lexical_scores,
        active_limit,
        block_size,
    )
    if expand_neighbor_blocks:
        seed_docs = docs_in_blocks(context, active_blocks, block_size)
        neighbor_blocks = {
            block_for_doc(context, neighbor_id, block_size)
            for doc_id in seed_docs
            for neighbor_id in context.all_in_one_graph.get(doc_id, ())
        }
        active_blocks |= neighbor_blocks
    active_doc_ids = docs_in_blocks(context, active_blocks, block_size)
    vector_scores = top_vector_scores(
        context,
        query,
        active_doc_ids,
        vector_limit,
    )
    candidate_ids = set(lexical_scores) | set(vector_scores)
    return CandidateResult(
        ranked_doc_ids=rerank(candidate_ids, hits_by_doc_id, top_k),
        candidate_count=len(candidate_ids),
        lexical_work=lexical_work,
        vector_work=len(active_doc_ids),
        active_docs=len(active_doc_ids),
    )


def acorn_escape_vector_probe(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    lexical_limit: int,
    vector_limit: int,
    top_k: int,
    *,
    active_limit: int,
    escape_roots: int,
    escape_sources: EscapeSources | None,
    escape_mode: str,
) -> CandidateResult:
    lexical_scores, lexical_work = phase2.lexical_probe_scores(
        context,
        query,
        lexical_limit,
    )
    lexical_active = set(top_doc_ids(lexical_scores, active_limit))
    active_doc_ids = graph_expand(context, lexical_active)
    escape_doc_ids, escape_work = escape_root_doc_ids(
        context,
        query,
        escape_sources,
        escape_roots,
        escape_mode,
    )
    active_doc_ids |= graph_expand(context, escape_doc_ids)
    vector_scores = top_vector_scores(
        context,
        query,
        active_doc_ids,
        vector_limit,
    )
    candidate_ids = set(lexical_scores) | set(vector_scores)
    return CandidateResult(
        ranked_doc_ids=rerank(candidate_ids, hits_by_doc_id, top_k),
        candidate_count=len(candidate_ids),
        lexical_work=lexical_work,
        vector_work=len(active_doc_ids) + escape_work,
        active_docs=len(active_doc_ids),
    )


def acorn_escape_compact_source_probe(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    lexical_limit: int,
    vector_limit: int,
    top_k: int,
    *,
    source_limit: int,
    escape_roots: int,
    escape_sources: EscapeSources | None,
    escape_mode: str,
) -> CandidateResult:
    lexical_scores, lexical_work = phase2.lexical_probe_scores(
        context,
        query,
        lexical_limit,
    )
    lexical_doc_ids = set(top_doc_ids(lexical_scores, source_limit))
    active_doc_ids = graph_expand(context, lexical_doc_ids)
    escape_doc_ids, escape_work = escape_root_doc_ids(
        context,
        query,
        escape_sources,
        escape_roots,
        escape_mode,
    )
    active_doc_ids |= graph_expand(context, escape_doc_ids)
    vector_scores = top_vector_scores(
        context,
        query,
        active_doc_ids,
        min(vector_limit, source_limit),
    )
    candidate_ids = lexical_doc_ids | set(vector_scores)
    return CandidateResult(
        ranked_doc_ids=rerank(candidate_ids, hits_by_doc_id, top_k),
        candidate_count=len(candidate_ids),
        lexical_work=lexical_work,
        vector_work=len(active_doc_ids) + escape_work,
        active_docs=len(active_doc_ids),
    )


def source_union_topn(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    lexical_limit: int,
    top_k: int,
    *,
    source_limit: int,
    intersection_only: bool,
) -> CandidateResult:
    lexical_scores, lexical_work = phase2.lexical_probe_scores(
        context,
        query,
        lexical_limit,
    )
    vector_scores = top_vector_scores(
        context,
        query,
        {doc.doc_id for doc in context.docs},
        source_limit,
    )
    lexical_ids = set(top_doc_ids(lexical_scores, source_limit))
    vector_ids = set(vector_scores)
    if intersection_only:
        candidate_ids = lexical_ids & vector_ids
    else:
        candidate_ids = lexical_ids | vector_ids
    return CandidateResult(
        ranked_doc_ids=rerank(candidate_ids, hits_by_doc_id, top_k),
        candidate_count=len(candidate_ids),
        lexical_work=lexical_work,
        vector_work=len(context.docs),
        active_docs=len(candidate_ids),
    )


def exact_topk_recall(
    exact_ids: list[int],
    ranked_ids: list[int],
    top_k: int,
) -> float:
    return len(set(exact_ids) & set(ranked_ids)) / float(top_k)


def row_for_result(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    exact_ids: list[int],
    result: CandidateResult,
    top_k: int,
) -> dict[str, Any]:
    return {
        'candidate_count': result.candidate_count,
        'lexical_work': result.lexical_work,
        'vector_work': result.vector_work,
        'active_docs': result.active_docs,
        'topk_overlap_vs_exact': exact_topk_recall(
            exact_ids,
            result.ranked_doc_ids,
            top_k,
        ),
        'qrels': deep.qrels_metrics(
            context,
            query,
            result.ranked_doc_ids,
            top_k,
        ),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'queries': len(rows),
        'candidate_count': average([
            row['candidate_count'] for row in rows
        ]),
        'lexical_work': average([row['lexical_work'] for row in rows]),
        'vector_work': average([row['vector_work'] for row in rows]),
        'active_docs': average([row['active_docs'] for row in rows]),
        'topk_overlap_vs_exact': average([
            row['topk_overlap_vs_exact'] for row in rows
        ]),
        'qrels_recall@100': average_optional([
            row['qrels']['recall@100'] for row in rows
        ]),
        'qrels_ndcg@10': average_optional([
            row['qrels']['ndcg@10'] for row in rows
        ]),
    }


def evaluate_dataset(
    args: argparse.Namespace,
    dataset: str,
    active_limits: list[int],
) -> dict[str, Any]:
    context = deep.load_context(
        args.fixture_root,
        args.beir_dir,
        dataset,
        args.model,
        args.docs_limit,
        args.query_limit,
        args.top_k,
    )
    escape_sources = EscapeSources(
        rabitq8_index=rabitq8_entry.Rabitq8EntryIndex.from_vectors(
            [doc.doc_id for doc in context.docs],
            context.vectors,
        ),
        knn_index=phase2.build_vector_knn_entry_index(
            context,
            args.vector_knn_neighbors,
        ),
        knn_hub_index=build_vector_hub_index(context, args.vector_hub_count),
    )
    strategy_rows: dict[str, list[dict[str, Any]]] = {
        'source_union_full_probe': [],
        'posting_active_vector_probe': [],
    }
    for limit in active_limits:
        strategy_rows[f'lexical_top{limit}_vector_probe'] = []
        strategy_rows[f'lexical_top{limit}_graph_vector_probe'] = []
        strategy_rows[f'block_top{limit}_vector_probe'] = []
        strategy_rows[f'block_top{limit}_graph_vector_probe'] = []
        strategy_rows[f'acorn_escape_top{limit}_vector_probe'] = []
        strategy_rows[f'acorn_escape_source_top{limit}'] = []
        strategy_rows[f'acorn_rabitq8_source_top{limit}'] = []
        strategy_rows[f'acorn_knn_source_top{limit}'] = []
        strategy_rows[f'source_union_top{limit}'] = []
        strategy_rows[f'source_union_intersection_top{limit}'] = []

    for base_query in context.queries:
        query = phase2.query_variant(base_query, 'hybrid')
        exact_ids, hits_by_doc_id, _exact_ms = deep.exact_rank_map(
            context,
            query,
            args.top_k,
        )
        strategy_rows['source_union_full_probe'].append(
            row_for_result(
                context,
                query,
                exact_ids,
                source_union_full_probe(
                    context,
                    query,
                    hits_by_doc_id,
                    args.lexical_probe_limit,
                    args.vector_probe_limit,
                    args.top_k,
                ),
                args.top_k,
            )
        )
        strategy_rows['posting_active_vector_probe'].append(
            row_for_result(
                context,
                query,
                exact_ids,
                lexical_active_vector_probe(
                    context,
                    query,
                    hits_by_doc_id,
                    args.lexical_probe_limit,
                    args.vector_probe_limit,
                    args.top_k,
                    active_limit=None,
                    expand_graph_neighbors=False,
                ),
                args.top_k,
            )
        )
        for limit in active_limits:
            strategy_rows[f'lexical_top{limit}_vector_probe'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    lexical_active_vector_probe(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.vector_probe_limit,
                        args.top_k,
                        active_limit=limit,
                        expand_graph_neighbors=False,
                    ),
                    args.top_k,
                )
            )
            strategy_rows[f'lexical_top{limit}_graph_vector_probe'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    lexical_active_vector_probe(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.vector_probe_limit,
                        args.top_k,
                        active_limit=limit,
                        expand_graph_neighbors=True,
                    ),
                    args.top_k,
                )
            )
            strategy_rows[f'block_top{limit}_vector_probe'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    block_active_vector_probe(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.vector_probe_limit,
                        args.top_k,
                        active_limit=limit,
                        block_size=args.block_size,
                        expand_neighbor_blocks=False,
                    ),
                    args.top_k,
                )
            )
            strategy_rows[f'block_top{limit}_graph_vector_probe'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    block_active_vector_probe(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.vector_probe_limit,
                        args.top_k,
                        active_limit=limit,
                        block_size=args.block_size,
                        expand_neighbor_blocks=True,
                    ),
                    args.top_k,
                )
            )
            strategy_rows[f'acorn_escape_top{limit}_vector_probe'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    acorn_escape_vector_probe(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.vector_probe_limit,
                        args.top_k,
                        active_limit=limit,
                        escape_roots=args.escape_roots,
                        escape_sources=None,
                        escape_mode='oracle',
                    ),
                    args.top_k,
                )
            )
            strategy_rows[f'acorn_escape_source_top{limit}'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    acorn_escape_compact_source_probe(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.vector_probe_limit,
                        args.top_k,
                        source_limit=limit,
                        escape_roots=args.escape_roots,
                        escape_sources=None,
                        escape_mode='oracle',
                    ),
                    args.top_k,
                )
            )
            strategy_rows[f'acorn_rabitq8_source_top{limit}'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    acorn_escape_compact_source_probe(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.vector_probe_limit,
                        args.top_k,
                        source_limit=limit,
                        escape_roots=args.escape_roots,
                        escape_sources=escape_sources,
                        escape_mode='rabitq8',
                    ),
                    args.top_k,
                )
            )
            strategy_rows[f'acorn_knn_source_top{limit}'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    acorn_escape_compact_source_probe(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.vector_probe_limit,
                        args.top_k,
                        source_limit=limit,
                        escape_roots=args.escape_roots,
                        escape_sources=escape_sources,
                        escape_mode='knn',
                    ),
                    args.top_k,
                )
            )
            strategy_rows[f'source_union_top{limit}'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    source_union_topn(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.top_k,
                        source_limit=limit,
                        intersection_only=False,
                    ),
                    args.top_k,
                )
            )
            strategy_rows[f'source_union_intersection_top{limit}'].append(
                row_for_result(
                    context,
                    query,
                    exact_ids,
                    source_union_topn(
                        context,
                        query,
                        hits_by_doc_id,
                        args.lexical_probe_limit,
                        args.top_k,
                        source_limit=limit,
                        intersection_only=True,
                    ),
                    args.top_k,
                )
            )

    return {
        'dataset': dataset,
        'documents': len(context.docs),
        'queries': len(context.queries),
        'strategies': {
            name: {
                'summary': summarize(rows),
                'queries': rows,
            }
            for name, rows in strategy_rows.items()
        },
    }


def cross_dataset_summary(results: dict[str, Any]) -> dict[str, Any]:
    strategy_names = next(iter(results.values()))['strategies'].keys()
    summary: dict[str, Any] = {}
    for name in strategy_names:
        rows = [
            result['strategies'][name]['summary']
            for result in results.values()
        ]
        summary[name] = {
            'candidate_count': average([
                row['candidate_count'] for row in rows
            ]),
            'lexical_work': average([row['lexical_work'] for row in rows]),
            'vector_work': average([row['vector_work'] for row in rows]),
            'active_docs': average([row['active_docs'] for row in rows]),
            'topk_overlap_vs_exact': average([
                row['topk_overlap_vs_exact'] for row in rows
            ]),
            'qrels_recall@100': average_optional([
                row['qrels_recall@100'] for row in rows
            ]),
            'qrels_ndcg@10': average_optional([
                row['qrels_ndcg@10'] for row in rows
            ]),
        }
    return summary


def main() -> None:
    args = parse_args()
    datasets = split_csv(args.datasets)
    active_limits = [int(item) for item in split_csv(args.active_limits)]
    results = {
        dataset: evaluate_dataset(args, dataset, active_limits)
        for dataset in datasets
    }
    output = {
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'fixture_root': str(args.fixture_root),
        'beir_dir': str(args.beir_dir),
        'datasets': datasets,
        'model': args.model,
        'docs_limit': args.docs_limit,
        'query_limit': args.query_limit,
        'top_k': args.top_k,
        'lexical_probe_limit': args.lexical_probe_limit,
        'vector_probe_limit': args.vector_probe_limit,
        'active_limits': active_limits,
        'block_size': args.block_size,
        'escape_roots': args.escape_roots,
        'summary': cross_dataset_summary(results),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
