#!/usr/bin/env python3
"""Benchmark source-aware BM25v graph entry selection."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import benchmark_bm25v_deep_engine_exploration as deep
import bm25v_rabitq8_entry as rabitq8_entry
import benchmark_bm25v_graph_segment as phase1
import bm25v_hybrid_graph_segment as graph_segment


DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k',
)
DEFAULT_BEIR_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/beir_official',
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-graph-entry-selection-phase2-current.json',
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'
DEFAULT_MODEL = 'snowflake-256'
DEFAULT_DOCS_LIMIT = 2000
DEFAULT_QUERY_LIMIT = 25
DEFAULT_TOP_K = 100
DEFAULT_VISIT_BUDGET = 500
DEFAULT_ENTRY_LIMIT = 384
DEFAULT_SOURCE_PROBE_LIMIT = 256
DEFAULT_QUERY_CLASSES = 'hybrid,lexical,vector'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark BM25v graph source-aware entry selection.',
    )
    parser.add_argument('--fixture-root', type=Path, default=DEFAULT_FIXTURE_ROOT)
    parser.add_argument('--beir-dir', type=Path, default=DEFAULT_BEIR_DIR)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--docs-limit', type=int, default=DEFAULT_DOCS_LIMIT)
    parser.add_argument('--query-limit', type=int, default=DEFAULT_QUERY_LIMIT)
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    parser.add_argument('--visit-budget', type=int, default=DEFAULT_VISIT_BUDGET)
    parser.add_argument('--entry-limit', type=int, default=DEFAULT_ENTRY_LIMIT)
    parser.add_argument(
        '--source-probe-limit',
        type=int,
        default=DEFAULT_SOURCE_PROBE_LIMIT,
    )
    parser.add_argument('--query-classes', default=DEFAULT_QUERY_CLASSES)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def average(values: list[float]) -> float:
    if not values:
        return 0.0
    return statistics.fmean(values)


def average_optional(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return statistics.fmean(present)


def query_variant(
    query: deep.oracle.QuerySpec,
    query_class: str,
) -> deep.oracle.QuerySpec:
    if query_class == 'hybrid':
        return query
    if query_class == 'lexical':
        return replace(query, vector_weight=0.0)
    if query_class == 'vector':
        return replace(query, bm25_weight=0.0, query_tokens=())
    raise ValueError(f'unknown query class: {query_class}')


def add_static_entries(
    context: deep.DatasetContext,
    priorities: Counter[int],
) -> None:
    anchors = [
        context.docs[0].doc_id,
        context.docs[len(context.docs) // 3].doc_id,
        context.docs[(2 * len(context.docs)) // 3].doc_id,
        context.docs[-1].doc_id,
    ]
    for anchor in anchors:
        priorities[anchor] += 0.25


def add_lexical_entries(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
) -> int:
    touched = 0
    for token in deep.rare_query_tokens(context, query, 12):
        weight = max(context.idf.get(token, 0.0), 0.1)
        for doc_id in context.inverted.get(token, [])[:384]:
            priorities[doc_id] += weight
            touched += 1
        for doc_id in context.title_inverted.get(token, [])[:192]:
            priorities[doc_id] += 1.75 * weight
            touched += 1
    return touched


def posting_union_doc_ids(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
) -> set[int]:
    candidate_ids: set[int] = set()
    for token in deep.rare_query_tokens(context, query, 16):
        candidate_ids.update(context.inverted.get(token, ()))
        candidate_ids.update(context.title_inverted.get(token, ()))
    return candidate_ids


def add_lexical_probe_entries(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    probe_limit: int,
) -> int:
    if not deep.oracle.has_lexical_component(query):
        return 0
    candidate_ids = posting_union_doc_ids(context, query)
    scored: list[tuple[float, int]] = []
    for doc_id in candidate_ids:
        doc = context.docs[context.doc_index_by_id[doc_id]]
        bm25_score, _title_score, _body_score = deep.oracle.bm25_components(
            doc,
            query,
            context.stats,
        )
        if bm25_score > 0.0:
            scored.append((bm25_score, doc_id))
    for rank, (score, doc_id) in enumerate(
        sorted(scored, reverse=True)[:probe_limit],
        start=1,
    ):
        priorities[doc_id] += 3.0 + score + 1.0 / rank
    return len(candidate_ids)


def add_vector_entries(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
) -> int:
    if not deep.oracle.has_vector_component(query):
        return 0
    query_matrix = deep.normalize_vectors([query.query_vector])
    signature = deep.lsh_signature(query_matrix[0])
    touched = 0
    for doc_id in context.lsh_buckets.get(signature, ())[:384]:
        priorities[doc_id] += 1.25
        touched += 1
    for bit in range(16):
        for doc_id in context.lsh_buckets.get(signature ^ (1 << bit), ())[:96]:
            priorities[doc_id] += 0.60
            touched += 1
    return touched


def add_vector_probe_entries(
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    probe_limit: int,
) -> int:
    if not deep.oracle.has_vector_component(query):
        return 0
    for hit in entry_index.topk(query.query_vector, probe_limit):
        normalized_score = hit.score / float(
            entry_index.dimensions * rabitq8_entry.RABITQ8_SCALE ** 2,
        )
        priorities[hit.doc_id] += 3.0 + normalized_score + 1.0 / hit.rank
    return entry_index.row_count


def lexical_probe_scores(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    probe_limit: int,
) -> tuple[dict[int, float], int]:
    if not deep.oracle.has_lexical_component(query):
        return {}, 0
    candidate_ids = posting_union_doc_ids(context, query)
    scored: list[tuple[float, int]] = []
    for doc_id in candidate_ids:
        doc = context.docs[context.doc_index_by_id[doc_id]]
        bm25_score, _title_score, _body_score = deep.oracle.bm25_components(
            doc,
            query,
            context.stats,
        )
        if bm25_score > 0.0:
            scored.append((bm25_score, doc_id))
    return dict(
        (doc_id, score)
        for score, doc_id in sorted(scored, reverse=True)[:probe_limit]
    ), len(candidate_ids)


def vector_probe_scores(
    context: deep.DatasetContext,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: deep.oracle.QuerySpec,
    probe_limit: int,
) -> tuple[dict[int, float], int]:
    if not deep.oracle.has_vector_component(query):
        return {}, 0
    scores: dict[int, float] = {}
    for hit in entry_index.topk(query.query_vector, probe_limit):
        doc = context.docs[context.doc_index_by_id[hit.doc_id]]
        scores[hit.doc_id] = deep.oracle.vector_raw_value(
            doc.vector,
            query.query_vector,
            deep.oracle.DEFAULT_VECTOR_METRIC,
        )
    return scores, entry_index.row_count


def add_fused_probe_entries(
    context: deep.DatasetContext,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: deep.oracle.QuerySpec,
    priorities: Counter[int],
    entry_limit: int,
    probe_limit: int,
) -> dict[str, int]:
    lexical_scores, lexical_touched = lexical_probe_scores(
        context,
        query,
        probe_limit,
    )
    vector_scores, vector_touched = vector_probe_scores(
        context,
        entry_index,
        query,
        probe_limit,
    )
    candidate_ids = set(lexical_scores) | set(vector_scores)
    if not candidate_ids:
        return {
            'lexical_probe_touched': lexical_touched,
            'vector_probe_touched': vector_touched,
        }

    bm25_norm = deep.oracle.normalize_minmax(
        {
            doc_id: lexical_scores.get(doc_id, 0.0)
            for doc_id in candidate_ids
        },
        higher_is_better=True,
    )
    vector_norm = deep.oracle.normalize_minmax(
        {
            doc_id: vector_scores.get(doc_id, 0.0)
            for doc_id in candidate_ids
        },
        higher_is_better=deep.oracle.vector_metric_higher_is_better(
            deep.oracle.DEFAULT_VECTOR_METRIC,
        ),
    )
    ranked: list[tuple[float, int]] = []
    for doc_id in candidate_ids:
        score = (
            query.bm25_weight * bm25_norm.get(doc_id, 0.0) +
            query.vector_weight * vector_norm.get(doc_id, 0.0)
        )
        if doc_id in lexical_scores and doc_id in vector_scores:
            score += 0.15
        ranked.append((score, doc_id))
    for rank, (score, doc_id) in enumerate(
        sorted(ranked, reverse=True)[:entry_limit],
        start=1,
    ):
        priorities[doc_id] += score + 1.0 / rank
    return {
        'lexical_probe_touched': lexical_touched,
        'vector_probe_touched': vector_touched,
    }


def entry_priorities(
    context: deep.DatasetContext,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: deep.oracle.QuerySpec,
    selector: str,
    entry_limit: int,
    source_probe_limit: int,
) -> tuple[dict[int, float], dict[str, int]]:
    priorities: Counter[int] = Counter()
    source_counts = {
        'lexical_touched': 0,
        'lexical_probe_touched': 0,
        'vector_touched': 0,
        'vector_probe_touched': 0,
        'static_touched': 0,
    }
    if selector in ('lexical_postings_only',):
        source_counts['lexical_touched'] = add_lexical_entries(
            context,
            query,
            priorities,
        )
    if selector in ('lexical_probe_only', 'source_aware'):
        source_counts['lexical_probe_touched'] = add_lexical_probe_entries(
            context,
            query,
            priorities,
            source_probe_limit,
        )
    if selector in ('vector_lsh_only',):
        source_counts['vector_touched'] = add_vector_entries(
            context,
            query,
            priorities,
        )
    if selector in ('vector_probe_only', 'source_aware'):
        source_counts['vector_probe_touched'] = add_vector_probe_entries(
            entry_index,
            query,
            priorities,
            source_probe_limit,
        )
    if selector == 'fused_probe':
        fused_counts = add_fused_probe_entries(
            context,
            entry_index,
            query,
            priorities,
            entry_limit,
            source_probe_limit,
        )
        source_counts.update(fused_counts)
    if selector in ('static_only', 'source_aware'):
        before = len(priorities)
        add_static_entries(context, priorities)
        source_counts['static_touched'] = max(len(priorities) - before, 0)
    if not priorities:
        add_static_entries(context, priorities)
        source_counts['static_touched'] = len(priorities)
    selected = dict(priorities.most_common(entry_limit))
    return selected, source_counts


def edge_score_hints(
    context: deep.DatasetContext,
    graph: dict[int, list[int]],
) -> dict[tuple[int, int], float]:
    hints: dict[tuple[int, int], float] = {}
    for source_doc_id, neighbors in graph.items():
        source_row = context.doc_index_by_id[source_doc_id]
        source_vector = context.vectors[source_row]
        source_tokens = context.token_sets[source_doc_id]
        source_title = set(context.docs[source_row].title_tokens)
        for target_doc_id in neighbors:
            target_row = context.doc_index_by_id[target_doc_id]
            target_vector = context.vectors[target_row]
            target_tokens = context.token_sets[target_doc_id]
            target_title = set(context.docs[target_row].title_tokens)
            lexical = sum(
                context.idf.get(token, 0.0)
                for token in source_tokens & target_tokens
            )
            title = sum(
                context.idf.get(token, 0.0)
                for token in source_title & target_title
            )
            dense = max(float(source_vector @ target_vector), 0.0)
            hints[(source_doc_id, target_doc_id)] = dense + 0.10 * lexical + 0.20 * title
    return hints


def rerank_candidates(
    candidate_ids: list[int],
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    top_k: int,
) -> list[int]:
    ranked = sorted(
        (
            hits_by_doc_id[doc_id]
            for doc_id in candidate_ids
            if doc_id in hits_by_doc_id
        ),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    return [hit.doc_id for hit in ranked[:top_k]]


def build_segment(
    context: deep.DatasetContext,
    path: Path,
) -> graph_segment.HybridGraphSegment:
    doc_ids = [doc.doc_id for doc in context.docs]
    edge_classes = phase1.build_edge_classes(context, context.all_in_one_graph)
    lexical_hints, vector_hints = phase1.build_hints(context)
    graph_segment.write_hybrid_graph_segment(
        path,
        doc_ids,
        context.all_in_one_graph,
        edge_classes=edge_classes,
        lexical_hints=lexical_hints,
        vector_hints=vector_hints,
        score_hints=edge_score_hints(context, context.all_in_one_graph),
    )
    return graph_segment.HybridGraphSegment.open(path)


def evaluate_selector(
    context: deep.DatasetContext,
    segment: graph_segment.HybridGraphSegment,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: deep.oracle.QuerySpec,
    exact_ids: list[int],
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    selector: str,
    entry_limit: int,
    source_probe_limit: int,
    visit_budget: int,
    top_k: int,
) -> dict[str, Any]:
    priorities, source_counts = entry_priorities(
        context,
        entry_index,
        query,
        selector,
        entry_limit,
        source_probe_limit,
    )
    started = time.perf_counter()
    traversal = segment.traverse_source_aware(
        priorities,
        visit_budget=visit_budget,
        top_k=top_k,
    )
    traversal_ms = (time.perf_counter() - started) * 1000.0
    rerank_started = time.perf_counter()
    ranked = rerank_candidates(
        traversal.visited_doc_ids,
        hits_by_doc_id,
        top_k,
    )
    rerank_ms = (time.perf_counter() - rerank_started) * 1000.0
    exact_set = set(exact_ids)
    ranked_set = set(ranked)
    missed = sorted(exact_set - ranked_set)[:10]
    return {
        'entry_count': len(priorities),
        'candidate_count': traversal.candidate_count,
        'exact_rerank_count': len(traversal.visited_doc_ids),
        'traversal_ms': traversal_ms,
        'rerank_ms': rerank_ms,
        'topk_overlap_vs_exact': len(ranked_set & exact_set) / float(top_k),
        'qrels': deep.qrels_metrics(context, query, ranked, top_k),
        'source_counts': source_counts,
        'missed_exact_doc_ids_sample': missed,
    }


def evaluate_exact_guided_control(
    segment: graph_segment.HybridGraphSegment,
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    exact_ids: list[int],
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    top_k: int,
    visit_budget: int,
) -> dict[str, Any]:
    score_by_doc_id = {
        doc_id: hit.score for doc_id, hit in hits_by_doc_id.items()
    }
    entries = phase1.graph_entries(context, query)
    started = time.perf_counter()
    traversal = segment.traverse(
        entries,
        score_by_doc_id,
        visit_budget=visit_budget,
        top_k=top_k,
    )
    traversal_ms = (time.perf_counter() - started) * 1000.0
    ranked = traversal.ranked_doc_ids
    exact_set = set(exact_ids)
    ranked_set = set(ranked)
    return {
        'entry_count': len(set(entries)),
        'candidate_count': traversal.candidate_count,
        'exact_rerank_count': traversal.candidate_count,
        'traversal_ms': traversal_ms,
        'rerank_ms': 0.0,
        'topk_overlap_vs_exact': len(ranked_set & exact_set) / float(top_k),
        'qrels': deep.qrels_metrics(context, query, ranked, top_k),
        'source_counts': {
            'lexical_touched': 0,
            'lexical_probe_touched': 0,
            'vector_touched': 0,
            'vector_probe_touched': 0,
            'static_touched': 0,
        },
        'missed_exact_doc_ids_sample': sorted(exact_set - ranked_set)[:10],
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'queries': len(rows),
        'entry_count': average([row['entry_count'] for row in rows]),
        'candidate_count': average([row['candidate_count'] for row in rows]),
        'exact_rerank_count': average([
            row['exact_rerank_count'] for row in rows
        ]),
        'topk_overlap_vs_exact': average([
            row['topk_overlap_vs_exact'] for row in rows
        ]),
        'qrels_recall@100': average_optional([
            row['qrels']['recall@100'] for row in rows
        ]),
        'qrels_ndcg@10': average_optional([
            row['qrels']['ndcg@10'] for row in rows
        ]),
        'traversal_ms': average([row['traversal_ms'] for row in rows]),
        'rerank_ms': average([row['rerank_ms'] for row in rows]),
        'lexical_touched': average([
            row['source_counts']['lexical_touched'] for row in rows
        ]),
        'lexical_probe_touched': average([
            row['source_counts']['lexical_probe_touched'] for row in rows
        ]),
        'vector_touched': average([
            row['source_counts']['vector_touched'] for row in rows
        ]),
        'vector_probe_touched': average([
            row['source_counts']['vector_probe_touched'] for row in rows
        ]),
    }


def evaluate_dataset(
    args: argparse.Namespace,
    dataset: str,
    query_classes: list[str],
    work_dir: Path,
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
    entry_index = rabitq8_entry.Rabitq8EntryIndex.from_vectors(
        [doc.doc_id for doc in context.docs],
        context.vectors,
    )
    segment = build_segment(context, work_dir / f'{dataset}.bm25v-graph')
    selectors = [
        'exact_guided_control',
        'static_only',
        'lexical_postings_only',
        'lexical_probe_only',
        'vector_lsh_only',
        'vector_probe_only',
        'fused_probe',
        'source_aware',
    ]
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        query_class: {selector: [] for selector in selectors}
        for query_class in query_classes
    }
    for base_query in context.queries:
        for query_class in query_classes:
            query = query_variant(base_query, query_class)
            exact_ids, hits_by_doc_id, _exact_ms = deep.exact_rank_map(
                context,
                query,
                args.top_k,
            )
            rows[query_class]['exact_guided_control'].append(
                evaluate_exact_guided_control(
                    segment,
                    context,
                    query,
                    exact_ids,
                    hits_by_doc_id,
                    args.top_k,
                    args.visit_budget,
                )
            )
            for selector in selectors[1:]:
                rows[query_class][selector].append(
                    evaluate_selector(
                        context,
                        segment,
                        entry_index,
                        query,
                        exact_ids,
                        hits_by_doc_id,
                        selector,
                        args.entry_limit,
                        args.source_probe_limit,
                        args.visit_budget,
                        args.top_k,
                    )
                )
    return {
        'dataset': dataset,
        'model': args.model,
        'documents': len(context.docs),
        'queries': len(context.queries),
        'vector_entry_index': {
            'kind': 'rabitq8_int8_scan',
            'dimensions': entry_index.dimensions,
            'rows': entry_index.row_count,
            'bytes': entry_index.bytes,
            'bytes_per_doc': entry_index.bytes_per_doc,
        },
        'query_classes': {
            query_class: {
                selector: {
                    'summary': summarize(selector_rows),
                    'queries': selector_rows,
                }
                for selector, selector_rows in selector_map.items()
            }
            for query_class, selector_map in rows.items()
        },
    }


def cross_dataset_summary(
    results: dict[str, Any],
    query_classes: list[str],
) -> dict[str, Any]:
    selectors = [
        'exact_guided_control',
        'static_only',
        'lexical_postings_only',
        'lexical_probe_only',
        'vector_lsh_only',
        'vector_probe_only',
        'fused_probe',
        'source_aware',
    ]
    summary: dict[str, Any] = {}
    metric_keys = [
        'entry_count',
        'candidate_count',
        'exact_rerank_count',
        'topk_overlap_vs_exact',
        'qrels_recall@100',
        'qrels_ndcg@10',
        'traversal_ms',
        'rerank_ms',
        'lexical_touched',
        'lexical_probe_touched',
        'vector_touched',
        'vector_probe_touched',
    ]
    for query_class in query_classes:
        summary[query_class] = {}
        for selector in selectors:
            selector_summaries = [
                result['query_classes'][query_class][selector]['summary']
                for result in results.values()
            ]
            summary[query_class][selector] = {
                key: average_optional([item[key] for item in selector_summaries])
                for key in metric_keys
            }
    return summary


def main() -> None:
    args = parse_args()
    datasets = deep.split_csv(args.datasets)
    query_classes = deep.split_csv(args.query_classes)
    with tempfile.TemporaryDirectory(prefix='bm25v-entry-selection-') as tmpdir:
        work_dir = Path(tmpdir)
        results = {
            dataset: evaluate_dataset(args, dataset, query_classes, work_dir)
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
        'query_classes': query_classes,
        'top_k': args.top_k,
        'visit_budget': args.visit_budget,
        'entry_limit': args.entry_limit,
        'source_probe_limit': args.source_probe_limit,
        'summary': cross_dataset_summary(results, query_classes),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
