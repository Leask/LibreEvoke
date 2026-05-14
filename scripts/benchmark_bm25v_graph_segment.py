#!/usr/bin/env python3
"""Benchmark BM25v all-in-one hybrid graph segment traversal."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import benchmark_bm25v_deep_engine_exploration as deep
import bm25v_hybrid_graph_segment as graph_segment


DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k',
)
DEFAULT_BEIR_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/beir_official',
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-graph-segment-phase1-current.json',
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'
DEFAULT_MODEL = 'snowflake-256'
DEFAULT_DOCS_LIMIT = 2000
DEFAULT_QUERY_LIMIT = 25
DEFAULT_TOP_K = 100
DEFAULT_VISIT_BUDGET = 500


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark compact BM25v hybrid graph segment traversal.',
    )
    parser.add_argument('--fixture-root', type=Path, default=DEFAULT_FIXTURE_ROOT)
    parser.add_argument('--beir-dir', type=Path, default=DEFAULT_BEIR_DIR)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--docs-limit', type=int, default=DEFAULT_DOCS_LIMIT)
    parser.add_argument('--query-limit', type=int, default=DEFAULT_QUERY_LIMIT)
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    parser.add_argument('--visit-budget', type=int, default=DEFAULT_VISIT_BUDGET)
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


def classify_edge(
    context: deep.DatasetContext,
    source_doc_id: int,
    target_doc_id: int,
) -> int:
    source_index = context.doc_index_by_id[source_doc_id]
    target_index = context.doc_index_by_id[target_doc_id]
    source_doc = context.docs[source_index]
    target_doc = context.docs[target_index]
    if set(source_doc.title_tokens) & set(target_doc.title_tokens):
        return int(graph_segment.EdgeClass.TITLE)
    if context.token_sets[source_doc_id] & context.token_sets[target_doc_id]:
        return int(graph_segment.EdgeClass.LEXICAL)
    return int(graph_segment.EdgeClass.DENSE)


def build_edge_classes(
    context: deep.DatasetContext,
    graph: dict[int, list[int]],
) -> dict[tuple[int, int], int]:
    edge_classes: dict[tuple[int, int], int] = {}
    for source_doc_id, neighbors in graph.items():
        for target_doc_id in neighbors:
            edge_classes[(source_doc_id, target_doc_id)] = classify_edge(
                context,
                source_doc_id,
                target_doc_id,
            )
    return edge_classes


def build_hints(context: deep.DatasetContext) -> tuple[dict[int, float], dict[int, float]]:
    lexical_hints: dict[int, float] = {}
    vector_hints: dict[int, float] = {}
    for doc in context.docs:
        lexical_hints[doc.doc_id] = max(
            (context.idf.get(token, 0.0) for token in context.token_sets[doc.doc_id]),
            default=0.0,
        )
        vector_hints[doc.doc_id] = float(
            deep.lsh_signature(context.vectors[context.doc_index_by_id[doc.doc_id]]),
        )
    return lexical_hints, vector_hints


def graph_entries(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
) -> list[int]:
    return (
        deep.lexical_seed_docs(context, query, 32) +
        deep.lsh_seed_docs(context, query, 32) +
        [
            context.docs[0].doc_id,
            context.docs[len(context.docs) // 3].doc_id,
            context.docs[(2 * len(context.docs)) // 3].doc_id,
        ]
    )


def qrels_metrics(
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    ranked_doc_ids: list[int],
    top_k: int,
) -> dict[str, float | None]:
    return deep.qrels_metrics(context, query, ranked_doc_ids, top_k)


def evaluate_dataset(
    args: argparse.Namespace,
    dataset: str,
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
    doc_ids = [doc.doc_id for doc in context.docs]
    edge_classes = build_edge_classes(context, context.all_in_one_graph)
    lexical_hints, vector_hints = build_hints(context)
    segment_path = work_dir / f'{dataset}.bm25v-graph'

    started = time.perf_counter()
    segment_bytes = graph_segment.write_hybrid_graph_segment(
        segment_path,
        doc_ids,
        context.all_in_one_graph,
        edge_classes=edge_classes,
        lexical_hints=lexical_hints,
        vector_hints=vector_hints,
    )
    build_ms = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    segment = graph_segment.HybridGraphSegment.open(segment_path)
    open_ms = (time.perf_counter() - started) * 1000.0

    query_rows: list[dict[str, Any]] = []
    for query in context.queries:
        exact_ids, hits_by_doc_id, exact_ms = deep.exact_rank_map(
            context,
            query,
            args.top_k,
        )
        score_by_doc_id = {
            doc_id: hit.score for doc_id, hit in hits_by_doc_id.items()
        }
        entries = graph_entries(context, query)

        python_started = time.perf_counter()
        python_result = deep.graph_search(
            context,
            context.all_in_one_graph,
            query,
            hits_by_doc_id,
            entries,
            visit_budget=args.visit_budget,
            top_k=args.top_k,
        )
        python_ms = (time.perf_counter() - python_started) * 1000.0

        segment_started = time.perf_counter()
        segment_result = segment.traverse(
            entries,
            score_by_doc_id,
            visit_budget=args.visit_budget,
            top_k=args.top_k,
        )
        segment_ms = (time.perf_counter() - segment_started) * 1000.0

        exact_set = set(exact_ids)
        python_set = set(python_result.ranked_doc_ids)
        segment_set = set(segment_result.ranked_doc_ids)
        visited_match = (
            sorted(python_result.ranked_doc_ids) ==
            sorted(segment_result.ranked_doc_ids)
        )
        query_rows.append({
            'query': query.name,
            'exact_ms': exact_ms,
            'python_ms': python_ms,
            'segment_ms': segment_ms,
            'python_candidate_count': python_result.candidate_count,
            'segment_candidate_count': segment_result.candidate_count,
            'python_topk_overlap_vs_exact': (
                len(python_set & exact_set) / float(args.top_k)
            ),
            'segment_topk_overlap_vs_exact': (
                len(segment_set & exact_set) / float(args.top_k)
            ),
            'segment_overlap_vs_python': (
                len(segment_set & python_set) / float(args.top_k)
            ),
            'segment_ranked_matches_python': (
                segment_result.ranked_doc_ids == python_result.ranked_doc_ids
            ),
            'segment_candidate_count_matches_python': (
                segment_result.candidate_count == python_result.candidate_count
            ),
            'segment_ranked_set_matches_python': visited_match,
            'qrels': qrels_metrics(
                context,
                query,
                segment_result.ranked_doc_ids,
                args.top_k,
            ),
        })

    summary = {
        'documents': len(context.docs),
        'queries': len(context.queries),
        'segment_bytes': segment_bytes,
        'segment_bytes_per_doc': segment_bytes / float(len(context.docs)),
        'build_ms': build_ms,
        'open_ms': open_ms,
        'edge_count': segment.edge_count,
        'edges_per_doc': segment.edge_count / float(len(context.docs)),
        'python_candidate_count': average([
            row['python_candidate_count'] for row in query_rows
        ]),
        'segment_candidate_count': average([
            row['segment_candidate_count'] for row in query_rows
        ]),
        'python_topk_overlap_vs_exact': average([
            row['python_topk_overlap_vs_exact'] for row in query_rows
        ]),
        'segment_topk_overlap_vs_exact': average([
            row['segment_topk_overlap_vs_exact'] for row in query_rows
        ]),
        'segment_overlap_vs_python': average([
            row['segment_overlap_vs_python'] for row in query_rows
        ]),
        'ranked_matches_python_count': sum(
            1 for row in query_rows if row['segment_ranked_matches_python']
        ),
        'candidate_count_matches_python_count': sum(
            1 for row in query_rows
            if row['segment_candidate_count_matches_python']
        ),
        'ranked_set_matches_python_count': sum(
            1 for row in query_rows
            if row['segment_ranked_set_matches_python']
        ),
        'python_ms': average([row['python_ms'] for row in query_rows]),
        'segment_ms': average([row['segment_ms'] for row in query_rows]),
        'exact_ms': average([row['exact_ms'] for row in query_rows]),
        'qrels_recall@100': average_optional([
            row['qrels']['recall@100'] for row in query_rows
        ]),
        'qrels_ndcg@10': average_optional([
            row['qrels']['ndcg@10'] for row in query_rows
        ]),
    }
    return {
        'dataset': dataset,
        'model': args.model,
        'summary': summary,
        'queries': query_rows,
    }


def cross_dataset_summary(results: dict[str, Any]) -> dict[str, Any]:
    summaries = [dataset['summary'] for dataset in results.values()]
    keys = [
        'segment_bytes_per_doc',
        'build_ms',
        'open_ms',
        'edges_per_doc',
        'python_candidate_count',
        'segment_candidate_count',
        'python_topk_overlap_vs_exact',
        'segment_topk_overlap_vs_exact',
        'segment_overlap_vs_python',
        'python_ms',
        'segment_ms',
        'exact_ms',
        'qrels_recall@100',
        'qrels_ndcg@10',
    ]
    return {
        key: average_optional([summary[key] for summary in summaries])
        for key in keys
    }


def main() -> None:
    args = parse_args()
    datasets = deep.split_csv(args.datasets)
    with tempfile.TemporaryDirectory(prefix='bm25v-graph-segment-') as tmpdir:
        work_dir = Path(tmpdir)
        results = {
            dataset: evaluate_dataset(args, dataset, work_dir)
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
        'visit_budget': args.visit_budget,
        'summary': cross_dataset_summary(results),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
