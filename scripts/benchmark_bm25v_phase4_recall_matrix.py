#!/usr/bin/env python3
"""BM25v phase-4 qrels recall matrix against a main-style baseline."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import benchmark_bm25v_deep_engine_exploration as deep
import benchmark_bm25v_graph_entry_selection as phase2
import benchmark_bm25v_mutable_tail_overlay as phase3
import bm25v_rabitq8_entry as rabitq8_entry


DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k',
)
DEFAULT_BEIR_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/beir_official',
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-phase4-recall-matrix-current.json',
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'
DEFAULT_MODEL = 'snowflake-256'
DEFAULT_DOCS_LIMIT = 2000
DEFAULT_QUERY_LIMIT = 50
DEFAULT_TOP_K = 100
DEFAULT_VISIT_BUDGET = 500
DEFAULT_ENTRY_LIMIT = 384
DEFAULT_SOURCE_PROBE_LIMIT = 256
DEFAULT_TAIL_RATIOS = '0,0.10,0.20'
METRICS = ('ndcg@10', 'map@100', 'recall@100', 'precision@10')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run BM25v phase-4 qrels recall matrix.',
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
    parser.add_argument('--tail-ratios', default=DEFAULT_TAIL_RATIOS)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def average(values: list[float]) -> float:
    if not values:
        return math.nan
    return statistics.fmean(values)


def split_ratios(value: str) -> list[float]:
    ratios: list[float] = []
    for item in deep.split_csv(value):
        ratio = float(item)
        if ratio < 0.0 or ratio >= 1.0:
            raise ValueError('tail ratios must be in [0, 1)')
        ratios.append(ratio)
    return ratios


def dcg(relevances: list[float]) -> float:
    return sum(
        ((2.0 ** relevance) - 1.0) / math.log2(rank + 2.0)
        for rank, relevance in enumerate(relevances)
    )


def ndcg_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    k: int,
) -> float | None:
    positives = [score for score in qrel.values() if score > 0.0]
    if not positives:
        return None
    observed = [qrel.get(doc_id, 0.0) for doc_id in ranked_ids[:k]]
    ideal = sorted(positives, reverse=True)[:k]
    ideal_score = dcg(ideal)
    if ideal_score <= 0.0:
        return None
    return dcg(observed) / ideal_score


def average_precision_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id not in relevant:
            continue
        hits += 1
        precision_sum += hits / rank
    return precision_sum / min(len(relevant), k)


def recall_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def precision_at(
    ranked_ids: list[str],
    qrel: dict[str, float],
    k: int,
) -> float | None:
    relevant = {doc_id for doc_id, score in qrel.items() if score > 0.0}
    if not relevant:
        return None
    return len(set(ranked_ids[:k]) & relevant) / k


def metric_values(
    ranked_source_ids: list[str],
    qrel: dict[str, float],
    top_k: int,
) -> dict[str, float | None]:
    return {
        'ndcg@10': ndcg_at(ranked_source_ids, qrel, min(10, top_k)),
        'map@100': average_precision_at(ranked_source_ids, qrel, top_k),
        'recall@100': recall_at(ranked_source_ids, qrel, top_k),
        'precision@10': precision_at(ranked_source_ids, qrel, min(10, top_k)),
    }


def ranked_source_ids(
    context: deep.DatasetContext,
    ranked_doc_ids: list[int],
) -> list[str]:
    return [
        context.doc_source_ids.get(doc_id, str(doc_id))
        for doc_id in ranked_doc_ids
    ]


def present_qrel(
    qrel: dict[str, float],
    present_source_ids: set[str],
) -> dict[str, float]:
    return {
        doc_id: score
        for doc_id, score in qrel.items()
        if doc_id in present_source_ids
    }


def add_variant_metrics(
    rows: dict[str, list[dict[str, Any]]],
    variant: str,
    context: deep.DatasetContext,
    query: deep.oracle.QuerySpec,
    ranked_doc_ids: list[int],
    exact_hybrid_ids: list[int] | None,
) -> None:
    query_source_id = context.query_source_ids.get(query.name)
    if query_source_id is None:
        return
    qrel = context.qrels.get(query_source_id)
    if not qrel:
        return
    source_ids = ranked_source_ids(context, ranked_doc_ids)
    present_ids = set(context.doc_source_ids.values())
    full = metric_values(source_ids, qrel, len(ranked_doc_ids))
    present = metric_values(
        source_ids,
        present_qrel(qrel, present_ids),
        len(ranked_doc_ids),
    )
    rows.setdefault(variant, []).append({
        'query': query.name,
        'query_source_id': query_source_id,
        'full_qrels': full,
        'present_qrels': present,
        'overlap_vs_exact_hybrid': (
            None
            if exact_hybrid_ids is None
            else len(set(ranked_doc_ids) & set(exact_hybrid_ids)) /
            float(len(exact_hybrid_ids))
        ),
        'ranked_doc_ids': ranked_doc_ids,
    })


def summarize_variant(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        'queries': len(rows),
        'present_qrels': {},
        'full_qrels': {},
    }
    for scope in ('present_qrels', 'full_qrels'):
        for metric in METRICS:
            values = [
                row[scope][metric]
                for row in rows
                if row[scope].get(metric) is not None
            ]
            summary[scope][metric] = average([float(value) for value in values])
            summary[scope][f'{metric}_queries'] = len(values)
    overlaps = [
        row['overlap_vs_exact_hybrid']
        for row in rows
        if row['overlap_vs_exact_hybrid'] is not None
    ]
    summary['overlap_vs_exact_hybrid'] = average([
        float(value) for value in overlaps
    ])
    return summary


def rank_tail_variant(
    context: deep.DatasetContext,
    segment: Any,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    query: deep.oracle.QuerySpec,
    hits_by_doc_id: dict[int, deep.oracle.Hit],
    entry_limit: int,
    source_probe_limit: int,
    visit_budget: int,
    top_k: int,
) -> tuple[list[int], dict[str, Any]]:
    priorities, source_counts = phase2.entry_priorities(
        context,
        entry_index,
        query,
        'source_aware',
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
    ranked = phase2.rerank_candidates(
        traversal.visited_doc_ids,
        hits_by_doc_id,
        top_k,
    )
    return ranked, {
        'entry_count': len(priorities),
        'candidate_count': traversal.candidate_count,
        'traversal_ms': traversal_ms,
        'source_counts': source_counts,
    }


def evaluate_dataset(
    args: argparse.Namespace,
    dataset: str,
    tail_ratios: list[float],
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
    tail_segments: dict[float, Any] = {}
    tail_graph_stats: dict[str, Any] = {}
    for tail_ratio in tail_ratios:
        graph, repair = phase3.build_mutable_tail_graph(context, tail_ratio)
        segment, segment_bytes, write_ms = phase3.write_tail_segment(
            context,
            graph,
            work_dir / f'{dataset}-{tail_ratio:.2f}.phase4-tail',
        )
        tail_segments[tail_ratio] = segment
        tail_graph_stats[f'{tail_ratio:.2f}'] = {
            **repair,
            'segment_bytes': segment_bytes,
            'segment_bytes_per_doc': segment_bytes / float(len(context.docs)),
            'segment_write_ms': write_ms,
        }

    rows: dict[str, list[dict[str, Any]]] = {}
    runtime_rows: dict[str, list[dict[str, Any]]] = {}
    for query in context.queries:
        exact_hybrid_ids, hits_by_doc_id, _exact_ms = deep.exact_rank_map(
            context,
            query,
            args.top_k,
        )
        lexical_query = replace(query, vector_weight=0.0, k=args.top_k)
        lexical_ids, _lexical_hits, _lexical_ms = deep.exact_rank_map(
            context,
            lexical_query,
            args.top_k,
        )
        add_variant_metrics(
            rows,
            'main_bm25s_lexical',
            context,
            query,
            lexical_ids,
            exact_hybrid_ids,
        )
        add_variant_metrics(
            rows,
            'bm25v_exact_fused',
            context,
            query,
            exact_hybrid_ids,
            exact_hybrid_ids,
        )
        for tail_ratio, segment in tail_segments.items():
            variant = f'bm25v_integrated_tail_{tail_ratio:.2f}'
            ranked, runtime = rank_tail_variant(
                context,
                segment,
                entry_index,
                query,
                hits_by_doc_id,
                args.entry_limit,
                args.source_probe_limit,
                args.visit_budget,
                args.top_k,
            )
            runtime_rows.setdefault(variant, []).append(runtime)
            add_variant_metrics(
                rows,
                variant,
                context,
                query,
                ranked,
                exact_hybrid_ids,
            )

    variants = {variant: summarize_variant(items) for variant, items in rows.items()}
    for variant, items in runtime_rows.items():
        variants.setdefault(variant, {})
        variants[variant]['runtime'] = {
            'entry_count': average([
                float(item['entry_count']) for item in items
            ]),
            'candidate_count': average([
                float(item['candidate_count']) for item in items
            ]),
            'traversal_ms': average([
                float(item['traversal_ms']) for item in items
            ]),
        }
    return {
        'dataset': dataset,
        'model': args.model,
        'documents': len(context.docs),
        'queries': len(context.queries),
        'fixture_dir': str(context.fixture_dir),
        'vector_entry_index': {
            'kind': 'rabitq8_int8_scan',
            'dimensions': entry_index.dimensions,
            'rows': entry_index.row_count,
            'bytes': entry_index.bytes,
            'bytes_per_doc': entry_index.bytes_per_doc,
        },
        'tail_graphs': tail_graph_stats,
        'variants': variants,
    }


def cross_dataset_summary(results: dict[str, Any]) -> dict[str, Any]:
    variants = sorted({
        variant
        for result in results.values()
        for variant in result['variants']
    })
    summary: dict[str, Any] = {}
    for variant in variants:
        result_rows = [
            result['variants'][variant]
            for result in results.values()
            if variant in result['variants']
        ]
        variant_summary: dict[str, Any] = {
            'datasets': len(result_rows),
            'present_qrels': {},
            'full_qrels': {},
        }
        for scope in ('present_qrels', 'full_qrels'):
            for metric in METRICS:
                values = [
                    float(row[scope][metric])
                    for row in result_rows
                    if scope in row and metric in row[scope]
                ]
                variant_summary[scope][metric] = average(values)
        overlap_values = [
            float(row['overlap_vs_exact_hybrid'])
            for row in result_rows
            if 'overlap_vs_exact_hybrid' in row
        ]
        variant_summary['overlap_vs_exact_hybrid'] = average(overlap_values)
        runtime_rows = [
            row['runtime'] for row in result_rows if 'runtime' in row
        ]
        if runtime_rows:
            variant_summary['runtime'] = {
                'entry_count': average([
                    float(row['entry_count']) for row in runtime_rows
                ]),
                'candidate_count': average([
                    float(row['candidate_count']) for row in runtime_rows
                ]),
                'traversal_ms': average([
                    float(row['traversal_ms']) for row in runtime_rows
                ]),
            }
        summary[variant] = variant_summary
    return summary


def main() -> None:
    args = parse_args()
    datasets = deep.split_csv(args.datasets)
    tail_ratios = split_ratios(args.tail_ratios)
    with tempfile.TemporaryDirectory(prefix='bm25v-phase4-recall-') as tmpdir:
        work_dir = Path(tmpdir)
        results = {
            dataset: evaluate_dataset(args, dataset, tail_ratios, work_dir)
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
        'entry_limit': args.entry_limit,
        'source_probe_limit': args.source_probe_limit,
        'tail_ratios': tail_ratios,
        'metrics': list(METRICS),
        'summary': cross_dataset_summary(results),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
