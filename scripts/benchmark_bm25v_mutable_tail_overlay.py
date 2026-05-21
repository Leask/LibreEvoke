#!/usr/bin/env python3
"""Benchmark BM25v mutable-tail graph repair overlays."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import benchmark_bm25v_deep_engine_exploration as deep
import benchmark_bm25v_graph_entry_selection as phase2
import benchmark_bm25v_graph_segment as phase1
import bm25v_hybrid_graph_segment as graph_segment
import bm25v_rabitq8_entry as rabitq8_entry


DEFAULT_FIXTURE_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k',
)
DEFAULT_BEIR_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/beir_official',
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-mutable-tail-phase3-current.json',
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'
DEFAULT_MODEL = 'snowflake-256'
DEFAULT_DOCS_LIMIT = 2000
DEFAULT_QUERY_LIMIT = 25
DEFAULT_TOP_K = 100
DEFAULT_VISIT_BUDGET = 500
DEFAULT_ENTRY_LIMIT = 384
DEFAULT_SOURCE_PROBE_LIMIT = 256
DEFAULT_TAIL_RATIOS = '0,0.01,0.05,0.10,0.20'
DEFAULT_QUERY_CLASSES = 'hybrid'
DEFAULT_SELECTOR = 'source_aware'
DEFAULT_ENTRY_HUB_COUNT = phase2.DEFAULT_ENTRY_HUB_COUNT
DEFAULT_TERM_HUBS_PER_TOKEN = phase2.DEFAULT_TERM_HUBS_PER_TOKEN
DEFAULT_VECTOR_HUB_PROBE_LIMIT = phase2.DEFAULT_VECTOR_HUB_PROBE_LIMIT
DEFAULT_VECTOR_IVF_CELL_COUNT = phase2.DEFAULT_VECTOR_IVF_CELL_COUNT
DEFAULT_VECTOR_IVF_PROBES = phase2.DEFAULT_VECTOR_IVF_PROBES
DEFAULT_VECTOR_IVF_DOC_BUDGET = phase2.DEFAULT_VECTOR_IVF_DOC_BUDGET
DEFAULT_VECTOR_GRAPH_SEED_LIMIT = phase2.DEFAULT_VECTOR_GRAPH_SEED_LIMIT
DEFAULT_VECTOR_GRAPH_DOC_BUDGET = phase2.DEFAULT_VECTOR_GRAPH_DOC_BUDGET
DEFAULT_VECTOR_KNN_NEIGHBORS = phase2.DEFAULT_VECTOR_KNN_NEIGHBORS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark BM25v mutable-tail repair overlays.',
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
    parser.add_argument('--query-classes', default=DEFAULT_QUERY_CLASSES)
    parser.add_argument('--selector', default=DEFAULT_SELECTOR)
    parser.add_argument(
        '--entry-hub-count',
        type=int,
        default=DEFAULT_ENTRY_HUB_COUNT,
    )
    parser.add_argument(
        '--term-hubs-per-token',
        type=int,
        default=DEFAULT_TERM_HUBS_PER_TOKEN,
    )
    parser.add_argument(
        '--vector-hub-probe-limit',
        type=int,
        default=DEFAULT_VECTOR_HUB_PROBE_LIMIT,
    )
    parser.add_argument(
        '--vector-ivf-cell-count',
        type=int,
        default=DEFAULT_VECTOR_IVF_CELL_COUNT,
    )
    parser.add_argument(
        '--vector-ivf-probes',
        type=int,
        default=DEFAULT_VECTOR_IVF_PROBES,
    )
    parser.add_argument(
        '--vector-ivf-doc-budget',
        type=int,
        default=DEFAULT_VECTOR_IVF_DOC_BUDGET,
    )
    parser.add_argument(
        '--vector-graph-seed-limit',
        type=int,
        default=DEFAULT_VECTOR_GRAPH_SEED_LIMIT,
    )
    parser.add_argument(
        '--vector-graph-doc-budget',
        type=int,
        default=DEFAULT_VECTOR_GRAPH_DOC_BUDGET,
    )
    parser.add_argument(
        '--vector-knn-neighbors',
        type=int,
        default=DEFAULT_VECTOR_KNN_NEIGHBORS,
    )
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


def split_ratios(value: str) -> list[float]:
    ratios: list[float] = []
    for item in deep.split_csv(value):
        ratio = float(item)
        if ratio < 0.0 or ratio >= 1.0:
            raise ValueError('tail ratios must be in [0, 1)')
        ratios.append(ratio)
    return ratios


def title_neighbor_candidates(
    context: deep.DatasetContext,
    doc: deep.oracle.Document,
    allowed_doc_ids: set[int],
    limit: int,
) -> list[int]:
    counts: Counter[int] = Counter()
    for token in sorted(
        set(doc.title_tokens),
        key=lambda item: -context.idf.get(item, 0.0),
    )[:8]:
        for other_id in context.title_inverted.get(token, ())[:128]:
            if other_id != doc.doc_id and other_id in allowed_doc_ids:
                counts[other_id] += context.idf.get(token, 0.0)
    return [doc_id for doc_id, _score in counts.most_common(limit)]


def repaired_tail_neighbors(
    context: deep.DatasetContext,
    base_entry_index: rabitq8_entry.Rabitq8EntryIndex,
    base_doc_ids: set[int],
    tail_doc_ids: set[int],
    doc: deep.oracle.Document,
) -> set[int]:
    neighbors: set[int] = set()
    for hit in base_entry_index.topk(doc.vector, 8):
        neighbors.add(hit.doc_id)
    neighbors.update(
        doc_id for doc_id in deep.lexical_neighbor_candidates(
            doc,
            context.inverted,
            context.idf,
            32,
        )
        if doc_id in base_doc_ids
    )
    neighbors.update(
        title_neighbor_candidates(context, doc, base_doc_ids, 4),
    )
    for doc_id in context.all_in_one_graph.get(doc.doc_id, ())[:16]:
        if doc_id in tail_doc_ids:
            neighbors.add(doc_id)
    return neighbors


def build_mutable_tail_graph(
    context: deep.DatasetContext,
    tail_ratio: float,
) -> tuple[dict[int, list[int]], dict[str, Any]]:
    doc_ids = [doc.doc_id for doc in context.docs]
    split_at = int(round(len(doc_ids) * (1.0 - tail_ratio)))
    split_at = min(max(split_at, 1), len(doc_ids))
    base_doc_ids = set(doc_ids[:split_at])
    tail_doc_ids = set(doc_ids[split_at:])
    if not tail_doc_ids:
        return context.all_in_one_graph, {
            'base_docs': len(base_doc_ids),
            'tail_docs': 0,
            'tail_edges': 0,
            'reverse_edges': 0,
            'repair_ms': 0.0,
        }

    started = time.perf_counter()
    graph: dict[int, set[int]] = {
        doc_id: {
            neighbor for neighbor in context.all_in_one_graph.get(doc_id, ())
            if neighbor in base_doc_ids
        }
        for doc_id in base_doc_ids
    }
    base_rows = [context.doc_index_by_id[doc_id] for doc_id in doc_ids[:split_at]]
    base_vectors = context.vectors[base_rows]
    base_entry_index = rabitq8_entry.Rabitq8EntryIndex.from_vectors(
        doc_ids[:split_at],
        base_vectors,
    )
    reverse_edges = 0
    tail_edges = 0
    for doc in context.docs[split_at:]:
        neighbors = repaired_tail_neighbors(
            context,
            base_entry_index,
            base_doc_ids,
            tail_doc_ids,
            doc,
        )
        graph.setdefault(doc.doc_id, set()).update(neighbors)
        tail_edges += len(neighbors)
        for neighbor in neighbors:
            graph.setdefault(neighbor, set()).add(doc.doc_id)
            reverse_edges += 1
    repair_ms = (time.perf_counter() - started) * 1000.0
    return {doc_id: sorted(neighbors) for doc_id, neighbors in graph.items()}, {
        'base_docs': len(base_doc_ids),
        'tail_docs': len(tail_doc_ids),
        'tail_edges': tail_edges,
        'reverse_edges': reverse_edges,
        'repair_ms': repair_ms,
    }


def write_tail_segment(
    context: deep.DatasetContext,
    graph: dict[int, list[int]],
    path: Path,
) -> tuple[graph_segment.HybridGraphSegment, int, float]:
    doc_ids = [doc.doc_id for doc in context.docs]
    edge_classes = phase1.build_edge_classes(context, graph)
    lexical_hints, vector_hints = phase1.build_hints(context)
    started = time.perf_counter()
    segment_bytes = graph_segment.write_hybrid_graph_segment(
        path,
        doc_ids,
        graph,
        edge_classes=edge_classes,
        lexical_hints=lexical_hints,
        vector_hints=vector_hints,
        score_hints=phase2.edge_score_hints(context, graph),
    )
    write_ms = (time.perf_counter() - started) * 1000.0
    return graph_segment.HybridGraphSegment.open(path), segment_bytes, write_ms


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
    }


def evaluate_tail_ratio(
    args: argparse.Namespace,
    context: deep.DatasetContext,
    entry_index: rabitq8_entry.Rabitq8EntryIndex,
    hub_index: phase2.EntryHubIndex,
    ivf_index: phase2.VectorIvfEntryIndex,
    knn_index: phase2.VectorKnnEntryIndex,
    query_classes: list[str],
    tail_ratio: float,
    work_dir: Path,
) -> dict[str, Any]:
    graph, repair = build_mutable_tail_graph(context, tail_ratio)
    segment, segment_bytes, write_ms = write_tail_segment(
        context,
        graph,
        work_dir / f'{context.name}-{tail_ratio:.2f}.bm25v-tail',
    )
    rows: dict[str, list[dict[str, Any]]] = {
        query_class: [] for query_class in query_classes
    }
    for base_query in context.queries:
        for query_class in query_classes:
            query = phase2.query_variant(base_query, query_class)
            exact_ids, hits_by_doc_id, _exact_ms = deep.exact_rank_map(
                context,
                query,
                args.top_k,
            )
            rows[query_class].append(
                phase2.evaluate_selector(
                    context,
                    segment,
                    entry_index,
                    hub_index,
                    ivf_index,
                    knn_index,
                    query,
                    exact_ids,
                    hits_by_doc_id,
                    args.selector,
                    args.entry_limit,
                    args.source_probe_limit,
                    args.vector_hub_probe_limit,
                    args.vector_ivf_probes,
                    args.vector_ivf_doc_budget,
                    args.vector_graph_seed_limit,
                    args.vector_graph_doc_budget,
                    args.visit_budget,
                    args.top_k,
                )
            )
    return {
        'tail_ratio': tail_ratio,
        'graph': {
            **repair,
            'segment_bytes': segment_bytes,
            'segment_bytes_per_doc': segment_bytes / float(len(context.docs)),
            'segment_write_ms': write_ms,
        },
        'query_classes': {
            query_class: {
                'summary': summarize(query_rows),
                'queries': query_rows,
            }
            for query_class, query_rows in rows.items()
        },
    }


def evaluate_dataset(
    args: argparse.Namespace,
    dataset: str,
    tail_ratios: list[float],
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
    hub_index = phase2.build_entry_hub_index(
        context,
        args.entry_hub_count,
        args.term_hubs_per_token,
    )
    ivf_index = phase2.build_vector_ivf_entry_index(
        context,
        args.vector_ivf_cell_count,
    )
    knn_index = phase2.build_vector_knn_entry_index(
        context,
        args.vector_knn_neighbors,
    )
    tail_results = [
        evaluate_tail_ratio(
            args,
            context,
            entry_index,
            hub_index,
            ivf_index,
            knn_index,
            query_classes,
            tail_ratio,
            work_dir,
        )
        for tail_ratio in tail_ratios
    ]
    return {
        'dataset': dataset,
        'model': args.model,
        'documents': len(context.docs),
        'queries': len(context.queries),
        'tail_results': tail_results,
    }


def cross_dataset_summary(
    results: dict[str, Any],
    tail_ratios: list[float],
    query_classes: list[str],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for query_class in query_classes:
        summary[query_class] = {}
        for tail_ratio in tail_ratios:
            ratio_rows = []
            graph_rows = []
            for result in results.values():
                tail_result = next(
                    item for item in result['tail_results']
                    if item['tail_ratio'] == tail_ratio
                )
                ratio_rows.append(
                    tail_result['query_classes'][query_class]['summary'],
                )
                graph_rows.append(tail_result['graph'])
            summary[query_class][f'{tail_ratio:.2f}'] = {
                'topk_overlap_vs_exact': average([
                    row['topk_overlap_vs_exact'] for row in ratio_rows
                ]),
                'qrels_recall@100': average_optional([
                    row['qrels_recall@100'] for row in ratio_rows
                ]),
                'qrels_ndcg@10': average_optional([
                    row['qrels_ndcg@10'] for row in ratio_rows
                ]),
                'candidate_count': average([
                    row['candidate_count'] for row in ratio_rows
                ]),
                'traversal_ms': average([
                    row['traversal_ms'] for row in ratio_rows
                ]),
                'rerank_ms': average([
                    row['rerank_ms'] for row in ratio_rows
                ]),
                'tail_docs': average([row['tail_docs'] for row in graph_rows]),
                'tail_edges': average([row['tail_edges'] for row in graph_rows]),
                'reverse_edges': average([
                    row['reverse_edges'] for row in graph_rows
                ]),
                'repair_ms': average([row['repair_ms'] for row in graph_rows]),
                'segment_bytes_per_doc': average([
                    row['segment_bytes_per_doc'] for row in graph_rows
                ]),
            }
    return summary


def main() -> None:
    args = parse_args()
    datasets = deep.split_csv(args.datasets)
    query_classes = deep.split_csv(args.query_classes)
    tail_ratios = split_ratios(args.tail_ratios)
    with tempfile.TemporaryDirectory(prefix='bm25v-tail-overlay-') as tmpdir:
        work_dir = Path(tmpdir)
        results = {
            dataset: evaluate_dataset(
                args,
                dataset,
                tail_ratios,
                query_classes,
                work_dir,
            )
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
        'selector': args.selector,
        'entry_hub_count': args.entry_hub_count,
        'term_hubs_per_token': args.term_hubs_per_token,
        'vector_hub_probe_limit': args.vector_hub_probe_limit,
        'vector_ivf_cell_count': args.vector_ivf_cell_count,
        'vector_ivf_probes': args.vector_ivf_probes,
        'vector_ivf_doc_budget': args.vector_ivf_doc_budget,
        'vector_graph_seed_limit': args.vector_graph_seed_limit,
        'vector_graph_doc_budget': args.vector_graph_doc_budget,
        'vector_knn_neighbors': args.vector_knn_neighbors,
        'tail_ratios': tail_ratios,
        'summary': cross_dataset_summary(results, tail_ratios, query_classes),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
