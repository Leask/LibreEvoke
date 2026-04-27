#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import benchmark_bm25v_hivf_gate as hivf
import benchmark_bm25v_hivf_hybrid as hybrid
import benchmark_bm25v_oracle as oracle
import bm25v_segment_format as segment_format


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_segment_scan_bench.c'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-shard-forest-segment-scifact-bge-m3-current.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build and validate a BM25v field/term-family shard-forest '
            'segment prototype.'
        ),
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=(
            oracle.DEFAULT_FIXTURE_DIR /
            'beir-scifact-bge-m3' /
            'docs.jsonl'
        ),
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=(
            oracle.DEFAULT_FIXTURE_DIR /
            'beir-scifact-bge-m3' /
            'queries.jsonl'
        ),
    )
    parser.add_argument('--docs', type=int, default=5000)
    parser.add_argument('--query-limit', type=int, default=25)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument(
        '--configs',
        type=hivf.parse_configs,
        default=tuple(hivf.parse_config(item) for item in ('32x3x8',)),
    )
    parser.add_argument('--iterations', type=int, default=2)
    parser.add_argument(
        '--layout-mode',
        choices=(
            'adaptive_field_term_family_hivf',
            'workload_adaptive_field_term_family_hivf',
            'value_adaptive_field_term_family_hivf',
        ),
        default='adaptive_field_term_family_hivf',
    )
    parser.add_argument(
        '--hivf-bound-mode',
        choices=('centroid_radius', 'pivot_range'),
        default='centroid_radius',
    )
    parser.add_argument('--hivf-pivot-count', type=int, default=8)
    parser.add_argument('--term-shards', type=int, default=256)
    parser.add_argument(
        '--term-family-buckets',
        type=int,
        default=hybrid.DEFAULT_TERM_FAMILY_BUCKETS,
    )
    parser.add_argument('--query-label-boost', type=float, default=8.0)
    parser.add_argument('--label-value-weight', type=float, default=2.0)
    parser.add_argument('--label-query-weight', type=float, default=8.0)
    parser.add_argument('--label-tightness-weight', type=float, default=2.0)
    parser.add_argument(
        '--source-scheduler-mode',
        choices=('fused_upper', 'query_match_first'),
        default='fused_upper',
    )
    parser.add_argument(
        '--levels',
        type=int,
        default=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
    )
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--native-repeats', type=int, default=3)
    parser.add_argument('--cc', default='cc')
    parser.add_argument(
        '--cflags',
        default='-O3 -std=c11 -Wall -Wextra -pedantic',
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def git_text(args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ['git', *args],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ''
    return completed.stdout.strip()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def build_generation(
    docs: list[oracle.Document],
    levels: int,
) -> oracle.QuantizedVectorGeneration:
    return oracle.build_quantized_vector_generation(
        docs,
        delta_docs=[],
        deleted_doc_ids=set(),
        levels=levels,
        generation_id=1,
    )


def run(
    args: list[str],
    cwd: Path = REPO_ROOT,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    )


def compile_native_parser(args: argparse.Namespace, build_dir: Path) -> Path:
    binary = build_dir / 'bm25v_segment_scan_bench'
    run([
        args.cc,
        *args.cflags.split(),
        str(SOURCE),
        '-o',
        str(binary),
        '-lm',
    ])
    return binary


def run_native_parse_probe(
    binary: Path,
    segment_path: Path,
    query: oracle.QuerySpec,
    args: argparse.Namespace,
    build_dir: Path,
) -> dict[str, Any]:
    query_path = build_dir / 'query.f32'
    segment_format.write_query_vector(query, query_path)
    completed = run([
        str(binary),
        str(segment_path),
        str(query_path),
        str(args.k),
        str(args.warmup),
        str(args.native_repeats),
    ])
    return json.loads(completed.stdout)


def pivot_payload(tree: hybrid.HybridTree) -> list[list[float]] | None:
    if tree.pivot_vectors is None:
        return None
    return [
        [float(value) for value in pivot]
        for pivot in tree.pivot_vectors
    ]


def build_shard_forest_segment(
    generation: oracle.QuantizedVectorGeneration,
    trees: list[hybrid.HybridTree],
    path: Path,
) -> tuple[segment_format.SegmentHeader, dict[str, Any]]:
    records = list(generation.base_index.records)
    dimensions = generation.base_index.dimensions
    doc_row_by_id = {
        int(record.doc.doc_id): row
        for row, record in enumerate(records)
    }
    record_order: list[int] = []
    shard_payloads: list[dict[str, Any]] = []

    for tree in trees:
        local_leaf_order = segment_format.hivf_leaf_row_order(
            tree.index,
            len(tree.index.docs),
        )
        row_start = len(record_order)
        for local_row in local_leaf_order:
            doc_id = int(tree.index.docs[local_row].doc_id)
            record_order.append(doc_row_by_id[doc_id])
        row_map = {
            int(local_row): row_start + offset
            for offset, local_row in enumerate(local_leaf_order)
        }
        hivf_blob = segment_format.pack_hivf_metadata(
            tree.index,
            dimensions,
            len(records),
            row_map=row_map,
            leaf_contiguous=True,
            pivot_vectors=pivot_payload(tree),
        )
        shard_payloads.append({
            'label': tree.label,
            'row_start': row_start,
            'row_count': len(local_leaf_order),
            'hivf_metadata': hivf_blob,
            'node_count': tree.index.root.subtree_node_count,
            'leaf_count': tree.index.root.leaf_count,
            'dimensions': dimensions,
        })

    if sorted(record_order) != list(range(len(records))):
        raise ValueError('shard forest record order must cover base records')
    forest_metadata = segment_format.pack_shard_forest_metadata(
        shard_payloads,
        len(records),
    )
    header = segment_format.write_generation_segment(
        generation,
        path,
        record_order=record_order,
        shard_forest_metadata=forest_metadata,
    )
    summary = segment_format.segment_file_summary(path)
    return header, summary


def run_hybrid_parity(
    trees: list[hybrid.HybridTree],
    queries: list[oracle.QuerySpec],
    stats: oracle.Bm25Stats,
    exact_results: dict[str, oracle.QueryResult],
    scheduler_mode: str,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    results: list[hybrid.HybridHivfResult] = []
    metrics: list[dict[str, Any]] = []
    latencies: list[float] = []
    query_payload: dict[str, Any] = {}

    for query in queries:
        result = hybrid.query_hivf_hybrid(
            trees,
            query,
            stats,
            scheduler_mode,
        )
        candidate = hybrid.result_candidate(result)
        metric = oracle.quality_metrics(exact_results[query.name], candidate)
        results.append(result)
        metrics.append(metric)
        latencies.append(result.elapsed_ms)
        for _ in range(max(repeats - 1, 0)):
            latencies.append(
                hybrid.query_hivf_hybrid(
                    trees,
                    query,
                    stats,
                    scheduler_mode,
                ).elapsed_ms
            )
        query_payload[query.name] = {
            'elapsed_ms': result.elapsed_ms,
            'nodes_popped': result.nodes_popped,
            'leaves_opened': result.leaves_opened,
            'scored_documents': result.scored_documents,
            'frontier_upper_bound': result.frontier_upper_bound,
            'topk_threshold': result.topk_threshold,
            'stop_reason': result.stop_reason,
            'tree_explain': result.tree_explain,
            'quality': metric,
        }

    scored = statistics.fmean(result.scored_documents for result in results)
    summary = {
        'query_ms': oracle.summarize_latencies(latencies),
        'executor': {
            'mean_nodes_total': statistics.fmean(
                result.nodes_total for result in results
            ),
            'mean_nodes_popped': statistics.fmean(
                result.nodes_popped for result in results
            ),
            'mean_leaves_total': statistics.fmean(
                result.leaves_total for result in results
            ),
            'mean_leaves_opened': statistics.fmean(
                result.leaves_opened for result in results
            ),
            'mean_scored_documents': scored,
            'mean_filtered_documents': statistics.fmean(
                result.filtered_documents for result in results
            ),
            'mean_duplicate_documents': statistics.fmean(
                result.duplicate_documents for result in results
            ),
            'bound_certified_count': sum(
                1 for result in results
                if result.stop_reason == 'hivf_hybrid_bound_certified'
            ),
        },
        'quality': oracle.aggregate_quality(metrics),
        'certification': {
            'certified_count': sum(1 for result in results if result.certified),
            'certification_failure_count': sum(
                1 for metric in metrics if metric['oracle_miss_count'] > 0
            ),
            'certification_rate': (
                sum(1 for result in results if result.certified) /
                max(len(results), 1)
            ),
        },
    }
    return summary, query_payload


def run_config(
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    generation: oracle.QuantizedVectorGeneration,
    stats: oracle.Bm25Stats,
    exact_results: dict[str, oracle.QueryResult],
    config: hivf.HivfConfig,
    args: argparse.Namespace,
    build_dir: Path,
    native_binary: Path,
) -> dict[str, Any]:
    print(
        f'building shard-forest segment config={hivf.config_label(config)} '
        f'layout={args.layout_mode}',
        flush=True,
    )
    trees, build_ms, layout_metadata = hybrid.build_hybrid_trees(
        docs,
        stats,
        config,
        args,
        workload_queries=queries,
    )
    segment_path = (
        build_dir / f'shard-forest-{hivf.config_label(config)}.bm25vseg'
    )
    header, segment_summary = build_shard_forest_segment(
        generation,
        trees,
        segment_path,
    )
    native_probe = run_native_parse_probe(
        native_binary,
        segment_path,
        queries[0],
        args,
        build_dir,
    )
    parity_summary, query_payload = run_hybrid_parity(
        trees,
        queries,
        stats,
        exact_results,
        args.source_scheduler_mode,
        args.repeats,
    )
    forest = segment_summary['shard_forest_metadata']
    parity_summary.update({
        'config': {
            'label': hivf.config_label(config),
            'branch_factor': config.branch_factor,
            'max_depth': config.max_depth,
            'leaf_size': config.leaf_size,
            'iterations': args.iterations,
            'layout_mode': args.layout_mode,
            'hivf_bound_mode': args.hivf_bound_mode,
            'term_shards': args.term_shards,
            'source_scheduler_mode': args.source_scheduler_mode,
        },
        'metadata': {
            'layout_build_ms': build_ms,
            'layout_metadata': layout_metadata,
            'segment_total_bytes': header.total_bytes,
            'segment_payload_offsets': header.to_dict(),
            'shard_forest': {
                'bytes': forest['bytes'],
                'shard_count': forest['shard_count'],
                'total_shard_rows': forest['total_shard_rows'],
                'shards_sample': forest['shards_sample'],
            },
            'native_parse_probe': {
                'bench': native_probe['bench'],
                'scan_mode': native_probe['scan_mode'],
                'shard_forest': native_probe['shard_forest'],
                'shard_count': native_probe['shard_count'],
                'mean_scan_records': native_probe['mean_scan_records'],
                'scalar_mean_ms': native_probe['scalar']['mean_ms'],
            },
            'mean_tree_count': len(trees),
            'mean_nodes_total': statistics.fmean(
                tree.index.root.subtree_node_count for tree in trees
            ),
            'mean_leaves_total': statistics.fmean(
                tree.index.root.leaf_count for tree in trees
            ),
        },
        'queries': query_payload,
    })
    return parity_summary


def main() -> int:
    args = parse_args()
    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        args.fixture_docs,
        args.fixture_queries,
        args.docs,
        args.query_limit,
        args.k,
    )
    docs, queries, dataset_name, vector_metric = oracle.validate_dataset(
        docs,
        queries,
        dataset_name,
        'l2',
    )
    stats = oracle.build_bm25_stats(docs)
    exact_results = {
        query.name: oracle.fixed_oracle(docs, query, stats, vector_metric)
        for query in queries
    }
    generation = build_generation(docs, args.levels)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(
        prefix='bm25v-shard-forest-segment-',
    ) as temp_dir:
        build_dir = Path(temp_dir)
        native_binary = compile_native_parser(args, build_dir)
        configs = [
            run_config(
                docs,
                queries,
                generation,
                stats,
                exact_results,
                config,
                args,
                build_dir,
                native_binary,
            )
            for config in args.configs
        ]

    payload: dict[str, Any] = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'elapsed_ms': (time.perf_counter() - started) * 1000.0,
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'git_branch': git_text(['branch', '--show-current']),
        'dataset': oracle.dataset_payload(
            docs,
            queries,
            dataset_name,
            vector_metric,
        ),
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'system': platform.system(),
            'release': platform.release(),
            'python': platform.python_version(),
        },
        'configs': configs,
    }
    write_json(args.output, payload)
    print(json.dumps({
        'output': str(args.output),
        'configs': [
            {
                'label': item['config']['label'],
                'layout': item['config']['layout_mode'],
                'query_ms': item['query_ms'],
                'executor': item['executor'],
                'quality': item['quality'],
                'certification': item['certification'],
                'shard_forest': item['metadata']['shard_forest'],
                'native_parse_probe': item['metadata']['native_parse_probe'],
            }
            for item in configs
        ],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
