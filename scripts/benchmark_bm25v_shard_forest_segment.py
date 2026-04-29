#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import statistics
import struct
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
QUERY_PLAN_MAGIC = b'BM25VQP1\0'
QUERY_PLAN_HEADER_FORMAT = '<8sIIIIQQQQQff24s'
QUERY_PLAN_HEADER_BYTES = struct.calcsize(QUERY_PLAN_HEADER_FORMAT)
SCORE_TABLE_MAGIC = b'BM25VQS1\0'
SCORE_TABLE_HEADER_FORMAT = '<8sIIIIQQQ16s'
SCORE_TABLE_HEADER_BYTES = struct.calcsize(SCORE_TABLE_HEADER_FORMAT)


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
    query_plan_path: Path | None,
    score_table_path: Path | None,
    args: argparse.Namespace,
    build_dir: Path,
) -> dict[str, Any]:
    query_path = build_dir / 'query.f32'
    segment_format.write_query_vector(query, query_path)
    command = [
        str(binary),
        str(segment_path),
        str(query_path),
        str(args.k),
        str(args.warmup),
        str(args.native_repeats),
    ]
    if query_plan_path is not None:
        if score_table_path is None:
            raise ValueError('query plan requires a score table')
        command.extend(['-', str(query_plan_path), str(score_table_path)])
    completed = run(command)
    return json.loads(completed.stdout)


def pivot_payload(tree: hybrid.HybridTree) -> list[list[float]] | None:
    if tree.pivot_vectors is None:
        return None
    return [
        [float(value) for value in pivot]
        for pivot in tree.pivot_vectors
    ]


def build_lexical_upper_metadata(
    trees: list[hybrid.HybridTree],
) -> bytes:
    postings: dict[str, list[tuple[int, float]]] = {}
    global_node_id = 0
    for tree in trees:
        for node in segment_format.flatten_hivf_nodes(tree.index.root):
            metadata = tree.metadata[int(node.node_id)]
            for term, upper in metadata.title_term_upper.items():
                postings.setdefault(f'title:{term}', []).append(
                    (global_node_id, float(upper))
                )
            for term, upper in metadata.body_term_upper.items():
                postings.setdefault(f'body:{term}', []).append(
                    (global_node_id, float(upper))
                )
            global_node_id += 1
    return segment_format.pack_lexical_upper_metadata(postings)


def build_shard_forest_segment(
    generation: oracle.QuantizedVectorGeneration,
    trees: list[hybrid.HybridTree],
    layout_metadata: dict[str, Any],
    path: Path,
) -> tuple[segment_format.SegmentHeader, dict[str, Any], list[int]]:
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
        layout_metadata=layout_metadata,
        lexical_upper_metadata=build_lexical_upper_metadata(trees),
    )
    header = segment_format.write_generation_segment(
        generation,
        path,
        record_order=record_order,
        shard_forest_metadata=forest_metadata,
    )
    summary = segment_format.segment_file_summary(path)
    return header, summary, record_order


def row_final_score(
    doc: oracle.Document,
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
) -> float:
    if not oracle.passes_filter(doc, query):
        return float('-inf')
    bm25_score, vector_score, title_score, body_score = (
        oracle.raw_components_for_doc(
            doc,
            query,
            stats,
            'l2',
            lexical_enabled=oracle.has_lexical_component(query),
            vector_enabled=oracle.has_vector_component(query),
        )
    )
    hit = oracle.make_fixed_hit_from_raw_components(
        doc,
        query,
        bm25_score,
        vector_score,
        title_score,
        body_score,
        'l2',
        oracle.DEFAULT_BM25_FIXED_PIVOT,
    )
    return float(hit.score)


def node_bm25_upper_for_query(
    tree: hybrid.HybridTree,
    query: oracle.QuerySpec,
) -> list[float]:
    values: list[float] = []
    lexical_enabled = oracle.has_lexical_component(query)
    for node in segment_format.flatten_hivf_nodes(tree.index.root):
        if lexical_enabled:
            raw_upper = hybrid.metadata_bm25_upper(
                tree.metadata[int(node.node_id)],
                query,
            )
            normalized = oracle.fixed_bm25_norm(
                raw_upper,
                oracle.DEFAULT_BM25_FIXED_PIVOT,
            )
            values.append(float(query.bm25_weight * normalized))
        else:
            values.append(0.0)
    return values


def write_query_plan(
    path: Path,
    trees: list[hybrid.HybridTree],
    base_records: int,
    query: oracle.QuerySpec,
) -> None:
    node_bm25_upper: list[float] = []
    for tree in trees:
        node_bm25_upper.extend(node_bm25_upper_for_query(tree, query))

    node_bm25_upper_offset = QUERY_PLAN_HEADER_BYTES
    total_bytes = node_bm25_upper_offset + len(node_bm25_upper) * 4
    header = struct.pack(
        QUERY_PLAN_HEADER_FORMAT,
        QUERY_PLAN_MAGIC,
        1,
        QUERY_PLAN_HEADER_BYTES,
        0,
        0,
        base_records,
        len(trees),
        len(node_bm25_upper),
        node_bm25_upper_offset,
        total_bytes,
        float(query.vector_weight),
        0.0,
        b'\0' * 24,
    )
    with path.open('wb') as handle:
        handle.write(header)
        handle.write(struct.pack(
            f'<{len(node_bm25_upper)}f',
            *node_bm25_upper,
        ))


def write_score_table(
    path: Path,
    generation: oracle.QuantizedVectorGeneration,
    record_order: list[int],
    query: oracle.QuerySpec,
    stats: oracle.Bm25Stats,
) -> None:
    records = list(generation.base_index.records)
    row_scores = [
        row_final_score(records[old_row].doc, query, stats)
        for old_row in record_order
    ]
    row_scores_offset = SCORE_TABLE_HEADER_BYTES
    total_bytes = row_scores_offset + len(row_scores) * 4
    header = struct.pack(
        SCORE_TABLE_HEADER_FORMAT,
        SCORE_TABLE_MAGIC,
        1,
        SCORE_TABLE_HEADER_BYTES,
        0,
        0,
        len(row_scores),
        row_scores_offset,
        total_bytes,
        b'\0' * 16,
    )
    with path.open('wb') as handle:
        handle.write(header)
        handle.write(struct.pack(f'<{len(row_scores)}f', *row_scores))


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
    lexical_upper_options = hybrid.LexicalUpperOptions(
        mode='node-exact',
        family_buckets=128,
        topn=64,
        exact_terms_by_field={'title': set(), 'body': set()},
    )

    for query in queries:
        result = hybrid.query_hivf_hybrid(
            trees,
            query,
            stats,
            scheduler_mode,
            lexical_upper_options,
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
                    lexical_upper_options,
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
    header, segment_summary, record_order = build_shard_forest_segment(
        generation,
        trees,
        layout_metadata,
        segment_path,
    )
    first_plan_path = build_dir / f'query-plan-{queries[0].name}.bm25vqp'
    first_score_path = build_dir / f'score-table-{queries[0].name}.bm25vqs'
    write_query_plan(
        first_plan_path,
        trees,
        len(record_order),
        queries[0],
    )
    write_score_table(
        first_score_path,
        generation,
        record_order,
        queries[0],
        stats,
    )
    native_probe = run_native_parse_probe(
        native_binary,
        segment_path,
        queries[0],
        first_plan_path,
        first_score_path,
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
    native_probes: dict[str, dict[str, Any]] = {
        queries[0].name: native_probe,
    }
    for query in queries[1:]:
        plan_path = build_dir / f'query-plan-{query.name}.bm25vqp'
        score_path = build_dir / f'score-table-{query.name}.bm25vqs'
        write_query_plan(
            plan_path,
            trees,
            len(record_order),
            query,
        )
        write_score_table(
            score_path,
            generation,
            record_order,
            query,
            stats,
        )
        native_probes[query.name] = run_native_parse_probe(
            native_binary,
            segment_path,
            query,
            plan_path,
            score_path,
            args,
            build_dir,
        )
    native_matches: list[bool] = []
    native_mean_ms: list[float] = []
    native_scored: list[float] = []
    native_score_lookups: list[float] = []
    native_nodes: list[float] = []
    native_leaves: list[float] = []
    for query in queries:
        probe = native_probes[query.name]
        native_result = probe.get('shard_forest_native', {})
        native_topk_doc_ids = native_result.get('topk_sample_doc_ids', [])
        oracle_topk_doc_ids = [
            hit.doc_id for hit in exact_results[query.name].hits[:args.k]
        ]
        native_match = native_topk_doc_ids[:args.k] == oracle_topk_doc_ids
        native_matches.append(native_match)
        native_mean_ms.append(float(native_result.get('mean_ms', 0.0)))
        native_scored.append(float(native_result.get('mean_candidates', 0.0)))
        native_score_lookups.append(float(
            native_result.get('mean_score_lookups', 0.0),
        ))
        native_nodes.append(float(native_result.get('mean_nodes_popped', 0.0)))
        native_leaves.append(float(native_result.get('mean_leaves_opened', 0.0)))
        query_payload[query.name]['native'] = {
            'topk_matches_oracle': native_match,
            'topk_doc_ids': native_topk_doc_ids[:args.k],
            'oracle_topk_doc_ids': oracle_topk_doc_ids,
            'elapsed_ms': native_result.get('mean_ms'),
            'scored_documents': native_result.get('mean_candidates'),
            'score_lookups': native_result.get('mean_score_lookups'),
            'score_lookup_ratio': (
                native_result.get('mean_score_lookup_ratio')
            ),
            'nodes_popped': native_result.get('mean_nodes_popped'),
            'leaves_opened': native_result.get('mean_leaves_opened'),
            'frontier_upper_bound': native_result.get('mean_frontier_upper'),
            'topk_threshold': native_result.get('mean_topk_threshold'),
        }
    forest = segment_summary['shard_forest_metadata']
    native_topk_doc_ids = (
        native_probe.get('shard_forest_native', {})
        .get('topk_sample_doc_ids', [])
    )
    oracle_topk_doc_ids = [
        hit.doc_id for hit in exact_results[queries[0].name].hits[:args.k]
    ]
    native_topk_matches = native_topk_doc_ids[:args.k] == oracle_topk_doc_ids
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
                'layout_metadata_bytes': forest.get(
                    'layout_metadata_bytes',
                    0,
                ),
                'total_shard_rows': forest['total_shard_rows'],
                'shards_sample': forest['shards_sample'],
                'lexical_upper_metadata': forest.get(
                    'lexical_upper_metadata',
                ),
            },
            'native_parse_probe': {
                'bench': native_probe['bench'],
                'scan_mode': native_probe['scan_mode'],
                'shard_forest': native_probe['shard_forest'],
                'shard_count': native_probe['shard_count'],
                'shard_forest_layout_metadata_bytes': native_probe.get(
                    'shard_forest_layout_metadata_bytes',
                    0,
                ),
                'mean_scan_records': native_probe['mean_scan_records'],
                'scalar_mean_ms': native_probe['scalar']['mean_ms'],
                'native_mean_ms': (
                    native_probe.get('shard_forest_native', {})
                    .get('mean_ms')
                ),
                'native_scored_documents': (
                    native_probe.get('shard_forest_native', {})
                    .get('mean_candidates')
                ),
                'native_score_lookups': (
                    native_probe.get('shard_forest_native', {})
                    .get('mean_score_lookups')
                ),
                'native_score_lookup_ratio': (
                    native_probe.get('shard_forest_native', {})
                    .get('mean_score_lookup_ratio')
                ),
                'native_nodes_popped': (
                    native_probe.get('shard_forest_native', {})
                    .get('mean_nodes_popped')
                ),
                'native_leaves_opened': (
                    native_probe.get('shard_forest_native', {})
                    .get('mean_leaves_opened')
                ),
                'native_certified_count': (
                    native_probe.get('shard_forest_native', {})
                    .get('certified_count')
                ),
                'native_topk_matches_oracle': native_topk_matches,
                'native_topk_doc_ids': native_topk_doc_ids[:args.k],
                'oracle_topk_doc_ids': oracle_topk_doc_ids,
            },
            'native_parity': {
                'query_count': len(queries),
                'topk_match_count': sum(1 for item in native_matches if item),
                'topk_mismatch_count': sum(
                    1 for item in native_matches if not item
                ),
                'topk_match_rate': (
                    sum(1 for item in native_matches if item) /
                    max(len(native_matches), 1)
                ),
                'mean_native_ms': statistics.fmean(native_mean_ms),
                'mean_native_scored_documents': statistics.fmean(
                    native_scored
                ),
                'mean_native_score_lookups': statistics.fmean(
                    native_score_lookups
                ),
                'mean_native_score_lookup_ratio': (
                    statistics.fmean(native_score_lookups) /
                    max(float(len(record_order)), 1.0)
                ),
                'mean_native_nodes_popped': statistics.fmean(native_nodes),
                'mean_native_leaves_opened': statistics.fmean(native_leaves),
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
                'native_parity': item['metadata']['native_parity'],
            }
            for item in configs
        ],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
