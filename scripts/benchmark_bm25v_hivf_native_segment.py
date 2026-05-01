#!/usr/bin/env python3

from __future__ import annotations

import argparse
import heapq
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import benchmark_bm25v_hivf_gate as hivf
import benchmark_bm25v_oracle as oracle
import bm25v_segment_format as segment_format


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_segment_scan_bench.c'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-hivf-native-segment-gist1m-current.json'
)
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_hivf_native_segment')
QuantizedBoxBounds = dict[int, tuple[hivf.np.ndarray, hivf.np.ndarray, float]]
PivotRangeBounds = dict[int, tuple[hivf.np.ndarray, hivf.np.ndarray]]
VectorCoverBallBounds = dict[int, tuple[hivf.np.ndarray, hivf.np.ndarray]]
VectorSubspaceCoverBallBounds = dict[int, list[
    tuple[hivf.np.ndarray, hivf.np.ndarray, int, int]
]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark native hIVF traversal inside a BM25v segment.',
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'docs.jsonl',
        help='Document fixture JSONL.',
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'gist1m' / 'queries.jsonl',
        help='Query fixture JSONL.',
    )
    parser.add_argument('--docs', type=int, default=5000)
    parser.add_argument(
        '--tile-docs',
        action='store_true',
        help='Repeat fixture documents to reach --docs for scaling smoke.',
    )
    parser.add_argument('--query-limit', type=int, default=5)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument(
        '--configs',
        type=hivf.parse_configs,
        default=tuple(hivf.parse_config(item) for item in ('32x3x8',)),
        help='Comma-separated branchxdepthxleaf_size configs.',
    )
    parser.add_argument('--iterations', type=int, default=1)
    parser.add_argument(
        '--levels',
        type=int,
        default=oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
    )
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument(
        '--leaf-contiguous',
        action='store_true',
        help='Write segment records in hIVF leaf order.',
    )
    parser.add_argument(
        '--hivf-bound-mode',
        choices=(
            'centroid_radius',
            'quantized_box',
            'pivot_range',
            'vector_cover_balls',
            'vector_subspace_cover_balls',
        ),
        default='centroid_radius',
        help='Exact-safe hIVF node lower-bound metadata.',
    )
    parser.add_argument(
        '--hivf-vector-cover-balls',
        type=int,
        default=32,
        help='Vector cover balls per hIVF node for vector_cover_balls mode.',
    )
    parser.add_argument(
        '--hivf-vector-cover-bits',
        type=int,
        choices=(8, 16),
        default=8,
        help='Vector cover-ball center quantization bits.',
    )
    parser.add_argument(
        '--hivf-vector-subspace-cover-balls',
        type=int,
        default=4,
        help='Cover balls per subspace for vector_subspace_cover_balls mode.',
    )
    parser.add_argument(
        '--hivf-vector-subspace-cover-count',
        type=int,
        default=16,
        help='Subspaces for vector_subspace_cover_balls mode.',
    )
    parser.add_argument(
        '--hivf-vector-subspace-cover-bits',
        type=int,
        choices=(8, 16),
        default=8,
        help='Subspace cover-ball center quantization bits.',
    )
    parser.add_argument(
        '--hivf-pivot-count',
        type=int,
        default=8,
        help='Global farthest-first pivots for pivot_range hIVF bounds.',
    )
    parser.add_argument(
        '--hivf-cover-max-depth',
        type=int,
        default=-1,
        help='Maximum hIVF node depth that may use cover-ball bounds.',
    )
    parser.add_argument('--cc', default='cc')
    parser.add_argument(
        '--cflags',
        default='-O3 -std=c11 -Wall -Wextra -pedantic',
    )
    parser.add_argument(
        '--build-dir',
        type=Path,
        default=DEFAULT_BUILD_DIR,
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def run(
    args: list[str],
    cwd: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    process_env = os.environ.copy()
    if env is not None:
        process_env.update(env)
    return subprocess.run(
        args,
        cwd=cwd,
        env=process_env,
        check=True,
        text=True,
        capture_output=True,
    )


def git_text(args: list[str]) -> str:
    try:
        completed = run(['git', *args])
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ''
    return completed.stdout.strip()


def compile_benchmark(args: argparse.Namespace, build_dir: Path) -> Path:
    binary = build_dir / 'bm25v_segment_scan_bench'
    build_dir.mkdir(parents=True, exist_ok=True)
    run([
        args.cc,
        *args.cflags.split(),
        str(SOURCE),
        '-o',
        str(binary),
        '-lm',
    ])
    return binary


def load_vector_only_fixture(
    args: argparse.Namespace,
) -> tuple[list[oracle.Document], list[oracle.QuerySpec], str, str]:
    docs, queries, dataset_name = oracle.load_fixture_jsonl(
        args.fixture_docs,
        args.fixture_queries,
        args.docs,
        args.query_limit,
        args.k,
    )
    if args.tile_docs and docs and len(docs) < args.docs:
        source_docs = tuple(docs)
        tiled: list[oracle.Document] = []
        while len(tiled) < args.docs:
            cycle = len(tiled) // len(source_docs)
            for doc in source_docs:
                if len(tiled) >= args.docs:
                    break
                tiled.append(replace(
                    doc,
                    doc_id=doc.doc_id + (cycle * 10_000_000),
                ))
        docs = tiled
        dataset_name = f'{dataset_name}-tiled'

    queries = [
        replace(
            query,
            k=args.k,
            query_tokens=(),
            bm25_weight=0.0,
            vector_weight=1.0,
        )
        for query in queries
    ]
    return oracle.validate_dataset(docs, queries, dataset_name, 'l2')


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


def topk_upper_push(values: list[float], k: int, value: float) -> None:
    values.append(value)
    values.sort()
    if len(values) > k:
        values.pop()


def flatten_hivf_nodes(root: Any) -> list[Any]:
    nodes: list[Any] = []

    def visit(node: Any) -> None:
        nodes.append(node)
        for child in node.children:
            visit(child)

    visit(root)
    return nodes


def build_quantized_box_bounds(
    index: hivf.HivfIndex,
    generation: oracle.QuantizedVectorGeneration,
) -> QuantizedBoxBounds:
    records = generation.base_index.records
    bounds: QuantizedBoxBounds = {}
    for node in flatten_hivf_nodes(index.root):
        node_codes = hivf.np.asarray(
            [tuple(records[int(row)].code) for row in node.doc_indices],
            dtype=hivf.np.float32,
        )
        node_errors = [
            float(records[int(row)].error) for row in node.doc_indices
        ]
        bounds[int(node.node_id)] = (
            node_codes.min(axis=0),
            node_codes.max(axis=0),
            max(node_errors),
        )
    return bounds


def squared_l2_to_seed(
    vectors: hivf.np.ndarray,
    seed: hivf.np.ndarray,
) -> hivf.np.ndarray:
    deltas = vectors - seed
    return hivf.np.einsum('ij,ij->i', deltas, deltas)


def choose_pivot_vectors(
    vectors: hivf.np.ndarray,
    pivot_count: int,
) -> hivf.np.ndarray:
    if pivot_count <= 0:
        return hivf.np.empty((0, vectors.shape[1]), dtype=hivf.np.float32)
    target = min(pivot_count, vectors.shape[0])
    seed_indices = [0]
    min_distances = squared_l2_to_seed(vectors, vectors[0])
    while len(seed_indices) < target:
        next_index = int(hivf.np.argmax(min_distances))
        seed_indices.append(next_index)
        min_distances = hivf.np.minimum(
            min_distances,
            squared_l2_to_seed(vectors, vectors[next_index]),
        )
    return vectors[seed_indices].copy()


def build_pivot_range_bounds(
    index: hivf.HivfIndex,
    pivot_vectors: hivf.np.ndarray,
) -> PivotRangeBounds:
    bounds: PivotRangeBounds = {}
    if pivot_vectors.shape[0] == 0:
        return bounds
    for node in flatten_hivf_nodes(index.root):
        node_vectors = index.vectors[node.doc_indices]
        deltas = node_vectors[:, None, :] - pivot_vectors[None, :, :]
        distances = hivf.np.sqrt(hivf.np.einsum('ijk,ijk->ij', deltas, deltas))
        bounds[int(node.node_id)] = (
            distances.min(axis=0),
            distances.max(axis=0),
        )
    return bounds


def build_vector_cover_ball_bounds(
    index: hivf.HivfIndex,
    ball_count: int,
    bits: int,
) -> VectorCoverBallBounds:
    min_values, steps = segment_format.vector_cover_quantization_params(
        index.vectors,
        bits,
    )
    levels = float((1 << bits) - 1)
    bounds: VectorCoverBallBounds = {}
    for node in flatten_hivf_nodes(index.root):
        node_vectors = hivf.np.asarray(
            index.vectors[node.doc_indices],
            dtype=hivf.np.float32,
        )
        centers, radii = segment_format.vector_cover_balls_for_node(
            node_vectors,
            ball_count,
        )
        codes = hivf.np.rint((centers - min_values) / steps)
        codes = hivf.np.clip(codes, 0.0, levels)
        decoded = (min_values + codes.astype(hivf.np.float32) * steps).astype(
            hivf.np.float32,
        )
        errors = decoded - centers
        center_errors = hivf.np.sqrt(hivf.np.einsum('ij,ij->i', errors, errors))
        bounds[int(node.node_id)] = (
            decoded,
            (radii + center_errors.astype(hivf.np.float32)).astype(
                hivf.np.float32,
            ),
        )
    return bounds


def build_vector_subspace_cover_ball_bounds(
    index: hivf.HivfIndex,
    ball_count: int,
    subspace_count: int,
    bits: int,
) -> VectorSubspaceCoverBallBounds:
    min_values, steps = segment_format.vector_cover_quantization_params(
        index.vectors,
        bits,
    )
    subspaces = segment_format.split_subspace_ranges(
        index.vectors.shape[1],
        subspace_count,
    )
    levels = float((1 << bits) - 1)
    bounds: VectorSubspaceCoverBallBounds = {}
    for node in flatten_hivf_nodes(index.root):
        node_vectors = hivf.np.asarray(
            index.vectors[node.doc_indices],
            dtype=hivf.np.float32,
        )
        node_bounds: list[tuple[
            hivf.np.ndarray,
            hivf.np.ndarray,
            int,
            int,
        ]] = []
        for start, end in subspaces:
            centers, radii = segment_format.vector_cover_balls_for_node(
                node_vectors[:, start:end],
                ball_count,
            )
            sub_min_values = min_values[start:end]
            sub_steps = steps[start:end]
            codes = hivf.np.rint((centers - sub_min_values) / sub_steps)
            codes = hivf.np.clip(codes, 0.0, levels)
            decoded = (
                sub_min_values +
                codes.astype(hivf.np.float32) * sub_steps
            ).astype(hivf.np.float32)
            errors = decoded - centers
            center_errors = hivf.np.sqrt(
                hivf.np.einsum('ij,ij->i', errors, errors),
            )
            node_bounds.append((
                decoded,
                (radii + center_errors.astype(hivf.np.float32)).astype(
                    hivf.np.float32,
                ),
                start,
                end,
            ))
        bounds[int(node.node_id)] = node_bounds
    return bounds


def node_lower_bound(
    node: Any,
    query_vector: hivf.np.ndarray,
    generation: oracle.QuantizedVectorGeneration,
    quantized_box_bounds: QuantizedBoxBounds | None,
    pivot_vectors: hivf.np.ndarray | None = None,
    pivot_range_bounds: PivotRangeBounds | None = None,
    pivot_query_distances: hivf.np.ndarray | None = None,
    vector_cover_ball_bounds: VectorCoverBallBounds | None = None,
    vector_subspace_cover_ball_bounds: (
        VectorSubspaceCoverBallBounds | None
    ) = None,
    cover_max_depth: int = -1,
) -> float:
    lower_bound = hivf.node_lower_bound(node, query_vector)
    if quantized_box_bounds is not None:
        min_codes, max_codes, max_error = quantized_box_bounds[int(node.node_id)]
        mins = hivf.np.asarray(
            generation.base_index.mins,
            dtype=hivf.np.float32,
        )
        steps = hivf.np.asarray(
            generation.base_index.steps,
            dtype=hivf.np.float32,
        )
        box_min = mins + min_codes * steps
        box_max = mins + max_codes * steps
        deltas = hivf.np.where(
            query_vector < box_min,
            box_min - query_vector,
            hivf.np.where(query_vector > box_max, query_vector - box_max, 0.0),
        )
        box_lower = max(0.0, float(hivf.np.linalg.norm(deltas)) - max_error)
        lower_bound = max(lower_bound, box_lower)
    if (
        pivot_vectors is not None and
        pivot_range_bounds is not None and
        pivot_query_distances is not None and
        pivot_vectors.shape[0] > 0
    ):
        min_distances, max_distances = pivot_range_bounds[int(node.node_id)]
        candidates = hivf.np.maximum(
            hivf.np.maximum(
                min_distances - pivot_query_distances,
                pivot_query_distances - max_distances,
            ),
            0.0,
        )
        lower_bound = max(lower_bound, float(candidates.max()))
    if (
        vector_cover_ball_bounds is not None and
        (cover_max_depth < 0 or int(node.depth) <= cover_max_depth)
    ):
        centers, radii = vector_cover_ball_bounds[int(node.node_id)]
        deltas = centers - query_vector
        distances = hivf.np.sqrt(hivf.np.einsum('ij,ij->i', deltas, deltas))
        ball_lowers = hivf.np.maximum(distances - radii, 0.0)
        lower_bound = max(lower_bound, float(ball_lowers.min()))
    if (
        vector_subspace_cover_ball_bounds is not None and
        (cover_max_depth < 0 or int(node.depth) <= cover_max_depth)
    ):
        subspace_sum = 0.0
        for centers, radii, start, end in (
            vector_subspace_cover_ball_bounds[int(node.node_id)]
        ):
            sub_query = query_vector[start:end]
            deltas = centers - sub_query
            distances = hivf.np.sqrt(
                hivf.np.einsum('ij,ij->i', deltas, deltas),
            )
            ball_lowers = hivf.np.maximum(distances - radii, 0.0)
            subspace_lower = float(ball_lowers.min())
            subspace_sum += subspace_lower * subspace_lower
        lower_bound = max(lower_bound, subspace_sum ** 0.5)
    return lower_bound


def python_hivf_upper_gate_reference(
    index: hivf.HivfIndex,
    generation: oracle.QuantizedVectorGeneration,
    query: oracle.QuerySpec,
    quantized_box_bounds: QuantizedBoxBounds | None = None,
    pivot_vectors: hivf.np.ndarray | None = None,
    pivot_range_bounds: PivotRangeBounds | None = None,
    vector_cover_ball_bounds: VectorCoverBallBounds | None = None,
    vector_subspace_cover_ball_bounds: (
        VectorSubspaceCoverBallBounds | None
    ) = None,
    cover_max_depth: int = -1,
) -> dict[str, Any]:
    query_vector = hivf.np.asarray(query.query_vector, dtype=hivf.np.float32)
    pivot_query_distances = None
    if pivot_vectors is not None and pivot_vectors.shape[0] > 0:
        pivot_deltas = pivot_vectors - query_vector
        pivot_query_distances = hivf.np.sqrt(
            hivf.np.einsum('ij,ij->i', pivot_deltas, pivot_deltas),
        )
    frontier: list[tuple[float, int, Any]] = []
    next_id = 0
    heapq.heappush(
        frontier,
        (
            node_lower_bound(
                index.root,
                query_vector,
                generation,
                quantized_box_bounds,
                pivot_vectors,
                pivot_range_bounds,
                pivot_query_distances,
                vector_cover_ball_bounds,
                vector_subspace_cover_ball_bounds,
                cover_max_depth,
            ),
            next_id,
            index.root,
        ),
    )
    next_id += 1
    topk_uppers: list[float] = []
    opened_rows: list[int] = []
    nodes_popped = 0
    leaves_opened = 0

    while frontier:
        lower_bound, _, node = heapq.heappop(frontier)
        gate = topk_uppers[-1] if len(topk_uppers) >= query.k else float('inf')
        if len(topk_uppers) >= query.k and lower_bound > gate:
            break
        nodes_popped += 1
        if node.children:
            for child in node.children:
                heapq.heappush(
                    frontier,
                    (
                        node_lower_bound(
                            child,
                            query_vector,
                            generation,
                            quantized_box_bounds,
                            pivot_vectors,
                            pivot_range_bounds,
                            pivot_query_distances,
                            vector_cover_ball_bounds,
                            vector_subspace_cover_ball_bounds,
                            cover_max_depth,
                        ),
                        next_id,
                        child,
                    ),
                )
                next_id += 1
            continue
        leaves_opened += 1
        for local_index in node.doc_indices:
            row = int(local_index)
            record = generation.base_index.records[row]
            _, upper = oracle.quantized_l2_bounds(record, query.query_vector)
            opened_rows.append(row)
            topk_upper_push(topk_uppers, query.k, upper)

    final_gate = topk_uppers[-1]
    candidates = 0
    candidate_doc_id_sum = 0
    candidate_doc_id_xor = 0
    for row in opened_rows:
        record = generation.base_index.records[row]
        lower, _ = oracle.quantized_l2_bounds(record, query.query_vector)
        if lower <= final_gate:
            candidates += 1
            doc_id = int(record.doc.doc_id)
            candidate_doc_id_sum += doc_id
            candidate_doc_id_xor ^= doc_id
    return {
        'opened_rows': len(opened_rows),
        'candidate_count': candidates,
        'candidate_doc_id_sum': candidate_doc_id_sum,
        'candidate_doc_id_xor': candidate_doc_id_xor,
        'nodes_popped': nodes_popped,
        'leaves_opened': leaves_opened,
        'gate': final_gate,
    }


def run_native_segment(
    binary: Path,
    segment_path: Path,
    query_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    env = None
    if args.hivf_cover_max_depth >= 0:
        env = {
            'BM25V_HIVF_COVER_MAX_DEPTH': str(args.hivf_cover_max_depth),
        }
    completed = run([
        str(binary),
        str(segment_path),
        str(query_path),
        str(args.k),
        str(args.warmup),
        str(args.repeats),
    ], env=env)
    return json.loads(completed.stdout)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate_native(results: list[dict[str, Any]]) -> dict[str, Any]:
    scalar = [result['scalar'] for result in results]
    payload: dict[str, Any] = {
        'scalar': {
            'mean_ms': mean([float(item['mean_ms']) for item in scalar]),
            'mean_hivf_ms': mean([
                float(item.get('mean_hivf_ms', 0.0)) for item in scalar
            ]),
            'mean_upper_ms': mean([
                float(item.get('mean_upper_ms', 0.0)) for item in scalar
            ]),
            'mean_lower_ms': mean([
                float(item.get('mean_lower_ms', 0.0)) for item in scalar
            ]),
            'mean_candidates': mean([
                float(item['mean_candidates']) for item in scalar
            ]),
            'mean_scan_records': mean([
                float(item['mean_scan_records']) for item in scalar
            ]),
            'mean_scan_bytes_per_query': mean([
                float(item['scan_bytes_per_query']) for item in scalar
            ]),
            'candidate_doc_id_sum': int(scalar[-1]['candidate_doc_id_sum']),
            'candidate_doc_id_xor': int(scalar[-1]['candidate_doc_id_xor']),
        },
    }
    simd_results = [
        result['simd']['result']
        for result in results
        if result.get('simd', {}).get('available') and
        'result' in result.get('simd', {})
    ]
    if simd_results:
        payload['simd'] = {
            'available': True,
            'name': results[0]['simd'].get('name', 'simd'),
            'mean_ms': mean([
                float(item['mean_ms']) for item in simd_results
            ]),
            'mean_hivf_ms': mean([
                float(item.get('mean_hivf_ms', 0.0))
                for item in simd_results
            ]),
            'mean_upper_ms': mean([
                float(item.get('mean_upper_ms', 0.0))
                for item in simd_results
            ]),
            'mean_lower_ms': mean([
                float(item.get('mean_lower_ms', 0.0))
                for item in simd_results
            ]),
            'mean_candidates': mean([
                float(item['mean_candidates']) for item in simd_results
            ]),
            'mean_scan_records': mean([
                float(item['mean_scan_records']) for item in simd_results
            ]),
            'mean_scan_bytes_per_query': mean([
                float(item['scan_bytes_per_query'])
                for item in simd_results
            ]),
            'candidate_doc_id_sum': int(
                simd_results[-1]['candidate_doc_id_sum'],
            ),
            'candidate_doc_id_xor': int(
                simd_results[-1]['candidate_doc_id_xor'],
            ),
        }
    else:
        payload['simd'] = {
            'available': False,
            'name': results[0].get('simd', {}).get('name', 'none'),
        }
    return payload


def run_config(
    config: hivf.HivfConfig,
    docs: list[oracle.Document],
    queries: list[oracle.QuerySpec],
    generation: oracle.QuantizedVectorGeneration,
    binary: Path,
    build_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    print(
        f'building native hIVF segment config={hivf.config_label(config)}',
        flush=True,
    )
    index = hivf.build_hivf_index(docs, config, args.iterations)
    pivot_vectors = (
        choose_pivot_vectors(index.vectors, args.hivf_pivot_count)
        if args.hivf_bound_mode == 'pivot_range' else None
    )
    pivot_range_bounds = (
        build_pivot_range_bounds(index, pivot_vectors)
        if pivot_vectors is not None else None
    )
    pivot_payload = (
        [
            [float(value) for value in pivot]
            for pivot in pivot_vectors
        ]
        if pivot_vectors is not None else None
    )
    segment_path = build_dir / f'generation-{hivf.config_label(config)}.bm25vseg'
    query_path = build_dir / 'query.f32'
    header = segment_format.write_generation_segment(
        generation,
        segment_path,
        hivf_index=index,
        leaf_contiguous=args.leaf_contiguous,
        hivf_quantized_boxes=args.hivf_bound_mode == 'quantized_box',
        hivf_pivot_vectors=pivot_payload,
        hivf_vector_cover_ball_count=(
            args.hivf_vector_cover_balls
            if args.hivf_bound_mode == 'vector_cover_balls' else 0
        ),
        hivf_vector_cover_ball_bits=args.hivf_vector_cover_bits,
        hivf_vector_subspace_cover_ball_count=(
            args.hivf_vector_subspace_cover_balls
            if args.hivf_bound_mode == 'vector_subspace_cover_balls' else 0
        ),
        hivf_vector_subspace_cover_count=(
            args.hivf_vector_subspace_cover_count
            if args.hivf_bound_mode == 'vector_subspace_cover_balls' else 0
        ),
        hivf_vector_subspace_cover_bits=args.hivf_vector_subspace_cover_bits,
    )
    quantized_box_bounds = (
        build_quantized_box_bounds(index, generation)
        if args.hivf_bound_mode == 'quantized_box' else None
    )
    vector_cover_ball_bounds = (
        build_vector_cover_ball_bounds(
            index,
            args.hivf_vector_cover_balls,
            args.hivf_vector_cover_bits,
        )
        if args.hivf_bound_mode == 'vector_cover_balls' else None
    )
    vector_subspace_cover_ball_bounds = (
        build_vector_subspace_cover_ball_bounds(
            index,
            args.hivf_vector_subspace_cover_balls,
            args.hivf_vector_subspace_cover_count,
            args.hivf_vector_subspace_cover_bits,
        )
        if args.hivf_bound_mode == 'vector_subspace_cover_balls' else None
    )
    query_payloads: list[dict[str, Any]] = []
    native_results: list[dict[str, Any]] = []
    candidate_deltas: list[float] = []
    opened_row_deltas: list[float] = []
    candidate_doc_sum_deltas: list[int] = []
    candidate_doc_xor_mismatches = 0

    for query_index, query in enumerate(queries):
        segment_format.write_query_vector(query, query_path)
        reference = python_hivf_upper_gate_reference(
            index,
            generation,
            query,
            quantized_box_bounds,
            pivot_vectors,
            pivot_range_bounds,
            vector_cover_ball_bounds,
            vector_subspace_cover_ball_bounds,
            args.hivf_cover_max_depth,
        )
        native = run_native_segment(binary, segment_path, query_path, args)
        native_results.append(native)
        scalar = native['scalar']
        candidate_delta = (
            float(scalar['mean_candidates']) -
            float(reference['candidate_count'])
        )
        opened_delta = (
            float(scalar['mean_scan_records']) -
            float(reference['opened_rows'])
        )
        doc_sum_delta = (
            int(scalar['candidate_doc_id_sum']) -
            int(reference['candidate_doc_id_sum'])
        )
        doc_xor_mismatch = (
            int(scalar['candidate_doc_id_xor']) !=
            int(reference['candidate_doc_id_xor'])
        )
        candidate_deltas.append(candidate_delta)
        opened_row_deltas.append(opened_delta)
        candidate_doc_sum_deltas.append(doc_sum_delta)
        if doc_xor_mismatch:
            candidate_doc_xor_mismatches += 1
        query_payloads.append({
            'query_index': query_index,
            'query_name': query.name,
            'python_reference': reference,
            'native': native,
            'candidate_count_delta': candidate_delta,
            'opened_row_count_delta': opened_delta,
            'candidate_doc_id_sum_delta': doc_sum_delta,
            'candidate_doc_id_xor_match': not doc_xor_mismatch,
        })

    return {
        'config': {
            'label': hivf.config_label(config),
            'branch_factor': config.branch_factor,
            'max_depth': config.max_depth,
            'leaf_size': config.leaf_size,
            'iterations': args.iterations,
            'hivf_bound_mode': args.hivf_bound_mode,
        },
        'metadata': {
            'hivf_build_ms': index.build_ms,
            'nodes_total': index.root.subtree_node_count,
            'leaves_total': index.root.leaf_count,
            'leaf_contiguous': args.leaf_contiguous,
            'quantized_boxes': args.hivf_bound_mode == 'quantized_box',
            'pivot_ranges': args.hivf_bound_mode == 'pivot_range',
            'vector_cover_balls': (
                args.hivf_bound_mode == 'vector_cover_balls'
            ),
            'vector_subspace_cover_balls': (
                args.hivf_bound_mode == 'vector_subspace_cover_balls'
            ),
            'vector_cover_ball_count': (
                args.hivf_vector_cover_balls
                if args.hivf_bound_mode == 'vector_cover_balls' else 0
            ),
            'vector_cover_ball_bits': (
                args.hivf_vector_cover_bits
                if args.hivf_bound_mode == 'vector_cover_balls' else 0
            ),
            'vector_subspace_cover_ball_count': (
                args.hivf_vector_subspace_cover_balls
                if args.hivf_bound_mode == 'vector_subspace_cover_balls' else 0
            ),
            'vector_subspace_cover_count': (
                args.hivf_vector_subspace_cover_count
                if args.hivf_bound_mode == 'vector_subspace_cover_balls' else 0
            ),
            'vector_subspace_cover_bits': (
                args.hivf_vector_subspace_cover_bits
                if args.hivf_bound_mode == 'vector_subspace_cover_balls' else 0
            ),
            'pivot_count': (
                int(pivot_vectors.shape[0])
                if pivot_vectors is not None else 0
            ),
            'cover_max_depth': args.hivf_cover_max_depth,
            'segment': header.to_dict(),
        },
        'native_aggregate': aggregate_native(native_results),
        'candidate_count_delta_max_abs': max(
            abs(delta) for delta in candidate_deltas
        ),
        'opened_row_count_delta_max_abs': max(
            abs(delta) for delta in opened_row_deltas
        ),
        'candidate_doc_id_sum_delta_max_abs': max(
            abs(delta) for delta in candidate_doc_sum_deltas
        ),
        'candidate_doc_id_xor_mismatches': candidate_doc_xor_mismatches,
        'queries': query_payloads,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    if shutil.which(args.cc) is None:
        raise SystemExit(f'missing C compiler: {args.cc}')

    docs, queries, dataset_name, vector_metric = load_vector_only_fixture(args)
    with tempfile.TemporaryDirectory(
        prefix='bm25v-hivf-native-segment-',
        dir=str(args.build_dir.parent),
    ) as temp_dir:
        build_dir = Path(temp_dir)
        binary = compile_benchmark(args, build_dir)
        generation = build_generation(docs, args.levels)
        started = time.perf_counter()
        configs = [
            run_config(
                config,
                docs,
                queries,
                generation,
                binary,
                build_dir,
                args,
            )
            for config in args.configs
        ]

    payload: dict[str, Any] = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'elapsed_ms': (time.perf_counter() - started) * 1000.0,
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'git_branch': git_text(['branch', '--show-current']),
        'dataset': {
            'name': dataset_name,
            'documents': len(docs),
            'queries': len(queries),
            'vector_dim': len(docs[0].vector),
            'vector_metric': vector_metric,
            'tiled_docs': bool(args.tile_docs),
        },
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
                'native_aggregate': item['native_aggregate'],
                'candidate_count_delta_max_abs': (
                    item['candidate_count_delta_max_abs']
                ),
                'opened_row_count_delta_max_abs': (
                    item['opened_row_count_delta_max_abs']
                ),
                'candidate_doc_id_sum_delta_max_abs': (
                    item['candidate_doc_id_sum_delta_max_abs']
                ),
                'candidate_doc_id_xor_mismatches': (
                    item['candidate_doc_id_xor_mismatches']
                ),
            }
            for item in configs
        ],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
