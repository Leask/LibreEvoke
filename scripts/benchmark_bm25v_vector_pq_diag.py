#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import tempfile
import time
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_pq_gate as pq
from test_bm25v_source_union_segment import write_segment_with_source_metadata
from test_bm25v_vector_pq_diag import compile_diag
from test_bm25v_vector_pq_diag import expected_hits


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-vector-pq-c-diag-current.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark C BM25VP1 PQ ADC diagnostic parity.',
    )
    parser.add_argument('--docs', type=int, default=1024)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--subvector-count', type=int, default=1)
    parser.add_argument('--centroids', type=int, default=64)
    parser.add_argument('--iterations', type=int, default=2)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def run_git(args: list[str]) -> str:
    completed = subprocess.run(
        ['git', *args],
        text=True,
        capture_output=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ''


def python_adc_ms(index: pq.PqIndex, query: oracle.QuerySpec) -> float:
    started = time.perf_counter()
    distances = pq.pq_adc_distances(index, query.query_vector)
    sorted(
        range(distances.shape[0]),
        key=lambda row: (float(distances[row]), index.docs[row].doc_id),
    )[:query.k]
    return (time.perf_counter() - started) * 1000.0


def c_diag_case(
    binary: Path,
    segment_path: Path,
    index: pq.PqIndex,
    query: oracle.QuerySpec,
) -> dict[str, Any]:
    query_csv = ','.join(str(value) for value in query.query_vector)
    expected = expected_hits(index, query, query.k)
    started = time.perf_counter()
    completed = subprocess.run(
        [str(binary), str(segment_path), query_csv, str(query.k)],
        text=True,
        capture_output=True,
        check=True,
    )
    c_ms = (time.perf_counter() - started) * 1000.0
    payload = json.loads(completed.stdout)
    actual = [
        (
            int(row['row']),
            int(row['doc_id']),
            float(row['distance']),
        )
        for row in payload['hits']
    ]
    expected_ids = [(row, doc_id) for row, doc_id, _ in expected]
    actual_ids = [(row, doc_id) for row, doc_id, _ in actual]
    max_distance_abs_error = max(
        (
            abs(actual_hit[2] - expected_hit[2])
            for actual_hit, expected_hit in zip(actual, expected, strict=True)
        ),
        default=0.0,
    )
    return {
        'query': query.name,
        'c_process_ms': c_ms,
        'python_adc_ms': python_adc_ms(index, query),
        'matches_python_topk': actual_ids == expected_ids,
        'max_distance_abs_error': max_distance_abs_error,
        'actual_doc_ids': [doc_id for _, doc_id in actual_ids],
        'expected_doc_ids': [doc_id for _, doc_id in expected_ids],
    }


def main() -> None:
    args = parse_args()
    docs = oracle.make_fixture(args.docs, oracle.DEFAULT_SEED)
    queries = oracle.make_queries(k=args.k)
    index = pq.build_pq_index(
        docs,
        subvector_count=args.subvector_count,
        centroid_count=args.centroids,
        iterations=args.iterations,
        seed=oracle.DEFAULT_SEED,
    )
    stats = oracle.build_bm25_stats(index.docs)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        binary = root / 'bm25v_vector_pq_diag'
        segment_path = root / 'source-union.bm25vseg'
        compile_diag(binary)
        write_segment_with_source_metadata(index, stats, segment_path)
        cases = [
            c_diag_case(binary, segment_path, index, query)
            for query in queries
        ]

    c_latencies = [float(case['c_process_ms']) for case in cases]
    python_latencies = [float(case['python_adc_ms']) for case in cases]
    payload = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'git': {
            'commit': run_git(['rev-parse', 'HEAD']),
            'branch': run_git(['branch', '--show-current']),
        },
        'config': {
            'docs': args.docs,
            'k': args.k,
            'subvector_count': args.subvector_count,
            'centroids': args.centroids,
            'iterations': args.iterations,
        },
        'quality': {
            'query_count': len(cases),
            'mismatch_count': sum(
                0 if case['matches_python_topk'] else 1
                for case in cases
            ),
            'max_distance_abs_error': max(
                float(case['max_distance_abs_error'])
                for case in cases
            ),
        },
        'timing': {
            'mean_c_process_ms': statistics.fmean(c_latencies),
            'mean_python_adc_ms': statistics.fmean(python_latencies),
        },
        'cases': cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload['quality'], sort_keys=True))


if __name__ == '__main__':
    main()
