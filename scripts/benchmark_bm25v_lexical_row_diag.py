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
from test_bm25v_lexical_row_diag import compile_diag
from test_bm25v_lexical_row_diag import expected_hits
from test_bm25v_source_union_segment import write_segment_with_source_metadata


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-lexical-row-c-diag-current.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark C BM25VR2 lexical-row diagnostic parity.',
    )
    parser.add_argument('--docs', type=int, default=1024)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--subvector-count', type=int, default=1)
    parser.add_argument('--centroids', type=int, default=64)
    parser.add_argument('--iterations', type=int, default=2)
    parser.add_argument('--block-rows', type=int, default=8)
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


def c_diag_case(
    binary: Path,
    segment_path: Path,
    header: Any,
    index: pq.PqIndex,
    query: oracle.QuerySpec,
    block_rows: int,
) -> dict[str, Any]:
    expected = expected_hits(index, segment_path, header, query, query.k)
    started = time.perf_counter()
    completed = subprocess.run(
        [
            str(binary),
            str(segment_path),
            ','.join(query.query_tokens),
            'title,body',
            f'{query.title_weight},{query.body_weight}',
            str(query.k),
            str(block_rows),
        ],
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
            float(row['score']),
        )
        for row in payload['hits']
    ]
    expected_ids = [(row, doc_id) for row, doc_id, _ in expected]
    actual_ids = [(row, doc_id) for row, doc_id, _ in actual]
    max_score_abs_error = max(
        (
            abs(actual_hit[2] - expected_hit[2])
            for actual_hit, expected_hit in zip(actual, expected, strict=True)
        ),
        default=0.0,
    )
    block_upper = payload.get('block_upper') or {}
    return {
        'query': query.name,
        'c_process_ms': c_ms,
        'matches_python_topk': actual_ids == expected_ids,
        'max_score_abs_error': max_score_abs_error,
        'block_upper': block_upper,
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
        binary = root / 'bm25v_lexical_row_diag'
        segment_path = root / 'source-union.bm25vseg'
        compile_diag(binary)
        header = write_segment_with_source_metadata(index, stats, segment_path)
        cases = [
            c_diag_case(
                binary,
                segment_path,
                header,
                index,
                query,
                args.block_rows,
            )
            for query in queries
        ]

    latencies = [float(case['c_process_ms']) for case in cases]
    block_cases = [
        case['block_upper']
        for case in cases
        if isinstance(case.get('block_upper'), dict) and
        case['block_upper'].get('enabled') is True
    ]
    skippable_blocks = [
        float(case.get('skippable_blocks') or 0.0)
        for case in block_cases
    ]
    skippable_rows = [
        float(case.get('skippable_rows') or 0.0)
        for case in block_cases
    ]
    block_refs = [
        float(case.get('block_refs') or 0.0)
        for case in block_cases
    ]
    matched_postings = [
        float(case.get('matched_postings') or 0.0)
        for case in block_cases
    ]
    block_sources: dict[str, int] = {}
    for case in block_cases:
        source = str(case.get('source') or 'unknown')
        block_sources[source] = block_sources.get(source, 0) + 1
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
            'block_rows': args.block_rows,
        },
        'quality': {
            'query_count': len(cases),
            'mismatch_count': sum(
                0 if case['matches_python_topk'] else 1
                for case in cases
            ),
            'max_score_abs_error': max(
                float(case['max_score_abs_error'])
                for case in cases
            ),
            'block_bound_violation_count': sum(
                int((case.get('block_upper') or {}).get('bound_violations') or 0)
                for case in cases
            ),
        },
        'timing': {
            'mean_c_process_ms': statistics.fmean(latencies),
        },
        'block_upper': {
            'enabled_cases': len(block_cases),
            'source_counts': block_sources,
            'mean_block_refs': (
                statistics.fmean(block_refs) if block_refs else 0.0
            ),
            'mean_matched_postings': (
                statistics.fmean(matched_postings) if matched_postings else 0.0
            ),
            'mean_skippable_blocks': (
                statistics.fmean(skippable_blocks)
                if skippable_blocks else 0.0
            ),
            'mean_skippable_rows': (
                statistics.fmean(skippable_rows) if skippable_rows else 0.0
            ),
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
