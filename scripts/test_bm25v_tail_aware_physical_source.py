#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYZER = REPO_ROOT / 'scripts' / (
    'analyze_bm25v_tail_aware_physical_source.py'
)


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def query_payload(
    query_index: int,
    tail_rows: int,
    unique_rows: int,
    range_reads: int,
    range_read_rows: int,
) -> dict[str, object]:
    return {
        'query_index': query_index,
        'exact_match': True,
        'full_oracle_exact_match': True,
        'mean_ms': 2.0 + query_index,
        'source_summary': {
            'stop_reason': 'source_aware_vector_bm25_bound_verified',
            'pressure_class': 'ordinary',
            'exact_score_evaluations': 36,
            'bm25_bound_tail_rows': tail_rows,
            'bm25_bound_vector_upper_prefetch_unique_rows': unique_rows,
            'bm25_bound_vector_upper_prefetch_range_reads': range_reads,
            'bm25_bound_vector_upper_prefetch_range_read_rows': (
                range_read_rows
            ),
            'bm25_bound_vector_upper_prefetch_range_overread_rows': (
                range_read_rows - unique_rows
            ),
            'bm25_bound_vector_upper_prefetch_field_term_distinct_labels': 4,
            'bm25_bound_vector_upper_prefetch_field_term_label_hits': 16,
            'bm25_bound_vector_upper_prefetch_field_term_proto_read_estimate': (
                8
            ),
            'bm25_bound_vector_upper_prefetch_field_term_proto_read_gain': 2.0,
            'bm25_bound_vector_upper_prefetch_field_term_stream_decoded_refs': (
                100
            ),
            'bm25_bound_vector_upper_prefetch_field_term_stream_decoded_bytes': (
                500
            ),
        },
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as temp_name:
        root = Path(temp_name)
        sweep = root / 'case-source-aware.json'
        pressure = root / 'pressure-summary.json'
        output = root / 'summary.json'
        report = root / 'summary.md'

        write_json(sweep, {
            'queries': [
                query_payload(1, 20, 20, 20, 24),
                query_payload(2, 40, 40, 36, 48),
            ],
            'summary': {
                'all_exact': True,
                'all_full_oracle_exact': True,
            },
        })
        write_json(pressure, {
            'cases': [{
                'case': 'synthetic',
                'repeat_rows': [{
                    'output': str(sweep),
                }],
            }],
        })

        completed = subprocess.run(
            [
                'python3',
                str(ANALYZER),
                '--source-output',
                str(pressure),
                '--block-sizes',
                '8,16,32',
                '--proof-payload-bytes',
                '16',
                '--current-row-payload-bytes',
                '1028',
                '--output',
                str(output),
                '--report',
                str(report),
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=True,
        )

        payload = json.loads(output.read_text(encoding='utf-8'))
        assert_true(payload['decision']['decision'] != 'reject', 'decision')
        assert_true(len(payload['queries']) == 2, 'query count')
        assert_true(len(payload['query_summaries']) == 2, 'summary count')
        first = payload['queries'][0]
        assert_true(first['case'] == 'synthetic', 'case name')
        assert_true(first['best_block']['block_rows'] == 32, 'best block')
        assert_true(
            abs(float(first['best_block']['read_gain']) - 20.0) < 1e-6,
            'read gain',
        )
        assert_true(report.exists(), 'report written')
        assert_true(
            'BM25v Tail-Aware Physical Source Estimate' in completed.stdout,
            'report stdout',
        )

    print('bm25v tail-aware physical-source analyzer tests passed')


if __name__ == '__main__':
    main()
