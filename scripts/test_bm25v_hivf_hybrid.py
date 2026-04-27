#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = REPO_ROOT / 'scripts' / 'benchmark_bm25v_hivf_hybrid.py'


def assert_true(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)


def run_benchmark(
    output: Path,
    bound_mode: str,
    layout_mode: str,
    scheduler_mode: str,
) -> dict[str, Any]:
    subprocess.run(
        [
            sys.executable,
            str(BENCHMARK),
            '--docs',
            '100',
            '--query-limit',
            '3',
            '--configs',
            '8x2x8',
            '--iterations',
            '1',
            '--hivf-bound-mode',
            bound_mode,
            '--hivf-pivot-count',
            '4',
            '--layout-mode',
            layout_mode,
            '--source-scheduler-mode',
            scheduler_mode,
            '--term-shards',
            '8',
            '--repeats',
            '1',
            '--output',
            str(output),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return json.loads(output.read_text(encoding='utf-8'))


def check_payload(
    payload: dict[str, Any],
    bound_mode: str,
    layout_mode: str,
    scheduler_mode: str,
) -> None:
    assert_true(len(payload['configs']) == 1, 'one config expected')
    config = payload['configs'][0]
    assert_true(
        config['config']['hivf_bound_mode'] == bound_mode,
        'bound mode should roundtrip',
    )
    assert_true(
        config['config']['layout_mode'] == layout_mode,
        'layout mode should roundtrip',
    )
    assert_true(
        config['config']['source_scheduler_mode'] == scheduler_mode,
        'source scheduler mode should roundtrip',
    )
    assert_true(
        config['quality']['oracle_miss_count'] == 0.0,
        'hybrid hIVF should match the fixed oracle',
    )
    assert_true(
        config['certification']['certification_failure_count'] == 0,
        'hybrid hIVF certification should be valid',
    )
    assert_true(
        config['executor']['mean_scored_documents'] < 100.0,
        'smoke fixture should prune some documents',
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        cases = (
            ('centroid_radius', 'vector_hivf', 'fused_upper'),
            ('pivot_range', 'vector_hivf', 'fused_upper'),
            ('centroid_radius', 'term_shard_hivf', 'lexical_first'),
            ('centroid_radius', 'static_field_term_hivf', 'fused_upper'),
            ('centroid_radius', 'field_term_family_hivf', 'fused_upper'),
            (
                'centroid_radius',
                'adaptive_field_term_family_hivf',
                'fused_upper',
            ),
            (
                'centroid_radius',
                'workload_adaptive_field_term_family_hivf',
                'fused_upper',
            ),
            (
                'centroid_radius',
                'value_adaptive_field_term_family_hivf',
                'fused_upper',
            ),
            (
                'centroid_radius',
                'adaptive_field_term_family_hivf',
                'query_match_first',
            ),
            (
                'centroid_radius',
                'overlap_field_term_family_hivf',
                'fused_upper',
            ),
            ('pivot_range', 'term_shard_hivf', 'vector_first'),
            ('centroid_radius', 'query_field_term_hivf', 'lexical_first'),
        )
        for bound_mode, layout_mode, scheduler_mode in cases:
            payload = run_benchmark(
                temp_path / (
                    f'hivf-hybrid-{bound_mode}-{layout_mode}-'
                    f'{scheduler_mode}.json'
                ),
                bound_mode,
                layout_mode,
                scheduler_mode,
            )
            check_payload(payload, bound_mode, layout_mode, scheduler_mode)
    print('bm25v hIVF hybrid tests passed')


if __name__ == '__main__':
    main()
