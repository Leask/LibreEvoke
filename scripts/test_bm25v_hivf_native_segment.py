#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = REPO_ROOT / 'scripts' / 'benchmark_bm25v_hivf_native_segment.py'


def assert_true(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)


def run_benchmark(output: Path) -> dict[str, Any]:
    subprocess.run(
        [
            sys.executable,
            str(BENCHMARK),
            '--docs',
            '1000',
            '--query-limit',
            '3',
            '--configs',
            '8x2x16',
            '--leaf-contiguous',
            '--hivf-bound-mode',
            'quantized_box',
            '--warmup',
            '1',
            '--repeats',
            '3',
            '--output',
            str(output),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return json.loads(output.read_text(encoding='utf-8'))


def main() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        payload = run_benchmark(Path(temp_dir) / 'native-smoke.json')

    assert_true(len(payload['configs']) == 1, 'single hIVF config expected')
    config = payload['configs'][0]
    assert_true(
        config['metadata']['leaf_contiguous'] is True,
        'leaf-contiguous segment expected',
    )
    assert_true(
        config['candidate_count_delta_max_abs'] == 0.0,
        'native candidate count must match Python reference',
    )
    assert_true(
        config['opened_row_count_delta_max_abs'] == 0.0,
        'native opened row count must match Python reference',
    )
    assert_true(
        config['candidate_doc_id_sum_delta_max_abs'] == 0,
        'native candidate doc-id sum must match Python reference',
    )
    assert_true(
        config['candidate_doc_id_xor_mismatches'] == 0,
        'native candidate doc-id xor must match Python reference',
    )
    query = config['queries'][0]
    assert_true(
        query['native']['hivf_leaf_contiguous'] is True,
        'C executor must report leaf-contiguous hIVF metadata',
    )
    assert_true(
        query['native']['hivf_quantized_boxes'] is True,
        'C executor must report quantized-box hIVF metadata',
    )
    assert_true(
        query['native']['scalar']['mean_upper_ms'] == 0.0,
        'hIVF native path should not run a second upper pass',
    )
    assert_true(
        config['native_aggregate']['scalar']['mean_lower_ms'] > 0.0,
        'candidate compare pass should be timed',
    )
    print('bm25v hIVF native segment tests passed')


if __name__ == '__main__':
    main()
