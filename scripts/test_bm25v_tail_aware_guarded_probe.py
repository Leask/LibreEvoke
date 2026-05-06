#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / 'scripts' / 'analyze_bm25v_tail_aware_guarded_probe.py'


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        read_work = root / 'read-work.json'
        output = root / 'probe.json'
        report = root / 'probe.md'
        write_json(read_work, {
            'queries': [
                {
                    'case': 'pass',
                    'query_index': 1,
                    'exact_match': True,
                    'full_oracle_exact_match': True,
                    'tail_aware_proof_available': True,
                    'projection_tail_missing': 0,
                    'tail_rows_reconstructed': 10,
                    'projection_requested_rows': 10,
                    'projection_proof_row_count': 10,
                    'projection_payload_bytes': 160,
                    'current_range_read_rows': 20,
                    'row_read_gain': 2.0,
                    'payload_byte_gain_estimate': 128.5,
                },
                {
                    'case': 'fallback',
                    'query_index': 2,
                    'exact_match': True,
                    'full_oracle_exact_match': True,
                    'tail_aware_proof_available': True,
                    'projection_tail_missing': 1,
                    'tail_rows_reconstructed': 10,
                    'projection_requested_rows': 9,
                    'projection_proof_row_count': 9,
                    'projection_payload_bytes': 144,
                    'current_range_read_rows': 20,
                    'row_read_gain': 2.0,
                    'payload_byte_gain_estimate': 142.7,
                },
            ],
        })
        subprocess.run(
            [
                'python3',
                str(SCRIPT),
                '--read-work',
                str(read_work),
                '--output',
                str(output),
                '--report',
                str(report),
            ],
            cwd=REPO_ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
        payload = json.loads(output.read_text(encoding='utf-8'))

    summary = payload['summary']
    rows = payload['queries']
    assert_true(summary['used_count'] == 1, 'used count')
    assert_true(summary['fallback_count'] == 1, 'fallback count')
    assert_true(
        summary['decision'] == 'projection_guard_mixed_with_fallback',
        'mixed decision',
    )
    assert_true(
        rows[0]['decision'] == 'tail_aware_projection_guard_pass',
        'used decision',
    )
    assert_true(
        rows[1]['decision'] == 'fallback_missing_tail_rows',
        'fallback decision',
    )
    assert_true(
        summary['total_estimated_range_read_rows'] == 30.0,
        'estimated row sum',
    )
    print('bm25v tail-aware guarded probe tests passed')


if __name__ == '__main__':
    main()
