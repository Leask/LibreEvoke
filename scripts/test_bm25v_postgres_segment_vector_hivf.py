#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = REPO_ROOT / 'scripts' / 'benchmark_bm25v_postgres_segment.py'


def assert_true(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)


def run_benchmark(output: Path) -> dict[str, Any]:
    database = f'psql_bm25s_bm25v_vector_hivf_{uuid.uuid4().hex[:8]}'
    subprocess.run(
        [
            sys.executable,
            str(BENCHMARK),
            '--database',
            database,
            '--dataset-mode',
            'clustered-synthetic',
            '--docs',
            '512',
            '--dimensions',
            '16',
            '--segment-block-size',
            '256',
            '--shard-forest-metadata',
            '--shard-forest-source',
            'vector-hivf',
            '--shard-selector-config',
            '2x1x1',
            '--shard-hivf-config',
            '2x1x512',
            '--k',
            '10',
            '--warmup',
            '1',
            '--repeats',
            '1',
            '--output',
            str(output),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return json.loads(output.read_text(encoding='utf-8'))


def main() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        payload = run_benchmark(Path(temp_dir) / 'vector-hivf.json')

    quality = payload['selector_quality']
    shard_layout = quality['shard_layout']
    block_pruning = quality['block_pruning']

    assert_true(payload['success'], 'benchmark should preserve result parity')
    assert_true(
        quality['file_doc_ids_match_index'],
        'file and index-relation doc ids should match',
    )
    assert_true(
        quality['bytea_doc_ids_match_index'],
        'bytea and index-relation doc ids should match',
    )
    assert_true(
        quality['compressed_bytes_index_relation'] <
        quality['compressed_bytes_file'],
        'index-relation selector should read fewer compressed bytes',
    )
    assert_true(
        shard_layout['shards_skipped'] > 0,
        'vector hIVF selector should skip at least one shard',
    )
    assert_true(
        block_pruning['blocks_skipped'] > 0,
        'controlled clustered fixture should skip at least one block',
    )
    print('BM25v PostgreSQL vector-hIVF selector smoke passed')


if __name__ == '__main__':
    main()
