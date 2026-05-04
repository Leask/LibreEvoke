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
FIXTURE_DIR = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/'
    'bm25v_standard_5k/beir-scifact-bge-m3'
)


def assert_true(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)


def run_benchmark(output: Path) -> dict[str, Any]:
    database = f'psql_bm25s_bm25v_field_term_{uuid.uuid4().hex[:8]}'
    subprocess.run(
        [
            sys.executable,
            str(BENCHMARK),
            '--database',
            database,
            '--dataset-mode',
            'fixture-jsonl',
            '--fixture-docs',
            str(FIXTURE_DIR / 'docs.jsonl'),
            '--fixture-queries',
            str(FIXTURE_DIR / 'queries.jsonl'),
            '--docs',
            '500',
            '--query-limit',
            '1',
            '--query-index',
            '0',
            '--segment-block-size',
            '128',
            '--shard-forest-metadata',
            '--shard-forest-source',
            'field-term-family-hivf',
            '--field-term-layout-mode',
            'adaptive',
            '--shard-hivf-config',
            '4x2x16',
            '--term-shards',
            '64',
            '--index-source-union-diagnostic',
            '--index-source-union-scheduler',
            'source_aware_verify',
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
    if not (FIXTURE_DIR / 'docs.jsonl').exists():
        print('BM25v field/term PostgreSQL smoke skipped: fixture missing')
        return

    with tempfile.TemporaryDirectory() as temp_dir:
        payload = run_benchmark(Path(temp_dir) / 'field-term.json')

    quality = payload['selector_quality']
    shard_layout = quality['shard_layout']
    source_union = payload['sql'].get('index_source_union_diagnostic') or {}
    source_summary = source_union.get('source_summary') or {}
    stream_query_labels = source_summary.get(
        'bm25_bound_vector_upper_prefetch_field_term_'
        'stream_query_labels',
        0,
    )
    stream_section_labels = source_summary.get(
        'bm25_bound_vector_upper_prefetch_field_term_'
        'stream_section_labels',
        0,
    )
    stream_matched_labels = source_summary.get(
        'bm25_bound_vector_upper_prefetch_field_term_'
        'stream_matched_labels',
        0,
    )
    stream_block_refs = source_summary.get(
        'bm25_bound_vector_upper_prefetch_field_term_'
        'stream_block_refs',
        0,
    )
    stream_decoded_refs = source_summary.get(
        'bm25_bound_vector_upper_prefetch_field_term_'
        'stream_decoded_refs',
        0,
    )
    stream_decoded_bytes = source_summary.get(
        'bm25_bound_vector_upper_prefetch_field_term_'
        'stream_decoded_bytes',
        0,
    )

    assert_true(payload['success'], 'field/term layout must preserve parity')
    assert_true(
        quality['file_doc_ids_match_index'],
        'file and index-relation doc ids should match',
    )
    assert_true(
        quality['bytea_doc_ids_match_index'],
        'bytea and index-relation doc ids should match',
    )
    assert_true(
        shard_layout['shards_total'] > 1,
        'field/term layout should produce multiple shards',
    )
    assert_true(
        shard_layout['shards_skipped'] > 0,
        'field/term selector should skip at least one shard',
    )
    assert_true(
        quality['compressed_bytes_index_relation'] <
        quality['compressed_bytes_file'],
        'field/term selector should reduce compressed bytes',
    )
    assert_true(
        stream_query_labels == len(payload['dataset']['query_labels']),
        'BM25VC1 C decoder should report the query label count',
    )
    assert_true(
        stream_section_labels >= stream_matched_labels,
        'BM25VC1 section label count should cover matched labels',
    )
    assert_true(
        stream_matched_labels > 0,
        'BM25VC1 C decoder should match query-active labels',
    )
    assert_true(
        stream_block_refs > 0,
        'BM25VC1 C decoder should see matched block refs',
    )
    assert_true(
        stream_decoded_refs == stream_block_refs,
        'BM25VC1 C decoder should decode every matched block ref',
    )
    assert_true(
        stream_decoded_bytes > 0,
        'BM25VC1 C decoder should read matched stream bytes',
    )
    print('BM25v PostgreSQL field/term selector smoke passed')


if __name__ == '__main__':
    main()
