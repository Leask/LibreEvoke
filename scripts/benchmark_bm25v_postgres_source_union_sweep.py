#!/usr/bin/env python3
"""Run a multi-query BM25v PostgreSQL source-union benchmark sweep."""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import test_bm25v_postgres_diagnostic as pgdiag


DEFAULT_ADMIN_DSN = os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres')
DEFAULT_DATABASE = 'psql_bm25s_bm25v_segment_bench'


def parse_query_indices(spec: str) -> list[int]:
    indices: list[int] = []
    seen: set[int] = set()
    for raw_part in spec.split(','):
        part = raw_part.strip()
        if not part:
            continue
        if '-' in part:
            raw_start, raw_end = part.split('-', 1)
            start = int(raw_start)
            end = int(raw_end)
            if end < start:
                raise ValueError(f'invalid query-index range: {part}')
            values = range(start, end + 1)
        else:
            values = (int(part),)
        for value in values:
            if value < 0:
                raise ValueError('query indices must be non-negative')
            if value not in seen:
                seen.add(value)
                indices.append(value)
    if not indices:
        raise ValueError('at least one query index is required')
    return indices


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


def metric_mean(results: list[dict[str, Any]], path: tuple[str, ...]) -> float | None:
    values: list[float] = []
    for result in results:
        current: Any = result
        for key in path:
            if not isinstance(current, dict) or key not in current:
                current = None
                break
            current = current[key]
        if isinstance(current, int | float):
            values.append(float(current))
    return mean(values)


def source_policy_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    policy_names: set[str] = set()
    for result in results:
        policies = (
            (result.get('source_coverage') or {})
            .get('policy_source_covers') or {}
        )
        if isinstance(policies, dict):
            policy_names.update(policies.keys())

    summary = {}
    for name in sorted(policy_names):
        uncovered_counts: list[float] = []
        prefix_sums: list[float] = []
        exact_count = 0
        observed_count = 0
        for result in results:
            policy = (
                (result.get('source_coverage') or {})
                .get('policy_source_covers') or {}
            ).get(name)
            if not isinstance(policy, dict):
                continue
            uncovered = policy.get('uncovered_expected_count')
            prefix_sum = policy.get('prefix_sum')
            if isinstance(uncovered, int | float):
                uncovered_counts.append(float(uncovered))
                observed_count += 1
                if uncovered == 0:
                    exact_count += 1
            if isinstance(prefix_sum, int | float):
                prefix_sums.append(float(prefix_sum))
        summary[name] = {
            'exact_cover_count': exact_count,
            'observed_count': observed_count,
            'mean_uncovered_expected_docs': mean(uncovered_counts),
            'mean_prefix_sum': mean(prefix_sums),
        }
    return summary


def stop_reason_summary(results: list[dict[str, Any]]) -> dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    for result in results:
        stop_reason = (
            (result.get('source_summary') or {})
            .get('stop_reason')
        )
        if isinstance(stop_reason, str):
            counts[stop_reason] += 1
    return dict(sorted(counts.items()))


def pressure_class_summary(results: list[dict[str, Any]]) -> dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    for result in results:
        pressure_class = (
            (result.get('source_summary') or {})
            .get('pressure_class')
        )
        if isinstance(pressure_class, str):
            counts[pressure_class] += 1
    return dict(sorted(counts.items()))


def load_source_union(result_path: Path) -> dict[str, Any]:
    with result_path.open('r', encoding='utf-8') as file:
        payload = json.load(file)
    source_union = (
        payload.get('sql', {})
        .get('index_source_union_diagnostic')
    )
    if not isinstance(source_union, dict):
        raise ValueError(f'{result_path} has no source-union diagnostic')
    source_summary = source_union.get('source_summary') or {}
    score_evaluations = source_summary.get('exact_score_evaluations')
    exact_rerank_count = source_summary.get('exact_rerank_count')
    probe_score_overhead = None
    if isinstance(score_evaluations, int | float) and isinstance(
        exact_rerank_count,
        int | float,
    ):
        probe_score_overhead = max(
            float(score_evaluations) - float(exact_rerank_count),
            0.0,
        )
    return {
        'path': str(result_path),
        'success': bool(payload.get('success')),
        'query_index': payload.get('parameters', {}).get('query_index'),
        'query_name': payload.get('dataset', {}).get('query_name'),
        'candidate_count': source_union.get('candidate_count'),
        'rows': source_union.get('rows'),
        'doc_ids': source_union.get('doc_ids'),
        'expected_doc_ids': source_union.get('expected_doc_ids'),
        'full_oracle_doc_ids': source_union.get('full_oracle_doc_ids'),
        'generation_owned_reference_doc_ids': (
            source_union.get('generation_owned_reference_doc_ids')
        ),
        'exact_match': source_union.get('exact_match'),
        'full_oracle_exact_match': (
            source_union.get('full_oracle_exact_match')
        ),
        'generation_owned_exact_match': (
            source_union.get('generation_owned_exact_match')
        ),
        'mean_ms': source_union.get('mean_ms'),
        'probe_score_overhead': probe_score_overhead,
        'source_summary': source_summary,
        'source_coverage': source_union.get('source_coverage'),
        'field_term_block_metadata': (
            source_union.get('field_term_block_metadata') or {}
        ),
        'field_term_block_query_metadata': (
            source_union.get('field_term_block_query_metadata') or {}
        ),
        'field_term_block_stream_metadata': (
            source_union.get('field_term_block_stream_metadata') or {}
        ),
        'tail_compact_metadata': (
            source_union.get('tail_compact_metadata') or {}
        ),
        'tail_aware_proof_metadata': (
            source_union.get('tail_aware_proof_metadata') or {}
        ),
        'tail_vector_upper_metadata': (
            source_union.get('tail_vector_upper_metadata') or {}
        ),
        'tail_vector_upper_gather_metadata': (
            source_union.get('tail_vector_upper_gather_metadata') or {}
        ),
        'tail_vector_upper_active_gather_metadata': (
            source_union.get('tail_vector_upper_active_gather_metadata') or {}
        ),
        'tail_vector_upper_compact_proof_metadata': (
            source_union.get('tail_vector_upper_compact_proof_metadata') or {}
        ),
        'field_term_block_stream_query_metadata': (
            source_union.get('field_term_block_stream_query_metadata') or {}
        ),
        'timing_stats': source_union.get('timing_stats') or {},
    }


def system_load1() -> float | None:
    try:
        return float(os.getloadavg()[0])
    except (AttributeError, OSError):
        return None


def linux_memory_free_percent() -> float | None:
    meminfo_path = Path('/proc/meminfo')
    if not meminfo_path.exists():
        return None
    values: dict[str, float] = {}
    for line in meminfo_path.read_text(encoding='utf-8').splitlines():
        if ':' not in line:
            continue
        key, raw_value = line.split(':', 1)
        parts = raw_value.strip().split()
        if not parts:
            continue
        try:
            values[key] = float(parts[0])
        except ValueError:
            continue
    total = values.get('MemTotal')
    available = values.get('MemAvailable')
    if not total or available is None:
        return None
    return available * 100.0 / total


def macos_memory_free_percent() -> float | None:
    try:
        completed = subprocess.run(
            ['memory_pressure'],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    marker = 'System-wide memory free percentage:'
    for line in completed.stdout.splitlines():
        if marker not in line:
            continue
        raw_value = line.split(marker, 1)[1].strip().rstrip('%')
        try:
            return float(raw_value)
        except ValueError:
            return None
    return None


def system_memory_free_percent() -> float | None:
    return linux_memory_free_percent() or macos_memory_free_percent()


def resource_gate_satisfied(args: argparse.Namespace) -> tuple[bool, str]:
    parts: list[str] = []
    ok = True
    if args.max_load1 > 0.0:
        load1 = system_load1()
        if load1 is None:
            parts.append('load1=unknown')
        else:
            parts.append(f'load1={load1:.2f}/{args.max_load1:.2f}')
            if load1 > args.max_load1:
                ok = False
    if args.min_memory_free_percent > 0.0:
        free_percent = system_memory_free_percent()
        if free_percent is None:
            parts.append('memory_free=unknown')
        else:
            parts.append(
                'memory_free='
                f'{free_percent:.1f}%/{args.min_memory_free_percent:.1f}%'
            )
            if free_percent < args.min_memory_free_percent:
                ok = False
    return ok, ', '.join(parts)


def wait_for_resource_gate(args: argparse.Namespace, query_index: int) -> None:
    if args.max_load1 <= 0.0 and args.min_memory_free_percent <= 0.0:
        return

    deadline = (
        time.monotonic() + args.resource_check_timeout_seconds
        if args.resource_check_timeout_seconds > 0.0 else None
    )
    while True:
        ok, status = resource_gate_satisfied(args)
        if ok:
            if status:
                print(
                    f'query-index {query_index}: resource gate ok ({status})',
                    file=sys.stderr,
                    flush=True,
                )
            return
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError(
                f'query-index {query_index}: resource gate timed out '
                f'({status})'
            )
        print(
            f'query-index {query_index}: waiting for resource gate ({status})',
            file=sys.stderr,
            flush=True,
        )
        time.sleep(args.resource_check_sleep_seconds)


def run_query(
    benchmark_script: Path,
    output_dir: Path,
    query_index: int,
    passthrough_args: list[str],
    keep_segment_outputs: bool,
    reuse_database: bool,
) -> dict[str, Any]:
    output_path = output_dir / f'source-union-query-{query_index}.json'
    command = [
        sys.executable,
        str(benchmark_script),
        *passthrough_args,
        '--query-index',
        str(query_index),
        '--index-source-union-diagnostic',
        '--output',
        str(output_path),
    ]
    if keep_segment_outputs:
        command.extend([
            '--keep-segment-dir',
            str(output_dir / f'segment-query-{query_index}'),
        ])
    if reuse_database:
        command.extend(['--reuse-database', '--keep-database'])
    completed = subprocess.run(
        command,
        cwd=benchmark_script.parent.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout)
        sys.stderr.write(completed.stderr)
        raise RuntimeError(
            f'query-index {query_index} failed with '
            f'exit code {completed.returncode}'
        )
    return load_source_union(output_path)


def passthrough_value(
    passthrough_args: list[str],
    name: str,
    default: str,
) -> str:
    prefix = f'{name}='
    for index, item in enumerate(passthrough_args):
        if item == name and index + 1 < len(passthrough_args):
            return passthrough_args[index + 1]
        if item.startswith(prefix):
            return item[len(prefix):]
    return default


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    exact_items = [
        item for item in results
        if item.get('exact_match') is not None
    ]
    full_oracle_items = [
        item for item in results
        if item.get('full_oracle_exact_match') is not None
    ]
    exact_count = sum(1 for item in exact_items if item.get('exact_match'))
    full_oracle_exact_count = sum(
        1 for item in full_oracle_items
        if item.get('full_oracle_exact_match')
    )
    inexact_query_indices = [
        item.get('query_index') for item in results
        if item.get('exact_match') is False
    ]
    full_oracle_inexact_query_indices = [
        item.get('query_index') for item in results
        if item.get('full_oracle_exact_match') is False
    ]
    generation_owned_items = [
        item for item in results
        if item.get('generation_owned_exact_match') is not None
    ]
    generation_owned_exact_count = sum(
        1 for item in generation_owned_items
        if item.get('generation_owned_exact_match')
    )
    success_count = sum(1 for item in results if item.get('success'))
    return {
        'query_count': len(results),
        'success_count': success_count,
        'exact_match_count': exact_count,
        'full_oracle_exact_match_count': full_oracle_exact_count,
        'exact_match_evaluated_count': len(exact_items),
        'full_oracle_exact_match_evaluated_count': len(full_oracle_items),
        'generation_owned_exact_match_count': generation_owned_exact_count,
        'inexact_query_indices': inexact_query_indices,
        'full_oracle_inexact_query_indices': (
            full_oracle_inexact_query_indices
        ),
        'all_success': success_count == len(results),
        'all_exact': (
            exact_count == len(exact_items)
            if exact_items else None
        ),
        'all_full_oracle_exact': (
            full_oracle_exact_count == len(full_oracle_items)
            if full_oracle_items else None
        ),
        'all_generation_owned_exact': (
            generation_owned_exact_count == len(generation_owned_items)
            if generation_owned_items else None
        ),
        'mean_ms': metric_mean(results, ('mean_ms',)),
        'mean_vector_source_ms': metric_mean(
            results,
            ('source_summary', 'phase_timing_ms', 'vector_source'),
        ),
        'mean_bm25_source_ms': metric_mean(
            results,
            ('source_summary', 'phase_timing_ms', 'bm25_source'),
        ),
        'mean_score_source_setup_ms': metric_mean(
            results,
            ('source_summary', 'phase_timing_ms', 'score_source_setup'),
        ),
        'mean_adaptive_ms': metric_mean(
            results,
            ('source_summary', 'phase_timing_ms', 'adaptive'),
        ),
        'mean_score_source_vector_setup_ms': metric_mean(
            results,
            ('source_summary', 'score_source_setup_breakdown_ms',
             'vector_setup'),
        ),
        'mean_score_source_lexical_metadata_ms': metric_mean(
            results,
            ('source_summary', 'score_source_setup_breakdown_ms',
             'lexical_metadata'),
        ),
        'mean_score_source_lexical_lookup_ms': metric_mean(
            results,
            ('source_summary', 'score_source_setup_breakdown_ms',
             'lexical_lookup'),
        ),
        'mean_score_source_lexical_decode_ms': metric_mean(
            results,
            ('source_summary', 'score_source_setup_breakdown_ms',
             'lexical_decode'),
        ),
        'mean_score_source_lexical_dense_build_ms': metric_mean(
            results,
            ('source_summary', 'score_source_setup_breakdown_ms',
             'lexical_dense_build'),
        ),
        'mean_score_source_lexical_decode_alloc_ms': metric_mean(
            results,
            ('source_summary', 'score_source_lexical_decode_detail',
             'alloc_ms'),
        ),
        'mean_score_source_lexical_decode_payload_copy_ms': metric_mean(
            results,
            ('source_summary', 'score_source_lexical_decode_detail',
             'payload_copy_ms'),
        ),
        'mean_score_source_lexical_decode_posting_lists': metric_mean(
            results,
            ('source_summary', 'score_source_lexical_decode_detail',
             'posting_lists'),
        ),
        'mean_score_source_lexical_decode_postings': metric_mean(
            results,
            ('source_summary', 'score_source_lexical_decode_detail',
             'postings'),
        ),
        'mean_score_source_lexical_decode_payload_bytes': metric_mean(
            results,
            ('source_summary', 'score_source_lexical_decode_detail',
             'payload_bytes'),
        ),
        'mean_score_source_payload_cache_hits': metric_mean(
            results,
            ('source_summary', 'score_source_lexical_decode_detail',
             'payload_cache_hits'),
        ),
        'mean_score_source_payload_cache_misses': metric_mean(
            results,
            ('source_summary', 'score_source_lexical_decode_detail',
             'payload_cache_misses'),
        ),
        'mean_vector_scanned_rows': metric_mean(
            results,
            ('source_summary', 'vector_scanned_rows'),
        ),
        'mean_vector_scan_ranges': metric_mean(
            results,
            ('source_summary', 'vector_scan_ranges'),
        ),
        'mean_vector_order_count': metric_mean(
            results,
            ('source_summary', 'vector_order_count'),
        ),
        'mean_bm25_order_count': metric_mean(
            results,
            ('source_summary', 'bm25_order_count'),
        ),
        'mean_exact_score_evaluations': metric_mean(
            results,
            ('source_summary', 'exact_score_evaluations'),
        ),
        'mean_vector_probe_score_evaluations': metric_mean(
            results,
            ('source_summary', 'vector_probe_score_evaluations'),
        ),
        'mean_bm25_probe_score_evaluations': metric_mean(
            results,
            ('source_summary', 'bm25_probe_score_evaluations'),
        ),
        'mean_bm25_bound_skippable_probes': metric_mean(
            results,
            ('source_summary', 'bm25_bound_skippable_probes'),
        ),
        'mean_bm25_bound_skippable_score_evaluations': metric_mean(
            results,
            ('source_summary', 'bm25_bound_skippable_score_evaluations'),
        ),
        'mean_bm25_bound_tail_rows': metric_mean(
            results,
            ('source_summary', 'bm25_bound_tail_rows'),
        ),
        'mean_bm25_bound_cheap_safe_rows': metric_mean(
            results,
            ('source_summary', 'bm25_bound_cheap_safe_rows'),
        ),
        'mean_bm25_bound_cheap_threat_rows': metric_mean(
            results,
            ('source_summary', 'bm25_bound_cheap_threat_rows'),
        ),
        'mean_bm25_bound_vector_safe_rows': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_safe_rows'),
        ),
        'mean_bm25_bound_exact_safe_rows': metric_mean(
            results,
            ('source_summary', 'bm25_bound_exact_safe_rows'),
        ),
        'mean_bm25_bound_exact_threat_rows': metric_mean(
            results,
            ('source_summary', 'bm25_bound_exact_threat_rows'),
        ),
        'mean_bm25_bound_vector_upper_cache_hits': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_upper_cache_hits'),
        ),
        'mean_bm25_bound_vector_upper_cache_misses': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_upper_cache_misses'),
        ),
        'mean_bm25_bound_vector_upper_contiguous_ranges': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_upper_contiguous_ranges'),
        ),
        'mean_bm25_bound_vector_upper_prefetch_batches': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_upper_prefetch_batches'),
        ),
        'mean_bm25_bound_vector_upper_prefetch_rows': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_upper_prefetch_rows'),
        ),
        'mean_bm25_bound_vector_upper_prefetch_unique_rows': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_upper_prefetch_unique_rows'),
        ),
        'mean_bm25_bound_vector_upper_prefetch_duplicate_rows': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_duplicate_rows',
            ),
        ),
        'mean_bm25_bound_vector_upper_prefetch_contiguous_ranges': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_contiguous_ranges',
            ),
        ),
        'mean_bm25_bound_vector_upper_prefetch_span_rows': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_upper_prefetch_span_rows'),
        ),
        'mean_bm25_bound_vector_upper_prefetch_range_reads': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_upper_prefetch_range_reads'),
        ),
        'mean_bm25_bound_vector_upper_prefetch_gather_map_reads': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_gather_map_reads',
            ),
        ),
        'mean_bm25_bound_vector_upper_prefetch_gather_record_reads': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_gather_record_reads',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_range_read_rows': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_range_read_rows',
            ),
        ),
        'mean_bm25_bound_vector_upper_prefetch_range_overread_rows': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_range_overread_rows',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_rows': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_rows',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_unknown_rows': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_unknown_rows',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_unmatched_rows': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_unmatched_rows',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_multi_rows': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_multi_rows',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_label_hits': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_label_hits',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_distinct_labels': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_distinct_labels',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_label_fanout_ratio': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_label_fanout_ratio',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_read_ratio': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_read_ratio',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_proto_block_rows': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_block_rows',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_proto_payload_blocks': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_payload_blocks',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_proto_label_blocks': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_label_blocks',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_proto_read_estimate': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_read_estimate',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_proto_read_gain': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_read_gain',
                ),
            )
        ),
        'mean_bm25_bound_vector_upper_prefetch_field_term_proto_storage_ratio': (
            metric_mean(
                results,
                (
                    'source_summary',
                    'bm25_bound_vector_upper_prefetch_field_term_'
                    'proto_storage_ratio',
                ),
            )
        ),
        'mean_field_term_block_metadata_bytes': metric_mean(
            results,
            ('field_term_block_metadata', 'bytes'),
        ),
        'mean_field_term_block_metadata_label_records': metric_mean(
            results,
            ('field_term_block_metadata', 'label_record_count'),
        ),
        'mean_field_term_block_metadata_block_refs': metric_mean(
            results,
            ('field_term_block_metadata', 'block_ref_count'),
        ),
        'mean_field_term_block_metadata_block_ref_bytes': metric_mean(
            results,
            ('field_term_block_metadata', 'block_refs_bytes'),
        ),
        'mean_field_term_block_query_metadata_bytes': metric_mean(
            results,
            ('field_term_block_query_metadata', 'bytes'),
        ),
        'mean_field_term_block_query_metadata_block_refs': metric_mean(
            results,
            ('field_term_block_query_metadata', 'block_ref_count'),
        ),
        'mean_field_term_block_query_metadata_bytes_to_global_ratio': (
            metric_mean(
                results,
                ('field_term_block_query_metadata', 'bytes_to_global_ratio'),
            )
        ),
        'mean_field_term_block_query_metadata_refs_to_global_ratio': (
            metric_mean(
                results,
                (
                    'field_term_block_query_metadata',
                    'block_refs_to_global_ratio',
                ),
            )
        ),
        'mean_field_term_block_query_metadata_best_single_layout_bytes': (
            metric_mean(
                results,
                (
                    'field_term_block_query_metadata',
                    'best_single_layout_bytes',
                ),
            )
        ),
        'mean_field_term_block_query_metadata_best_single_layout_refs': (
            metric_mean(
                results,
                (
                    'field_term_block_query_metadata',
                    'best_single_layout_block_refs',
                ),
            )
        ),
        'mean_field_term_block_query_metadata_best_single_layout_ratio': (
            metric_mean(
                results,
                (
                    'field_term_block_query_metadata',
                    'best_single_layout_bytes_to_global_ratio',
                ),
            )
        ),
        'mean_field_term_block_stream_metadata_bytes': metric_mean(
            results,
            ('field_term_block_stream_metadata', 'bytes'),
        ),
        'mean_field_term_block_stream_metadata_block_refs': metric_mean(
            results,
            ('field_term_block_stream_metadata', 'block_ref_count'),
        ),
        'mean_field_term_block_stream_metadata_streams_bytes': metric_mean(
            results,
            ('field_term_block_stream_metadata', 'streams_bytes'),
        ),
        'mean_field_term_block_stream_metadata_stream_to_fixed_ref_ratio': (
            metric_mean(
                results,
                (
                    'field_term_block_stream_metadata',
                    'stream_to_fixed_ref_ratio',
                ),
            )
        ),
        'mean_tail_compact_metadata_bytes': metric_mean(
            results,
            ('tail_compact_metadata', 'bytes'),
        ),
        'mean_tail_compact_metadata_block_refs': metric_mean(
            results,
            ('tail_compact_metadata', 'block_ref_count'),
        ),
        'mean_tail_compact_metadata_row_refs': metric_mean(
            results,
            ('tail_compact_metadata', 'row_ref_count'),
        ),
        'mean_tail_compact_metadata_bytes_per_block_ref': metric_mean(
            results,
            ('tail_compact_metadata', 'bytes_per_block_ref'),
        ),
        'mean_tail_vector_upper_metadata_bytes': metric_mean(
            results,
            ('tail_vector_upper_metadata', 'bytes'),
        ),
        'mean_tail_vector_upper_gather_metadata_bytes': metric_mean(
            results,
            ('tail_vector_upper_gather_metadata', 'bytes'),
        ),
        'mean_tail_vector_upper_active_gather_metadata_bytes': metric_mean(
            results,
            ('tail_vector_upper_active_gather_metadata', 'bytes'),
        ),
        'mean_tail_vector_upper_active_gather_record_count': metric_mean(
            results,
            ('tail_vector_upper_active_gather_metadata', 'record_count'),
        ),
        'mean_tail_vector_upper_active_gather_active_row_ratio': metric_mean(
            results,
            ('tail_vector_upper_active_gather_metadata', 'active_row_ratio'),
        ),
        'mean_tail_vector_upper_compact_proof_metadata_bytes': metric_mean(
            results,
            ('tail_vector_upper_compact_proof_metadata', 'bytes'),
        ),
        'mean_tail_vector_upper_compact_proof_record_count': metric_mean(
            results,
            ('tail_vector_upper_compact_proof_metadata', 'record_count'),
        ),
        'mean_tail_vector_upper_compact_proof_compact_row_ratio': metric_mean(
            results,
            ('tail_vector_upper_compact_proof_metadata', 'compact_row_ratio'),
        ),
        'mean_field_term_block_stream_query_metadata_bytes': metric_mean(
            results,
            ('field_term_block_stream_query_metadata', 'bytes'),
        ),
        'mean_field_term_block_stream_query_metadata_best_bytes': metric_mean(
            results,
            ('field_term_block_stream_query_metadata', 'best_bytes'),
        ),
        'mean_field_term_block_stream_query_metadata_best_global_ratio': (
            metric_mean(
                results,
                (
                    'field_term_block_stream_query_metadata',
                    'best_bytes_to_global_ratio',
                ),
            )
        ),
        'mean_field_term_block_stream_c_matched_labels': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_field_term_'
                'stream_matched_labels',
            ),
        ),
        'mean_field_term_block_stream_c_decoded_refs': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_field_term_'
                'stream_decoded_refs',
            ),
        ),
        'mean_field_term_block_stream_c_decoded_bytes': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_field_term_'
                'stream_decoded_bytes',
            ),
        ),
        'mean_field_term_block_stream_c_prefetched': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_field_term_'
                'stream_prefetched',
            ),
        ),
        'mean_field_term_block_stream_c_row_cap': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_field_term_stream_row_cap',
            ),
        ),
        'mean_field_term_block_stream_c_rows': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_field_term_stream_rows',
            ),
        ),
        'mean_field_term_block_stream_c_over_cap': metric_mean(
            results,
            (
                'source_summary',
                'bm25_bound_vector_upper_prefetch_field_term_stream_over_cap',
            ),
        ),
        'mean_field_term_compact_layout_coverage_ratio': metric_mean(
            results,
            ('source_summary', 'field_term_compact_layout_coverage_ratio'),
        ),
        'mean_field_term_compact_layout_read_estimate': metric_mean(
            results,
            ('source_summary', 'field_term_compact_layout_read_estimate'),
        ),
        'mean_field_term_compact_layout_read_gain': metric_mean(
            results,
            ('source_summary', 'field_term_compact_layout_read_gain'),
        ),
        'mean_field_term_compact_layout_storage_ratio': metric_mean(
            results,
            ('source_summary', 'field_term_compact_layout_storage_ratio'),
        ),
        'mean_field_term_naive_label_layout_read_estimate': metric_mean(
            results,
            ('source_summary', 'field_term_naive_label_layout_read_estimate'),
        ),
        'mean_field_term_naive_label_layout_read_gain': metric_mean(
            results,
            ('source_summary', 'field_term_naive_label_layout_read_gain'),
        ),
        'mean_field_term_naive_label_layout_storage_ratio': metric_mean(
            results,
            (
                'source_summary',
                'field_term_naive_label_layout_storage_ratio',
            ),
        ),
        'mean_field_term_compact_layout_best_block_rows': metric_mean(
            results,
            ('source_summary', 'field_term_compact_layout_best_block_rows'),
        ),
        'mean_field_term_compact_layout_best_pointer_bytes': metric_mean(
            results,
            (
                'source_summary',
                'field_term_compact_layout_best_pointer_bytes',
            ),
        ),
        'mean_field_term_compact_layout_best_read_estimate': metric_mean(
            results,
            ('source_summary', 'field_term_compact_layout_best_read_estimate'),
        ),
        'mean_field_term_compact_layout_best_read_gain': metric_mean(
            results,
            ('source_summary', 'field_term_compact_layout_best_read_gain'),
        ),
        'mean_field_term_compact_layout_best_overread_ratio': metric_mean(
            results,
            (
                'source_summary',
                'field_term_compact_layout_best_overread_ratio',
            ),
        ),
        'mean_field_term_compact_layout_best_storage_ratio': metric_mean(
            results,
            (
                'source_summary',
                'field_term_compact_layout_best_storage_ratio',
            ),
        ),
        'mean_bm25_bound_vector_upper_prefetch_ms': metric_mean(
            results,
            ('source_summary', 'bm25_bound_vector_upper_prefetch_ms'),
        ),
        'mean_source_union_probe_bound_checked_rows': metric_mean(
            results,
            ('source_summary', 'source_union_probe_bound_checked_rows'),
        ),
        'mean_source_union_probe_bound_skipped_rows': metric_mean(
            results,
            ('source_summary', 'source_union_probe_bound_skipped_rows'),
        ),
        'mean_source_union_probe_bound_vector_upper_cache_hits': metric_mean(
            results,
            (
                'source_summary',
                'source_union_probe_bound_vector_upper_cache_hits',
            ),
        ),
        'mean_source_union_probe_bound_vector_upper_cache_misses': metric_mean(
            results,
            (
                'source_summary',
                'source_union_probe_bound_vector_upper_cache_misses',
            ),
        ),
        'mean_source_union_probe_bound_ms': metric_mean(
            results,
            ('source_summary', 'source_union_probe_bound_ms'),
        ),
        'mean_vector_discarded_probe_score_evaluations': metric_mean(
            results,
            ('source_summary', 'vector_discarded_probe_score_evaluations'),
        ),
        'mean_bm25_discarded_probe_score_evaluations': metric_mean(
            results,
            ('source_summary', 'bm25_discarded_probe_score_evaluations'),
        ),
        'mean_probe_score_overhead': metric_mean(
            results,
            ('probe_score_overhead',),
        ),
        'mean_expansions': metric_mean(
            results,
            ('source_summary', 'expansions'),
        ),
        'mean_uncovered_expected_docs': metric_mean(
            results,
            ('source_coverage', 'uncovered_expected_count'),
        ),
        'mean_required_vector_prefix_for_all_expected': metric_mean(
            results,
            ('source_coverage', 'required_vector_prefix_for_all_expected'),
        ),
        'mean_required_bm25_prefix_for_all_expected': metric_mean(
            results,
            ('source_coverage', 'required_bm25_prefix_for_all_expected'),
        ),
        'mean_required_best_source_prefix_for_all_expected': metric_mean(
            results,
            ('source_coverage', 'required_best_source_prefix_for_all_expected'),
        ),
        'mean_oracle_min_cover_prefix_sum': metric_mean(
            results,
            ('source_coverage', 'oracle_min_cover_prefix_sum'),
        ),
        'mean_actual_source_prefix_sum': metric_mean(
            results,
            ('source_coverage', 'actual_source_prefix_sum'),
        ),
        'mean_source_prefix_overread': metric_mean(
            results,
            ('source_coverage', 'source_prefix_overread'),
        ),
        'mean_source_prefix_overread_ratio': metric_mean(
            results,
            ('source_coverage', 'source_prefix_overread_ratio'),
        ),
        'stop_reasons': stop_reason_summary(results),
        'pressure_classes': pressure_class_summary(results),
        'source_policy_coverage': source_policy_summary(results),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=(
            'Run benchmark_bm25v_postgres_segment.py for multiple query '
            'indices and aggregate source-union diagnostics.'
        )
    )
    parser.add_argument(
        '--benchmark-script',
        type=Path,
        default=Path('scripts/benchmark_bm25v_postgres_segment.py'),
    )
    parser.add_argument('--query-indices', default='0-4')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--keep-query-outputs',
        action='store_true',
        help='Keep per-query JSON files beside the aggregate output.',
    )
    parser.add_argument(
        '--fail-on-inexact',
        action='store_true',
        help='Exit with status 2 when any source-union exactness guard fails.',
    )
    parser.add_argument(
        '--max-load1',
        type=float,
        default=0.0,
        help='Wait before each query while 1-minute load is above this value.',
    )
    parser.add_argument(
        '--min-memory-free-percent',
        type=float,
        default=0.0,
        help=(
            'Wait before each query while available/free memory is below this '
            'percentage. 0 disables the gate.'
        ),
    )
    parser.add_argument(
        '--resource-check-sleep-seconds',
        type=float,
        default=30.0,
        help='Seconds to sleep between resource-gate checks.',
    )
    parser.add_argument(
        '--resource-check-timeout-seconds',
        type=float,
        default=0.0,
        help='Abort after this many seconds waiting for the resource gate.',
    )
    parser.add_argument(
        '--reuse-database',
        action='store_true',
        help=(
            'Reuse one PostgreSQL benchmark database across all query '
            'invocations. This avoids per-query DROP/CREATE DATABASE overhead.'
        ),
    )
    args, passthrough_args = parser.parse_known_args()
    benchmark_script = args.benchmark_script.resolve()
    if not benchmark_script.exists():
        raise SystemExit(f'benchmark script not found: {benchmark_script}')
    query_indices = parse_query_indices(args.query_indices)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    query_output_dir_for_payload: str | None = None
    if args.keep_query_outputs:
        query_output_dir = args.output.with_suffix('').parent / (
            args.output.stem + '-queries'
        )
        query_output_dir.mkdir(parents=True, exist_ok=True)
        query_output_dir_for_payload = str(query_output_dir)
        results = []
        for query_index in query_indices:
            wait_for_resource_gate(args, query_index)
            results.append(run_query(
                benchmark_script,
                query_output_dir,
                query_index,
                passthrough_args,
                True,
                args.reuse_database,
            ))
    else:
        with tempfile.TemporaryDirectory(prefix='bm25v-source-union-sweep-') as tmp:
            query_output_dir = Path(tmp)
            results = []
            for query_index in query_indices:
                wait_for_resource_gate(args, query_index)
                results.append(run_query(
                    benchmark_script,
                    query_output_dir,
                    query_index,
                    passthrough_args,
                    False,
                    args.reuse_database,
                ))

    summary = summarize(results)
    payload = {
        'query_indices': query_indices,
        'query_output_dir': query_output_dir_for_payload,
        'resource_gate': {
            'max_load1': args.max_load1,
            'min_memory_free_percent': args.min_memory_free_percent,
            'resource_check_sleep_seconds': (
                args.resource_check_sleep_seconds
            ),
            'resource_check_timeout_seconds': (
                args.resource_check_timeout_seconds
            ),
        },
        'summary': summary,
        'queries': results,
    }
    with args.output.open('w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2, sort_keys=True)
        file.write('\n')
    if args.reuse_database:
        admin_dsn = passthrough_value(
            passthrough_args,
            '--admin-dsn',
            DEFAULT_ADMIN_DSN,
        )
        database = passthrough_value(
            passthrough_args,
            '--database',
            DEFAULT_DATABASE,
        )
        pgdiag.cleanup_database(admin_dsn, database)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    if args.fail_on_inexact and (
        not summary['all_success'] or
        summary['all_exact'] is False or
        summary['all_full_oracle_exact'] is False
    ):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
