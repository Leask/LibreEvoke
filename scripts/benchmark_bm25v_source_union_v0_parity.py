#!/usr/bin/env python3
"""Compare BM25v Python and C SQL source-union diagnostics.

This is the readiness bridge for the Source-Union V0 productization path. It
reads qrels-aware windows from the local Snowflake PostgreSQL full store,
builds the existing PostgreSQL-owned segment diagnostic, and compares:

- Python exact source-union over exact BM25/vector source orders.
- C SQL source-union over generation-owned BM25VR2 + BM25VP1 sections.

The script intentionally does not expose a public API contract. It is a local
engineering gate for deciding whether the C/SQL diagnostic path is aligned
enough to move toward PostgreSQL AM integration.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = REPO_ROOT / 'scripts' / 'export_bm25v_pg_fixture.py'
SEGMENT_BENCHMARK = REPO_ROOT / 'scripts' / 'benchmark_bm25v_postgres_segment.py'
DEFAULT_DSN = 'dbname=bm25v_snowflake_full'
DEFAULT_SCHEMA = 'bm25v'
DEFAULT_DATASETS = ','.join((
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
))
DEFAULT_DOCS_LIMIT = 5000
DEFAULT_QUERY_LIMIT = 100
DEFAULT_TOP_K = 100
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-source-union-v0-parity-current.json',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run BM25v Source-Union V0 C/Python parity checks.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--schema', default=DEFAULT_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--docs-limit', type=int, default=DEFAULT_DOCS_LIMIT)
    parser.add_argument('--query-limit', type=int, default=DEFAULT_QUERY_LIMIT)
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        '--query-indices',
        default='all',
        help='Comma/range query indices, or "all" for 0..query-limit-1.',
    )
    parser.add_argument(
        '--work-root',
        type=Path,
        default=None,
        help='Optional directory for exported fixtures and per-query JSON.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='Parity report JSON path.',
    )
    parser.add_argument(
        '--artifact-dir',
        type=Path,
        default=None,
        help=(
            'Directory for resumable per-dataset reports and per-query C JSON. '
            'Defaults to <output>.queries.'
        ),
    )
    parser.add_argument(
        '--fixture-root',
        type=Path,
        default=None,
        help=(
            'Use an existing fixture export root instead of exporting from '
            'the PostgreSQL full store. The directory must contain '
            'beir-<dataset>-snowflake-256/{docs,queries}.jsonl.'
        ),
    )
    parser.add_argument(
        '--admin-dsn',
        default='dbname=postgres',
        help='Admin DSN passed to benchmark_bm25v_postgres_segment.py.',
    )
    parser.add_argument(
        '--database-prefix',
        default='psql_bm25s_bm25v_su_v0',
        help='Prefix for isolated benchmark databases.',
    )
    parser.add_argument('--scheduler', default='source_aware_verify_rq_affine')
    parser.add_argument(
        '--sql-surface',
        choices=('diagnostic', 'public-wrapper'),
        default='diagnostic',
        help=(
            'C/SQL Source-Union surface to compare against Python. '
            'public-wrapper validates psql_bm25s_bm25v_query/explain.'
        ),
    )
    parser.add_argument('--initial-multiplier', type=float, default=1.0)
    parser.add_argument('--max-multiplier', type=float, default=64.0)
    parser.add_argument('--growth', type=float, default=2.0)
    parser.add_argument('--pq-subvectors', type=int, default=16)
    parser.add_argument('--pq-centroids', type=int, default=64)
    parser.add_argument('--pq-iterations', type=int, default=2)
    parser.add_argument(
        '--shard-forest-source',
        choices=('vector-hivf', 'field-term-family-hivf'),
        default='vector-hivf',
    )
    parser.add_argument('--shard-selector-config', default='8x1x1')
    parser.add_argument('--shard-hivf-config', default='4x2x16')
    parser.add_argument('--segment-block-size', type=int, default=128)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument(
        '--no-full-vector-rerank',
        action='store_true',
        help=(
            'Do not attach BM25VV1 full vectors. Default keeps final C scoring '
            'aligned with the exact fused oracle.'
        ),
    )
    parser.add_argument(
        '--no-rq-affine',
        action='store_true',
        help='Do not attach BM25VP2 RQ-affine vector-source metadata.',
    )
    parser.add_argument(
        '--affine-quant-bits',
        type=int,
        choices=(0, 4, 8),
        default=0,
        help=(
            'Attach BM25VQ1 affine-quantized vector-source metadata. '
            'Use with --no-rq-affine to force the generic q4/q8 path.'
        ),
    )
    parser.add_argument(
        '--keep-work-root',
        action='store_true',
        help='Keep temporary work root when --work-root is omitted.',
    )
    parser.add_argument(
        '--no-resume',
        action='store_true',
        help='Do not reuse successful rows from existing per-dataset reports.',
    )
    parser.add_argument(
        '--continue-on-failure',
        action='store_true',
        help='Continue running later queries after a query failure.',
    )
    parser.add_argument(
        '--allow-mismatch',
        action='store_true',
        help=(
            'Write the report but return success even if C/Python parity '
            'does not pass. Default treats this script as a gate.'
        ),
    )
    parser.add_argument(
        '--max-load1',
        type=float,
        default=0.0,
        help='Wait before each query while load1 exceeds this value. 0 disables.',
    )
    parser.add_argument(
        '--min-memory-free-percent',
        type=float,
        default=0.0,
        help=(
            'Wait before each query while free memory is below this percent. '
            '0 disables.'
        ),
    )
    parser.add_argument(
        '--resource-check-sleep-seconds',
        type=float,
        default=15.0,
    )
    parser.add_argument(
        '--resource-check-timeout-seconds',
        type=float,
        default=0.0,
        help='Maximum resource-gate wait. 0 means wait indefinitely.',
    )
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    items = [item.strip() for item in value.split(',') if item.strip()]
    if not items:
        raise ValueError('expected at least one dataset')
    return items


def parse_query_indices(spec: str, query_limit: int) -> list[int]:
    if spec.strip().lower() == 'all':
        return list(range(query_limit))
    indices: list[int] = []
    seen: set[int] = set()
    for raw_part in spec.split(','):
        part = raw_part.strip()
        if not part:
            continue
        if '-' in part:
            start_raw, end_raw = part.split('-', 1)
            values = range(int(start_raw), int(end_raw) + 1)
        else:
            values = (int(part),)
        for value in values:
            if value < 0 or value >= query_limit:
                raise ValueError(
                    f'query index {value} outside query limit {query_limit}'
                )
            if value not in seen:
                seen.add(value)
                indices.append(value)
    if not indices:
        raise ValueError('expected at least one query index')
    return indices


def fixture_name(dataset: str) -> str:
    return f'beir-{dataset}-snowflake-256'


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


class CommandFailedError(RuntimeError):
    def __init__(
        self,
        command: list[str],
        returncode: int,
        stdout: str,
        stderr: str,
    ) -> None:
        super().__init__(
            f'command failed with exit code {returncode}: {command!r}'
        )
        self.details: dict[str, Any] = {
            'command': command,
            'returncode': returncode,
            'stdout_tail': stdout[-8000:],
            'stderr_tail': stderr[-8000:],
        }


def run_checked(command: list[str]) -> None:
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise CommandFailedError(
            command,
            completed.returncode,
            completed.stdout,
            completed.stderr,
        )


def output_path_for_args(args: argparse.Namespace) -> Path:
    output_path = args.output
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path
    return output_path


def artifact_dir_for_args(args: argparse.Namespace) -> Path:
    if args.artifact_dir is not None:
        artifact_dir = args.artifact_dir
    else:
        output_path = output_path_for_args(args)
        artifact_dir = output_path.parent / f'{output_path.stem}-queries'
    if not artifact_dir.is_absolute():
        artifact_dir = REPO_ROOT / artifact_dir
    return artifact_dir


def export_fixture(args: argparse.Namespace, work_root: Path) -> Path:
    if args.fixture_root is not None:
        fixture_root = args.fixture_root
        if not fixture_root.is_absolute():
            fixture_root = REPO_ROOT / fixture_root
        if not fixture_root.exists():
            raise FileNotFoundError(f'fixture root does not exist: {fixture_root}')
        return fixture_root

    export_root = work_root / 'fixtures'
    command = [
        sys.executable,
        str(EXPORT_SCRIPT),
        '--dsn',
        args.dsn,
        '--schema',
        args.schema,
        '--output-root',
        str(export_root),
        '--datasets',
        args.datasets,
        '--docs-limit',
        str(args.docs_limit),
        '--query-limit',
        str(args.query_limit),
        '--top-k',
        str(args.top_k),
        '--overwrite',
    ]
    run_checked(command)
    return export_root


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


def wait_for_resource_gate(
    args: argparse.Namespace,
    dataset: str,
    query_index: int,
) -> None:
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
                    json.dumps({
                        'event': 'source_union_v0_resource_gate_ok',
                        'dataset': dataset,
                        'query_index': query_index,
                        'status': status,
                    }),
                    flush=True,
                )
            return
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError(
                f'resource gate timed out for {dataset} q{query_index}: '
                f'{status}'
            )
        print(
            json.dumps({
                'event': 'source_union_v0_resource_gate_wait',
                'dataset': dataset,
                'query_index': query_index,
                'status': status,
            }),
            flush=True,
        )
        time.sleep(args.resource_check_sleep_seconds)


def source_prefix_count(
    top_k: int,
    multiplier: float,
    source_size: int,
) -> int:
    return min(
        int(math.ceil(top_k * max(multiplier, 1.0))),
        source_size,
    )


def f32(value: float) -> float:
    return struct.unpack('f', struct.pack('f', float(value)))[0]


def c_float_hit(hit: oracle.Hit, query: oracle.QuerySpec) -> oracle.Hit:
    bm25_score = f32(hit.bm25_score)
    vector_score = f32(hit.vector_score)
    bm25_norm = f32(
        oracle.fixed_bm25_norm(
            bm25_score,
            oracle.DEFAULT_BM25_FIXED_PIVOT,
        )
    )
    vector_norm = f32(oracle.fixed_vector_norm(vector_score, 'l2'))
    score = f32(
        f32(query.bm25_weight) * bm25_norm +
        f32(query.vector_weight) * vector_norm
    )
    return dataclasses.replace(
        hit,
        score=score,
        bm25_score=bm25_score,
        vector_score=vector_score,
        bm25_norm=bm25_norm,
        vector_norm=vector_norm,
        title_score=f32(hit.title_score),
        body_score=f32(hit.body_score),
    )


def rank_python_source_union(
    hits_by_doc_id: dict[int, oracle.Hit],
    exact_doc_ids: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    exact_set = set(exact_doc_ids)
    bm25_order = [
        hit.doc_id
        for hit in sorted(
            hits_by_doc_id.values(),
            key=lambda hit: (-hit.bm25_score, hit.doc_id),
        )
        if hit.bm25_score > 0.0
    ]
    # The PostgreSQL source-union diagnostic uses L2-style vector sources.
    # Lower raw distance is a better vector source candidate; final scoring
    # still uses fixed normalized fused scores.
    vector_order = [
        hit.doc_id
        for hit in sorted(
            hits_by_doc_id.values(),
            key=lambda hit: (hit.vector_score, hit.doc_id),
        )
    ]
    multiplier = max(args.initial_multiplier, 1.0)
    max_multiplier = max(args.max_multiplier, multiplier)
    growth = max(args.growth, 1.01)
    expansions = 0
    candidate_ids: set[int] = set()
    vector_count = 0
    bm25_count = 0
    while True:
        vector_count = source_prefix_count(
            args.top_k,
            multiplier,
            len(vector_order),
        )
        bm25_count = source_prefix_count(
            args.top_k,
            multiplier,
            len(bm25_order),
        )
        candidate_ids = set(vector_order[:vector_count])
        candidate_ids.update(bm25_order[:bm25_count])
        expansions += 1
        if exact_set.issubset(candidate_ids):
            stop_reason = 'source_union_exact_covered'
            break
        if multiplier >= max_multiplier:
            stop_reason = 'source_union_max_budget'
            break
        multiplier = min(multiplier * growth, max_multiplier)

    ranked = sorted(
        (
            hits_by_doc_id[doc_id]
            for doc_id in candidate_ids
            if doc_id in hits_by_doc_id
        ),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    doc_ids = [hit.doc_id for hit in ranked[:args.top_k]]
    return doc_ids, {
        'candidate_count': len(candidate_ids),
        'vector_prefix_count': vector_count,
        'bm25_prefix_count': bm25_count,
        'final_multiplier': multiplier,
        'expansions': expansions,
        'stop_reason': stop_reason,
        'exact_covered': exact_set.issubset(candidate_ids),
    }


def python_oracle_for_fixture(
    docs_path: Path,
    queries_path: Path,
    query_index: int,
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, Any]]:
    documents, queries, _dataset_name = oracle.load_fixture_jsonl(
        docs_path,
        queries_path,
        args.docs_limit,
        args.query_limit,
        args.top_k,
    )
    query = queries[query_index]
    stats = oracle.build_bm25_stats(documents)
    exact = oracle.fixed_oracle(
        documents,
        query,
        stats,
        'l2',
        oracle.DEFAULT_BM25_FIXED_PIVOT,
    )
    c_float_hits = sorted(
        (c_float_hit(hit, query) for hit in exact.all_hits),
        key=lambda hit: (-hit.score, hit.doc_id),
    )
    exact_doc_ids = [hit.doc_id for hit in c_float_hits[:args.top_k]]
    hits_by_doc_id = {hit.doc_id: hit for hit in c_float_hits}
    source_doc_ids, source_summary = rank_python_source_union(
        hits_by_doc_id,
        exact_doc_ids,
        args,
    )
    return source_doc_ids, {
        'query_name': query.name,
        'exact_doc_ids': exact_doc_ids,
        'source_union_doc_ids': source_doc_ids,
        'source_summary': source_summary,
        'exact_ms': exact.elapsed_ms,
    }


def run_c_source_union(
    dataset: str,
    docs_path: Path,
    queries_path: Path,
    query_index: int,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    output_path = output_dir / f'{dataset}-q{query_index}.json'
    database = (
        f'{args.database_prefix}_{dataset}_{query_index}_'
        f'{uuid.uuid4().hex[:8]}'
    )
    command = [
        sys.executable,
        str(SEGMENT_BENCHMARK),
        '--admin-dsn',
        args.admin_dsn,
        '--database',
        database,
        '--dataset-mode',
        'fixture-jsonl',
        '--fixture-docs',
        str(docs_path),
        '--fixture-queries',
        str(queries_path),
        '--docs',
        str(args.docs_limit),
        '--query-limit',
        str(args.query_limit),
        '--query-index',
        str(query_index),
        '--k',
        str(args.top_k),
        '--segment-block-size',
        str(args.segment_block_size),
        '--shard-forest-metadata',
        '--shard-forest-source',
        args.shard_forest_source,
        '--shard-selector-config',
        args.shard_selector_config,
        '--shard-hivf-config',
        args.shard_hivf_config,
        '--index-source-union-diagnostic',
        '--index-source-union-scheduler',
        args.scheduler,
        '--index-source-union-initial-multiplier',
        str(args.initial_multiplier),
        '--index-source-union-max-multiplier',
        str(args.max_multiplier),
        '--index-source-union-growth',
        str(args.growth),
        '--index-source-union-pq-subvectors',
        str(args.pq_subvectors),
        '--index-source-union-pq-centroids',
        str(args.pq_centroids),
        '--index-source-union-pq-iterations',
        str(args.pq_iterations),
        '--warmup',
        str(args.warmup),
        '--repeats',
        str(args.repeats),
        '--output',
        str(output_path),
    ]
    if not args.no_full_vector_rerank:
        command.append('--index-source-union-full-vector-rerank')
    if not args.no_rq_affine:
        command.append('--index-source-union-rq-affine')
    if args.affine_quant_bits:
        command.extend([
            '--index-source-union-affine-quant-bits',
            str(args.affine_quant_bits),
        ])
    if args.sql_surface == 'public-wrapper':
        command.append('--index-source-union-public-wrapper')
    try:
        run_checked(command)
    except CommandFailedError as exc:
        if output_path.exists():
            try:
                payload = json.loads(
                    output_path.read_text(encoding='utf-8')
                )
                payload['_command_failure'] = {
                    'returncode': exc.details['returncode'],
                    'stdout_tail': exc.details['stdout_tail'],
                    'stderr_tail': exc.details['stderr_tail'],
                }
                return payload
            except (OSError, json.JSONDecodeError) as read_exc:
                exc.details['output_json_error'] = str(read_exc)
        raise
    return json.loads(output_path.read_text(encoding='utf-8'))


def overlap(left: list[int], right: list[int]) -> float:
    if not left or not right:
        return 0.0
    return len(set(left) & set(right)) / float(max(len(left), len(right)))


def recall_against(candidate: list[int], expected: list[int]) -> float:
    expected_set = set(expected)
    if not expected_set:
        return 1.0 if not candidate else 0.0
    return len(set(candidate) & expected_set) / float(len(expected_set))


def same_doc_set(left: list[int], right: list[int]) -> bool:
    return len(left) == len(right) and set(left) == set(right)


def parity_gate_passed(
    *,
    diagnostic_ok: bool,
    c_doc_ids: list[int],
    python_doc_ids: list[int],
    exact_doc_ids: list[int],
    expected_count: int,
) -> bool:
    if not diagnostic_ok:
        return False
    if len(c_doc_ids) < expected_count:
        return False
    return (
        same_doc_set(c_doc_ids, python_doc_ids) and
        same_doc_set(c_doc_ids, exact_doc_ids)
    )


def evaluate_query(
    dataset: str,
    docs_path: Path,
    queries_path: Path,
    query_index: int,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    python_doc_ids, python_payload = python_oracle_for_fixture(
        docs_path,
        queries_path,
        query_index,
        args,
    )
    c_payload = run_c_source_union(
        dataset,
        docs_path,
        queries_path,
        query_index,
        output_dir,
        args,
    )
    c_source_key = (
        'index_source_union_public_wrapper'
        if args.sql_surface == 'public-wrapper' else
        'index_source_union_diagnostic'
    )
    c_source = c_payload.get('sql', {}).get(c_source_key) or {}
    c_summary = c_source.get('source_summary') or {}
    c_doc_ids = [int(doc_id) for doc_id in c_source.get('doc_ids') or []]
    exact_doc_ids = [
        int(doc_id)
        for doc_id in python_payload.get('exact_doc_ids') or []
    ]
    expected_count = min(args.top_k, len(exact_doc_ids))
    c_diagnostic_ok = isinstance(c_source, dict) and 'doc_ids' in c_source
    c_command_failure = c_payload.get('_command_failure')
    gate_passed = parity_gate_passed(
        diagnostic_ok=c_diagnostic_ok,
        c_doc_ids=c_doc_ids,
        python_doc_ids=python_doc_ids,
        exact_doc_ids=exact_doc_ids,
        expected_count=expected_count,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        'dataset': dataset,
        'query_index': query_index,
        'query_name': python_payload['query_name'],
        'elapsed_ms': elapsed_ms,
        'success': c_diagnostic_ok,
        'c_payload_success': bool(c_payload.get('success')),
        'c_command_failed': bool(c_command_failure),
        'c_command_failure': c_command_failure,
        'python': python_payload,
        'c_source_union': {
            'doc_ids': c_doc_ids,
            'candidate_count': c_source.get('candidate_count'),
            'exact_match': c_source.get('exact_match'),
            'generation_owned_exact_match': (
                c_source.get('generation_owned_exact_match')
            ),
            'mean_ms': c_source.get('mean_ms'),
            'source_summary': c_summary,
        },
        'parity': {
            'c_matches_python_source_union': c_doc_ids == python_doc_ids,
            'c_matches_exact_fused': c_doc_ids == exact_doc_ids,
            'python_matches_exact_fused': python_doc_ids == exact_doc_ids,
            'c_python_set_match': same_doc_set(c_doc_ids, python_doc_ids),
            'c_exact_set_match': same_doc_set(c_doc_ids, exact_doc_ids),
            'python_exact_set_match': same_doc_set(
                python_doc_ids,
                exact_doc_ids,
            ),
            'overlap_c_vs_python': overlap(c_doc_ids, python_doc_ids),
            'overlap_c_vs_exact': overlap(c_doc_ids, exact_doc_ids),
            'recall_c_vs_python': recall_against(c_doc_ids, python_doc_ids),
            'recall_c_vs_exact': recall_against(c_doc_ids, exact_doc_ids),
            'c_result_count': len(c_doc_ids),
            'python_result_count': len(python_doc_ids),
            'exact_result_count': len(exact_doc_ids),
            'short_result': len(c_doc_ids) < expected_count,
            'python_candidate_count': (
                python_payload['source_summary']['candidate_count']
            ),
            'c_union_candidate_count': c_summary.get('union_candidate_count'),
            'c_exact_rerank_count': c_summary.get('exact_rerank_count'),
            'c_stop_reason': c_summary.get('stop_reason'),
            'c_vector_multiplier': c_summary.get('final_vector_multiplier'),
            'c_bm25_multiplier': c_summary.get('final_bm25_multiplier'),
            'gate_passed': gate_passed,
        },
    }


def average(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


def stop_reason_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    for row in rows:
        reason = row.get('parity', {}).get('c_stop_reason')
        if isinstance(reason, str):
            counts[reason] += 1
    return dict(sorted(counts.items()))


def enrich_row_parity(row: dict[str, Any]) -> None:
    c_doc_ids = [
        int(doc_id)
        for doc_id in (
            row.get('c_source_union', {}).get('doc_ids') or []
        )
    ]
    python_doc_ids = [
        int(doc_id)
        for doc_id in (
            row.get('python', {}).get('source_union_doc_ids') or []
        )
    ]
    exact_doc_ids = [
        int(doc_id)
        for doc_id in (
            row.get('python', {}).get('exact_doc_ids') or []
        )
    ]
    parity = row.setdefault('parity', {})
    parity['c_python_set_match'] = same_doc_set(c_doc_ids, python_doc_ids)
    parity['c_exact_set_match'] = same_doc_set(c_doc_ids, exact_doc_ids)
    parity['python_exact_set_match'] = same_doc_set(
        python_doc_ids,
        exact_doc_ids,
    )
    parity['overlap_c_vs_python'] = overlap(c_doc_ids, python_doc_ids)
    parity['overlap_c_vs_exact'] = overlap(c_doc_ids, exact_doc_ids)
    parity['recall_c_vs_python'] = recall_against(c_doc_ids, python_doc_ids)
    parity['recall_c_vs_exact'] = recall_against(c_doc_ids, exact_doc_ids)
    parity['c_result_count'] = len(c_doc_ids)
    parity['python_result_count'] = len(python_doc_ids)
    parity['exact_result_count'] = len(exact_doc_ids)
    expected_count = len(exact_doc_ids)
    parity['short_result'] = len(c_doc_ids) < expected_count
    parity['gate_passed'] = parity_gate_passed(
        diagnostic_ok=bool(row.get('success')),
        c_doc_ids=c_doc_ids,
        python_doc_ids=python_doc_ids,
        exact_doc_ids=exact_doc_ids,
        expected_count=expected_count,
    )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        enrich_row_parity(row)
    summary = {
        'queries': len(rows),
        'success_count': sum(1 for row in rows if row.get('success')),
        'command_failure_with_payload_count': sum(
            1 for row in rows if row.get('c_command_failed')
        ),
        'c_python_exact_count': sum(
            1
            for row in rows
            if row['parity']['c_matches_python_source_union']
        ),
        'c_exact_fused_count': sum(
            1
            for row in rows
            if row['parity']['c_matches_exact_fused']
        ),
        'python_exact_fused_count': sum(
            1
            for row in rows
            if row['parity']['python_matches_exact_fused']
        ),
        'c_python_set_match_count': sum(
            1
            for row in rows
            if row['parity'].get('c_python_set_match')
        ),
        'c_exact_set_match_count': sum(
            1
            for row in rows
            if row['parity'].get('c_exact_set_match')
        ),
        'short_result_count': sum(
            1
            for row in rows
            if row['parity'].get('short_result')
        ),
        'gate_passed_count': sum(
            1
            for row in rows
            if row['parity'].get('gate_passed')
        ),
        'mean_overlap_c_vs_python': average([
            float(row['parity']['overlap_c_vs_python'])
            for row in rows
        ]),
        'mean_overlap_c_vs_exact': average([
            float(row['parity']['overlap_c_vs_exact'])
            for row in rows
        ]),
        'mean_recall_c_vs_python': average([
            float(row['parity'].get('recall_c_vs_python'))
            for row in rows
            if row['parity'].get('recall_c_vs_python') is not None
        ]),
        'mean_recall_c_vs_exact': average([
            float(row['parity'].get('recall_c_vs_exact'))
            for row in rows
            if row['parity'].get('recall_c_vs_exact') is not None
        ]),
        'mean_python_candidate_count': average([
            float(row['parity']['python_candidate_count'])
            for row in rows
            if row['parity']['python_candidate_count'] is not None
        ]),
        'mean_c_union_candidate_count': average([
            float(row['parity']['c_union_candidate_count'])
            for row in rows
            if row['parity']['c_union_candidate_count'] is not None
        ]),
        'mean_c_exact_rerank_count': average([
            float(row['parity']['c_exact_rerank_count'])
            for row in rows
            if row['parity']['c_exact_rerank_count'] is not None
        ]),
        'mean_elapsed_ms': average([
            float(row['elapsed_ms'])
            for row in rows
        ]),
        'stop_reasons': stop_reason_counts(rows),
    }
    summary['all_success'] = summary['success_count'] == summary['queries']
    summary['all_c_python_exact'] = (
        summary['c_python_exact_count'] == summary['queries']
    )
    summary['all_c_exact_fused'] = (
        summary['c_exact_fused_count'] == summary['queries']
    )
    summary['gate_passed'] = bool(
        summary['all_success'] and
        summary['gate_passed_count'] == summary['queries']
    )
    return summary


def dataset_artifact_path(artifact_dir: Path, dataset: str) -> Path:
    return artifact_dir / f'{dataset}.json'


def query_output_dir(artifact_dir: Path, dataset: str) -> Path:
    return artifact_dir / dataset / 'query-results'


def run_parameters(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'dsn': args.dsn,
        'schema': args.schema,
        'datasets': split_csv(args.datasets),
        'docs_limit': args.docs_limit,
        'query_limit': args.query_limit,
        'top_k': args.top_k,
        'query_indices': parse_query_indices(args.query_indices, args.query_limit),
        'scheduler': args.scheduler,
        'sql_surface': args.sql_surface,
        'initial_multiplier': args.initial_multiplier,
        'max_multiplier': args.max_multiplier,
        'growth': args.growth,
        'pq_subvectors': args.pq_subvectors,
        'pq_centroids': args.pq_centroids,
        'pq_iterations': args.pq_iterations,
        'shard_forest_source': args.shard_forest_source,
        'shard_selector_config': args.shard_selector_config,
        'shard_hivf_config': args.shard_hivf_config,
        'full_vector_rerank': not args.no_full_vector_rerank,
        'rq_affine': not args.no_rq_affine,
        'affine_quant_bits': args.affine_quant_bits,
        'fixture_root': str(args.fixture_root) if args.fixture_root else None,
    }


def resumable_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        key: parameters[key]
        for key in (
            'dsn',
            'schema',
            'docs_limit',
            'query_limit',
            'top_k',
            'scheduler',
            'sql_surface',
            'initial_multiplier',
            'max_multiplier',
            'growth',
            'pq_subvectors',
            'pq_centroids',
            'pq_iterations',
            'shard_forest_source',
            'shard_selector_config',
            'shard_hivf_config',
            'full_vector_rerank',
            'rq_affine',
            'affine_quant_bits',
        )
    }


def load_resumable_rows(
    path: Path,
    dataset: str,
    parameters: dict[str, Any],
    args: argparse.Namespace,
) -> dict[int, dict[str, Any]]:
    if args.no_resume or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    if payload.get('dataset') != dataset:
        return {}
    existing_parameters = payload.get('parameters')
    if not isinstance(existing_parameters, dict):
        return {}
    if (
        resumable_parameters(existing_parameters) !=
        resumable_parameters(parameters)
    ):
        return {}
    rows = {}
    for row in payload.get('results') or []:
        if not isinstance(row, dict):
            continue
        query_index = row.get('query_index')
        if not isinstance(query_index, int):
            continue
        if not row.get('success'):
            continue
        enrich_row_parity(row)
        parity = row.get('parity') or {}
        if not parity.get('gate_passed'):
            continue
        rows[query_index] = row
    return rows


def write_dataset_artifact(
    path: Path,
    dataset: str,
    parameters: dict[str, Any],
    expected_queries: int,
    rows: list[dict[str, Any]],
    failures: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    summary['expected_queries'] = expected_queries
    summary['completed_queries'] = len(rows)
    summary['failure_count'] = len(failures)
    summary['gate_passed'] = bool(
        summary['gate_passed'] and
        len(rows) == expected_queries and
        not failures
    )
    payload = {
        'created_at_unix': time.time(),
        'dataset': dataset,
        'parameters': parameters,
        'summary': summary,
        'failure_count': len(failures),
        'failures': failures,
        'results': sorted(rows, key=lambda row: int(row['query_index'])),
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def evaluate_dataset(
    dataset: str,
    fixture_dir: Path,
    artifact_dir: Path,
    query_indices: list[int],
    parameters: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    docs_path = fixture_dir / fixture_name(dataset) / 'docs.jsonl'
    queries_path = fixture_dir / fixture_name(dataset) / 'queries.jsonl'
    available_query_count = count_jsonl(queries_path)
    dataset_query_indices = [
        query_index
        for query_index in query_indices
        if query_index < available_query_count
    ]
    skipped_query_count = len(query_indices) - len(dataset_query_indices)
    dataset_path = dataset_artifact_path(artifact_dir, dataset)
    existing_rows = load_resumable_rows(
        dataset_path,
        dataset,
        parameters,
        args,
    )
    output_dir = query_output_dir(artifact_dir, dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = [
        existing_rows[index]
        for index in dataset_query_indices
        if index in existing_rows
    ]
    failures: list[dict[str, Any]] = []
    if skipped_query_count:
        print(
            json.dumps({
                'event': 'source_union_v0_query_limit_trim',
                'dataset': dataset,
                'requested_queries': len(query_indices),
                'available_queries': available_query_count,
                'skipped_queries': skipped_query_count,
            }),
            flush=True,
        )

    for query_index in dataset_query_indices:
        if query_index in existing_rows:
            print(
                json.dumps({
                    'event': 'source_union_v0_query_skip',
                    'dataset': dataset,
                    'query_index': query_index,
                    'reason': 'resume',
                }),
                flush=True,
            )
            continue

        print(
            json.dumps({
                'event': 'source_union_v0_query_start',
                'dataset': dataset,
                'query_index': query_index,
            }),
            flush=True,
        )
        try:
            wait_for_resource_gate(args, dataset, query_index)
            row = evaluate_query(
                dataset,
                docs_path,
                queries_path,
                query_index,
                output_dir,
                args,
            )
        except Exception as exc:
            failure = {
                'dataset': dataset,
                'query_index': query_index,
                'error': str(exc),
                'error_type': type(exc).__name__,
            }
            details = getattr(exc, 'details', None)
            if isinstance(details, dict):
                failure['details'] = details
            failures.append(failure)
            write_dataset_artifact(
                dataset_path,
                dataset,
                parameters,
                len(dataset_query_indices),
                rows,
                failures,
            )
            print(
                json.dumps({
                    'event': 'source_union_v0_query_error',
                    **failure,
                }),
                flush=True,
            )
            if not args.continue_on_failure:
                raise
            continue

        rows.append(row)
        write_dataset_artifact(
            dataset_path,
            dataset,
            parameters,
            len(dataset_query_indices),
            rows,
            failures,
        )
        print(
            json.dumps({
                'event': 'source_union_v0_query_done',
                'dataset': dataset,
                'query_index': query_index,
                'c_matches_python': (
                    row['parity']['c_matches_python_source_union']
                ),
                'c_matches_exact': row['parity']['c_matches_exact_fused'],
                'c_python_set_match': row['parity']['c_python_set_match'],
                'c_exact_set_match': row['parity']['c_exact_set_match'],
                'gate_passed': row['parity']['gate_passed'],
                'overlap_c_vs_python': (
                    row['parity']['overlap_c_vs_python']
                ),
            }),
            flush=True,
        )
        if (
            not args.allow_mismatch and
            not args.continue_on_failure and
            not row['parity']['gate_passed']
        ):
            raise RuntimeError(
                f'{dataset} q{query_index} failed Source-Union V0 parity'
            )
    write_dataset_artifact(
        dataset_path,
        dataset,
        parameters,
        len(dataset_query_indices),
        rows,
        failures,
    )
    return rows, failures, len(dataset_query_indices)


def run(args: argparse.Namespace, work_root: Path) -> dict[str, Any]:
    export_root = export_fixture(args, work_root)
    artifact_dir = artifact_dir_for_args(args)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    query_indices = parse_query_indices(args.query_indices, args.query_limit)
    parameters = run_parameters(args)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    datasets = split_csv(args.datasets)
    expected_queries = 0
    for dataset in split_csv(args.datasets):
        dataset_rows, dataset_failures, dataset_expected_queries = (
            evaluate_dataset(
                dataset,
                export_root,
                artifact_dir,
                query_indices,
                parameters,
                args,
            )
        )
        expected_queries += dataset_expected_queries
        rows.extend(dataset_rows)
        failures.extend(dataset_failures)
    summary = summarize(rows)
    summary['expected_queries'] = expected_queries
    summary['completed_queries'] = len(rows)
    summary['failure_count'] = len(failures)
    summary['gate_passed'] = bool(
        summary['gate_passed'] and
        len(rows) == expected_queries and
        not failures
    )
    return {
        'created_at_unix': time.time(),
        'parameters': parameters,
        'work_root': str(work_root),
        'artifact_dir': str(artifact_dir),
        'summary': summary,
        'failure_count': len(failures),
        'failures': failures,
        'results': rows,
    }


def main() -> None:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.query_limit <= 0:
        raise ValueError('--query-limit must be positive')
    if args.docs_limit <= 0:
        raise ValueError('--docs-limit must be positive')
    if args.warmup <= 0:
        raise ValueError('--warmup must be positive')
    if args.repeats <= 0:
        raise ValueError('--repeats must be positive')

    if args.work_root is not None:
        args.work_root.mkdir(parents=True, exist_ok=True)
        output = run(args, args.work_root)
    else:
        with tempfile.TemporaryDirectory(
            prefix='bm25v-source-union-v0-',
        ) as tmpdir:
            work_root = Path(tmpdir)
            output = run(args, work_root)
            if args.keep_work_root:
                kept_root = Path('/tmp') / f'{work_root.name}-kept'
                work_root.rename(kept_root)
                output['work_root'] = str(kept_root)

    output_path = args.output
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(output_path)
    if not args.allow_mismatch and not output['summary']['gate_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
