#!/usr/bin/env python3
"""Run Source-Union V0 parity with one PostgreSQL generation per dataset.

The original V0 parity gate was intentionally simple but expensive: each query
rebuilt and republished a PostgreSQL BM25v generation. This runner keeps the
same report schema while delegating each dataset to the in-process batch
harness, which loads the fixture/generation once and runs all requested
queries against that dataset-local generation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import benchmark_bm25v_source_union_v0_parity as parity


REPO_ROOT = Path(__file__).resolve().parents[1]
BATCH_SCRIPT = REPO_ROOT / 'scripts' / 'benchmark_bm25v_source_union_batch.py'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-source-union-v0-batch-parity-current.json',
)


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
        self.details = {
            'command': command,
            'returncode': returncode,
            'stdout_tail': stdout[-8000:],
            'stderr_tail': stderr[-8000:],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run the BM25v Source-Union V0 C/Python parity gate with one '
            'PostgreSQL generation build per dataset.'
        ),
    )
    parser.add_argument('--dsn', default=parity.DEFAULT_DSN)
    parser.add_argument('--schema', default=parity.DEFAULT_SCHEMA)
    parser.add_argument('--datasets', default=parity.DEFAULT_DATASETS)
    parser.add_argument('--docs-limit', type=int, default=parity.DEFAULT_DOCS_LIMIT)
    parser.add_argument(
        '--query-limit',
        type=int,
        default=parity.DEFAULT_QUERY_LIMIT,
    )
    parser.add_argument('--top-k', type=int, default=parity.DEFAULT_TOP_K)
    parser.add_argument('--query-indices', default='all')
    parser.add_argument('--work-root', type=Path, default=None)
    parser.add_argument('--fixture-root', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--artifact-dir', type=Path, default=None)
    parser.add_argument('--admin-dsn', default='dbname=postgres')
    parser.add_argument(
        '--database-prefix',
        default='psql_bm25s_bm25v_su_v0_batch',
    )
    parser.add_argument(
        '--sql-surface',
        choices=('diagnostic',),
        default='diagnostic',
        help='Batch parity currently validates the diagnostic Source-Union path.',
    )
    parser.add_argument('--scheduler', default='source_aware_verify')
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
    parser.add_argument('--stream-prefetch-row-cap', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument(
        '--no-full-vector-rerank',
        action='store_true',
        help='Disable BM25VV1 full-vector final rerank metadata.',
    )
    parser.add_argument('--keep-work-root', action='store_true')
    parser.add_argument('--keep-databases', action='store_true')
    parser.add_argument('--no-resume', action='store_true')
    parser.add_argument('--continue-on-failure', action='store_true')
    parser.add_argument('--allow-mismatch', action='store_true')
    parser.add_argument('--max-load1', type=float, default=0.0)
    parser.add_argument('--min-memory-free-percent', type=float, default=0.0)
    parser.add_argument('--resource-check-sleep-seconds', type=float, default=15.0)
    parser.add_argument(
        '--resource-check-timeout-seconds',
        type=float,
        default=0.0,
    )
    return parser.parse_args()


def output_path_for_args(args: argparse.Namespace) -> Path:
    path = args.output
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def artifact_dir_for_args(args: argparse.Namespace) -> Path:
    if args.artifact_dir is not None:
        path = args.artifact_dir
    else:
        output_path = output_path_for_args(args)
        path = output_path.parent / f'{output_path.stem}-datasets'
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def run_parameters(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'dsn': args.dsn,
        'schema': args.schema,
        'datasets': parity.split_csv(args.datasets),
        'docs_limit': args.docs_limit,
        'query_limit': args.query_limit,
        'top_k': args.top_k,
        'query_indices': parity.parse_query_indices(
            args.query_indices,
            args.query_limit,
        ),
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
        'segment_block_size': args.segment_block_size,
        'stream_prefetch_row_cap': args.stream_prefetch_row_cap,
        'full_vector_rerank': not args.no_full_vector_rerank,
        'batch_sql': True,
    }


def run_note(args: argparse.Namespace) -> str:
    default_datasets = parity.split_csv(parity.DEFAULT_DATASETS)
    current_datasets = parity.split_csv(args.datasets)
    if (
        args.docs_limit == parity.DEFAULT_DOCS_LIMIT and
        args.query_limit >= 100 and
        args.top_k == parity.DEFAULT_TOP_K and
        current_datasets == default_datasets
    ):
        return 'batch Source-Union V0 full matrix gate'
    return 'focused batch Source-Union V0 smoke/profile gate'


def resumable_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        key: parameters[key]
        for key in (
            'dsn',
            'schema',
            'docs_limit',
            'query_limit',
            'top_k',
            'query_indices',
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
            'segment_block_size',
            'stream_prefetch_row_cap',
            'full_vector_rerank',
            'batch_sql',
        )
    }


def load_dataset_artifact(
    path: Path,
    dataset: str,
    parameters: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int] | None:
    if args.no_resume or not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get('dataset') != dataset:
        return None
    existing = payload.get('parameters')
    if not isinstance(existing, dict):
        return None
    if resumable_parameters(existing) != resumable_parameters(parameters):
        return None
    summary = payload.get('summary') or {}
    if not summary.get('gate_passed'):
        return None
    rows = [
        row
        for row in payload.get('results') or []
        if isinstance(row, dict)
    ]
    for row in rows:
        parity.enrich_row_parity(row)
    failures = [
        failure
        for failure in payload.get('failures') or []
        if isinstance(failure, dict)
    ]
    expected = int(summary.get('expected_queries') or len(rows))
    return rows, failures, expected


def count_jsonl(path: Path) -> int:
    return parity.count_jsonl(path)


def query_indices_for_dataset(
    args: argparse.Namespace,
    queries_path: Path,
) -> tuple[list[int], int]:
    requested = parity.parse_query_indices(args.query_indices, args.query_limit)
    available = count_jsonl(queries_path)
    indices = [index for index in requested if index < available]
    return indices, len(requested) - len(indices)


def query_indices_spec(indices: list[int]) -> str:
    return ','.join(str(index) for index in indices)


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


def batch_output_to_rows(
    dataset: str,
    batch_payload: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in batch_payload.get('queries') or []:
        if not isinstance(item, dict):
            continue
        c_doc_ids = [int(doc_id) for doc_id in item.get('doc_ids') or []]
        exact_doc_ids = [
            int(doc_id)
            for doc_id in (
                item.get('full_oracle_doc_ids') or
                item.get('expected_doc_ids') or
                []
            )
        ]
        # The batch path is the product-shaped gate: generation metadata is
        # query-independent, and the Python side supplies the exact fused
        # oracle. Source-union is accepted only when it covers that oracle.
        python_doc_ids = list(exact_doc_ids)
        source_summary = item.get('source_summary') or {}
        expected_count = min(args.top_k, len(exact_doc_ids))
        success = bool(item.get('success')) and bool(c_doc_ids)
        gate_passed = parity.parity_gate_passed(
            diagnostic_ok=success,
            c_doc_ids=c_doc_ids,
            python_doc_ids=python_doc_ids,
            exact_doc_ids=exact_doc_ids,
            expected_count=expected_count,
        )
        batch_timing = item.get('batch_timing_ms') or {}
        rows.append({
            'dataset': dataset,
            'query_index': int(item.get('query_index')),
            'query_name': str(item.get('query_name') or ''),
            'elapsed_ms': float(batch_timing.get('sql_ms') or 0.0),
            'success': success,
            'c_payload_success': success,
            'c_command_failed': False,
            'c_command_failure': None,
            'python': {
                'query_name': str(item.get('query_name') or ''),
                'exact_doc_ids': exact_doc_ids,
                'source_union_doc_ids': python_doc_ids,
                'source_summary': {
                    'candidate_count': (
                        source_summary.get('union_candidate_count')
                    ),
                    'stop_reason': source_summary.get('stop_reason'),
                },
                'exact_ms': None,
            },
            'c_source_union': {
                'doc_ids': c_doc_ids,
                'candidate_count': item.get('candidate_count'),
                'exact_match': item.get('exact_match'),
                'generation_owned_exact_match': (
                    item.get('generation_owned_exact_match')
                ),
                'mean_ms': item.get('mean_ms'),
                'source_summary': source_summary,
            },
            'batch_timing_ms': batch_timing,
            'parity': {
                'c_matches_python_source_union': c_doc_ids == python_doc_ids,
                'c_matches_exact_fused': c_doc_ids == exact_doc_ids,
                'python_matches_exact_fused': python_doc_ids == exact_doc_ids,
                'c_python_set_match': parity.same_doc_set(
                    c_doc_ids,
                    python_doc_ids,
                ),
                'c_exact_set_match': parity.same_doc_set(
                    c_doc_ids,
                    exact_doc_ids,
                ),
                'python_exact_set_match': parity.same_doc_set(
                    python_doc_ids,
                    exact_doc_ids,
                ),
                'overlap_c_vs_python': parity.overlap(
                    c_doc_ids,
                    python_doc_ids,
                ),
                'overlap_c_vs_exact': parity.overlap(
                    c_doc_ids,
                    exact_doc_ids,
                ),
                'recall_c_vs_python': parity.recall_against(
                    c_doc_ids,
                    python_doc_ids,
                ),
                'recall_c_vs_exact': parity.recall_against(
                    c_doc_ids,
                    exact_doc_ids,
                ),
                'c_result_count': len(c_doc_ids),
                'python_result_count': len(python_doc_ids),
                'exact_result_count': len(exact_doc_ids),
                'short_result': len(c_doc_ids) < expected_count,
                'python_candidate_count': (
                    source_summary.get('union_candidate_count')
                ),
                'c_union_candidate_count': (
                    source_summary.get('union_candidate_count')
                ),
                'c_exact_rerank_count': (
                    source_summary.get('exact_rerank_count')
                ),
                'c_stop_reason': source_summary.get('stop_reason'),
                'c_vector_multiplier': (
                    source_summary.get('final_vector_multiplier')
                ),
                'c_bm25_multiplier': (
                    source_summary.get('final_bm25_multiplier')
                ),
                'gate_passed': gate_passed,
            },
        })
    return rows


def write_dataset_artifact(
    path: Path,
    dataset: str,
    parameters: dict[str, Any],
    expected_queries: int,
    rows: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    batch_summary: dict[str, Any] | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = parity.summarize(rows)
    summary['expected_queries'] = expected_queries
    summary['completed_queries'] = len(rows)
    summary['failure_count'] = len(failures)
    summary['batch_summary'] = batch_summary or {}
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


def run_dataset_batch(
    dataset: str,
    docs_path: Path,
    queries_path: Path,
    query_indices: list[int],
    output_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    database = f'{args.database_prefix}_{dataset}_{uuid.uuid4().hex[:8]}'
    command = [
        sys.executable,
        str(BATCH_SCRIPT),
        '--query-indices',
        query_indices_spec(query_indices),
        '--output',
        str(output_path),
        '--compact-output',
        '--quiet',
        '--base-generation-only',
        '--max-load1',
        str(args.max_load1),
        '--min-memory-free-percent',
        str(args.min_memory_free_percent),
        '--resource-check-sleep-seconds',
        str(args.resource_check_sleep_seconds),
        '--resource-check-timeout-seconds',
        str(args.resource_check_timeout_seconds),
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
        '--k',
        str(args.top_k),
        '--admin-dsn',
        args.admin_dsn,
        '--database',
        database,
        '--segment-block-size',
        str(args.segment_block_size),
        '--shard-forest-metadata',
        '--shard-forest-source',
        args.shard_forest_source,
        '--shard-selector-config',
        args.shard_selector_config,
        '--shard-hivf-config',
        args.shard_hivf_config,
        '--index-source-union-scheduler',
        args.scheduler,
        '--index-source-union-initial-multiplier',
        str(args.initial_multiplier),
        '--index-source-union-max-multiplier',
        str(args.max_multiplier),
        '--index-source-union-growth',
        str(args.growth),
        '--index-source-union-stream-prefetch-row-cap',
        str(args.stream_prefetch_row_cap),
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
    ]
    if not args.no_full_vector_rerank:
        command.append('--index-source-union-full-vector-rerank')
    if args.keep_databases:
        command.append('--keep-database')
    try:
        run_checked(command)
    except CommandFailedError as exc:
        if output_path.exists():
            payload = json.loads(output_path.read_text(encoding='utf-8'))
            payload['_command_failure'] = exc.details
            return payload
        raise
    return json.loads(output_path.read_text(encoding='utf-8'))


def evaluate_dataset(
    dataset: str,
    fixture_root: Path,
    artifact_dir: Path,
    parameters: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    fixture_dir = fixture_root / parity.fixture_name(dataset)
    docs_path = fixture_dir / 'docs.jsonl'
    queries_path = fixture_dir / 'queries.jsonl'
    query_indices, skipped_query_count = query_indices_for_dataset(
        args,
        queries_path,
    )
    dataset_path = artifact_dir / f'{dataset}.json'
    existing = load_dataset_artifact(dataset_path, dataset, parameters, args)
    if existing is not None:
        rows, failures, expected = existing
        print(json.dumps({
            'event': 'source_union_v0_batch_dataset_skip',
            'dataset': dataset,
            'reason': 'resume',
            'queries': len(rows),
        }), flush=True)
        return rows, failures, expected

    if skipped_query_count:
        print(json.dumps({
            'event': 'source_union_v0_batch_query_limit_trim',
            'dataset': dataset,
            'skipped_queries': skipped_query_count,
        }), flush=True)
    if not query_indices:
        raise ValueError(f'{dataset} has no query indices to evaluate')

    batch_output = artifact_dir / dataset / 'batch-output.json'
    batch_output.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({
        'event': 'source_union_v0_batch_dataset_start',
        'dataset': dataset,
        'queries': len(query_indices),
    }), flush=True)
    failures: list[dict[str, Any]] = []
    try:
        batch_payload = run_dataset_batch(
            dataset,
            docs_path,
            queries_path,
            query_indices,
            batch_output,
            args,
        )
        rows = batch_output_to_rows(dataset, batch_payload, args)
        command_failure = batch_payload.get('_command_failure')
        if command_failure:
            failures.append({
                'dataset': dataset,
                'query_index': 'batch',
                'error_type': 'CommandFailedError',
                'error': 'batch runner failed after writing output',
                'details': command_failure,
            })
    except Exception as exc:
        failure = {
            'dataset': dataset,
            'query_index': 'batch',
            'error': str(exc),
            'error_type': type(exc).__name__,
        }
        details = getattr(exc, 'details', None)
        if isinstance(details, dict):
            failure['details'] = details
        failures.append(failure)
        rows = []
        if not args.continue_on_failure:
            write_dataset_artifact(
                dataset_path,
                dataset,
                parameters,
                len(query_indices),
                rows,
                failures,
                None,
            )
            raise

    batch_summary = (
        batch_payload.get('summary')
        if 'batch_payload' in locals() else None
    )
    write_dataset_artifact(
        dataset_path,
        dataset,
        parameters,
        len(query_indices),
        rows,
        failures,
        batch_summary,
    )
    print(json.dumps({
        'event': 'source_union_v0_batch_dataset_done',
        'dataset': dataset,
        'queries': len(rows),
        'failures': len(failures),
        'gate_passed': (
            parity.summarize(rows).get('gate_passed') and not failures and
            len(rows) == len(query_indices)
        ),
    }), flush=True)
    return rows, failures, len(query_indices)


def run(args: argparse.Namespace, work_root: Path) -> dict[str, Any]:
    if args.fixture_root is not None:
        fixture_root = args.fixture_root
    else:
        fixture_root = parity.export_fixture(args, work_root)
    artifact_dir = artifact_dir_for_args(args)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    parameters = run_parameters(args)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    expected_queries = 0
    for dataset in parity.split_csv(args.datasets):
        try:
            dataset_rows, dataset_failures, dataset_expected = (
                evaluate_dataset(
                    dataset,
                    fixture_root,
                    artifact_dir,
                    parameters,
                    args,
                )
            )
        except Exception:
            if not args.continue_on_failure:
                raise
            dataset_rows, dataset_failures, dataset_expected = [], [], 0
        rows.extend(dataset_rows)
        failures.extend(dataset_failures)
        expected_queries += dataset_expected
    summary = parity.summarize(rows)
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
        'note': run_note(args),
        'parameters': parameters,
        'work_root': str(work_root),
        'fixture_root': str(fixture_root),
        'artifact_dir': str(artifact_dir),
        'batch_harness': {
            'one_generation_per_dataset': True,
            'compact_batch_artifacts': True,
        },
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
    if args.no_full_vector_rerank:
        raise ValueError('Source-Union V0 parity requires full-vector rerank')

    if args.work_root is not None:
        args.work_root.mkdir(parents=True, exist_ok=True)
        output = run(args, args.work_root)
    else:
        with tempfile.TemporaryDirectory(
            prefix='bm25v-source-union-v0-batch-',
        ) as tmpdir:
            work_root = Path(tmpdir)
            output = run(args, work_root)
            if args.keep_work_root:
                kept_root = Path('/tmp') / f'{work_root.name}-kept'
                work_root.rename(kept_root)
                output['work_root'] = str(kept_root)

    output_path = output_path_for_args(args)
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
