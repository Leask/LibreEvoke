#!/usr/bin/env python3
"""Validate real BM25VU1 proof read-work on kept source-union outputs."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_tail_aware_diag')

sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_bm25v_tail_compact_projection as tail_compact  # noqa: E402
import test_bm25v_source_aware_guard as source_guard  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Use the BM25VU1 C reader to measure actual proof row reads '
            'for kept source-union benchmark outputs.'
        ),
    )
    parser.add_argument(
        '--source-output',
        action='append',
        required=True,
        type=Path,
        help=(
            'A per-case source-union JSON, guard summary JSON, or pressure '
            'summary JSON. May be repeated.'
        ),
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument(
        '--fixture-root',
        type=Path,
        default=source_guard.DEFAULT_FIXTURE_ROOT,
    )
    parser.add_argument('--fixture-docs', type=Path, default=None)
    parser.add_argument('--fixture-queries', type=Path, default=None)
    parser.add_argument('--cc', default='cc')
    parser.add_argument(
        '--cflags',
        default='-O2 -std=c11 -Wall -Wextra -pedantic',
    )
    parser.add_argument('--build-dir', type=Path, default=DEFAULT_BUILD_DIR)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'expected object JSON: {path}')
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def compile_diag(args: argparse.Namespace) -> Path:
    args.build_dir.mkdir(parents=True, exist_ok=True)
    binary = args.build_dir / 'bm25v_tail_aware_proof_diag'
    source = REPO_ROOT / 'scripts' / 'bm25v_tail_aware_proof_diag.c'
    command = [
        args.cc,
        *args.cflags.split(),
        str(source),
        '-o',
        str(binary),
    ]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            'tail-aware proof diagnostic build failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    return binary


def infer_case_name(path: Path) -> str | None:
    stem = path.stem
    marker = '-source-aware-'
    if marker in stem:
        return stem.split(marker, 1)[0]
    if stem in source_guard.default_cases(
        source_guard.DEFAULT_FIXTURE_ROOT
    ):
        return stem
    return None


def expand_case_output(
    path: Path,
    case_name: str | None,
) -> list[dict[str, Any]]:
    payload = read_json(path)
    queries = payload.get('queries')
    if not isinstance(queries, list) or not queries:
        raise ValueError(f'{path} does not contain query rows')
    return [
        {
            'case': case_name or infer_case_name(path),
            'case_output': str(path),
            'query_row': row,
        }
        for row in queries
        if isinstance(row, dict)
    ]


def expand_source_output(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    rows: list[dict[str, Any]] = []
    if isinstance(payload.get('cases'), list):
        for case_row in payload['cases']:
            if not isinstance(case_row, dict):
                continue
            output = case_row.get('output')
            if not isinstance(output, str):
                continue
            case_name = case_row.get('case')
            rows.extend(expand_case_output(
                Path(output),
                str(case_name) if case_name is not None else None,
            ))
        return rows
    if isinstance(payload.get('results'), list):
        for case_row in payload['results']:
            if not isinstance(case_row, dict):
                continue
            output = case_row.get('output')
            if not isinstance(output, str):
                continue
            case_name = case_row.get('name')
            rows.extend(expand_case_output(
                Path(output),
                str(case_name) if case_name is not None else None,
            ))
        return rows
    if isinstance(payload.get('queries'), list):
        return expand_case_output(path, infer_case_name(path))
    raise ValueError(f'unsupported source-output shape: {path}')


def load_query_payload(row: dict[str, Any]) -> dict[str, Any]:
    path_value = row.get('path')
    if not isinstance(path_value, str):
        raise ValueError('sweep query row does not contain a JSON path')
    path = Path(path_value)
    if not path.exists():
        raise FileNotFoundError(
            f'{path} does not exist; rerun the sweep with --keep-query-outputs'
        )
    return read_json(path)


def fixture_paths_for_case(
    args: argparse.Namespace,
    case_name: str | None,
) -> tuple[Path | None, Path | None]:
    if args.fixture_docs is not None and args.fixture_queries is not None:
        return args.fixture_docs, args.fixture_queries
    if case_name is None:
        return None, None
    cases = source_guard.default_cases(args.fixture_root)
    if case_name not in cases:
        return None, None
    case = cases[case_name]
    return case.docs_path, case.queries_path


def metric(source_summary: dict[str, Any], key: str) -> int | float | None:
    return tail_compact.metric(source_summary, key)


def ratio(
    numerator: int | float | None,
    denominator: int | float | None,
) -> float | None:
    return tail_compact.ratio(numerator, denominator)


def run_projection(
    binary: Path,
    segment_path: Path,
    tail_rows: list[int],
) -> dict[str, Any]:
    command = [
        str(binary),
        str(segment_path),
        ','.join(str(row) for row in tail_rows),
    ]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f'BM25VU1 projection failed for {segment_path}\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    payload = json.loads(completed.stdout)
    projection = payload.get('projection')
    if not isinstance(projection, dict):
        raise ValueError('diagnostic output does not contain projection')
    return projection


def analyze_query(
    args: argparse.Namespace,
    binary: Path,
    query_info: dict[str, Any],
) -> dict[str, Any]:
    case_name = query_info.get('case')
    query_row = query_info['query_row']
    query_payload = load_query_payload(query_row)
    dataset = query_payload.get('dataset') or {}
    sql = query_payload.get('sql') or {}
    source_union = sql.get('index_source_union_diagnostic') or {}
    source_summary = source_union.get('source_summary') or {}
    artifacts = query_payload.get('segment_artifacts') or {}
    segment_path_value = artifacts.get('segment_path')
    if not isinstance(segment_path_value, str):
        raise ValueError(
            'segment artifact is missing; rerun the sweep with '
            '--keep-query-outputs after this branch revision'
        )
    segment_path = Path(segment_path_value)
    if not segment_path.exists():
        raise FileNotFoundError(segment_path)

    proof_summary = source_union.get('tail_aware_proof_metadata') or {}
    fixture_docs, fixture_queries = fixture_paths_for_case(
        args,
        str(case_name) if case_name is not None else None,
    )
    reconstruction_context = tail_compact.load_reconstruction_context(
        query_payload,
        fixture_docs,
        fixture_queries,
    )
    tail_window = tail_compact.reconstruct_bm25_tail_window(
        reconstruction_context,
        source_summary,
    )
    tail_rows = (
        [int(row) for row in tail_window['rows']]
        if tail_window is not None else []
    )
    projection = run_projection(binary, segment_path, tail_rows)
    projected_rows = [
        int(row['row_id'])
        for row in projection.get('rows') or []
        if isinstance(row, dict) and 'row_id' in row
    ]
    projected_set = set(projected_rows)
    tail_set = set(tail_rows)
    tail_overlap = len(projected_set & tail_set)
    tail_missing = len(tail_set - projected_set)
    range_reads = metric(
        source_summary,
        'bm25_bound_vector_upper_prefetch_range_reads',
    )
    range_read_rows = metric(
        source_summary,
        'bm25_bound_vector_upper_prefetch_range_read_rows',
    )
    unique_rows = metric(
        source_summary,
        'bm25_bound_vector_upper_prefetch_unique_rows',
    )
    proof_payload_bytes = int(projection.get('proof_payload_bytes') or 0)
    proof_row_count = int(projection.get('proof_row_count') or 0)
    requested_row_count = int(projection.get('requested_row_count') or 0)
    block_count = int(projection.get('block_count') or 0)
    return {
        'case': case_name,
        'case_output': query_info.get('case_output'),
        'query_index': dataset.get('query_index', query_row.get('query_index')),
        'query_name': dataset.get('query_name'),
        'exact_match': bool(source_union.get('exact_match')),
        'full_oracle_exact_match': bool(
            source_union.get('full_oracle_exact_match')
        ),
        'stop_reason': source_summary.get('stop_reason'),
        'pressure_class': source_summary.get('pressure_class'),
        'tail_aware_proof_available': bool(proof_summary),
        'tail_aware_proof_bytes': proof_summary.get('bytes'),
        'tail_aware_proof_block_rows': proof_summary.get('block_rows'),
        'tail_rows_expected': metric(source_summary, 'bm25_bound_tail_rows'),
        'tail_rows_reconstructed': len(tail_rows),
        'tail_rows_sample': tail_rows[:16],
        'projection_requested_rows': requested_row_count,
        'projection_block_count': block_count,
        'projection_proof_row_count': proof_row_count,
        'projection_payload_bytes': proof_payload_bytes,
        'projection_tail_overlap': tail_overlap,
        'projection_tail_missing': tail_missing,
        'projection_tail_recall': ratio(tail_overlap, len(tail_rows)),
        'current_range_reads': range_reads,
        'current_range_read_rows': range_read_rows,
        'current_unique_rows': unique_rows,
        'block_read_gain': ratio(range_reads, block_count),
        'row_read_gain': ratio(range_read_rows, proof_row_count),
        'unique_row_gain': ratio(unique_rows, proof_row_count),
        'payload_byte_gain_estimate': ratio(
            (float(range_read_rows) * 1028.0)
            if isinstance(range_read_rows, int | float) else None,
            proof_payload_bytes,
        ),
        'segment_path': str(segment_path),
    }


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def numeric_rows(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, int | float):
            values.append(float(value))
    return values


def analysis_decision(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return 'no_queries'
    if not all(row.get('exact_match') for row in rows):
        return 'reject_inexact_source_union'
    if not all(row.get('full_oracle_exact_match') for row in rows):
        return 'reject_inexact_full_oracle'
    if not all(row.get('tail_aware_proof_available') for row in rows):
        return 'needs_bm25vu1_materialized_outputs'
    if any(row.get('projection_tail_missing') for row in rows):
        return 'reject_projection_missing_tail_rows'
    gains = numeric_rows(rows, 'row_read_gain')
    if not gains:
        return 'needs_row_read_telemetry'
    if min(gains) < 1.0:
        return 'reject_current_shape_no_read_gain'
    return 'candidate_medium_read_work_pass'


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'query_count': len(rows),
        'cases': sorted({
            str(row.get('case'))
            for row in rows
            if row.get('case') is not None
        }),
        'all_exact': all(row.get('exact_match') for row in rows),
        'all_full_oracle_exact': all(
            row.get('full_oracle_exact_match') for row in rows
        ),
        'mean_tail_rows': mean(numeric_rows(rows, 'tail_rows_reconstructed')),
        'mean_projection_blocks': mean(
            numeric_rows(rows, 'projection_block_count')
        ),
        'mean_projection_payload_bytes': mean(
            numeric_rows(rows, 'projection_payload_bytes')
        ),
        'mean_row_read_gain': mean(numeric_rows(rows, 'row_read_gain')),
        'mean_block_read_gain': mean(numeric_rows(rows, 'block_read_gain')),
        'mean_payload_byte_gain_estimate': mean(
            numeric_rows(rows, 'payload_byte_gain_estimate')
        ),
        'decision': analysis_decision(rows),
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.3f}'
    if value is None:
        return 'n/a'
    return str(value)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# BM25v Tail-Aware Proof Read-Work Analysis',
        '',
        'This diagnostic validates real `BM25VU1` sections written into kept '
        'source-union segment artifacts. It does not change production SQL or '
        'scheduler behavior.',
        '',
        f"- Source outputs: `{', '.join(payload['source_outputs'])}`",
        f"- Decision: `{payload['summary']['decision']}`",
        '',
        '| Case | Query | Exact | Tail rows | Proof blocks | Proof rows | '
        'Proof bytes | Row gain | Block gain | Payload byte gain | Missing |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for row in payload['queries']:
        lines.append(
            '| {case} | {query} | {exact} | {tail} | {blocks} | '
            '{proof_rows} | {bytes_} | {row_gain} | {block_gain} | '
            '{byte_gain} | {missing} |'.format(
                case=row.get('case') or 'n/a',
                query=row.get('query_index'),
                exact='yes' if row.get('exact_match') else 'no',
                tail=fmt(row.get('tail_rows_reconstructed')),
                blocks=fmt(row.get('projection_block_count')),
                proof_rows=fmt(row.get('projection_proof_row_count')),
                bytes_=fmt(row.get('projection_payload_bytes')),
                row_gain=fmt(row.get('row_read_gain')),
                block_gain=fmt(row.get('block_read_gain')),
                byte_gain=fmt(row.get('payload_byte_gain_estimate')),
                missing=fmt(row.get('projection_tail_missing')),
            )
        )
    lines.extend([
        '',
        'A passing result means the diagnostic physical source can prove the '
        'same reconstructed BM25 tail rows with fewer actual read units than '
        'the current row-upper prefetch telemetry. It is still only a '
        'candidate source; scheduler integration remains a separate step.',
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    query_infos: list[dict[str, Any]] = []
    for source_output in args.source_output:
        query_infos.extend(expand_source_output(source_output))
    if not query_infos:
        raise ValueError('no query rows found in source outputs')

    binary = compile_diag(args)
    rows = [
        analyze_query(args, binary, query_info)
        for query_info in query_infos
    ]
    payload = {
        'source_outputs': [str(path) for path in args.source_output],
        'queries': rows,
        'summary': summarize(rows),
    }
    write_json(args.output, payload)
    write_report(args.report, payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
