#!/usr/bin/env python3
"""Evaluate BM25VU2 direct vector-upper payloads on kept source-union runs."""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_tail_vector_upper_diag')

sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_bm25v_tail_compact_projection as tail_compact  # noqa: E402
import test_bm25v_source_aware_guard as source_guard  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Use the BM25VU2 C reader to evaluate direct vector-upper input '
            'projection for kept source-union benchmark outputs.'
        ),
    )
    parser.add_argument('--source-output', action='append', required=True,
                        type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--fixture-root', type=Path,
                        default=source_guard.DEFAULT_FIXTURE_ROOT)
    parser.add_argument('--fixture-docs', type=Path, default=None)
    parser.add_argument('--fixture-queries', type=Path, default=None)
    parser.add_argument('--cc', default='cc')
    parser.add_argument(
        '--cflags',
        default='-O2 -std=c11 -Wall -Wextra -pedantic',
    )
    parser.add_argument('--build-dir', type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument('--min-row-gain', type=float, default=1.0)
    parser.add_argument('--min-payload-byte-gain', type=float, default=1.0)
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
    binary = args.build_dir / 'bm25v_tail_vector_upper_diag'
    source = REPO_ROOT / 'scripts' / 'bm25v_tail_vector_upper_diag.c'
    command = [
        args.cc,
        *args.cflags.split(),
        str(source),
        '-lm',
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
            'tail vector-upper diagnostic build failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    return binary


def infer_case_name(path: Path) -> str | None:
    stem = path.stem
    marker = '-source-aware-'
    if marker in stem:
        return stem.split(marker, 1)[0]
    if stem in source_guard.default_cases(source_guard.DEFAULT_FIXTURE_ROOT):
        return stem
    return None


def expand_case_output(path: Path, case_name: str | None) -> list[dict[str, Any]]:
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
            rows.extend(expand_case_output(
                Path(output),
                str(case_row.get('case')) if case_row.get('case') else None,
            ))
        return rows
    if isinstance(payload.get('results'), list):
        for case_row in payload['results']:
            if not isinstance(case_row, dict):
                continue
            output = case_row.get('output')
            if not isinstance(output, str):
                continue
            rows.extend(expand_case_output(
                Path(output),
                str(case_row.get('name')) if case_row.get('name') else None,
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


def read_query_csv(path: Path) -> str:
    data = path.read_bytes()
    if len(data) % 4 != 0:
        raise ValueError(f'query f32 file has invalid size: {path}')
    count = len(data) // 4
    values = struct.unpack(f'<{count}f', data)
    return ','.join(f'{value:.9g}' for value in values)


def run_projection(
    binary: Path,
    segment_path: Path,
    query_path: Path,
    tail_rows: list[int],
    vector_weight: float,
) -> dict[str, Any]:
    command = [
        str(binary),
        str(segment_path),
        read_query_csv(query_path),
        ','.join(str(row) for row in tail_rows),
        f'{vector_weight:.9g}',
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
            f'BM25VU2 projection failed for {segment_path}\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    payload = json.loads(completed.stdout)
    projection = payload.get('projection')
    if not isinstance(projection, dict):
        raise ValueError('diagnostic output does not contain projection')
    return projection


def run_summary(binary: Path, segment_path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [str(binary), str(segment_path)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f'BM25VU2 summary failed for {segment_path}\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    payload = json.loads(completed.stdout)
    if not isinstance(payload, dict):
        raise ValueError('diagnostic summary output is not an object')
    return payload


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
    query_path_value = artifacts.get('query_path')
    if not isinstance(segment_path_value, str):
        raise ValueError('segment artifact is missing')
    if not isinstance(query_path_value, str):
        raise ValueError('query artifact is missing')
    segment_path = Path(segment_path_value)
    query_path = Path(query_path_value)
    if not segment_path.exists():
        raise FileNotFoundError(segment_path)
    if not query_path.exists():
        raise FileNotFoundError(query_path)

    vector_summary = source_union.get('tail_vector_upper_metadata') or {}
    if not vector_summary:
        vector_summary = run_summary(binary, segment_path)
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
    vector_weight = float(query_payload.get('vector_weight') or 1.0)
    projection = run_projection(
        binary,
        segment_path,
        query_path,
        tail_rows,
        vector_weight,
    )
    projected_rows = [
        int(row['row_id'])
        for row in projection.get('rows') or []
        if isinstance(row, dict) and 'row_id' in row
    ]
    projected_set = set(projected_rows)
    tail_set = set(tail_rows)
    range_read_rows = metric(
        source_summary,
        'bm25_bound_vector_upper_prefetch_range_read_rows',
    )
    range_reads = metric(
        source_summary,
        'bm25_bound_vector_upper_prefetch_range_reads',
    )
    unique_rows = metric(
        source_summary,
        'bm25_bound_vector_upper_prefetch_unique_rows',
    )
    dimensions = int(dataset.get('vector_dim') or 0)
    if vector_summary.get('code_bytes_per_record'):
        dimensions = int(vector_summary['code_bytes_per_record'])
    current_row_bytes = dimensions + 4 if dimensions > 0 else None
    projection_payload_bytes = int(
        projection.get('projection_payload_bytes') or 0
    )
    current_payload_bytes = (
        float(range_read_rows) * float(current_row_bytes)
        if isinstance(range_read_rows, int | float) and current_row_bytes
        else None
    )
    return {
        'case': case_name,
        'case_output': query_info.get('case_output'),
        'query_index': dataset.get('query_index', query_row.get('query_index')),
        'query_name': dataset.get('query_name'),
        'exact_match': bool(source_union.get('exact_match')),
        'full_oracle_exact_match': bool(
            source_union.get('full_oracle_exact_match')
        ),
        'tail_vector_upper_available': bool(vector_summary),
        'tail_vector_upper_bytes': vector_summary.get('bytes'),
        'tail_vector_upper_row_record_bytes': (
            vector_summary.get('row_record_bytes')
        ),
        'tail_vector_upper_storage_ratio': ratio(
            vector_summary.get('bytes'),
            query_payload.get('segment_artifacts', {}).get('segment_bytes'),
        ),
        'tail_rows_expected': metric(source_summary, 'bm25_bound_tail_rows'),
        'tail_rows_reconstructed': len(tail_rows),
        'tail_rows_sample': tail_rows[:16],
        'projection_requested_rows': int(
            projection.get('requested_row_count') or 0
        ),
        'projection_record_count': int(projection.get('record_count') or 0),
        'projection_payload_bytes': projection_payload_bytes,
        'projection_tail_overlap': len(projected_set & tail_set),
        'projection_tail_missing': len(tail_set - projected_set),
        'current_range_reads': range_reads,
        'current_range_read_rows': range_read_rows,
        'current_unique_rows': unique_rows,
        'current_row_bytes_estimate': current_row_bytes,
        'current_payload_bytes_estimate': current_payload_bytes,
        'row_read_gain': ratio(range_read_rows, projection.get('record_count')),
        'payload_byte_gain_estimate': ratio(
            current_payload_bytes,
            projection_payload_bytes,
        ),
        'stop_reason': source_summary.get('stop_reason'),
        'pressure_class': source_summary.get('pressure_class'),
        'segment_path': str(segment_path),
    }


def numeric_rows(rows: list[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, int | float):
            out.append(float(value))
    return out


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def reject_reason(
    row: dict[str, Any],
    min_row_gain: float,
    min_payload_byte_gain: float,
) -> str | None:
    if not row.get('exact_match'):
        return 'fallback_inexact_source_union'
    if not row.get('full_oracle_exact_match'):
        return 'fallback_inexact_full_oracle'
    if not row.get('tail_vector_upper_available'):
        return 'fallback_missing_bm25vu2'
    if row.get('projection_tail_missing') not in (0,):
        return 'fallback_missing_tail_rows'
    row_gain = row.get('row_read_gain')
    byte_gain = row.get('payload_byte_gain_estimate')
    if not isinstance(row_gain, int | float):
        return 'fallback_missing_row_gain'
    if row_gain < min_row_gain:
        return 'fallback_row_gain_below_threshold'
    if not isinstance(byte_gain, int | float):
        return 'fallback_missing_payload_gain'
    if byte_gain < min_payload_byte_gain:
        return 'fallback_payload_gain_below_threshold'
    return None


def summarize(
    rows: list[dict[str, Any]],
    min_row_gain: float,
    min_payload_byte_gain: float,
) -> dict[str, Any]:
    decisions = [
        reject_reason(row, min_row_gain, min_payload_byte_gain)
        for row in rows
    ]
    used = [row for row, decision in zip(rows, decisions) if decision is None]
    fallback = [
        row for row, decision in zip(rows, decisions) if decision is not None
    ]
    current_rows = sum(numeric_rows(rows, 'current_range_read_rows'))
    projection_rows = sum(numeric_rows(rows, 'projection_record_count'))
    current_bytes = sum(numeric_rows(rows, 'current_payload_bytes_estimate'))
    projection_bytes = sum(numeric_rows(rows, 'projection_payload_bytes'))
    return {
        'query_count': len(rows),
        'cases': sorted({
            str(row.get('case'))
            for row in rows
            if row.get('case') is not None
        }),
        'used_count': len(used),
        'fallback_count': len(fallback),
        'fallback_reasons': sorted({
            str(decision) for decision in decisions if decision is not None
        }),
        'all_exact': all(row.get('exact_match') for row in rows),
        'all_full_oracle_exact': all(
            row.get('full_oracle_exact_match') for row in rows
        ),
        'mean_tail_rows': mean(numeric_rows(rows, 'tail_rows_reconstructed')),
        'mean_projection_payload_bytes': mean(
            numeric_rows(rows, 'projection_payload_bytes')
        ),
        'mean_row_read_gain': mean(numeric_rows(rows, 'row_read_gain')),
        'mean_payload_byte_gain_estimate': mean(
            numeric_rows(rows, 'payload_byte_gain_estimate')
        ),
        'total_row_read_gain': ratio(current_rows, projection_rows),
        'total_payload_byte_gain_estimate': ratio(
            current_bytes,
            projection_bytes,
        ),
        'decision': (
            'tail_vector_upper_probe_candidate_pass'
            if used and not fallback else
            'tail_vector_upper_probe_mixed_fallback'
            if used else
            'tail_vector_upper_probe_not_ready'
        ),
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.3f}'
    if value is None:
        return 'n/a'
    return str(value)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# BM25v Tail Vector-Upper Probe',
        '',
        'This diagnostic validates `BM25VU2`: a direct row projection of '
        'quantized vector codes plus error radii. Unlike `BM25VU1`, this '
        'payload can compute the query-dependent vector upper bound.',
        '',
        f"- Source outputs: `{', '.join(payload['source_outputs'])}`",
        f"- Decision: `{summary['decision']}`",
        f"- Used / fallback: `{summary['used_count']}` / "
        f"`{summary['fallback_count']}`",
        '- Total row-read gain: '
        f"`{fmt(summary['total_row_read_gain'])}x`",
        '- Total vector payload-byte gain estimate: '
        f"`{fmt(summary['total_payload_byte_gain_estimate'])}x`",
        '',
        '| Case | Query | Exact | Tail rows | Current rows | VU2 rows | '
        'Current bytes | VU2 bytes | Row gain | Byte gain | Missing |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for row in payload['queries']:
        lines.append(
            '| {case} | {query} | {exact} | {tail} | {current_rows} | '
            '{vu2_rows} | {current_bytes} | {vu2_bytes} | {row_gain} | '
            '{byte_gain} | {missing} |'.format(
                case=row.get('case') or 'n/a',
                query=row.get('query_index'),
                exact='yes' if row.get('exact_match') else 'no',
                tail=fmt(row.get('tail_rows_reconstructed')),
                current_rows=fmt(row.get('current_range_read_rows')),
                vu2_rows=fmt(row.get('projection_record_count')),
                current_bytes=fmt(row.get('current_payload_bytes_estimate')),
                vu2_bytes=fmt(row.get('projection_payload_bytes')),
                row_gain=fmt(row.get('row_read_gain')),
                byte_gain=fmt(row.get('payload_byte_gain_estimate')),
                missing=fmt(row.get('projection_tail_missing')),
            )
        )
    lines.extend([
        '',
        'Interpretation: a pass means the direct vector-upper source can cover '
        'the same reconstructed BM25 tail rows and avoid current range '
        'overread. This remains diagnostic until a guarded PostgreSQL '
        'scheduler path can select it and fall back to the existing exact path.',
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
        'summary': summarize(
            rows,
            args.min_row_gain,
            args.min_payload_byte_gain,
        ),
    }
    write_json(args.output, payload)
    write_report(args.report, payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
