#!/usr/bin/env python3
"""Measure BM25VP1 ADC ordering signal inside threatened BM25 tails."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

import analyze_bm25v_tail_compact_projection as tail
import benchmark_bm25v_oracle as oracle


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_vector_pq_diag')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Analyze whether BM25VP1 PQ ADC is useful for ordering rows '
            'inside source-aware threatened BM25 tails.'
        ),
    )
    parser.add_argument(
        '--source-output',
        type=Path,
        action='append',
        required=True,
    )
    parser.add_argument('--fixture-docs', type=Path, required=True)
    parser.add_argument('--fixture-queries', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--k', type=int, default=10)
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
    binary = args.build_dir / 'bm25v_vector_pq_diag'
    source = REPO_ROOT / 'scripts' / 'bm25v_vector_pq_diag.c'
    completed = subprocess.run(
        [
            args.cc,
            *args.cflags.split(),
            str(source),
            '-o',
            str(binary),
            '-lm',
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            'vector PQ diagnostic build failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    return binary


def load_query_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        payload = read_json(path)
        query_rows = payload.get('queries') or []
        if not isinstance(query_rows, list):
            raise ValueError(f'{path} does not contain query rows')
        rows.extend(query_rows)
    if not rows:
        raise ValueError('no query rows found')
    return rows


def run_pq_probe(
    binary: Path,
    segment_path: Path,
    query_vector: tuple[float, ...],
    k: int,
    rows: list[int],
) -> dict[str, Any]:
    query_csv = ','.join(str(value) for value in query_vector)
    row_csv = ','.join(str(row) for row in rows)
    completed = subprocess.run(
        [str(binary), str(segment_path), query_csv, str(k), row_csv],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f'BM25VP1 row probe failed for {segment_path}\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    payload = json.loads(completed.stdout)
    if not isinstance(payload, dict):
        raise ValueError('BM25VP1 diagnostic returned non-object JSON')
    return payload


def rank_map(rows: list[tuple[int, float, int]]) -> dict[int, int]:
    ordered = sorted(rows, key=lambda item: (item[1], item[2]))
    return {row: index + 1 for index, (row, _score, _doc_id) in enumerate(ordered)}


def spearman_rank(
    left: dict[int, int],
    right: dict[int, int],
) -> float | None:
    keys = sorted(set(left) & set(right))
    count = len(keys)
    if count < 2:
        return None
    squared_delta = sum((left[key] - right[key]) ** 2 for key in keys)
    return 1.0 - (6.0 * squared_delta) / (count * (count * count - 1))


def mean_abs_rank_delta(
    left: dict[int, int],
    right: dict[int, int],
) -> float | None:
    deltas = [
        abs(left[key] - right[key])
        for key in sorted(set(left) & set(right))
    ]
    return statistics.fmean(deltas) if deltas else None


def top_fraction_recall(
    exact_rank: dict[int, int],
    pq_rank: dict[int, int],
    fraction: float,
) -> float | None:
    if not exact_rank:
        return None
    limit = max(1, int(round(len(exact_rank) * fraction)))
    exact_top = {row for row, rank in exact_rank.items() if rank <= limit}
    pq_top = {row for row, rank in pq_rank.items() if rank <= limit}
    return len(exact_top & pq_top) / len(exact_top)


def first_exact_rank_in_pq(
    exact_rank: dict[int, int],
    pq_rank: dict[int, int],
    exact_limit: int,
) -> int | None:
    rows = [row for row, rank in exact_rank.items() if rank <= exact_limit]
    ranks = [pq_rank[row] for row in rows if row in pq_rank]
    return min(ranks) if ranks else None


def numeric(value: Any) -> int | float | None:
    return value if isinstance(value, int | float) else None


def query_metric(query_payload: dict[str, Any], key: str) -> int | float | None:
    source = (
        (query_payload.get('sql') or {})
        .get('index_source_union_diagnostic') or {}
    )
    return numeric((source.get('source_summary') or {}).get(key))


def segment_summary(query_payload: dict[str, Any]) -> dict[str, Any]:
    summary = (query_payload.get('sql') or {}).get('segment_summary') or {}
    if not isinstance(summary, dict):
        return {}
    return summary


def analyze_query(
    binary: Path,
    row: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    query_payload = tail.load_query_payload(row)
    context = tail.load_reconstruction_context(
        query_payload,
        args.fixture_docs,
        args.fixture_queries,
    )
    source = (
        (query_payload.get('sql') or {})
        .get('index_source_union_diagnostic') or {}
    )
    source_summary = source.get('source_summary') or {}
    tail_window = tail.reconstruct_bm25_tail_window(context, source_summary)
    if context is None or tail_window is None:
        raise ValueError('tail reconstruction requires fixture inputs')
    artifacts = query_payload.get('segment_artifacts') or {}
    segment_path_value = artifacts.get('segment_path')
    if not isinstance(segment_path_value, str):
        raise ValueError('missing segment artifact path')
    segment_path = Path(segment_path_value)
    rows = [int(row) for row in tail_window['rows']]
    query = context['query']
    records = context['records']
    pq_payload = run_pq_probe(
        binary,
        segment_path,
        query.query_vector,
        args.k,
        rows,
    )
    pq_distances = {
        int(item['row']): float(item['distance'])
        for item in pq_payload.get('row_distances') or []
    }
    exact_rows: list[tuple[int, float, int]] = []
    pq_rows: list[tuple[int, float, int]] = []
    for row_id in rows:
        record = records[row_id]
        exact_distance = oracle.vector_raw_value(
            record.doc.vector,
            query.query_vector,
            'l2',
        )
        exact_rows.append((row_id, float(exact_distance), record.doc.doc_id))
        pq_rows.append((
            row_id,
            float(pq_distances[row_id]),
            record.doc.doc_id,
        ))
    exact_rank = rank_map(exact_rows)
    pq_rank = rank_map(pq_rows)
    summary = segment_summary(query_payload)
    pq_meta = (
        (summary.get('shard_forest_metadata') or {})
        .get('vector_pq_metadata') or {}
    )
    codes_per_row = int(pq_meta.get('codes_bytes_per_row') or 0)
    prefetch_rows = query_metric(
        query_payload,
        'bm25_bound_vector_upper_prefetch_unique_rows',
    )
    code_bytes_per_record = int(summary.get('code_bytes_per_record') or 0)
    scalar_prefetch_bytes = (
        int(prefetch_rows) * code_bytes_per_record
        if isinstance(prefetch_rows, int | float) else None
    )
    pq_tail_bytes = len(rows) * codes_per_row if codes_per_row else None
    top_quarter_recall = top_fraction_recall(exact_rank, pq_rank, 0.25)
    top_half_recall = top_fraction_recall(exact_rank, pq_rank, 0.5)
    return {
        'query_index': row.get('query_index'),
        'query_name': row.get('query_name'),
        'exact_match': bool(source.get('exact_match')),
        'full_oracle_exact_match': bool(source.get('full_oracle_exact_match')),
        'stop_reason': source_summary.get('stop_reason'),
        'tail_row_count': len(rows),
        'tail_rows_sample': rows[:16],
        'pq_rows_returned': len(pq_distances),
        'pq_codes_bytes_per_row': codes_per_row,
        'pq_tail_code_bytes': pq_tail_bytes,
        'scalar_prefetch_bytes': scalar_prefetch_bytes,
        'byte_reduction_vs_scalar_prefetch': (
            scalar_prefetch_bytes / pq_tail_bytes
            if scalar_prefetch_bytes and pq_tail_bytes else None
        ),
        'current_prefetch_unique_rows': prefetch_rows,
        'current_prefetch_range_reads': query_metric(
            query_payload,
            'bm25_bound_vector_upper_prefetch_range_reads',
        ),
        'current_exact_score_evaluations': query_metric(
            query_payload,
            'exact_score_evaluations',
        ),
        'spearman_exact_vector_vs_pq_adc': spearman_rank(
            exact_rank,
            pq_rank,
        ),
        'mean_abs_rank_delta': mean_abs_rank_delta(exact_rank, pq_rank),
        'top_quarter_exact_vector_recall_by_pq': top_quarter_recall,
        'top_half_exact_vector_recall_by_pq': top_half_recall,
        'best_exact_vector_row_rank_in_pq': first_exact_rank_in_pq(
            exact_rank,
            pq_rank,
            1,
        ),
        'top_quarter_best_rank_in_pq': first_exact_rank_in_pq(
            exact_rank,
            pq_rank,
            max(1, int(round(len(rows) * 0.25))),
        ),
        'pq_top_rows_sample': [
            row_id
            for row_id, _distance, _doc_id in sorted(
                pq_rows,
                key=lambda item: (item[1], item[2]),
            )[:16]
        ],
        'exact_vector_top_rows_sample': [
            row_id
            for row_id, _distance, _doc_id in sorted(
                exact_rows,
                key=lambda item: (item[1], item[2]),
            )[:16]
        ],
    }


def values(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [
        float(row[key])
        for row in rows
        if isinstance(row.get(key), int | float)
    ]


def mean(rows: list[dict[str, Any]], key: str) -> float | None:
    items = values(rows, key)
    return statistics.fmean(items) if items else None


def decision(rows: list[dict[str, Any]]) -> str:
    spearman = values(rows, 'spearman_exact_vector_vs_pq_adc')
    top_quarter = values(rows, 'top_quarter_exact_vector_recall_by_pq')
    if not spearman or not top_quarter:
        return 'insufficient_tail_pq_signal'
    if min(spearman) >= 0.6 and min(top_quarter) >= 0.5:
        return 'candidate_for_pq_tail_prioritization'
    if statistics.fmean(spearman) >= 0.35 and statistics.fmean(top_quarter) >= 0.4:
        return 'mixed_tail_pq_signal'
    return 'reject_pq_tail_prioritization'


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.3f}'
    if value is None:
        return 'n/a'
    return str(value)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# BM25v Tail PQ Probe Analysis',
        '',
        f"- Decision: `{payload['summary']['decision']}`",
        '',
        '| Query | Tail rows | Spearman | Top 25% recall | '
        'Best exact rank in PQ | PQ bytes | Byte reduction | Stop reason |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['queries']:
        lines.append(
            '| {query} | {tail} | {spearman} | {recall} | {best_rank} | '
            '{pq_bytes} | {byte_reduction} | `{stop}` |'.format(
                query=row.get('query_index'),
                tail=fmt(row.get('tail_row_count')),
                spearman=fmt(row.get('spearman_exact_vector_vs_pq_adc')),
                recall=fmt(row.get('top_quarter_exact_vector_recall_by_pq')),
                best_rank=fmt(row.get('best_exact_vector_row_rank_in_pq')),
                pq_bytes=fmt(row.get('pq_tail_code_bytes')),
                byte_reduction=fmt(
                    row.get('byte_reduction_vs_scalar_prefetch')
                ),
                stop=row.get('stop_reason') or 'n/a',
            )
        )
    lines.extend([
        '',
        'This is a diagnostic-only probe. It measures whether BM25VP1 ADC can '
        'prioritize exact vector checks inside an already threatened BM25 tail. '
        'It must not be used as a correctness certificate because PQ ADC is not '
        'a conservative fused-score bound.',
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    binary = compile_diag(args)
    rows = [
        analyze_query(binary, row, args)
        for row in load_query_rows(args.source_output)
    ]
    payload = {
        'source_outputs': [str(path) for path in args.source_output],
        'queries': rows,
        'summary': {
            'query_count': len(rows),
            'all_exact': all(row.get('exact_match') for row in rows),
            'all_full_oracle_exact': all(
                row.get('full_oracle_exact_match') for row in rows
            ),
            'mean_spearman_exact_vector_vs_pq_adc': mean(
                rows,
                'spearman_exact_vector_vs_pq_adc',
            ),
            'mean_top_quarter_exact_vector_recall_by_pq': mean(
                rows,
                'top_quarter_exact_vector_recall_by_pq',
            ),
            'mean_byte_reduction_vs_scalar_prefetch': mean(
                rows,
                'byte_reduction_vs_scalar_prefetch',
            ),
            'decision': decision(rows),
        },
    }
    write_json(args.output, payload)
    write_report(args.report, payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
