#!/usr/bin/env python3
"""Compare BM25VT1 C projections with source-union tail telemetry."""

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
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_tail_compact_diag')

sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_bm25v_oracle as oracle  # noqa: E402
import benchmark_bm25v_postgres_segment as pgseg  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Analyze BM25VT1 C projection fanout for a kept '
            'source-union sweep output.'
        ),
    )
    parser.add_argument('--source-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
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
    binary = args.build_dir / 'bm25v_tail_compact_diag'
    source = REPO_ROOT / 'scripts' / 'bm25v_tail_compact_diag.c'
    command = [
        args.cc,
        *args.cflags.split(),
        str(source),
        '-o',
        str(binary),
        '-lm',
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
            'tail compact diagnostic build failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    return binary


def namespace_from_parameters(
    parameters: dict[str, Any],
) -> argparse.Namespace:
    required_defaults = {
        'dataset_mode': 'fixture-jsonl',
        'docs': 10000,
        'query_limit': 25,
        'k': 10,
        'levels': oracle.DEFAULT_QUANTIZED_VECTOR_LEVELS,
        'generation_delta_docs': 0,
        'segment_block_size': 256,
        'segment_partition_mode': 'sequential',
        'shard_forest_metadata': True,
        'shard_forest_source': 'vector-hivf',
        'shard_selector_config': '32x3x8',
        'shard_hivf_config': '32x3x512',
        'shard_forest_iterations': 1,
        'shard_hivf_qbox': False,
        'index_fused_diagnostic': False,
        'index_source_union_diagnostic': True,
        'index_source_union_pq_subvectors': 16,
        'index_source_union_pq_centroids': 256,
        'index_source_union_pq_iterations': 5,
        'index_source_union_full_vector_rerank': True,
        'index_query_label_scheduler': False,
        'field_term_layout_mode': 'global',
        'term_shards': 256,
        'term_family_buckets': 32,
        'query_label_boost': 1.0,
        'label_value_weight': 1.0,
        'label_query_weight': 1.0,
        'label_tightness_weight': 1.0,
    }
    payload = dict(required_defaults)
    payload.update(parameters)
    if isinstance(payload.get('shard_selector_config'), str):
        payload['shard_selector_config'] = pgseg.hivf.parse_config(
            payload['shard_selector_config'],
        )
    if isinstance(payload.get('shard_hivf_config'), str):
        payload['shard_hivf_config'] = pgseg.hivf.parse_config(
            payload['shard_hivf_config'],
        )
    return argparse.Namespace(**payload)


def load_reconstruction_context(
    query_payload: dict[str, Any],
    fixture_docs: Path | None,
    fixture_queries: Path | None,
) -> dict[str, Any] | None:
    if fixture_docs is None or fixture_queries is None:
        return None
    parameters = query_payload.get('parameters') or {}
    if not isinstance(parameters, dict):
        return None
    args = namespace_from_parameters(parameters)
    documents, queries, _dataset_name = oracle.load_fixture_jsonl(
        fixture_docs,
        fixture_queries,
        int(args.docs),
        int(args.query_limit),
        int(args.k),
    )
    query_index = int(parameters.get('query_index') or 0)
    query_spec = queries[query_index]
    partitioned = pgseg.partition_documents(documents, args)
    generation = pgseg.build_compacted_generation(partitioned, args)
    records = list(generation.base_index.records)
    shard_forest = pgseg.optional_shard_forest_metadata(
        generation,
        args,
        queries,
        query_spec,
    )
    ordered_records = [records[index] for index in shard_forest.record_order]
    stats = oracle.build_bm25_stats([record.doc for record in ordered_records])
    return {
        'query': query_spec,
        'records': ordered_records,
        'stats': stats,
    }


def reconstruct_bm25_tail_window(
    context: dict[str, Any] | None,
    source_summary: dict[str, Any],
) -> dict[str, Any] | None:
    if context is None:
        return None
    old_count = metric(source_summary, 'bm25_candidate_count')
    new_count = metric(source_summary, 'bm25_order_count')
    if not isinstance(old_count, int | float) or not isinstance(
        new_count,
        int | float,
    ):
        return None
    old_count = int(old_count)
    new_count = int(new_count)
    if new_count <= old_count:
        return {
            'old_count': old_count,
            'new_count': new_count,
            'rows': [],
            'row_count': 0,
        }
    query = context['query']
    stats = context['stats']
    rows: list[tuple[float, int, int]] = []
    for row, record in enumerate(context['records']):
        bm25_score, _title, _body = oracle.bm25_components(
            record.doc,
            query,
            stats,
        )
        if bm25_score > 0.0:
            rows.append((bm25_score, record.doc.doc_id, row))
    rows.sort(key=lambda item: (-item[0], item[1]))
    tail_rows = [row for _score, _doc_id, row in rows[old_count:new_count]]
    return {
        'old_count': old_count,
        'new_count': new_count,
        'rows': tail_rows,
        'row_count': len(tail_rows),
    }


def run_projection(
    binary: Path,
    segment_path: Path,
    query_labels: list[str],
    tail_rows: list[int] | None = None,
) -> dict[str, Any]:
    if not query_labels:
        return {
            'requested_label_count': 0,
            'matched_label_count': 0,
            'row_count': 0,
            'rows': [],
        }
    label_csv = ','.join(query_labels)
    command = [str(binary), str(segment_path), label_csv]
    if tail_rows is not None:
        command.append(','.join(str(row) for row in tail_rows))
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f'BM25VT1 projection failed for {segment_path}\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    payload = json.loads(completed.stdout)
    projection = payload.get('projection')
    if not isinstance(projection, dict):
        raise ValueError('diagnostic output does not contain projection')
    projection['_segment_block_rows'] = payload.get('block_rows')
    projection['_segment_row_count'] = payload.get('row_count')
    return projection


def ratio(
    numerator: int | float | None,
    denominator: int | float | None,
) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def metric(source_summary: dict[str, Any], key: str) -> int | float | None:
    value = source_summary.get(key)
    if isinstance(value, int | float):
        return value
    return None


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


def analyze_query(
    binary: Path,
    row: dict[str, Any],
    fixture_docs: Path | None,
    fixture_queries: Path | None,
) -> dict[str, Any]:
    query_payload = load_query_payload(row)
    dataset = query_payload.get('dataset') or {}
    artifacts = query_payload.get('segment_artifacts') or {}
    sql = query_payload.get('sql') or {}
    source_union = sql.get('index_source_union_diagnostic') or {}
    source_summary = source_union.get('source_summary') or {}
    query_labels = dataset.get('query_labels') or []
    segment_path_value = artifacts.get('segment_path')

    if not isinstance(query_labels, list):
        raise ValueError('query_labels must be a list')
    if not isinstance(segment_path_value, str):
        raise ValueError(
            'segment artifact is missing; rerun the sweep with '
            '--keep-query-outputs after this branch revision'
        )
    segment_path = Path(segment_path_value)
    if not segment_path.exists():
        raise FileNotFoundError(segment_path)

    tail_rows = metric(source_summary, 'bm25_bound_tail_rows')
    prefetch_rows = metric(
        source_summary,
        'bm25_bound_vector_upper_prefetch_rows',
    )
    range_reads = metric(
        source_summary,
        'bm25_bound_vector_upper_prefetch_range_reads',
    )
    field_term_rows = metric(
        source_summary,
        'bm25_bound_vector_upper_prefetch_field_term_rows',
    )
    reconstruction_context = load_reconstruction_context(
        query_payload,
        fixture_docs,
        fixture_queries,
    )
    tail_window = reconstruct_bm25_tail_window(
        reconstruction_context,
        source_summary,
    )
    projection = run_projection(
        binary,
        segment_path,
        [str(x) for x in query_labels],
        (
            [int(row) for row in tail_window['rows']]
            if tail_window is not None else None
        ),
    )
    rows = projection.get('rows') or []
    projected_rows = int(projection.get('row_count') or 0)
    filtered_projection = projection.get('filtered_projection') or {}
    projection_row_set = {int(row) for row in rows}
    tail_row_set = (
        set(int(row) for row in tail_window['rows'])
        if tail_window is not None else set()
    )
    tail_overlap = len(projection_row_set & tail_row_set)
    tail_missing = len(tail_row_set - projection_row_set)
    tail_extra = len(projection_row_set - tail_row_set)
    filtered_rows = metric(filtered_projection, 'row_count')
    filtered_blocks = metric(filtered_projection, 'block_count')
    filtered_block_refs = metric(filtered_projection, 'block_ref_count')
    block_rows = projection.get('_segment_block_rows')

    return {
        'query_index': dataset.get('query_index', row.get('query_index')),
        'query_name': dataset.get('query_name'),
        'exact_match': bool(source_union.get('exact_match')),
        'full_oracle_exact_match': bool(
            source_union.get('full_oracle_exact_match')
        ),
        'stop_reason': source_summary.get('stop_reason'),
        'pressure_class': source_summary.get('pressure_class'),
        'exact_score_evaluations': metric(
            source_summary,
            'exact_score_evaluations',
        ),
        'tail_rows': tail_rows,
        'prefetch_rows': prefetch_rows,
        'range_reads': range_reads,
        'field_term_rows': field_term_rows,
        'query_label_count': len(query_labels),
        'projection_requested_labels': int(
            projection.get('requested_label_count') or 0
        ),
        'projection_matched_labels': int(
            projection.get('matched_label_count') or 0
        ),
        'projection_rows': projected_rows,
        'projection_rows_sample': rows[:16],
        'projection_to_tail_ratio': ratio(projected_rows, tail_rows),
        'projection_to_prefetch_ratio': ratio(projected_rows, prefetch_rows),
        'projection_to_range_read_ratio': ratio(projected_rows, range_reads),
        'projection_to_field_term_ratio': ratio(projected_rows, field_term_rows),
        'reconstructed_tail_window': (
            {
                'old_count': tail_window['old_count'],
                'new_count': tail_window['new_count'],
                'row_count': tail_window['row_count'],
                'row_sample': tail_window['rows'][:16],
                'projection_overlap': tail_overlap,
                'projection_missing': tail_missing,
                'projection_extra': tail_extra,
                'filtered_projection_rows': filtered_rows,
                'filtered_projection_blocks': filtered_blocks,
                'filtered_projection_block_refs': filtered_block_refs,
                'filtered_projection_block_rows': block_rows,
                'filtered_projection_to_tail_ratio': ratio(
                    filtered_rows,
                    tail_window['row_count'],
                ),
                'filtered_block_to_tail_ratio': ratio(
                    filtered_blocks,
                    tail_window['row_count'],
                ),
                'filtered_block_ref_to_tail_ratio': ratio(
                    filtered_block_refs,
                    tail_window['row_count'],
                ),
                'projection_tail_recall': ratio(
                    tail_overlap,
                    tail_window['row_count'],
                ),
            }
            if tail_window is not None else None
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


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'query_count': len(rows),
        'all_exact': all(row.get('exact_match') for row in rows),
        'all_full_oracle_exact': all(
            row.get('full_oracle_exact_match') for row in rows
        ),
        'mean_tail_rows': mean(numeric_rows(rows, 'tail_rows')),
        'mean_prefetch_rows': mean(numeric_rows(rows, 'prefetch_rows')),
        'mean_projection_rows': mean(numeric_rows(rows, 'projection_rows')),
        'mean_projection_to_tail_ratio': mean(
            numeric_rows(rows, 'projection_to_tail_ratio')
        ),
        'mean_projection_to_prefetch_ratio': mean(
            numeric_rows(rows, 'projection_to_prefetch_ratio')
        ),
        'decision': projection_decision(rows),
    }


def projection_decision(rows: list[dict[str, Any]]) -> str:
    ratios = numeric_rows(rows, 'projection_to_tail_ratio')
    if not ratios:
        return 'needs_tail_row_export'
    if max(ratios) > 8.0:
        return 'full_label_projection_too_broad'
    if max(ratios) > 3.0:
        return 'needs_tail_window_filter'
    return 'candidate_for_guarded_scheduler_probe'


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.3f}'
    if value is None:
        return 'n/a'
    return str(value)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# BM25v Tail-Compact Projection Analysis',
        '',
        f"- Source output: `{payload['source_output']}`",
        f"- Decision: `{payload['summary']['decision']}`",
        '',
        '| Query | Exact | Tail rows | Projection rows | Projection/tail | '
        'Projection/prefetch | Tail recall | Filtered refs | Stop reason |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['queries']:
        tail_window = row.get('reconstructed_tail_window') or {}
        lines.append(
            '| {query} | {exact} | {tail} | {projection} | {tail_ratio} | '
            '{prefetch_ratio} | {tail_recall} | {blocks} | `{stop}` |'.format(
                query=row.get('query_index'),
                exact='yes' if row.get('exact_match') else 'no',
                tail=fmt(row.get('tail_rows')),
                projection=fmt(row.get('projection_rows')),
                tail_ratio=fmt(row.get('projection_to_tail_ratio')),
                prefetch_ratio=fmt(row.get('projection_to_prefetch_ratio')),
                tail_recall=fmt(tail_window.get('projection_tail_recall')),
                blocks=fmt(
                    tail_window.get('filtered_projection_block_refs')
                ),
                stop=row.get('stop_reason') or 'n/a',
            )
        )
    lines.extend([
        '',
        'This analyzer intentionally does not change scheduler behavior. A '
        'large full-label projection means the next step needs a tail-window '
        'filter or explicit tail-row export before `BM25VT1` can be tested as '
        'a guarded source.',
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    source_payload = read_json(args.source_output)
    query_rows = source_payload.get('queries') or []
    if not isinstance(query_rows, list) or not query_rows:
        raise ValueError('--source-output does not contain query rows')
    binary = compile_diag(args)
    rows = [
        analyze_query(
            binary,
            row,
            args.fixture_docs,
            args.fixture_queries,
        )
        for row in query_rows
    ]
    payload = {
        'source_output': str(args.source_output),
        'queries': rows,
        'summary': summarize(rows),
    }
    write_json(args.output, payload)
    write_report(args.report, payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
