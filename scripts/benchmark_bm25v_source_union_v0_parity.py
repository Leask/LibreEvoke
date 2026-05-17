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
import json
import math
import statistics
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
    parser.add_argument('--datasets', default='scifact')
    parser.add_argument('--docs-limit', type=int, default=1000)
    parser.add_argument('--query-limit', type=int, default=5)
    parser.add_argument('--top-k', type=int, default=10)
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
        '--admin-dsn',
        default='dbname=postgres',
        help='Admin DSN passed to benchmark_bm25v_postgres_segment.py.',
    )
    parser.add_argument(
        '--database-prefix',
        default='psql_bm25s_bm25v_su_v0',
        help='Prefix for isolated benchmark databases.',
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
        '--keep-work-root',
        action='store_true',
        help='Keep temporary work root when --work-root is omitted.',
    )
    parser.add_argument(
        '--allow-mismatch',
        action='store_true',
        help=(
            'Write the report but return success even if C/Python parity '
            'does not pass. Default treats this script as a gate.'
        ),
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


def run_checked(command: list[str]) -> None:
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout)
        sys.stderr.write(completed.stderr)
        raise RuntimeError(
            f'command failed with exit code {completed.returncode}: '
            f'{command!r}'
        )


def export_fixture(args: argparse.Namespace, work_root: Path) -> Path:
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


def source_prefix_count(
    top_k: int,
    multiplier: float,
    source_size: int,
) -> int:
    return min(
        int(math.ceil(top_k * max(multiplier, 1.0))),
        source_size,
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
    exact_doc_ids = [hit.doc_id for hit in exact.all_hits[:args.top_k]]
    hits_by_doc_id = {hit.doc_id: hit for hit in exact.all_hits}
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
    run_checked(command)
    return json.loads(output_path.read_text(encoding='utf-8'))


def overlap(left: list[int], right: list[int]) -> float:
    if not left or not right:
        return 0.0
    return len(set(left) & set(right)) / float(min(len(left), len(right)))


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
    c_source = (
        c_payload.get('sql', {})
        .get('index_source_union_diagnostic') or {}
    )
    c_summary = c_source.get('source_summary') or {}
    c_doc_ids = [int(doc_id) for doc_id in c_source.get('doc_ids') or []]
    exact_doc_ids = [
        int(doc_id)
        for doc_id in python_payload.get('exact_doc_ids') or []
    ]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        'dataset': dataset,
        'query_index': query_index,
        'query_name': python_payload['query_name'],
        'elapsed_ms': elapsed_ms,
        'success': bool(c_payload.get('success')),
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
            'overlap_c_vs_python': overlap(c_doc_ids, python_doc_ids),
            'overlap_c_vs_exact': overlap(c_doc_ids, exact_doc_ids),
            'python_candidate_count': (
                python_payload['source_summary']['candidate_count']
            ),
            'c_union_candidate_count': c_summary.get('union_candidate_count'),
            'c_exact_rerank_count': c_summary.get('exact_rerank_count'),
            'c_stop_reason': c_summary.get('stop_reason'),
            'c_vector_multiplier': c_summary.get('final_vector_multiplier'),
            'c_bm25_multiplier': c_summary.get('final_bm25_multiplier'),
        },
    }


def average(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.fmean(values))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        'queries': len(rows),
        'success_count': sum(1 for row in rows if row.get('success')),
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
        'mean_overlap_c_vs_python': average([
            float(row['parity']['overlap_c_vs_python'])
            for row in rows
        ]),
        'mean_overlap_c_vs_exact': average([
            float(row['parity']['overlap_c_vs_exact'])
            for row in rows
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
        summary['all_c_python_exact'] and
        summary['all_c_exact_fused']
    )
    return summary


def run(args: argparse.Namespace, work_root: Path) -> dict[str, Any]:
    export_root = export_fixture(args, work_root)
    output_dir = work_root / 'query-results'
    output_dir.mkdir(parents=True, exist_ok=True)
    query_indices = parse_query_indices(args.query_indices, args.query_limit)
    rows: list[dict[str, Any]] = []
    for dataset in split_csv(args.datasets):
        fixture_dir = export_root / fixture_name(dataset)
        docs_path = fixture_dir / 'docs.jsonl'
        queries_path = fixture_dir / 'queries.jsonl'
        for query_index in query_indices:
            print(
                json.dumps({
                    'event': 'source_union_v0_query_start',
                    'dataset': dataset,
                    'query_index': query_index,
                }),
                flush=True,
            )
            row = evaluate_query(
                dataset,
                docs_path,
                queries_path,
                query_index,
                output_dir,
                args,
            )
            rows.append(row)
            print(
                json.dumps({
                    'event': 'source_union_v0_query_done',
                    'dataset': dataset,
                    'query_index': query_index,
                    'c_matches_python': (
                        row['parity']['c_matches_python_source_union']
                    ),
                    'c_matches_exact': row['parity']['c_matches_exact_fused'],
                    'overlap_c_vs_python': (
                        row['parity']['overlap_c_vs_python']
                    ),
                }),
                flush=True,
            )
    return {
        'created_at_unix': time.time(),
        'parameters': {
            'dsn': args.dsn,
            'schema': args.schema,
            'datasets': split_csv(args.datasets),
            'docs_limit': args.docs_limit,
            'query_limit': args.query_limit,
            'top_k': args.top_k,
            'query_indices': query_indices,
            'scheduler': args.scheduler,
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
        },
        'work_root': str(work_root),
        'summary': summarize(rows),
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
