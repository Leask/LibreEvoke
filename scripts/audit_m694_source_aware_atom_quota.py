#!/usr/bin/env python3
"""Audit source-aware atom quota admission for M694.

M693 found that teacher-positive docs contain all M691 recall target atoms, but
mixed atom ranking truncates most of them away. M694 tests whether a simple
per-source quota interface can preserve those atoms before training another
compiler.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m683_support_safe_boundary_crossing import grouped_teacher_events
from audit_m683_support_safe_boundary_crossing import select_query_events
from audit_m693_retrieval_teacher_atom_source_coverage import DEFAULT_OUTPUT_ROOT as M693_ROOT
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from audit_m693_retrieval_teacher_atom_source_coverage import target_oracle_rows
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m684_query_local_safe_selector import query_ids_for_dataset
from train_m684_query_local_safe_selector import split_for_query
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m686_atom_delta_compiler import DEFAULT_TEACHER_EVENTS
from train_m686_atom_delta_compiler import atom_candidate_rows
from train_m686_atom_delta_compiler import query_map_for_dataset
from train_m686_atom_delta_compiler import target_atoms_for_oracle
from train_m692_recall_bearing_atom_proposal import DEFAULT_M691_SUMMARY
from train_m692_recall_bearing_atom_proposal import load_m691_oracle_rows


DEFAULT_OUTPUT_ROOT = Path('runs/m694_source_aware_atom_quota_v1')

QUOTA_MODES: dict[str, dict[str, int]] = {
    'mixed_current_teacher_top96': {
        'current_plus_teacher_positive': 96,
    },
    'quota_current_teacher_48': {
        'current_tail': 48,
        'teacher_positive_only': 48,
    },
    'quota_current_teacher_32': {
        'current_tail': 32,
        'teacher_positive_only': 32,
    },
    'quota_inference_heads_24': {
        'current_tail': 24,
        'current_plus_bm25_head': 24,
        'current_plus_p1_head': 24,
        'current_plus_fused_head': 24,
    },
    'quota_bm25_teacher_48': {
        'current_tail': 48,
        'current_plus_bm25_teacher': 48,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M694 source-aware atom quota admission.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--m691-summary', type=Path, default=DEFAULT_M691_SUMMARY)
    parser.add_argument('--m691-mode', default='all')
    parser.add_argument('--teacher-events', type=Path, default=DEFAULT_TEACHER_EVENTS)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--metric-tolerance', type=float, default=1.0e-12)
    parser.add_argument('--top95-floor', type=float, default=0.997)
    parser.add_argument('--split-buckets', type=int, default=5)
    parser.add_argument('--holdout-bucket', type=int, default=0)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-events-per-query', type=int, default=6)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=96)
    parser.add_argument('--bm25-head-size', type=int, default=64)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def atoms_for_pool(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    pool: list[dict[str, Any]],
    query: Any,
    quota: int,
) -> set[int]:
    local_args = copy.copy(args)
    local_args.max_atom_candidates_per_query = quota
    rows = atom_candidate_rows(
        args=local_args,
        boundary=boundary,
        doc_atoms=doc_atoms,
        pool=pool,
        query=query,
    )
    return {int(row['atom_id']) for row in rows}


def quota_atoms(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    mode: dict[str, int],
    pools: dict[str, list[dict[str, Any]]],
    query: Any,
) -> set[int]:
    atoms: set[int] = set()
    for source, quota in mode.items():
        atoms.update(atoms_for_pool(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            pool=pools[source],
            query=query,
            quota=quota,
        ))
    return atoms


def add_counts(
    counter: Counter[str],
    *,
    mode: str,
    target_atoms: set[int],
    visible_atoms: set[int],
) -> None:
    hits = len(target_atoms & visible_atoms)
    counter[f'{mode}.rows'] += 1
    counter[f'{mode}.target_atoms'] += len(target_atoms)
    counter[f'{mode}.visible_target_atoms'] += hits
    counter[f'{mode}.any_hit_rows'] += int(hits > 0)
    counter[f'{mode}.full_hit_rows'] += int(hits == len(target_atoms))


def share(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def summarize(counter: Counter[str], mode: str) -> dict[str, Any]:
    rows = int(counter[f'{mode}.rows'])
    target_atoms = int(counter[f'{mode}.target_atoms'])
    visible_atoms = int(counter[f'{mode}.visible_target_atoms'])
    return {
        'any_hit_rows': int(counter[f'{mode}.any_hit_rows']),
        'any_hit_share': share(counter[f'{mode}.any_hit_rows'], rows),
        'atom_visibility_share': share(visible_atoms, target_atoms),
        'full_hit_rows': int(counter[f'{mode}.full_hit_rows']),
        'full_hit_share': share(counter[f'{mode}.full_hit_rows'], rows),
        'rows': rows,
        'target_atoms': target_atoms,
        'visible_target_atoms': visible_atoms,
    }


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    events_by_query: dict[str, list[dict[str, Any]]],
    oracle_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    ensure_eval_compat_args(args)
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = query_map_for_dataset(args, dataset)
    qrels = load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    allowed = set(query_ids_for_dataset(
        limit_queries=args.limit_queries,
        qrels=qrels,
        queries=queries,
    ))
    rows = [
        row for row in oracle_rows
        if str(row['dataset']) == dataset and str(row['query_id']) in allowed
    ]
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    payloads = {}
    doc_ids = set()
    for oracle in rows:
        query_id = str(oracle['query_id'])
        query = queries.get(query_id)
        if query is None:
            continue
        events = select_query_events(
            events_by_query.get(query_id, []),
            max_events=args.max_events_per_query,
        )
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
        current = proposal_pool(
            feature_rows,
            bm25_tail_size=args.bm25_tail_size,
            native_tail_size=args.native_tail_size,
            p1_tail_size=args.p1_tail_size,
            pool_size=args.proposal_pool_size,
            preserve_top_k=args.preserve_top_k,
        )
        pools = source_pools(
            args=args,
            current=current,
            events=events,
            feature_rows=feature_rows,
        )
        boundary = boundary_row(feature_rows)
        payloads[query_id] = (boundary, events, oracle, pools, query)
        for pool in pools.values():
            doc_ids.update(str(row['doc_id']) for row in pool)
        if boundary:
            doc_ids.add(str(boundary['doc_id']))
        doc_ids.update(str(event['positive_doc_id']) for event in events)
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids,
    )
    counter: Counter[str] = Counter()
    split_counters: dict[str, Counter[str]] = defaultdict(Counter)
    for query_id, (boundary, events, oracle, pools, query) in payloads.items():
        target_atoms = target_atoms_for_oracle(
            args=args,
            doc_atoms=doc_atoms,
            events=events,
            oracle=oracle,
            query=query,
        )
        if not target_atoms:
            continue
        split = split_for_query(args, dataset=dataset, query_id=query_id)
        for mode_name, mode in QUOTA_MODES.items():
            visible_atoms = quota_atoms(
                args=args,
                boundary=boundary,
                doc_atoms=doc_atoms,
                mode=mode,
                pools=pools,
                query=query,
            )
            add_counts(
                counter,
                mode=mode_name,
                target_atoms=target_atoms,
                visible_atoms=visible_atoms,
            )
            add_counts(
                split_counters[split],
                mode=mode_name,
                target_atoms=target_atoms,
                visible_atoms=visible_atoms,
            )
    return {
        'counter': dict(counter),
        'dataset': dataset,
        'source_summary': {
            mode: summarize(counter, mode)
            for mode in QUOTA_MODES
        },
        'split_summary': {
            split: {
                mode: summarize(split_counter, mode)
                for mode in QUOTA_MODES
            }
            for split, split_counter in sorted(split_counters.items())
        },
    }


def aggregate(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    counter = Counter()
    splits: dict[str, Counter[str]] = defaultdict(Counter)
    for row in dataset_rows:
        counter.update(row['counter'])
        for split, source_map in row['split_summary'].items():
            for mode, summary in source_map.items():
                prefix = f'{mode}.'
                splits[split][prefix + 'rows'] += int(summary['rows'])
                splits[split][prefix + 'target_atoms'] += int(
                    summary['target_atoms']
                )
                splits[split][prefix + 'visible_target_atoms'] += int(
                    summary['visible_target_atoms']
                )
                splits[split][prefix + 'any_hit_rows'] += int(
                    summary['any_hit_rows']
                )
                splits[split][prefix + 'full_hit_rows'] += int(
                    summary['full_hit_rows']
                )
    return {
        'source_summary': {
            mode: summarize(counter, mode)
            for mode in QUOTA_MODES
        },
        'split_summary': {
            split: {
                mode: summarize(split_counter, mode)
                for mode in QUOTA_MODES
            }
            for split, split_counter in sorted(splits.items())
        },
    }


def interpretation(payload: dict[str, Any]) -> str:
    summary = payload['aggregate']['source_summary']
    mixed = summary['mixed_current_teacher_top96']
    quota = summary['quota_current_teacher_48']
    inference = summary['quota_inference_heads_24']
    if quota['atom_visibility_share'] > mixed['atom_visibility_share'] + 0.20:
        if inference['atom_visibility_share'] <= mixed['atom_visibility_share'] + 0.05:
            return (
                'M694 confirms that source-aware quotas fix the truncation '
                'mechanism only when a teacher/corpus-positive channel exists. '
                'Inference-compatible heads alone are still insufficient.'
            )
        return (
            'M694 finds that source-aware quotas improve target visibility with '
            'inference-compatible heads. Proceed to native compiler training.'
        )
    return (
        'M694 does not show enough quota-driven visibility lift. The atom target '
        'or source construction must be redesigned before training.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M694 Source-Aware Atom Quota Audit',
        '',
        (
            'M694 tests whether per-source atom quotas can prevent the '
            'M693-observed mixed-pool truncation of recall-bearing target atoms.'
        ),
        '',
        '## Aggregate Coverage',
        '',
        '| Mode | Rows | Atom visibility | Any-hit rows | Full-hit rows | '
        'Visible atoms | Target atoms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for mode in QUOTA_MODES:
        item = payload['aggregate']['source_summary'][mode]
        lines.append(
            f"| `{mode}` | "
            f"{item['rows']} | "
            f"{item['atom_visibility_share']:.6f} | "
            f"{item['any_hit_rows']} | "
            f"{item['full_hit_rows']} | "
            f"{item['visible_target_atoms']} | "
            f"{item['target_atoms']} |"
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = args.datasets.split(',')
    oracle_rows = target_oracle_rows(
        args,
        load_m691_oracle_rows(
            args.m691_summary,
            datasets=set(datasets),
            mode='all',
        ),
    )
    events = grouped_teacher_events(
        args.teacher_events,
        datasets=set(datasets),
        splits={'train', 'holdout'},
    )
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                events_by_query=events.get(dataset, {}),
                oracle_rows=oracle_rows,
            )
            for dataset in datasets
        ]
    output_json = args.output_json or args.output_root / 'm694_summary.json'
    output_md = args.output_md or args.output_root / 'm694_report.md'
    payload = {
        'aggregate': aggregate(dataset_rows),
        'config': {
            'quota_modes': QUOTA_MODES,
            'target_row_count': len(oracle_rows),
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm694_source_aware_atom_quota_v1',
    }
    payload['interpretation'] = interpretation(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'source_summary': payload['aggregate']['source_summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
