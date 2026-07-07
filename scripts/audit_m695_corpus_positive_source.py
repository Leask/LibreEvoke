#!/usr/bin/env python3
"""Audit qrels-free corpus-positive atom sources for M695.

M694 showed that source-aware quotas can preserve recall-bearing target atoms
when an oracle teacher-positive source is available. This audit asks the next
question: can qrels-free corpus signals expose similar atoms before we train
another generated-posting compiler?
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from audit_m694_source_aware_atom_quota import atoms_for_pool
from audit_m694_source_aware_atom_quota import target_oracle_rows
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
from train_m685_boundary_proposal_delta_compiler import recip
from train_m685_boundary_proposal_delta_compiler import row_rank
from train_m685_boundary_proposal_delta_compiler import support_for
from train_m686_atom_delta_compiler import DEFAULT_TEACHER_EVENTS
from train_m686_atom_delta_compiler import query_map_for_dataset
from train_m686_atom_delta_compiler import target_atoms_for_oracle
from train_m692_recall_bearing_atom_proposal import DEFAULT_M691_SUMMARY
from train_m692_recall_bearing_atom_proposal import load_m691_oracle_rows


DEFAULT_OUTPUT_ROOT = Path('runs/m695_corpus_positive_source_v1')

QUOTA_MODES: dict[str, dict[str, int]] = {
    'quota_current_support_48': {
        'current_tail': 48,
        'corpus_support_tail': 48,
    },
    'quota_current_composite_48': {
        'current_tail': 48,
        'corpus_composite_tail': 48,
    },
    'quota_multi_corpus_24': {
        'current_tail': 24,
        'corpus_support_tail': 24,
        'corpus_bm25_support_tail': 24,
        'corpus_p1_support_tail': 24,
    },
    'quota_inference_heads_24': {
        'current_tail': 24,
        'current_plus_bm25_head': 24,
        'current_plus_p1_head': 24,
        'current_plus_fused_head': 24,
    },
    'quota_oracle_teacher_48': {
        'current_tail': 48,
        'teacher_positive_only': 48,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M695 qrels-free corpus-positive atom sources.',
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
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--fusion', default='sum')
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-events-per-query', type=int, default=6)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=96)
    parser.add_argument('--bm25-head-size', type=int, default=64)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=96)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def share(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def unique_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    seen = set()
    for row in rows:
        doc_id = str(row['doc_id'])
        if doc_id in seen:
            continue
        seen.add(doc_id)
        selected.append(row)
    return selected


def after_head_rows(
    rows: list[dict[str, Any]],
    *,
    preserve_top_k: int,
) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if row_rank(row, 'fused_rank') > preserve_top_k
    ]


def doc_support_score(
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, Any] | None,
    query: Any,
) -> dict[str, float]:
    if doc_atoms is None:
        return {
            'shared_atom_count': 0.0,
            'shared_doc_abs_impact': 0.0,
            'shared_query_abs_impact': 0.0,
            'top_head_missing': float(args.support_head),
            'top_head_shared': 0.0,
        }
    return support_for(args=args, doc_atoms=doc_atoms, query=query)


def corpus_scores(
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    query: Any,
) -> list[tuple[dict[str, Any], dict[str, float]]]:
    scored = []
    for row in after_head_rows(feature_rows, preserve_top_k=args.preserve_top_k):
        atom_payload = doc_atoms.get(str(row['doc_id']))
        support = doc_support_score(
            args=args,
            doc_atoms=atom_payload,
            query=query,
        )
        p1_recip = recip(row.get('p1_rank'))
        bm25_recip = recip(row.get('bm25_rank'))
        fused_recip = recip(row.get('fused_rank'))
        support_score = (
            2.0 * support['shared_atom_count']
            + support['shared_doc_abs_impact']
            + support['shared_query_abs_impact']
            + 0.5 * support['top_head_shared']
            - 0.05 * support['top_head_missing']
        )
        rank_score = 100.0 * max(p1_recip, bm25_recip, fused_recip)
        composite = support_score + rank_score + float(row.get('source_count') or 0.0)
        lexical_support = support_score + 100.0 * bm25_recip
        p1_support = support_score + 100.0 * p1_recip
        scored.append((row, {
            'composite': composite,
            'lexical_support': lexical_support,
            'p1_support': p1_support,
            'support': support_score,
        }))
    return scored


def top_scored_rows(
    scored: list[tuple[dict[str, Any], dict[str, float]]],
    *,
    key: str,
    limit: int,
    predicate: Any | None = None,
) -> list[dict[str, Any]]:
    rows = [
        (row, scores) for row, scores in scored
        if predicate is None or predicate(row)
    ]
    rows.sort(
        key=lambda item: (
            -float(item[1][key]),
            row_rank(item[0], 'fused_rank'),
            str(item[0]['doc_id']),
        )
    )
    return unique_rows([row for row, _ in rows])[:limit]


def corpus_source_pools(
    *,
    args: argparse.Namespace,
    base_pools: dict[str, list[dict[str, Any]]],
    doc_atoms: dict[str, dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    query: Any,
) -> dict[str, list[dict[str, Any]]]:
    scored = corpus_scores(
        args=args,
        doc_atoms=doc_atoms,
        feature_rows=feature_rows,
        query=query,
    )
    limit = args.corpus_source_size
    pools = dict(base_pools)
    pools['corpus_support_tail'] = top_scored_rows(
        scored,
        key='support',
        limit=limit,
    )
    pools['corpus_composite_tail'] = top_scored_rows(
        scored,
        key='composite',
        limit=limit,
    )
    pools['corpus_bm25_support_tail'] = top_scored_rows(
        scored,
        key='lexical_support',
        limit=limit,
        predicate=lambda row: row.get('bm25_rank') is not None,
    )
    pools['corpus_p1_support_tail'] = top_scored_rows(
        scored,
        key='p1_support',
        limit=limit,
        predicate=lambda row: row.get('p1_rank') is not None,
    )
    return pools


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
        base_pools = source_pools(
            args=args,
            current=current,
            events=events,
            feature_rows=feature_rows,
        )
        boundary = boundary_row(feature_rows)
        payloads[query_id] = (
            boundary,
            events,
            oracle,
            base_pools,
            feature_rows,
            query,
        )
        for pool in base_pools.values():
            doc_ids.update(str(row['doc_id']) for row in pool)
        doc_ids.update(str(row['doc_id']) for row in feature_rows)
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
    for query_id, (
        boundary,
        events,
        oracle,
        base_pools,
        feature_rows,
        query,
    ) in payloads.items():
        target_atoms = target_atoms_for_oracle(
            args=args,
            doc_atoms=doc_atoms,
            events=events,
            oracle=oracle,
            query=query,
        )
        if not target_atoms:
            continue
        pools = corpus_source_pools(
            args=args,
            base_pools=base_pools,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            query=query,
        )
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
    inference = summary['quota_inference_heads_24']
    best_corpus_name = max(
        [
            'quota_current_support_48',
            'quota_current_composite_48',
            'quota_multi_corpus_24',
        ],
        key=lambda key: summary[key]['atom_visibility_share'],
    )
    best_corpus = summary[best_corpus_name]
    oracle = summary['quota_oracle_teacher_48']
    if best_corpus['atom_visibility_share'] >= 0.45:
        return (
            'M695 finds a qrels-free corpus source that materially improves '
            'target atom visibility over inference heads. Train a source-aware '
            'compiler against this source next.'
        )
    if best_corpus['atom_visibility_share'] > (
        inference['atom_visibility_share'] + 0.05
    ):
        return (
            'M695 finds a small qrels-free visibility lift, but it remains far '
            'below the oracle teacher channel. Improve pseudo-positive source '
            'construction before deeper training.'
        )
    if oracle['atom_visibility_share'] > 0.90:
        return (
            'M695 confirms that the remaining gap is source construction, not '
            'quota mechanics: qrels-free corpus sources do not expose enough '
            'M691 target atoms.'
        )
    return (
        'M695 does not reproduce the M694 oracle visibility gap. Re-check '
        'inputs before using the result.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M695 Corpus-Positive Source Audit',
        '',
        (
            'M695 tests qrels-free pseudo-positive atom sources after M694 '
            'showed that source-aware quotas only work with a teacher-positive '
            'channel.'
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
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        '## Decision',
        '',
    ])
    if 'materially improves' in payload['interpretation']:
        lines.append(
            'Proceed to train a source-aware generated-posting compiler using '
            'the best qrels-free corpus source.'
        )
    else:
        lines.append(
            'Do not start a deeper compiler training run yet. The next work is '
            'better qrels-free pseudo-positive source construction.'
        )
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
            mode=args.m691_mode,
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
    output_json = args.output_json or args.output_root / 'm695_summary.json'
    output_md = args.output_md or args.output_root / 'm695_report.md'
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
        'schema': 'm695_corpus_positive_source_v1',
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
