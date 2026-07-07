#!/usr/bin/env python3
"""Attribute the M695 qrels-free source gap.

M695 showed that simple qrels-free corpus-positive sources only recover about
26% of M691 target atoms, while the oracle teacher-positive quota recovers
about 94%. M696 explains where the gap comes from before another training run:

* target atoms absent from the qrels-free source document pool;
* teacher-positive source documents ranked too low by qrels-free scores;
* atom-level truncation after a source document is available.
"""

from __future__ import annotations

import argparse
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

from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m683_support_safe_boundary_crossing import grouped_teacher_events
from audit_m683_support_safe_boundary_crossing import select_query_events
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from audit_m694_source_aware_atom_quota import atoms_for_pool
from audit_m694_source_aware_atom_quota import target_oracle_rows
from audit_m695_corpus_positive_source import QUOTA_MODES as M695_QUOTA_MODES
from audit_m695_corpus_positive_source import corpus_scores
from audit_m695_corpus_positive_source import corpus_source_pools
from audit_m695_corpus_positive_source import quota_atoms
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
from train_m685_boundary_proposal_delta_compiler import row_rank
from train_m686_atom_delta_compiler import DEFAULT_TEACHER_EVENTS
from train_m686_atom_delta_compiler import parse_variant_name
from train_m686_atom_delta_compiler import query_map_for_dataset
from train_m686_atom_delta_compiler import target_atoms_for_oracle
from train_m692_recall_bearing_atom_proposal import DEFAULT_M691_SUMMARY
from train_m692_recall_bearing_atom_proposal import load_m691_oracle_rows


DEFAULT_OUTPUT_ROOT = Path('runs/m696_source_gap_attribution_v1')

PRIMARY_QFREE_MODE = 'quota_current_support_48'
ORACLE_MODE = 'quota_oracle_teacher_48'
BUCKETS = (48, 96, 192, 500, 1000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Attribute M695 source-construction visibility gap.',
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
    parser.add_argument('--max-examples', type=int, default=20)
    return parser.parse_args()


def share(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def rank_map(
    rows: list[tuple[dict[str, Any], dict[str, float]]],
    *,
    key: str,
) -> dict[str, int]:
    ordered = sorted(
        rows,
        key=lambda item: (
            -float(item[1][key]),
            row_rank(item[0], 'fused_rank'),
            str(item[0]['doc_id']),
        ),
    )
    return {
        str(row['doc_id']): rank
        for rank, (row, _) in enumerate(ordered, start=1)
    }


def bucket_rank(rank: int | None) -> str:
    if rank is None:
        return 'absent'
    for limit in BUCKETS:
        if rank <= limit:
            return f'le_{limit}'
    return 'gt_1000'


def event_target_atoms(
    *,
    append_count: int,
    doc_atoms: dict[str, dict[str, Any]],
    events: list[dict[str, Any]],
) -> dict[int, set[str]]:
    source_docs: dict[int, set[str]] = defaultdict(set)
    for event in events:
        doc_id = str(event['positive_doc_id'])
        atom_row = doc_atoms.get(doc_id)
        if not atom_row:
            continue
        for atom_id, _impact in top_doc_pairs(
            atom_row,
            append_count=append_count,
        ):
            source_docs[int(atom_id)].add(doc_id)
    return dict(source_docs)


def min_doc_rank(
    doc_ids: set[str],
    ranks: dict[str, int],
) -> int | None:
    values = [ranks[doc_id] for doc_id in doc_ids if doc_id in ranks]
    return min(values) if values else None


def min_feature_rank(
    doc_ids: set[str],
    by_doc_id: dict[str, dict[str, Any]],
    key: str,
) -> int | None:
    values = [
        row_rank(by_doc_id[doc_id], key)
        for doc_id in doc_ids
        if doc_id in by_doc_id and by_doc_id[doc_id].get(key) is not None
    ]
    return min(values) if values else None


def add_bucket(counter: Counter[str], prefix: str, rank: int | None) -> None:
    counter[f'{prefix}.{bucket_rank(rank)}'] += 1


def source_doc_pool_ids(
    pools: dict[str, list[dict[str, Any]]],
    source: str,
) -> set[str]:
    return {str(row['doc_id']) for row in pools.get(source, [])}


def analyze_query(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    events: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    oracle: dict[str, Any],
    pools: dict[str, list[dict[str, Any]]],
    query: Any,
) -> dict[str, Any]:
    target_atoms = target_atoms_for_oracle(
        args=args,
        doc_atoms=doc_atoms,
        events=events,
        oracle=oracle,
        query=query,
    )
    if not target_atoms:
        return {}
    qfree_visible = quota_atoms(
        args=args,
        boundary=boundary,
        doc_atoms=doc_atoms,
        mode=M695_QUOTA_MODES[PRIMARY_QFREE_MODE],
        pools=pools,
        query=query,
    )
    oracle_visible = quota_atoms(
        args=args,
        boundary=boundary,
        doc_atoms=doc_atoms,
        mode=M695_QUOTA_MODES[ORACLE_MODE],
        pools=pools,
        query=query,
    )
    inference_visible = quota_atoms(
        args=args,
        boundary=boundary,
        doc_atoms=doc_atoms,
        mode=M695_QUOTA_MODES['quota_inference_heads_24'],
        pools=pools,
        query=query,
    )
    rank_choice = oracle.get('rank_safe_oracle') or {}
    variant = parse_variant_name(str(rank_choice.get('variant')))
    append_count = variant.append_count if variant else args.doc_atom_head
    atom_sources = event_target_atoms(
        append_count=append_count,
        doc_atoms=doc_atoms,
        events=events,
    )
    scored = corpus_scores(
        args=args,
        doc_atoms=doc_atoms,
        feature_rows=feature_rows,
        query=query,
    )
    support_ranks = rank_map(scored, key='support')
    composite_ranks = rank_map(scored, key='composite')
    lexical_ranks = rank_map(scored, key='lexical_support')
    p1_support_ranks = rank_map(scored, key='p1_support')
    by_doc_id = {str(row['doc_id']): row for row in feature_rows}
    support_doc_pool = source_doc_pool_ids(pools, 'corpus_support_tail')
    oracle_doc_pool = source_doc_pool_ids(pools, 'teacher_positive_only')
    rows = []
    for atom_id in sorted(target_atoms):
        source_docs = atom_sources.get(atom_id, set())
        in_support_doc_pool = bool(source_docs & support_doc_pool)
        in_oracle_doc_pool = bool(source_docs & oracle_doc_pool)
        rows.append({
            'atom_id': atom_id,
            'in_inference': atom_id in inference_visible,
            'in_oracle': atom_id in oracle_visible,
            'in_oracle_doc_pool': in_oracle_doc_pool,
            'in_qfree': atom_id in qfree_visible,
            'in_support_doc_pool': in_support_doc_pool,
            'min_bm25_rank': min_feature_rank(source_docs, by_doc_id, 'bm25_rank'),
            'min_composite_rank': min_doc_rank(source_docs, composite_ranks),
            'min_fused_rank': min_feature_rank(source_docs, by_doc_id, 'fused_rank'),
            'min_lexical_support_rank': min_doc_rank(source_docs, lexical_ranks),
            'min_p1_rank': min_feature_rank(source_docs, by_doc_id, 'p1_rank'),
            'min_p1_support_rank': min_doc_rank(source_docs, p1_support_ranks),
            'min_support_rank': min_doc_rank(source_docs, support_ranks),
            'source_doc_count': len(source_docs),
            'source_docs_in_feature_rows': sum(
                1 for doc_id in source_docs if doc_id in by_doc_id
            ),
        })
    return {
        'atom_rows': rows,
        'counts': {
            'in_inference': len(target_atoms & inference_visible),
            'in_oracle': len(target_atoms & oracle_visible),
            'in_qfree': len(target_atoms & qfree_visible),
            'oracle_only_gap': len((target_atoms & oracle_visible) - qfree_visible),
            'target_atoms': len(target_atoms),
        },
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
    bucket_counter: Counter[str] = Counter()
    split_counters: dict[str, Counter[str]] = defaultdict(Counter)
    examples = []
    for query_id, (
        boundary,
        events,
        oracle,
        base_pools,
        feature_rows,
        query,
    ) in payloads.items():
        pools = corpus_source_pools(
            args=args,
            base_pools=base_pools,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            query=query,
        )
        query_result = analyze_query(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            events=events,
            feature_rows=feature_rows,
            oracle=oracle,
            pools=pools,
            query=query,
        )
        if not query_result:
            continue
        split = split_for_query(args, dataset=dataset, query_id=query_id)
        counts = query_result['counts']
        counter['queries'] += 1
        for key, value in counts.items():
            counter[key] += int(value)
            split_counters[split][key] += int(value)
        for row in query_result['atom_rows']:
            is_gap = row['in_oracle'] and not row['in_qfree']
            if not is_gap:
                continue
            counter['oracle_visible_qfree_missing_atoms'] += 1
            split_counters[split]['oracle_visible_qfree_missing_atoms'] += 1
            bucket_counter['source_doc_in_feature_rows'] += int(
                row['source_docs_in_feature_rows'] > 0
            )
            bucket_counter['source_doc_in_support_pool'] += int(
                row['in_support_doc_pool']
            )
            add_bucket(bucket_counter, 'support_rank', row['min_support_rank'])
            add_bucket(
                bucket_counter,
                'composite_rank',
                row['min_composite_rank'],
            )
            add_bucket(bucket_counter, 'fused_rank', row['min_fused_rank'])
            add_bucket(bucket_counter, 'bm25_rank', row['min_bm25_rank'])
            add_bucket(bucket_counter, 'p1_rank', row['min_p1_rank'])
            if len(examples) < args.max_examples:
                examples.append({
                    **row,
                    'dataset': dataset,
                    'query_id': query_id,
                    'split': split,
                })
    return {
        'buckets': dict(bucket_counter),
        'counter': dict(counter),
        'dataset': dataset,
        'examples': examples,
        'split_counter': {
            split: dict(split_counter)
            for split, split_counter in sorted(split_counters.items())
        },
    }


def summarize_counter(counter: Counter[str]) -> dict[str, Any]:
    target_atoms = int(counter['target_atoms'])
    gap_atoms = int(counter['oracle_visible_qfree_missing_atoms'])
    return {
        'gap_atom_share': share(gap_atoms, target_atoms),
        'in_inference_share': share(counter['in_inference'], target_atoms),
        'in_oracle_share': share(counter['in_oracle'], target_atoms),
        'in_qfree_share': share(counter['in_qfree'], target_atoms),
        'oracle_only_gap_atoms': gap_atoms,
        'queries': int(counter['queries']),
        'target_atoms': target_atoms,
    }


def aggregate(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    counter = Counter()
    buckets = Counter()
    split_counters: dict[str, Counter[str]] = defaultdict(Counter)
    examples = []
    for row in dataset_rows:
        counter.update(row['counter'])
        buckets.update(row['buckets'])
        examples.extend(row['examples'])
        for split, split_counter in row['split_counter'].items():
            split_counters[split].update(split_counter)
    return {
        'bucket_summary': dict(buckets),
        'examples': examples,
        'source_gap_summary': summarize_counter(counter),
        'split_summary': {
            split: summarize_counter(split_counter)
            for split, split_counter in sorted(split_counters.items())
        },
    }


def bucket_line(buckets: dict[str, int], prefix: str) -> str:
    parts = []
    for label in ['le_48', 'le_96', 'le_192', 'le_500', 'le_1000', 'absent']:
        parts.append(f'{label}: {int(buckets.get(prefix + "." + label, 0))}')
    return ', '.join(parts)


def interpretation(payload: dict[str, Any]) -> str:
    summary = payload['aggregate']['source_gap_summary']
    buckets = payload['aggregate']['bucket_summary']
    gap_atoms = summary['oracle_only_gap_atoms']
    source_in_feature = int(buckets.get('source_doc_in_feature_rows', 0))
    source_in_pool = int(buckets.get('source_doc_in_support_pool', 0))
    if gap_atoms and source_in_pool / gap_atoms > 0.50:
        return (
            'M696 attributes much of the gap to atom-level truncation after '
            'source documents are already present. Redesign atom quotas next.'
        )
    if gap_atoms and source_in_feature / gap_atoms > 0.80:
        return (
            'M696 attributes the gap mainly to qrels-free source scoring: '
            'teacher source docs are present in native rows but not admitted '
            'high enough by support/composite source ranks.'
        )
    return (
        'M696 attributes the gap mainly to missing source-document retrieval: '
        'qrels-free native rows do not contain enough teacher-like documents.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['aggregate']['source_gap_summary']
    buckets = payload['aggregate']['bucket_summary']
    lines = [
        '# M696 Source Gap Attribution',
        '',
        (
            'M696 decomposes the M695 gap between qrels-free corpus-positive '
            'sources and the oracle teacher-positive source.'
        ),
        '',
        '## Aggregate',
        '',
        '| Item | Value |',
        '| --- | ---: |',
        f"| Queries | {summary['queries']} |",
        f"| Target atoms | {summary['target_atoms']} |",
        f"| Q-free visible share | {summary['in_qfree_share']:.6f} |",
        f"| Oracle visible share | {summary['in_oracle_share']:.6f} |",
        f"| Inference-head visible share | {summary['in_inference_share']:.6f} |",
        f"| Oracle-visible q-free-missing atoms | "
        f"{summary['oracle_only_gap_atoms']} |",
        f"| Gap atom share | {summary['gap_atom_share']:.6f} |",
        '',
        '## Gap Buckets',
        '',
        f"- Source doc in native feature rows: "
        f"{int(buckets.get('source_doc_in_feature_rows', 0))}",
        f"- Source doc already in support source pool: "
        f"{int(buckets.get('source_doc_in_support_pool', 0))}",
        f"- Support rank buckets: {bucket_line(buckets, 'support_rank')}",
        f"- Composite rank buckets: {bucket_line(buckets, 'composite_rank')}",
        f"- Fused rank buckets: {bucket_line(buckets, 'fused_rank')}",
        f"- BM25 rank buckets: {bucket_line(buckets, 'bm25_rank')}",
        f"- P1 rank buckets: {bucket_line(buckets, 'p1_rank')}",
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        '## Decision',
        '',
    ]
    if 'source scoring' in payload['interpretation']:
        lines.append(
            'Do not deepen compiler training yet. Next improve qrels-free '
            'source scoring/admission for teacher-like documents.'
        )
    elif 'atom-level truncation' in payload['interpretation']:
        lines.append(
            'Do not deepen compiler training yet. Next change atom quota and '
            'atom-source admission, because the document source is already '
            'available.'
        )
    else:
        lines.append(
            'Do not deepen compiler training yet. Next change qrels-free '
            'source retrieval, because teacher-like documents are missing.'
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
    output_json = args.output_json or args.output_root / 'm696_summary.json'
    output_md = args.output_md or args.output_root / 'm696_report.md'
    payload = {
        'aggregate': aggregate(dataset_rows),
        'config': {
            'oracle_mode': ORACLE_MODE,
            'primary_qfree_mode': PRIMARY_QFREE_MODE,
            'target_row_count': len(oracle_rows),
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm696_source_gap_attribution_v1',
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
        'summary': payload['aggregate']['source_gap_summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
