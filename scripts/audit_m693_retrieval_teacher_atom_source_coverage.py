#!/usr/bin/env python3
"""Audit M693 atom-source coverage for retrieval-constrained posting.

M692 showed a learnable but unsafe recall-bearing atom signal. The strongest
blocker was target visibility: the current inference proposal pool exposed only
148 / 381 recall-target atoms.

M693 asks a narrower question before launching more training:

Which source can expose those target atoms?

The audit compares the current tail proposal pool against inference-compatible
sources (BM25 head, P1 head, fused head) and teacher-only oracle sources
(M681 positive docs). If only teacher-only sources expose the target, the next
stage must generate a broader corpus-derived teacher before training.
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

from audit_m683_support_safe_boundary_crossing import grouped_teacher_events
from audit_m683_support_safe_boundary_crossing import select_query_events
from build_m675_retrieval_posting_teacher import load_doc_atoms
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
from train_m686_atom_delta_compiler import atom_candidate_rows
from train_m686_atom_delta_compiler import query_map_for_dataset
from train_m686_atom_delta_compiler import target_atoms_for_oracle
from train_m692_recall_bearing_atom_proposal import DEFAULT_M691_SUMMARY
from train_m692_recall_bearing_atom_proposal import is_recall_bearing
from train_m692_recall_bearing_atom_proposal import load_m691_oracle_rows
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from train_m686_atom_delta_compiler import DEFAULT_TEACHER_EVENTS


DEFAULT_OUTPUT_ROOT = Path('runs/m693_retrieval_teacher_atom_source_coverage_v1')

SOURCE_NAMES = (
    'current_tail',
    'current_plus_bm25_head',
    'current_plus_p1_head',
    'current_plus_fused_head',
    'current_plus_bm25_teacher',
    'current_plus_teacher_positive',
    'teacher_positive_only',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M693 atom-source coverage for M691 target atoms.',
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


def rows_for_doc_ids(
    *,
    by_doc_id: dict[str, dict[str, Any]],
    events: list[dict[str, Any]],
    predicate: str,
) -> list[dict[str, Any]]:
    rows = []
    for event in events:
        if predicate == 'bm25_high':
            sources = set(str(item) for item in event.get('teacher_sources', []))
            features = event.get('positive_doc_features') or {}
            bm25_rank = features.get('bm25_rank')
            if (
                'bm25_high_rank_positive' not in sources
                and not (bm25_rank is not None and int(bm25_rank) <= 50)
            ):
                continue
        doc_id = str(event['positive_doc_id'])
        row = by_doc_id.get(doc_id)
        if row is None:
            features = dict(event.get('positive_doc_features') or {})
            features['doc_id'] = doc_id
            row = features
        rows.append(row)
    return unique_rows(rows)


def head_rows(
    feature_rows: list[dict[str, Any]],
    *,
    key: str,
    limit: int,
) -> list[dict[str, Any]]:
    rows = [
        row for row in feature_rows
        if row.get(key) is not None
    ]
    rows.sort(key=lambda row: (row_rank(row, key), str(row['doc_id'])))
    return rows[:limit]


def source_pools(
    *,
    args: argparse.Namespace,
    current: list[dict[str, Any]],
    events: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    by_doc_id = {str(row['doc_id']): row for row in feature_rows}
    bm25_head = head_rows(
        feature_rows,
        key='bm25_rank',
        limit=args.bm25_head_size,
    )
    p1_head = head_rows(
        feature_rows,
        key='p1_rank',
        limit=args.p1_head_size,
    )
    fused_head = head_rows(
        feature_rows,
        key='fused_rank',
        limit=args.fused_head_size,
    )
    teacher_positive = rows_for_doc_ids(
        by_doc_id=by_doc_id,
        events=events,
        predicate='all',
    )
    bm25_teacher = rows_for_doc_ids(
        by_doc_id=by_doc_id,
        events=events,
        predicate='bm25_high',
    )
    return {
        'current_tail': current,
        'current_plus_bm25_head': unique_rows([*current, *bm25_head]),
        'current_plus_p1_head': unique_rows([*current, *p1_head]),
        'current_plus_fused_head': unique_rows([*current, *fused_head]),
        'current_plus_bm25_teacher': unique_rows([*current, *bm25_teacher]),
        'current_plus_teacher_positive': unique_rows([*current, *teacher_positive]),
        'teacher_positive_only': teacher_positive,
    }


def visible_atoms_for_pool(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    pool: list[dict[str, Any]],
    query: Any,
) -> set[int]:
    rows = atom_candidate_rows(
        args=args,
        boundary=boundary,
        doc_atoms=doc_atoms,
        pool=pool,
        query=query,
    )
    return {int(row['atom_id']) for row in rows}


def add_visibility_counts(
    counter: Counter[str],
    *,
    source: str,
    target_atoms: set[int],
    visible_atoms: set[int],
) -> None:
    if not target_atoms:
        return
    hit_count = len(target_atoms & visible_atoms)
    counter[f'{source}.rows'] += 1
    counter[f'{source}.target_atoms'] += len(target_atoms)
    counter[f'{source}.visible_target_atoms'] += hit_count
    counter[f'{source}.full_hit_rows'] += int(hit_count == len(target_atoms))
    counter[f'{source}.any_hit_rows'] += int(hit_count > 0)


def summarize_source(counter: Counter[str], source: str) -> dict[str, Any]:
    rows = int(counter[f'{source}.rows'])
    target_atoms = int(counter[f'{source}.target_atoms'])
    visible = int(counter[f'{source}.visible_target_atoms'])
    return {
        'any_hit_rows': int(counter[f'{source}.any_hit_rows']),
        'any_hit_share': visible_share(counter[f'{source}.any_hit_rows'], rows),
        'atom_visibility_share': visible_share(visible, target_atoms),
        'full_hit_rows': int(counter[f'{source}.full_hit_rows']),
        'full_hit_share': visible_share(counter[f'{source}.full_hit_rows'], rows),
        'rows': rows,
        'target_atoms': target_atoms,
        'visible_target_atoms': visible,
    }


def visible_share(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def target_oracle_rows(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if is_recall_bearing(
            row,
            tolerance=args.metric_tolerance,
            top95_floor=args.top95_floor,
        )
    ]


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
    query_payload = {}
    all_doc_ids = set()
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
        query_payload[query_id] = (boundary, events, oracle, pools, query)
        for pool in pools.values():
            all_doc_ids.update(str(row['doc_id']) for row in pool)
        if boundary:
            all_doc_ids.add(str(boundary['doc_id']))
        all_doc_ids.update(str(event['positive_doc_id']) for event in events)
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=all_doc_ids,
    )
    counters: Counter[str] = Counter()
    split_counters: dict[str, Counter[str]] = defaultdict(Counter)
    examples = []
    for query_id, (boundary, events, oracle, pools, query) in query_payload.items():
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
        counters['target_rows'] += 1
        counters['target_atoms'] += len(target_atoms)
        split_counters[split]['target_rows'] += 1
        split_counters[split]['target_atoms'] += len(target_atoms)
        source_hits = {}
        for source in SOURCE_NAMES:
            visible = visible_atoms_for_pool(
                args=args,
                boundary=boundary,
                doc_atoms=doc_atoms,
                pool=pools[source],
                query=query,
            )
            hit_count = len(target_atoms & visible)
            source_hits[source] = hit_count
            add_visibility_counts(
                counters,
                source=source,
                target_atoms=target_atoms,
                visible_atoms=visible,
            )
            add_visibility_counts(
                split_counters[split],
                source=source,
                target_atoms=target_atoms,
                visible_atoms=visible,
            )
        if len(examples) < 12:
            examples.append({
                'dataset': dataset,
                'query_id': query_id,
                'split': split,
                'source_hits': source_hits,
                'target_atom_count': len(target_atoms),
            })
    return {
        'counter': dict(counters),
        'dataset': dataset,
        'examples': examples,
        'source_summary': {
            source: summarize_source(counters, source)
            for source in SOURCE_NAMES
        },
        'split_summary': {
            split: {
                source: summarize_source(counter, source)
                for source in SOURCE_NAMES
            }
            for split, counter in sorted(split_counters.items())
        },
    }


def aggregate_dataset_rows(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = Counter()
    splits: dict[str, Counter[str]] = defaultdict(Counter)
    for row in dataset_rows:
        total.update(row['counter'])
        for split, source_map in row.get('split_summary', {}).items():
            for source, summary in source_map.items():
                prefix = f'{source}.'
                splits[split][prefix + 'rows'] += int(summary['rows'])
                splits[split][prefix + 'target_atoms'] += int(
                    summary['target_atoms']
                )
                splits[split][prefix + 'visible_target_atoms'] += int(
                    summary['visible_target_atoms']
                )
                splits[split][prefix + 'full_hit_rows'] += int(
                    summary['full_hit_rows']
                )
                splits[split][prefix + 'any_hit_rows'] += int(
                    summary['any_hit_rows']
                )
    return {
        'source_summary': {
            source: summarize_source(total, source)
            for source in SOURCE_NAMES
        },
        'split_summary': {
            split: {
                source: summarize_source(counter, source)
                for source in SOURCE_NAMES
            }
            for split, counter in sorted(splits.items())
        },
    }


def interpretation(payload: dict[str, Any]) -> str:
    summary = payload['aggregate']['source_summary']
    current = summary['current_tail']
    bm25 = summary['current_plus_bm25_head']
    mixed_teacher = summary['current_plus_teacher_positive']
    teacher_only = summary['teacher_positive_only']
    if (
        teacher_only['atom_visibility_share'] > 0.90
        and mixed_teacher['atom_visibility_share']
        <= current['atom_visibility_share'] + 0.02
    ):
        return (
            'M693 shows that teacher-positive docs contain the missing target '
            'atoms, but the mixed atom-candidate ranking truncates them away. '
            'The next step should be source-aware atom admission/per-source '
            'quotas, not merely adding more teacher documents or retuning the '
            'gate.'
        )
    if mixed_teacher['atom_visibility_share'] <= current['atom_visibility_share'] + 0.01:
        return (
            'M693 finds no meaningful source-coverage headroom. Do not expand '
            'teacher data until the atomization target itself is changed.'
        )
    if bm25['atom_visibility_share'] > current['atom_visibility_share'] + 0.10:
        return (
            'M693 finds an inference-compatible coverage lift from BM25-head '
            'atoms. The next step should train a support-safe compiler with '
            'BM25-head atom candidates.'
        )
    return (
        'M693 shows that oracle teacher-positive docs expose substantially more '
        'target atoms than current inference pools, but BM25/P1/fused head '
        'sources do not close the gap enough. The next step is corpus-derived '
        'pseudo-positive generation before more compiler training.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M693 Retrieval Teacher Atom Source Coverage',
        '',
        (
            'M693 audits whether M691 recall-bearing target atoms are visible '
            'to inference-compatible atom sources before launching more '
            'generated-posting training.'
        ),
        '',
        '## Aggregate Source Coverage',
        '',
        '| Source | Rows | Atom visibility | Any-hit rows | Full-hit rows | '
        'Visible atoms | Target atoms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in SOURCE_NAMES:
        item = payload['aggregate']['source_summary'][source]
        lines.append(
            f"| `{source}` | "
            f"{item['rows']} | "
            f"{item['atom_visibility_share']:.6f} | "
            f"{item['any_hit_rows']} | "
            f"{item['full_hit_rows']} | "
            f"{item['visible_target_atoms']} | "
            f"{item['target_atoms']} |"
        )
    lines.extend([
        '',
        '## Split Coverage',
        '',
    ])
    for split, source_map in payload['aggregate']['split_summary'].items():
        lines.extend([
            f'### {split}',
            '',
            '| Source | Rows | Atom visibility | Any-hit rows | Full-hit rows |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        for source in SOURCE_NAMES:
            item = source_map[source]
            lines.append(
                f"| `{source}` | "
                f"{item['rows']} | "
                f"{item['atom_visibility_share']:.6f} | "
                f"{item['any_hit_rows']} | "
                f"{item['full_hit_rows']} |"
            )
        lines.append('')
    lines.extend([
        '## Decision',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(args.datasets.split(','))
    oracle_rows = target_oracle_rows(
        args,
        load_m691_oracle_rows(
            args.m691_summary,
            datasets=datasets,
            mode=args.m691_mode,
        ),
    )
    events_by_dataset = grouped_teacher_events(
        args.teacher_events,
        datasets=datasets,
        splits={'train', 'holdout'},
    )
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                events_by_query=events_by_dataset.get(dataset, {}),
                oracle_rows=oracle_rows,
            )
            for dataset in args.datasets.split(',')
        ]
    output_json = args.output_json or args.output_root / 'm693_summary.json'
    output_md = args.output_md or args.output_root / 'm693_report.md'
    payload = {
        'aggregate': aggregate_dataset_rows(dataset_rows),
        'config': {
            'bm25_head_size': args.bm25_head_size,
            'doc_atom_head': args.doc_atom_head,
            'fused_head_size': args.fused_head_size,
            'm691_summary': str(args.m691_summary),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'p1_head_size': args.p1_head_size,
            'target_row_count': len(oracle_rows),
            'teacher_events': str(args.teacher_events),
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm693_retrieval_teacher_atom_source_coverage_v1',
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
