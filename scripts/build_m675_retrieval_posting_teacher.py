#!/usr/bin/env python3
"""Build M675 retrieval-constrained posting teacher events.

M675 is a data-analysis bridge, not a trainer.  It extracts the exact native
same-query events where the M674 tail-rescue rule promotes a qrels-positive
document into top100, then enriches those events with query/doc posting support
features.  The goal is to decide whether the next generated-posting compiler
has a concrete, support-safe teacher signal.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import psycopg
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import m670_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import filter_query_atoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import parse_query_atoms
from evaluate_p1_native_atoms_pg import parse_relation
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from evaluate_p1_native_atoms_pg import qident
from evaluate_p1_native_atoms_pg import read_query_ids
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args


DEFAULT_DENSE_ROOT = Path('runs/m608_p1p3_aligned_dense_rankings_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m675_retrieval_posting_teacher_v1')
FEATURE_KEYS = (
    'bm25_rank',
    'bm25_score',
    'bm25_weighted_score',
    'fused_rank',
    'fused_score',
    'p1_rank',
    'p1_score',
    'p1_weighted_score',
    'source_count',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M675 retrieval posting teacher events.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--query-atoms-root', type=Path, default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-jsonl', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--query-ids-file', type=Path)
    parser.add_argument('--doc-atom-head', type=int, default=32)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object')
            yield row


def load_dense_top_docs(
    dense_root: Path,
    *,
    dataset: str,
    top_k: int,
) -> dict[str, set[str]]:
    path = dense_root / dataset / 'dense_rankings.jsonl'
    if not path.exists():
        return {}
    result: dict[str, set[str]] = {}
    for row in iter_jsonl(path):
        doc_ids = row.get('doc_ids')
        if not isinstance(doc_ids, list):
            continue
        result[str(row['query_id'])] = {
            str(doc_id)
            for doc_id in doc_ids[:top_k]
        }
    return result


def row_features(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {key: None for key in FEATURE_KEYS}
    return {key: row.get(key) for key in FEATURE_KEYS}


def load_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    relation: str,
    doc_ids: set[str],
) -> dict[str, dict[str, Any]]:
    if not doc_ids:
        return {}
    schema, table = parse_relation(relation)
    rows = conn.execute(
        sql.SQL("""
            SELECT doc_id, atom_ids, atom_impacts, atom_sources
            FROM {}.{}
            WHERE doc_id = ANY(%s)
        """).format(qident(schema), qident(table)),
        (list(doc_ids),),
    ).fetchall()
    result = {}
    for doc_id, atom_ids, atom_impacts, atom_sources in rows:
        result[str(doc_id)] = {
            'atom_ids': [int(value) for value in list(atom_ids or [])],
            'atom_impacts': [
                float(value)
                for value in list(atom_impacts or [])
            ],
            'atom_sources': [int(value) for value in list(atom_sources or [])],
        }
    return result


def support_stats(
    *,
    doc_atoms: dict[str, Any] | None,
    doc_atom_head: int,
    query_atom_ids: list[int],
    query_atom_impacts: list[float],
) -> dict[str, Any]:
    if not doc_atoms:
        return {
            'doc_top_head_missing': 0,
            'doc_top_head_shared': 0,
            'shared_atom_count': 0,
            'shared_doc_abs_impact': 0.0,
            'shared_query_abs_impact': 0.0,
        }
    query = {
        int(atom_id): abs(float(impact))
        for atom_id, impact in zip(
            query_atom_ids,
            query_atom_impacts,
            strict=False,
        )
    }
    doc_pairs = [
        (int(atom_id), abs(float(impact)))
        for atom_id, impact in zip(
            doc_atoms.get('atom_ids', []),
            doc_atoms.get('atom_impacts', []),
            strict=False,
        )
    ]
    doc_pairs.sort(key=lambda pair: pair[1], reverse=True)
    shared = [
        (atom_id, impact)
        for atom_id, impact in doc_pairs
        if atom_id in query
    ]
    head = doc_pairs[:doc_atom_head]
    return {
        'doc_top_head_missing': sum(1 for atom_id, _ in head if atom_id not in query),
        'doc_top_head_shared': sum(1 for atom_id, _ in head if atom_id in query),
        'shared_atom_count': len(shared),
        'shared_doc_abs_impact': sum(impact for _, impact in shared),
        'shared_query_abs_impact': sum(query[atom_id] for atom_id, _ in shared),
    }


def build_dataset_events(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not hasattr(args, 'k'):
        args.k = args.candidate_k
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = parse_query_atoms(
        eval_args.query_atoms_jsonl,
        id_field=eval_args.query_id_field,
    )
    queries = filter_query_atoms(
        queries,
        query_ids=read_query_ids(args.query_ids_file),
    )
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]

    qrels = load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    dense_top = load_dense_top_docs(
        args.dense_root,
        dataset=dataset,
        top_k=args.top_k,
    )
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)

    raw_events = []
    doc_ids_to_load: set[str] = set()
    counters: Counter[str] = Counter()
    for query in queries:
        if query.query_id not in qrels:
            counters['query_without_qrels'] += 1
            continue
        counters['query_with_qrels'] += 1
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
        features = {str(row['doc_id']): row for row in feature_rows}
        baseline = baseline_order(feature_rows)
        rescued = m670_order(
            feature_rows,
            preserve_top_k=args.preserve_top_k,
        )
        baseline_top = [str(row['doc_id']) for row in baseline[:args.top_k]]
        rescued_top = [str(row['doc_id']) for row in rescued[:args.top_k]]
        baseline_top_set = set(baseline_top)
        rescued_top_set = set(rescued_top)
        promoted = [
            doc_id
            for doc_id in rescued_top
            if doc_id not in baseline_top_set
            and qrels[query.query_id].get(doc_id, 0.0) > 0.0
        ]
        displaced = [
            doc_id
            for doc_id in baseline_top
            if doc_id not in rescued_top_set
        ]
        if not promoted:
            counters['query_without_promoted_positive'] += 1
            continue
        counters['query_with_promoted_positive'] += 1
        dense_docs = dense_top.get(query.query_id, set())
        positive_displaced = [
            doc_id
            for doc_id in displaced
            if qrels[query.query_id].get(doc_id, 0.0) > 0.0
        ]
        nonpositive_displaced = [
            doc_id
            for doc_id in displaced
            if qrels[query.query_id].get(doc_id, 0.0) <= 0.0
        ]
        for doc_id in promoted:
            doc_ids_to_load.add(doc_id)
            doc_ids_to_load.update(displaced)
            event = {
                'baseline_rank': baseline_top.index(doc_id) + 1
                if doc_id in baseline_top_set else features[doc_id]['fused_rank'],
                'dataset': dataset,
                'dense_hit_at_100': doc_id in dense_docs,
                'displaced_doc_ids': displaced,
                'displaced_nonpositive_count': len(nonpositive_displaced),
                'displaced_positive_count': len(positive_displaced),
                'm674_rank': rescued_top.index(doc_id) + 1,
                'positive_doc_features': row_features(features.get(doc_id)),
                'positive_doc_id': doc_id,
                'query_atom_ids': query.atom_ids,
                'query_atom_impacts': query.atom_impacts,
                'query_id': query.query_id,
                'rel_score': qrels[query.query_id][doc_id],
                'top_displaced_doc_features': row_features(
                    features.get(displaced[0]) if displaced else None,
                ),
                'top_displaced_doc_id': displaced[0] if displaced else None,
            }
            raw_events.append(event)
            counters['promoted_positive'] += 1
            if event['dense_hit_at_100']:
                counters['promoted_dense_hit_positive'] += 1
            else:
                counters['promoted_dense_miss_positive'] += 1
            counters['displaced_positive'] += len(positive_displaced)
            counters['displaced_nonpositive'] += len(nonpositive_displaced)

    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    for event in raw_events:
        event['positive_support'] = support_stats(
            doc_atoms=doc_atoms.get(str(event['positive_doc_id'])),
            doc_atom_head=args.doc_atom_head,
            query_atom_ids=event['query_atom_ids'],
            query_atom_impacts=event['query_atom_impacts'],
        )
        displaced_id = event.get('top_displaced_doc_id')
        event['top_displaced_support'] = support_stats(
            doc_atoms=doc_atoms.get(str(displaced_id)) if displaced_id else None,
            doc_atom_head=args.doc_atom_head,
            query_atom_ids=event['query_atom_ids'],
            query_atom_impacts=event['query_atom_impacts'],
        )

    return raw_events, dict(counters)


def numeric_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(events: list[dict[str, Any]], counters: dict[str, Any]) -> dict[str, Any]:
    dense_miss = [
        event for event in events
        if not event['dense_hit_at_100']
    ]
    shared_counts = [
        float(event['positive_support']['shared_atom_count'])
        for event in events
    ]
    missing_head = [
        float(event['positive_support']['doc_top_head_missing'])
        for event in events
    ]
    bm25_ranks = [
        float(event['positive_doc_features']['bm25_rank'])
        for event in events
        if event['positive_doc_features']['bm25_rank'] is not None
    ]
    return {
        'counters': counters,
        'dense_miss_promoted_share': (
            len(dense_miss) / len(events) if events else 0.0
        ),
        'mean_bm25_rank_for_promoted_positive': numeric_mean(bm25_ranks),
        'mean_positive_doc_top_head_missing': numeric_mean(missing_head),
        'mean_positive_shared_atom_count': numeric_mean(shared_counts),
        'promoted_positive_count': len(events),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M675 Retrieval-Constrained Posting Teacher Audit',
        '',
        f"- Datasets: `{', '.join(payload['datasets'])}`",
        f"- preserve_top_k: `{payload['config']['preserve_top_k']}`",
        f"- Promoted positive events: `{payload['summary']['promoted_positive_count']}`",
        (
            f"- Dense-miss promoted share: "
            f"`{payload['summary']['dense_miss_promoted_share']:.6f}`"
        ),
        '',
        '## Dataset Summary',
        '',
        '| Dataset | Events | Dense-miss share | Mean BM25 rank | '
        'Mean shared atoms | Mean missing doc-head atoms |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['dataset_summaries']:
        summary = row['summary']
        lines.append(
            f"| `{row['dataset']}` | "
            f"{summary['promoted_positive_count']} | "
            f"{summary['dense_miss_promoted_share']:.6f} | "
            f"{summary['mean_bm25_rank_for_promoted_positive']:.3f} | "
            f"{summary['mean_positive_shared_atom_count']:.3f} | "
            f"{summary['mean_positive_doc_top_head_missing']:.3f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(payload),
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    if summary['promoted_positive_count'] == 0:
        return (
            'M675 found no promoted-positive teacher events.  Do not train a '
            'generated-posting compiler from this surface.'
        )
    return (
        'M675 finds concrete promoted-positive teacher events from the M674 '
        'native same-query rule.  Because many events are dense-miss positives, '
        'the next compiler objective should not be dense-only mimic.  It should '
        'learn bounded query/posting deltas from these retrieval-constrained '
        'events while preserving dense support and native CUB floors.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    events = []
    dataset_summaries = []
    counters: Counter[str] = Counter()
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_events, dataset_counters = build_dataset_events(
                conn,
                args=args,
                dataset=dataset,
            )
            events.extend(dataset_events)
            counters.update(dataset_counters)
            dataset_summaries.append({
                'dataset': dataset,
                'summary': summarize(dataset_events, dataset_counters),
            })
    output_jsonl = args.output_jsonl or args.output_root / 'm675_teacher_events.jsonl'
    output_json = args.output_json or args.output_root / 'm675_teacher_summary.json'
    output_md = args.output_md or args.output_root / 'm675_teacher_summary.md'
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open('w', encoding='utf-8') as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + '\n')
    payload = {
        'config': {
            'candidate_k': args.candidate_k,
            'doc_atom_head': args.doc_atom_head,
            'preserve_top_k': args.preserve_top_k,
            'top_k': args.top_k,
        },
        'created_at_unix': time.time(),
        'dataset_summaries': dataset_summaries,
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'jsonl': str(output_jsonl),
            'markdown': str(output_md),
        },
        'schema': 'm675_retrieval_posting_teacher_v1',
        'summary': summarize(events, dict(counters)),
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'events': payload['summary']['promoted_positive_count'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
