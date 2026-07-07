#!/usr/bin/env python3
"""Build M681 broader retrieval-constrained posting teacher.

M681 is a data-analysis stage.  It broadens the M675 teacher from only
M674-promoted positives to all qrels-positive documents that are present in
the native top1000 candidate set but under-ranked outside top100.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_m675_retrieval_posting_teacher import DEFAULT_DENSE_ROOT
from build_m675_retrieval_posting_teacher import FEATURE_KEYS
from build_m675_retrieval_posting_teacher import load_dense_top_docs
from build_m675_retrieval_posting_teacher import load_doc_atoms
from build_m675_retrieval_posting_teacher import row_features
from build_m675_retrieval_posting_teacher import support_stats
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import filter_query_atoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import parse_query_atoms
from evaluate_p1_native_atoms_pg import read_query_ids
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args


DEFAULT_M675_EVENTS = Path(
    'runs/m675_retrieval_posting_teacher_v1/m675_teacher_events.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m681_broader_retrieval_teacher_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M681 broader retrieval-constrained teacher.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--m675-events', type=Path, default=DEFAULT_M675_EVENTS)
    parser.add_argument('--query-atoms-root', type=Path, default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-jsonl', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--bm25-positive-rank', type=int, default=50)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--support-shared-min', type=int, default=8)
    parser.add_argument('--split-buckets', type=int, default=5)
    parser.add_argument('--holdout-bucket', type=int, default=0)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--query-ids-file', type=Path)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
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
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def m675_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row['dataset']),
        str(row['query_id']),
        str(row['positive_doc_id']),
    )


def load_m675_keys(path: Path) -> set[tuple[str, str, str]]:
    return {m675_key(row) for row in iter_jsonl(path)}


def stable_bucket(
    *,
    bucket_count: int,
    dataset: str,
    query_id: str,
) -> int:
    if bucket_count <= 0:
        raise ValueError('bucket_count must be positive')
    digest = hashlib.sha1(f'{dataset}\t{query_id}'.encode('utf-8')).hexdigest()
    return int(digest[:12], 16) % bucket_count


def split_name(
    *,
    bucket: int,
    holdout_bucket: int,
) -> str:
    return 'holdout' if bucket == holdout_bucket else 'train'


def positive_sources(
    *,
    bm25_positive_rank: int,
    dense_hit_at_100: bool,
    event_in_m675: bool,
    features: dict[str, Any],
    support: dict[str, Any],
    support_shared_min: int,
) -> list[str]:
    sources = ['under_ranked_qrels_positive']
    bm25_rank = features.get('bm25_rank')
    if bm25_rank is not None and int(bm25_rank) <= bm25_positive_rank:
        sources.append('bm25_high_rank_positive')
    if dense_hit_at_100:
        sources.append('dense_hit_floor_positive')
    else:
        sources.append('dense_miss_retrieval_positive')
    if int(support.get('shared_atom_count', 0)) >= support_shared_min:
        sources.append('support_shared_positive')
    if event_in_m675:
        sources.append('m675_promoted_positive')
    return sources


def query_summary_from_counter(counter: Counter[str]) -> dict[str, Any]:
    total = int(counter['positive_qrels'])
    under = int(counter['under_ranked_positive'])
    return {
        'candidate_miss_positive': int(counter['candidate_miss_positive']),
        'candidate_miss_positive_share': share(
            counter['candidate_miss_positive'],
            total,
        ),
        'positive_qrels': total,
        'top100_positive': int(counter['top100_positive']),
        'top100_positive_share': share(counter['top100_positive'], total),
        'under_ranked_positive': under,
        'under_ranked_positive_share': share(under, total),
    }


def share(numerator: Any, denominator: Any) -> float:
    denominator = int(denominator)
    return float(numerator) / denominator if denominator else 0.0


def build_dataset_events(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    m675_keys: set[tuple[str, str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not hasattr(args, 'k'):
        args.k = args.candidate_k
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.top_k,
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
    counters: Counter[str] = Counter()
    raw_events = []
    doc_ids_to_load: set[str] = set()
    support_jobs = []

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
        baseline_top = [str(row['doc_id']) for row in baseline[:args.top_k]]
        dense_docs = dense_top.get(query.query_id, set())
        boundary_row = baseline[args.top_k - 1] if len(baseline) >= args.top_k else None
        if boundary_row is not None:
            doc_ids_to_load.add(str(boundary_row['doc_id']))
        query_bucket = stable_bucket(
            bucket_count=args.split_buckets,
            dataset=dataset,
            query_id=query.query_id,
        )
        query_split = split_name(
            bucket=query_bucket,
            holdout_bucket=args.holdout_bucket,
        )
        for doc_id, rel_score in qrels[query.query_id].items():
            if rel_score <= 0.0:
                continue
            counters['positive_qrels'] += 1
            row = features.get(str(doc_id))
            if row is None:
                counters['candidate_miss_positive'] += 1
                continue
            fused_rank = int(row.get('fused_rank') or 1_000_000_000)
            if fused_rank <= args.top_k:
                counters['top100_positive'] += 1
                continue
            counters['under_ranked_positive'] += 1
            if str(doc_id) in dense_docs:
                counters['under_ranked_dense_hit_positive'] += 1
            else:
                counters['under_ranked_dense_miss_positive'] += 1
            if row.get('bm25_rank') is not None:
                bm25_rank = int(row['bm25_rank'])
                if bm25_rank <= args.bm25_positive_rank:
                    counters['under_ranked_bm25_high_rank_positive'] += 1
            doc_ids_to_load.add(str(doc_id))
            key = (dataset, query.query_id, str(doc_id))
            event = {
                'baseline_rank': fused_rank,
                'boundary_doc_features': row_features(boundary_row),
                'boundary_doc_id': (
                    str(boundary_row['doc_id']) if boundary_row else None
                ),
                'dataset': dataset,
                'dense_hit_at_100': str(doc_id) in dense_docs,
                'event_in_m675': key in m675_keys,
                'positive_doc_features': row_features(row),
                'positive_doc_id': str(doc_id),
                'query_atom_ids': query.atom_ids,
                'query_atom_impacts': query.atom_impacts,
                'query_id': query.query_id,
                'rel_score': float(rel_score),
                'split': query_split,
                'split_bucket': query_bucket,
            }
            raw_events.append(event)
            support_jobs.append((event, str(doc_id), event['boundary_doc_id']))

    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    for event, positive_id, boundary_id in support_jobs:
        event['positive_support'] = support_stats(
            doc_atoms=doc_atoms.get(positive_id),
            doc_atom_head=args.support_head,
            query_atom_ids=event['query_atom_ids'],
            query_atom_impacts=event['query_atom_impacts'],
        )
        event['boundary_support'] = support_stats(
            doc_atoms=doc_atoms.get(boundary_id) if boundary_id else None,
            doc_atom_head=args.support_head,
            query_atom_ids=event['query_atom_ids'],
            query_atom_impacts=event['query_atom_impacts'],
        )
        event['teacher_sources'] = positive_sources(
            bm25_positive_rank=args.bm25_positive_rank,
            dense_hit_at_100=bool(event['dense_hit_at_100']),
            event_in_m675=bool(event['event_in_m675']),
            features=event['positive_doc_features'],
            support=event['positive_support'],
            support_shared_min=args.support_shared_min,
        )
        for source in event['teacher_sources']:
            counters[f'source_{source}'] += 1

    return raw_events, dict(counters)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_events(events: list[dict[str, Any]], counters: dict[str, Any]) -> dict[str, Any]:
    event_count = len(events)
    dense_miss_events = [
        event for event in events
        if not event['dense_hit_at_100']
    ]
    bm25_high_rank = [
        event for event in events
        if 'bm25_high_rank_positive' in event['teacher_sources']
    ]
    support_shared = [
        event for event in events
        if 'support_shared_positive' in event['teacher_sources']
    ]
    m675_overlap = [
        event for event in events
        if event['event_in_m675']
    ]
    train_events = [event for event in events if event['split'] == 'train']
    holdout_events = [event for event in events if event['split'] == 'holdout']
    shared_counts = [
        float(event['positive_support']['shared_atom_count'])
        for event in events
    ]
    bm25_ranks = [
        float(event['positive_doc_features']['bm25_rank'])
        for event in events
        if event['positive_doc_features']['bm25_rank'] is not None
    ]
    return {
        **query_summary_from_counter(Counter(counters)),
        'bm25_high_rank_event_count': len(bm25_high_rank),
        'bm25_high_rank_event_share': share(len(bm25_high_rank), event_count),
        'dense_miss_event_count': len(dense_miss_events),
        'dense_miss_event_share': share(len(dense_miss_events), event_count),
        'event_count': event_count,
        'holdout_event_count': len(holdout_events),
        'm675_overlap_count': len(m675_overlap),
        'm675_overlap_share': share(len(m675_overlap), event_count),
        'mean_bm25_rank': mean(bm25_ranks),
        'mean_shared_atom_count': mean(shared_counts),
        'support_shared_event_count': len(support_shared),
        'support_shared_event_share': share(len(support_shared), event_count),
        'train_event_count': len(train_events),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# M681 Broader Retrieval-Constrained Teacher',
        '',
        'M681 broadens M675 from M674-promoted events to all native top1000 '
        'qrels positives that are under-ranked outside top100.',
        '',
        '## Macro Summary',
        '',
        f"- Positive qrels scanned: `{summary['positive_qrels']}`",
        f"- Top100 positives: `{summary['top100_positive']}`",
        f"- Under-ranked positive events: `{summary['event_count']}`",
        f"- Candidate-miss positives: `{summary['candidate_miss_positive']}`",
        f"- Dense-miss event share: `{summary['dense_miss_event_share']:.6f}`",
        f"- BM25 high-rank event share: `{summary['bm25_high_rank_event_share']:.6f}`",
        f"- M675 overlap share: `{summary['m675_overlap_share']:.6f}`",
        f"- Train/holdout events: `{summary['train_event_count']}` / "
        f"`{summary['holdout_event_count']}`",
        '',
        '## Dataset Summary',
        '',
        '| Dataset | Positives | Top100 | Under-ranked | Candidate miss | '
        'Dense-miss share | BM25-high share | M675 overlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['dataset_summaries']:
        item = row['summary']
        lines.append(
            f"| `{row['dataset']}` | "
            f"{item['positive_qrels']} | "
            f"{item['top100_positive']} | "
            f"{item['event_count']} | "
            f"{item['candidate_miss_positive']} | "
            f"{item['dense_miss_event_share']:.6f} | "
            f"{item['bm25_high_rank_event_share']:.6f} | "
            f"{item['m675_overlap_share']:.6f} |"
        )
    lines.extend([
        '',
        '## Decision',
        '',
        interpretation(payload),
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    if summary['event_count'] <= 0:
        return (
            'No broader under-ranked positives were found. Stop this teacher '
            'route and inspect candidate generation instead.'
        )
    if summary['event_count'] <= summary['m675_overlap_count']:
        return (
            'M681 did not broaden beyond M675. Do not train from this surface.'
        )
    return (
        'M681 confirms that M675 was too narrow. The broader top1000 qrels '
        'teacher gives substantially more under-ranked positives and should be '
        'used before deepening the generated-posting compiler. The next stage '
        'should train a conservative query-side compiler on this broader '
        'teacher and evaluate only through full native shared15 gates.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    m675_keys = load_m675_keys(args.m675_events)
    all_events = []
    dataset_summaries = []
    counters: Counter[str] = Counter()
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            events, dataset_counters = build_dataset_events(
                conn,
                args=args,
                dataset=dataset,
                m675_keys=m675_keys,
            )
            all_events.extend(events)
            counters.update(dataset_counters)
            dataset_summaries.append({
                'dataset': dataset,
                'summary': summarize_events(events, dataset_counters),
            })
    output_jsonl = args.output_jsonl or args.output_root / 'm681_teacher_events.jsonl'
    output_json = args.output_json or args.output_root / 'm681_teacher_summary.json'
    output_md = args.output_md or args.output_root / 'm681_teacher_summary.md'
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open('w', encoding='utf-8') as handle:
        for event in all_events:
            handle.write(json.dumps(event, sort_keys=True) + '\n')
    payload = {
        'config': {
            'bm25_positive_rank': args.bm25_positive_rank,
            'candidate_k': args.candidate_k,
            'holdout_bucket': args.holdout_bucket,
            'split_buckets': args.split_buckets,
            'support_head': args.support_head,
            'support_shared_min': args.support_shared_min,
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
        'schema': 'm681_broader_retrieval_teacher_v1',
        'summary': summarize_events(all_events, dict(counters)),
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
        'events': payload['summary']['event_count'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
