#!/usr/bin/env python3
"""M1177 export tail rank-distillation supervision.

M1175 showed a clean oracle ceiling for tail rank-teacher rows, while M1176
showed the current deployable selector cannot recover that ceiling.  M1177
therefore exports pair/listwise supervision from doc-level rank movements:

- positive movement pairs from M1174 `tail_rank_teacher` rows;
- harm-penalty pairs from M1174 `tail_harm` rows.

The export is an evidence artifact for the next training objective, not a new
runtime gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import make_stream_namespace
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import protected_tail_order
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from evaluate_p1_native_atoms_pg import load_qrels
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1166_ROOT = Path('runs/m1166_direct_action_witness_teacher_v1')
DEFAULT_M1174_ROOT = Path('runs/m1174_tail_doc_teacher_movement_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1177_tail_rank_distill_supervision_v1')
RANK_MISSING = 101


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export tail rank-distillation supervision pairs.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1166-root', type=Path, default=DEFAULT_M1166_ROOT)
    parser.add_argument('--m1174-root', type=Path, default=DEFAULT_M1174_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--max-pairs-per-query', type=int, default=512)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def rank_map(docs: list[str]) -> dict[str, int]:
    return {doc_id: rank for rank, doc_id in enumerate(docs, start=1)}


def rank_of(ranks: dict[str, int], doc_id: str) -> int:
    return int(ranks.get(doc_id, RANK_MISSING))


def docs_from_rows(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row['doc_id']) for row in rows]


def action_protect_k(action: str) -> int:
    if action == 'protect5':
        return 5
    if action == 'protect20':
        return 20
    raise ValueError(f'action does not have protect_k: {action}')


def selected_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    payload = load_json(args.m1166_root / 'direct_action_witness_teacher.json')
    rows = list(payload['rows'])
    requested = {
        item.strip()
        for item in args.datasets.split(',')
        if item.strip()
    }
    if requested:
        rows = [row for row in rows if str(row['dataset']) in requested]
    if args.limit_queries > 0:
        rows = rows[:args.limit_queries]
    return rows


def m1174_map(args: argparse.Namespace) -> dict[tuple[str, str], dict[str, Any]]:
    payload = load_json(args.m1174_root / 'tail_doc_teacher_movement.json')
    return {
        (str(row['dataset']), str(row['query_id'])): row
        for row in payload['rows']
    }


def rows_by_doc(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['doc_id']): row for row in rows}


def numeric(value: Any) -> float:
    if value is None:
        return 0.0
    return float(value)


def doc_feature(
    *,
    doc_id: str,
    qrel: float,
    base_ranks: dict[str, int],
    direct_ranks: dict[str, int],
    tail_ranks: dict[str, int],
    base_rows: dict[str, dict[str, Any]],
    tail_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    base = base_rows.get(doc_id, {})
    tail = tail_rows.get(doc_id, {})
    return {
        'base_bm25_rank': rank_of(base_ranks, doc_id),
        'base_bm25_score': numeric(base.get('bm25_score')),
        'base_p1_rank': numeric(base.get('p1_rank')) or RANK_MISSING,
        'base_p1_score': numeric(base.get('p1_score')),
        'base_rank': rank_of(base_ranks, doc_id),
        'base_source_count': numeric(base.get('source_count')),
        'direct_rank': rank_of(direct_ranks, doc_id),
        'doc_id': doc_id,
        'qrel': float(qrel),
        'tail_bm25_rank': rank_of(tail_ranks, doc_id),
        'tail_bm25_score': numeric(tail.get('bm25_score')),
        'tail_p1_rank': numeric(tail.get('p1_rank')) or RANK_MISSING,
        'tail_p1_score': numeric(tail.get('p1_score')),
        'tail_rank': rank_of(tail_ranks, doc_id),
        'tail_source_count': numeric(tail.get('source_count')),
    }


def pair_examples(
    *,
    dataset: str,
    query_id: str,
    teacher_class: str,
    union_docs: list[str],
    qrels: dict[str, float],
    direct_ranks: dict[str, int],
    tail_ranks: dict[str, int],
    max_pairs: int,
) -> tuple[list[dict[str, Any]], int]:
    examples = []
    source = ''
    for pos_doc in union_docs:
        pos_rel = float(qrels.get(pos_doc, 0.0))
        if pos_rel <= 0.0:
            continue
        for neg_doc in union_docs:
            if neg_doc == pos_doc:
                continue
            neg_rel = float(qrels.get(neg_doc, 0.0))
            if pos_rel <= neg_rel:
                continue
            direct_margin = (
                rank_of(direct_ranks, neg_doc)
                - rank_of(direct_ranks, pos_doc)
            )
            tail_margin = (
                rank_of(tail_ranks, neg_doc)
                - rank_of(tail_ranks, pos_doc)
            )
            movement = tail_margin - direct_margin
            if teacher_class == 'tail_rank_teacher' and movement > 0:
                source = 'rank_teacher_positive'
            elif teacher_class == 'tail_harm' and movement < 0:
                source = 'harm_penalty'
            else:
                continue
            examples.append({
                'dataset': dataset,
                'direct_margin': direct_margin,
                'movement': movement,
                'neg_doc_id': neg_doc,
                'neg_qrel': neg_rel,
                'pos_doc_id': pos_doc,
                'pos_qrel': pos_rel,
                'qrel_gap': pos_rel - neg_rel,
                'query_id': query_id,
                'source': source,
                'tail_margin': tail_margin,
                'teacher_class': teacher_class,
                'weight': (pos_rel - neg_rel) * abs(float(movement)),
            })
    examples.sort(
        key=lambda row: (float(row['weight']), abs(int(row['movement']))),
        reverse=True,
    )
    total = len(examples)
    if max_pairs > 0:
        examples = examples[:max_pairs]
    return examples, total


def evaluate_dataset(
    args: argparse.Namespace,
    *,
    conn: psycopg.Connection[Any],
    dataset: str,
    doc_table: str,
    rows: list[dict[str, Any]],
    teacher_rows: dict[tuple[str, str], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    base_args = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1129',
    )
    tail_args = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1137',
    )
    query_id_args = argparse.Namespace(
        limit_queries=0,
        query_id_field='id',
        query_ids_file=None,
    )
    base_queries = load_query_map(query_id_args, base_args.query_atoms_jsonl)
    tail_queries = load_query_map(query_id_args, tail_args.query_atoms_jsonl)
    qrels_by_query = load_qrels(conn, schema=args.base_schema, dataset=dataset)
    listwise_rows = []
    pair_rows = []
    query_rows = []
    for witness in rows:
        query_id = str(witness['query_id'])
        key = (dataset, query_id)
        if key not in teacher_rows:
            continue
        if query_id not in base_queries or query_id not in tail_queries:
            continue
        if query_id not in qrels_by_query:
            continue
        teacher = teacher_rows[key]
        teacher_class = str(teacher['teacher_class'])
        qrels = qrels_by_query[query_id]
        base_ordered = order_rows(
            stream_feature_rows(
                conn,
                args=base_args,
                backend='table',
                doc_ord_map_table='',
                query=base_queries[query_id],
            ),
            alpha=0.60,
            gamma=1.00,
            mode='m1132',
        )
        tail_ordered = order_rows(
            stream_feature_rows(
                conn,
                args=tail_args,
                backend='table',
                doc_ord_map_table='',
                query=tail_queries[query_id],
            ),
            alpha=0.50,
            gamma=0.50,
            mode='m1132',
        )
        base_docs = docs_from_rows(base_ordered)
        tail_docs = docs_from_rows(tail_ordered)
        direct_docs = protected_tail_order(
            base_docs=base_docs,
            protect_top_k=action_protect_k(str(witness['action'])),
            tail_docs=tail_docs,
        )
        base_top100 = base_docs[:100]
        tail_top100 = tail_docs[:100]
        direct_top100 = direct_docs[:100]
        union_docs = sorted(
            set(direct_top100) | set(tail_top100),
            key=lambda doc_id: (
                min(
                    direct_top100.index(doc_id)
                    if doc_id in direct_top100 else RANK_MISSING,
                    tail_top100.index(doc_id)
                    if doc_id in tail_top100 else RANK_MISSING,
                ),
                doc_id,
            ),
        )
        base_ranks = rank_map(base_top100)
        tail_ranks = rank_map(tail_top100)
        direct_ranks = rank_map(direct_top100)
        base_row_map = rows_by_doc(base_ordered)
        tail_row_map = rows_by_doc(tail_ordered)
        for doc_id in union_docs:
            listwise_rows.append({
                'dataset': dataset,
                'm1166_class': str(witness['class']),
                'query_id': query_id,
                'teacher_class': teacher_class,
                **doc_feature(
                    doc_id=doc_id,
                    qrel=float(qrels.get(doc_id, 0.0)),
                    base_ranks=base_ranks,
                    direct_ranks=direct_ranks,
                    tail_ranks=tail_ranks,
                    base_rows=base_row_map,
                    tail_rows=tail_row_map,
                ),
            })
        pairs, total_pairs = pair_examples(
            dataset=dataset,
            query_id=query_id,
            teacher_class=teacher_class,
            union_docs=union_docs,
            qrels=qrels,
            direct_ranks=direct_ranks,
            tail_ranks=tail_ranks,
            max_pairs=args.max_pairs_per_query,
        )
        pair_rows.extend(pairs)
        query_rows.append({
            'dataset': dataset,
            'emitted_pair_count': len(pairs),
            'm1166_class': str(witness['class']),
            'query_id': query_id,
            'teacher_class': teacher_class,
            'total_pair_count': total_pairs,
            'union_doc_count': len(union_docs),
        })
    return listwise_rows, pair_rows, query_rows


def summarize(
    *,
    listwise_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_dataset = defaultdict(Counter)
    for row in pair_rows:
        by_dataset[str(row['dataset'])][str(row['source'])] += 1
    return {
        'dataset_pair_counts': {
            dataset: dict(counter)
            for dataset, counter in sorted(by_dataset.items())
        },
        'listwise_doc_count': len(listwise_rows),
        'pair_count': len(pair_rows),
        'pair_source_counts': dict(Counter(row['source'] for row in pair_rows)),
        'query_count': len(query_rows),
        'query_pair_summary': {
            'emitted_pair_count': sum(
                int(row['emitted_pair_count']) for row in query_rows
            ),
            'query_with_pairs': sum(
                int(row['emitted_pair_count']) > 0 for row in query_rows
            ),
            'total_pair_count_before_cap': sum(
                int(row['total_pair_count']) for row in query_rows
            ),
        },
        'teacher_class_counts': dict(
            Counter(row['teacher_class'] for row in query_rows),
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    selected = selected_rows(args)
    teacher_rows = m1174_map(args)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_dataset[str(row['dataset'])].append(row)
    doc_tables = fetch_doc_tables(args)
    listwise_rows = []
    pair_rows = []
    query_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, dataset_rows in sorted(by_dataset.items()):
            if dataset not in doc_tables:
                continue
            listwise, pairs, queries = evaluate_dataset(
                args,
                conn=conn,
                dataset=dataset,
                doc_table=doc_tables[dataset],
                rows=dataset_rows,
                teacher_rows=teacher_rows,
            )
            listwise_rows.extend(listwise)
            pair_rows.extend(pairs)
            query_rows.extend(queries)
    return {
        'listwise_rows': listwise_rows,
        'pair_rows': pair_rows,
        'query_rows': query_rows,
        'schema': 'm1177_tail_rank_distill_supervision_v1',
        'summary': summarize(
            listwise_rows=listwise_rows,
            pair_rows=pair_rows,
            query_rows=query_rows,
        ),
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# M1177 Tail Rank-Distillation Supervision',
        '',
        'M1177 exports qrel-aware pair/listwise supervision from M1174',
        'doc-level rank movements.  This is an objective-design artifact, not a',
        'runtime gate.',
        '',
        f'- query_count: `{summary["query_count"]}`',
        f'- listwise_doc_count: `{summary["listwise_doc_count"]}`',
        f'- pair_count: `{summary["pair_count"]}`',
        f'- pair_source_counts: `{summary["pair_source_counts"]}`',
        f'- teacher_class_counts: `{summary["teacher_class_counts"]}`',
        f'- query_pair_summary: `{summary["query_pair_summary"]}`',
        '',
        '## Pair Counts By Dataset',
        '',
        '| Dataset | rank_teacher_positive | harm_penalty |',
        '| --- | ---: | ---: |',
    ]
    for dataset, counts in summary['dataset_pair_counts'].items():
        lines.append(
            f'| `{dataset}` | {counts.get("rank_teacher_positive", 0)} | '
            f'{counts.get("harm_penalty", 0)} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- `rank_teacher_positive` pairs are qrel-correct ordering improvements',
        '  observed on M1174 `tail_rank_teacher` rows.',
        '- `harm_penalty` pairs are qrel-correct ordering constraints that tail',
        '  violates on M1174 `tail_harm` rows.',
        '- If this export has enough positive and harm pairs across datasets, the',
        '  next branch should train a small rank-distillation baseline before',
        '  any larger compiler training.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    write_jsonl(args.output_root / 'listwise_docs.jsonl', payload['listwise_rows'])
    write_jsonl(args.output_root / 'pair_examples.jsonl', payload['pair_rows'])
    write_jsonl(args.output_root / 'query_summary.jsonl', payload['query_rows'])
    compact = {
        'schema': payload['schema'],
        'summary': payload['summary'],
    }
    (args.output_root / 'tail_rank_distill_supervision.json').write_text(
        json.dumps(compact, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', compact)
    print(json.dumps(compact['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
