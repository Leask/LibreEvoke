#!/usr/bin/env python3
"""M1182 atom-level delta decomposition for M1177 pairs.

M1181 showed that pair movement is moderately visible in P1 score margins.
M1182 decomposes the raw posting dot-product margin delta from M1129 to M1137:

    base  = q1129 · d1129
    tail  = q1137 · d1137
    delta = query_only + doc_only + joint_interaction

This checks whether the next compiler target should focus on query atom
changes, doc/output atom changes, or their interaction.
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
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import make_stream_namespace
from evaluate_p1_native_atoms_pg import parse_relation
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1177_ROOT = Path('runs/m1177_tail_rank_distill_supervision_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1182_atom_delta_decomposition_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Decompose M1129->M1137 atom deltas for M1177 pairs.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1177-root', type=Path, default=DEFAULT_M1177_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--limit-pairs', type=int, default=0)
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def atom_map(ids: list[Any], impacts: list[Any]) -> dict[int, float]:
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(ids, impacts)
        if float(impact) != 0.0
    }


def dot(left: dict[int, float], right: dict[int, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(atom_id, 0.0) for atom_id, value in left.items())


def margin(
    query: dict[int, float],
    pos_doc: dict[int, float],
    neg_doc: dict[int, float],
) -> float:
    return dot(query, pos_doc) - dot(query, neg_doc)


def read_query_atoms(path: Path) -> dict[str, dict[int, float]]:
    queries = {}
    for row in read_jsonl(path):
        query_id = str(row.get('id') or row.get('doc_id'))
        impacts = row.get('atom_impacts') or row.get('atom_weights')
        if not isinstance(row.get('atom_ids'), list):
            continue
        if not isinstance(impacts, list):
            continue
        queries[query_id] = atom_map(row['atom_ids'], impacts)
    return queries


def fetch_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    relation: str,
    doc_ids: set[str],
) -> dict[str, dict[int, float]]:
    if not doc_ids:
        return {}
    schema_name, table_name = parse_relation(relation)
    rows = conn.execute(
        sql.SQL("""
            SELECT doc_id, atom_ids, atom_impacts
            FROM {}.{}
            WHERE doc_id = ANY(%s)
        """).format(sql.Identifier(schema_name), sql.Identifier(table_name)),
        (list(sorted(doc_ids)),),
    ).fetchall()
    return {
        str(doc_id): atom_map(atom_ids, atom_impacts)
        for doc_id, atom_ids, atom_impacts in rows
    }


def selected_pairs(args: argparse.Namespace) -> list[dict[str, Any]]:
    pairs = read_jsonl(args.m1177_root / 'pair_examples.jsonl')
    requested = {
        item.strip()
        for item in args.datasets.split(',')
        if item.strip()
    }
    if requested:
        pairs = [row for row in pairs if str(row['dataset']) in requested]
    if args.limit_pairs > 0:
        pairs = pairs[:args.limit_pairs]
    return pairs


def expected_sign(source: str) -> float:
    if source == 'rank_teacher_positive':
        return 1.0
    if source == 'harm_penalty':
        return -1.0
    return 0.0


def dominant_component(row: dict[str, float]) -> str:
    components = {
        'doc_only': abs(row['doc_only_delta']),
        'joint': abs(row['joint_delta']),
        'query_only': abs(row['query_only_delta']),
    }
    return max(components.items(), key=lambda item: item[1])[0]


def decompose_pair(
    pair: dict[str, Any],
    *,
    base_queries: dict[str, dict[int, float]],
    tail_queries: dict[str, dict[int, float]],
    base_docs: dict[str, dict[int, float]],
    tail_docs: dict[str, dict[int, float]],
) -> dict[str, Any] | None:
    query_id = str(pair['query_id'])
    pos_id = str(pair['pos_doc_id'])
    neg_id = str(pair['neg_doc_id'])
    if query_id not in base_queries or query_id not in tail_queries:
        return None
    if pos_id not in base_docs or neg_id not in base_docs:
        return None
    if pos_id not in tail_docs or neg_id not in tail_docs:
        return None
    qb = base_queries[query_id]
    qt = tail_queries[query_id]
    dbp = base_docs[pos_id]
    dbn = base_docs[neg_id]
    dtp = tail_docs[pos_id]
    dtn = tail_docs[neg_id]
    base_margin = margin(qb, dbp, dbn)
    tail_margin = margin(qt, dtp, dtn)
    query_only = margin(qt, dbp, dbn) - base_margin
    doc_only = margin(qb, dtp, dtn) - base_margin
    joint = tail_margin - base_margin - query_only - doc_only
    total = tail_margin - base_margin
    q_added = {atom_id: value for atom_id, value in qt.items() if atom_id not in qb}
    q_removed = {atom_id: value for atom_id, value in qb.items() if atom_id not in qt}
    q_shared_delta = {
        atom_id: qt[atom_id] - qb[atom_id]
        for atom_id in set(qb) & set(qt)
        if qt[atom_id] != qb[atom_id]
    }
    out = {
        **pair,
        'base_raw_margin': base_margin,
        'doc_only_delta': doc_only,
        'dominant_component': '',
        'expected_sign': expected_sign(str(pair['source'])),
        'joint_delta': joint,
        'q_added_tail_doc_delta': margin(q_added, dtp, dtn),
        'q_removed_base_doc_delta': margin(q_removed, dbp, dbn),
        'q_shared_delta_tail_doc_delta': margin(q_shared_delta, dtp, dtn),
        'query_added_count': len(q_added),
        'query_only_delta': query_only,
        'query_removed_count': len(q_removed),
        'query_shared_delta_count': len(q_shared_delta),
        'tail_raw_margin': tail_margin,
        'total_raw_delta': total,
    }
    out['dominant_component'] = dominant_component(out)
    out['aligned_raw_delta'] = (
        out['expected_sign'] * out['total_raw_delta'] > 0.0
    )
    return out


def evaluate_dataset(
    args: argparse.Namespace,
    *,
    conn: psycopg.Connection[Any],
    dataset: str,
    doc_table: str,
    pairs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    needed_docs = {
        str(pair['pos_doc_id'])
        for pair in pairs
    } | {
        str(pair['neg_doc_id'])
        for pair in pairs
    }
    base_ns = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1129',
    )
    tail_ns = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1137',
    )
    base_queries = read_query_atoms(base_ns.query_atoms_jsonl)
    tail_queries = read_query_atoms(tail_ns.query_atoms_jsonl)
    base_docs = fetch_doc_atoms(
        conn,
        relation=base_ns.doc_atom_table,
        doc_ids=needed_docs,
    )
    tail_docs = fetch_doc_atoms(
        conn,
        relation=tail_ns.doc_atom_table,
        doc_ids=needed_docs,
    )
    out = []
    for pair in pairs:
        row = decompose_pair(
            pair,
            base_queries=base_queries,
            tail_queries=tail_queries,
            base_docs=base_docs,
            tail_docs=tail_docs,
        )
        if row is not None:
            out.append(row)
    return out


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def rate(values: list[bool]) -> float:
    return mean([float(value) for value in values])


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'aligned_raw_delta_rate': rate([
            bool(row['aligned_raw_delta']) for row in rows
        ]),
        'count': len(rows),
        'dominant_component_counts': dict(Counter(
            str(row['dominant_component']) for row in rows
        )),
        'mean_abs_doc_only_delta': mean([
            abs(float(row['doc_only_delta'])) for row in rows
        ]),
        'mean_abs_joint_delta': mean([
            abs(float(row['joint_delta'])) for row in rows
        ]),
        'mean_abs_query_only_delta': mean([
            abs(float(row['query_only_delta'])) for row in rows
        ]),
        'mean_doc_only_delta': mean([
            float(row['doc_only_delta']) for row in rows
        ]),
        'mean_joint_delta': mean([
            float(row['joint_delta']) for row in rows
        ]),
        'mean_q_added_tail_doc_delta': mean([
            float(row['q_added_tail_doc_delta']) for row in rows
        ]),
        'mean_q_removed_base_doc_delta': mean([
            float(row['q_removed_base_doc_delta']) for row in rows
        ]),
        'mean_q_shared_delta_tail_doc_delta': mean([
            float(row['q_shared_delta_tail_doc_delta']) for row in rows
        ]),
        'mean_query_added_count': mean([
            float(row['query_added_count']) for row in rows
        ]),
        'mean_query_only_delta': mean([
            float(row['query_only_delta']) for row in rows
        ]),
        'mean_query_removed_count': mean([
            float(row['query_removed_count']) for row in rows
        ]),
        'mean_query_shared_delta_count': mean([
            float(row['query_shared_delta_count']) for row in rows
        ]),
        'mean_tail_raw_minus_base_raw': mean([
            float(row['total_raw_delta']) for row in rows
        ]),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset_source: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source = str(row['source'])
        dataset = str(row['dataset'])
        by_source[source].append(row)
        by_dataset_source[(dataset, source)].append(row)
    return {
        'by_dataset_source': {
            f'{dataset}::{source}': summarize_group(group)
            for (dataset, source), group in sorted(by_dataset_source.items())
        },
        'by_source': {
            source: summarize_group(group)
            for source, group in sorted(by_source.items())
        },
        'pair_count': len(rows),
        'pair_source_counts': dict(Counter(str(row['source']) for row in rows)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    pairs = selected_pairs(args)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        by_dataset[str(pair['dataset'])].append(pair)
    doc_tables = fetch_doc_tables(args)
    rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, dataset_pairs in sorted(by_dataset.items()):
            if dataset not in doc_tables:
                continue
            rows.extend(evaluate_dataset(
                args,
                conn=conn,
                dataset=dataset,
                doc_table=doc_tables[dataset],
                pairs=dataset_pairs,
            ))
    return {
        'rows': rows,
        'schema': 'm1182_atom_delta_decomposition_v1',
        'summary': summarize(rows),
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# M1182 Atom Delta Decomposition',
        '',
        'M1182 decomposes M1129->M1137 raw posting margin deltas into',
        'query-only, doc-only, and joint interaction components for M1177',
        'pair examples.',
        '',
        f'- pair_count: `{summary["pair_count"]}`',
        f'- pair_source_counts: `{summary["pair_source_counts"]}`',
        '',
        '## By Source',
        '',
        '| Source | Count | Raw aligned | Dominant | Query-only | Doc-only | Joint | '
        'Abs query | Abs doc | Abs joint | Q added | Q removed | Q changed |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for source, row in summary['by_source'].items():
        lines.append(
            f'| `{source}` | {row["count"]} | '
            f'{row["aligned_raw_delta_rate"]:.3f} | '
            f'`{row["dominant_component_counts"]}` | '
            f'{row["mean_query_only_delta"]:+.6f} | '
            f'{row["mean_doc_only_delta"]:+.6f} | '
            f'{row["mean_joint_delta"]:+.6f} | '
            f'{row["mean_abs_query_only_delta"]:+.6f} | '
            f'{row["mean_abs_doc_only_delta"]:+.6f} | '
            f'{row["mean_abs_joint_delta"]:+.6f} | '
            f'{row["mean_query_added_count"]:.2f} | '
            f'{row["mean_query_removed_count"]:.2f} | '
            f'{row["mean_query_shared_delta_count"]:.2f} |'
        )
    lines.extend([
        '',
        '## By Dataset And Source',
        '',
        '| Dataset::Source | Count | Raw aligned | Dominant | Total delta |',
        '| --- | ---: | ---: | --- | ---: |',
    ])
    for key, row in summary['by_dataset_source'].items():
        lines.append(
            f'| `{key}` | {row["count"]} | '
            f'{row["aligned_raw_delta_rate"]:.3f} | '
            f'`{row["dominant_component_counts"]}` | '
            f'{row["mean_tail_raw_minus_base_raw"]:+.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Query-only dominance means the next compiler target should focus on',
        '  query atom generation.',
        '- Doc-only dominance means the next target belongs in the doc/output',
        '  atom surface, not a query-side runtime patch.',
        '- Joint dominance means the useful signal depends on matched query/doc',
        '  atom geometry and needs an output-shape compiler rather than a simple',
        '  marginal atom selector.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'atom_delta_decomposition.json').write_text(
        json.dumps({
            'schema': payload['schema'],
            'summary': payload['summary'],
        }, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    with (args.output_root / 'pair_decomposition.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for row in payload['rows']:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
