#!/usr/bin/env python3
"""Audit qrel-positive rank complementarity for M1917 parent selection."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


SPARSE_ROUTES = ('p1', 'm1914', 'opensearch')
ROUTES = SPARSE_ROUTES + ('dense_teacher',)
DEPTHS = (100, 1000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--dense-root', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='fiqa,arguana,nfcorpus,scifact',
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sparse_ranks(path: Path) -> dict[str, dict[str, int | None]]:
    output = {}
    for row in read_jsonl(path):
        output[str(row['query_id'])] = {
            str(item['doc_id']): (
                int(item['rank']) if item['rank'] is not None else None
            )
            for item in row['relevant_docs']
        }
    return output


def dense_rankings(path: Path) -> dict[str, dict[str, int]]:
    output = {}
    for row in read_jsonl(path):
        query_id = str(row.get('query_id') or row.get('id'))
        doc_ids = row.get('doc_ids') or row.get('ranking')
        if not isinstance(doc_ids, list):
            raise ValueError(f'dense row lacks ranking: {query_id}')
        values = []
        for item in doc_ids:
            if isinstance(item, str):
                values.append(item)
            elif isinstance(item, dict):
                values.append(str(item.get('doc_id') or item.get('id')))
        output[query_id] = {
            doc_id: rank
            for rank, doc_id in enumerate(values, start=1)
        }
    return output


def category(left: bool, right: bool) -> str:
    if left and right:
        return 'both'
    if left:
        return 'left_only'
    if right:
        return 'right_only'
    return 'neither'


def route_pairs() -> list[tuple[str, str]]:
    return [
        tuple(sorted((left, right)))
        for offset, left in enumerate(ROUTES)
        for right in ROUTES[offset + 1:]
    ]


def audit_dataset(
    dataset: str,
    *,
    input_root: Path,
    dense_root: Path,
) -> dict[str, Any]:
    sparse = {
        route: sparse_ranks(
            input_root / dataset / route / 'relevance-trace.jsonl',
        )
        for route in SPARSE_ROUTES
    }
    query_sets = {frozenset(rows) for rows in sparse.values()}
    if len(query_sets) != 1:
        raise ValueError(f'sparse query-set mismatch: {dataset}')
    queries = sorted(next(iter(query_sets)))
    dense = dense_rankings(
        dense_root / dataset / 'dense_rankings.jsonl',
    )
    counts: dict[str, Counter[str]] = {}
    relevant_count = 0
    for left, right in route_pairs():
        for depth in DEPTHS:
            counts[f'{left}_vs_{right}_at_{depth}'] = Counter()
    for query_id in queries:
        reference = sparse['p1'][query_id]
        for route in SPARSE_ROUTES[1:]:
            if set(sparse[route][query_id]) != set(reference):
                raise ValueError(
                    f'relevant-doc mismatch: {dataset}/{query_id}/{route}'
                )
        for doc_id in reference:
            relevant_count += 1
            ranks = {
                route: sparse[route][query_id][doc_id]
                for route in SPARSE_ROUTES
            }
            ranks['dense_teacher'] = dense.get(query_id, {}).get(doc_id)
            for left, right in route_pairs():
                for depth in DEPTHS:
                    left_hit = (
                        ranks[left] is not None and ranks[left] <= depth
                    )
                    right_hit = (
                        ranks[right] is not None and ranks[right] <= depth
                    )
                    key = f'{left}_vs_{right}_at_{depth}'
                    counts[key][category(left_hit, right_hit)] += 1
    return {
        'dataset': dataset,
        'pair_counts': {
            key: dict(value) for key, value in sorted(counts.items())
        },
        'query_count': len(queries),
        'relevant_count': relevant_count,
    }


def combine(rows: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Counter[str]] = {}
    for row in rows:
        for key, values in row['pair_counts'].items():
            totals.setdefault(key, Counter()).update(values)
    dense_gates = {}
    for route in SPARSE_ROUTES:
        key = '_vs_'.join(sorted((route, 'dense_teacher'))) + '_at_100'
        values = totals[key]
        if key.startswith('dense_teacher_'):
            dense_only = values['left_only']
            sparse_only = values['right_only']
        else:
            dense_only = values['right_only']
            sparse_only = values['left_only']
        denominator = max(sum(values.values()), 1)
        dense_gates[route] = {
            'dense_only': dense_only,
            'dense_only_share': dense_only / denominator,
            'pure_pplx_imitation_rejected': (
                sparse_only / denominator > 0.01
            ),
            'sparse_only': sparse_only,
            'sparse_only_share': sparse_only / denominator,
        }
    return {
        'dense_teacher_gates': dense_gates,
        'pair_counts': {
            key: dict(value) for key, value in sorted(totals.items())
        },
        'query_count': sum(row['query_count'] for row in rows),
        'relevant_count': sum(row['relevant_count'] for row in rows),
    }


def render(payload: dict[str, Any]) -> str:
    lines = [
        '# M1917 Parent Complementarity And PPLX Gate',
        '',
        'The dense teacher is the frozen PPLX ranking already used by the P1',
        'line. Qrels are used only to diagnose positive ranks, never to train',
        'or select a checkpoint.',
        '',
        '| Sparse route | Dense-only @100 | Sparse-only @100 | Pure PPLX |',
        '| --- | ---: | ---: | --- |',
    ]
    for route, row in payload['macro']['dense_teacher_gates'].items():
        decision = (
            'reject'
            if row['pure_pplx_imitation_rejected']
            else 'eligible'
        )
        lines.append(
            '| {} | {:.4%} | {:.4%} | {} |'.format(
                route,
                row['dense_only_share'],
                row['sparse_only_share'],
                decision,
            )
        )
    lines.extend(['', '## Per-dataset Pair Counts', ''])
    for row in payload['datasets']:
        lines.extend([
            f"### {row['dataset']}",
            '',
            '```json',
            json.dumps(row['pair_counts'], indent=2, sort_keys=True),
            '```',
            '',
        ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = [
        value.strip() for value in args.datasets.split(',') if value.strip()
    ]
    rows = [
        audit_dataset(
            dataset,
            input_root=args.input_root,
            dense_root=args.dense_root,
        )
        for dataset in datasets
    ]
    payload = {
        'datasets': rows,
        'macro': combine(rows),
        'schema': 'm1917_parent_complementarity_v1',
    }
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render(payload), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
