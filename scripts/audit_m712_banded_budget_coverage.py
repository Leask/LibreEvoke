#!/usr/bin/env python3
"""Audit deterministic head+tail budget compression for target coverage.

M711 showed that b384 misses target atoms because they are deep under the
current candidate order. M712 tests whether a fixed banded budget can recover
more target atoms without training: keep some head atoms, then spread the rest
of the budget across the deeper candidate list.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m706_budgeted_selector_failure import add_bucket
from audit_m706_budgeted_selector_failure import oracle_rows
from audit_m706_budgeted_selector_failure import summarize_counter
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m705_budgeted_set_selector import QueryEntry
from train_m705_budgeted_set_selector import collect_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m712_banded_budget_coverage_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    head: int
    name: str
    tail_start: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M712 banded budget target coverage.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='arguana,cqadupstack,fiqa,scidocs')
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=0.0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=0)
    parser.add_argument('--doc-atom-head', type=int, default=48)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=0)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--budget', type=int, default=384)
    parser.add_argument('--heads', default='0,64,128,192,256,320,384')
    parser.add_argument('--tail-starts', default='1,193,385')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def collect_entries(args: argparse.Namespace) -> list[QueryEntry]:
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    entries = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            entries.extend(collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
            ))
    return entries


def variants(args: argparse.Namespace) -> list[Variant]:
    rows = []
    for head in parse_ints(args.heads):
        if head > args.budget:
            continue
        if head == args.budget:
            rows.append(Variant(
                budget=args.budget,
                head=head,
                name=f'head{head}',
                tail_start=head + 1,
            ))
            continue
        for tail_start in parse_ints(args.tail_starts):
            start = max(head + 1, tail_start)
            rows.append(Variant(
                budget=args.budget,
                head=head,
                name=f'head{head}_tail{start}',
                tail_start=start,
            ))
    return rows


def evenly_spaced_indices(start: int, stop: int, count: int) -> list[int]:
    if count <= 0 or start >= stop:
        return []
    available = stop - start
    if count >= available:
        return list(range(start, stop))
    if count == 1:
        return [start]
    result = []
    for idx in range(count):
        position = start + round(idx * (available - 1) / (count - 1))
        result.append(int(position))
    return sorted(set(result))


def selected_rows(entry: QueryEntry, variant: Variant) -> list[dict[str, Any]]:
    rows = entry.candidate_rows
    selected = list(rows[:variant.head])
    remaining = variant.budget - len(selected)
    # Convert 1-based rank to 0-based index.
    start = max(0, variant.tail_start - 1)
    tail_indices = evenly_spaced_indices(start, len(rows), remaining)
    seen = {int(row['atom_id']) for row in selected}
    for index in tail_indices:
        row = rows[index]
        atom_id = int(row['atom_id'])
        if atom_id in seen:
            continue
        selected.append(row)
        seen.add(atom_id)
    return selected[:variant.budget]


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    entries = collect_entries(args)
    variant_rows = variants(args)
    counters = {
        'all': {variant.name: Counter() for variant in variant_rows},
        'eval': {variant.name: Counter() for variant in variant_rows},
        'train': {variant.name: Counter() for variant in variant_rows},
    }
    for entry in entries:
        oracle = oracle_rows(entry)
        split_bucket = 'train' if entry.split == 'train' else 'eval'
        for variant in variant_rows:
            selected = selected_rows(entry, variant)
            oracle_selected = oracle[:variant.budget]
            for bucket in ('all', split_bucket):
                add_bucket(
                    counters[bucket][variant.name],
                    budget=variant.budget,
                    entry=entry,
                    learned_rows=selected,
                    oracle_selected=oracle_selected,
                    scored_rows=entry.candidate_rows,
                )
    surfaces = {
        surface: {
            variant.name: summarize_counter(
                counters[surface][variant.name],
                variant.budget,
            )
            for variant in variant_rows
        }
        for surface in counters
    }
    payload = {
        'config': {
            'budget': args.budget,
            'datasets': sorted(set(entry.dataset for entry in entries)),
            'heads': list(parse_ints(args.heads)),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'tail_starts': list(parse_ints(args.tail_starts)),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm712_banded_budget_coverage_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def best_rows(rows: dict[str, Any], limit: int = 12) -> list[tuple[str, Any]]:
    return sorted(
        rows.items(),
        key=lambda item: (
            -float(item[1]['learned_target_recall']),
            float(item[1]['learned_negative_only_share']),
            -float(item[1]['learned_oracle_overlap_share']),
            item[0],
        ),
    )[:limit]


def interpret(payload: dict[str, Any]) -> str:
    name, row = best_rows(payload['surfaces']['eval'], limit=1)[0]
    head = payload['surfaces']['eval'].get('head384', {})
    lift = (
        float(row['learned_target_recall'])
        - float(head.get('learned_target_recall') or 0.0)
    )
    return (
        f'M712 best banded selector {name} reaches target recall '
        f"{row['learned_target_recall']:.6f}, lift over head384 "
        f"{lift:.6f}, negative-only {row['learned_negative_only_share']:.6f}."
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M712 Banded Budget Coverage',
        '',
        (
            'M712 tests deterministic head+tail budget compression. It uses '
            'no training and no native reranking.'
        ),
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface.title()} Surface',
            '',
            '| Variant | Target recall | Oracle target recall | Negative-only | Oracle overlap |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        for name, row in best_rows(payload['surfaces'][surface], limit=16):
            lines.append(
                f"| `{name}` | {row['learned_target_recall']:.6f} | "
                f"{row['oracle_target_recall']:.6f} | "
                f"{row['learned_negative_only_share']:.6f} | "
                f"{row['learned_oracle_overlap_share']:.6f} |"
            )
        lines.append('')
    lines.extend([
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    payload = evaluate(args)
    output_json = args.output_json or args.output_root / 'm712_summary.json'
    output_md = args.output_md or args.output_root / 'm712_report.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
    }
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
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
