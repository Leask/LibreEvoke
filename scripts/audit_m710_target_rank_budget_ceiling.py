#!/usr/bin/env python3
"""Audit how deep M704 target atoms are in the existing candidate order.

M705-M709 failed to learn enough target coverage. M710 measures whether target
atoms are merely too deep under the current candidate ordering, or whether the
candidate source itself lacks target coverage.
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

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m705_budgeted_set_selector import QueryEntry
from train_m705_budgeted_set_selector import collect_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m710_target_rank_budget_ceiling_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M710 target rank/budget ceiling.',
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
    parser.add_argument('--budgets', default='24,48,96,192,384,512,768,1024,1536')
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


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def add_entry(
    counters: dict[str, Counter[str]],
    ranks: dict[str, list[float]],
    *,
    budgets: tuple[int, ...],
    entry: QueryEntry,
    surface: str,
) -> None:
    target_atoms = set(entry.target_atoms)
    negative_only = set(entry.negative_only_atoms)
    rank_by_atom = {
        int(row['atom_id']): rank
        for rank, row in enumerate(entry.candidate_rows, start=1)
    }
    visible_target_ranks = [
        rank_by_atom[atom_id]
        for atom_id in target_atoms
        if atom_id in rank_by_atom
    ]
    prefix = surface + '.'
    counters[surface]['queries'] += 1
    counters[surface]['target_atoms'] += len(target_atoms)
    counters[surface]['visible_target_atoms'] += len(visible_target_ranks)
    if visible_target_ranks:
        ranks[surface + '.target_ranks'].extend(float(rank) for rank in visible_target_ranks)
        ranks[surface + '.query_max_rank'].append(float(max(visible_target_ranks)))
        ranks[surface + '.query_p95_rank'].append(
            percentile([float(rank) for rank in visible_target_ranks], 0.95),
        )
    for budget in budgets:
        selected = {
            int(row['atom_id'])
            for row in entry.candidate_rows[:budget]
        }
        counters[surface][f'b{budget}.selected'] += len(selected)
        counters[surface][f'b{budget}.target'] += len(selected & target_atoms)
        counters[surface][f'b{budget}.negative_only'] += len(selected & negative_only)


def summarize(
    counter: Counter[str],
    rank_lists: dict[str, list[float]],
    *,
    budgets: tuple[int, ...],
    surface: str,
) -> dict[str, Any]:
    target_atoms = int(counter['target_atoms'])
    visible_targets = int(counter['visible_target_atoms'])
    target_ranks = rank_lists[surface + '.target_ranks']
    query_max_rank = rank_lists[surface + '.query_max_rank']
    query_p95_rank = rank_lists[surface + '.query_p95_rank']
    budget_rows = {}
    for budget in budgets:
        selected = int(counter[f'b{budget}.selected'])
        budget_rows[f'b{budget}'] = {
            'budget': budget,
            'negative_only_share': share(counter[f'b{budget}.negative_only'], selected),
            'target_recall': share(counter[f'b{budget}.target'], target_atoms),
            'visible_target_recall': share(counter[f'b{budget}.target'], visible_targets),
        }
    return {
        'budgets': budget_rows,
        'queries': int(counter['queries']),
        'query_max_rank_p50': percentile(query_max_rank, 0.50),
        'query_max_rank_p90': percentile(query_max_rank, 0.90),
        'query_max_rank_p95': percentile(query_max_rank, 0.95),
        'query_p95_rank_p50': percentile(query_p95_rank, 0.50),
        'query_p95_rank_p90': percentile(query_p95_rank, 0.90),
        'target_atoms': target_atoms,
        'target_rank_p50': percentile(target_ranks, 0.50),
        'target_rank_p90': percentile(target_ranks, 0.90),
        'target_rank_p95': percentile(target_ranks, 0.95),
        'target_rank_p99': percentile(target_ranks, 0.99),
        'target_visibility_share': share(visible_targets, target_atoms),
        'visible_target_atoms': visible_targets,
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    budgets = parse_ints(args.budgets)
    entries = collect_entries(args)
    counters = defaultdict(Counter)
    rank_lists: dict[str, list[float]] = defaultdict(list)
    for entry in entries:
        surfaces = ['all', 'train' if entry.split == 'train' else 'eval']
        surfaces.append('dataset:' + entry.dataset)
        for surface in surfaces:
            add_entry(
                counters,
                rank_lists,
                budgets=budgets,
                entry=entry,
                surface=surface,
            )
    surface_names = ['eval', 'train', 'all']
    surfaces = {
        surface: summarize(
            counters[surface],
            rank_lists,
            budgets=budgets,
            surface=surface,
        )
        for surface in surface_names
    }
    datasets = {}
    for name in sorted(key[8:] for key in counters if key.startswith('dataset:')):
        surface = 'dataset:' + name
        datasets[name] = summarize(
            counters[surface],
            rank_lists,
            budgets=budgets,
            surface=surface,
        )
    payload = {
        'config': {
            'budgets': list(budgets),
            'datasets': sorted(set(entry.dataset for entry in entries)),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm710_target_rank_budget_ceiling_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def smallest_budget_for(row: dict[str, Any], threshold: float) -> int | None:
    for name, budget_row in sorted(
        row['budgets'].items(),
        key=lambda item: item[1]['budget'],
    ):
        if float(budget_row['target_recall']) >= threshold:
            return int(budget_row['budget'])
    return None


def interpret(payload: dict[str, Any]) -> str:
    eval_row = payload['surfaces']['eval']
    budget_95 = smallest_budget_for(eval_row, 0.95)
    b384 = eval_row['budgets'].get('b384', {})
    b1536 = eval_row['budgets'].get('b1536', {})
    if budget_95 is not None:
        return (
            f'M710 shows target atoms are present but too deep: eval b384 '
            f"target recall {b384.get('target_recall', 0.0):.6f}, b1536 "
            f"{b1536.get('target_recall', 0.0):.6f}, and budget {budget_95} "
            'is needed to reach 0.95 target recall under the current order.'
        )
    return (
        f'M710 shows source coverage remains incomplete even at max budget: '
        f"eval b384 target recall {b384.get('target_recall', 0.0):.6f}, "
        f"b1536 {b1536.get('target_recall', 0.0):.6f}, visibility "
        f"{eval_row['target_visibility_share']:.6f}."
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M710 Target Rank Budget Ceiling',
        '',
        (
            'M710 measures where M704 target atoms sit under the existing '
            'candidate order. It is a no-training, no-native-rerank audit.'
        ),
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        row = payload['surfaces'][surface]
        lines.extend([
            f'## {surface.title()} Surface',
            '',
            '| Queries | Target visibility | Target rank p50 | p90 | p95 | p99 | Query max-rank p95 |',
            '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            (
                f"| {row['queries']} | {row['target_visibility_share']:.6f} | "
                f"{row['target_rank_p50']:.1f} | {row['target_rank_p90']:.1f} | "
                f"{row['target_rank_p95']:.1f} | {row['target_rank_p99']:.1f} | "
                f"{row['query_max_rank_p95']:.1f} |"
            ),
            '',
            '| Budget | Target recall | Visible target recall | Negative-only |',
            '| ---: | ---: | ---: | ---: |',
        ])
        for _name, budget_row in sorted(
            row['budgets'].items(),
            key=lambda item: item[1]['budget'],
        ):
            lines.append(
                f"| {budget_row['budget']} | "
                f"{budget_row['target_recall']:.6f} | "
                f"{budget_row['visible_target_recall']:.6f} | "
                f"{budget_row['negative_only_share']:.6f} |"
            )
        lines.append('')
    lines.extend([
        '## Dataset Eval Budgets',
        '',
        '| Dataset | Visibility | b384 | b768 | b1024 | b1536 | Target rank p95 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in payload['datasets'].items():
        budgets = row['budgets']
        lines.append(
            f"| `{dataset}` | {row['target_visibility_share']:.6f} | "
            f"{budgets.get('b384', {}).get('target_recall', 0.0):.6f} | "
            f"{budgets.get('b768', {}).get('target_recall', 0.0):.6f} | "
            f"{budgets.get('b1024', {}).get('target_recall', 0.0):.6f} | "
            f"{budgets.get('b1536', {}).get('target_recall', 0.0):.6f} | "
            f"{row['target_rank_p95']:.1f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    payload = evaluate(args)
    output_json = args.output_json or args.output_root / 'm710_summary.json'
    output_md = args.output_md or args.output_root / 'm710_report.md'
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
