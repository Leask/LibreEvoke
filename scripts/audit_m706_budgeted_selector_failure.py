#!/usr/bin/env python3
"""Attribute why M705 does not recover the M704 oracle.

M704 proved that a label-aware budgeted selector can move dense-boundary pairs.
M705 showed that a simple global selector/regressor does not pass the eval
gate. M706 compares learned selections with the oracle target/risk structure
without running another expensive native ranking sweep.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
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
from audit_m704_budgeted_set_selection_feasibility import row_abs_vote
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m705_budgeted_set_selector import collect_dataset
from train_m705_budgeted_set_selector import score_candidate_rows
from train_m705_budgeted_set_selector import train_models


DEFAULT_OUTPUT_ROOT = Path('runs/m706_budgeted_selector_failure_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M705 budgeted selector failure modes.',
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
    parser.add_argument('--budgets', default='24,48,96,192')
    parser.add_argument('--max-atom-train-rows', type=int, default=0)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def sign(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def oracle_rows(entry: Any) -> list[dict[str, Any]]:
    rows = list(entry.candidate_rows)
    rows.sort(key=lambda row: (
        int(row['atom_id']) not in entry.target_atoms,
        int(row['atom_id']) in entry.negative_only_atoms,
        -row_abs_vote(row),
        int(row['atom_id']),
    ))
    return rows


def add_bucket(
    counter: Counter[str],
    *,
    budget: int,
    entry: Any,
    learned_rows: list[dict[str, Any]],
    oracle_selected: list[dict[str, Any]],
    scored_rows: list[dict[str, Any]],
) -> None:
    prefix = f'b{budget}.'
    target_atoms = set(entry.target_atoms)
    negative_only = set(entry.negative_only_atoms)
    candidate_ids = {int(row['atom_id']) for row in entry.candidate_rows}
    learned_ids = {int(row['atom_id']) for row in learned_rows}
    oracle_ids = {int(row['atom_id']) for row in oracle_selected}
    visible_targets = target_atoms & candidate_ids

    counter[prefix + 'queries'] += 1
    counter[prefix + 'target_atoms'] += len(target_atoms)
    counter[prefix + 'visible_target_atoms'] += len(visible_targets)
    counter[prefix + 'learned_selected'] += len(learned_ids)
    counter[prefix + 'learned_target'] += len(learned_ids & target_atoms)
    counter[prefix + 'learned_negative_only'] += len(learned_ids & negative_only)
    counter[prefix + 'oracle_selected'] += len(oracle_ids)
    counter[prefix + 'oracle_target'] += len(oracle_ids & target_atoms)
    counter[prefix + 'oracle_negative_only'] += len(oracle_ids & negative_only)
    counter[prefix + 'learned_oracle_overlap'] += len(learned_ids & oracle_ids)

    for row in learned_rows:
        atom_id = int(row['atom_id'])
        if atom_id not in target_atoms:
            continue
        target_impact = float(entry.target_impacts.get(atom_id, 0.0))
        candidate_impact = float(row.get('impact') or 0.0)
        predicted_impact = float(row.get('predicted_impact') or 0.0)
        if sign(target_impact) != 0:
            counter[prefix + 'selected_target_with_sign'] += 1
            if sign(candidate_impact) == sign(target_impact):
                counter[prefix + 'candidate_sign_match'] += 1
            if sign(predicted_impact) == sign(target_impact):
                counter[prefix + 'predicted_sign_match'] += 1

    scored_ids = [int(row['atom_id']) for row in scored_rows]
    rank_by_atom = {atom_id: rank for rank, atom_id in enumerate(
        scored_ids,
        start=1,
    )}
    candidate_count = max(1, len(scored_ids))
    for atom_id in visible_targets:
        rank = rank_by_atom.get(atom_id)
        if rank is None:
            continue
        counter[prefix + 'visible_target_rank_sum'] += rank
        counter[prefix + 'visible_target_rank_frac_sum'] += rank / candidate_count
        counter[prefix + 'visible_target_rank_count'] += 1
    for atom_id in negative_only & candidate_ids:
        rank = rank_by_atom.get(atom_id)
        if rank is None:
            continue
        counter[prefix + 'negative_rank_sum'] += rank
        counter[prefix + 'negative_rank_frac_sum'] += rank / candidate_count
        counter[prefix + 'negative_rank_count'] += 1


def summarize_counter(counter: Counter[str], budget: int) -> dict[str, Any]:
    prefix = f'b{budget}.'
    selected = int(counter[prefix + 'learned_selected'])
    oracle_selected = int(counter[prefix + 'oracle_selected'])
    target_atoms = int(counter[prefix + 'target_atoms'])
    visible_targets = int(counter[prefix + 'visible_target_atoms'])
    selected_target_sign = int(counter[prefix + 'selected_target_with_sign'])
    visible_rank_count = int(counter[prefix + 'visible_target_rank_count'])
    negative_rank_count = int(counter[prefix + 'negative_rank_count'])
    return {
        'budget': budget,
        'candidate_sign_match_share': share(
            counter[prefix + 'candidate_sign_match'],
            selected_target_sign,
        ),
        'learned_negative_only_share': share(
            counter[prefix + 'learned_negative_only'],
            selected,
        ),
        'learned_oracle_overlap_share': share(
            counter[prefix + 'learned_oracle_overlap'],
            selected,
        ),
        'learned_target_recall': share(
            counter[prefix + 'learned_target'],
            target_atoms,
        ),
        'learned_visible_target_recall': share(
            counter[prefix + 'learned_target'],
            visible_targets,
        ),
        'negative_rank_frac_mean': share(
            counter[prefix + 'negative_rank_frac_sum'],
            negative_rank_count,
        ),
        'negative_rank_mean': share(
            counter[prefix + 'negative_rank_sum'],
            negative_rank_count,
        ),
        'oracle_negative_only_share': share(
            counter[prefix + 'oracle_negative_only'],
            oracle_selected,
        ),
        'oracle_target_recall': share(
            counter[prefix + 'oracle_target'],
            target_atoms,
        ),
        'oracle_visible_target_recall': share(
            counter[prefix + 'oracle_target'],
            visible_targets,
        ),
        'predicted_sign_match_share': share(
            counter[prefix + 'predicted_sign_match'],
            selected_target_sign,
        ),
        'queries': int(counter[prefix + 'queries']),
        'target_visibility_share': share(visible_targets, target_atoms),
        'visible_target_rank_frac_mean': share(
            counter[prefix + 'visible_target_rank_frac_sum'],
            visible_rank_count,
        ),
        'visible_target_rank_mean': share(
            counter[prefix + 'visible_target_rank_sum'],
            visible_rank_count,
        ),
    }


def collect_entries(args: argparse.Namespace) -> list[Any]:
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


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    budgets = parse_ints(args.budgets)
    entries = collect_entries(args)
    classifier, regressor, model_stats = train_models(
        entries,
        max_rows=args.max_atom_train_rows,
    )
    counters = {
        'all': Counter(),
        'eval': Counter(),
        'train': Counter(),
    }
    dataset_counters: dict[str, Counter[str]] = {}
    for entry in entries:
        scored_rows = score_candidate_rows(
            classifier=classifier,
            entry=entry,
            regressor=regressor,
        )
        oracle = oracle_rows(entry)
        buckets = ['all', 'train' if entry.split == 'train' else 'eval']
        dataset_counters.setdefault(entry.dataset, Counter())
        for budget in budgets:
            learned_rows = scored_rows[:budget]
            oracle_selected = oracle[:budget]
            for bucket in buckets:
                add_bucket(
                    counters[bucket],
                    budget=budget,
                    entry=entry,
                    learned_rows=learned_rows,
                    oracle_selected=oracle_selected,
                    scored_rows=scored_rows,
                )
            add_bucket(
                dataset_counters[entry.dataset],
                budget=budget,
                entry=entry,
                learned_rows=learned_rows,
                oracle_selected=oracle_selected,
                scored_rows=scored_rows,
            )
    surfaces = {
        surface: {
            f'b{budget}': summarize_counter(counter, budget)
            for budget in budgets
        }
        for surface, counter in counters.items()
    }
    datasets = {
        dataset: {
            f'b{budget}': summarize_counter(counter, budget)
            for budget in budgets
        }
        for dataset, counter in sorted(dataset_counters.items())
    }
    payload = {
        'config': {
            'budgets': list(budgets),
            'datasets': sorted(set(entry.dataset for entry in entries)),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'max_atom_train_rows': args.max_atom_train_rows,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'interpretation': '',
        'model_stats': model_stats,
        'schema': 'm706_budgeted_selector_failure_v1',
        'surfaces': surfaces,
        'datasets': datasets,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def interpret(payload: dict[str, Any]) -> str:
    eval_rows = payload['surfaces']['eval']
    best_budget = max(
        eval_rows,
        key=lambda name: eval_rows[name]['learned_target_recall'],
    )
    row = eval_rows[best_budget]
    gap = row['oracle_target_recall'] - row['learned_target_recall']
    return (
        f'M706 attributes M705 failure to incomplete target recovery: '
        f'{best_budget} learned target recall is '
        f"{row['learned_target_recall']:.6f} vs oracle "
        f"{row['oracle_target_recall']:.6f}, gap {gap:.6f}; "
        f"negative-only selection is "
        f"{row['learned_negative_only_share']:.6f}. A query-conditioned or "
        'setwise selector is required before another scale-up.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M706 Budgeted Selector Failure Attribution',
        '',
        (
            'M706 compares M705 learned atom selections with the M704 oracle '
            'target/risk structure. It does not run another native ranking '
            'sweep.'
        ),
        '',
        '## Model Stats',
        '',
        '| Rows | Positives | Positive share | AUC | Impact MAE |',
        '| ---: | ---: | ---: | ---: | ---: |',
        (
            f"| {payload['model_stats']['row_count']} | "
            f"{payload['model_stats']['positive_rows']} | "
            f"{payload['model_stats']['positive_share']:.6f} | "
            f"{payload['model_stats']['auc']:.6f} | "
            f"{payload['model_stats']['impact_mae']:.6f} |"
        ),
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface.title()} Surface',
            '',
            '| Budget | Target visibility | Learned target recall | '
            'Oracle target recall | Learned visible recall | '
            'Learned negative-only | Oracle negative-only | '
            'Oracle overlap | Target rank frac | Candidate sign | '
            'Predicted sign |',
            '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, row in sorted(
            payload['surfaces'][surface].items(),
            key=lambda item: item[1]['budget'],
        ):
            lines.append(
                f"| {row['budget']} | {row['target_visibility_share']:.6f} | "
                f"{row['learned_target_recall']:.6f} | "
                f"{row['oracle_target_recall']:.6f} | "
                f"{row['learned_visible_target_recall']:.6f} | "
                f"{row['learned_negative_only_share']:.6f} | "
                f"{row['oracle_negative_only_share']:.6f} | "
                f"{row['learned_oracle_overlap_share']:.6f} | "
                f"{row['visible_target_rank_frac_mean']:.6f} | "
                f"{row['candidate_sign_match_share']:.6f} | "
                f"{row['predicted_sign_match_share']:.6f} |"
            )
        lines.append('')
    lines.extend([
        '## Dataset Surface (All Splits)',
        '',
    ])
    for dataset, rows in payload['datasets'].items():
        lines.extend([
            f'### {dataset}',
            '',
            '| Budget | Learned target recall | Oracle target recall | '
            'Learned negative-only | Oracle overlap |',
            '| ---: | ---: | ---: | ---: | ---: |',
        ])
        for _name, row in sorted(rows.items(), key=lambda item: item[1]['budget']):
            lines.append(
                f"| {row['budget']} | "
                f"{row['learned_target_recall']:.6f} | "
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
    output_json = args.output_json or args.output_root / 'm706_summary.json'
    output_md = args.output_md or args.output_root / 'm706_report.md'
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
        'model_stats': payload['model_stats'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
