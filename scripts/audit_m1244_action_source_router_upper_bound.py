#!/usr/bin/env python3
"""M1244 action-source router upper bound.

M1241 showed oracle variable budgets are useful, but M1242/M1243 could not make
budget deployable from current query features.  M1244 asks whether the missing
structure is source routing: are useful safe atoms concentrated in a specific
action source, and would an action router make the selector cleaner?

This is an audit only.  It does not replay generated postings.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1220_retrieval_conditioned_atom_observability import candidate_rows
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1220_retrieval_conditioned_atom_observability import select_top_by_query
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import cub_harm_atoms
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1244_action_source_router_upper_bound_v1')
FIXED_BUDGETS = (4, 8, 12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit action-source router upper bound.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def query_key(example: dict[str, Any]) -> str:
    return f'{example["dataset"]}:{example["query_id"]}'


def score_action_rows(
    example: dict[str, Any],
    allowed: set[int],
    *,
    action: str,
) -> list[tuple[float, int]]:
    rows = []
    for row in example['query_delta_rows'].get(action, []):
        atom_id = int(row['atom_id'])
        if atom_id not in allowed:
            continue
        if row.get('kind') != 'added':
            continue
        rows.append((abs(float(row.get('delta', 0.0))), atom_id))
    rows.sort(key=lambda item: (-item[0], item[1]))
    return rows


def action_selected(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    action_by_query: dict[str, str],
    budget_by_query: dict[str, int],
) -> dict[str, list[int]]:
    selected = {}
    for example in examples:
        key = query_key(example)
        action = action_by_query.get(key)
        budget = max(0, int(budget_by_query.get(key, 0)))
        if not action or budget <= 0:
            selected[key] = []
            continue
        ranked = score_action_rows(example, allowed, action=action)
        atoms = []
        seen = set()
        for _score, atom_id in ranked:
            if atom_id in seen:
                continue
            seen.add(atom_id)
            atoms.append(atom_id)
            if len(atoms) >= budget:
                break
        selected[key] = atoms
    return selected


def all_action_baseline(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
    *,
    budget: int,
) -> dict[str, list[int]]:
    rows = candidate_rows(examples, allowed, contrast)
    scores = [score_rule(row, 'source_abs') for row in rows]
    return select_top_by_query(rows, scores, top_n=budget)


def best_oracle_action(
    example: dict[str, Any],
    allowed: set[int],
) -> str:
    targets = {
        int(row['atom_id'])
        for row in top_cub_target_rows(example, allowed, top_n=8)
    }
    harms = cub_harm_atoms(example, allowed)
    best_action = ''
    best_key = (-1, 10_000, '')
    for action in ACTION_NAMES:
        atoms = [atom_id for _score, atom_id in score_action_rows(
            example,
            allowed,
            action=action,
        )[:8]]
        hit = len(set(atoms) & targets)
        harm_hit = len(set(atoms) & harms)
        key = (hit, -harm_hit, action)
        if key > best_key:
            best_key = key
            best_action = action
    return best_action


def budget_maps(
    examples: list[dict[str, Any]],
    allowed: set[int],
) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {
        'fixed_top4': {},
        'fixed_top8': {},
        'fixed_top12': {},
        'oracle_safe_plus1': {},
        'oracle_safe_x2': {},
    }
    for example in examples:
        key = query_key(example)
        targets = {
            int(row['atom_id'])
            for row in top_cub_target_rows(example, allowed, top_n=8)
        }
        harms = cub_harm_atoms(example, allowed)
        safe_count = len(targets - harms)
        for budget in FIXED_BUDGETS:
            maps[f'fixed_top{budget}'][key] = budget
        maps['oracle_safe_plus1'][key] = safe_count + 1 if safe_count else 0
        maps['oracle_safe_x2'][key] = min(16, safe_count * 2)
    return maps


def action_maps(
    examples: list[dict[str, Any]],
    allowed: set[int],
) -> dict[str, dict[str, str]]:
    maps: dict[str, dict[str, str]] = {
        f'fixed_action_{action}': {}
        for action in ACTION_NAMES
    }
    maps['winner_action'] = {}
    maps['oracle_best_action'] = {}
    for example in examples:
        key = query_key(example)
        winner = str(example.get('winner', ''))
        for action in ACTION_NAMES:
            maps[f'fixed_action_{action}'][key] = action
        if winner in ACTION_NAMES:
            maps['winner_action'][key] = winner
        maps['oracle_best_action'][key] = best_oracle_action(example, allowed)
    return maps


def update_selected_stats(
    *,
    harms: dict[str, set[int]],
    name: str,
    selected: dict[str, list[int]],
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    for key, target in targets.items():
        update_stats(
            stats,
            name=name,
            pred=selected.get(key, []),
            target=target,
            harm=harms.get(key, set()),
        )


def evaluate_examples(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
    *,
    harms: dict[str, set[int]],
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    for budget in FIXED_BUDGETS:
        update_selected_stats(
            harms=harms,
            name=f'all_actions_source_abs_top{budget}',
            selected=all_action_baseline(
                examples,
                allowed,
                contrast,
                budget=budget,
            ),
            stats=stats,
            targets=targets,
        )
    actions = action_maps(examples, allowed)
    budgets = budget_maps(examples, allowed)
    for action_name, action_by_query in actions.items():
        for budget_name, budget_by_query in budgets.items():
            selected = action_selected(
                examples,
                allowed,
                action_by_query=action_by_query,
                budget_by_query=budget_by_query,
            )
            update_selected_stats(
                harms=harms,
                name=f'{action_name}_{budget_name}',
                selected=selected,
                stats=stats,
                targets=targets,
            )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (
            item[1]['precision'] - item[1]['harm_precision'],
            item[1]['target_recall'],
        ),
        reverse=True,
    )
    lines = [
        '# M1244 Action-Source Router Upper Bound',
        '',
        'M1244 tests whether useful added atoms are concentrated in action',
        'sources and whether an action router could make selection cleaner.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{gap:.4f} | {row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    baseline = payload['summary'].get('all_actions_source_abs_top8', {})
    base_gap = (
        float(baseline.get('precision', 0.0))
        - float(baseline.get('harm_precision', 0.0))
    )
    base_recall = float(baseline.get('target_recall', 0.0))
    best_name = ''
    best_gap_gain = 0.0
    for name, row in payload['summary'].items():
        if name == 'all_actions_source_abs_top8':
            continue
        if 'oracle' in name:
            continue
        gap = float(row['precision']) - float(row['harm_precision'])
        recall = float(row['target_recall'])
        gap_gain = gap - base_gap
        if gap_gain > best_gap_gain and recall >= base_recall - 0.05:
            best_gap_gain = gap_gain
            best_name = name
    if best_name:
        return (
            f'{best_name} improves deployable action-source routing enough to '
            'justify an action-router predictor.'
        )
    return (
        'No deployable fixed action source improves the baseline while '
        'preserving recall.  If oracle action variants are much better, the '
        'next problem is action-router observability; otherwise change source.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
    stats: dict[str, dict[str, float]] = {}
    folds = []
    for heldout in datasets:
        train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row
            for dataset_row in train_rows
            for row in dataset_row['atom_rows']
        ]
        test_examples = [
            row
            for dataset_row in dataset_rows
            if dataset_row['dataset'] == heldout
            for row in dataset_row['examples']
        ]
        contrast = atom_contrast(train_atoms)
        label_allowed = allowed_atoms(contrast)
        targets, harms = target_harm_by_examples(test_examples, label_allowed)
        evaluate_examples(
            test_examples,
            label_allowed,
            contrast,
            harms=harms,
            stats=stats,
            targets=targets,
        )
        folds.append({
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
        })
    output_json = args.output_json or (
        args.output_root / 'm1244_action_source_router_upper_bound.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1244_action_source_router_upper_bound.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1244_action_source_router_upper_bound_v1',
        'summary': finalize_stats(stats),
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
