#!/usr/bin/env python3
"""M1246 action-atom prior source audit.

M1244 showed an action-source oracle upper bound, but M1245 showed that the
winning action is not safely predictable from current query-time features.
M1246 changes the source construction instead of adding another router:

* learn action-specific atom target/harm priors from training folds
* score held-out action rows by those priors and their query-time delta
* keep the audit at target/harm separability before native replay

This asks whether harm separation can be built into the proposal source itself.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1219_proposal_observability import finalize_stats
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1244_action_source_router_upper_bound import all_action_baseline
from audit_m1244_action_source_router_upper_bound import query_key
from audit_m1244_action_source_router_upper_bound import update_selected_stats
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1246_action_atom_prior_source_v1')
BUDGETS = (4, 8, 12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit action-specific atom prior proposal source.',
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


def action_atom_priors(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = defaultdict(lambda: {
        'negative_abs': 0.0,
        'negative_count': 0.0,
        'positive_abs': 0.0,
        'positive_count': 0.0,
    })
    for row in rows:
        atom_id = int(row['atom_id'])
        action = str(row['action'])
        key = f'{action}:{atom_id}'
        abs_delta = abs(float(row.get('delta', 0.0)))
        if row['label'] == 'positive_cub_target':
            stats[key]['positive_abs'] += abs_delta
            stats[key]['positive_count'] += 1.0
        elif row['label'] == 'negative_cub_harm':
            stats[key]['negative_abs'] += abs_delta
            stats[key]['negative_count'] += 1.0
    out = {}
    for key, row in stats.items():
        positive_abs = float(row['positive_abs'])
        negative_abs = float(row['negative_abs'])
        row['contrast_abs'] = positive_abs - negative_abs
        row['contrast_ratio'] = positive_abs / (negative_abs + 1.0e-9)
        out[key] = dict(row)
    return out


def clean_prior(row: dict[str, float]) -> bool:
    return (
        row.get('positive_count', 0.0) >= 2.0
        and row.get('contrast_abs', 0.0) > 0.0
        and row.get('contrast_ratio', 0.0) >= 1.5
    )


def candidate_rows(
    examples: list[dict[str, Any]],
    allowed: set[int],
    priors: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        key = query_key(example)
        by_atom_actions: dict[int, set[str]] = defaultdict(set)
        for action in ACTION_NAMES:
            for delta_row in example['query_delta_rows'].get(action, []):
                atom_id = int(delta_row['atom_id'])
                if atom_id in allowed and delta_row.get('kind') == 'added':
                    by_atom_actions[atom_id].add(action)
        for action in ACTION_NAMES:
            for delta_row in example['query_delta_rows'].get(action, []):
                atom_id = int(delta_row['atom_id'])
                if atom_id not in allowed or delta_row.get('kind') != 'added':
                    continue
                prior = priors.get(f'{action}:{atom_id}', {})
                delta = abs(float(delta_row.get('delta', 0.0)))
                presence = float(len(by_atom_actions[atom_id]))
                rows.append({
                    'action': action,
                    'atom_id': atom_id,
                    'contrast_abs': float(prior.get('contrast_abs', 0.0)),
                    'contrast_ratio': float(prior.get('contrast_ratio', 0.0)),
                    'dataset': example['dataset'],
                    'delta_abs': delta,
                    'negative_abs': float(prior.get('negative_abs', 0.0)),
                    'negative_count': float(prior.get('negative_count', 0.0)),
                    'positive_abs': float(prior.get('positive_abs', 0.0)),
                    'positive_count': float(prior.get('positive_count', 0.0)),
                    'presence_count': presence,
                    'query_id': example['query_id'],
                    'query_key': key,
                })
    return rows


def score_row(row: dict[str, Any], policy: str) -> float:
    delta = float(row['delta_abs'])
    contrast = float(row['contrast_abs'])
    ratio = float(row['contrast_ratio'])
    positive = float(row['positive_abs'])
    negative = float(row['negative_abs'])
    presence = float(row['presence_count'])
    clean = clean_prior(row)
    if policy == 'action_prior':
        return contrast + 0.05 * math.log1p(delta)
    if policy == 'action_ratio_x_delta':
        return math.log1p(max(ratio, 0.0)) + math.log1p(delta)
    if policy == 'action_clean_delta':
        return math.log1p(delta) if clean else -1.0e9
    if policy == 'action_clean_prior_delta':
        if not clean:
            return -1.0e9
        return math.log1p(positive) - math.log1p(negative) + math.log1p(delta)
    if policy == 'consensus_clean_prior':
        if not clean or presence < 2.0:
            return -1.0e9
        return (
            2.0 * presence
            + math.log1p(positive)
            - math.log1p(negative)
            + math.log1p(delta)
        )
    if policy == 'consensus_delta':
        if presence < 2.0:
            return -1.0e9
        return 2.0 * presence + math.log1p(delta)
    if policy == 'anti_harm_prior':
        return math.log1p(positive) - 2.0 * math.log1p(negative) + math.log1p(delta)
    raise ValueError(f'unknown policy: {policy}')


def select_rows(
    rows: list[dict[str, Any]],
    *,
    policy: str,
    budget: int,
) -> dict[str, list[int]]:
    by_query: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for row in rows:
        score = score_row(row, policy)
        if not math.isfinite(score) or score <= -1.0e8:
            continue
        by_query[row['query_key']].append((score, int(row['atom_id'])))
    selected = {}
    for key, scored in by_query.items():
        atoms = []
        seen = set()
        for _score, atom_id in sorted(scored, key=lambda item: (-item[0], item[1])):
            if atom_id in seen:
                continue
            seen.add(atom_id)
            atoms.append(atom_id)
            if len(atoms) >= budget:
                break
        selected[key] = atoms
    return selected


def fill_selection(
    prefix: dict[str, list[int]],
    fallback: dict[str, list[int]],
    *,
    total_budget: int,
) -> dict[str, list[int]]:
    selected = {}
    for key in set(prefix) | set(fallback):
        atoms = []
        seen = set()
        for atom_id in [*prefix.get(key, []), *fallback.get(key, [])]:
            if atom_id in seen:
                continue
            seen.add(atom_id)
            atoms.append(atom_id)
            if len(atoms) >= total_budget:
                break
        selected[key] = atoms
    return selected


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
        '# M1246 Action-Atom Prior Source',
        '',
        'M1246 tests whether harm separation can be moved into the proposal',
        'source by using action-specific atom target/harm priors.',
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
    lines.extend(['', '## Fold Diagnostics', ''])
    lines.append('| Dataset | AllowedAtoms | ActionPriorRows | QueryCount |')
    lines.append('| --- | ---: | ---: | ---: |')
    for fold in payload['folds']:
        lines.append(
            f'| `{fold["heldout_dataset"]}` | {fold["allowed_atom_count"]} | '
            f'{fold["candidate_row_count"]} | {fold["query_count"]} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    baseline = payload['summary'].get('all_actions_top8', {})
    base_gap = (
        float(baseline.get('precision', 0.0))
        - float(baseline.get('harm_precision', 0.0))
    )
    base_recall = float(baseline.get('target_recall', 0.0))
    best_name = ''
    best_gain = 0.0
    for name, row in payload['summary'].items():
        if name.startswith('all_actions_'):
            continue
        gap = float(row['precision']) - float(row['harm_precision'])
        recall = float(row['target_recall'])
        gain = gap - base_gap
        if gain >= 0.03 and gain > best_gain and recall >= base_recall - 0.10:
            best_gain = gain
            best_name = name
    if best_name:
        return (
            f'{best_name} improves the source frontier enough to justify a '
            'full shared15 audit before any replay.'
        )
    return (
        'Action-atom priors do not produce a deployable source frontier on '
        'this surface.  Change the source/teacher before native replay.'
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
        allowed = allowed_atoms(contrast)
        priors = action_atom_priors(train_atoms)
        rows = candidate_rows(test_examples, allowed, priors)
        targets, harms = target_harm_by_examples(test_examples, allowed)
        all_selected = {}
        for budget in (4, 8):
            selected = all_action_baseline(
                test_examples,
                allowed,
                contrast,
                budget=budget,
            )
            all_selected[budget] = selected
            update_selected_stats(
                harms=harms,
                name=f'all_actions_top{budget}',
                selected=selected,
                stats=stats,
                targets=targets,
            )
        for policy in (
            'action_prior',
            'action_ratio_x_delta',
            'action_clean_delta',
            'action_clean_prior_delta',
            'consensus_clean_prior',
            'consensus_delta',
            'anti_harm_prior',
        ):
            for budget in BUDGETS:
                update_selected_stats(
                    harms=harms,
                    name=f'{policy}_top{budget}',
                    selected=select_rows(rows, policy=policy, budget=budget),
                    stats=stats,
                    targets=targets,
                )
        for prefix_policy in (
            'consensus_delta',
            'consensus_clean_prior',
            'action_clean_delta',
        ):
            for prefix_budget in (1, 2, 4):
                prefix = select_rows(
                    rows,
                    policy=prefix_policy,
                    budget=prefix_budget,
                )
                update_selected_stats(
                    harms=harms,
                    name=f'{prefix_policy}_prefix{prefix_budget}_fill8',
                    selected=fill_selection(
                        prefix,
                        all_selected[8],
                        total_budget=8,
                    ),
                    stats=stats,
                    targets=targets,
                )
        folds.append({
            'allowed_atom_count': len(allowed),
            'candidate_row_count': len(rows),
            'heldout_dataset': heldout,
            'query_count': len(test_examples),
        })
    output_json = args.output_json or (
        args.output_root / 'm1246_action_atom_prior_source.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1246_action_atom_prior_source.md'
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
        'schema': 'm1246_action_atom_prior_source_v1',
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
