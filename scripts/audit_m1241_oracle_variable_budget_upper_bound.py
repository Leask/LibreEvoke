#!/usr/bin/env python3
"""M1241 oracle variable-budget upper bound.

M1240 showed that fixed lower atom budgets trade recall for precision.  M1241
checks whether an oracle per-query budget could make the same source ordering
usable.  If oracle budgets cannot improve the curve, training a budget
predictor is not worth pursuing.

This is an audit only.  It does not replay generated postings.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1241_oracle_variable_budget_upper_bound_v1')
RULES = ('source_abs', 'prior_x_source', 'agreement_abs')
FIXED_BUDGETS = (4, 6, 8, 12)
RANK_COVERAGE_BUDGETS = (1, 2, 4, 6, 8, 12, 16, 32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit oracle variable-budget upper bound.',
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


def query_key(row: dict[str, Any]) -> str:
    return f'{row["dataset"]}:{row["query_id"]}'


def quantile(values: list[float], q: float) -> float:
    values = sorted(value for value in values if math.isfinite(value))
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def select_by_budget(
    rows: list[dict[str, Any]],
    scores: list[float],
    budgets: dict[str, int],
) -> dict[str, list[int]]:
    by_query: dict[str, list[tuple[float, int]]] = {}
    for row, score in zip(rows, scores, strict=True):
        by_query.setdefault(query_key(row), []).append(
            (float(score), int(row['atom_id'])),
        )
    selected = {}
    for key, values in by_query.items():
        budget = max(0, int(budgets.get(key, 0)))
        ranked = sorted(values, key=lambda item: (-item[0], item[1]))
        selected[key] = [atom_id for _score, atom_id in ranked[:budget]]
    return selected


def update_policy_stats(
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


def budget_maps(
    targets: dict[str, set[int]],
    harms: dict[str, set[int]],
) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {
        'oracle_presence_top4': {},
        'oracle_presence_top6': {},
        'oracle_presence_top8': {},
        'oracle_safe_exact': {},
        'oracle_safe_plus1': {},
        'oracle_safe_plus2': {},
        'oracle_safe_x2': {},
        'oracle_target_exact': {},
        'oracle_target_plus1': {},
        'oracle_target_plus2': {},
        'oracle_target_x2': {},
    }
    for key, target in targets.items():
        harm = harms.get(key, set())
        safe_count = len(target - harm)
        target_count = len(target)
        has_safe = safe_count > 0
        for fixed in (4, 6, 8):
            maps[f'oracle_presence_top{fixed}'][key] = fixed if has_safe else 0
        maps['oracle_safe_exact'][key] = safe_count
        maps['oracle_safe_plus1'][key] = safe_count + 1 if has_safe else 0
        maps['oracle_safe_plus2'][key] = safe_count + 2 if has_safe else 0
        maps['oracle_safe_x2'][key] = min(16, safe_count * 2)
        maps['oracle_target_exact'][key] = target_count
        maps['oracle_target_plus1'][key] = (
            target_count + 1 if target_count else 0
        )
        maps['oracle_target_plus2'][key] = (
            target_count + 2 if target_count else 0
        )
        maps['oracle_target_x2'][key] = min(16, target_count * 2)
    return maps


def evaluate_rule(
    rows: list[dict[str, Any]],
    *,
    harms: dict[str, set[int]],
    rule: str,
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    scores = [score_rule(row, rule) for row in rows]
    maps = budget_maps(targets, harms)
    for fixed in FIXED_BUDGETS:
        selected = select_by_budget(
            rows,
            scores,
            {key: fixed for key in targets},
        )
        update_policy_stats(
            harms=harms,
            name=f'{rule}_fixed_top{fixed}',
            selected=selected,
            stats=stats,
            targets=targets,
        )
    for name, budgets in maps.items():
        selected = select_by_budget(rows, scores, budgets)
        update_policy_stats(
            harms=harms,
            name=f'{rule}_{name}',
            selected=selected,
            stats=stats,
            targets=targets,
        )


def rank_diagnostics_for_rule(
    rows: list[dict[str, Any]],
    *,
    harms: dict[str, set[int]],
    rule: str,
    targets: dict[str, set[int]],
) -> dict[str, Any]:
    scores = [score_rule(row, rule) for row in rows]
    by_query: dict[str, list[tuple[float, int]]] = {}
    for row, score in zip(rows, scores, strict=True):
        by_query.setdefault(query_key(row), []).append(
            (float(score), int(row['atom_id'])),
        )
    ranks = []
    missing = 0
    total_safe = 0
    covered = {budget: 0 for budget in RANK_COVERAGE_BUDGETS}
    for key, target in targets.items():
        safe = target - harms.get(key, set())
        if not safe:
            continue
        ranked = sorted(
            by_query.get(key, []),
            key=lambda item: (-item[0], item[1]),
        )
        rank_map = {
            atom_id: idx
            for idx, (_score, atom_id) in enumerate(ranked, start=1)
        }
        for atom_id in safe:
            total_safe += 1
            rank = rank_map.get(atom_id)
            if rank is None:
                missing += 1
                continue
            ranks.append(float(rank))
            for budget in RANK_COVERAGE_BUDGETS:
                if rank <= budget:
                    covered[budget] += 1
    denom = max(total_safe, 1)
    return {
        'coverage': {
            f'at_{budget}': covered[budget] / denom
            for budget in RANK_COVERAGE_BUDGETS
        },
        'missing_share': missing / denom,
        'present_share': len(ranks) / denom,
        'rank_mean': sum(ranks) / len(ranks) if ranks else 0.0,
        'rank_p50': quantile(ranks, 0.50),
        'rank_p90': quantile(ranks, 0.90),
        'rule': rule,
        'safe_target_rows': total_safe,
    }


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
        '# M1241 Oracle Variable-Budget Upper Bound',
        '',
        'M1241 tests whether oracle per-query atom budgets make the existing',
        'source ordering usable.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Policy Metrics',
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
    lines.extend([
        '',
        '## Rank Diagnostics',
        '',
        '| Rule | Present | Missing | RankP50 | RankP90 | Cov@4 | Cov@8 | Cov@16 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['rank_diagnostics'].values():
        cov = row['coverage']
        lines.append(
            f'| `{row["rule"]}` | {row["present_share"]:.4f} | '
            f'{row["missing_share"]:.4f} | {row["rank_p50"]:.2f} | '
            f'{row["rank_p90"]:.2f} | {cov["at_4"]:.4f} | '
            f'{cov["at_8"]:.4f} | {cov["at_16"]:.4f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    baseline = payload['summary'].get('source_abs_fixed_top8', {})
    base_gap = (
        float(baseline.get('precision', 0.0))
        - float(baseline.get('harm_precision', 0.0))
    )
    base_recall = float(baseline.get('target_recall', 0.0))
    best_name = ''
    best_gap_gain = 0.0
    best_recall = 0.0
    for name, row in payload['summary'].items():
        if '_oracle_' not in name:
            continue
        gap = float(row['precision']) - float(row['harm_precision'])
        recall = float(row['target_recall'])
        gap_gain = gap - base_gap
        if gap_gain > best_gap_gain and recall >= base_recall - 0.05:
            best_gap_gain = gap_gain
            best_recall = recall
            best_name = name
    if best_name:
        return (
            f'{best_name} improves gap while preserving recall.  A learned '
            'variable-budget policy is worth testing.'
        )
    return (
        'Oracle variable budgets do not preserve enough recall with better '
        'gap.  The bottleneck is source ordering/proposal quality, not merely '
        'budget prediction.'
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
    rank_by_rule: dict[str, dict[str, Any]] = {}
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
        rows = candidate_rows(test_examples, label_allowed, contrast)
        targets, harms = target_harm_by_examples(test_examples, label_allowed)
        for rule in RULES:
            evaluate_rule(
                rows,
                harms=harms,
                rule=rule,
                stats=stats,
                targets=targets,
            )
        folds.append({
            'candidate_count': len(rows),
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
        })
    # Rank diagnostics use the global aggregate rows to keep the JSON compact.
    for rule in RULES:
        aggregate_rows = []
        aggregate_targets = {}
        aggregate_harms = {}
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
            rows = candidate_rows(test_examples, label_allowed, contrast)
            targets, harms = target_harm_by_examples(test_examples, label_allowed)
            aggregate_rows.extend(rows)
            aggregate_targets.update(targets)
            aggregate_harms.update(harms)
        rank_by_rule[rule] = rank_diagnostics_for_rule(
            aggregate_rows,
            harms=aggregate_harms,
            rule=rule,
            targets=aggregate_targets,
        )
    output_json = args.output_json or (
        args.output_root / 'm1241_oracle_variable_budget_upper_bound.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1241_oracle_variable_budget_upper_bound.md'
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
        'rank_diagnostics': rank_by_rule,
        'schema': 'm1241_oracle_variable_budget_upper_bound_v1',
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
        'rank_diagnostics': payload['rank_diagnostics'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
