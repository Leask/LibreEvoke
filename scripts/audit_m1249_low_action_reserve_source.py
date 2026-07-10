#!/usr/bin/env python3
"""M1249 low-action reserve source audit.

M1248 showed that all-actions source_abs top8 misses are mostly low-action,
single-action target atoms near the rank boundary.  M1249 tests a structural
source change: keep all-actions top8, then reserve a small number of slots for
low-action tail atoms.

This is a target/harm frontier audit only.  Native replay is only justified if
the reserve improves target recall without a disproportionate harm increase.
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
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1244_action_source_router_upper_bound import score_action_rows
from audit_m1244_action_source_router_upper_bound import update_selected_stats
from audit_m1248_missing_target_source_anatomy import all_action_ranked
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1249_low_action_reserve_source_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit low-action reserve proposal source.',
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


def all_actions(
    example: dict[str, Any],
    allowed: set[int],
    *,
    top_n: int,
) -> list[int]:
    return [int(row['atom_id']) for row in all_action_ranked(example, allowed)[:top_n]]


def action_tail(
    example: dict[str, Any],
    allowed: set[int],
    *,
    action: str,
    exclude: set[int],
    top_n: int,
) -> list[int]:
    atoms = []
    seen = set(exclude)
    for _score, atom_id in score_action_rows(example, allowed, action=action):
        if atom_id in seen:
            continue
        seen.add(atom_id)
        atoms.append(atom_id)
        if len(atoms) >= top_n:
            break
    return atoms


def reserve_selection(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    action: str,
    base_n: int,
    reserve_n: int,
) -> dict[str, list[int]]:
    out = {}
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        base = all_actions(example, allowed, top_n=base_n)
        tail = action_tail(
            example,
            allowed,
            action=action,
            exclude=set(base),
            top_n=reserve_n,
        )
        out[key] = [*base, *tail]
    return out


def all_selection(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    top_n: int,
) -> dict[str, list[int]]:
    return {
        f'{example["dataset"]}:{example["query_id"]}': all_actions(
            example,
            allowed,
            top_n=top_n,
        )
        for example in examples
    }


def evaluate(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    stats: dict[str, dict[str, float]],
) -> None:
    targets, harms = target_harm_by_examples(examples, allowed)
    for top_n in (8, 10, 12, 16):
        update_selected_stats(
            harms=harms,
            name=f'all_actions_top{top_n}',
            selected=all_selection(examples, allowed, top_n=top_n),
            stats=stats,
            targets=targets,
        )
    for action in ACTION_NAMES:
        for reserve_n in (1, 2, 4, 8):
            update_selected_stats(
                harms=harms,
                name=f'top8_plus_{action}_reserve{reserve_n}',
                selected=reserve_selection(
                    examples,
                    allowed,
                    action=action,
                    base_n=8,
                    reserve_n=reserve_n,
                ),
                stats=stats,
                targets=targets,
            )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (
            item[1]['target_recall'],
            item[1]['precision'] - item[1]['harm_precision'],
        ),
        reverse=True,
    )
    lines = [
        '# M1249 Low-Action Reserve Source',
        '',
        'M1249 tests whether the M1248 low-action miss pattern can be fixed',
        'by reserving tail slots for action-specific atoms.',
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
    baseline = payload['summary'].get('all_actions_top8', {})
    base_recall = float(baseline.get('target_recall', 0.0))
    base_harm = float(baseline.get('harm_precision', 0.0))
    best_name = ''
    best_recall_gain = 0.0
    for name, row in payload['summary'].items():
        if not name.startswith('top8_plus_low_'):
            continue
        recall = float(row['target_recall'])
        harm = float(row['harm_precision'])
        gain = recall - base_recall
        if gain > best_recall_gain and harm <= base_harm + 0.01:
            best_recall_gain = gain
            best_name = name
    if best_name and best_recall_gain >= 0.05:
        return (
            f'{best_name} materially improves target recall with bounded harm. '
            'Run a native smoke for this reserve shape.'
        )
    return (
        'Low-action reserve does not produce a safe enough target/harm frontier. '
        'Do not replay this source as-is.'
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
        evaluate(test_examples, allowed, stats=stats)
        folds.append({
            'allowed_atom_count': len(allowed),
            'heldout_dataset': heldout,
            'query_count': len(test_examples),
        })
    output_json = args.output_json or (
        args.output_root / 'm1249_low_action_reserve_source.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1249_low_action_reserve_source.md'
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
        'schema': 'm1249_low_action_reserve_source_v1',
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
