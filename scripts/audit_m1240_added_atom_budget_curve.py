#!/usr/bin/env python3
"""M1240 added-atom budget curve.

M1238 showed target atoms are mostly safe.  M1239 showed query-level gating is
not sufficient.  M1240 asks whether the source selector is simply over-budgeted
inside each query by evaluating source/prior rules at several top-n budgets.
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
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1220_retrieval_conditioned_atom_observability import select_top_by_query
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1240_added_atom_budget_curve_v1')
RULES = ('source_abs', 'prior_x_source', 'agreement_abs', 'prior_contrast')
BUDGETS = (1, 2, 4, 6, 8, 12, 16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit added-atom source budget curve.',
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


def evaluate_budget_curve(
    rows: list[dict[str, Any]],
    *,
    harms: dict[str, set[int]],
    prefix: str,
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    for rule in RULES:
        scores = [score_rule(row, rule) for row in rows]
        for budget in BUDGETS:
            selected = select_top_by_query(rows, scores, top_n=budget)
            for query_key, target in targets.items():
                update_stats(
                    stats,
                    name=f'{prefix}_{rule}_top{budget}',
                    pred=selected.get(query_key, []),
                    target=target,
                    harm=harms.get(query_key, set()),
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
        '# M1240 Added-Atom Budget Curve',
        '',
        'M1240 evaluates CUB-specific added-atom source rules at multiple',
        'per-query budgets.',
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
    top8 = payload['summary'].get('budget_source_abs_top8', {})
    top8_gap = (
        float(top8.get('precision', 0.0))
        - float(top8.get('harm_precision', 0.0))
    )
    best_name = ''
    best_gap = top8_gap
    best_recall = 0.0
    for name, row in payload['summary'].items():
        gap = float(row['precision']) - float(row['harm_precision'])
        recall = float(row['target_recall'])
        if gap > best_gap:
            best_gap = gap
            best_recall = recall
            best_name = name
    if best_name and best_gap - top8_gap > 0.05 and best_recall >= 0.50:
        return (
            f'{best_name} shows a useful budgeted-selector tradeoff.  Build a '
            'budget policy before changing teacher/source.'
        )
    return (
        'No budget setting materially improves the source selector while '
        'keeping enough recall.  The next route needs a different proposal '
        'source or stronger query-conditioned supervision.'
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
        test_rows = candidate_rows(test_examples, label_allowed, contrast)
        targets, harms = target_harm_by_examples(test_examples, label_allowed)
        evaluate_budget_curve(
            test_rows,
            harms=harms,
            prefix='budget',
            stats=stats,
            targets=targets,
        )
        folds.append({
            'candidate_count': len(test_rows),
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
        })
    output_json = args.output_json or (
        args.output_root / 'm1240_added_atom_budget_curve.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1240_added_atom_budget_curve.md'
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
        'schema': 'm1240_added_atom_budget_curve_v1',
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
