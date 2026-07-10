#!/usr/bin/env python3
"""M1275 action-prior weighted signed-sum replay.

M1251 showed that all-action signed_sum is the strongest query-time delta
signal.  M1235 showed target rows skew toward high actions while harm rows skew
toward mid/low.  M1275 tests fixed action-prior weights as source/impact
construction, not a learned action router or post-hoc gate.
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
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1251_query_delta_transfer_ablation import action_values
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1275_action_prior_weighted_signed_sum_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'

WEIGHT_PRESETS: dict[str, dict[str, float]] = {
    'equal': {'high': 1.0, 'mid': 1.0, 'low': 1.0},
    'high_only': {'high': 1.0, 'mid': 0.0, 'low': 0.0},
    'no_low': {'high': 1.0, 'mid': 1.0, 'low': 0.0},
    'harm_down': {'high': 1.0, 'mid': 0.25, 'low': 0.50},
    'target_prior': {'high': 1.0, 'mid': 0.144, 'low': 0.456},
    'log_ratio': {'high': 1.0, 'mid': 0.18, 'low': 0.31},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay action-prior weighted signed-sum variants.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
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


def weighted_predictions(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    weights: dict[str, float],
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for example in examples:
        values = action_values(example, allowed)
        selected = []
        for atom_id, rows in values.items():
            score = 0.0
            delta = 0.0
            for action, action_rows in action_values_by_action(
                example,
                allowed,
                atom_id=atom_id,
            ).items():
                weight = float(weights.get(action, 0.0))
                for action_score, action_delta in action_rows:
                    score += weight * abs(action_score)
                    delta += weight * action_delta
            if score > 0.0 and delta != 0.0:
                selected.append((atom_id, score, delta))
        selected.sort(key=lambda item: (-item[1], item[0]))
        out[f'{example["dataset"]}:{example["query_id"]}'] = selected[:8]
    return out


def action_values_by_action(
    example: dict[str, Any],
    allowed: set[int],
    *,
    atom_id: int,
) -> dict[str, list[tuple[float, float]]]:
    values: dict[str, list[tuple[float, float]]] = {}
    for action in ('high', 'mid', 'low'):
        for row in example['query_delta_rows'].get(action, []):
            row_atom = int(row['atom_id'])
            if row_atom != atom_id or row_atom not in allowed:
                continue
            delta = float(row.get('delta', 0.0))
            values.setdefault(action, []).append((abs(delta), delta))
    return values


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        [
            row for name, row in payload['surface']['sources'].items()
            if name != 'baseline'
        ],
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1275 Action-Prior Weighted Signed-Sum',
        '',
        'M1275 uses fixed action-prior weights inside signed_sum source and',
        'impact construction.  It is not a learned router and has no gate.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            f'| `{row["variant"]}` | '
            f'{row["summary"]["mean_selected_count"]:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    sources = payload['surface']['sources']
    equal = sources.get('m1275_equal_s1')
    candidates = [
        row for name, row in sources.items()
        if name not in ('baseline', 'm1275_equal_s1')
        and row['negative_metric_count'] == 0
    ]
    if not equal:
        return 'Equal-weight signed_sum reference is missing.'
    if not candidates:
        return (
            'No action-prior weighted variant is macro-safe.  Stop this fixed '
            'action-prior source shape.'
        )
    best = max(candidates, key=lambda row: row['score'])
    if best['score'] > equal['score'] + 1.0e-6:
        return (
            f'{best["variant"]} improves over equal signed_sum on smoke.  Run '
            'a full shared15 replay only for this fixed source shape.'
        )
    return (
        'Action-prior weighting is safe for at least one variant but does not '
        'beat equal signed_sum.  Do not scale this branch.'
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
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        variant_rows: dict[str, list[dict[str, Any]]] = {}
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
            fold_allowed = allowed_atoms(contrast)
            fold = {
                'allowed_atom_count': len(fold_allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            }
            for preset, weights in WEIGHT_PRESETS.items():
                predictions = weighted_predictions(
                    test_examples,
                    fold_allowed,
                    weights=weights,
                )
                name = f'm1275_{preset}_s1'
                result = evaluate_predictions(
                    conn,
                    examples=test_examples,
                    predictions=predictions,
                    scale=1.0,
                )
                variant_rows.setdefault(name, []).extend(result['rows'])
                fold[name] = result['summary']
            folds.append(fold)
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for name, rows in variant_rows.items():
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summarize_rows(rows),
        )
    output_json = args.output_json or (
        args.output_root / 'm1275_action_prior_weighted_signed_sum.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1275_action_prior_weighted_signed_sum.md'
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
        'schema': 'm1275_action_prior_weighted_signed_sum_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
        'weight_presets': WEIGHT_PRESETS,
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
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
