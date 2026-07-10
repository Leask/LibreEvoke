#!/usr/bin/env python3
"""M1263 fixed-atom weight calibration replay.

M1262 kept source_abs/reserve0 as the cleanest atom source.  M1263 freezes that
top8 atom set and only changes how query-time deltas become atom impacts.
This tests score geometry without changing atom admission.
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
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import evaluate_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1263_fixed_atom_weight_calibration_v1')
DEFAULT_VARIANTS = (
    'raw',
    'sqrt_l1',
    'pow075_l1',
    'clip_median2_l1',
    'rank_decay_l1',
    'source_signed_l1',
    'uniform_l1',
    'rank_only_l1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay fixed-atom impact calibration variants.',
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
    parser.add_argument('--variants', default=','.join(DEFAULT_VARIANTS))
    return parser.parse_args()


def sign(value: float) -> float:
    if value < 0.0:
        return -1.0
    return 1.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def l1_match(values: list[float], target_l1: float) -> list[float]:
    current = sum(abs(value) for value in values)
    if current <= 0.0 or target_l1 <= 0.0:
        return values
    scale = target_l1 / current
    return [value * scale for value in values]


def transform_values(
    selected: list[tuple[int, float, float]],
    *,
    variant: str,
) -> list[float]:
    deltas = [float(delta) for _atom_id, _score, delta in selected]
    scores = [float(score) for _atom_id, score, _delta in selected]
    target_l1 = sum(abs(delta) for delta in deltas)
    if variant == 'raw':
        return deltas
    if variant == 'sqrt_l1':
        values = [sign(delta) * math.sqrt(abs(delta)) for delta in deltas]
        return l1_match(values, target_l1)
    if variant == 'pow075_l1':
        values = [sign(delta) * abs(delta) ** 0.75 for delta in deltas]
        return l1_match(values, target_l1)
    if variant == 'clip_median2_l1':
        cap = 2.0 * median([abs(delta) for delta in deltas])
        values = [
            sign(delta) * min(abs(delta), cap)
            for delta in deltas
        ]
        return l1_match(values, target_l1)
    if variant == 'rank_decay_l1':
        values = [
            delta / math.log2(rank + 2.0)
            for rank, delta in enumerate(deltas, start=1)
        ]
        return l1_match(values, target_l1)
    if variant == 'source_signed_l1':
        values = [
            sign(delta) * score
            for score, delta in zip(scores, deltas, strict=True)
        ]
        return l1_match(values, target_l1)
    if variant == 'uniform_l1':
        if not deltas:
            return []
        value = target_l1 / len(deltas)
        return [sign(delta) * value for delta in deltas]
    if variant == 'rank_only_l1':
        values = [
            sign(delta) / float(rank)
            for rank, delta in enumerate(deltas, start=1)
        ]
        return l1_match(values, target_l1)
    raise ValueError(f'unknown variant: {variant}')


def transform_predictions(
    selected: list[tuple[int, float, float]],
    *,
    variant: str,
) -> list[tuple[int, float, float]]:
    values = transform_values(selected, variant=variant)
    return [
        (atom_id, score, value)
        for (atom_id, score, _delta), value in zip(selected, values, strict=True)
    ]


def predictions_by_query(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    variant: str,
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        selected = all_ranked_predictions(example, allowed)[:8]
        out[key] = transform_predictions(selected, variant=variant)
    return out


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
        '# M1263 Fixed-Atom Weight Calibration',
        '',
        'M1263 freezes the source_abs/reserve0 top8 atom set and only changes',
        'the atom impact transform before native replay.',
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
    raw = sources.get('m1263_raw_s1')
    candidates = [
        row for name, row in sources.items()
        if name not in ('baseline', 'm1263_raw_s1')
    ]
    safe = [
        row for row in candidates
        if row['negative_metric_count'] == 0
    ]
    if not raw:
        return 'Raw baseline is missing; cannot interpret calibration variants.'
    better = [
        row for row in safe
        if row['score'] > raw['score'] + 1.0e-6
    ]
    if better:
        best = max(better, key=lambda row: row['score'])
        return (
            f'{best["variant"]} improves fixed-atom score geometry over raw. '
            'Run a stability audit before broader validation.'
        )
    return (
        'No fixed-atom calibration variant improves on raw signed_sum.  The '
        'score-geometry issue likely needs learned/listwise calibration or a '
        'different native scoring interface, not monotonic transforms.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    variants = parse_csv(args.variants)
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
            allowed = allowed_atoms(contrast)
            for variant in variants:
                predictions = predictions_by_query(
                    test_examples,
                    allowed,
                    variant=variant,
                )
                result = evaluate_predictions(
                    conn,
                    examples=test_examples,
                    predictions=predictions,
                    scale=1.0,
                )
                variant_rows.setdefault(f'm1263_{variant}_s1', []).extend(
                    result['rows'],
                )
            folds.append({
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            })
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
            summary={
                key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
                for key in (
                    'candidate_upper_bound',
                    'map_at_100',
                    'mrr_at_20',
                    'ndcg_at_10',
                    'recall_at_100',
                )
            } | {
                'mean_selected_count': (
                    sum(float(row['selected_count']) for row in rows) / len(rows)
                ),
                'query_count': len(rows),
            },
        )
    output_json = args.output_json or (
        args.output_root / 'm1263_fixed_atom_weight_calibration.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1263_fixed_atom_weight_calibration.md'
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
        'schema': 'm1263_fixed_atom_weight_calibration_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
        'variants': variants,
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
