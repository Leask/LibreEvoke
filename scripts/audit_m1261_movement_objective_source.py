#!/usr/bin/env python3
"""M1261 movement-aware objective source audit.

M1260 rejected another movement exception rule.  M1261 asks whether the same
movement signal is still useful as a training/source-objective label:

* accepted low-tail atoms: candidate positives
* rejected low-tail atoms: risk negatives

This is a target/harm separability audit only.  It does not run native replay.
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
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from audit_m1244_action_source_router_upper_bound import update_selected_stats
from audit_m1257_reserve1_document_movement import movement_features
from audit_m1257_reserve1_document_movement import query_rows
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1255_corrected_low_reserve_native import (
    corrected_low_tail_predictions,
)
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1261_movement_objective_source_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit movement-aware objective source separability.',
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


def accept_tail(features: dict[str, float]) -> bool:
    return (
        float(features['top10_new']) <= 0.0
        and float(features['top100_new']) <= 2.0
    )


def update_source(
    *,
    harms: dict[str, set[int]],
    name: str,
    selected: dict[str, list[int]],
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    update_selected_stats(
        harms=harms,
        name=name,
        selected=selected,
        stats=stats,
        targets=targets,
    )


def gap(row: dict[str, Any]) -> float:
    return float(row['precision']) - float(row['harm_precision'])


def build_sources(
    conn: psycopg.Connection[Any],
    *,
    allowed: set[int],
    examples: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, list[int]]], dict[str, Any]]:
    source_maps: dict[str, dict[str, list[int]]] = {
        'accepted_tail_only': {},
        'all_tail_only': {},
        'constrained_top8_tail': {},
        'rejected_tail_only': {},
        'reserve0_top8': {},
        'reserve1_top8_tail': {},
    }
    counters = {
        'accepted_tail_count': 0,
        'query_count': 0,
        'rejected_tail_count': 0,
        'tail_count': 0,
    }
    for example in examples:
        key = query_key(example)
        base = all_ranked_predictions(example, allowed)[:8]
        tail = corrected_low_tail_predictions(
            example,
            allowed,
            exclude={atom_id for atom_id, _score, _delta in base},
            top_n=1,
        )
        base_atoms = [atom_id for atom_id, _score, _delta in base]
        tail_atoms = [atom_id for atom_id, _score, _delta in tail]
        rows0 = query_rows(conn, example=example, predictions=base)
        rows1 = query_rows(conn, example=example, predictions=[*base, *tail])
        accepted = bool(tail_atoms) and accept_tail(movement_features(rows0, rows1))
        counters['query_count'] += 1
        counters['tail_count'] += int(bool(tail_atoms))
        counters['accepted_tail_count'] += int(accepted)
        counters['rejected_tail_count'] += int(bool(tail_atoms) and not accepted)
        source_maps['reserve0_top8'][key] = base_atoms
        source_maps['reserve1_top8_tail'][key] = [*base_atoms, *tail_atoms]
        source_maps['constrained_top8_tail'][key] = (
            [*base_atoms, *tail_atoms] if accepted else base_atoms
        )
        source_maps['all_tail_only'][key] = tail_atoms
        source_maps['accepted_tail_only'][key] = tail_atoms if accepted else []
        source_maps['rejected_tail_only'][key] = (
            tail_atoms if tail_atoms and not accepted else []
        )
    return source_maps, counters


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
        total_counters = {
            'accepted_tail_count': 0,
            'query_count': 0,
            'rejected_tail_count': 0,
            'tail_count': 0,
        }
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
            targets, harms = target_harm_by_examples(test_examples, allowed)
            source_maps, counters = build_sources(
                conn,
                allowed=allowed,
                examples=test_examples,
            )
            for name, selected in source_maps.items():
                update_source(
                    harms=harms,
                    name=name,
                    selected=selected,
                    stats=stats,
                    targets=targets,
                )
            for key, value in counters.items():
                total_counters[key] += value
            folds.append({
                'allowed_atom_count': len(allowed),
                'counters': counters,
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            })
    output_json = args.output_json or (
        args.output_root / 'm1261_movement_objective_source.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1261_movement_objective_source.md'
    )
    payload = {
        'counters': total_counters,
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1261_movement_objective_source_v1',
        'summary': finalize_stats(stats),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def interpret(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    reserve0 = summary['reserve0_top8']
    reserve1 = summary['reserve1_top8_tail']
    constrained = summary['constrained_top8_tail']
    accepted = summary['accepted_tail_only']
    rejected = summary['rejected_tail_only']
    if gap(accepted) <= gap(rejected):
        return (
            'Accepted tail atoms are not cleaner than rejected tail atoms.  Do '
            'not use this movement split as a training objective.'
        )
    if constrained['target_recall'] <= reserve0['target_recall']:
        return (
            'The movement-constrained source does not improve target recall over '
            'reserve0.  Keep the signal as anatomy only.'
        )
    if gap(constrained) < min(gap(reserve0), gap(reserve1)):
        return (
            'The constrained source improves recall but weakens the target/harm '
            'gap.  It is not a clean objective source yet.'
        )
    return (
        'Movement accepted/rejected tails are separable enough to define an '
        'objective source: reward accepted tail atoms and penalize rejected '
        'tail atoms before any native replay.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1261 Movement-Aware Objective Source',
        '',
        'M1261 tests whether M1258 movement acceptance can be used as an',
        'objective/source label rather than a hard replay gate.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["counters"]["query_count"]}`',
        f'- Tail count: `{payload["counters"]["tail_count"]}`',
        f'- Accepted tails: `{payload["counters"]["accepted_tail_count"]}`',
        f'- Rejected tails: `{payload["counters"]["rejected_tail_count"]}`',
        '',
        '## Target/Harm Frontier',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (gap(item[1]), item[1]['target_recall']),
        reverse=True,
    )
    for name, row in rows:
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{gap(row):.4f} | {row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'counters': payload['counters'],
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
