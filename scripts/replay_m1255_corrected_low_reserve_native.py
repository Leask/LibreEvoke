#!/usr/bin/env python3
"""M1255 corrected low-action reserve native replay.

M1250 reported `top8_low0_s1` as the best safe native replay, but its
`low_tail_predictions()` helper appended before checking `top_n`, so
`low_reserve=0` still added one low-tail atom.

M1255 fixes that off-by-one and reruns the reserve frontier:

* true reserve0
* reserve1
* reserve2
* reserve4
* reserve8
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
from audit_m1244_action_source_router_upper_bound import score_action_rows
from replay_m1250_low_action_reserve_native import action_delta_rows
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1255_corrected_low_reserve_native_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay corrected low-action reserve source natively.',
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


def corrected_low_tail_predictions(
    example: dict[str, Any],
    allowed: set[int],
    *,
    exclude: set[int],
    top_n: int,
) -> list[tuple[int, float, float]]:
    if top_n <= 0:
        return []
    rows_by_atom = action_delta_rows(example, allowed)['low']
    ranked = []
    for score, atom_id in score_action_rows(example, allowed, action='low'):
        if atom_id in exclude:
            continue
        delta = rows_by_atom.get(atom_id, (score, 0.0))[1]
        ranked.append((atom_id, score, delta))
        if len(ranked) >= top_n:
            break
    return ranked


def predictions_by_query(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    low_reserve: int,
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        base = all_ranked_predictions(example, allowed)[:8]
        tail = corrected_low_tail_predictions(
            example,
            allowed,
            exclude={atom_id for atom_id, _score, _delta in base},
            top_n=low_reserve,
        )
        out[key] = [*base, *tail]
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
        '# M1255 Corrected Low-Reserve Native Replay',
        '',
        'M1255 fixes the M1250 low-reserve off-by-one and reruns the native',
        'frontier.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        selected = row['summary'].get('mean_selected_count', 0.0)
        lines.append(
            f'| `{row["variant"]}` | {selected:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    rows = [
        row for name, row in payload['surface']['sources'].items()
        if name != 'baseline'
    ]
    if not rows:
        return 'No corrected low-reserve variants were evaluated.'
    safe = [row for row in rows if row['negative_metric_count'] == 0]
    if not safe:
        return (
            'No corrected low-reserve variant is macro-safe.  Do not continue '
            'this source without a new safety mechanism.'
        )
    best = max(safe, key=lambda row: row['score'])
    reserve0 = payload['surface']['sources'].get('m1255_reserve0_s1')
    if reserve0 and best['score'] > reserve0['score']:
        return (
            f'{best["variant"]} improves over true reserve0.  The low-tail '
            'reserve remains structurally useful after fixing M1250.'
        )
    return (
        f'{best["variant"]} is the best safe variant, but low-tail reserve '
        'does not beat true reserve0.  Treat the old M1250 advantage as an '
        'off-by-one artifact.'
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
            allowed = allowed_atoms(contrast)
            fold = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            }
            for reserve in (0, 1, 2, 4, 8):
                predictions = predictions_by_query(
                    test_examples,
                    allowed,
                    low_reserve=reserve,
                )
                for scale in (0.5, 1.0):
                    name = f'm1255_reserve{reserve}_s{scale:g}'
                    result = evaluate_predictions(
                        conn,
                        examples=test_examples,
                        predictions=predictions,
                        scale=scale,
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
        summary = summarize_rows(rows)
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summary,
        )
    output_json = args.output_json or (
        args.output_root / 'm1255_corrected_low_reserve_native.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1255_corrected_low_reserve_native.md'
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
        'schema': 'm1255_corrected_low_reserve_native_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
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
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
