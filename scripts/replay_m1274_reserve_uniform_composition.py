#!/usr/bin/env python3
"""M1274 reserve/uniform source-geometry composition.

M1255 found that exactly one low-tail reserve atom is structurally useful.
M1263 found that uniform_l1 score geometry is macro-positive for reserve0.
M1274 tests whether these two positive signals compose without adding another
query-time gate.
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
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1255_corrected_low_reserve_native import (
    corrected_low_tail_predictions,
)
from replay_m1263_fixed_atom_weight_calibration import transform_predictions
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1274_reserve_uniform_composition_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay reserve/uniform source-geometry composition.',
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


def predictions_by_query(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    reserve: int,
    weight_variant: str,
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        base = all_ranked_predictions(example, allowed)[:8]
        tail = corrected_low_tail_predictions(
            example,
            allowed,
            exclude={atom_id for atom_id, _score, _delta in base},
            top_n=reserve,
        )
        selected = [*base, *tail]
        out[key] = transform_predictions(selected, variant=weight_variant)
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
        '# M1274 Reserve/Uniform Composition',
        '',
        'M1274 composes two previously positive signals without a gate:',
        '`reserve1` source construction and `uniform_l1` impact geometry.',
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
    reserve0_raw = sources.get('m1274_reserve0_raw_s1')
    reserve0_uniform = sources.get('m1274_reserve0_uniform_l1_s1')
    reserve1_raw = sources.get('m1274_reserve1_raw_s1')
    reserve1_uniform = sources.get('m1274_reserve1_uniform_l1_s1')
    if not all([reserve0_raw, reserve0_uniform, reserve1_raw, reserve1_uniform]):
        return 'Required comparison rows are missing.'
    if reserve1_uniform['negative_metric_count'] != 0:
        return (
            'reserve1_uniform_l1 is not macro-safe.  The reserve and uniform '
            'signals do not compose in this direct form.'
        )
    target = max(reserve0_uniform['score'], reserve1_raw['score'])
    if reserve1_uniform['score'] > target:
        return (
            'reserve1_uniform_l1 improves over both component baselines.  Run '
            'a row-level stability audit before considering full promotion.'
        )
    return (
        'reserve1_uniform_l1 is safe but does not beat the better component.  '
        'Do not continue this composition as a standalone route.'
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
            for reserve in (0, 1):
                for weight_variant in ('raw', 'uniform_l1'):
                    name = f'm1274_reserve{reserve}_{weight_variant}_s1'
                    predictions = predictions_by_query(
                        test_examples,
                        fold_allowed,
                        reserve=reserve,
                        weight_variant=weight_variant,
                    )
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
        args.output_root / 'm1274_reserve_uniform_composition.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1274_reserve_uniform_composition.md'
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
        'schema': 'm1274_reserve_uniform_composition_v1',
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
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
