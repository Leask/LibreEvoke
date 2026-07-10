#!/usr/bin/env python3
"""M1278 native replay for the M1277 clean-objective compiler."""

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
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1278_clean_compiler_native_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1277 clean compiler selections natively.',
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


def selected_rows_by_threshold(
    rows: list[dict[str, Any]],
    probabilities: list[float],
    *,
    max_per_query: int,
    threshold: float,
) -> dict[str, list[dict[str, Any]]]:
    by_query: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    for row, probability in zip(rows, probabilities, strict=True):
        if probability < threshold:
            continue
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        by_query.setdefault(query_key, []).append((probability, row))
    return {
        query_key: [
            row for _probability, row in sorted(
                values,
                key=lambda item: (-item[0], int(item[1]['atom_id'])),
            )[:max_per_query]
        ]
        for query_key, values in by_query.items()
    }


def signed_sum_predictions(
    selected: dict[str, list[dict[str, Any]]],
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for query_key, rows in selected.items():
        predictions = []
        for row in rows:
            signed_sum = float(row['features'].get('signed_sum', 0.0))
            abs_sum = float(row['features'].get('abs_sum', abs(signed_sum)))
            if signed_sum == 0.0:
                continue
            predictions.append((int(row['atom_id']), abs_sum, signed_sum))
        out[query_key] = predictions
    return out


def uniform_l1_predictions(
    selected: dict[str, list[dict[str, Any]]],
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for query_key, rows in selected.items():
        signed = [
            float(row['features'].get('signed_sum', 0.0))
            for row in rows
        ]
        total_l1 = sum(abs(value) for value in signed)
        value = total_l1 / len(rows) if rows and total_l1 > 0.0 else 0.0
        predictions = []
        for row, signed_sum in zip(rows, signed, strict=True):
            if value == 0.0 or signed_sum == 0.0:
                continue
            delta = value if signed_sum > 0.0 else -value
            predictions.append((int(row['atom_id']), abs(signed_sum), delta))
        out[query_key] = predictions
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
        '# M1278 Clean Compiler Native Replay',
        '',
        'M1278 replays the M1277 clean-objective compiler selections through',
        'the native retrieval path on hard rows only.',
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
    reference = sources.get('m1278_source_abs_signed_sum_s1')
    candidates = [
        row for name, row in sources.items()
        if name.startswith('m1278_model_')
        and row['negative_metric_count'] == 0
    ]
    if not reference:
        return 'Source-abs signed-sum reference is missing.'
    if not candidates:
        return (
            'No clean-compiler native variant is macro-safe.  Do not scale '
            'this compiler selection.'
        )
    best = max(candidates, key=lambda row: row['score'])
    if best['score'] > reference['score'] + 1.0e-6:
        return (
            f'{best["variant"]} beats the source_abs signed-sum reference on '
            'hard-row native replay.  Run a row-level audit before any full '
            'shared15 replay.'
        )
    return (
        'The clean compiler is safe but weaker than source_abs signed_sum.  '
        'Keep it as a precision signal, not a native policy.'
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
            train_dataset_rows = [
                row for row in dataset_rows if row['dataset'] != heldout
            ]
            test_dataset_rows = [
                row for row in dataset_rows if row['dataset'] == heldout
            ]
            train_atoms = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['atom_rows']
            ]
            train_examples = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['examples']
            ]
            test_examples = [
                row
                for dataset_row in test_dataset_rows
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            fold_allowed = allowed_atoms(contrast)
            train_rows = candidate_rows(train_examples, fold_allowed, contrast)
            test_rows = candidate_rows(test_examples, fold_allowed, contrast)
            names = feature_names(train_rows)
            model = train_model(train_rows, names)
            train_targets, train_harms = target_harm_by_rows(train_rows)
            train_probs = predict_prob(model, train_rows, names)
            threshold, train_summary = choose_threshold(
                train_rows,
                train_probs,
                harms=train_harms,
                max_per_query=3,
                targets=train_targets,
            )
            test_probs = predict_prob(model, test_rows, names)
            selected = selected_rows_by_threshold(
                test_rows,
                test_probs,
                max_per_query=3,
                threshold=threshold,
            )
            variants = {
                'm1278_model_signed_sum_s1': signed_sum_predictions(selected),
                'm1278_model_uniform_l1_s1': uniform_l1_predictions(selected),
                'm1278_source_abs_signed_sum_s1': predictions_for_mode(
                    test_examples,
                    fold_allowed,
                    mean_delta={},
                    mode='signed_sum',
                ),
            }
            fold = {
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
                'selected_count': sum(len(value) for value in selected.values()),
                'threshold': threshold,
                'train_summary': train_summary,
            }
            for name, predictions in variants.items():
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
        args.output_root / 'm1278_clean_compiler_native.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1278_clean_compiler_native.md'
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
        'schema': 'm1278_clean_compiler_native_v1',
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
        'folds': payload['folds'],
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
