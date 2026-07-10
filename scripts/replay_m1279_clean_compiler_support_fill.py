#!/usr/bin/env python3
"""M1279 clean-compiler support-fill native replay."""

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
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1279_clean_compiler_support_fill_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay clean compiler prefix with source_abs support fill.',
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


def signed_sum(row: dict[str, Any]) -> float:
    return float(row['features'].get('signed_sum', 0.0))


def row_prediction(row: dict[str, Any], *, delta: float | None = None) -> tuple[int, float, float]:
    value = signed_sum(row) if delta is None else delta
    return (
        int(row['atom_id']),
        float(row['features'].get('abs_sum', abs(value))),
        value,
    )


def source_rows_by_query(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_query: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if signed_sum(row) == 0.0:
            continue
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        by_query.setdefault(query_key, []).append(row)
    for query_key in list(by_query):
        by_query[query_key].sort(
            key=lambda row: (-score_rule(row, 'source_abs'), int(row['atom_id'])),
        )
    return by_query


def build_predictions(
    prefix: dict[str, list[dict[str, Any]]],
    rows: list[dict[str, Any]],
    *,
    fill_to: int,
    prefix_geometry: str,
) -> dict[str, list[tuple[int, float, float]]]:
    source_by_query = source_rows_by_query(rows)
    out = {}
    query_keys = sorted(set(source_by_query) | set(prefix))
    for query_key in query_keys:
        prefix_rows = prefix.get(query_key, [])
        selected_atoms = {int(row['atom_id']) for row in prefix_rows}
        predictions: list[tuple[int, float, float]] = []
        if prefix_geometry == 'signed_sum':
            predictions.extend(row_prediction(row) for row in prefix_rows)
        elif prefix_geometry == 'uniform_l1':
            values = [signed_sum(row) for row in prefix_rows]
            total_l1 = sum(abs(value) for value in values)
            value = total_l1 / len(values) if values and total_l1 > 0.0 else 0.0
            for row, signed in zip(prefix_rows, values, strict=True):
                if value == 0.0 or signed == 0.0:
                    continue
                delta = value if signed > 0.0 else -value
                predictions.append(row_prediction(row, delta=delta))
        else:
            raise ValueError(f'unknown prefix geometry: {prefix_geometry}')
        for row in source_by_query.get(query_key, []):
            if len(predictions) >= fill_to:
                break
            atom_id = int(row['atom_id'])
            if atom_id in selected_atoms:
                continue
            predictions.append(row_prediction(row))
            selected_atoms.add(atom_id)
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
        '# M1279 Clean Compiler Support-Fill Replay',
        '',
        'M1279 keeps the M1277 precision prefix, then fills remaining support',
        'budget from source_abs signed_sum atoms.',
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
    reference = sources.get('m1279_source_abs_signed_sum_s1')
    candidates = [
        row for name, row in sources.items()
        if name.startswith('m1279_prefix_')
        and row['negative_metric_count'] == 0
    ]
    if not reference:
        return 'Source-abs reference is missing.'
    if not candidates:
        return 'No support-fill variant is macro-safe.  Stop this repair.'
    best = max(candidates, key=lambda row: row['score'])
    if best['score'] > reference['score'] + 1.0e-6:
        return (
            f'{best["variant"]} beats source_abs signed_sum on hard rows.  Run '
            'a row-level audit before full shared15.'
        )
    return (
        'Support-fill restores safety but does not beat the source_abs '
        'reference.  Keep the clean compiler as a training signal only.'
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
            prefix = selected_rows_by_threshold(
                test_rows,
                test_probs,
                max_per_query=3,
                threshold=threshold,
            )
            variants = {
                'm1279_source_abs_signed_sum_s1': predictions_for_mode(
                    test_examples,
                    fold_allowed,
                    mean_delta={},
                    mode='signed_sum',
                ),
            }
            for fill_to in (4, 8):
                for geometry in ('signed_sum', 'uniform_l1'):
                    name = f'm1279_prefix_{geometry}_fill{fill_to}_s1'
                    variants[name] = build_predictions(
                        prefix,
                        test_rows,
                        fill_to=fill_to,
                        prefix_geometry=geometry,
                    )
            fold = {
                'heldout_dataset': heldout,
                'prefix_selected_count': sum(len(value) for value in prefix.values()),
                'query_count': len(test_examples),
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
        args.output_root / 'm1279_clean_compiler_support_fill.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1279_clean_compiler_support_fill.md'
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
        'schema': 'm1279_clean_compiler_support_fill_v1',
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
