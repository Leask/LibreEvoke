#!/usr/bin/env python3
"""M1316 two-tier value native replay.

M1315 showed a CUB/NDCG frontier: smaller fill budgets preserve NDCG but lose
CUB, while fill4 preserves CUB but keeps a tiny NDCG regression. M1316 fixes
the fill4 membership and changes only the value pressure of fill atoms.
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
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1314_head_support_fill_native import parse_int_csv
from replay_m1314_head_support_fill_native import query_key
from replay_m1314_head_support_fill_native import row_prediction
from replay_m1314_head_support_fill_native import signed_sum
from replay_m1314_head_support_fill_native import source_rows_by_query
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1316_two_tier_value_native_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay two-tier prefix/fill value construction.',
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
    parser.add_argument('--fill-to-values', default='4')
    parser.add_argument('--fill-value-scales', default='0.25,0.5,0.75,1.0')
    parser.add_argument('--prefix-geometries', default='uniform_l1,signed_sum')
    return parser.parse_args()


def parse_float_csv(value: str) -> list[float]:
    values = []
    for item in parse_csv(value):
        number = float(item)
        if number <= 0.0:
            raise ValueError(f'scale must be positive: {item}')
        values.append(number)
    if not values:
        raise ValueError('at least one scale is required')
    return values


def prefix_predictions(
    rows: list[dict[str, Any]],
    *,
    geometry: str,
) -> list[tuple[int, float, float]]:
    if geometry == 'signed_sum':
        return [row_prediction(row) for row in rows]
    if geometry != 'uniform_l1':
        raise ValueError(f'unknown prefix geometry: {geometry}')
    values = [signed_sum(row) for row in rows]
    total_l1 = sum(abs(value) for value in values)
    value = total_l1 / len(values) if values and total_l1 > 0.0 else 0.0
    predictions = []
    for row, signed in zip(rows, values, strict=True):
        if value == 0.0 or signed == 0.0:
            continue
        delta = value if signed > 0.0 else -value
        predictions.append(row_prediction(row, delta=delta))
    return predictions


def build_two_tier_predictions(
    prefix: dict[str, list[dict[str, Any]]],
    rows: list[dict[str, Any]],
    support_maps: dict[str, dict[int, dict[str, float]]],
    *,
    fill_scale: float,
    fill_to: int,
    prefix_geometry: str,
) -> dict[str, list[tuple[int, float, float]]]:
    source_by_query = source_rows_by_query(
        rows,
        support_maps,
        fill_rule='head50_minus_tail',
    )
    out = {}
    for key in sorted(set(source_by_query) | set(prefix)):
        prefix_rows = prefix.get(key, [])
        selected_atoms = {int(row['atom_id']) for row in prefix_rows}
        predictions = prefix_predictions(prefix_rows, geometry=prefix_geometry)
        for row in source_by_query.get(key, []):
            if len(predictions) >= fill_to:
                break
            atom_id = int(row['atom_id'])
            if atom_id in selected_atoms:
                continue
            delta = fill_scale * signed_sum(row)
            if delta != 0.0:
                predictions.append(row_prediction(row, delta=delta))
            selected_atoms.add(atom_id)
        out[key] = predictions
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
        '# M1316 Two-Tier Value Native Replay',
        '',
        'M1316 fixes the M1314 head50-minus-tail fill4 membership and',
        'changes only the value pressure of fill atoms.',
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
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    sources = payload['surface']['sources']
    reference = sources.get('m1316_reference_m1314_fill4')
    candidates = [
        row for name, row in sources.items()
        if name.startswith('m1316_two_tier_')
    ]
    clean = [row for row in candidates if row['negative_metric_count'] == 0]
    if clean:
        best = max(clean, key=lambda row: row['score'])
        return (
            f'{best["variant"]} is macro-safe. Run row-level anatomy before '
            'any broader replay.'
        )
    if not reference:
        return 'Reference row is missing.'
    best_any = max(candidates, key=lambda row: row['score'], default=None)
    if best_any and best_any['score'] > reference['score'] + 1.0e-6:
        return (
            f'{best_any["variant"]} beats the M1314 reference but is not '
            'macro-safe. Stop unless the negative metric is smaller and '
            'structurally explainable.'
        )
    return (
        'Two-tier value scaling does not beat the M1314 reference. Stop this '
        'value-scaling branch.'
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
        support_maps = build_support_maps(conn, dataset_rows=dataset_rows)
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
                'm1316_source_abs_signed_sum_s1': predictions_for_mode(
                    test_examples,
                    fold_allowed,
                    mean_delta={},
                    mode='signed_sum',
                ),
            }
            for geometry in parse_csv(args.prefix_geometries):
                for fill_to in parse_int_csv(args.fill_to_values):
                    for fill_scale in parse_float_csv(args.fill_value_scales):
                        scale_tag = str(fill_scale).replace('.', 'p')
                        name = (
                            f'm1316_two_tier_{geometry}_head50_minus_tail'
                            f'_fill{fill_to}_fs{scale_tag}_s1'
                        )
                        variants[name] = build_two_tier_predictions(
                            prefix,
                            test_rows,
                            support_maps,
                            fill_scale=fill_scale,
                            fill_to=fill_to,
                            prefix_geometry=geometry,
                        )
            variants['m1316_reference_m1314_fill4'] = build_two_tier_predictions(
                prefix,
                test_rows,
                support_maps,
                fill_scale=1.0,
                fill_to=4,
                prefix_geometry='uniform_l1',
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
    output_json = args.output_json or args.output_root / 'm1316_native.json'
    output_md = args.output_md or args.output_root / 'm1316_native.md'
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1316_two_tier_value_native_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
    }
    payload['interpretation'] = interpret(payload)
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
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
