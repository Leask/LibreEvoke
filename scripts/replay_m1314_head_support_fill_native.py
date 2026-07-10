#!/usr/bin/env python3
"""M1314 clean-prefix plus head-support fill native replay.

M1279 restored CUB with source_abs fill but still harmed NDCG.  M1314 keeps
the same clean compiler prefix and changes only the fill order to prefer atoms
with native head-document support for the current query.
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
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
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


DEFAULT_OUTPUT_ROOT = Path('runs/m1314_head_support_fill_native_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay clean prefix with head-support fill.',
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
    parser.add_argument(
        '--fill-rules',
        default='source_abs,head10,head50,head50_minus_tail,source_x_head50',
    )
    parser.add_argument('--prefix-geometries', default='signed_sum,uniform_l1')
    return parser.parse_args()


def query_key(row: dict[str, Any]) -> str:
    return f'{row["dataset"]}:{row["query_id"]}'


def parse_int_csv(value: str) -> list[int]:
    values = []
    for item in parse_csv(value):
        number = int(item)
        if number <= 0:
            raise ValueError(f'fill value must be positive: {item}')
        values.append(number)
    if not values:
        raise ValueError('at least one fill value is required')
    return values


def signed_sum(row: dict[str, Any]) -> float:
    return float(row['features'].get('signed_sum', 0.0))


def row_prediction(row: dict[str, Any], *, delta: float | None = None) -> tuple[int, float, float]:
    value = signed_sum(row) if delta is None else delta
    return (
        int(row['atom_id']),
        float(row['features'].get('abs_sum', abs(value))),
        value,
    )


def support_score(
    row: dict[str, Any],
    support_maps: dict[str, dict[int, dict[str, float]]],
    *,
    rule: str,
) -> float:
    support = support_maps.get(query_key(row), {}).get(int(row['atom_id']), {})
    source = score_rule(row, 'source_abs')
    if rule == 'source_abs':
        return source
    if rule == 'head10':
        return float(support.get('top10_impact_sum', 0.0))
    if rule == 'head50':
        return float(support.get('top50_impact_sum', 0.0))
    if rule == 'head50_minus_tail':
        return (
            float(support.get('top50_impact_sum', 0.0))
            - float(support.get('tail100_256_impact_sum', 0.0))
        )
    if rule == 'source_x_head50':
        return source * (1.0 + float(support.get('top50_impact_sum', 0.0)))
    raise ValueError(f'unknown fill rule: {rule}')


def source_rows_by_query(
    rows: list[dict[str, Any]],
    support_maps: dict[str, dict[int, dict[str, float]]],
    *,
    fill_rule: str,
) -> dict[str, list[dict[str, Any]]]:
    by_query: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if signed_sum(row) == 0.0:
            continue
        by_query.setdefault(query_key(row), []).append(row)
    for key in list(by_query):
        by_query[key].sort(
            key=lambda row: (
                -support_score(row, support_maps, rule=fill_rule),
                -score_rule(row, 'source_abs'),
                int(row['atom_id']),
            ),
        )
    return by_query


def build_predictions(
    prefix: dict[str, list[dict[str, Any]]],
    rows: list[dict[str, Any]],
    support_maps: dict[str, dict[int, dict[str, float]]],
    *,
    fill_rule: str,
    fill_to: int,
    prefix_geometry: str,
) -> dict[str, list[tuple[int, float, float]]]:
    source_by_query = source_rows_by_query(
        rows,
        support_maps,
        fill_rule=fill_rule,
    )
    out = {}
    for key in sorted(set(source_by_query) | set(prefix)):
        prefix_rows = prefix.get(key, [])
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
        for row in source_by_query.get(key, []):
            if len(predictions) >= fill_to:
                break
            atom_id = int(row['atom_id'])
            if atom_id in selected_atoms:
                continue
            predictions.append(row_prediction(row))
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
        '# M1314 Head-Support Fill Native Replay',
        '',
        'M1314 keeps the M1277 clean prefix but fills support atoms using',
        'native head-document support rather than only source_abs order.',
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
    reference = sources.get('m1314_source_abs_signed_sum_s1')
    candidates = [
        row for name, row in sources.items()
        if name.startswith('m1314_prefix_')
    ]
    if not reference:
        return 'Source-abs reference is missing.'
    clean = [row for row in candidates if row['negative_metric_count'] == 0]
    if clean:
        best = max(clean, key=lambda row: row['score'])
        if best['score'] > reference['score'] + 1.0e-6:
            return (
                f'{best["variant"]} is macro-safe and beats source_abs.  '
                'Run row-level anatomy before broader scale.'
            )
    best_any = max(candidates, key=lambda row: row['score'], default=None)
    if best_any and best_any['score'] > reference['score'] + 1.0e-6:
        return (
            f'{best_any["variant"]} improves score but is not macro-safe.  '
            'Inspect whether the remaining harm is NDCG-only before stopping.'
        )
    return (
        'Head-support fill does not beat the source_abs repair.  Do not scale '
        'this fill-order branch.'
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
                'm1314_source_abs_signed_sum_s1': predictions_for_mode(
                    test_examples,
                    fold_allowed,
                    mean_delta={},
                    mode='signed_sum',
                ),
            }
            fill_to_values = parse_int_csv(args.fill_to_values)
            fill_rules = parse_csv(args.fill_rules)
            prefix_geometries = parse_csv(args.prefix_geometries)
            for fill_rule in fill_rules:
                for geometry in prefix_geometries:
                    for fill_to in fill_to_values:
                        name = (
                            f'm1314_prefix_{geometry}_{fill_rule}'
                            f'_fill{fill_to}_s1'
                        )
                        variants[name] = build_predictions(
                            prefix,
                            test_rows,
                            support_maps,
                            fill_rule=fill_rule,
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
    output_json = args.output_json or args.output_root / 'm1314_native.json'
    output_md = args.output_md or args.output_root / 'm1314_native.md'
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1314_head_support_fill_native_v1',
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
