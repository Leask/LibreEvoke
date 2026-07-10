#!/usr/bin/env python3
"""M1336 native replay for rank-prefix plus low-weight tail blend.

M1335 showed candidate_tail has reasonable pre-scoring target base rate, while
M1333 showed selecting a small tail subset is not separable. M1336 tests a
different construction: keep rank_prefix as a high-precision anchor, then add
the whole candidate tail at a low continuous weight.

This is a hard-row native smoke before any full shared15 replay.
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
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from audit_m1318_two_stage_row_anatomy import dataset_summary
from audit_m1318_two_stage_row_anatomy import metric_delta
from audit_m1318_two_stage_row_anatomy import query_harm_summary
from audit_m1332_source_objective_construction import build_sources_for_fold
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1316_two_tier_value_native import build_two_tier_predictions
from replay_m1317_two_stage_native import prefix_only_predictions
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1336_prefix_tail_blend_native_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay rank-prefix plus low-weight tail blend natively.',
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
    parser.add_argument('--tail-scales', default='0.05,0.1,0.25,0.5')
    return parser.parse_args()


def parse_float_csv(value: str) -> list[float]:
    return [float(part) for part in value.split(',') if part.strip()]


def scaled_prediction(
    atom_id: int,
    score: float,
    delta: float,
    scale: float,
) -> tuple[int, float, float]:
    return (int(atom_id), abs(float(score)) * scale, float(delta) * scale)


def blend_predictions(
    *,
    prefix: list[tuple[int, float, float]],
    source_name: str,
    sources: dict[str, list[tuple[int, float, float]]],
    tail_scale: float,
) -> list[tuple[int, float, float]]:
    prefix_atoms = {int(atom_id) for atom_id, _score, _delta in prefix}
    if source_name == 'candidate_tail':
        tail = [
            row for row in sources['candidate_self']
            if int(row[0]) not in prefix_atoms
        ]
    elif source_name == 'fill_tail':
        tail = [
            row for row in sources['rank_fill']
            if int(row[0]) not in prefix_atoms
        ]
    elif source_name == 'candidate_x_fill':
        fill_atoms = {int(atom_id) for atom_id, _score, _delta in sources['rank_fill']}
        tail = [
            row for row in sources['candidate_self']
            if int(row[0]) not in prefix_atoms and int(row[0]) in fill_atoms
        ]
    else:
        raise ValueError(f'unknown source: {source_name}')
    return [
        *prefix,
        *[
            scaled_prediction(atom_id, score, delta, tail_scale)
            for atom_id, score, delta in tail
        ],
    ]


def evaluate_predictions(
    conn: psycopg.Connection[Any],
    *,
    examples: list[dict[str, Any]],
    predictions: dict[str, list[tuple[int, float, float]]],
    variant: str,
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        selected = predictions.get(key, [])
        query = example['context']['query']
        if selected:
            query = generated_query(query, selected, scale=1.0)
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=example['context']['eval_args'],
            doc_ord_map_table=example['doc_ord_map_table'],
            query=query,
        )
        docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        metrics = metrics_for_query(
            docs,
            example['context']['qrels'],
            candidate_k=1000,
        )
        rows.append({
            'baseline_metrics': example['baseline_metrics'],
            'dataset': example['dataset'],
            'delta_vs_baseline': metric_delta(
                metrics,
                example['baseline_metrics'],
            ),
            'metrics': metrics,
            'query_id': key,
            'selected_count': len(selected),
            'variant': variant,
        })
    return rows


def summarize_variant(
    *,
    baseline: dict[str, Any],
    rows: list[dict[str, Any]],
    variant: str,
) -> dict[str, Any]:
    return source_row(
        baseline=baseline,
        name=variant,
        summary=summarize_rows(rows),
    ) | {
        'datasets': dataset_summary(rows),
        'query_harm': query_harm_summary(rows),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['variants'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1336 Prefix Tail Blend Native',
        '',
        'M1336 keeps rank_prefix as anchor and blends candidate/fill tail atoms',
        'with low continuous weights.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["baseline"]["query_count"]}`',
        '',
        '| Variant | Selected | NegMetrics | DatasetNeg | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        dataset_neg = sum(
            item['negative_metric_count']
            for item in row['datasets'].values()
        )
        lines.append(
            f'| `{row["variant"]}` | '
            f'{row["summary"]["mean_selected_count"]:.3f} | '
            f'{row["negative_metric_count"]} | {dataset_neg} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['variants']
    clean = []
    for row in rows.values():
        dataset_neg = sum(
            item['negative_metric_count']
            for item in row['datasets'].values()
        )
        if row['negative_metric_count'] == 0 and dataset_neg == 0:
            clean.append(row)
    if clean:
        best = max(clean, key=lambda row: row['score'])
        return (
            f'{best["variant"]} is clean on hard-row native smoke. Run full '
            'shared15 row anatomy before promotion.'
        )
    best = max(rows.values(), key=lambda row: row['score'])
    return (
        f'{best["variant"]} is best, but no blend is row-clean. Do not scale '
        'without a stronger safety mechanism.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    tail_scales = parse_float_csv(args.tail_scales)
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    dataset_rows = []
    folds = []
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
            test_prefix = selected_rows_by_threshold(
                test_rows,
                test_probs,
                max_per_query=3,
                threshold=threshold,
            )
            prefix_predictions = prefix_only_predictions(
                test_prefix,
                geometry='uniform_l1',
            )
            fill_predictions = build_two_tier_predictions(
                test_prefix,
                test_rows,
                support_maps,
                fill_scale=0.5,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            sources = build_sources_for_fold(
                allowed=fold_allowed,
                examples=test_examples,
                fill_predictions=fill_predictions,
                prefix_predictions=prefix_predictions,
            )
            prediction_variants = {
                'rank_prefix': prefix_predictions,
            }
            for source_name in ('candidate_tail', 'candidate_x_fill', 'fill_tail'):
                for tail_scale in tail_scales:
                    scale_name = f'{tail_scale:g}'.replace('.', 'p')
                    variant = f'm1336_{source_name}_s{scale_name}'
                    prediction_variants[variant] = {
                        key: blend_predictions(
                            prefix=prefix_predictions.get(key, []),
                            source_name=source_name,
                            sources=query_sources,
                            tail_scale=tail_scale,
                        )
                        for key, query_sources in sources.items()
                    }
            fold = {
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
                'threshold': threshold,
                'train_summary': train_summary,
            }
            for variant, predictions in prediction_variants.items():
                rows = evaluate_predictions(
                    conn,
                    examples=test_examples,
                    predictions=predictions,
                    variant=variant,
                )
                variant_rows.setdefault(variant, []).extend(rows)
                fold[variant] = summarize_rows(rows)
            folds.append(fold)
    variants = {
        name: summarize_variant(
            baseline=baseline,
            rows=rows,
            variant=name,
        )
        for name, rows in variant_rows.items()
    }
    output_json = args.output_json or (
        args.output_root / 'm1336_prefix_tail_blend_native.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1336_prefix_tail_blend_native.md'
    )
    payload = {
        'baseline': baseline,
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1336_prefix_tail_blend_native_v1',
        'variants': variants,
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
