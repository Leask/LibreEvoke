#!/usr/bin/env python3
"""M1338 atom-risk penalty for candidate-tail blend.

M1337 showed candidate-tail blend harm is not pure noise: a small group of tail
atoms covers many harmful queries, but those atoms span rows and are not safe
enough for a post-hoc selector.  M1338 tests the source/objective-level version:
learn risky tail atoms on training folds, then penalize them on heldout rows.

This is a hard-row LODO smoke.  It is not a full shared15 replay.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import score_delta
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
from audit_m1337_prefix_tail_row_anatomy import diff_metrics
from audit_m1337_prefix_tail_row_anatomy import evaluate_query
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1316_two_tier_value_native import build_two_tier_predictions
from replay_m1317_two_stage_native import prefix_only_predictions
from replay_m1336_prefix_tail_blend_native import blend_predictions
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1338_atom_risk_tail_penalty_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay LODO atom-risk penalty over candidate tail.',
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
    parser.add_argument('--tail-scale', type=float, default=0.5)
    parser.add_argument('--risk-thresholds', default='0.55,0.70,0.85')
    parser.add_argument('--min-harm-count', type=int, default=2)
    return parser.parse_args()


def parse_float_csv(value: str) -> list[float]:
    return [float(part) for part in value.split(',') if part.strip()]


def candidate_tail(
    *,
    prefix: list[tuple[int, float, float]],
    sources: dict[str, list[tuple[int, float, float]]],
) -> list[tuple[int, float, float]]:
    prefix_atoms = {int(atom_id) for atom_id, _score, _delta in prefix}
    return [
        row for row in sources['candidate_self']
        if int(row[0]) not in prefix_atoms
    ]


def apply_penalty(
    *,
    mode: str,
    prefix: list[tuple[int, float, float]],
    risk: dict[int, dict[str, float]],
    risk_threshold: float,
    sources: dict[str, list[tuple[int, float, float]]],
    tail_scale: float,
) -> list[tuple[int, float, float]]:
    tail = candidate_tail(prefix=prefix, sources=sources)
    adjusted = []
    for atom_id, score, delta in tail:
        atom_id = int(atom_id)
        row = risk.get(atom_id, {})
        precision = float(row.get('harm_precision', 0.0))
        is_risky = precision >= risk_threshold
        if mode == 'drop' and is_risky:
            continue
        if mode == 'downweight' and is_risky:
            scale = tail_scale * 0.25
        elif mode == 'soft' and is_risky:
            scale = tail_scale * max(0.0, 1.0 - precision)
        else:
            scale = tail_scale
        adjusted.append((atom_id, abs(float(score)) * scale, float(delta) * scale))
    return [*prefix, *adjusted]


def train_atom_risk(
    conn: psycopg.Connection[Any],
    *,
    examples: list[dict[str, Any]],
    prefix_predictions: dict[str, list[tuple[int, float, float]]],
    sources: dict[str, dict[str, list[tuple[int, float, float]]]],
    tail_scale: float,
) -> dict[int, dict[str, float]]:
    harm_counts: Counter[int] = Counter()
    help_counts: Counter[int] = Counter()
    flat_counts: Counter[int] = Counter()
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        prefix = prefix_predictions.get(key, [])
        blend = blend_predictions(
            prefix=prefix,
            source_name='candidate_tail',
            sources=sources[key],
            tail_scale=tail_scale,
        )
        prefix_atoms = {int(atom_id) for atom_id, _score, _delta in prefix}
        tail_atom_ids = [
            int(atom_id)
            for atom_id, _score, _delta in blend
            if int(atom_id) not in prefix_atoms
        ]
        _prefix_rows, prefix_metrics = evaluate_query(
            conn,
            example=example,
            predictions=prefix,
        )
        _blend_rows, blend_metrics = evaluate_query(
            conn,
            example=example,
            predictions=blend,
        )
        delta = diff_metrics(blend_metrics, prefix_metrics)
        score = score_delta(delta)
        if score < -1e-12:
            target_counter = harm_counts
        elif score > 1e-12:
            target_counter = help_counts
        else:
            target_counter = flat_counts
        for atom_id in tail_atom_ids:
            target_counter[atom_id] += 1
    risk = {}
    for atom_id in set(harm_counts) | set(help_counts) | set(flat_counts):
        harm = harm_counts[atom_id]
        help_ = help_counts[atom_id]
        flat = flat_counts[atom_id]
        supervised = harm + help_
        risk[atom_id] = {
            'flat_count': flat,
            'harm_count': harm,
            'harm_precision': (
                harm / supervised if supervised else 0.0
            ),
            'help_count': help_,
            'supervised_count': supervised,
            'total_count': supervised + flat,
        }
    return risk


def prune_risk(
    risk: dict[int, dict[str, float]],
    *,
    min_harm_count: int,
) -> dict[int, dict[str, float]]:
    return {
        atom_id: row
        for atom_id, row in risk.items()
        if int(row['harm_count']) >= min_harm_count
    }


def summarize_variant(
    *,
    baseline: dict[str, Any],
    rows: list[dict[str, Any]],
    variant: str,
) -> dict[str, Any]:
    summary = summarize_rows(rows)
    return source_row(
        baseline=baseline,
        name=variant,
        summary=summary,
    ) | {
        'datasets': dataset_summary(rows),
        'query_harm': query_harm_summary(rows),
    }


def evaluate_variant_rows(
    conn: psycopg.Connection[Any],
    *,
    examples: list[dict[str, Any]],
    predictions_by_key: dict[str, list[tuple[int, float, float]]],
    variant: str,
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        predictions = predictions_by_key.get(key, [])
        _feature_rows, metrics = evaluate_query(
            conn,
            example=example,
            predictions=predictions,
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
            'selected_count': len(predictions),
            'variant': variant,
        })
    return rows


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['variants'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1338 Atom-Risk Tail Penalty',
        '',
        'M1338 learns risky candidate-tail atoms on training folds and penalizes',
        'them on heldout hard rows.  It tests whether M1337 harm concentration',
        'transfers as a source-level penalty.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["baseline"]["query_count"]}`',
        '',
        '## Macro',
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
    best = payload['best_variant']
    lines.extend([
        '',
        '## Dataset Deltas for Best Variant',
        '',
        '| Dataset | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in payload['variants'][best]['datasets'].items():
        lines.append(
            f'| `{dataset}` | {row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} |'
        )
    lines.extend([
        '',
        '## Fold Risk Stats',
        '',
        '| Heldout | RiskAtoms | TopRiskAtoms |',
        '| --- | ---: | --- |',
    ])
    for fold in payload['folds']:
        lines.append(
            f'| `{fold["heldout_dataset"]}` | '
            f'{fold["risk_atom_count"]} | '
            f'`{fold["top_risk_atoms"][:8]}` |'
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    base = payload['variants']['m1338_candidate_tail_s0p5']
    best = payload['variants'][payload['best_variant']]
    base_dataset_neg = sum(
        row['negative_metric_count']
        for row in base['datasets'].values()
    )
    best_dataset_neg = sum(
        row['negative_metric_count']
        for row in best['datasets'].values()
    )
    if (
        best['score'] > base['score']
        and best_dataset_neg <= base_dataset_neg
        and best['negative_metric_count'] <= base['negative_metric_count']
    ):
        return (
            f'{best["variant"]} improves the unpenalized tail blend without '
            'increasing macro or dataset harm. Promote to a bounded full '
            'shared15 smoke before any broader claim.'
        )
    return (
        'Fold-trained atom-risk penalties do not beat the unpenalized tail '
        'blend safely. This rejects the simple global risky-atom repair; move '
        'harm separation into a richer generated-tail objective or stop this '
        'local branch.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    risk_thresholds = parse_float_csv(args.risk_thresholds)
    variant_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    folds = []
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            collect_cub_examples(conn, args=args, dataset=dataset)
            for dataset in datasets
        ]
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
            train_selected = selected_rows_by_threshold(
                train_rows,
                train_probs,
                max_per_query=3,
                threshold=threshold,
            )
            test_probs = predict_prob(model, test_rows, names)
            test_selected = selected_rows_by_threshold(
                test_rows,
                test_probs,
                max_per_query=3,
                threshold=threshold,
            )
            train_prefix = prefix_only_predictions(
                train_selected,
                geometry='uniform_l1',
            )
            test_prefix = prefix_only_predictions(
                test_selected,
                geometry='uniform_l1',
            )
            train_fill = build_two_tier_predictions(
                train_selected,
                train_rows,
                support_maps,
                fill_scale=0.5,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            test_fill = build_two_tier_predictions(
                test_selected,
                test_rows,
                support_maps,
                fill_scale=0.5,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            train_sources = build_sources_for_fold(
                allowed=fold_allowed,
                examples=train_examples,
                fill_predictions=train_fill,
                prefix_predictions=train_prefix,
            )
            test_sources = build_sources_for_fold(
                allowed=fold_allowed,
                examples=test_examples,
                fill_predictions=test_fill,
                prefix_predictions=test_prefix,
            )
            risk = prune_risk(
                train_atom_risk(
                    conn,
                    examples=train_examples,
                    prefix_predictions=train_prefix,
                    sources=train_sources,
                    tail_scale=args.tail_scale,
                ),
                min_harm_count=args.min_harm_count,
            )
            fold_predictions: dict[str, dict[str, list[tuple[int, float, float]]]] = {
                'rank_prefix': test_prefix,
                'm1338_candidate_tail_s0p5': {},
            }
            for threshold_value in risk_thresholds:
                threshold_name = f'{threshold_value:g}'.replace('.', 'p')
                for mode in ('drop', 'downweight', 'soft'):
                    fold_predictions[
                        f'm1338_{mode}_risk{threshold_name}'
                    ] = {}
            for example in test_examples:
                key = f'{example["dataset"]}:{example["query_id"]}'
                prefix = test_prefix.get(key, [])
                fold_predictions['m1338_candidate_tail_s0p5'][key] = (
                    blend_predictions(
                        prefix=prefix,
                        source_name='candidate_tail',
                        sources=test_sources[key],
                        tail_scale=args.tail_scale,
                    )
                )
                for threshold_value in risk_thresholds:
                    threshold_name = f'{threshold_value:g}'.replace('.', 'p')
                    for mode in ('drop', 'downweight', 'soft'):
                        variant = f'm1338_{mode}_risk{threshold_name}'
                        fold_predictions[variant][key] = apply_penalty(
                            mode=mode,
                            prefix=prefix,
                            risk=risk,
                            risk_threshold=threshold_value,
                            sources=test_sources[key],
                            tail_scale=args.tail_scale,
                        )
            fold = {
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
                'risk_atom_count': len(risk),
                'threshold': threshold,
                'top_risk_atoms': [
                    {
                        'atom_id': atom_id,
                        **row,
                    }
                    for atom_id, row in sorted(
                        risk.items(),
                        key=lambda item: (
                            -item[1]['harm_precision'],
                            -item[1]['harm_count'],
                            item[0],
                        ),
                    )[:20]
                ],
                'train_summary': train_summary,
            }
            for variant, predictions in fold_predictions.items():
                rows = evaluate_variant_rows(
                    conn,
                    examples=test_examples,
                    predictions_by_key=predictions,
                    variant=variant,
                )
                variant_rows[variant].extend(rows)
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
    best_variant = max(variants, key=lambda name: variants[name]['score'])
    output_json = args.output_json or (
        args.output_root / 'm1338_atom_risk_tail_penalty.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1338_atom_risk_tail_penalty.md'
    )
    payload = {
        'baseline': baseline,
        'best_variant': best_variant,
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'min_harm_count': args.min_harm_count,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'risk_thresholds': risk_thresholds,
        'schema': 'm1338_atom_risk_tail_penalty_v1',
        'tail_scale': args.tail_scale,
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
        'best_variant': payload['best_variant'],
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
