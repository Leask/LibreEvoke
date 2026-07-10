#!/usr/bin/env python3
"""M1318 row anatomy for the M1317 two-stage native replay."""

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
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from replay_m1255_corrected_low_reserve_native import (
    predictions_by_query as low_reserve_predictions_by_query,
)
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1316_two_tier_value_native import build_two_tier_predictions
from replay_m1317_two_stage_native import prefix_only_predictions
from replay_m1317_two_stage_native import rows_for_predictions
from replay_m1317_two_stage_native import two_stage_order
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1318_two_stage_row_anatomy_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_int_csv(value: str) -> list[int]:
    return [
        int(part)
        for part in value.split(',')
        if part.strip()
    ]


def parse_float_csv(value: str) -> list[float]:
    return [
        float(part)
        for part in value.split(',')
        if part.strip()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit per-row behavior for M1317 two-stage replay.',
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
    parser.add_argument(
        '--preserve-head-values',
        default='0',
        help='Comma-separated candidate-head sizes to keep before reranking.',
    )
    parser.add_argument(
        '--candidate-rank-weights',
        default='0',
        help='Comma-separated weights for candidate position in rank fusion.',
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument(
        '--candidate-stage',
        choices=('clean_fill4', 'signed_sum_top8', 'low_reserve1'),
        default='clean_fill4',
    )
    return parser.parse_args()


def metric_delta(
    candidate: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in METRIC_KEYS
    }


def evaluate_variant_rows(
    conn: psycopg.Connection[Any],
    *,
    candidate_predictions: dict[str, list[tuple[int, float, float]]],
    examples: list[dict[str, Any]],
    candidate_rank_weight: float,
    preserve_top_k: int,
    ranking_predictions: dict[str, list[tuple[int, float, float]]],
    variant: str,
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        cand = candidate_predictions.get(key, [])
        rank = ranking_predictions.get(key, [])
        candidate_feature_rows = rows_for_predictions(conn, example, cand)
        ranking_feature_rows = rows_for_predictions(conn, example, rank)
        docs = two_stage_order(
            candidate_feature_rows,
            ranking_feature_rows,
            candidate_rank_weight=candidate_rank_weight,
            preserve_top_k=preserve_top_k,
        )
        metrics = metrics_for_query(
            docs,
            example['context']['qrels'],
            candidate_k=1000,
        )
        rows.append({
            'baseline_metrics': example['baseline_metrics'],
            'candidate_selected_count': len(cand),
            'dataset': example['dataset'],
            'delta_vs_baseline': metric_delta(
                metrics,
                example['baseline_metrics'],
            ),
            'metrics': metrics,
            'query_id': key,
            'selected_count': len(rank),
            'variant': variant,
        })
    return rows


def summarize_baseline_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(row['baseline_metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': 0.0,
        'query_count': len(rows),
    }


def dataset_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(row['dataset'], []).append(row)
    out = {}
    for dataset, dataset_rows in sorted(by_dataset.items()):
        baseline = summarize_baseline_rows(dataset_rows)
        summary = summarize_rows(dataset_rows)
        out[dataset] = source_row(
            baseline=baseline,
            name=dataset,
            summary=summary,
        )
    return out


def query_harm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {key: 0 for key in METRIC_KEYS}
    any_negative = 0
    for row in rows:
        delta = row['delta_vs_baseline']
        negative = False
        for key in METRIC_KEYS:
            if float(delta[key]) < 0.0:
                counts[key] += 1
                negative = True
        if negative:
            any_negative += 1
    return {
        'any_negative_query_count': any_negative,
        'metric_negative_query_counts': counts,
        'query_count': len(rows),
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


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    variants = sorted(
        payload['variants'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1318 Two-Stage Row Anatomy',
        '',
        'M1318 checks whether the M1317 macro-safe smoke is distributed across',
        'datasets and queries before any broader replay.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | RankAtoms | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in variants:
        lines.append(
            f'| `{row["variant"]}` | '
            f'{row["summary"]["mean_selected_count"]:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Dataset Deltas for Best Variant',
        '',
        '| Dataset | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    best = payload['best_variant']
    for dataset, row in payload['variants'][best]['datasets'].items():
        lines.append(
            f'| `{dataset}` | {row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} |'
        )
    lines.extend([
        '',
        '## Query Harm',
        '',
        '| Variant | AnyNegQ | RecallNegQ | MAPNegQ | NDCGNegQ | MRRNegQ | CUBNegQ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in variants:
        harm = row['query_harm']
        counts = harm['metric_negative_query_counts']
        lines.append(
            f'| `{row["variant"]}` | '
            f'{harm["any_negative_query_count"]} | '
            f'{counts["recall_at_100"]} | '
            f'{counts["map_at_100"]} | '
            f'{counts["ndcg_at_10"]} | '
            f'{counts["mrr_at_20"]} | '
            f'{counts["candidate_upper_bound"]} |'
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    best = payload['variants'][payload['best_variant']]
    dataset_neg = sum(
        row['negative_metric_count']
        for row in best['datasets'].values()
    )
    if best['negative_metric_count'] == 0 and dataset_neg == 0:
        return (
            f'{best["variant"]} is clean at macro and dataset level. '
            'Proceed to risk7 replay before full shared15.'
        )
    if best['negative_metric_count'] == 0:
        return (
            f'{best["variant"]} is macro-safe but has {dataset_neg} '
            'negative dataset metrics. Run risk7 only if the negative rows are '
            'small and structurally acceptable.'
        )
    return (
        f'{best["variant"]} is not clean enough for scale. Stop or redesign '
        'the two-stage rank query.'
    )


def candidate_stage_predictions(
    *,
    args: argparse.Namespace,
    fold_allowed: set[int],
    prefix: dict[str, list[dict[str, Any]]],
    support_maps: dict[str, dict[int, dict[str, float]]],
    test_examples: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> tuple[str, dict[str, list[tuple[int, float, float]]]]:
    if args.candidate_stage == 'clean_fill4':
        return (
            'm1314_single_pass_fill4',
            build_two_tier_predictions(
                prefix,
                test_rows,
                support_maps,
                fill_scale=1.0,
                fill_to=4,
                prefix_geometry='uniform_l1',
            ),
        )
    if args.candidate_stage == 'low_reserve1':
        return (
            'm1324_candidate_self_low_reserve1',
            low_reserve_predictions_by_query(
                test_examples,
                fold_allowed,
                low_reserve=1,
            ),
        )
    return (
        'm1321_candidate_self_signed_sum',
        predictions_for_mode(
            test_examples,
            fold_allowed,
            mean_delta={},
            mode='signed_sum',
        ),
    )


def rank_variant_names(args: argparse.Namespace) -> tuple[str, str]:
    if args.candidate_stage == 'clean_fill4':
        return ('m1317_rank_prefix_uniform_l1', 'm1317_rank_fill_fs0p5')
    if args.candidate_stage == 'low_reserve1':
        return ('m1324_rank_prefix_uniform_l1', 'm1324_rank_fill_fs0p5')
    return ('m1321_rank_prefix_uniform_l1', 'm1321_rank_fill_fs0p5')


def variant_name_for_preserve(
    *,
    base_name: str,
    candidate_rank_weight: float,
    preserve_top_k: int,
) -> str:
    if preserve_top_k == 0 and candidate_rank_weight == 0.0:
        return base_name
    if base_name.endswith('rank_prefix_uniform_l1'):
        suffix = 'rank_prefix_uniform_l1'
    elif base_name.endswith('rank_fill_fs0p5'):
        suffix = 'rank_fill_fs0p5'
    else:
        suffix = base_name
    parts = ['m1327']
    if preserve_top_k:
        parts.append(f'preserve{preserve_top_k}')
    if candidate_rank_weight:
        weight = f'{candidate_rank_weight:g}'.replace('.', 'p')
        parts.append(f'cw{weight}')
    parts.append(suffix)
    return '_'.join(parts)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    candidate_rank_weights = parse_float_csv(args.candidate_rank_weights)
    preserve_head_values = parse_int_csv(args.preserve_head_values)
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
            self_variant, candidate_predictions = candidate_stage_predictions(
                args=args,
                fold_allowed=fold_allowed,
                prefix=prefix,
                support_maps=support_maps,
                test_examples=test_examples,
                test_rows=test_rows,
            )
            prefix_variant, fill_variant = rank_variant_names(args)
            rank_predictions = {
                prefix_variant: prefix_only_predictions(
                    prefix,
                    geometry='uniform_l1',
                ),
                fill_variant: build_two_tier_predictions(
                    prefix,
                    test_rows,
                    support_maps,
                    fill_scale=0.5,
                    fill_to=4,
                    prefix_geometry='uniform_l1',
                ),
            }
            variants = {
                self_variant: (candidate_predictions, 0.0, 0),
            }
            for candidate_rank_weight in candidate_rank_weights:
                for preserve_top_k in preserve_head_values:
                    for base_name, predictions in rank_predictions.items():
                        name = variant_name_for_preserve(
                            base_name=base_name,
                            candidate_rank_weight=candidate_rank_weight,
                            preserve_top_k=preserve_top_k,
                        )
                        variants[name] = (
                            predictions,
                            candidate_rank_weight,
                            preserve_top_k,
                        )
            fold = {
                'heldout_dataset': heldout,
                'prefix_selected_count': sum(len(value) for value in prefix.values()),
                'query_count': len(test_examples),
                'threshold': threshold,
                'train_summary': train_summary,
            }
            for name, (
                predictions,
                candidate_rank_weight,
                preserve_top_k,
            ) in variants.items():
                rows = evaluate_variant_rows(
                    conn,
                    candidate_rank_weight=candidate_rank_weight,
                    candidate_predictions=candidate_predictions,
                    examples=test_examples,
                    preserve_top_k=preserve_top_k,
                    ranking_predictions=predictions,
                    variant=name,
                )
                variant_rows.setdefault(name, []).extend(rows)
                fold[name] = summarize_rows(rows)
            folds.append(fold)
    variants = {
        name: summarize_variant(
            baseline=baseline,
            rows=rows,
            variant=name,
        )
        for name, rows in variant_rows.items()
    }
    best_variant = max(
        variants,
        key=lambda name: variants[name]['score'],
    )
    output_json = args.output_json or args.output_root / 'm1318_anatomy.json'
    output_md = args.output_md or args.output_root / 'm1318_anatomy.md'
    payload = {
        'baseline': baseline,
        'best_variant': best_variant,
        'created_at_unix': time.time(),
        'candidate_stage': args.candidate_stage,
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_rows': {
            name: rows for name, rows in variant_rows.items()
        },
        'schema': 'm1318_two_stage_row_anatomy_v1',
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
