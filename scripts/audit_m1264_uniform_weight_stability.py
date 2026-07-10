#!/usr/bin/env python3
"""M1264 stability audit for fixed-atom uniform weighting.

M1263 found that uniform L1 weighting improves the fixed source_abs top8 atom
set over raw signed-sum impacts.  M1264 checks per-dataset and query-level
stability before any broader/native promotion.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m676_generated_posting_delta_feasibility import metric_delta
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1263_fixed_atom_weight_calibration import predictions_by_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1264_uniform_weight_stability_v1')
RAW = 'm1264_raw_s1'
UNIFORM = 'm1264_uniform_l1_s1'
VARIANTS = (RAW, UNIFORM)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit stability of uniform L1 fixed-atom weighting.',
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


def summarize_query_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': (
            sum(float(row['selected_count']) for row in rows) / len(rows)
        ),
        'query_count': len(rows),
    }


def variant_rows(
    records: list[dict[str, Any]],
    variant: str,
) -> list[dict[str, Any]]:
    return [
        {
            'dataset': record['dataset'],
            'metrics': record['variants'][variant]['metrics'],
            'query_id': record['query_id'],
            'selected_count': record['variants'][variant]['selected_count'],
        }
        for record in records
    ]


def baseline_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'dataset': record['dataset'],
            'metrics': record['baseline_metrics'],
            'query_id': record['query_id'],
            'selected_count': 0,
        }
        for record in records
    ]


def query_negative_counts(
    records: list[dict[str, Any]],
    *,
    left: str,
    right: str | None,
) -> dict[str, int]:
    counts = {}
    for key in METRIC_KEYS:
        total = 0
        for record in records:
            left_metrics = record['variants'][left]['metrics']
            if right is None:
                right_metrics = record['baseline_metrics']
            else:
                right_metrics = record['variants'][right]['metrics']
            total += int(float(left_metrics[key]) - float(right_metrics[key]) < 0.0)
        counts[key] = total
    return counts


def score_comparison(
    records: list[dict[str, Any]],
    *,
    left: str,
    right: str,
) -> dict[str, Any]:
    values = []
    for record in records:
        delta = metric_delta(
            record['variants'][right]['metrics'],
            record['variants'][left]['metrics'],
        )
        values.append(score_delta(delta))
    return {
        'loss_count': sum(1 for value in values if value < 0.0),
        'mean_score_delta': sum(values) / len(values),
        'tie_count': sum(1 for value in values if value == 0.0),
        'win_count': sum(1 for value in values if value > 0.0),
    }


def dataset_summary(
    dataset: str,
    rows: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
) -> dict[str, Any]:
    base_summary = summarize_query_rows(baseline)
    summary = summarize_query_rows(rows)
    delta = metric_delta(base_summary, summary)
    return {
        'baseline': base_summary,
        'dataset': dataset,
        'delta_vs_baseline': delta,
        'negative_metric_count': sum(1 for value in delta.values() if value < 0.0),
        'score': score_delta(delta),
        'summary': summary,
    }


def pairwise_dataset_summary(
    dataset: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    uniform = summarize_query_rows(variant_rows(records, UNIFORM))
    raw = summarize_query_rows(variant_rows(records, RAW))
    delta = metric_delta(raw, uniform)
    return {
        'dataset': dataset,
        'delta': delta,
        'negative_metric_count': sum(1 for value in delta.values() if value < 0.0),
        'score': score_delta(delta),
    }


def worst_rows(
    records: list[dict[str, Any]],
    *,
    limit: int = 30,
) -> list[dict[str, Any]]:
    scored = []
    for record in records:
        delta = metric_delta(
            record['variants'][RAW]['metrics'],
            record['variants'][UNIFORM]['metrics'],
        )
        scored.append((score_delta(delta), record, delta))
    output = []
    for score, record, delta in sorted(scored, key=lambda item: item[0])[:limit]:
        if score >= 0.0:
            continue
        output.append({
            'dataset': record['dataset'],
            'delta': delta,
            'query_id': record['query_id'],
            'score_delta': score,
        })
    return output


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    sources = payload['surface']['sources']
    lines = [
        '# M1264 Uniform Weight Stability',
        '',
        'M1264 audits fixed-atom `uniform_l1` against raw signed-sum impacts.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for variant in VARIANTS:
        row = sources[variant]
        lines.append(
            f'| `{variant}` | {row["summary"]["mean_selected_count"]:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Uniform vs Raw By Dataset',
        '',
        '| Dataset | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['uniform_vs_raw_by_dataset']:
        lines.append(
            f'| `{row["dataset"]}` | {row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta"])} | {row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Query Score Counts',
        '',
        '| Left | Right | Wins | Losses | Ties | MeanScoreDelta |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    row = payload['uniform_vs_raw_query_score']
    lines.append(
        f'| `{UNIFORM}` | `{RAW}` | {row["win_count"]} | '
        f'{row["loss_count"]} | {row["tie_count"]} | '
        f'{row["mean_score_delta"]:.6f} |'
    )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    sources = payload['surface']['sources']
    uniform = sources[UNIFORM]
    raw = sources[RAW]
    if uniform['negative_metric_count'] != 0:
        return 'Uniform weighting is not macro-safe.  Do not promote it.'
    if uniform['score'] <= raw['score']:
        return (
            'Uniform weighting does not improve macro score over raw.  Keep raw '
            'as the fixed-atom baseline.'
        )
    pair = payload['uniform_vs_raw_query_score']
    if pair['mean_score_delta'] <= 0.0:
        return (
            'Uniform weighting improves macro but loses average query-level '
            'score.  Use it as a calibration signal, not a direct policy.'
        )
    bad_rows = [
        row for row in payload['uniform_vs_raw_by_dataset']
        if row['negative_metric_count'] > 2
    ]
    if bad_rows:
        return (
            'Uniform weighting improves macro and query average but has row '
            'concentration.  Inspect bad datasets before broader validation.'
        )
    return (
        'Uniform weighting is a stable fixed-atom calibration candidate.  It is '
        'eligible for composition tests with reserve1/M1258 before broader '
        'validation.'
    )


def build_records(args: argparse.Namespace) -> dict[str, Any]:
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    records = []
    folds = []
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
            raw_result = evaluate_predictions(
                conn,
                examples=test_examples,
                predictions=predictions_by_query(
                    test_examples,
                    allowed,
                    variant='raw',
                ),
                scale=1.0,
            )
            uniform_result = evaluate_predictions(
                conn,
                examples=test_examples,
                predictions=predictions_by_query(
                    test_examples,
                    allowed,
                    variant='uniform_l1',
                ),
                scale=1.0,
            )
            raw_by_id = {row['query_id']: row for row in raw_result['rows']}
            uniform_by_id = {
                row['query_id']: row for row in uniform_result['rows']
            }
            examples_by_id = {
                f'{example["dataset"]}:{example["query_id"]}': example
                for example in test_examples
            }
            for query_id, example in examples_by_id.items():
                records.append({
                    'baseline_metrics': example['baseline_metrics'],
                    'dataset': example['dataset'],
                    'query_id': query_id,
                    'variants': {
                        RAW: {
                            'metrics': raw_by_id[query_id]['metrics'],
                            'selected_count': raw_by_id[query_id]['selected_count'],
                        },
                        UNIFORM: {
                            'metrics': uniform_by_id[query_id]['metrics'],
                            'selected_count': (
                                uniform_by_id[query_id]['selected_count']
                            ),
                        },
                    },
                })
            folds.append({
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            })
    return {
        'baseline': baseline,
        'datasets': datasets,
        'folds': folds,
        'records': records,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    built = build_records(args)
    records = built['records']
    baseline = built['baseline']
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for variant in VARIANTS:
        sources[variant] = source_row(
            baseline=baseline,
            name=variant,
            summary=summarize_query_rows(variant_rows(records, variant)),
        )
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record['dataset']].append(record)
    dataset_summaries = {
        variant: [
            dataset_summary(
                dataset,
                variant_rows(group, variant),
                baseline_rows(group),
            )
            for dataset, group in sorted(grouped.items())
        ]
        for variant in VARIANTS
    }
    output_json = args.output_json or (
        args.output_root / 'm1264_uniform_weight_stability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1264_uniform_weight_stability.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': built['datasets'],
        'dataset_summaries': dataset_summaries,
        'elapsed_seconds': time.monotonic() - started,
        'folds': built['folds'],
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_count': len(records),
        'query_negative_counts': {
            f'{UNIFORM}_vs_baseline': query_negative_counts(
                records,
                left=UNIFORM,
                right=None,
            ),
            f'{UNIFORM}_vs_raw': query_negative_counts(
                records,
                left=UNIFORM,
                right=RAW,
            ),
            f'{RAW}_vs_baseline': query_negative_counts(
                records,
                left=RAW,
                right=None,
            ),
        },
        'schema': 'm1264_uniform_weight_stability_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
        'uniform_vs_raw_by_dataset': [
            pairwise_dataset_summary(dataset, group)
            for dataset, group in sorted(grouped.items())
        ],
        'uniform_vs_raw_query_score': score_comparison(
            records,
            left=UNIFORM,
            right=RAW,
        ),
        'worst_rows_uniform_vs_raw': worst_rows(records),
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
        'uniform_vs_raw_query_score': payload['uniform_vs_raw_query_score'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
