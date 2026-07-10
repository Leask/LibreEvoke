#!/usr/bin/env python3
"""M1266 raw-uniform impact interpolation frontier.

M1264 found that uniform L1 weighting improves macro but loses average
query-level score against raw.  M1265 rejected a deployable uniform/raw gate
from current source geometry features.  M1266 tests a different question:
whether a single global convex impact calibration has a stable frontier.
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
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1263_fixed_atom_weight_calibration import transform_values
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1266_raw_uniform_interpolation_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay raw-uniform global impact interpolation variants.',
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
    parser.add_argument('--mixes', default='0,0.1,0.25,0.5,0.75,1.0')
    return parser.parse_args()


def parse_mixes(raw: str) -> list[float]:
    mixes = []
    for value in parse_csv(raw):
        mix = float(value)
        if mix < 0.0 or mix > 1.0:
            raise ValueError(f'mix must be in [0, 1]: {mix}')
        mixes.append(mix)
    return sorted(set(mixes))


def variant_name(mix: float) -> str:
    token = f'{mix:.3f}'.rstrip('0').rstrip('.').replace('.', 'p')
    if not token:
        token = '0'
    return f'm1266_mix{token}'


def blend_predictions(
    selected: list[tuple[int, float, float]],
    *,
    mix: float,
) -> list[tuple[int, float, float]]:
    raw_values = transform_values(selected, variant='raw')
    uniform_values = transform_values(selected, variant='uniform_l1')
    values = [
        (1.0 - mix) * raw + mix * uniform
        for raw, uniform in zip(raw_values, uniform_values, strict=True)
    ]
    return [
        (atom_id, score, value)
        for (atom_id, score, _delta), value in zip(
            selected,
            values,
            strict=True,
        )
    ]


def predictions_by_query(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    mix: float,
) -> dict[str, list[tuple[int, float, float]]]:
    output = {}
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        selected = all_ranked_predictions(example, allowed)[:8]
        output[key] = blend_predictions(selected, mix=mix)
    return output


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': (
            sum(float(row['selected_count']) for row in rows) / len(rows)
        ),
        'query_count': len(rows),
    }


def summarize_query_delta(
    records: list[dict[str, Any]],
    *,
    variant: str,
    reference: str,
) -> dict[str, Any]:
    scores = []
    metric_sums = {key: 0.0 for key in METRIC_KEYS}
    for record in records:
        delta = metric_delta(
            record['variants'][reference]['metrics'],
            record['variants'][variant]['metrics'],
        )
        for key, value in delta.items():
            metric_sums[key] += float(value)
        scores.append(score_delta(delta))
    metric_mean = {
        key: value / len(records)
        for key, value in metric_sums.items()
    }
    return {
        'loss_count': sum(1 for value in scores if value < 0.0),
        'mean_metric_delta': metric_mean,
        'mean_score_delta': sum(scores) / len(scores),
        'negative_metric_count': sum(
            1 for value in metric_mean.values() if value < 0.0
        ),
        'tie_count': sum(1 for value in scores if value == 0.0),
        'win_count': sum(1 for value in scores if value > 0.0),
    }


def pairwise_dataset_rows(
    records: list[dict[str, Any]],
    *,
    reference: str,
    variant: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record['dataset'])].append(record)
    rows = []
    for dataset, group in sorted(grouped.items()):
        reference_rows = [
            {
                'metrics': record['variants'][reference]['metrics'],
                'selected_count': record['variants'][reference]['selected_count'],
            }
            for record in group
        ]
        variant_rows = [
            {
                'metrics': record['variants'][variant]['metrics'],
                'selected_count': record['variants'][variant]['selected_count'],
            }
            for record in group
        ]
        delta = metric_delta(
            summarize_rows(reference_rows),
            summarize_rows(variant_rows),
        )
        rows.append({
            'dataset': dataset,
            'delta': delta,
            'negative_metric_count': sum(
                1 for value in delta.values() if value < 0.0
            ),
            'score': score_delta(delta),
        })
    return rows


def build_records(
    args: argparse.Namespace,
    mixes: list[float],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    records = []
    fold_rows = []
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
            train_atoms = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] != heldout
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
            per_mix_results = {}
            for mix in mixes:
                name = variant_name(mix)
                per_mix_results[name] = evaluate_predictions(
                    conn,
                    examples=test_examples,
                    predictions=predictions_by_query(
                        test_examples,
                        allowed,
                        mix=mix,
                    ),
                    scale=1.0,
                )
            rows_by_variant = {
                name: {row['query_id']: row for row in result['rows']}
                for name, result in per_mix_results.items()
            }
            for example in test_examples:
                key = f'{example["dataset"]}:{example["query_id"]}'
                records.append({
                    'baseline_metrics': example['baseline_metrics'],
                    'dataset': example['dataset'],
                    'query_id': key,
                    'variants': {
                        name: {
                            'metrics': rows_by_variant[name][key]['metrics'],
                            'selected_count': (
                                rows_by_variant[name][key]['selected_count']
                            ),
                        }
                        for name in rows_by_variant
                    },
                })
            fold_rows.append({
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            })
    return baseline, records, {'datasets': datasets, 'folds': fold_rows}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1266 Raw-Uniform Impact Interpolation',
        '',
        'M1266 tests global convex interpolation between raw signed-sum',
        'impacts and uniform L1 impacts.  It does not use a query-time gate.',
        '',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Macro Frontier',
        '',
        '| Variant | Mix | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score | MeanScoreVsRaw | WinsVsRaw | LossesVsRaw |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['frontier']:
        pair = payload['pairwise_vs_raw'][row['variant']]
        lines.append(
            f'| `{row["variant"]}` | {row["mix"]:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} | '
            f'{pair["mean_score_delta"]:.6f} | '
            f'{pair["win_count"]} | {pair["loss_count"]} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    raw = payload['raw_variant']
    raw_score = payload['surface']['sources'][raw]['score']
    passing = []
    for row in payload['frontier']:
        variant = row['variant']
        pair = payload['pairwise_vs_raw'][variant]
        if variant == raw:
            continue
        if row['negative_metric_count'] != 0:
            continue
        if row['score'] <= raw_score:
            continue
        if pair['mean_score_delta'] < 0.0:
            continue
        passing.append((row['score'], row, pair))
    if passing:
        _score, row, _pair = max(passing, key=lambda item: item[0])
        return (
            f'{row["variant"]} passes the global interpolation gate.  Run a '
            'row-level stability audit before any broader validation.'
        )
    macro_better = [
        row for row in payload['frontier']
        if row['variant'] != raw
        and row['negative_metric_count'] == 0
        and row['score'] > raw_score
    ]
    if macro_better:
        return (
            'Some mixes improve macro over raw, but none pass query-level '
            'mean-score stability.  Use the frontier as an objective anchor, '
            'not a direct policy.'
        )
    return (
        'Global interpolation does not improve over raw.  Stop this manual '
        'impact-frontier branch and move the signal into learned objectives.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    mixes = parse_mixes(args.mixes)
    raw_variant = variant_name(0.0)
    baseline, records, meta = build_records(args, mixes)
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for mix in mixes:
        name = variant_name(mix)
        variant_rows = [
            {
                'metrics': record['variants'][name]['metrics'],
                'selected_count': record['variants'][name]['selected_count'],
            }
            for record in records
        ]
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summarize_rows(variant_rows),
        )
    frontier = []
    pairwise = {}
    per_dataset = {}
    for mix in mixes:
        name = variant_name(mix)
        source = sources[name]
        frontier.append({
            'delta_vs_baseline': source['delta_vs_baseline'],
            'mix': mix,
            'negative_metric_count': source['negative_metric_count'],
            'score': source['score'],
            'variant': name,
        })
        pairwise[name] = summarize_query_delta(
            records,
            variant=name,
            reference=raw_variant,
        )
        per_dataset[name] = pairwise_dataset_rows(
            records,
            reference=raw_variant,
            variant=name,
        )
    output_json = args.output_json or (
        args.output_root / 'm1266_raw_uniform_interpolation.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1266_raw_uniform_interpolation.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': meta['datasets'],
        'elapsed_seconds': time.monotonic() - started,
        'folds': meta['folds'],
        'frontier': frontier,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'pairwise_vs_raw': pairwise,
        'per_dataset_vs_raw': per_dataset,
        'query_count': len(records),
        'raw_variant': raw_variant,
        'schema': 'm1266_raw_uniform_interpolation_v1',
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
        'frontier': payload['frontier'],
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'pairwise_vs_raw': payload['pairwise_vs_raw'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
