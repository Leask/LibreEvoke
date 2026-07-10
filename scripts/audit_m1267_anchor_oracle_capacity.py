#!/usr/bin/env python3
"""M1267 raw-uniform anchor oracle-capacity audit.

M1266 showed that manual global interpolation fails hard-row query stability.
M1267 asks whether the raw/uniform anchor family has enough qrels-oracle
capacity to justify a deeper rank-sensitive training objective.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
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
from audit_m676_generated_posting_delta_feasibility import metric_delta
from replay_m1266_raw_uniform_interpolation import build_records
from replay_m1266_raw_uniform_interpolation import parse_mixes
from replay_m1266_raw_uniform_interpolation import summarize_rows
from replay_m1266_raw_uniform_interpolation import variant_name
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1267_anchor_oracle_capacity_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit raw-uniform anchor oracle capacity.',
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
    parser.add_argument('--mixes', default='0,0.25,0.5,0.75,1.0')
    return parser.parse_args()


def metric_add(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    return {key: float(left[key]) + float(right[key]) for key in METRIC_KEYS}


def metric_divide(row: dict[str, float], denominator: float) -> dict[str, float]:
    return {key: float(value) / denominator for key, value in row.items()}


def row_score(
    baseline_metrics: dict[str, float],
    metrics: dict[str, float],
) -> float:
    return score_delta(metric_delta(baseline_metrics, metrics))


def delta_has_no_negative(
    reference: dict[str, float],
    metrics: dict[str, float],
) -> bool:
    delta = metric_delta(reference, metrics)
    return all(float(value) >= 0.0 for value in delta.values())


def choose_any_mix(
    record: dict[str, Any],
    variants: list[str],
) -> str:
    baseline = record['baseline_metrics']
    return max(
        variants,
        key=lambda variant: row_score(
            baseline,
            record['variants'][variant]['metrics'],
        ),
    )


def choose_if_better_than_raw(
    record: dict[str, Any],
    variants: list[str],
    raw_variant: str,
) -> str:
    raw_metrics = record['variants'][raw_variant]['metrics']
    raw_score = row_score(record['baseline_metrics'], raw_metrics)
    best = raw_variant
    best_score = raw_score
    for variant in variants:
        if variant == raw_variant:
            continue
        score = row_score(record['baseline_metrics'], record['variants'][
            variant
        ]['metrics'])
        if score > best_score:
            best = variant
            best_score = score
    return best


def choose_safe_if_better_than_raw(
    record: dict[str, Any],
    variants: list[str],
    raw_variant: str,
) -> str:
    raw_metrics = record['variants'][raw_variant]['metrics']
    raw_score = row_score(record['baseline_metrics'], raw_metrics)
    best = raw_variant
    best_score = raw_score
    for variant in variants:
        if variant == raw_variant:
            continue
        metrics = record['variants'][variant]['metrics']
        if not delta_has_no_negative(raw_metrics, metrics):
            continue
        score = row_score(record['baseline_metrics'], metrics)
        if score > best_score:
            best = variant
            best_score = score
    return best


def summarize_policy(
    baseline: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    name: str,
    choices: dict[str, str],
    raw_variant: str,
) -> dict[str, Any]:
    rows = []
    metric_vs_raw = {key: 0.0 for key in METRIC_KEYS}
    score_vs_raw = []
    choice_counts = Counter(choices.values())
    for record in records:
        variant = choices[record['query_id']]
        metrics = record['variants'][variant]['metrics']
        raw_metrics = record['variants'][raw_variant]['metrics']
        rows.append({
            'metrics': metrics,
            'selected_count': record['variants'][variant]['selected_count'],
        })
        delta = metric_delta(raw_metrics, metrics)
        metric_vs_raw = metric_add(metric_vs_raw, delta)
        score_vs_raw.append(score_delta(delta))
    metric_vs_raw = metric_divide(metric_vs_raw, len(records))
    summary = summarize_rows(rows)
    surface = source_row(
        baseline=baseline,
        name=name,
        summary=summary,
    )
    return {
        'choice_counts': dict(choice_counts),
        'delta_vs_raw': metric_vs_raw,
        'loss_count_vs_raw': sum(1 for value in score_vs_raw if value < 0.0),
        'mean_score_vs_raw': sum(score_vs_raw) / len(score_vs_raw),
        'negative_metric_count_vs_raw': sum(
            1 for value in metric_vs_raw.values() if value < 0.0
        ),
        'surface': surface,
        'tie_count_vs_raw': sum(1 for value in score_vs_raw if value == 0.0),
        'win_count_vs_raw': sum(1 for value in score_vs_raw if value > 0.0),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1267 Raw-Uniform Anchor Oracle Capacity',
        '',
        'M1267 asks whether the raw/uniform interpolation anchor family has',
        'enough qrels-oracle capacity to justify a deeper training objective.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Oracle Policies',
        '',
        '| Policy | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score | MeanScoreVsRaw | WinsVsRaw | LossesVsRaw |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['policies'].items():
        surface = row['surface']
        lines.append(
            f'| `{name}` | {surface["negative_metric_count"]} | '
            f'{fmt_delta(surface["delta_vs_baseline"])} | '
            f'{surface["score"]:.6f} | '
            f'{row["mean_score_vs_raw"]:.6f} | '
            f'{row["win_count_vs_raw"]} | {row["loss_count_vs_raw"]} |'
        )
    lines.extend(['', '## Choice Counts', ''])
    for name, row in payload['policies'].items():
        lines.append(f'- `{name}`: `{row["choice_counts"]}`')
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    raw_score = payload['raw_score']
    safe = payload['policies']['oracle_safe_nonraw_if_better']['surface']
    any_mix = payload['policies']['oracle_any_mix']['surface']
    safe_lift = float(safe['score']) - raw_score
    any_lift = float(any_mix['score']) - raw_score
    if safe_lift <= 0.002 and any_lift <= 0.005:
        return (
            'The anchor family has weak oracle capacity.  Stop raw/uniform '
            'anchor training and return to source/objective redesign.'
        )
    if safe_lift <= 0.002 and any_lift > 0.005:
        return (
            'The anchor family has oracle capacity only when unsafe metric '
            'tradeoffs are allowed.  Do not train a deployable calibrator from '
            'this family without a stronger rank-sensitive objective.'
        )
    return (
        'The safe oracle has non-trivial lift.  A trained impact calibrator is '
        'worth a small smoke experiment, with row-level gates before full replay.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    mixes = parse_mixes(args.mixes)
    variants = [variant_name(mix) for mix in mixes]
    raw_variant = variant_name(0.0)
    baseline, records, meta = build_records(args, mixes)
    choices_any = {
        record['query_id']: choose_any_mix(record, variants)
        for record in records
    }
    choices_better = {
        record['query_id']: choose_if_better_than_raw(
            record,
            variants,
            raw_variant,
        )
        for record in records
    }
    choices_safe = {
        record['query_id']: choose_safe_if_better_than_raw(
            record,
            variants,
            raw_variant,
        )
        for record in records
    }
    raw_rows = [
        {
            'metrics': record['variants'][raw_variant]['metrics'],
            'selected_count': record['variants'][raw_variant]['selected_count'],
        }
        for record in records
    ]
    raw_surface = source_row(
        baseline=baseline,
        name=raw_variant,
        summary=summarize_rows(raw_rows),
    )
    policies = {
        'oracle_any_mix': summarize_policy(
            baseline,
            records,
            choices=choices_any,
            name='oracle_any_mix',
            raw_variant=raw_variant,
        ),
        'oracle_nonraw_if_better': summarize_policy(
            baseline,
            records,
            choices=choices_better,
            name='oracle_nonraw_if_better',
            raw_variant=raw_variant,
        ),
        'oracle_safe_nonraw_if_better': summarize_policy(
            baseline,
            records,
            choices=choices_safe,
            name='oracle_safe_nonraw_if_better',
            raw_variant=raw_variant,
        ),
    }
    output_json = args.output_json or (
        args.output_root / 'm1267_anchor_oracle_capacity.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1267_anchor_oracle_capacity.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': meta['datasets'],
        'elapsed_seconds': time.monotonic() - started,
        'folds': meta['folds'],
        'mixes': mixes,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'policies': policies,
        'query_count': len(records),
        'raw_score': raw_surface['score'],
        'raw_surface': raw_surface,
        'raw_variant': raw_variant,
        'schema': 'm1267_anchor_oracle_capacity_v1',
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
        'policies': payload['policies'],
        'raw_score': payload['raw_score'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
