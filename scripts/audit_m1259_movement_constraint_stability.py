#!/usr/bin/env python3
"""M1259 stability audit for movement-constrained reserve replay.

M1258 found a qrels-free movement constraint that beats both true reserve0 and
unconstrained reserve1 at the macro level.  M1259 checks whether that candidate
also improves per-dataset and query-level stability before broader validation.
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
from audit_m1257_reserve1_document_movement import metrics_from_rows
from audit_m1257_reserve1_document_movement import movement_features
from audit_m1257_reserve1_document_movement import query_rows
from audit_m676_generated_posting_delta_feasibility import metric_delta
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1255_corrected_low_reserve_native import (
    corrected_low_tail_predictions,
)
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1259_movement_constraint_stability_v1')
RESERVE0 = 'm1259_reserve0_s1'
RESERVE1 = 'm1259_reserve1_s1'
CONSTRAINED = 'm1259_no_top10_or_large100_s1'
VARIANTS = (RESERVE0, RESERVE1, CONSTRAINED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1258 movement-constrained reserve stability.',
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


def query_key(example: dict[str, Any]) -> str:
    return f'{example["dataset"]}:{example["query_id"]}'


def accept_constrained(features: dict[str, float]) -> bool:
    return (
        float(features['top10_new']) <= 0.0
        and float(features['top100_new']) <= 2.0
    )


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
    deltas = []
    for record in records:
        delta = metric_delta(
            record['variants'][right]['metrics'],
            record['variants'][left]['metrics'],
        )
        deltas.append(score_delta(delta))
    return {
        'loss_count': sum(1 for value in deltas if value < 0.0),
        'mean_score_delta': sum(deltas) / len(deltas),
        'tie_count': sum(1 for value in deltas if value == 0.0),
        'win_count': sum(1 for value in deltas if value > 0.0),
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
    *,
    left: str,
    right: str,
) -> dict[str, Any]:
    left_rows = variant_rows(records, left)
    right_rows = variant_rows(records, right)
    left_summary = summarize_query_rows(left_rows)
    right_summary = summarize_query_rows(right_rows)
    delta = metric_delta(right_summary, left_summary)
    return {
        'dataset': dataset,
        'delta': delta,
        'left': left,
        'negative_metric_count': sum(1 for value in delta.values() if value < 0.0),
        'right': right,
        'score': score_delta(delta),
    }


def worst_pairwise_rows(
    records: list[dict[str, Any]],
    *,
    left: str,
    right: str,
    limit: int = 30,
) -> list[dict[str, Any]]:
    scored = []
    for record in records:
        delta = metric_delta(
            record['variants'][right]['metrics'],
            record['variants'][left]['metrics'],
        )
        scored.append((score_delta(delta), record, delta))
    output = []
    for score, record, delta in sorted(scored, key=lambda item: item[0])[:limit]:
        if score >= 0.0:
            continue
        output.append({
            'accepted': record['accepted'],
            'dataset': record['dataset'],
            'delta': delta,
            'features': record['features'],
            'query_id': record['query_id'],
            'score_delta': score,
        })
    return output


def acceptance_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record['dataset']].append(record)
    rows = []
    for dataset, items in sorted(grouped.items()):
        accepted = [record for record in items if record['accepted']]
        rows.append({
            'accepted_count': len(accepted),
            'accepted_rate': len(accepted) / len(items),
            'dataset': dataset,
            'query_count': len(items),
        })
    rows.append({
        'accepted_count': sum(1 for record in records if record['accepted']),
        'accepted_rate': (
            sum(1 for record in records if record['accepted']) / len(records)
        ),
        'dataset': 'macro',
        'query_count': len(records),
    })
    return rows


def render_variant_table(lines: list[str], payload: dict[str, Any]) -> None:
    lines.extend([
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    sources = payload['surface']['sources']
    for variant in VARIANTS:
        row = sources[variant]
        lines.append(
            f'| `{variant}` | '
            f'{row["summary"]["mean_selected_count"]:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )


def render_pairwise_table(lines: list[str], payload: dict[str, Any]) -> None:
    lines.extend([
        '',
        '## Pairwise Query Score Counts',
        '',
        '| Left | Right | Wins | Losses | Ties | MeanScoreDelta |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for item in payload['pairwise_query_score']:
        lines.append(
            f'| `{item["left"]}` | `{item["right"]}` | '
            f'{item["win_count"]} | {item["loss_count"]} | '
            f'{item["tie_count"]} | {item["mean_score_delta"]:.6f} |'
        )


def render_dataset_table(lines: list[str], payload: dict[str, Any]) -> None:
    rows = payload['pairwise_dataset_summaries']['constrained_vs_reserve1']
    lines.extend([
        '',
        '## Constrained vs Reserve1 By Dataset',
        '',
        '| Dataset | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in rows:
        lines.append(
            f'| `{row["dataset"]}` | {row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta"])} | {row["score"]:.6f} |'
        )


def interpret(payload: dict[str, Any]) -> str:
    constrained = payload['surface']['sources'][CONSTRAINED]
    reserve0 = payload['surface']['sources'][RESERVE0]
    reserve1 = payload['surface']['sources'][RESERVE1]
    constrained_score = float(constrained['score'])
    if constrained['negative_metric_count'] != 0:
        return (
            'The constrained policy is not macro-safe.  Stop broader validation '
            'and move the signal into objective/source construction.'
        )
    if constrained_score <= float(reserve0['score']):
        return (
            'The constrained policy does not beat reserve0.  Keep reserve0 as '
            'the safer native signal and do not promote the movement policy.'
        )
    if constrained_score <= float(reserve1['score']):
        return (
            'The constrained policy beats reserve0 but not reserve1.  Treat it '
            'as a safety diagnostic, not a new candidate.'
        )
    pair = {
        (row['left'], row['right']): row
        for row in payload['pairwise_query_score']
    }
    c_vs_r1 = pair[(CONSTRAINED, RESERVE1)]
    if c_vs_r1['mean_score_delta'] <= 0.0:
        return (
            'The constrained policy improves macro score but loses on average '
            'query-level score versus reserve1.  Run no broader validation yet; '
            'use M1259 to design the next source objective.'
        )
    return (
        'The movement-constrained policy improves the macro frontier and average '
        'query-level score against reserve1.  It is eligible for broader/native '
        'validation, subject to inspecting the listed worst rows.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1259 Movement Constraint Stability Audit',
        '',
        'M1259 compares true reserve0, unconstrained reserve1, and the best',
        'M1258 movement-constrained policy before any broader validation.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
    ]
    render_variant_table(lines, payload)
    render_pairwise_table(lines, payload)
    render_dataset_table(lines, payload)
    lines.extend([
        '',
        '## Acceptance Rates',
        '',
        '| Dataset | Accepted | Queries | AcceptedRate |',
        '| --- | ---: | ---: | ---: |',
    ])
    for row in payload['acceptance_summary']:
        lines.append(
            f'| `{row["dataset"]}` | {row["accepted_count"]} | '
            f'{row["query_count"]} | {row["accepted_rate"]:.4f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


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
            folds.append({
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            })
            for example in test_examples:
                base = all_ranked_predictions(example, allowed)[:8]
                tail = corrected_low_tail_predictions(
                    example,
                    allowed,
                    exclude={atom_id for atom_id, _score, _delta in base},
                    top_n=1,
                )
                rows0 = query_rows(conn, example=example, predictions=base)
                rows1 = query_rows(conn, example=example, predictions=[*base, *tail])
                metrics0 = metrics_from_rows(rows0, example['context']['qrels'])
                metrics1 = metrics_from_rows(rows1, example['context']['qrels'])
                features = movement_features(rows0, rows1)
                accepted = accept_constrained(features)
                records.append({
                    'accepted': accepted,
                    'baseline_metrics': example['baseline_metrics'],
                    'dataset': example['dataset'],
                    'features': features,
                    'query_id': query_key(example),
                    'variants': {
                        RESERVE0: {
                            'metrics': metrics0,
                            'selected_count': len(base),
                        },
                        RESERVE1: {
                            'metrics': metrics1,
                            'selected_count': len(base) + len(tail),
                        },
                        CONSTRAINED: {
                            'metrics': metrics1 if accepted else metrics0,
                            'selected_count': (
                                len(base) + len(tail) if accepted else len(base)
                            ),
                        },
                    },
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
    pairwise_dataset_summaries = {
        'constrained_vs_reserve0': [
            pairwise_dataset_summary(
                dataset,
                group,
                left=CONSTRAINED,
                right=RESERVE0,
            )
            for dataset, group in sorted(grouped.items())
        ],
        'constrained_vs_reserve1': [
            pairwise_dataset_summary(
                dataset,
                group,
                left=CONSTRAINED,
                right=RESERVE1,
            )
            for dataset, group in sorted(grouped.items())
        ],
        'reserve1_vs_reserve0': [
            pairwise_dataset_summary(
                dataset,
                group,
                left=RESERVE1,
                right=RESERVE0,
            )
            for dataset, group in sorted(grouped.items())
        ],
    }
    output_json = args.output_json or (
        args.output_root / 'm1259_movement_constraint_stability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1259_movement_constraint_stability.md'
    )
    payload = {
        'acceptance_summary': acceptance_summary(records),
        'created_at_unix': time.time(),
        'datasets': built['datasets'],
        'dataset_summaries': dataset_summaries,
        'elapsed_seconds': time.monotonic() - started,
        'folds': built['folds'],
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'pairwise_dataset_summaries': pairwise_dataset_summaries,
        'pairwise_query_score': [
            {
                'left': CONSTRAINED,
                'right': RESERVE0,
                **score_comparison(records, left=CONSTRAINED, right=RESERVE0),
            },
            {
                'left': CONSTRAINED,
                'right': RESERVE1,
                **score_comparison(records, left=CONSTRAINED, right=RESERVE1),
            },
            {
                'left': RESERVE1,
                'right': RESERVE0,
                **score_comparison(records, left=RESERVE1, right=RESERVE0),
            },
        ],
        'query_count': len(records),
        'query_negative_counts': {
            f'{CONSTRAINED}_vs_baseline': query_negative_counts(
                records,
                left=CONSTRAINED,
                right=None,
            ),
            f'{CONSTRAINED}_vs_reserve0': query_negative_counts(
                records,
                left=CONSTRAINED,
                right=RESERVE0,
            ),
            f'{CONSTRAINED}_vs_reserve1': query_negative_counts(
                records,
                left=CONSTRAINED,
                right=RESERVE1,
            ),
            f'{RESERVE1}_vs_reserve0': query_negative_counts(
                records,
                left=RESERVE1,
                right=RESERVE0,
            ),
        },
        'schema': 'm1259_movement_constraint_stability_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
        'worst_rows': {
            'constrained_vs_reserve0': worst_pairwise_rows(
                records,
                left=CONSTRAINED,
                right=RESERVE0,
            ),
            'constrained_vs_reserve1': worst_pairwise_rows(
                records,
                left=CONSTRAINED,
                right=RESERVE1,
            ),
            'reserve1_vs_reserve0': worst_pairwise_rows(
                records,
                left=RESERVE1,
                right=RESERVE0,
            ),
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'pairwise_query_score': payload['pairwise_query_score'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
