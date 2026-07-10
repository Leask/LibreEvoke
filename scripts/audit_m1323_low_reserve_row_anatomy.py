#!/usr/bin/env python3
"""M1323 row anatomy for the corrected low-reserve source.

M1255 found that all-actions top8 plus exactly one low-action reserve atom is
the best current macro-positive source-construction candidate on shared15.
M1323 checks whether that source is row-safe enough to become a training
target or next baseline candidate.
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
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1318_two_stage_row_anatomy import dataset_summary
from audit_m1318_two_stage_row_anatomy import metric_delta
from audit_m1318_two_stage_row_anatomy import query_harm_summary
from replay_m1250_low_action_reserve_native import evaluate_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1255_corrected_low_reserve_native import predictions_by_query
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1323_low_reserve_row_anatomy_risk7_v1')
DEFAULT_DATASETS = (
    'cqadupstack,fiqa,webis-touche2020,nfcorpus,'
    'dbpedia-entity,scidocs,trec-covid'
)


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
        description='Audit row behavior for M1255 low-reserve source.',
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
    parser.add_argument('--reserves', default='0,1,2,4,8')
    parser.add_argument('--scales', default='0.5,1.0')
    return parser.parse_args()


def attach_deltas(
    *,
    examples: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    variant: str,
) -> list[dict[str, Any]]:
    baseline_by_key = {
        f'{example["dataset"]}:{example["query_id"]}': example['baseline_metrics']
        for example in examples
    }
    out = []
    for row in rows:
        baseline = baseline_by_key[row['query_id']]
        out.append({
            **row,
            'baseline_metrics': baseline,
            'delta_vs_baseline': metric_delta(row['metrics'], baseline),
            'variant': variant,
        })
    return out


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
        '# M1323 Low-Reserve Row Anatomy',
        '',
        'M1323 audits whether the M1255 corrected low-reserve source is',
        'row-safe enough to become a source/objective target.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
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
            f'{best["variant"]} is clean at macro and dataset level. This is '
            'a stronger source/objective target than the M1321 two-stage line.'
        )
    if best['negative_metric_count'] == 0:
        return (
            f'{best["variant"]} is macro-safe but has {dataset_neg} negative '
            'dataset metrics. Keep it as a target/source signal, but audit '
            'the damaged rows before promotion.'
        )
    return (
        f'{best["variant"]} is not macro-safe on this surface. Do not promote '
        'low-reserve source without a cleaner construction.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    reserves = parse_int_csv(args.reserves)
    scales = parse_float_csv(args.scales)
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    folds = []
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            collect_cub_examples(conn, args=args, dataset=dataset)
            for dataset in datasets
        ]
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
            test_examples = [
                example
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for example in dataset_row['examples']
            ]
            train_atoms = [
                atom_row
                for dataset_row in train_dataset_rows
                for atom_row in dataset_row['atom_rows']
            ]
            contrast = atom_contrast(train_atoms)
            allowed = allowed_atoms(contrast)
            fold = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            }
            for reserve in reserves:
                predictions = predictions_by_query(
                    test_examples,
                    allowed,
                    low_reserve=reserve,
                )
                for scale in scales:
                    name = f'm1323_reserve{reserve}_s{scale:g}'
                    result = evaluate_predictions(
                        conn,
                        examples=test_examples,
                        predictions=predictions,
                        scale=scale,
                    )
                    rows = attach_deltas(
                        examples=test_examples,
                        rows=result['rows'],
                        variant=name,
                    )
                    variant_rows.setdefault(name, []).extend(rows)
                    fold[name] = result['summary']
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
        args.output_root / 'm1323_low_reserve_row_anatomy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1323_low_reserve_row_anatomy.md'
    )
    payload = {
        'baseline': baseline,
        'best_variant': best_variant,
        'config': {
            'datasets': datasets,
            'reserves': reserves,
            'scales': scales,
        },
        'created_at_unix': time.time(),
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
        'schema': 'm1323_low_reserve_row_anatomy_v1',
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
