#!/usr/bin/env python3
"""Stability grid for query-delta transfer modes.

M1252 audited only signed_sum at scale 1.0.  M1293 reuses the same native path
and compares a small fixed grid of query-delta modes/scales on risky datasets
or full shared15 before any new objective training.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import psycopg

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
from audit_m1252_signed_sum_policy_stability import dataset_summary
from audit_m1252_signed_sum_policy_stability import evaluate_policy_rows
from audit_m1252_signed_sum_policy_stability import summarize_rows
from audit_m1252_signed_sum_policy_stability import worst_rows
from replay_m1225_cub_specific_atom_native import mean_cub_delta
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1293_query_delta_stability_grid_v1')
DEFAULT_RISK_DATASETS = (
    'cqadupstack,fiqa,webis-touche2020,nfcorpus,dbpedia-entity,'
    'scidocs,trec-covid'
)
EPSILON = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit stability for query-delta mode/scale grid.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_RISK_DATASETS)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--modes', default='signed_sum,mean_teacher')
    parser.add_argument('--scales', default='0.5,0.75,1.0')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def variant_name(mode: str, scale: float) -> str:
    return f'm1293_{mode}_s{scale:g}'


def query_negative_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        key: sum(1 for row in rows if float(row['delta'][key]) < 0.0)
        for key in METRIC_KEYS
    }


def interpret(payload: dict[str, Any]) -> str:
    variants = [
        row for name, row in payload['surface']['sources'].items()
        if name != 'baseline'
    ]
    if not variants:
        return 'M1293 produced no variants.'
    best = max(variants, key=lambda row: row['score'])
    dataset_rows = payload['dataset_summaries'][best['variant']]
    bad = [
        row['dataset'] for row in dataset_rows
        if row['negative_metric_count'] > 0
    ]
    if best['negative_metric_count'] == 0 and not bad:
        return (
            f'{best["variant"]} is row-clean on this surface.  Promote it to '
            'full shared15 stability before objective training.'
        )
    if best['negative_metric_count'] == 0:
        return (
            f'{best["variant"]} is macro-clean but still has row-level '
            f'negative datasets: {", ".join(bad)}.  Keep as objective signal, '
            'not default policy.'
        )
    return (
        f'No mode/scale is macro-clean on this surface.  Best is '
        f'{best["variant"]}; stop replay-policy tuning and move the signal '
        'into a constrained objective.'
    )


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
        '# M1293 Query-Delta Stability Grid',
        '',
        'M1293 compares fixed query-delta transfer modes/scales through the',
        'same native stability audit used by M1252.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            f"| `{row['variant']}` | "
            f"{row['summary']['mean_selected_count']:.3f} | "
            f"{row['negative_metric_count']} | "
            f"{fmt_delta(row['delta_vs_baseline'])} | "
            f"{row['score']:.6f} |"
        )
    lines.extend([
        '',
        '## Negative Dataset Count',
        '',
        '| Variant | NegativeDatasets | Datasets |',
        '| --- | ---: | --- |',
    ])
    for row in rows:
        ds_rows = payload['dataset_summaries'][row['variant']]
        bad = [
            item['dataset'] for item in ds_rows
            if item['negative_metric_count'] > 0
        ]
        lines.append(
            f"| `{row['variant']}` | {len(bad)} | "
            f"{', '.join(f'`{name}`' for name in bad) or '-'} |"
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    modes = parse_csv(args.modes)
    scales = parse_floats(args.scales)
    dataset_rows = []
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
        all_variant_rows: dict[str, list[dict[str, Any]]] = {
            variant_name(mode, scale): []
            for mode in modes
            for scale in scales
        }
        dataset_summaries: dict[str, list[dict[str, Any]]] = {
            name: [] for name in all_variant_rows
        }
        folds = []
        for heldout in datasets:
            train_rows = [
                row for row in dataset_rows
                if row['dataset'] != heldout
            ]
            train_atoms = [
                row
                for dataset_row in train_rows
                for row in dataset_row['atom_rows']
            ]
            train_examples = [
                row
                for dataset_row in train_rows
                for row in dataset_row['examples']
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            fold_allowed = allowed_atoms(contrast)
            mean_delta = mean_cub_delta(train_examples, fold_allowed, top_n=8)
            fold = {
                'allowed_atom_count': len(fold_allowed),
                'heldout_dataset': heldout,
                'mean_delta_count': len(mean_delta),
                'query_count': len(test_examples),
            }
            for mode in modes:
                predictions = predictions_for_mode(
                    test_examples,
                    fold_allowed,
                    mean_delta=mean_delta,
                    mode=mode,
                )
                for scale in scales:
                    name = variant_name(mode, scale)
                    rows = evaluate_policy_rows(
                        conn,
                        examples=test_examples,
                        predictions=predictions,
                        scale=scale,
                    )
                    all_variant_rows[name].extend(rows)
                    dataset_summaries[name].append(dataset_summary(heldout, rows))
                    fold[name] = summarize_rows(rows)
            folds.append(fold)
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    variant_negative_counts = {}
    for name, rows in all_variant_rows.items():
        summary = summarize_rows(rows)
        row = source_row(
            baseline=baseline,
            name=name,
            summary=summary,
        )
        row['query_negative_counts'] = query_negative_counts(rows)
        row['worst_rows'] = worst_rows(rows)
        sources[name] = row
        variant_negative_counts[name] = row['query_negative_counts']
    output_json = args.output_json or args.output_root / 'm1293_stability.json'
    output_md = args.output_md or args.output_root / 'm1293_stability.md'
    payload = {
        'config': {
            'datasets': datasets,
            'limit_queries': args.limit_queries,
            'modes': modes,
            'scales': list(scales),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'dataset_summaries': dataset_summaries,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_negative_counts': variant_negative_counts,
        'schema': 'm1293_query_delta_stability_grid_v1',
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
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
