#!/usr/bin/env python3
"""M1258 movement-constrained reserve1 replay.

M1257 found that reserve1 harm concentrates in large document movement:
`top100_new >= 3` and `top10_new > 0`.  M1258 tests exactly those constraints
as a bounded source-construction replay.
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
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1257_reserve1_document_movement import metrics_from_rows
from audit_m1257_reserve1_document_movement import movement_features
from audit_m1257_reserve1_document_movement import query_rows
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1255_corrected_low_reserve_native import corrected_low_tail_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1258_movement_constrained_reserve_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay movement-constrained reserve1 policies.',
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


def accept_policy(name: str, features: dict[str, float]) -> bool:
    if name == 'reserve1':
        return True
    if name == 'no_large100':
        return float(features['top100_new']) <= 2.0
    if name == 'no_top10_new':
        return float(features['top10_new']) <= 0.0
    if name == 'no_top10_or_large100':
        return (
            float(features['top10_new']) <= 0.0
            and float(features['top100_new']) <= 2.0
        )
    raise ValueError(f'unknown policy: {name}')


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
        '# M1258 Movement-Constrained Reserve Replay',
        '',
        'M1258 tests movement constraints observed in M1257.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | Accepted | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        selected = row['summary'].get('mean_selected_count', 0.0)
        accepted = row.get('accepted_rate', 0.0)
        lines.append(
            f'| `{row["variant"]}` | {selected:.3f} | {accepted:.4f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    sources = payload['surface']['sources']
    reserve0 = sources.get('m1258_reserve0_s1')
    candidates = [
        row for name, row in sources.items()
        if name not in ('baseline', 'm1258_reserve0_s1')
    ]
    safe = [row for row in candidates if row['negative_metric_count'] == 0]
    if not safe:
        return 'No movement-constrained reserve variant is macro-safe.'
    best = max(safe, key=lambda row: row['score'])
    if reserve0 and best['score'] > reserve0['score']:
        return (
            f'{best["variant"]} beats reserve0 and remains macro-safe.  '
            'The movement constraint is worth a row-stability audit.'
        )
    return (
        'Movement constraints do not beat true reserve0.  Do not pursue this '
        'as a policy; move the reserve1 signal into training/objective design.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    policy_names = (
        'reserve1',
        'no_large100',
        'no_top10_new',
        'no_top10_or_large100',
    )
    variant_rows: dict[str, list[dict[str, Any]]] = {
        'm1258_reserve0_s1': [],
        **{f'm1258_{name}_s1': [] for name in policy_names},
    }
    accepted_counts = {f'm1258_{name}_s1': 0 for name in policy_names}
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
        folds = []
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
            fold = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            }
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
                variant_rows['m1258_reserve0_s1'].append({
                    'dataset': example['dataset'],
                    'metrics': metrics0,
                    'query_id': query_key(example),
                    'selected_count': len(base),
                })
                for policy_name in policy_names:
                    accepted = accept_policy(policy_name, features)
                    variant = f'm1258_{policy_name}_s1'
                    accepted_counts[variant] += int(accepted)
                    variant_rows[variant].append({
                        'dataset': example['dataset'],
                        'metrics': metrics1 if accepted else metrics0,
                        'query_id': query_key(example),
                        'selected_count': len(base) + (len(tail) if accepted else 0),
                    })
            folds.append(fold)
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for name, rows in variant_rows.items():
        summary = summarize_rows(rows)
        row = source_row(
            baseline=baseline,
            name=name,
            summary=summary,
        )
        if name in accepted_counts:
            row['accepted_rate'] = accepted_counts[name] / max(len(rows), 1)
        else:
            row['accepted_rate'] = 0.0
        sources[name] = row
    output_json = args.output_json or (
        args.output_root / 'm1258_movement_constrained_reserve.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1258_movement_constrained_reserve.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1258_movement_constrained_reserve_v1',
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
