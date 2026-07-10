#!/usr/bin/env python3
"""M1235 CUB target atom anatomy audit.

After M1230-M1234 rejected several proposal/source shapes, M1235 inspects the
CUB-specific target atoms themselves.  The goal is to find where target atoms
come from before proposing another selector or training objective.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import cub_harm_atoms
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from audit_m1215_oracle_delta_atom_structure import query_atom_map
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1235_cub_target_atom_anatomy_v1')
LABELS = ('target', 'harm')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit source anatomy of CUB-specific target atoms.',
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


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return 0.0
    return sum(values) / len(values)


def empty_stats() -> dict[str, Any]:
    return {
        'abs_delta_values': [],
        'action_counts': Counter(),
        'atom_counts': Counter(),
        'base_present_count': 0,
        'contrast_abs_values': [],
        'contrast_ratio_values': [],
        'kind_counts': Counter(),
        'negative_count_values': [],
        'positive_count_values': [],
        'query_count': 0,
        'row_count': 0,
        'signed_delta_values': [],
    }


def update_label_stats(
    stats: dict[str, Any],
    *,
    atom_row: dict[str, Any],
    base_atoms: set[int],
    contrast: dict[int, dict[str, float]],
) -> None:
    atom_id = int(atom_row['atom_id'])
    prior = contrast.get(atom_id, {})
    stats['row_count'] += 1
    stats['atom_counts'][atom_id] += 1
    stats['action_counts'][str(atom_row.get('action'))] += 1
    stats['kind_counts'][str(atom_row.get('kind'))] += 1
    stats['base_present_count'] += int(atom_id in base_atoms)
    stats['abs_delta_values'].append(abs(float(atom_row.get('delta', 0.0))))
    stats['signed_delta_values'].append(float(atom_row.get('delta', 0.0)))
    stats['contrast_abs_values'].append(float(prior.get('contrast_abs', 0.0)))
    stats['contrast_ratio_values'].append(float(prior.get('contrast_ratio', 0.0)))
    stats['negative_count_values'].append(float(prior.get('negative_count', 0.0)))
    stats['positive_count_values'].append(float(prior.get('positive_count', 0.0)))


def summarize_stats(stats: dict[str, Any]) -> dict[str, Any]:
    row_count = max(int(stats['row_count']), 1)
    top_atoms = stats['atom_counts'].most_common(12)
    return {
        'abs_delta_mean': mean(stats['abs_delta_values']),
        'action_counts': dict(stats['action_counts']),
        'atom_counts': {
            str(atom_id): int(count)
            for atom_id, count in stats['atom_counts'].items()
        },
        'base_present_share': stats['base_present_count'] / row_count,
        'contrast_abs_mean': mean(stats['contrast_abs_values']),
        'contrast_ratio_mean': mean(stats['contrast_ratio_values']),
        'kind_counts': dict(stats['kind_counts']),
        'negative_count_mean': mean(stats['negative_count_values']),
        'positive_count_mean': mean(stats['positive_count_values']),
        'query_count': int(stats['query_count']),
        'row_count': int(stats['row_count']),
        'signed_delta_mean': mean(stats['signed_delta_values']),
        'top_atoms': [
            {'atom_id': int(atom_id), 'count': int(count)}
            for atom_id, count in top_atoms
        ],
        'unique_atom_count': len(stats['atom_counts']),
    }


def summarize_dataset(
    *,
    contrast: dict[int, dict[str, float]],
    examples: list[dict[str, Any]],
    allowed: set[int],
) -> dict[str, Any]:
    stats = {label: empty_stats() for label in LABELS}
    for example in examples:
        base_atoms = set(query_atom_map(example['context']['query']))
        targets = top_cub_target_rows(example, allowed, top_n=8)
        harms = cub_harm_atoms(example, allowed)
        if targets:
            stats['target']['query_count'] += 1
        if harms:
            stats['harm']['query_count'] += 1
        for row in targets:
            update_label_stats(
                stats['target'],
                atom_row=row,
                base_atoms=base_atoms,
                contrast=contrast,
            )
        for action_rows in example['query_delta_rows'].values():
            for row in action_rows:
                atom_id = int(row['atom_id'])
                if atom_id not in harms:
                    continue
                if row['label'] != 'negative_cub_harm':
                    continue
                update_label_stats(
                    stats['harm'],
                    atom_row=row,
                    base_atoms=base_atoms,
                    contrast=contrast,
                )
    return {label: summarize_stats(stats[label]) for label in LABELS}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['macro']
    lines = [
        '# M1235 CUB Target Atom Anatomy',
        '',
        'M1235 inspects CUB-specific target and harm atoms before introducing',
        'another proposal model.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Macro',
        '',
        '| Label | Rows | UniqueAtoms | BasePresent | AbsDelta | PosCount | NegCount | Kinds | Actions |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for label in LABELS:
        row = macro[label]
        lines.append(
            f'| `{label}` | {row["row_count"]} | '
            f'{row["unique_atom_count"]} | '
            f'{row["base_present_share"]:.4f} | '
            f'{row["abs_delta_mean"]:.6f} | '
            f'{row["positive_count_mean"]:.3f} | '
            f'{row["negative_count_mean"]:.3f} | '
            f'`{json.dumps(row["kind_counts"], sort_keys=True)}` | '
            f'`{json.dumps(row["action_counts"], sort_keys=True)}` |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpret(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    target = payload['macro']['target']
    harm = payload['macro']['harm']
    if target['base_present_share'] >= 0.75:
        source = (
            'Most target atoms already exist in the baseline query and need '
            'weight movement, not added-atom proposal.'
        )
    else:
        source = (
            'A substantial share of target atoms are added atoms, so source '
            'coverage remains a central blocker.'
        )
    if target['negative_count_mean'] >= harm['negative_count_mean'] * 0.75:
        risk = (
            'Target atoms have harm exposure close to harm atoms; selector '
            'safety must be contextual, not global atom filtering.'
        )
    else:
        risk = (
            'Target atoms are globally less harm-exposed than harm atoms; a '
            'stronger global compiler basis may be feasible.'
        )
    return f'{source} {risk}'


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
    per_dataset = {}
    macro_raw = {label: empty_stats() for label in LABELS}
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
        summary = summarize_dataset(
            allowed=allowed,
            contrast=contrast,
            examples=test_examples,
        )
        per_dataset[heldout] = summary
        for label in LABELS:
            macro_raw[label]['query_count'] += summary[label]['query_count']
            macro_raw[label]['row_count'] += summary[label]['row_count']
            macro_raw[label]['base_present_count'] += int(
                summary[label]['base_present_share']
                * max(summary[label]['row_count'], 1)
            )
            macro_raw[label]['action_counts'].update(summary[label]['action_counts'])
            macro_raw[label]['kind_counts'].update(summary[label]['kind_counts'])
            macro_raw[label]['atom_counts'].update({
                int(atom_id): int(count)
                for atom_id, count in summary[label]['atom_counts'].items()
            })
            for key in (
                'abs_delta_mean',
                'contrast_abs_mean',
                'contrast_ratio_mean',
                'negative_count_mean',
                'positive_count_mean',
                'signed_delta_mean',
            ):
                macro_raw[label][f'{key}_weighted_sum'] = (
                    macro_raw[label].get(f'{key}_weighted_sum', 0.0)
                    + summary[label][key] * summary[label]['row_count']
                )
    macro = {}
    for label in LABELS:
        row_count = max(macro_raw[label]['row_count'], 1)
        macro[label] = {
            'abs_delta_mean': (
                macro_raw[label].get('abs_delta_mean_weighted_sum', 0.0)
                / row_count
            ),
            'action_counts': dict(macro_raw[label]['action_counts']),
            'atom_counts': {
                str(atom_id): int(count)
                for atom_id, count in macro_raw[label]['atom_counts'].items()
            },
            'base_present_share': macro_raw[label]['base_present_count'] / row_count,
            'contrast_abs_mean': (
                macro_raw[label].get('contrast_abs_mean_weighted_sum', 0.0)
                / row_count
            ),
            'contrast_ratio_mean': (
                macro_raw[label].get('contrast_ratio_mean_weighted_sum', 0.0)
                / row_count
            ),
            'kind_counts': dict(macro_raw[label]['kind_counts']),
            'negative_count_mean': (
                macro_raw[label].get('negative_count_mean_weighted_sum', 0.0)
                / row_count
            ),
            'positive_count_mean': (
                macro_raw[label].get('positive_count_mean_weighted_sum', 0.0)
                / row_count
            ),
            'query_count': int(macro_raw[label]['query_count']),
            'row_count': int(macro_raw[label]['row_count']),
            'signed_delta_mean': (
                macro_raw[label].get('signed_delta_mean_weighted_sum', 0.0)
                / row_count
            ),
            'top_atoms': [
                {'atom_id': int(atom_id), 'count': int(count)}
                for atom_id, count in macro_raw[label]['atom_counts'].most_common(12)
            ],
            'unique_atom_count': len(macro_raw[label]['atom_counts']),
        }
    output_json = args.output_json or (
        args.output_root / 'm1235_cub_target_atom_anatomy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1235_cub_target_atom_anatomy.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'macro': macro,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'per_dataset': per_dataset,
        'schema': 'm1235_cub_target_atom_anatomy_v1',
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
        'macro': payload['macro'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
