#!/usr/bin/env python3
"""Profile target atoms missed by the current b384 candidate order.

M710 showed that target atoms are visible at cap1536 but too deep for b384.
M711 compares feature profiles for:

* target atoms captured by b384;
* target atoms missed by b384 but visible by cap1536;
* non-target atoms selected by b384.

This identifies whether the current scalar features explain the compression
failure, without training another selector.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m686_atom_delta_compiler import ATOM_FEATURES
from train_m705_budgeted_set_selector import QueryEntry
from train_m705_budgeted_set_selector import collect_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m711_missed_target_feature_profile_v1')
GROUPS = (
    'captured_target',
    'missed_target',
    'selected_non_target',
    'visible_target',
)
EXTRA_FEATURES = (
    'candidate_impact',
    'candidate_abs_impact',
    'candidate_rank',
    'candidate_rank_frac',
)
FEATURES = (*ATOM_FEATURES, *EXTRA_FEATURES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M711 missed target feature profile.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='arguana,cqadupstack,fiqa,scidocs')
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=0.0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=0)
    parser.add_argument('--doc-atom-head', type=int, default=48)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=0)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--capture-budget', type=int, default=384)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def collect_entries(args: argparse.Namespace) -> list[QueryEntry]:
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    entries = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            entries.extend(collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
            ))
    return entries


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def feature_value(row: dict[str, Any], rank: int, name: str, total: int) -> float:
    if name == 'candidate_impact':
        return float(row.get('impact') or 0.0)
    if name == 'candidate_abs_impact':
        return abs(float(row.get('impact') or 0.0))
    if name == 'candidate_rank':
        return float(rank)
    if name == 'candidate_rank_frac':
        return share(rank, total)
    return float((row.get('features') or {}).get(name) or 0.0)


def add_row(
    sums: dict[str, Counter[str]],
    samples: dict[str, dict[str, list[float]]],
    *,
    group: str,
    rank: int,
    row: dict[str, Any],
    total: int,
) -> None:
    sums[group]['count'] += 1
    for feature in FEATURES:
        value = feature_value(row, rank, feature, total)
        sums[group][feature] += value
        samples[group][feature].append(value)


def add_entry(
    sums: dict[str, Counter[str]],
    samples: dict[str, dict[str, list[float]]],
    *,
    budget: int,
    entry: QueryEntry,
) -> None:
    target_atoms = set(entry.target_atoms)
    total = max(1, len(entry.candidate_rows))
    for rank, row in enumerate(entry.candidate_rows, start=1):
        atom_id = int(row['atom_id'])
        is_target = atom_id in target_atoms
        if is_target:
            add_row(
                sums,
                samples,
                group='visible_target',
                rank=rank,
                row=row,
                total=total,
            )
            add_row(
                sums,
                samples,
                group='captured_target' if rank <= budget else 'missed_target',
                rank=rank,
                row=row,
                total=total,
            )
        elif rank <= budget:
            add_row(
                sums,
                samples,
                group='selected_non_target',
                rank=rank,
                row=row,
                total=total,
            )


def summarize_group(
    sums: Counter[str],
    samples: dict[str, list[float]],
) -> dict[str, Any]:
    count = int(sums['count'])
    row: dict[str, Any] = {'count': count}
    for feature in FEATURES:
        values = samples[feature]
        row[feature + '_mean'] = share(sums[feature], count)
        row[feature + '_p50'] = percentile(values, 0.50)
        row[feature + '_p90'] = percentile(values, 0.90)
    return row


def summarize_surface(
    sums: dict[str, Counter[str]],
    samples: dict[str, dict[str, list[float]]],
) -> dict[str, Any]:
    return {
        group: summarize_group(sums[group], samples[group])
        for group in GROUPS
    }


def compare_features(surface: dict[str, Any]) -> list[dict[str, Any]]:
    missed = surface['missed_target']
    non_target = surface['selected_non_target']
    rows = []
    for feature in FEATURES:
        missed_mean = float(missed.get(feature + '_mean') or 0.0)
        non_target_mean = float(non_target.get(feature + '_mean') or 0.0)
        rows.append({
            'feature': feature,
            'missed_mean': missed_mean,
            'non_target_mean': non_target_mean,
            'missed_minus_non_target': missed_mean - non_target_mean,
            'ratio': share(missed_mean, abs(non_target_mean) + 1.0e-12),
        })
    rows.sort(key=lambda row: abs(row['missed_minus_non_target']), reverse=True)
    return rows


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    entries = collect_entries(args)
    sums: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter),
    )
    samples: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)),
    )
    for entry in entries:
        surfaces = ['all', 'train' if entry.split == 'train' else 'eval']
        surfaces.append('dataset:' + entry.dataset)
        for surface in surfaces:
            add_entry(
                sums[surface],
                samples[surface],
                budget=args.capture_budget,
                entry=entry,
            )
    surface_names = ('eval', 'train', 'all')
    surfaces = {
        surface: summarize_surface(sums[surface], samples[surface])
        for surface in surface_names
    }
    comparisons = {
        surface: compare_features(surfaces[surface])
        for surface in surface_names
    }
    datasets = {}
    for key in sorted(sums):
        if not key.startswith('dataset:'):
            continue
        dataset = key[8:]
        datasets[dataset] = summarize_surface(sums[key], samples[key])
    payload = {
        'comparisons': comparisons,
        'config': {
            'capture_budget': args.capture_budget,
            'datasets': sorted(set(entry.dataset for entry in entries)),
            'features': list(FEATURES),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm711_missed_target_feature_profile_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def interpret(payload: dict[str, Any]) -> str:
    eval_surface = payload['surfaces']['eval']
    captured = int(eval_surface['captured_target']['count'])
    missed = int(eval_surface['missed_target']['count'])
    non_target = int(eval_surface['selected_non_target']['count'])
    missed_rank = eval_surface['missed_target']['candidate_rank_p50']
    non_target_rank = eval_surface['selected_non_target']['candidate_rank_p50']
    return (
        f'M711 profiles b384 compression failure: eval captured targets '
        f'{captured}, missed visible targets {missed}, selected non-targets '
        f'{non_target}. Missed targets have median candidate rank '
        f'{missed_rank:.1f} vs selected non-target rank {non_target_rank:.1f}; '
        'the next compiler needs features that distinguish deep visible target '
        'atoms from high-ranked non-target atoms.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M711 Missed Target Feature Profile',
        '',
        (
            'M711 compares atoms captured by b384, target atoms missed by '
            'b384, and non-target atoms selected by b384. It is a no-training '
            'feature attribution audit.'
        ),
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        rows = payload['surfaces'][surface]
        lines.extend([
            f'## {surface.title()} Group Counts',
            '',
            '| Group | Count | Rank mean | Rank p50 | Rank p90 | In query mean | Boundary mean | Abs vote mean | Score weight mean |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for group in GROUPS:
            row = rows[group]
            lines.append(
                f"| `{group}` | {row['count']} | "
                f"{row['candidate_rank_mean']:.1f} | "
                f"{row['candidate_rank_p50']:.1f} | "
                f"{row['candidate_rank_p90']:.1f} | "
                f"{row['in_query_mean']:.6f} | "
                f"{row['boundary_atom_mean']:.6f} | "
                f"{row['abs_vote_sum_mean']:.6f} | "
                f"{row['score_weight_sum_mean']:.6f} |"
            )
        lines.extend([
            '',
            f'## {surface.title()} Largest Missed-vs-NonTarget Feature Gaps',
            '',
            '| Feature | Missed target mean | Selected non-target mean | Delta |',
            '| --- | ---: | ---: | ---: |',
        ])
        for row in payload['comparisons'][surface][:12]:
            lines.append(
                f"| `{row['feature']}` | {row['missed_mean']:.6f} | "
                f"{row['non_target_mean']:.6f} | "
                f"{row['missed_minus_non_target']:.6f} |"
            )
        lines.append('')
    lines.extend([
        '## Dataset Counts',
        '',
        '| Dataset | Captured target | Missed target | Selected non-target | Missed rank p50 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset, rows in payload['datasets'].items():
        lines.append(
            f"| `{dataset}` | {rows['captured_target']['count']} | "
            f"{rows['missed_target']['count']} | "
            f"{rows['selected_non_target']['count']} | "
            f"{rows['missed_target']['candidate_rank_p50']:.1f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    payload = evaluate(args)
    output_json = args.output_json or args.output_root / 'm711_summary.json'
    output_md = args.output_md or args.output_root / 'm711_report.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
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
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
