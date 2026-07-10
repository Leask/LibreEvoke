#!/usr/bin/env python3
"""M1335 tail universe anatomy.

M1333/M1334 both failed because the candidate tail universe was too harmful.
M1335 does not train a model. It compares possible pre-scoring tail universes
to see whether any source construction has a better target base rate before
selection.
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
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from audit_m1331_source_choice_observability import DEFAULT_ORACLE_JSON
from audit_m1331_source_choice_observability import load_oracle_labels
from audit_m1332_source_objective_construction import build_sources_for_fold
from audit_m1332_source_objective_construction import numeric
from audit_m1332_source_objective_construction import target_harm_sets
from audit_m1334_support_generated_tail import support_score
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1316_two_tier_value_native import build_two_tier_predictions
from replay_m1317_two_stage_native import prefix_only_predictions
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1335_tail_universe_anatomy_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit target base rate across tail source universes.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--oracle-json', type=Path, default=DEFAULT_ORACLE_JSON)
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
    parser.add_argument('--support-caps', default='16,32,64,128')
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    return [int(part) for part in value.split(',') if part.strip()]


def empty_stats() -> dict[str, float]:
    return {
        'query_count': 0.0,
        'target_hit': 0.0,
        'target_total': 0.0,
        'universe_size': 0.0,
    }


def update_stats(
    stats: dict[str, float],
    *,
    target_tail: set[int],
    universe: set[int],
) -> None:
    stats['query_count'] += 1.0
    stats['target_hit'] += len(universe & target_tail)
    stats['target_total'] += len(target_tail)
    stats['universe_size'] += len(universe)


def finalize(stats: dict[str, float]) -> dict[str, float]:
    target_total = stats['target_total']
    universe_size = stats['universe_size']
    query_count = stats['query_count']
    return dict(stats) | {
        'mean_universe_size': universe_size / query_count if query_count else 0.0,
        'target_base_rate': (
            stats['target_hit'] / universe_size if universe_size else 0.0
        ),
        'target_coverage': (
            stats['target_hit'] / target_total if target_total else 0.0
        ),
    }


def support_ranked(
    *,
    allowed: set[int],
    prefix_atoms: set[int],
    support_rows: dict[int, dict[str, float]],
) -> list[int]:
    ranked = []
    for atom_id, features in support_rows.items():
        atom_id = int(atom_id)
        if atom_id in prefix_atoms or atom_id not in allowed:
            continue
        score = support_score(
            {f'support_{key}': numeric(value) for key, value in features.items()},
            'support_top100',
        )
        if score > 0.0:
            ranked.append((score, atom_id))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [atom_id for _score, atom_id in ranked]


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    support_caps = parse_int_csv(args.support_caps)
    labels = load_oracle_labels(args.oracle_json)
    stats: dict[str, dict[str, float]] = {}
    dataset_stats: dict[str, dict[str, dict[str, float]]] = {}
    folds = []
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            collect_cub_examples(conn, args=args, dataset=dataset)
            for dataset in datasets
        ]
        support_maps = build_support_maps(conn, dataset_rows=dataset_rows)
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
            prefix_model = train_model(train_rows, names)
            train_targets, train_harms = target_harm_by_rows(train_rows)
            train_probs = predict_prob(prefix_model, train_rows, names)
            threshold, train_summary = choose_threshold(
                train_rows,
                train_probs,
                harms=train_harms,
                max_per_query=3,
                targets=train_targets,
            )
            test_probs = predict_prob(prefix_model, test_rows, names)
            test_prefix = selected_rows_by_threshold(
                test_rows,
                test_probs,
                max_per_query=3,
                threshold=threshold,
            )
            test_prefix_predictions = prefix_only_predictions(
                test_prefix,
                geometry='uniform_l1',
            )
            test_fill_predictions = build_two_tier_predictions(
                test_prefix,
                test_rows,
                support_maps,
                fill_scale=0.5,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            test_sources = build_sources_for_fold(
                allowed=fold_allowed,
                examples=test_examples,
                fill_predictions=test_fill_predictions,
                prefix_predictions=test_prefix_predictions,
            )
            fold_stats: dict[str, dict[str, float]] = {}
            for example in test_examples:
                key = f'{example["dataset"]}:{example["query_id"]}'
                family = labels.get(key, {}).get('family', 'baseline')
                per_family = test_sources[key]
                target, _harm = target_harm_sets(
                    family=family,
                    per_family=per_family,
                )
                prefix_atoms = {
                    int(atom_id)
                    for atom_id, _score, _delta in per_family['rank_prefix']
                }
                target_tail = target - prefix_atoms
                candidate_tail = {
                    int(atom_id)
                    for atom_id, _score, _delta in per_family['candidate_self']
                    if int(atom_id) not in prefix_atoms
                }
                fill_tail = {
                    int(atom_id)
                    for atom_id, _score, _delta in per_family['rank_fill']
                    if int(atom_id) not in prefix_atoms
                }
                support_tail_ranked = support_ranked(
                    allowed=fold_allowed,
                    prefix_atoms=prefix_atoms,
                    support_rows=support_maps.get(key, {}),
                )
                support_sets = {
                    f'support_top{cap}': set(support_tail_ranked[:cap])
                    for cap in support_caps
                }
                universes = {
                    'candidate_tail': candidate_tail,
                    'fill_tail': fill_tail,
                    'candidate_x_fill': candidate_tail & fill_tail,
                }
                universes.update(support_sets)
                for cap in support_caps:
                    support_tail = support_sets[f'support_top{cap}']
                    universes[f'candidate_x_support{cap}'] = (
                        candidate_tail & support_tail
                    )
                    universes[f'fill_x_support{cap}'] = fill_tail & support_tail
                    universes[f'candidate_x_fill_x_support{cap}'] = (
                        candidate_tail & fill_tail & support_tail
                    )
                for name, universe in universes.items():
                    update_stats(
                        stats.setdefault(name, empty_stats()),
                        target_tail=target_tail,
                        universe=universe,
                    )
                    update_stats(
                        fold_stats.setdefault(name, empty_stats()),
                        target_tail=target_tail,
                        universe=universe,
                    )
                    update_stats(
                        dataset_stats
                        .setdefault(heldout, {})
                        .setdefault(name, empty_stats()),
                        target_tail=target_tail,
                        universe=universe,
                    )
            folds.append({
                'allowed_atom_count': len(fold_allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
                'stats': {
                    name: finalize(row)
                    for name, row in fold_stats.items()
                },
                'threshold': threshold,
                'train_summary': train_summary,
            })
    summary = {name: finalize(row) for name, row in stats.items()}
    output_json = args.output_json or (
        args.output_root / 'm1335_tail_universe_anatomy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1335_tail_universe_anatomy.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'dataset_summary': {
            dataset: {
                name: finalize(row)
                for name, row in rows.items()
            }
            for dataset, rows in dataset_stats.items()
        },
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'oracle_json': str(args.oracle_json),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1335_tail_universe_anatomy_v1',
        'summary': summary,
    }
    payload['interpretation'] = interpret(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def universe_score(row: dict[str, float]) -> float:
    return (
        row['target_coverage']
        + row['target_base_rate']
        - 0.01 * row['mean_universe_size']
    )


def interpret(payload: dict[str, Any]) -> str:
    best = max(
        payload['summary'],
        key=lambda name: universe_score(payload['summary'][name]),
    )
    row = payload['summary'][best]
    if row['target_base_rate'] >= 0.2 and row['target_coverage'] >= 0.4:
        return (
            f'{best} has a useful pre-scoring target base rate and coverage. '
            'It is eligible for a bounded generated-tail selector.'
        )
    return (
        'No tail universe has both adequate target base rate and target '
        'coverage. Stop tail-generation work unless a new candidate source is '
        'introduced.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: universe_score(item[1]),
        reverse=True,
    )
    lines = [
        '# M1335 Tail Universe Anatomy',
        '',
        'M1335 compares pre-scoring tail candidate universes before training',
        'another selector.',
        '',
        f'- Oracle labels: `{payload["oracle_json"]}`',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Universe Frontier',
        '',
        '| Universe | TargetCoverage | TargetBaseRate | MeanSize | TargetHit | TargetTotal |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        lines.append(
            f'| `{name}` | {row["target_coverage"]:.4f} | '
            f'{row["target_base_rate"]:.4f} | '
            f'{row["mean_universe_size"]:.3f} | '
            f'{row["target_hit"]:.0f} | {row["target_total"]:.0f} |'
        )
    lines.extend([
        '',
        '## Per-Dataset Best Universe',
        '',
        '| Dataset | BestUniverse | TargetCoverage | TargetBaseRate | MeanSize |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for dataset, rows_by_name in sorted(payload['dataset_summary'].items()):
        best = max(
            rows_by_name,
            key=lambda name: universe_score(rows_by_name[name]),
        )
        row = rows_by_name[best]
        lines.append(
            f'| `{dataset}` | `{best}` | '
            f'{row["target_coverage"]:.4f} | '
            f'{row["target_base_rate"]:.4f} | '
            f'{row["mean_universe_size"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
