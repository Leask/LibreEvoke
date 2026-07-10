#!/usr/bin/env python3
"""M1238 query-local CUB target/harm overlap audit.

M1231-M1237 repeatedly found useful CUB target atoms but no deployable
target/harm selector.  M1238 checks whether the label surface itself is
query-locally contradictory: how often a target atom is also a harm atom for
the same query.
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
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import cub_harm_atoms
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1238_query_local_target_harm_overlap_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit query-local target/harm atom overlap.',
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


def pct(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def add_counter(counter: Counter[str], key: str, value: int | float) -> None:
    counter[key] += value


def summarize_counter(counter: Counter[str]) -> dict[str, Any]:
    target_rows = float(counter['target_rows'])
    target_queries = float(counter['target_queries'])
    return {
        'all_conflict_query_share': pct(
            counter['all_conflict_queries'],
            target_queries,
        ),
        'all_safe_query_share': pct(counter['all_safe_queries'], target_queries),
        'conflict_target_rows': int(counter['conflict_target_rows']),
        'conflict_target_share': pct(
            counter['conflict_target_rows'],
            target_rows,
        ),
        'harm_rows': int(counter['harm_rows']),
        'mixed_query_share': pct(counter['mixed_queries'], target_queries),
        'safe_target_rows': int(counter['safe_target_rows']),
        'safe_target_share': pct(counter['safe_target_rows'], target_rows),
        'target_queries': int(counter['target_queries']),
        'target_rows': int(counter['target_rows']),
        'zero_safe_query_share': pct(
            counter['zero_safe_queries'],
            target_queries,
        ),
    }


def inspect_examples(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    counters: Counter[str],
    oracle_stats: dict[str, dict[str, float]],
) -> None:
    for example in examples:
        query_key = f'{example["dataset"]}:{example["query_id"]}'
        targets = {
            int(row['atom_id'])
            for row in top_cub_target_rows(example, allowed, top_n=8)
        }
        harms = cub_harm_atoms(example, allowed)
        safe = sorted(targets - harms)
        conflict = sorted(targets & harms)
        if targets:
            add_counter(counters, 'target_queries', 1)
        add_counter(counters, 'target_rows', len(targets))
        add_counter(counters, 'harm_rows', len(harms))
        add_counter(counters, 'safe_target_rows', len(safe))
        add_counter(counters, 'conflict_target_rows', len(conflict))
        if targets and not safe:
            add_counter(counters, 'zero_safe_queries', 1)
            add_counter(counters, 'all_conflict_queries', 1)
        elif targets and not conflict:
            add_counter(counters, 'all_safe_queries', 1)
        elif targets:
            add_counter(counters, 'mixed_queries', 1)
        update_stats(
            oracle_stats,
            name='oracle_safe_targets',
            pred=safe,
            target=targets,
            harm=harms,
        )
        update_stats(
            oracle_stats,
            name='oracle_conflict_targets',
            pred=conflict,
            target=targets,
            harm=harms,
        )
        update_stats(
            oracle_stats,
            name='oracle_all_targets',
            pred=sorted(targets),
            target=targets,
            harm=harms,
        )
        if not targets:
            # Keep query universe consistent for downstream inspection.
            update_stats(
                oracle_stats,
                name='oracle_safe_targets',
                pred=[],
                target=set(),
                harm=harms,
            )
            update_stats(
                oracle_stats,
                name='oracle_conflict_targets',
                pred=[],
                target=set(),
                harm=harms,
            )
            update_stats(
                oracle_stats,
                name='oracle_all_targets',
                pred=[],
                target=set(),
                harm=harms,
            )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['macro']
    lines = [
        '# M1238 Query-Local Target/Harm Overlap',
        '',
        'M1238 checks whether CUB-specific target atoms are query-locally',
        'contradictory by also appearing in the same query harm set.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Macro',
        '',
        '| TargetRows | SafeShare | ConflictShare | ZeroSafeQueries | AllSafeQueries | MixedQueries |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
        (
            f'| {macro["target_rows"]} | {macro["safe_target_share"]:.4f} | '
            f'{macro["conflict_target_share"]:.4f} | '
            f'{macro["zero_safe_query_share"]:.4f} | '
            f'{macro["all_safe_query_share"]:.4f} | '
            f'{macro["mixed_query_share"]:.4f} |'
        ),
        '',
        '## Oracle Selectors',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(payload['oracle_summary'].items()):
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{gap:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    safe_share = payload['macro']['safe_target_share']
    zero_safe = payload['macro']['zero_safe_query_share']
    if safe_share >= 0.80 and zero_safe <= 0.10:
        return (
            'Most target atoms are query-locally safe.  The bottleneck is not '
            'label contradiction; it is missing query-time selection signal.'
        )
    if safe_share <= 0.50 or zero_safe >= 0.30:
        return (
            'The CUB target surface is heavily query-locally conflicted.  The '
            'teacher should be rebuilt before more selector training.'
        )
    return (
        'The target surface is partially safe but materially conflicted.  The '
        'next step should separate safe-target and conflict-target teachers.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
    macro_counter: Counter[str] = Counter()
    dataset_summaries = {}
    oracle_stats: dict[str, dict[str, float]] = {}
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
        label_allowed = allowed_atoms(contrast)
        counter: Counter[str] = Counter()
        inspect_examples(
            test_examples,
            label_allowed,
            counters=counter,
            oracle_stats=oracle_stats,
        )
        macro_counter.update(counter)
        dataset_summaries[heldout] = summarize_counter(counter)
        folds.append({
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
            'summary': dataset_summaries[heldout],
        })
    output_json = args.output_json or (
        args.output_root / 'm1238_query_local_target_harm_overlap.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1238_query_local_target_harm_overlap.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'macro': summarize_counter(macro_counter),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'oracle_summary': finalize_stats(oracle_stats),
        'schema': 'm1238_query_local_target_harm_overlap_v1',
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
        'oracle_summary': payload['oracle_summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
