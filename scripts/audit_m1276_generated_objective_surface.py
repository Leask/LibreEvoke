#!/usr/bin/env python3
"""M1276 generated-objective target surface audit.

Recent native replays show that post-hoc gates and fixed transforms are not
enough.  M1276 asks a prior question before training a compiler: if we build a
support-safe generated-posting objective from CUB-specific target/harm labels,
does enough target signal remain after clean/sign-consistency constraints?
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1220_retrieval_conditioned_atom_observability import (
    select_top_by_query,
)
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1276_generated_objective_surface_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit generated-objective atom target surfaces.',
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
    return parser.parse_args()


def finite(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def sign_conflict(row: dict[str, Any]) -> bool:
    signs = []
    for action in ('high', 'mid', 'low'):
        value = finite(row['features'].get(f'{action}_signed_delta'))
        if value > 0.0:
            signs.append(1)
        elif value < 0.0:
            signs.append(-1)
    return len(set(signs)) > 1


def score_rows(
    rows: list[dict[str, Any]],
    *,
    mode: str,
) -> tuple[list[dict[str, Any]], list[float]]:
    kept = []
    scores = []
    for row in rows:
        features = row['features']
        signed_sum = finite(features.get('signed_sum'))
        abs_sum = finite(features.get('abs_sum'))
        if mode == 'source_abs':
            score = score_rule(row, 'source_abs')
        elif mode == 'signed_positive':
            if signed_sum <= 0.0:
                continue
            score = abs_sum
        elif mode == 'oracle_clean_target':
            if not row['target'] or row['harm']:
                continue
            score = abs_sum
        elif mode == 'oracle_clean_signed_target':
            if not row['target'] or row['harm'] or signed_sum <= 0.0:
                continue
            score = abs_sum
        elif mode == 'oracle_clean_consistent_target':
            if (
                not row['target']
                or row['harm']
                or signed_sum <= 0.0
                or sign_conflict(row)
            ):
                continue
            score = abs_sum
        else:
            raise ValueError(f'unknown mode: {mode}')
        if score <= 0.0:
            continue
        kept.append(row)
        scores.append(score)
    return kept, scores


def update_variant(
    stats: dict[str, dict[str, float]],
    rows: list[dict[str, Any]],
    *,
    harms: dict[str, set[int]],
    mode: str,
    top_n: int,
    targets: dict[str, set[int]],
) -> None:
    kept, scores = score_rows(rows, mode=mode)
    selected = select_top_by_query(kept, scores, top_n=top_n)
    for query_key, target in targets.items():
        update_stats(
            stats,
            name=f'{mode}_top{top_n}',
            pred=selected.get(query_key, []),
            target=target,
            harm=harms.get(query_key, set()),
        )


def clean_target_retention(
    rows: list[dict[str, Any]],
) -> dict[str, float]:
    target_rows = [row for row in rows if row['target']]
    if not target_rows:
        return {
            'clean_share': 0.0,
            'clean_signed_share': 0.0,
            'clean_consistent_share': 0.0,
            'target_count': 0.0,
        }
    clean = [row for row in target_rows if not row['harm']]
    clean_signed = [
        row for row in clean
        if finite(row['features'].get('signed_sum')) > 0.0
    ]
    clean_consistent = [
        row for row in clean_signed if not sign_conflict(row)
    ]
    return {
        'clean_share': len(clean) / len(target_rows),
        'clean_signed_share': len(clean_signed) / len(target_rows),
        'clean_consistent_share': len(clean_consistent) / len(target_rows),
        'target_count': float(len(target_rows)),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (
            item[1]['precision'] - item[1]['harm_precision'],
            item[1]['target_recall'],
        ),
        reverse=True,
    )
    lines = [
        '# M1276 Generated-Objective Surface Audit',
        '',
        'M1276 checks whether a support-safe generated-posting objective has',
        'enough target signal after clean/sign-consistency constraints.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Target Retention',
        '',
        '| Heldout | TargetCount | Clean | CleanSigned | CleanConsistent |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['folds']:
        retention = row['target_retention']
        lines.append(
            f'| `{row["heldout_dataset"]}` | '
            f'{retention["target_count"]:.0f} | '
            f'{retention["clean_share"]:.4f} | '
            f'{retention["clean_signed_share"]:.4f} | '
            f'{retention["clean_consistent_share"]:.4f} |'
        )
    lines.extend([
        '',
        '## Source Frontier',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in rows:
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | '
            f'{row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | '
            f'{row["harm_precision"]:.4f} | '
            f'{gap:.4f} | '
            f'{row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | '
            f'{row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    baseline = summary.get('source_abs_top8')
    clean = summary.get('oracle_clean_signed_target_top8')
    consistent = summary.get('oracle_clean_consistent_target_top8')
    if not baseline or not clean or not consistent:
        return 'Required objective-surface rows are missing.'
    baseline_gap = baseline['precision'] - baseline['harm_precision']
    clean_gap = clean['precision'] - clean['harm_precision']
    if clean['target_recall'] < 0.50:
        return (
            'Clean signed target constraints discard too much target signal.  '
            'Do not train this objective without a richer target source.'
        )
    if clean_gap <= baseline_gap:
        return (
            'Clean signed target constraints do not improve target/harm gap.  '
            'This objective surface is not better than source_abs.'
        )
    if consistent['target_recall'] < 0.35:
        return (
            'The clean signed objective is promising, but strict sign '
            'consistency is too lossy.  Train with clean-signed labels, not '
            'with sign-conflict exclusion.'
        )
    return (
        'The clean signed objective keeps enough coverage and improves the '
        'target/harm gap.  It is eligible for a small generated-compiler smoke.'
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
    stats: dict[str, dict[str, float]] = {}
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
        fold_allowed = allowed_atoms(contrast)
        rows = candidate_rows(test_examples, fold_allowed, contrast)
        targets, harms = target_harm_by_examples(test_examples, fold_allowed)
        for mode in (
            'source_abs',
            'signed_positive',
            'oracle_clean_target',
            'oracle_clean_signed_target',
            'oracle_clean_consistent_target',
        ):
            update_variant(
                stats,
                rows,
                harms=harms,
                mode=mode,
                top_n=8,
                targets=targets,
            )
        folds.append({
            'allowed_atom_count': len(fold_allowed),
            'heldout_dataset': heldout,
            'query_count': len(test_examples),
            'target_retention': clean_target_retention(rows),
        })
    output_json = args.output_json or (
        args.output_root / 'm1276_generated_objective_surface.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1276_generated_objective_surface.md'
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
        'schema': 'm1276_generated_objective_surface_v1',
        'summary': finalize_stats(stats),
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
        'folds': payload['folds'],
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
