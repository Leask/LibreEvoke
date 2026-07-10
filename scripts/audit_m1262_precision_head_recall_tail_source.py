#!/usr/bin/env python3
"""M1262 precision-head plus recall-tail source audit.

M1261 rejected movement acceptance as an objective label.  M1262 tests a
different source construction: use a learned high-precision CUB target head,
then fill the remaining budget with source_abs/signed-magnitude atoms.

This is only a target/harm frontier audit.  Native replay is allowed only if a
hybrid source improves the reserve0/source_abs frontier before replay.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1219_proposal_observability import finalize_stats
from audit_m1219_proposal_observability import update_stats
from audit_m1220_retrieval_conditioned_atom_observability import feature_matrix
from audit_m1220_retrieval_conditioned_atom_observability import feature_names
from audit_m1220_retrieval_conditioned_atom_observability import make_model
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1262_precision_head_recall_tail_source_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit precision-head plus recall-tail source construction.',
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


def query_key(row: dict[str, Any]) -> str:
    return f'{row["dataset"]}:{row["query_id"]}'


def fit_scores(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> list[float]:
    labels = np.array([int(row['target']) for row in train_rows], dtype=np.int64)
    if len(set(labels.tolist())) < 2 or not test_rows:
        return [0.0 for _row in test_rows]
    names = feature_names(train_rows)
    model = make_model()
    model.fit(feature_matrix(train_rows, names), labels)
    return [
        float(value)
        for value in model.predict_proba(feature_matrix(test_rows, names))[:, 1]
    ]


def ranked_by_query(
    rows: list[dict[str, Any]],
    scores: list[float],
) -> dict[str, list[tuple[float, int]]]:
    grouped: dict[str, list[tuple[float, int]]] = {}
    for row, score in zip(rows, scores, strict=True):
        grouped.setdefault(query_key(row), []).append((float(score), int(row['atom_id'])))
    return {
        key: sorted(values, key=lambda item: (-item[0], item[1]))
        for key, values in grouped.items()
    }


def top_atoms(
    ranked: dict[str, list[tuple[float, int]]],
    *,
    top_n: int,
) -> dict[str, list[int]]:
    return {
        key: [atom_id for _score, atom_id in values[:top_n]]
        for key, values in ranked.items()
    }


def fill_hybrid(
    *,
    head: dict[str, list[tuple[float, int]]],
    head_n: int,
    tail: dict[str, list[tuple[float, int]]],
    total_n: int,
) -> dict[str, list[int]]:
    selected = {}
    for key, tail_values in tail.items():
        atoms = []
        seen = set()
        for _score, atom_id in head.get(key, [])[:head_n]:
            if atom_id in seen:
                continue
            seen.add(atom_id)
            atoms.append(atom_id)
            if len(atoms) >= total_n:
                break
        if len(atoms) < total_n:
            for _score, atom_id in tail_values:
                if atom_id in seen:
                    continue
                seen.add(atom_id)
                atoms.append(atom_id)
                if len(atoms) >= total_n:
                    break
        selected[key] = atoms
    return selected


def update_source_stats(
    stats: dict[str, dict[str, float]],
    *,
    harms: dict[str, set[int]],
    name: str,
    selected: dict[str, list[int]],
    targets: dict[str, set[int]],
) -> None:
    for key, target in targets.items():
        update_stats(
            stats,
            name=name,
            pred=selected.get(key, []),
            target=target,
            harm=harms.get(key, set()),
        )


def gap(row: dict[str, Any]) -> float:
    return float(row['precision']) - float(row['harm_precision'])


def evaluate_fold(
    *,
    harms: dict[str, set[int]],
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
    test_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    model_scores = fit_scores(train_rows, test_rows)
    source_scores = [score_rule(row, 'source_abs') for row in test_rows]
    prior_scores = [score_rule(row, 'prior_x_source') for row in test_rows]
    model_ranked = ranked_by_query(test_rows, model_scores)
    source_ranked = ranked_by_query(test_rows, source_scores)
    prior_ranked = ranked_by_query(test_rows, prior_scores)
    for top_n in (3, 5, 8):
        update_source_stats(
            stats,
            harms=harms,
            name=f'logistic_top{top_n}',
            selected=top_atoms(model_ranked, top_n=top_n),
            targets=targets,
        )
    for name, ranked in (
        ('source_abs_top8', source_ranked),
        ('prior_x_source_top8', prior_ranked),
    ):
        update_source_stats(
            stats,
            harms=harms,
            name=name,
            selected=top_atoms(ranked, top_n=8),
            targets=targets,
        )
    for head_n in (2, 3, 4, 5):
        update_source_stats(
            stats,
            harms=harms,
            name=f'log{head_n}_source_fill8',
            selected=fill_hybrid(
                head=model_ranked,
                head_n=head_n,
                tail=source_ranked,
                total_n=8,
            ),
            targets=targets,
        )
    for head_n in (2, 3, 4):
        update_source_stats(
            stats,
            harms=harms,
            name=f'log{head_n}_prior_fill8',
            selected=fill_hybrid(
                head=model_ranked,
                head_n=head_n,
                tail=prior_ranked,
                total_n=8,
            ),
            targets=targets,
        )
    return {
        'test_candidate_count': len(test_rows),
        'train_candidate_count': len(train_rows),
    }


def interpret(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    baseline = summary.get('source_abs_top8')
    if not baseline:
        return 'No source_abs baseline was produced.'
    base_recall = float(baseline['target_recall'])
    base_gap = gap(baseline)
    eps = 1.0e-6
    winners = []
    for name, row in summary.items():
        if name == 'source_abs_top8':
            continue
        recall_gain = float(row['target_recall']) - base_recall
        gap_gain = gap(row) - base_gap
        if recall_gain >= -eps and gap_gain >= -eps and (
            recall_gain > eps or gap_gain > eps
        ):
            winners.append((name, row))
    if winners:
        best_name, best = max(
            winners,
            key=lambda item: (gap(item[1]), item[1]['target_recall']),
        )
        return (
            f'{best_name} improves the source frontier before native replay. '
            'Run a bounded native smoke for this source only.'
        )
    high_gap = [
        (name, row)
        for name, row in summary.items()
        if gap(row) > base_gap and row['target_recall'] >= base_recall * 0.8
    ]
    if high_gap:
        name, row = max(high_gap, key=lambda item: gap(item[1]))
        return (
            f'{name} improves precision gap but loses recall.  Keep it as a '
            'teacher-head signal, not a replay source.'
        )
    return (
        'Precision-head plus recall-tail does not beat source_abs.  Do not run '
        'native replay; use source_abs/reserve0 as the retained target surface.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (gap(item[1]), item[1]['target_recall']),
        reverse=True,
    )
    lines = [
        '# M1262 Precision-Head Recall-Tail Source',
        '',
        'M1262 combines a learned CUB-target precision head with source_abs',
        'recall-tail fill, then checks target/harm separability before replay.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{gap(row):.4f} | {row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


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
        allowed = allowed_atoms(contrast)
        train_candidates = candidate_rows(train_examples, allowed, contrast)
        test_candidates = candidate_rows(test_examples, allowed, contrast)
        targets, harms = target_harm_by_examples(test_examples, allowed)
        info = evaluate_fold(
            harms=harms,
            stats=stats,
            targets=targets,
            test_rows=test_candidates,
            train_rows=train_candidates,
        )
        folds.append({
            'allowed_atom_count': len(allowed),
            'heldout_dataset': heldout,
            'query_count': len(test_examples),
            **info,
        })
    output_json = args.output_json or (
        args.output_root / 'm1262_precision_head_recall_tail_source.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1262_precision_head_recall_tail_source.md'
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
        'schema': 'm1262_precision_head_recall_tail_source_v1',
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
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
