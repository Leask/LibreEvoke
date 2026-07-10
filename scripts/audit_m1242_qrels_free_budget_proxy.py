#!/usr/bin/env python3
"""M1242 qrels-free source score-curve budget proxy.

M1241 showed that oracle variable budgets are valuable.  M1242 tests whether
the source score curve itself contains a deployable budget signal.  No qrels or
teacher counts are used to choose budgets.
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
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import target_harm_by_examples
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1242_qrels_free_budget_proxy_v1')
RELATIVE_THRESHOLDS = (0.90, 0.75, 0.50, 0.25, 0.10)
MASS_THRESHOLDS = (0.50, 0.65, 0.75, 0.90)
MAX_BUDGET = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit qrels-free source score-curve budget proxy.',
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


def ranked_by_query(
    rows: list[dict[str, Any]],
) -> dict[str, list[tuple[float, int]]]:
    grouped: dict[str, list[tuple[float, int]]] = {}
    scores = [score_rule(row, 'source_abs') for row in rows]
    for row, score in zip(rows, scores, strict=True):
        grouped.setdefault(query_key(row), []).append(
            (float(score), int(row['atom_id'])),
        )
    return {
        key: sorted(values, key=lambda item: (-item[0], item[1]))
        for key, values in grouped.items()
    }


def fixed_policy(
    ranked: dict[str, list[tuple[float, int]]],
    *,
    budget: int,
) -> dict[str, list[int]]:
    return {
        key: [atom_id for _score, atom_id in values[:budget]]
        for key, values in ranked.items()
    }


def relative_policy(
    ranked: dict[str, list[tuple[float, int]]],
    *,
    ratio: float,
) -> dict[str, list[int]]:
    selected = {}
    for key, values in ranked.items():
        positive = [(score, atom_id) for score, atom_id in values if score > 0.0]
        if not positive:
            selected[key] = []
            continue
        threshold = positive[0][0] * ratio
        picked = [
            atom_id
            for score, atom_id in positive[:MAX_BUDGET]
            if score >= threshold
        ]
        selected[key] = picked
    return selected


def mass_policy(
    ranked: dict[str, list[tuple[float, int]]],
    *,
    ratio: float,
) -> dict[str, list[int]]:
    selected = {}
    for key, values in ranked.items():
        positive = [(score, atom_id) for score, atom_id in values if score > 0.0]
        total = sum(score for score, _atom_id in positive[:MAX_BUDGET])
        if total <= 0.0:
            selected[key] = []
            continue
        picked = []
        cumulative = 0.0
        for score, atom_id in positive[:MAX_BUDGET]:
            picked.append(atom_id)
            cumulative += score
            if cumulative >= ratio * total:
                break
        selected[key] = picked
    return selected


def elbow_policy(
    ranked: dict[str, list[tuple[float, int]]],
    *,
    mode: str,
) -> dict[str, list[int]]:
    selected = {}
    for key, values in ranked.items():
        positive = [(score, atom_id) for score, atom_id in values if score > 0.0]
        top = positive[:MAX_BUDGET]
        if not top:
            selected[key] = []
            continue
        if len(top) == 1:
            selected[key] = [top[0][1]]
            continue
        best_idx = 1
        best_value = -math.inf
        for idx in range(1, len(top)):
            prev_score = top[idx - 1][0]
            next_score = top[idx][0]
            if mode == 'abs_drop':
                value = prev_score - next_score
            elif mode == 'ratio_drop':
                value = 1.0 - (next_score / max(prev_score, 1.0e-12))
            else:
                raise ValueError(f'unknown elbow mode: {mode}')
            if value > best_value:
                best_value = value
                best_idx = idx
        selected[key] = [atom_id for _score, atom_id in top[:best_idx]]
    return selected


def update_policy_stats(
    *,
    harms: dict[str, set[int]],
    name: str,
    selected: dict[str, list[int]],
    stats: dict[str, dict[str, float]],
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


def evaluate_policies(
    rows: list[dict[str, Any]],
    *,
    harms: dict[str, set[int]],
    stats: dict[str, dict[str, float]],
    targets: dict[str, set[int]],
) -> None:
    ranked = ranked_by_query(rows)
    for budget in (4, 6, 8, 12, 16):
        update_policy_stats(
            harms=harms,
            name=f'fixed_top{budget}',
            selected=fixed_policy(ranked, budget=budget),
            stats=stats,
            targets=targets,
        )
    for ratio in RELATIVE_THRESHOLDS:
        update_policy_stats(
            harms=harms,
            name=f'rel_{ratio:.2f}',
            selected=relative_policy(ranked, ratio=ratio),
            stats=stats,
            targets=targets,
        )
    for ratio in MASS_THRESHOLDS:
        update_policy_stats(
            harms=harms,
            name=f'mass_{ratio:.2f}',
            selected=mass_policy(ranked, ratio=ratio),
            stats=stats,
            targets=targets,
        )
    for mode in ('abs_drop', 'ratio_drop'):
        update_policy_stats(
            harms=harms,
            name=f'elbow_{mode}',
            selected=elbow_policy(ranked, mode=mode),
            stats=stats,
            targets=targets,
        )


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
        '# M1242 Qrels-Free Budget Proxy',
        '',
        'M1242 tests whether source score curves can choose a variable atom',
        'budget without qrels or teacher counts.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | {row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | {row["harm_precision"]:.4f} | '
            f'{gap:.4f} | {row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | {row["mean_pred_count"]:.3f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    baseline = payload['summary'].get('fixed_top8', {})
    base_gap = (
        float(baseline.get('precision', 0.0))
        - float(baseline.get('harm_precision', 0.0))
    )
    base_recall = float(baseline.get('target_recall', 0.0))
    best_name = ''
    best_gap_gain = 0.0
    best_recall = 0.0
    for name, row in payload['summary'].items():
        if name.startswith('fixed_'):
            continue
        gap = float(row['precision']) - float(row['harm_precision'])
        recall = float(row['target_recall'])
        gap_gain = gap - base_gap
        if gap_gain > best_gap_gain and recall >= base_recall - 0.05:
            best_gap_gain = gap_gain
            best_recall = recall
            best_name = name
    if best_name:
        return (
            f'{best_name} recovers a useful qrels-free budget signal.  This '
            'can be promoted to native replay smoke.'
        )
    return (
        'The score curve does not expose enough qrels-free budget signal.  The '
        'oracle gap from M1241 likely requires a learned query-budget model or '
        'a different proposal source.'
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
        label_allowed = allowed_atoms(contrast)
        rows = candidate_rows(test_examples, label_allowed, contrast)
        targets, harms = target_harm_by_examples(test_examples, label_allowed)
        evaluate_policies(
            rows,
            harms=harms,
            stats=stats,
            targets=targets,
        )
        folds.append({
            'candidate_count': len(rows),
            'heldout_dataset': heldout,
            'label_allowed_atom_count': len(label_allowed),
            'query_count': len(test_examples),
        })
    output_json = args.output_json or (
        args.output_root / 'm1242_qrels_free_budget_proxy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1242_qrels_free_budget_proxy.md'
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
        'schema': 'm1242_qrels_free_budget_proxy_v1',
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
