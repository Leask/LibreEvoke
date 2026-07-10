#!/usr/bin/env python3
"""M1280 objective/source construction audit.

M1279 showed that post-hoc support fill can restore CUB but still harms top
rank ordering.  M1280 tests the next question before native replay: can the
retained positive signals be composed into a cleaner qrels-free source?

Signals under test:

* CUB-specific target/harm labels from M1224
* query-time signed/source deltas from M1251
* clean sparse compiler probabilities from M1277

This script is an observability audit only.  It should precede any replay or
larger training run.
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
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1280_objective_source_construction_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit objective/source construction for generated atoms.',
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
    parser.add_argument('--max-per-query', type=int, default=8)
    return parser.parse_args()


def finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def positive_signed(row: dict[str, Any]) -> float:
    signed_sum = finite(row['features'].get('signed_sum'))
    if signed_sum <= 0.0:
        return 0.0
    return signed_sum


def score_rows(
    rows: list[dict[str, Any]],
    probabilities: list[float],
    *,
    mode: str,
) -> tuple[list[dict[str, Any]], list[float]]:
    kept = []
    scores = []
    for row, probability in zip(rows, probabilities, strict=True):
        abs_sum = finite(row['features'].get('abs_sum'))
        signed = positive_signed(row)
        contrast = max(finite(row['features'].get('contrast_abs')), 0.0)
        prob = max(float(probability), 0.0)
        if mode == 'source_abs':
            score = score_rule(row, 'source_abs')
        elif mode == 'signed_positive':
            score = abs_sum if signed > 0.0 else 0.0
        elif mode == 'model_prob':
            score = prob
        elif mode == 'model_x_source':
            score = prob * abs_sum
        elif mode == 'model_x_signed':
            score = prob * signed
        elif mode == 'model_x_signed_source':
            score = prob * abs_sum * math.log1p(signed)
        elif mode == 'model_x_prior_signed':
            score = prob * math.log1p(contrast) * math.log1p(signed)
        else:
            raise ValueError(f'unknown mode: {mode}')
        if score <= 0.0:
            continue
        kept.append(row)
        scores.append(score)
    return kept, scores


def selected_for_mode(
    rows: list[dict[str, Any]],
    probabilities: list[float],
    *,
    mode: str,
    top_n: int,
) -> dict[str, list[int]]:
    kept, scores = score_rows(rows, probabilities, mode=mode)
    return select_top_by_query(kept, scores, top_n=top_n)


def summarize_selection(
    name: str,
    selected: dict[str, list[int]],
    *,
    harms: dict[str, set[int]],
    targets: dict[str, set[int]],
) -> dict[str, Any]:
    stats: dict[str, dict[str, float]] = {}
    for query_key, target in targets.items():
        update_stats(
            stats,
            name=name,
            pred=selected.get(query_key, []),
            target=target,
            harm=harms.get(query_key, set()),
        )
    return finalize_stats(stats)[name]


def fold_source_rows(
    *,
    heldout: str,
    names: list[str],
    test_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    top_n: int,
) -> dict[str, Any]:
    model = train_model(train_rows, names)
    probabilities = predict_prob(model, test_rows, names)
    targets, harms = target_harm_by_rows(test_rows)
    summaries = {}
    for mode in (
        'source_abs',
        'signed_positive',
        'model_prob',
        'model_x_source',
        'model_x_signed',
        'model_x_signed_source',
        'model_x_prior_signed',
    ):
        selected = selected_for_mode(
            test_rows,
            probabilities,
            mode=mode,
            top_n=top_n,
        )
        summaries[f'{mode}_top{top_n}'] = summarize_selection(
            f'{mode}_top{top_n}',
            selected,
            harms=harms,
            targets=targets,
        )
    return {
        'heldout_dataset': heldout,
        'query_count': len(targets),
        'summaries': summaries,
    }


def merge_summary(folds: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, dict[str, float]] = {}
    for fold in folds:
        for name, summary in fold['summaries'].items():
            row = totals.setdefault(name, {
                'any_hit_count': 0.0,
                'harm_hit_count': 0.0,
                'harm_overlap_count': 0.0,
                'hit_count': 0.0,
                'pred_count': 0.0,
                'query_count': 0.0,
                'target_count': 0.0,
                'target_query_count': 0.0,
            })
            query_count = finite(summary['query_count'])
            pred_count = finite(summary['mean_pred_count']) * query_count
            target_count = finite(summary['mean_target_count']) * query_count
            row['any_hit_count'] += finite(summary['any_hit_rate']) * query_count
            row['harm_hit_count'] += finite(summary['harm_query_rate']) * query_count
            row['harm_overlap_count'] += (
                finite(summary['harm_precision']) * pred_count
            )
            row['hit_count'] += finite(summary['target_recall']) * target_count
            row['pred_count'] += pred_count
            row['query_count'] += query_count
            row['target_count'] += target_count
            row['target_query_count'] += (
                finite(summary['target_query_rate']) * query_count
            )
    return finalize_stats(totals)


def source_score(summary: dict[str, Any]) -> float:
    gap = finite(summary['precision']) - finite(summary['harm_precision'])
    return finite(summary['target_recall']) * max(gap, 0.0)


def interpret(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    baseline_name = f'source_abs_top{payload["top_n"]}'
    baseline = summary.get(baseline_name)
    if not baseline:
        return 'Missing source_abs baseline.'
    baseline_gap = finite(baseline['precision']) - finite(
        baseline['harm_precision'],
    )
    best_name, best = max(
        summary.items(),
        key=lambda item: source_score(item[1]),
    )
    best_gap = finite(best['precision']) - finite(best['harm_precision'])
    if best_name == baseline_name:
        return (
            'No composed source beats source_abs on the objective frontier.  '
            'Do not replay; change the source construction.'
        )
    if best_gap <= baseline_gap:
        return (
            'The best composed source does not improve target/harm gap over '
            'source_abs.  Do not replay this construction.'
        )
    if finite(best['target_recall']) < 0.45:
        return (
            'The best composed source is cleaner but loses too much target '
            'recall.  Keep it as a teacher ingredient only.'
        )
    return (
        f'{best_name} improves the target/harm frontier enough for a bounded '
        'hard-row native replay, but not for full shared15 promotion yet.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: source_score(item[1]),
        reverse=True,
    )
    lines = [
        '# M1280 Objective Source Construction Audit',
        '',
        'M1280 composes CUB-specific labels, signed query-time deltas, and',
        'M1277 clean-compiler probabilities before any native replay.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Top N: `{payload["top_n"]}`',
        '',
        '## Source Frontier',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        gap = finite(row['precision']) - finite(row['harm_precision'])
        lines.append(
            f'| `{name}` | '
            f'{row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | '
            f'{row["harm_precision"]:.4f} | '
            f'{gap:.4f} | '
            f'{row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | '
            f'{row["mean_pred_count"]:.3f} | '
            f'{source_score(row):.4f} |'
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
    folds = []
    for heldout in datasets:
        train_sets = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row
            for dataset_row in train_sets
            for row in dataset_row['atom_rows']
        ]
        train_examples = [
            row
            for dataset_row in train_sets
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
        names = feature_names(train_candidates + test_candidates)
        fold = fold_source_rows(
            heldout=heldout,
            names=names,
            test_rows=test_candidates,
            train_rows=train_candidates,
            top_n=args.max_per_query,
        )
        fold.update({
            'allowed_atom_count': len(allowed),
            'test_candidate_count': len(test_candidates),
            'train_candidate_count': len(train_candidates),
        })
        folds.append(fold)
    output_json = args.output_json or (
        args.output_root / 'm1280_objective_source_construction.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1280_objective_source_construction.md'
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
        'schema': 'm1280_objective_source_construction_v1',
        'summary': merge_summary(folds),
        'top_n': args.max_per_query,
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
