#!/usr/bin/env python3
"""M1281 CUB-contrastive objective audit.

M1280 showed that direct multiplication of existing source signals does not
create a new target/harm frontier.  M1281 changes the objective: train separate
held-out target and CUB-harm predictors on the M1224 CUB-specific label
surface, then score candidate atoms by target probability minus harm
probability.

This is still an observability audit.  Native replay is only justified if this
creates a cleaner source than `source_abs`.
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


DEFAULT_OUTPUT_ROOT = Path('runs/m1281_cub_contrastive_objective_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit CUB-contrastive generated atom objective.',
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


def finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def relabeled(rows: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        copied = dict(row)
        copied['target'] = bool(row[label])
        out.append(copied)
    return out


def train_two_heads(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    names: list[str],
) -> tuple[list[float], list[float]]:
    target_model = train_model(relabeled(train_rows, 'target'), names)
    harm_model = train_model(relabeled(train_rows, 'harm'), names)
    target_prob = predict_prob(target_model, test_rows, names)
    harm_prob = predict_prob(harm_model, test_rows, names)
    return target_prob, harm_prob


def score_source(row: dict[str, Any], value: float, mode: str) -> float:
    source = score_rule(row, 'source_abs')
    signed = finite(row['features'].get('signed_sum'))
    if mode == 'contrast':
        return value
    if mode == 'contrast_positive':
        return value if value > 0.0 else 0.0
    if mode == 'contrast_x_source':
        return max(value, 0.0) * source
    if mode == 'contrast_x_signed':
        return max(value, 0.0) * max(signed, 0.0)
    if mode == 'contrast_x_signed_source':
        return max(value, 0.0) * source * math.log1p(max(signed, 0.0))
    raise ValueError(f'unknown mode: {mode}')


def selected_by_scores(
    rows: list[dict[str, Any]],
    scores: list[float],
    *,
    top_n: int,
) -> dict[str, list[int]]:
    kept = []
    kept_scores = []
    for row, score in zip(rows, scores, strict=True):
        if score <= 0.0:
            continue
        kept.append(row)
        kept_scores.append(score)
    return select_top_by_query(kept, kept_scores, top_n=top_n)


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


def evaluate_fold(
    *,
    heldout: str,
    names: list[str],
    test_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    target_prob, harm_prob = train_two_heads(train_rows, test_rows, names)
    targets, harms = target_harm_by_rows(test_rows)
    summaries = {}
    for top_n in (1, 3, 8):
        baseline_scores = [score_rule(row, 'source_abs') for row in test_rows]
        baseline = select_top_by_query(test_rows, baseline_scores, top_n=top_n)
        summaries[f'source_abs_top{top_n}'] = summarize_selection(
            f'source_abs_top{top_n}',
            baseline,
            harms=harms,
            targets=targets,
        )
    for harm_lambda in (0.25, 0.5, 1.0, 2.0, 4.0):
        contrast = [
            float(target) - harm_lambda * float(harm)
            for target, harm in zip(target_prob, harm_prob, strict=True)
        ]
        for mode in (
            'contrast',
            'contrast_positive',
            'contrast_x_source',
            'contrast_x_signed',
            'contrast_x_signed_source',
        ):
            scores = [
                score_source(row, value, mode)
                for row, value in zip(test_rows, contrast, strict=True)
            ]
            for top_n in (1, 3, 8):
                selected = selected_by_scores(test_rows, scores, top_n=top_n)
                name = f'{mode}_h{harm_lambda:g}_top{top_n}'
                summaries[name] = summarize_selection(
                    name,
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


def objective_score(row: dict[str, Any]) -> float:
    gap = finite(row['precision']) - finite(row['harm_precision'])
    return finite(row['target_recall']) * max(gap, 0.0)


def interpret(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    baseline = summary.get('source_abs_top3')
    if baseline is None:
        return 'Missing top3 source_abs baseline.'
    baseline_score = objective_score(baseline)
    baseline_gap = finite(baseline['precision']) - finite(
        baseline['harm_precision'],
    )
    best_name, best = max(
        summary.items(),
        key=lambda item: objective_score(item[1]),
    )
    best_gap = finite(best['precision']) - finite(best['harm_precision'])
    if best_name.startswith('source_abs'):
        return (
            'CUB-contrastive heads do not beat source_abs.  Do not replay; '
            'change the label/source construction.'
        )
    score_gain = objective_score(best) - baseline_score
    if score_gain <= 0.0:
        return (
            'Best CUB-contrastive source has no objective gain over source_abs.'
        )
    if score_gain < 0.005:
        return (
            'Best CUB-contrastive source only produces a tiny objective gain.  '
            'Do not replay; treat this as weak diagnostic signal.'
        )
    if best_gap <= baseline_gap:
        return 'Best CUB-contrastive source does not improve target/harm gap.'
    if finite(best['target_recall']) < 0.45:
        return (
            f'{best_name} is cleaner but too low-recall for replay.  Keep it '
            'as a teacher feature only.'
        )
    return (
        f'{best_name} improves the target/harm frontier.  It is eligible for '
        'a bounded hard-row native replay.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: objective_score(item[1]),
        reverse=True,
    )
    lines = [
        '# M1281 CUB-Contrastive Objective Audit',
        '',
        'M1281 trains separate CUB-target and CUB-harm heads, then audits',
        '`target_prob - lambda * harm_prob` source variants before replay.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Top Frontier',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows[:30]:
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
            f'{objective_score(row):.4f} |'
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
        fold = evaluate_fold(
            heldout=heldout,
            names=names,
            test_rows=test_candidates,
            train_rows=train_candidates,
        )
        fold.update({
            'allowed_atom_count': len(allowed),
            'test_candidate_count': len(test_candidates),
            'train_candidate_count': len(train_candidates),
        })
        folds.append(fold)
    output_json = args.output_json or (
        args.output_root / 'm1281_cub_contrastive_objective.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1281_cub_contrastive_objective.md'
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
        'schema': 'm1281_cub_contrastive_objective_v1',
        'summary': merge_summary(folds),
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
        'top_summary': dict(sorted(
            payload['summary'].items(),
            key=lambda item: objective_score(item[1]),
            reverse=True,
        )[:8]),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
