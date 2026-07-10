#!/usr/bin/env python3
"""M1277 clean-objective compiler smoke.

M1276 showed that the support-safe target surface is sparse and clean under
oracle labels.  M1277 tests whether a qrels-free candidate-row model can learn
that sparse variable-budget objective on held-out hard rows.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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


DEFAULT_OUTPUT_ROOT = Path('runs/m1277_clean_objective_compiler_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train clean-objective variable-budget compiler smoke.',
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
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for row in rows
        for name in row['features']
    })


def feature_matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.array([
        [finite(row['features'].get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def train_model(rows: list[dict[str, Any]], names: list[str]) -> Any:
    labels = np.array([int(row['target']) for row in rows], dtype=np.int64)
    if len(set(labels.tolist())) < 2:
        return int(labels[0]) if len(labels) else 0
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=2000,
            random_state=1277,
        ),
    )
    model.fit(feature_matrix(rows, names), labels)
    return model


def predict_prob(model: Any, rows: list[dict[str, Any]], names: list[str]) -> list[float]:
    if isinstance(model, int):
        return [float(model) for _row in rows]
    probabilities = model.predict_proba(feature_matrix(rows, names))
    classes = list(model[-1].classes_)
    if 1 not in classes:
        return [0.0 for _row in rows]
    index = classes.index(1)
    return [float(row[index]) for row in probabilities]


def threshold_candidates(probabilities: list[float]) -> list[float]:
    if not probabilities:
        return [1.1]
    unique = sorted(set(probabilities))
    thresholds = [1.1]
    if len(unique) <= 32:
        thresholds.extend(unique)
    else:
        for index in range(1, 32):
            offset = int(index * (len(unique) - 1) / 32)
            thresholds.append(unique[offset])
    return sorted(set(thresholds))


def selected_by_threshold(
    rows: list[dict[str, Any]],
    probabilities: list[float],
    *,
    max_per_query: int,
    threshold: float,
) -> dict[str, list[int]]:
    by_query: dict[str, list[tuple[float, int]]] = {}
    for row, probability in zip(rows, probabilities, strict=True):
        if probability < threshold:
            continue
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        by_query.setdefault(query_key, []).append((probability, int(row['atom_id'])))
    return {
        query_key: [
            atom_id for _probability, atom_id in sorted(
                values,
                key=lambda item: (-item[0], item[1]),
            )[:max_per_query]
        ]
        for query_key, values in by_query.items()
    }


def selected_source_abs(rows: list[dict[str, Any]], *, top_n: int) -> dict[str, list[int]]:
    scores = [score_rule(row, 'source_abs') for row in rows]
    return select_top_by_query(rows, scores, top_n=top_n)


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


def objective_score(row: dict[str, Any]) -> float:
    gap = float(row['precision']) - float(row['harm_precision'])
    return float(row['target_recall']) * max(gap, 0.0)


def choose_threshold(
    rows: list[dict[str, Any]],
    probabilities: list[float],
    *,
    harms: dict[str, set[int]],
    max_per_query: int,
    targets: dict[str, set[int]],
) -> tuple[float, dict[str, Any]]:
    best_threshold = 1.1
    best_summary = summarize_selection(
        'model_threshold',
        {},
        harms=harms,
        targets=targets,
    )
    for threshold in threshold_candidates(probabilities):
        selected = selected_by_threshold(
            rows,
            probabilities,
            max_per_query=max_per_query,
            threshold=threshold,
        )
        summary = summarize_selection(
            'model_threshold',
            selected,
            harms=harms,
            targets=targets,
        )
        if objective_score(summary) > objective_score(best_summary):
            best_threshold = threshold
            best_summary = summary
    return best_threshold, best_summary


def evaluate_fold(
    *,
    heldout: str,
    names: list[str],
    test_examples: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    train_examples: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    model = train_model(train_rows, names)
    train_targets, train_harms = target_harm_by_examples(train_examples, set())
    test_targets, test_harms = target_harm_by_rows(test_rows)
    train_targets, train_harms = target_harm_by_rows(train_rows)
    train_probs = predict_prob(model, train_rows, names)
    threshold, train_summary = choose_threshold(
        train_rows,
        train_probs,
        harms=train_harms,
        max_per_query=3,
        targets=train_targets,
    )
    test_probs = predict_prob(model, test_rows, names)
    model_selected = selected_by_threshold(
        test_rows,
        test_probs,
        max_per_query=3,
        threshold=threshold,
    )
    source_selected = selected_source_abs(test_rows, top_n=8)
    return {
        'heldout_dataset': heldout,
        'model_summary': summarize_selection(
            'model_variable_budget_top3',
            model_selected,
            harms=test_harms,
            targets=test_targets,
        ),
        'query_count': len(test_examples),
        'selected_count': sum(len(value) for value in model_selected.values()),
        'source_abs_summary': summarize_selection(
            'source_abs_top8',
            source_selected,
            harms=test_harms,
            targets=test_targets,
        ),
        'threshold': threshold,
        'train_summary': train_summary,
    }


def target_harm_by_rows(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    targets: dict[str, set[int]] = {}
    harms: dict[str, set[int]] = {}
    for row in rows:
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        targets.setdefault(query_key, set())
        harms.setdefault(query_key, set())
        if row['target']:
            targets[query_key].add(int(row['atom_id']))
        if row['harm']:
            harms[query_key].add(int(row['atom_id']))
    return targets, harms


def merge_summaries(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    totals = {
        'any_hit_count': 0.0,
        'harm_hit_count': 0.0,
        'harm_overlap_count': 0.0,
        'hit_count': 0.0,
        'pred_count': 0.0,
        'query_count': 0.0,
        'target_count': 0.0,
        'target_query_count': 0.0,
    }
    # Reconstruct enough aggregate counts from rate summaries.  This is only
    # for reporting; fold-level summaries remain authoritative.
    for row in rows:
        summary = row[key]
        query_count = float(summary['query_count'])
        pred_count = float(summary['mean_pred_count']) * query_count
        target_count = float(summary['mean_target_count']) * query_count
        totals['query_count'] += query_count
        totals['pred_count'] += pred_count
        totals['target_count'] += target_count
        totals['hit_count'] += float(summary['precision']) * pred_count
        totals['harm_overlap_count'] += (
            float(summary['harm_precision']) * pred_count
        )
        totals['any_hit_count'] += float(summary['any_hit_rate']) * query_count
        totals['harm_hit_count'] += float(summary['harm_query_rate']) * query_count
        totals['target_query_count'] += (
            float(summary['target_query_rate']) * query_count
        )
    return finalize_stats({'merged': totals})['merged']


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1277 Clean-Objective Compiler Smoke',
        '',
        'M1277 trains a qrels-free candidate-row model to predict the sparse',
        'clean target surface from M1276.  Selection is variable-budget with',
        'a train-fold threshold and max three atoms per query.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Macro',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['summary'].items():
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
    lines.extend([
        '',
        '## Folds',
        '',
        '| Heldout | Threshold | Selected | ModelRecall | ModelPrecision | ModelHarm | SourceRecall | SourcePrecision |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['folds']:
        model = row['model_summary']
        source = row['source_abs_summary']
        lines.append(
            f'| `{row["heldout_dataset"]}` | {row["threshold"]:.6f} | '
            f'{row["selected_count"]} | '
            f'{model["target_recall"]:.4f} | '
            f'{model["precision"]:.4f} | '
            f'{model["harm_precision"]:.4f} | '
            f'{source["target_recall"]:.4f} | '
            f'{source["precision"]:.4f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    model = payload['summary']['model_variable_budget_top3']
    source = payload['summary']['source_abs_top8']
    model_gap = model['precision'] - model['harm_precision']
    source_gap = source['precision'] - source['harm_precision']
    if model['target_recall'] < 0.50:
        return (
            'The compiler is too conservative and loses target coverage.  It '
            'is not ready for native replay.'
        )
    if model_gap <= source_gap:
        return (
            'The compiler does not improve target/harm gap over source_abs.  '
            'This feature/model shape should stop here.'
        )
    return (
        'The compiler improves target/harm gap with enough target coverage.  '
        'Run a bounded native replay using its selected atoms.'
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
    folds = []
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
        folds.append(evaluate_fold(
            heldout=heldout,
            names=names,
            test_examples=test_examples,
            test_rows=test_rows,
            train_examples=train_examples,
            train_rows=train_rows,
        ))
    summary = {
        'model_variable_budget_top3': merge_summaries(
            folds,
            'model_summary',
        ),
        'source_abs_top8': merge_summaries(folds, 'source_abs_summary'),
    }
    output_json = args.output_json or (
        args.output_root / 'm1277_clean_objective_compiler_smoke.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1277_clean_objective_compiler_smoke.md'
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
        'schema': 'm1277_clean_objective_compiler_smoke_v1',
        'summary': summary,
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
