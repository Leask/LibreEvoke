#!/usr/bin/env python3
"""M796 selector for M794 generated query-local bundles.

M795 showed that strict-positive oracle rows exist in the M794 generated
bundle pool.  M796 tests whether a small global selector can recover part of
that signal using only query-time observable bundle/native-trace features.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from audit_m764_rank_trace_feedback import evaluate_selected  # noqa: E402
from audit_m794_context_bundle_proposal_generator import (  # noqa: E402
    build_query_bundles,
    evaluate_generated_bundles,
    load_scale_rows,
    parse_surface,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import SCORE_NAMES  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


LABEL = 'query_strict_positive'

FEATURES = (
    'accepted_train_count',
    'best_train_count',
    'bundle_size',
    'cross_rate_at_100',
    'entropy_delta_at_100',
    'generator_score',
    'rr_min_delta_at_100',
    'tail_abs_share_at_100',
    'total_scale',
    'trace_mean_abs_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--surface',
        action='append',
        required=True,
        help='name,scale_rows,query_rows',
    )
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=7961)
    parser.add_argument('--local-single-count', type=int, default=5)
    parser.add_argument('--max-bundles-per-query', type=int, default=8)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--min-overlap-100', type=float, default=1.0)
    parser.add_argument('--min-overlap-128', type=float, default=0.99)
    parser.add_argument('--min-overlap-256', type=float, default=0.99)
    parser.add_argument('--min-margin-delta-100', type=float, default=-0.001)
    parser.add_argument('--score-name', action='append', choices=SCORE_NAMES)
    parser.add_argument(
        '--min-meaningful-utility',
        type=float,
        default=5.0e-5,
    )
    parser.add_argument(
        '--title',
        default='M796 Generated Bundle Selector',
    )
    return parser.parse_args()


def safe_float(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(result):
        return 0.0
    return result


def matrix(rows: list[dict[str, Any]], features: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [[safe_float(row.get(feature)) for feature in features] for row in rows],
        dtype=np.float32,
    )


def labels(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([
        int(bool(row.get(LABEL, False))) for row in rows
    ], dtype=np.int64)


def models(seed: int) -> dict[str, Any]:
    return {
        'hgb': HistGradientBoostingClassifier(
            l2_regularization=0.5,
            learning_rate=0.03,
            max_iter=160,
            max_leaf_nodes=8,
            min_samples_leaf=32,
            random_state=seed,
        ),
        'logistic': make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                C=0.2,
                class_weight='balanced',
                max_iter=1000,
                random_state=seed,
            ),
        ),
    }


def predict_positive(model: Any, x_data: np.ndarray) -> np.ndarray:
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(x_data)[:, 1]
    return model.decision_function(x_data)


def candidate_thresholds(scores: np.ndarray) -> list[float]:
    values = sorted({float(value) for value in scores})
    if not values:
        return [1.0]
    if len(values) <= 160:
        return values
    quantiles = np.linspace(0.50, 0.9975, 160)
    return sorted({float(np.quantile(scores, q)) for q in quantiles})


def select_by_scores(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
    threshold: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    best_scores: dict[tuple[str, str], float] = {}
    for row, score in zip(rows, scores, strict=True):
        score = float(score)
        if score < threshold:
            continue
        key = (str(row['task']), str(row['query_id']))
        if key not in best_scores or score > best_scores[key]:
            best_scores[key] = score
            selected[key] = row
    return selected


def evaluate_threshold(
    *,
    scores_by_surface: dict[str, np.ndarray],
    split: str,
    surfaces: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        rows = surface['rows'][split]
        selected = select_by_scores(
            rows,
            scores_by_surface[surface['name']],
            threshold,
        )
        results[surface['name']] = evaluate_selected(
            query_rows=surface['query_rows'],
            selected=selected,
            split=split,
        )
    utilities = [float(row['utility']) for row in results.values()]
    return {
        'all_gate': all(bool(row['gate']) for row in results.values()),
        'all_no_negative_tasks': all(
            not row['negative_tasks']
            for row in results.values()
        ),
        'mean_applied': float(np.mean([
            row['applied_queries'] for row in results.values()
        ])),
        'mean_delta': {
            metric: float(np.mean([
                row['delta'][metric] for row in results.values()
            ]))
            for metric in next(iter(results.values()))['delta']
        },
        'mean_utility': float(np.mean(utilities)),
        'min_utility': float(np.min(utilities)),
        'surface_results': results,
        'threshold': float(threshold),
    }


def load_surface_rows(
    *,
    args: argparse.Namespace,
    score_name: str,
    surface: dict[str, Any],
) -> dict[str, Any]:
    scale_rows = load_scale_rows(surface['scale_rows'])
    query_rows = query_metric_rows(iter_jsonl(surface['query_rows']))
    bundles = build_query_bundles(
        scale_rows,
        args=args,
        score_name=score_name,
    )
    rows = evaluate_generated_bundles(
        args=args,
        bundles_by_query=bundles,
        query_rows=query_rows,
        surface_name=surface['name'],
    )
    return {
        **surface,
        'bundle_count': sum(len(value) for value in bundles.values()),
        'query_rows': query_rows,
        'rows': rows,
    }


def train_and_score(
    *,
    args: argparse.Namespace,
    model_name: str,
    score_name: str,
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    train_rows = [
        row
        for surface in surfaces
        for row in surface['rows'][args.train_split]
    ]
    y_train = labels(train_rows)
    if len(set(y_train.tolist())) < 2:
        raise ValueError('M796 needs positive and negative train labels')
    model = models(args.seed)[model_name]
    model.fit(matrix(train_rows, FEATURES), y_train)
    dev_scores = {
        surface['name']: predict_positive(
            model,
            matrix(surface['rows'][args.train_split], FEATURES),
        )
        for surface in surfaces
    }
    test_scores = {
        surface['name']: predict_positive(
            model,
            matrix(surface['rows'][args.eval_split], FEATURES),
        )
        for surface in surfaces
    }
    thresholds = candidate_thresholds(np.concatenate(list(dev_scores.values())))
    dev_results = [
        evaluate_threshold(
            scores_by_surface=dev_scores,
            split=args.train_split,
            surfaces=surfaces,
            threshold=threshold,
        )
        for threshold in thresholds
    ]
    clean_dev = [
        row for row in dev_results
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    ranked = clean_dev or dev_results
    ranked.sort(
        key=lambda row: (
            row['all_gate'],
            row['all_no_negative_tasks'],
            row['min_utility'],
            row['mean_utility'],
            row['mean_applied'],
        ),
        reverse=True,
    )
    best_dev = ranked[0]
    test = evaluate_threshold(
        scores_by_surface=test_scores,
        split=args.eval_split,
        surfaces=surfaces,
        threshold=float(best_dev['threshold']),
    )
    return {
        'dev': best_dev,
        'model': model_name,
        'score_name': score_name,
        'test': test,
    }


def run_score_name(
    *,
    args: argparse.Namespace,
    score_name: str,
    surface_specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    surfaces = [
        load_surface_rows(
            args=args,
            score_name=score_name,
            surface=surface,
        )
        for surface in surface_specs
    ]
    return [
        train_and_score(
            args=args,
            model_name=model_name,
            score_name=score_name,
            surfaces=surfaces,
        )
        for model_name in ('logistic', 'hgb')
    ]


def make_decision(
    *,
    candidates: list[dict[str, Any]],
    min_meaningful_utility: float,
) -> str:
    passing = [
        row for row in candidates
        if row['test']['all_gate'] and row['test']['all_no_negative_tasks']
    ]
    if not passing:
        return (
            'M796 found no clean generated-bundle selector. M795 oracle '
            'signal is not recoverable by the current observable features.'
        )
    best = max(passing, key=lambda row: row['test']['mean_utility'])
    if float(best['test']['mean_utility']) < min_meaningful_utility:
        return (
            'M796 is clean but too small. Keep M795 as oracle evidence, but '
            'do not promote this selector.'
        )
    return (
        'M796 found a clean generated-bundle selector worth broader replay.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M796 trains a bounded selector over M794 query-local generated',
        'bundles.  Features are limited to bundle metadata and native',
        'candidate-vs-baseline trace signals available before qrels scoring.',
        '',
        '## Test Results',
        '',
        '| Score | Model | Gate | Clean | Applied | dMAP | dNDCG | dRecall | '
        'dMRR | dCUB | dO@100 | Utility | Negative Surfaces |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | --- |',
    ]
    for row in payload['candidates']:
        test = row['test']
        delta = test['mean_delta']
        negative = []
        for surface, result in test['surface_results'].items():
            if result['negative_tasks']:
                tasks = ','.join(result['negative_tasks'])
                negative.append(f'{surface}:{tasks}')
        lines.append(
            '| {score} | {model} | {gate} | {clean} | {applied:.1f} | '
            '{dmap} | {dndcg} | {drecall} | {dmrr} | {dcub} | '
            '{doverlap} | {utility:+.6f} | {negative} |'.format(
                score=row['score_name'],
                model=row['model'],
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                drecall=fmt(float(delta['recall_at_100'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                doverlap=fmt(float(delta['dense_overlap_at_100'])),
                utility=float(test['mean_utility']),
                negative='; '.join(negative) or 'None',
            )
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    surface_specs = [parse_surface(raw) for raw in args.surface]
    score_names = args.score_name or [
        'score_mean_margin',
        'margin_bundle',
        'conservative_margin',
    ]
    candidates = [
        candidate
        for score_name in score_names
        for candidate in run_score_name(
            args=args,
            score_name=score_name,
            surface_specs=surface_specs,
        )
    ]
    candidates.sort(
        key=lambda row: (
            row['test']['all_gate'],
            row['test']['all_no_negative_tasks'],
            row['test']['mean_utility'],
        ),
        reverse=True,
    )
    payload = {
        'candidates': candidates,
        'config': {
            'features': list(FEATURES),
            'label': LABEL,
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm796_generated_bundle_selector_v1',
    }
    payload['decision'] = make_decision(
        candidates=candidates,
        min_meaningful_utility=args.min_meaningful_utility,
    )
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
