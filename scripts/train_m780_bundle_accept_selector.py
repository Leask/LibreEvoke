#!/usr/bin/env python3
"""M780 bounded bundle accept-selector replay.

M779 showed that strict-positive two-coordinate bundles have a clean oracle
ceiling.  This script tests one deployable selector replay against that ceiling
and stops there: it trains only on strict-positive labels, uses only
inference-time bundle/native-damage features, and selects one bundle per query.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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

from audit_m764_rank_trace_feedback import (  # noqa: E402
    DEFAULT_TASKS,
    evaluate_selected,
)
from audit_m779_stable_bundle_oracle import (  # noqa: E402
    build_bundles,
    build_singles,
    load_surface,
    parse_surface,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


LABEL = 'query_strict_positive'
DAMAGE_FEATURES = (
    'cross_rate_at_100',
    'entropy_delta_at_100',
    'rr_min_delta_at_100',
    'tail_abs_share_at_100',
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
    parser.add_argument('--seed', type=int, default=7801)
    parser.add_argument('--top-singles', type=int, default=10)
    parser.add_argument('--max-bundles', type=int, default=32)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument(
        '--min-meaningful-utility',
        type=float,
        default=5.0e-5,
    )
    parser.add_argument('--title', default='M780 Bundle Accept Selector')
    return parser.parse_args()


def bundle_features(row: dict[str, Any]) -> dict[str, float]:
    dims = [float(value) for value in row.get('dims', [])]
    directions = [float(value) for value in row.get('directions', [])]
    scales = [float(value) for value in row.get('scales', [])]
    features = {
        'accepted_train_count': float(row.get('accepted_train_count', 0.0)),
        'best_train_count': float(row.get('best_train_count', 0.0)),
        'bundle_size': float(row.get('bundle_size', len(dims))),
        'dim_0': dims[0] if len(dims) > 0 else -1.0,
        'dim_1': dims[1] if len(dims) > 1 else -1.0,
        'direction_0': directions[0] if len(directions) > 0 else 0.0,
        'direction_1': directions[1] if len(directions) > 1 else 0.0,
        'scale_0': scales[0] if len(scales) > 0 else 0.0,
        'scale_1': scales[1] if len(scales) > 1 else 0.0,
        'total_scale': float(row.get('total_scale', 0.0)),
    }
    for name in DAMAGE_FEATURES:
        features[name] = float(row.get(name, 0.0))
    return features


def rows_with_features(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            'features': bundle_features(row),
            'key': (str(row['task']), str(row['query_id'])),
            'label': bool(row.get(LABEL, False)),
            'row': row,
        }
        for row in rows
    ]


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({name for row in rows for name in row['features']})


def matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.asarray(
        [
            [row['features'].get(name, np.nan) for name in names]
            for row in rows
        ],
        dtype=np.float32,
    )


def labels(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(row['label']) for row in rows], dtype=np.int64)


def models(seed: int) -> dict[str, Any]:
    return {
        'hgb': HistGradientBoostingClassifier(
            l2_regularization=0.25,
            learning_rate=0.03,
            max_iter=120,
            max_leaf_nodes=8,
            min_samples_leaf=24,
            random_state=seed,
        ),
        'logistic': make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                C=0.3,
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
    if len(values) <= 96:
        return values
    quantiles = np.linspace(0.50, 0.9975, 96)
    return sorted({float(np.quantile(scores, q)) for q in quantiles})


def selected_by_scores(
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
        key = row['key']
        if key not in best_scores or score > best_scores[key]:
            best_scores[key] = score
            selected[key] = row['row']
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
        rows = surface['feature_rows'][split]
        selected = selected_by_scores(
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
            row['applied_queries']
            for row in results.values()
        ])),
        'mean_delta': {
            metric: float(np.mean([
                row['delta'][metric]
                for row in results.values()
            ]))
            for metric in next(iter(results.values()))['delta']
        },
        'mean_utility': float(np.mean(utilities)),
        'min_utility': float(np.min(utilities)),
        'surface_results': results,
        'threshold': float(threshold),
    }


def train_and_score(
    *,
    args: argparse.Namespace,
    names: list[str],
    model_name: str,
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    train_rows = [
        row
        for surface in surfaces
        for row in surface['feature_rows'][args.train_split]
    ]
    y_train = labels(train_rows)
    if len(set(y_train.tolist())) < 2:
        raise ValueError('M780 needs both positive and negative train labels')
    model = models(args.seed)[model_name]
    model.fit(matrix(train_rows, names), y_train)
    dev_scores = {
        surface['name']: predict_positive(
            model,
            matrix(surface['feature_rows'][args.train_split], names),
        )
        for surface in surfaces
    }
    test_scores = {
        surface['name']: predict_positive(
            model,
            matrix(surface['feature_rows'][args.eval_split], names),
        )
        for surface in surfaces
    }
    thresholds = candidate_thresholds(np.concatenate(list(dev_scores.values())))
    dev_rows = [
        evaluate_threshold(
            scores_by_surface=dev_scores,
            split=args.train_split,
            surfaces=surfaces,
            threshold=threshold,
        )
        for threshold in thresholds
    ]
    clean_dev = [
        row for row in dev_rows
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    ranked = clean_dev or dev_rows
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
        'test': test,
    }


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
            'M780 found no clean trained bundle selector. Stop this selector '
            'route instead of iterating more thresholds or labels.'
        )
    best = max(passing, key=lambda row: row['test']['mean_utility'])
    if float(best['test']['mean_utility']) <= min_meaningful_utility:
        return (
            'M780 selector is safe but diagnostic-scale only. Keep M779 as an '
            'oracle signal and stop bundle selector replay.'
        )
    return (
        'M780 found a clean trained bundle selector worth one broader native '
        'shared15 replay.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M780 is a bounded selector replay for the M779 stable bundle oracle.',
        'It trains only on strict-positive labels and chooses at most one',
        'bundle per query by model score.',
        '',
        '## Test Results',
        '',
        '| Model | Gate | Clean | Applied | dMAP | dNDCG | dMRR | dCUB | '
        'dO@100 | Utility | Negative Surfaces |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | --- |',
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
            '| {model} | {gate} | {clean} | {applied:.1f} | {dmap} | '
            '{dndcg} | {dmrr} | {dcub} | {doverlap} | '
            '{utility:+.6f} | {negative} |'.format(
                model=row['model'],
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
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
    path.write_text('\n'.join(lines))


def run(args: argparse.Namespace) -> dict[str, Any]:
    first_surface = parse_surface(args.surface[0])
    source_rows = iter_jsonl(first_surface['scale_rows'])
    singles = build_singles(source_rows, args.top_singles)
    bundles = build_bundles(
        singles,
        max_bundles=args.max_bundles,
        max_total_scale=args.max_total_scale,
    )
    surfaces = [
        load_surface(args=args, bundles=bundles, surface=parse_surface(raw))
        for raw in args.surface
    ]
    for surface in surfaces:
        surface['feature_rows'] = {
            split: rows_with_features(surface['rows'][split])
            for split in (args.train_split, args.eval_split)
        }
    train_rows = [
        row
        for surface in surfaces
        for row in surface['feature_rows'][args.train_split]
    ]
    names = feature_names(train_rows)
    candidates = [
        train_and_score(
            args=args,
            names=names,
            model_name=model_name,
            surfaces=surfaces,
        )
        for model_name in ('logistic', 'hgb')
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
        'bundles': bundles,
        'candidates': candidates,
        'config': {
            'features': names,
            'label': LABEL,
            'max_bundles': args.max_bundles,
            'max_total_scale': args.max_total_scale,
            'min_meaningful_utility': args.min_meaningful_utility,
            'surfaces': [
                {
                    'name': parse_surface(raw)['name'],
                    'raw': raw,
                }
                for raw in args.surface
            ],
            'top_singles': args.top_singles,
        },
        'schema': 'm780_bundle_accept_selector_v1',
        'singles': singles,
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
