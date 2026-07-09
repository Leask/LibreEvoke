#!/usr/bin/env python3
"""M772 global accept-selector smoke for M758 proposal rows."""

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
    TRACE_FEATURES,
    build_trace_rows,
    evaluate_selected,
)
from audit_m770_proposal_quality import (  # noqa: E402
    CONTEXT_FEATURES,
    metric_deltas,
    row_label,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


METRIC_DELTA_FEATURES = (
    'delta_candidate_upper_bound',
    'delta_dense_overlap_at_100',
    'delta_map_at_100',
    'delta_mrr_at_20',
    'delta_ndcg_at_10',
    'delta_recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy-json', required=True, type=Path)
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
    parser.add_argument('--seed', type=int, default=7721)
    parser.add_argument('--title', default='M772 Accept Selector Smoke')
    return parser.parse_args()


def parse_surface(raw: str) -> dict[str, Any]:
    parts = raw.split(',', 2)
    if len(parts) != 3:
        raise ValueError(f'bad --surface, expected name,scale,query: {raw}')
    name, scale_rows, query_rows = parts
    return {
        'name': name,
        'query_rows': Path(query_rows),
        'scale_rows': Path(scale_rows),
    }


def numeric_features(row: dict[str, Any], trace: dict[str, float]) -> dict[str, float]:
    features = {}
    for feature in CONTEXT_FEATURES:
        value = row.get(feature)
        if value is None:
            continue
        features[feature] = float(value)
    for feature in TRACE_FEATURES:
        features[feature] = float(trace[feature])
    features['direction'] = float(row['direction'])
    features['dim'] = float(row['dim'])
    return features


def load_surface(
    *,
    args: argparse.Namespace,
    policy_payload: dict[str, Any],
    surface: dict[str, Any],
) -> dict[str, Any]:
    scale_rows = iter_jsonl(surface['scale_rows'])
    query_rows = query_metric_rows(iter_jsonl(surface['query_rows']))
    rows_by_split = {}
    selected_by_split = {}
    for split in (args.train_split, args.eval_split):
        selected, trace_rows = build_trace_rows(
            args=args,
            policy_payload=policy_payload,
            scale_rows=scale_rows,
            split=split,
        )
        rows = []
        for key, row in selected.items():
            task, query_id = key
            baseline = query_rows[(task, query_id, split, 'm549_frozen')]
            delta = metric_deltas(row, baseline)
            features = numeric_features(row, trace_rows[key])
            labels = row_label(delta)
            rows.append({
                'delta': delta,
                'features': features,
                'key': key,
                'labels': labels,
                'row': row,
                'split': split,
                'surface': surface['name'],
                'task': task,
            })
        rows_by_split[split] = rows
        selected_by_split[split] = selected
    return {
        **surface,
        'query_rows': query_rows,
        'rows': rows_by_split,
        'selected': selected_by_split,
    }


def feature_names(rows: list[dict[str, Any]]) -> list[str]:
    names = sorted({name for row in rows for name in row['features']})
    return names


def matrix(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.asarray(
        [
            [row['features'].get(name, np.nan) for name in names]
            for row in rows
        ],
        dtype=np.float32,
    )


def labels(rows: list[dict[str, Any]], label: str) -> np.ndarray:
    return np.asarray([int(bool(row['labels'][label])) for row in rows])


def models(seed: int) -> dict[str, Any]:
    return {
        'hgb': HistGradientBoostingClassifier(
            l2_regularization=0.1,
            learning_rate=0.04,
            max_iter=80,
            max_leaf_nodes=8,
            min_samples_leaf=20,
            random_state=seed,
        ),
        'logistic': make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                C=0.5,
                class_weight='balanced',
                max_iter=1000,
                random_state=seed,
            ),
        ),
    }


def predict_positive(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def candidate_thresholds(scores: np.ndarray) -> list[float]:
    values = sorted({float(value) for value in scores})
    if not values:
        return [1.0]
    if len(values) <= 64:
        return values
    quantiles = np.linspace(0.5, 0.99, 64)
    return sorted({float(np.quantile(scores, q)) for q in quantiles})


def selected_by_scores(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
    threshold: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    output = {}
    for row, score in zip(rows, scores, strict=True):
        if float(score) >= threshold:
            output[row['key']] = row['row']
    return output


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
        'threshold': threshold,
    }


def train_and_score(
    *,
    args: argparse.Namespace,
    feature_names_: list[str],
    label: str,
    model_name: str,
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    train_rows = [
        row
        for surface in surfaces
        for row in surface['rows'][args.train_split]
    ]
    model = models(args.seed)[model_name]
    x_train = matrix(train_rows, feature_names_)
    y_train = labels(train_rows, label)
    model.fit(x_train, y_train)

    dev_scores = {
        surface['name']: predict_positive(
            model,
            matrix(surface['rows'][args.train_split], feature_names_),
        )
        for surface in surfaces
    }
    test_scores = {
        surface['name']: predict_positive(
            model,
            matrix(surface['rows'][args.eval_split], feature_names_),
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
    valid_dev = [
        row for row in dev_rows
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    ranked = valid_dev or dev_rows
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
        'label': label,
        'model': model_name,
        'test': test,
    }


def make_decision(candidates: list[dict[str, Any]]) -> str:
    passing = [
        row for row in candidates
        if row['test']['all_gate'] and row['test']['all_no_negative_tasks']
    ]
    if not passing:
        return (
            'M772 found no trained selector that passes multi-surface test; '
            'online accept needs stronger features or native feedback.'
        )
    best = max(passing, key=lambda row: row['test']['mean_utility'])
    if best['test']['mean_utility'] <= 5.0e-5:
        return (
            'M772 passes safety but remains too small; selector training is '
            'not yet capturing the M771 ceiling.'
        )
    return (
        'M772 found a safe trained accept selector worth broader replay.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M772 trains global accept selectors on dev surfaces and replays one',
        'dev-selected threshold on the matching test surfaces.',
        '',
        '## Test Results',
        '',
        '| Model | Label | Gate | Clean | Applied | dMAP | dNDCG | dMRR | '
        'dCUB | dO@100 | Utility |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for row in payload['candidates']:
        test = row['test']
        delta = test['mean_delta']
        lines.append(
            '| {model} | {label} | {gate} | {clean} | {applied:.1f} | '
            '{dmap} | {dndcg} | {dmrr} | {dcub} | {doverlap} | '
            '{utility:+.6f} |'.format(
                model=row['model'],
                label=row['label'],
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                doverlap=fmt(float(delta['dense_overlap_at_100'])),
                utility=float(test['mean_utility']),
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
    policy_payload = json.loads(args.policy_json.read_text())
    surfaces = [
        load_surface(
            args=args,
            policy_payload=policy_payload,
            surface=parse_surface(raw),
        )
        for raw in args.surface
    ]
    train_rows = [
        row
        for surface in surfaces
        for row in surface['rows'][args.train_split]
    ]
    names = feature_names(train_rows)
    candidates = []
    for label in ('query_strict_positive', 'query_utility_positive'):
        for model_name in ('logistic', 'hgb'):
            candidates.append(train_and_score(
                args=args,
                feature_names_=names,
                label=label,
                model_name=model_name,
                surfaces=surfaces,
            ))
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
            'features': names,
            'policy_json': str(args.policy_json),
            'surfaces': [
                {
                    'name': parse_surface(raw)['name'],
                    'raw': raw,
                }
                for raw in args.surface
            ],
        },
        'schema': 'm772_accept_selector_smoke_v1',
    }
    payload['decision'] = make_decision(candidates)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
