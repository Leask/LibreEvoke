#!/usr/bin/env python3
"""M787 interaction-supervised generated-delta surface smoke.

This is not another row selector.  M785 showed that lexical interaction
witnesses are useful but brittle when used to pick one fixed bundle.  M787 uses
the same witnesses to generate a query-level continuous delta by softly mixing
multiple cross-zero bundles, then evaluates the generated posting surface.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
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

from audit_m654_coordinate_feasibility import query_metrics  # noqa: E402
from audit_m764_rank_trace_feedback import (  # noqa: E402
    DEFAULT_TASKS,
    evaluate_selected,
)
from audit_m779_stable_bundle_oracle import (  # noqa: E402
    build_bundles,
    build_singles,
    parse_surface,
)
from audit_m784_interaction_witness_observability import (  # noqa: E402
    ALL_FEATURES,
    build_surface_rows,
    safe_float,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    load_tasks,
    top_indices,
)
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


LABEL = 'query_strict_positive'
M780_DMAP = 7.407931977398974e-06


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
    parser.add_argument('--seed', type=int, default=7871)
    parser.add_argument('--top-singles', type=int, default=10)
    parser.add_argument('--max-bundles', type=int, default=32)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument(
        '--min-meaningful-utility',
        type=float,
        default=5.0e-5,
    )
    parser.add_argument('--title', default='M787 Interaction Delta Surface')
    return parser.parse_args()


def cross_zero_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if safe_float(row['features'].get('cross_rate_at_100')) <= 1.0e-12
    ]


def feature_names() -> list[str]:
    return list(ALL_FEATURES)


def matrix(rows: list[dict[str, Any]], names: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [
            [safe_float(row['features'].get(name)) for name in names]
            for row in rows
        ],
        dtype=np.float32,
    )


def labels(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([
        int(bool(row['row'].get(LABEL, False)))
        for row in rows
    ], dtype=np.int64)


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
                C=0.25,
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
    if len(values) <= 32:
        return values
    quantiles = np.linspace(0.85, 0.9975, 32)
    return sorted({float(np.quantile(scores, q)) for q in quantiles})


def softmax(scores: list[float], temperature: float) -> list[float]:
    if not scores:
        return []
    temp = max(float(temperature), 1.0e-6)
    values = np.asarray(scores, dtype=np.float64) / temp
    values -= float(np.max(values))
    exp_values = np.exp(values)
    denom = float(np.sum(exp_values))
    if denom <= 0.0:
        return [1.0 / len(scores) for _ in scores]
    return (exp_values / denom).astype(np.float64).tolist()


def group_rows_with_scores(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
    threshold: float,
) -> dict[tuple[str, str], list[tuple[dict[str, Any], float]]]:
    grouped: dict[tuple[str, str], list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for row, score in zip(rows, scores, strict=True):
        score = float(score)
        if score < threshold:
            continue
        key = (str(row['task']), str(row['query_id']))
        grouped[key].append((row, score))
    for values in grouped.values():
        values.sort(key=lambda item: item[1], reverse=True)
    return grouped


def apply_row_delta(
    scores: np.ndarray,
    doc_m549: np.ndarray,
    row: dict[str, Any],
    weight: float,
) -> np.ndarray:
    output = scores
    payload = row['row']
    for dim, direction, scale in zip(
        payload.get('dims', []),
        payload.get('directions', []),
        payload.get('scales', []),
        strict=True,
    ):
        column = doc_m549[:, int(dim)].astype(np.float32, copy=False)
        output = output + float(weight) * float(scale) * float(direction) * column
    return output


def generated_query_row(
    *,
    delta_scale: float,
    dense_order: np.ndarray,
    doc_ids: Sequence[str],
    doc_m549: np.ndarray,
    qrels: dict[str, float],
    rows_and_scores: list[tuple[dict[str, Any], float]],
    task: str,
    query_id: str,
    split: str,
    baseline_scores: np.ndarray,
    top_n: int,
) -> dict[str, Any] | None:
    if not rows_and_scores:
        return None
    selected = rows_and_scores[:max(1, int(top_n))]
    weights = softmax([score for _, score in selected], temperature=0.05)
    candidate_scores = baseline_scores.copy()
    for (row, _score), weight in zip(selected, weights, strict=True):
        candidate_scores = apply_row_delta(
            candidate_scores,
            doc_m549,
            row,
            weight=float(delta_scale) * float(weight),
        )
    metrics = query_metrics(
        dense_order=dense_order,
        doc_ids=doc_ids,
        qrels=qrels,
        scores=candidate_scores,
    )
    return {
        'accepted': True,
        'candidate_upper_bound': float(metrics['recall_at_1000']),
        'dense_overlap_at_100': float(metrics['dense_overlap_at_100']),
        'map_at_100': float(metrics['map_at_100']),
        'mrr_at_20': float(metrics['mrr_at_20']),
        'ndcg_at_10': float(metrics['ndcg_at_10']),
        'query_id': query_id,
        'recall_at_100': float(metrics['recall_at_100']),
        'split': split,
        'task': task,
    }


def generated_selected(
    *,
    args: argparse.Namespace,
    delta_scale: float,
    grouped: dict[tuple[str, str], list[tuple[dict[str, Any], float]]],
    split: str,
    tasks_by_name: dict[str, Any],
    top_n: int,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected = {}
    for (task_name, query_id), rows_and_scores in grouped.items():
        task = tasks_by_name[task_name]
        query_index = task.query_ids.index(query_id)
        qrels = task.qrels.get(query_id)
        if not qrels:
            continue
        dense_scores = task.doc_root @ task.query_root[query_index]
        dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
        baseline_query = task.query_m549[query_index]
        baseline_scores = task.doc_m549 @ baseline_query
        row = generated_query_row(
            baseline_scores=baseline_scores,
            delta_scale=delta_scale,
            dense_order=dense_order,
            doc_ids=task.doc_ids,
            doc_m549=task.doc_m549,
            qrels=qrels,
            query_id=query_id,
            rows_and_scores=rows_and_scores,
            split=split,
            task=task_name,
            top_n=top_n,
        )
        if row is not None:
            selected[(task_name, query_id)] = row
    return selected


def evaluate_generated(
    *,
    args: argparse.Namespace,
    delta_scale: float,
    scores_by_surface: dict[str, np.ndarray],
    split: str,
    surfaces: list[dict[str, Any]],
    tasks_by_name: dict[str, Any],
    threshold: float,
    top_n: int,
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        rows = surface['cross_zero_rows'][split]
        grouped = group_rows_with_scores(
            rows,
            scores_by_surface[surface['name']],
            threshold,
        )
        selected = generated_selected(
            args=args,
            delta_scale=delta_scale,
            grouped=grouped,
            split=split,
            tasks_by_name=tasks_by_name,
            top_n=top_n,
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
        'delta_scale': float(delta_scale),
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
        'top_n': int(top_n),
    }


def train_and_score(
    *,
    args: argparse.Namespace,
    model_name: str,
    names: list[str],
    surfaces: list[dict[str, Any]],
    tasks_by_name: dict[str, Any],
) -> dict[str, Any]:
    train_rows = [
        row
        for surface in surfaces
        for row in surface['cross_zero_rows'][args.train_split]
    ]
    y_train = labels(train_rows)
    if len(set(y_train.tolist())) < 2:
        raise ValueError('M787 needs both positive and negative train labels')
    model = models(args.seed)[model_name]
    model.fit(matrix(train_rows, names), y_train)
    dev_scores = {
        surface['name']: predict_positive(
            model,
            matrix(surface['cross_zero_rows'][args.train_split], names),
        )
        for surface in surfaces
    }
    test_scores = {
        surface['name']: predict_positive(
            model,
            matrix(surface['cross_zero_rows'][args.eval_split], names),
        )
        for surface in surfaces
    }
    thresholds = candidate_thresholds(np.concatenate(list(dev_scores.values())))
    dev_results = []
    for threshold in thresholds:
        for top_n in (2, 4):
            for delta_scale in (0.25, 0.5):
                dev_results.append(evaluate_generated(
                    args=args,
                    delta_scale=delta_scale,
                    scores_by_surface=dev_scores,
                    split=args.train_split,
                    surfaces=surfaces,
                    tasks_by_name=tasks_by_name,
                    threshold=threshold,
                    top_n=top_n,
                ))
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
    test = evaluate_generated(
        args=args,
        delta_scale=float(best_dev['delta_scale']),
        scores_by_surface=test_scores,
        split=args.eval_split,
        surfaces=surfaces,
        tasks_by_name=tasks_by_name,
        threshold=float(best_dev['threshold']),
        top_n=int(best_dev['top_n']),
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
            'M787 found no clean generated-delta surface. Stop this bounded '
            'output-level smoke and expand supervision before training.'
        )
    best = max(passing, key=lambda row: row['test']['mean_utility'])
    dmap = float(best['test']['mean_delta']['map_at_100'])
    if (
        float(best['test']['mean_utility']) <= min_meaningful_utility
        or dmap <= 5.0 * M780_DMAP
    ):
        return (
            'M787 is clean but not materially above M780. Keep interaction '
            'supervision, but do not scale this tiny generated-delta surface.'
        )
    return (
        'M787 found a clean interaction-supervised generated-delta surface '
        'worth broader native shared15 replay.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M787 trains an interaction-witness scorer but uses it to generate a',
        'continuous query-level delta from multiple cross-zero bundles.',
        '',
        '## Test Results',
        '',
        '| Model | Gate | Clean | Applied | TopN | Scale | dMAP | dNDCG | '
        'dMRR | dCUB | dO@100 | Utility | Negative Surfaces |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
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
            '| {model} | {gate} | {clean} | {applied:.1f} | {top_n} | '
            '{scale:.2f} | {dmap} | {dndcg} | {dmrr} | {dcub} | '
            '{doverlap} | {utility:+.6f} | {negative} |'.format(
                model=row['model'],
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                top_n=int(test['top_n']),
                scale=float(test['delta_scale']),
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
    singles = build_singles(iter_jsonl(first_surface['scale_rows']), args.top_singles)
    bundles = build_bundles(
        singles,
        max_bundles=args.max_bundles,
        max_total_scale=args.max_total_scale,
    )
    surfaces = [
        build_surface_rows(
            args=args,
            bundles=bundles,
            surface=parse_surface(raw),
        )
        for raw in args.surface
    ]
    for surface in surfaces:
        surface['cross_zero_rows'] = {
            args.train_split: cross_zero_rows(surface['rows'][args.train_split]),
            args.eval_split: cross_zero_rows(surface['rows'][args.eval_split]),
        }
    tasks_by_name = {task.task: task for task in load_tasks(args)}
    names = feature_names()
    candidates = [
        train_and_score(
            args=args,
            model_name=model_name,
            names=names,
            surfaces=surfaces,
            tasks_by_name=tasks_by_name,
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
        'candidates': candidates,
        'config': {
            'features': names,
            'label': LABEL,
            'max_bundles': args.max_bundles,
            'min_meaningful_utility': args.min_meaningful_utility,
            'top_singles': args.top_singles,
        },
        'schema': 'm787_interaction_supervised_delta_surface_v1',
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
