#!/usr/bin/env python3
"""M812 native-outcome listwise generated-bundle selector.

M803-M810 showed that row-level strict-positive/harmful selectors contain real
signal, but threshold and guard variants do not produce one deployable common
policy.  M812 changes the supervision: train on native replay outcome deltas,
then select the best generated bundle per query under a risk cap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from audit_m764_rank_trace_feedback import evaluate_selected  # noqa: E402
from audit_m794_context_bundle_proposal_generator import parse_surface  # noqa: E402
from audit_m807_mixed_score_family_selector import (  # noqa: E402
    all_score_names,
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
    make_eval_surface,
    split_rows_by_surface,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m799_interaction_generated_bundle_selector import FEATURES  # noqa: E402
from train_m799_interaction_generated_bundle_selector import safe_float  # noqa: E402
from train_m803_harmful_aware_generated_selector import predict_positive  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-jsonl', required=True, type=Path)
    parser.add_argument('--surface', action='append', required=True)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--seed', type=int, default=8121)
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--model', action='append', default=None)
    parser.add_argument('--risk-lambda', action='append', type=float)
    parser.add_argument('--risk-penalty', type=float, default=5.0)
    parser.add_argument(
        '--title',
        default='M812 Native-Outcome Listwise Selector',
    )
    return parser.parse_args()


def feature_names(score_names: Sequence[str]) -> list[str]:
    return list(FEATURES) + [f'score_family={name}' for name in score_names]


def matrix(
    rows: list[dict[str, Any]],
    *,
    score_names: Sequence[str],
) -> np.ndarray:
    output = []
    for row in rows:
        values = [safe_float(row['features'].get(name)) for name in FEATURES]
        values.extend(
            1.0 if str(row['score_name']) == score_name else 0.0
            for score_name in score_names
        )
        output.append(values)
    return np.asarray(output, dtype=np.float32)


def risk_amount(delta: dict[str, float]) -> float:
    weights = {
        'candidate_upper_bound': 2.0,
        'dense_overlap_at_100': 2.0,
        'map_at_100': 1.0,
        'mrr_at_20': 1.0,
        'ndcg_at_10': 1.0,
        'recall_at_100': 1.0,
    }
    return float(sum(
        weight * max(0.0, -float(delta.get(metric, 0.0)))
        for metric, weight in weights.items()
    ))


def utility(delta: dict[str, float]) -> float:
    return float(
        delta['map_at_100']
        + delta['ndcg_at_10']
        + 0.2 * delta['mrr_at_20']
        + 0.5 * delta['candidate_upper_bound']
        + 0.2 * delta['recall_at_100']
    )


def outcome_target(row: dict[str, Any], *, risk_penalty: float) -> float:
    delta = row['delta']
    return utility(delta) - risk_penalty * risk_amount(delta)


def risk_label(row: dict[str, Any]) -> int:
    return int(bool(row['harmful']) or risk_amount(row['delta']) > 0.0)


def rank_targets(
    rows: list[dict[str, Any]],
    *,
    risk_penalty: float,
) -> np.ndarray:
    by_query: dict[tuple[str, str, str], list[tuple[int, float]]] = {}
    raw = []
    for idx, row in enumerate(rows):
        target = outcome_target(row, risk_penalty=risk_penalty)
        raw.append(target)
        key = (str(row['surface']), str(row['task']), str(row['query_id']))
        by_query.setdefault(key, []).append((idx, target))
    targets = np.asarray(raw, dtype=np.float32)
    for items in by_query.values():
        values = np.asarray([value for _, value in items], dtype=np.float32)
        # Query-local centering makes the model focus on competing bundles.
        centered = values - float(values.mean())
        if len(values) > 1 and float(values.std()) > 0.0:
            centered = centered / float(values.std())
        for (idx, _), value in zip(items, centered, strict=True):
            targets[idx] = float(value)
    return targets


def build_models(seed: int, model_name: str) -> tuple[Any, Any]:
    if model_name == 'ridge':
        rank_model = make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            Ridge(alpha=1.0, random_state=seed),
        )
        risk_model = HistGradientBoostingClassifier(
            l2_regularization=0.5,
            learning_rate=0.025,
            max_iter=180,
            max_leaf_nodes=8,
            min_samples_leaf=32,
            random_state=seed + 1,
        )
        return rank_model, risk_model
    if model_name == 'hgb':
        rank_model = HistGradientBoostingRegressor(
            l2_regularization=0.5,
            learning_rate=0.025,
            max_iter=220,
            max_leaf_nodes=8,
            min_samples_leaf=32,
            random_state=seed,
        )
        risk_model = HistGradientBoostingClassifier(
            l2_regularization=0.5,
            learning_rate=0.025,
            max_iter=180,
            max_leaf_nodes=8,
            min_samples_leaf=32,
            random_state=seed + 1,
        )
        return rank_model, risk_model
    raise ValueError(f'unknown model: {model_name}')


def train_models(
    *,
    model_name: str,
    risk_penalty: float,
    score_names: Sequence[str],
    seed: int,
    train_rows: list[dict[str, Any]],
) -> tuple[Any, Any]:
    x_train = matrix(train_rows, score_names=score_names)
    y_rank = rank_targets(train_rows, risk_penalty=risk_penalty)
    y_risk = np.asarray([risk_label(row) for row in train_rows], dtype=np.int64)
    if len(set(y_risk.tolist())) < 2:
        raise ValueError('M812 needs risk label variation')
    rank_model, risk_model = build_models(seed, model_name)
    rank_model.fit(x_train, y_rank)
    risk_model.fit(x_train, y_risk)
    return rank_model, risk_model


def candidate_values(values: np.ndarray, *, max_count: int = 80) -> list[float]:
    unique = sorted({float(value) for value in values})
    if not unique:
        return [1.0]
    if len(unique) <= max_count:
        return unique
    quantiles = np.linspace(0.50, 0.9975, max_count)
    return sorted({float(np.quantile(values, q)) for q in quantiles})


def cap_values(values: np.ndarray) -> list[float]:
    if values.size == 0:
        return [1.0]
    quantiles = [0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.00]
    return sorted({float(np.quantile(values, q)) for q in quantiles})


def predict_arrays(
    *,
    rank_model: Any,
    risk_lambda: float,
    risk_model: Any,
    rows: list[dict[str, Any]],
    score_names: Sequence[str],
) -> dict[str, np.ndarray]:
    x_data = matrix(rows, score_names=score_names)
    rank_score = np.asarray(rank_model.predict(x_data), dtype=np.float64)
    risk_prob = predict_positive(risk_model, x_data)
    return {
        'rank': rank_score,
        'risk': risk_prob,
        'score': rank_score - risk_lambda * risk_prob,
    }


def select_by_policy(
    rows: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    *,
    risk_cap: float,
    threshold: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    best_scores: dict[tuple[str, str], float] = {}
    for idx, row in enumerate(rows):
        score = float(arrays['score'][idx])
        risk = float(arrays['risk'][idx])
        if score < threshold or risk > risk_cap:
            continue
        key = (str(row['task']), str(row['query_id']))
        if key not in best_scores or score > best_scores[key]:
            best_scores[key] = score
            selected[key] = dict(row['row'])
    return selected


def evaluate_policy(
    *,
    arrays_by_surface: dict[str, dict[str, np.ndarray]],
    risk_cap: float,
    split: str,
    surfaces: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        selected = select_by_policy(
            surface['rows'][split],
            arrays_by_surface[surface['name']],
            risk_cap=risk_cap,
            threshold=threshold,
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
        'risk_cap': float(risk_cap),
        'surface_results': results,
        'threshold': float(threshold),
    }


def make_arrays_by_surface(
    *,
    rank_model: Any,
    risk_lambda: float,
    risk_model: Any,
    score_names: Sequence[str],
    split: str,
    surfaces: list[dict[str, Any]],
) -> dict[str, dict[str, np.ndarray]]:
    return {
        surface['name']: predict_arrays(
            rank_model=rank_model,
            risk_lambda=risk_lambda,
            risk_model=risk_model,
            rows=surface['rows'][split],
            score_names=score_names,
        )
        for surface in surfaces
    }


def select_policy(
    *,
    arrays_by_surface: dict[str, dict[str, np.ndarray]],
    split: str,
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    scores = np.concatenate([
        arrays['score'] for arrays in arrays_by_surface.values()
    ])
    risks = np.concatenate([
        arrays['risk'] for arrays in arrays_by_surface.values()
    ])
    candidates = [
        evaluate_policy(
            arrays_by_surface=arrays_by_surface,
            risk_cap=risk_cap,
            split=split,
            surfaces=surfaces,
            threshold=threshold,
        )
        for risk_cap in cap_values(risks)
        for threshold in candidate_values(scores)
    ]
    clean = [
        row for row in candidates
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    ranked = clean or candidates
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
    return ranked[0]


def run_case(
    *,
    args: argparse.Namespace,
    heldout: str,
    model_name: str,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    risk_lambda: float,
    rows: list[dict[str, Any]],
    score_names: Sequence[str],
    surface_names: set[str],
) -> dict[str, Any]:
    train_names = surface_names - {heldout}
    dev_rows_by_surface = split_rows_by_surface(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        split=args.train_split,
        surface_names=train_names,
    )
    test_rows_by_surface = split_rows_by_surface(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        split=args.eval_split,
        surface_names={heldout},
    )
    train_rows = [
        row
        for surface_rows in dev_rows_by_surface.values()
        for row in surface_rows
    ]
    rank_model, risk_model = train_models(
        model_name=model_name,
        risk_penalty=float(args.risk_penalty),
        score_names=score_names,
        seed=args.seed,
        train_rows=train_rows,
    )
    dev_surfaces = [
        make_eval_surface(
            name=name,
            query_rows_by_surface=query_rows_by_surface,
            rows_by_split={args.train_split: dev_rows_by_surface[name]},
        )
        for name in sorted(train_names)
    ]
    test_surfaces = [
        make_eval_surface(
            name=heldout,
            query_rows_by_surface=query_rows_by_surface,
            rows_by_split={args.eval_split: test_rows_by_surface[heldout]},
        )
    ]
    dev_arrays = make_arrays_by_surface(
        rank_model=rank_model,
        risk_lambda=risk_lambda,
        risk_model=risk_model,
        score_names=score_names,
        split=args.train_split,
        surfaces=dev_surfaces,
    )
    dev = select_policy(
        arrays_by_surface=dev_arrays,
        split=args.train_split,
        surfaces=dev_surfaces,
    )
    test_arrays = make_arrays_by_surface(
        rank_model=rank_model,
        risk_lambda=risk_lambda,
        risk_model=risk_model,
        score_names=score_names,
        split=args.eval_split,
        surfaces=test_surfaces,
    )
    test = evaluate_policy(
        arrays_by_surface=test_arrays,
        risk_cap=float(dev['risk_cap']),
        split=args.eval_split,
        surfaces=test_surfaces,
        threshold=float(dev['threshold']),
    )
    return {
        'dev': dev,
        'heldout': heldout,
        'model': model_name,
        'risk_lambda': float(risk_lambda),
        'test': test,
        'train_surfaces': sorted(train_names),
    }


def common_config_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for row in cases:
        grouped.setdefault(
            (str(row['model']), float(row['risk_lambda'])),
            [],
        ).append(row)
    output = []
    for (model_name, risk_lambda), rows in grouped.items():
        output.append({
            'all_clean': all(
                row['test']['all_gate']
                and row['test']['all_no_negative_tasks']
                for row in rows
            ),
            'mean_utility': float(np.mean([
                row['test']['mean_utility'] for row in rows
            ])),
            'min_utility': float(np.min([
                row['test']['mean_utility'] for row in rows
            ])),
            'model': model_name,
            'risk_lambda': risk_lambda,
            'sum_applied': float(np.sum([
                row['test']['mean_applied'] for row in rows
            ])),
        })
    output.sort(
        key=lambda row: (
            row['all_clean'],
            row['min_utility'],
            row['mean_utility'],
            row['sum_applied'],
        ),
        reverse=True,
    )
    return output


def make_decision(cases: list[dict[str, Any]]) -> str:
    useful_common = [
        row for row in common_config_rows(cases)
        if row['all_clean'] and float(row['min_utility']) > 5.0e-5
    ]
    if useful_common:
        return (
            'M812 found a useful clean native-outcome common policy. This is '
            'eligible for one broader replay.'
        )
    clean_common = [
        row for row in common_config_rows(cases)
        if row['all_clean']
    ]
    if clean_common:
        return (
            'M812 found clean common policies, but utility is too small.'
        )
    return (
        'M812 did not find a deployable native-outcome common policy. The '
        'next step needs stronger data or a different compiler objective.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M812 trains a generated-bundle selector on native replay outcome',
        'deltas instead of row-level strict-positive labels.  It evaluates',
        'leave-surface-out: train and threshold on two surfaces, replay on the',
        'held-out surface.',
        '',
        '## Held-Out Cases',
        '',
        '| Held-out | Model | Risk Lambda | Risk Cap | Gate | Clean | Applied | '
        'dMAP | dNDCG | dMRR | dCUB | dO@100 | Utility | Negative Tasks |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['cases']:
        test = row['test']
        delta = test['mean_delta']
        negative = []
        for surface, result in test['surface_results'].items():
            if result['negative_tasks']:
                negative.append(
                    f'{surface}:{";".join(result["negative_tasks"])}'
                )
        lines.append(
            '| {heldout} | {model} | {risk_lambda:.2f} | {cap:.4f} | '
            '{gate} | {clean} | {applied:.1f} | {dmap} | {dndcg} | '
            '{dmrr} | {dcub} | {doverlap} | {utility:+.6f} | '
            '{negative} |'.format(
                heldout=row['heldout'],
                model=row['model'],
                risk_lambda=float(row['risk_lambda']),
                cap=float(test['risk_cap']),
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                doverlap=fmt(float(delta['dense_overlap_at_100'])),
                utility=float(test['mean_utility']),
                negative=', '.join(negative) or 'None',
            )
        )
    lines.extend([
        '',
        '## Common Config Check',
        '',
        '| Model | Risk Lambda | All Clean | Min Utility | Mean Utility | '
        'Applied Sum |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['common_configs']:
        lines.append(
            '| {model} | {risk_lambda:.2f} | {clean} | {min_util:+.6f} | '
            '{mean_util:+.6f} | {applied:.1f} |'.format(
                model=row['model'],
                risk_lambda=float(row['risk_lambda']),
                clean=int(bool(row['all_clean'])),
                min_util=float(row['min_utility']),
                mean_util=float(row['mean_utility']),
                applied=float(row['sum_applied']),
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
    surface_names = {surface['name'] for surface in surface_specs}
    query_rows_by_surface = load_query_rows(surface_specs)
    rows = annotate_rows(
        iter_feature_rows(args.feature_jsonl),
        query_rows_by_surface=query_rows_by_surface,
    )
    score_names = all_score_names(rows)
    model_names = args.model or ['hgb', 'ridge']
    risk_lambdas = args.risk_lambda or [0.0, 0.1, 0.25, 0.5, 1.0]
    cases = [
        run_case(
            args=args,
            heldout=heldout,
            model_name=model_name,
            query_rows_by_surface=query_rows_by_surface,
            risk_lambda=risk_lambda,
            rows=rows,
            score_names=score_names,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
        for model_name in model_names
        for risk_lambda in risk_lambdas
    ]
    cases.sort(
        key=lambda row: (
            row['test']['all_gate'],
            row['test']['all_no_negative_tasks'],
            row['test']['mean_utility'],
        ),
        reverse=True,
    )
    payload = {
        'cases': cases,
        'common_configs': common_config_rows(cases),
        'config': {
            'feature_jsonl': str(args.feature_jsonl),
            'include_crossing_rows': bool(args.include_crossing_rows),
            'models': model_names,
            'risk_lambda': risk_lambdas,
            'risk_penalty': float(args.risk_penalty),
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm812_native_outcome_listwise_selector_v1',
    }
    payload['decision'] = make_decision(cases)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
