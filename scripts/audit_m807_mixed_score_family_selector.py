#!/usr/bin/env python3
"""M807 mixed score-family harmful selector.

M806 showed abstention works, but no single score family/lambda config is
clean across all held-out surfaces.  M807 trains one selector over all score
families with score-family one-hot features and keeps the same
leave-surface-out protocol.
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
from audit_m794_context_bundle_proposal_generator import parse_surface  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m799_interaction_generated_bundle_selector import FEATURES  # noqa: E402
from train_m799_interaction_generated_bundle_selector import safe_float  # noqa: E402
from train_m803_harmful_aware_generated_selector import (  # noqa: E402
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
    predict_positive,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-jsonl', required=True, type=Path)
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
    parser.add_argument('--seed', type=int, default=8071)
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--lambda-harm', action='append', type=float)
    parser.add_argument(
        '--model',
        action='append',
        choices=('logistic', 'hgb'),
        default=None,
    )
    parser.add_argument(
        '--title',
        default='M807 Mixed Score-Family Harmful Selector',
    )
    return parser.parse_args()


def all_score_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({str(row['score_name']) for row in rows})


def feature_names(score_names: Sequence[str]) -> list[str]:
    return list(FEATURES) + [f'score_family={name}' for name in score_names]


def matrix(
    rows: list[dict[str, Any]],
    *,
    names: Sequence[str],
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


def labels(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    return np.asarray([int(bool(row[key])) for row in rows], dtype=np.int64)


def models(seed: int) -> dict[str, Any]:
    return {
        'hgb': HistGradientBoostingClassifier(
            l2_regularization=0.5,
            learning_rate=0.025,
            max_iter=180,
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


def train_models(
    *,
    model_name: str,
    seed: int,
    score_names: Sequence[str],
    train_rows: list[dict[str, Any]],
) -> tuple[Any, Any]:
    model_map = models(seed)
    pos_model = model_map[model_name]
    harm_model = models(seed + 1)[model_name]
    names = feature_names(score_names)
    x_train = matrix(train_rows, names=names, score_names=score_names)
    y_pos = labels(train_rows, 'strict_positive')
    y_harm = labels(train_rows, 'harmful')
    if len(set(y_pos.tolist())) < 2 or len(set(y_harm.tolist())) < 2:
        raise ValueError('M807 needs positive and harmful label variation')
    pos_model.fit(x_train, y_pos)
    harm_model.fit(x_train, y_harm)
    return pos_model, harm_model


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


def split_rows_by_surface(
    rows: list[dict[str, Any]],
    *,
    include_crossing_rows: bool,
    split: str,
    surface_names: set[str],
) -> dict[str, list[dict[str, Any]]]:
    output = {}
    for surface in sorted(surface_names):
        surface_rows = [
            row for row in rows
            if row['surface'] == surface and row['split'] == split
        ]
        output[surface] = filter_rows(
            surface_rows,
            include_crossing_rows=include_crossing_rows,
        )
    return output


def make_eval_surface(
    *,
    name: str,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    rows_by_split: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    return {
        'name': name,
        'query_rows': query_rows_by_surface[name],
        'rows': rows_by_split,
    }


def score_arrays(
    *,
    harm_lambda: float,
    harm_model: Any,
    pos_model: Any,
    score_names: Sequence[str],
    surfaces: list[dict[str, Any]],
    split: str,
) -> dict[str, dict[str, np.ndarray]]:
    names = feature_names(score_names)
    output = {}
    for surface in surfaces:
        x_data = matrix(
            surface['rows'][split],
            names=names,
            score_names=score_names,
        )
        pos_prob = predict_positive(pos_model, x_data)
        harm_prob = predict_positive(harm_model, x_data)
        output[surface['name']] = {
            'harm': harm_prob,
            'pos': pos_prob,
            'score': pos_prob - harm_lambda * harm_prob,
        }
    return output


def select_by_policy(
    rows: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    *,
    harm_cap: float,
    threshold: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    best_scores: dict[tuple[str, str], float] = {}
    for idx, row in enumerate(rows):
        score = float(arrays['score'][idx])
        harm = float(arrays['harm'][idx])
        if score < threshold or harm > harm_cap:
            continue
        key = (str(row['task']), str(row['query_id']))
        if key not in best_scores or score > best_scores[key]:
            best_scores[key] = score
            selected[key] = dict(row['row'])
    return selected


def evaluate_policy(
    *,
    arrays_by_surface: dict[str, dict[str, np.ndarray]],
    harm_cap: float,
    split: str,
    surfaces: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        selected = select_by_policy(
            surface['rows'][split],
            arrays_by_surface[surface['name']],
            harm_cap=harm_cap,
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
        'harm_cap': float(harm_cap),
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


def select_policy(
    *,
    arrays_by_surface: dict[str, dict[str, np.ndarray]],
    split: str,
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    scores = np.concatenate([
        arrays['score'] for arrays in arrays_by_surface.values()
    ])
    harms = np.concatenate([
        arrays['harm'] for arrays in arrays_by_surface.values()
    ])
    candidates = [
        evaluate_policy(
            arrays_by_surface=arrays_by_surface,
            harm_cap=harm_cap,
            split=split,
            surfaces=surfaces,
            threshold=threshold,
        )
        for harm_cap in cap_values(harms)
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
            -row['harm_cap'],
        ),
        reverse=True,
    )
    return ranked[0]


def run_case(
    *,
    args: argparse.Namespace,
    harm_lambda: float,
    heldout: str,
    model_name: str,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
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
    pos_model, harm_model = train_models(
        model_name=model_name,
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
    dev_arrays = score_arrays(
        harm_lambda=harm_lambda,
        harm_model=harm_model,
        pos_model=pos_model,
        score_names=score_names,
        surfaces=dev_surfaces,
        split=args.train_split,
    )
    dev = select_policy(
        arrays_by_surface=dev_arrays,
        split=args.train_split,
        surfaces=dev_surfaces,
    )
    test_arrays = score_arrays(
        harm_lambda=harm_lambda,
        harm_model=harm_model,
        pos_model=pos_model,
        score_names=score_names,
        surfaces=test_surfaces,
        split=args.eval_split,
    )
    test = evaluate_policy(
        arrays_by_surface=test_arrays,
        harm_cap=float(dev['harm_cap']),
        split=args.eval_split,
        surfaces=test_surfaces,
        threshold=float(dev['threshold']),
    )
    return {
        'dev': dev,
        'harm_lambda': float(harm_lambda),
        'heldout': heldout,
        'model': model_name,
        'test': test,
        'train_surfaces': sorted(train_names),
    }


def common_config_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for row in cases:
        grouped.setdefault(
            (str(row['model']), float(row['harm_lambda'])),
            [],
        ).append(row)
    output = []
    for (model_name, harm_lambda), rows in grouped.items():
        output.append({
            'all_clean': all(
                row['test']['all_gate']
                and row['test']['all_no_negative_tasks']
                for row in rows
            ),
            'harm_lambda': harm_lambda,
            'heldouts': sorted(row['heldout'] for row in rows),
            'mean_utility': float(np.mean([
                row['test']['mean_utility'] for row in rows
            ])),
            'min_utility': float(np.min([
                row['test']['mean_utility'] for row in rows
            ])),
            'model': model_name,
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
    common = common_config_rows(cases)
    useful_common = [
        row for row in common
        if row['all_clean'] and float(row['min_utility']) > 5.0e-5
    ]
    if useful_common:
        return (
            'M807 found a useful clean mixed score-family config across all '
            'held-out surfaces. This is eligible for one broader replay.'
        )
    clean_common = [row for row in common if row['all_clean']]
    if clean_common:
        return (
            'M807 found clean mixed configs, but they are too small to promote.'
        )
    clean_cases = [
        row for row in cases
        if row['test']['all_gate'] and row['test']['all_no_negative_tasks']
    ]
    if clean_cases:
        return (
            'M807 found held-out clean cases, but no common mixed config. The '
            'mixture idea is not deployable yet.'
        )
    return (
        'M807 found no clean mixed score-family point. Stop this branch.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M807 trains one selector over all generated score families with',
        'score-family one-hot features.  Selection still uses the abstained',
        'policy from M806: `score >= threshold` and `p_harmful <= cap`.',
        '',
        '## Held-Out Cases',
        '',
        '| Held-out | Model | Lambda | Cap | Gate | Clean | Applied | dMAP | '
        'dNDCG | dCUB | dO@100 | Utility | Negative Tasks |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | --- |',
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
            '| {heldout} | {model} | {lam:.1f} | {cap:.4f} | {gate} | '
            '{clean} | {applied:.1f} | {dmap} | {dndcg} | {dcub} | '
            '{doverlap} | {utility:+.6f} | {negative} |'.format(
                heldout=row['heldout'],
                model=row['model'],
                lam=float(row['harm_lambda']),
                cap=float(test['harm_cap']),
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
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
        '| Model | Lambda | All Clean | Min Utility | Mean Utility | '
        'Applied Sum |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['common_configs']:
        lines.append(
            '| {model} | {lam:.1f} | {clean} | {min_util:+.6f} | '
            '{mean_util:+.6f} | {applied:.1f} |'.format(
                model=row['model'],
                lam=float(row['harm_lambda']),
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
    lambdas = args.lambda_harm or [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    model_names = args.model or ['logistic']
    cases = [
        run_case(
            args=args,
            harm_lambda=harm_lambda,
            heldout=heldout,
            model_name=model_name,
            query_rows_by_surface=query_rows_by_surface,
            rows=rows,
            score_names=score_names,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
        for model_name in model_names
        for harm_lambda in lambdas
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
            'lambda_harm': lambdas,
            'models': model_names,
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm807_mixed_score_family_selector_v1',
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
