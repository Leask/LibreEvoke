#!/usr/bin/env python3
"""M806 abstained leave-surface-out harmful selector.

M805 showed that the harmful-aware selector has real signal, but a single
score threshold is too surface-sensitive.  M806 adds an explicit harmful-head
abstention cap while preserving the same leave-surface-out protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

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
from train_m803_harmful_aware_generated_selector import (  # noqa: E402
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
    matrix,
    predict_positive,
    train_models,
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
    parser.add_argument('--score-name', action='append')
    parser.add_argument('--seed', type=int, default=8061)
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--lambda-harm', action='append', type=float)
    parser.add_argument(
        '--model',
        action='append',
        choices=('logistic', 'hgb'),
        default=None,
        help='Defaults to logistic only; M805 found HGB higher-variance.',
    )
    parser.add_argument(
        '--title',
        default='M806 Abstained Harmful Selector',
    )
    return parser.parse_args()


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
    score_name: str,
    split: str,
    surface_names: set[str],
) -> dict[str, list[dict[str, Any]]]:
    output = {}
    for surface in sorted(surface_names):
        surface_rows = [
            row for row in rows
            if row['score_name'] == score_name
            and row['surface'] == surface
            and row['split'] == split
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


def probabilities(
    *,
    harm_model: Any,
    pos_model: Any,
    rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    x_data = matrix(rows, FEATURES)
    return (
        predict_positive(pos_model, x_data),
        predict_positive(harm_model, x_data),
    )


def score_arrays(
    *,
    harm_lambda: float,
    harm_model: Any,
    pos_model: Any,
    surfaces: list[dict[str, Any]],
    split: str,
) -> dict[str, dict[str, np.ndarray]]:
    output = {}
    for surface in surfaces:
        pos_prob, harm_prob = probabilities(
            harm_model=harm_model,
            pos_model=pos_model,
            rows=surface['rows'][split],
        )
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
    score_name: str,
    surface_names: set[str],
) -> dict[str, Any]:
    train_names = surface_names - {heldout}
    dev_rows_by_surface = split_rows_by_surface(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        score_name=score_name,
        split=args.train_split,
        surface_names=train_names,
    )
    test_rows_by_surface = split_rows_by_surface(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        score_name=score_name,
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
        'score_name': score_name,
        'test': test,
        'train_surfaces': sorted(train_names),
    }


def common_config_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, float], list[dict[str, Any]]] = {}
    for row in cases:
        key = (
            str(row['score_name']),
            str(row['model']),
            float(row['harm_lambda']),
        )
        grouped.setdefault(key, []).append(row)
    output = []
    for (score_name, model_name, harm_lambda), rows in grouped.items():
        if not rows:
            continue
        output.append({
            'all_clean': all(
                row['test']['all_gate']
                and row['test']['all_no_negative_tasks']
                for row in rows
            ),
            'heldouts': sorted(row['heldout'] for row in rows),
            'harm_lambda': harm_lambda,
            'mean_utility': float(np.mean([
                row['test']['mean_utility'] for row in rows
            ])),
            'min_utility': float(np.min([
                row['test']['mean_utility'] for row in rows
            ])),
            'model': model_name,
            'score_name': score_name,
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
    clean_cases = [
        row for row in cases
        if row['test']['all_gate'] and row['test']['all_no_negative_tasks']
    ]
    useful = [
        row for row in clean_cases
        if float(row['test']['mean_utility']) > 5.0e-5
    ]
    heldouts = {row['heldout'] for row in cases}
    useful_heldouts = {row['heldout'] for row in useful}
    common_rows = common_config_rows(cases)
    common_useful = [
        row for row in common_rows
        if row['all_clean'] and float(row['min_utility']) > 5.0e-5
    ]
    if common_useful:
        return (
            'M806 found a useful clean abstained common config across all '
            'held-out surfaces. This is a candidate for broader replay.'
        )
    if useful_heldouts == heldouts:
        return (
            'M806 found useful clean abstained points for every held-out '
            'surface, but not under one common config. Abstention is real; '
            'the next step is score-family mixture/gating, not direct broader '
            'replay.'
        )
    if useful:
        return (
            'M806 improved safety but remains useful only on some held-out '
            'surfaces. Keep as diagnostic; do not broaden yet.'
        )
    if clean_cases:
        return (
            'M806 found only tiny clean abstained points. Abstention controls '
            'harm but does not recover useful generated-bundle scale.'
        )
    return (
        'M806 found no clean abstained point. Stop this selector repair line.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M806 repeats the M805 leave-surface-out protocol, but adds an',
        'explicit harmful-head abstention cap: selected rows must satisfy',
        '`score >= threshold` and `p_harmful <= cap`.  The threshold and cap',
        'are selected only on the non-held-out dev surfaces.',
        '',
        '## Best Clean Per Held-Out Surface',
        '',
        '| Held-out | Score | Model | Lambda | Cap | Gate | Clean | Applied | '
        'dMAP | dNDCG | dCUB | dO@100 | Utility |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ]
    for row in payload['best_clean_by_heldout']:
        if row is None:
            continue
        test = row['test']
        delta = test['mean_delta']
        lines.append(
            '| {heldout} | {score} | {model} | {lam:.1f} | {cap:.4f} | '
            '{gate} | {clean} | {applied:.1f} | {dmap} | {dndcg} | '
            '{dcub} | {doverlap} | {utility:+.6f} |'.format(
                heldout=row['heldout'],
                score=row['score_name'],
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
            )
        )
    lines.extend([
        '',
        '## Top Cases',
        '',
        '| Held-out | Score | Model | Lambda | Cap | Gate | Clean | Applied | '
        'dMAP | dNDCG | Utility | Negative Tasks |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | --- |',
    ])
    for row in payload['top_cases'][:20]:
        test = row['test']
        delta = test['mean_delta']
        negative = []
        for surface, result in test['surface_results'].items():
            if result['negative_tasks']:
                negative.append(
                    f'{surface}:{";".join(result["negative_tasks"])}'
                )
        lines.append(
            '| {heldout} | {score} | {model} | {lam:.1f} | {cap:.4f} | '
            '{gate} | {clean} | {applied:.1f} | {dmap} | {dndcg} | '
            '{utility:+.6f} | {negative} |'.format(
                heldout=row['heldout'],
                score=row['score_name'],
                model=row['model'],
                lam=float(row['harm_lambda']),
                cap=float(test['harm_cap']),
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                utility=float(test['mean_utility']),
                negative=', '.join(negative) or 'None',
            )
        )
    lines.extend([
        '',
        '## Common Config Check',
        '',
        '| Score | Model | Lambda | All Clean | Min Utility | Mean Utility | '
        'Applied Sum |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['common_configs'][:12]:
        lines.append(
            '| {score} | {model} | {lam:.1f} | {clean} | {min_util:+.6f} | '
            '{mean_util:+.6f} | {applied:.1f} |'.format(
                score=row['score_name'],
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
    score_names = args.score_name or sorted({
        str(row['score_name']) for row in rows
    })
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
            score_name=score_name,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
        for score_name in score_names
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
    best_clean_by_heldout = []
    for heldout in sorted(surface_names):
        clean = [
            row for row in cases
            if row['heldout'] == heldout
            and row['test']['all_gate']
            and row['test']['all_no_negative_tasks']
        ]
        clean.sort(key=lambda row: row['test']['mean_utility'], reverse=True)
        best_clean_by_heldout.append(clean[0] if clean else None)
    payload = {
        'best_clean_by_heldout': best_clean_by_heldout,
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
        'schema': 'm806_abstained_harmful_selector_v1',
        'top_cases': cases[:30],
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
