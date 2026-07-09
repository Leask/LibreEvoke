#!/usr/bin/env python3
"""M810 feature-guarded mixed selector.

M809 showed task risk is concentrated in selected rows.  M810 adds one
qrels-free feature guard on top of the M807 mixed selector.  The guard is
selected only on non-held-out dev surfaces and replayed on the held-out test
surface.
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
from audit_m807_mixed_score_family_selector import (  # noqa: E402
    all_score_names,
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
    make_eval_surface,
    score_arrays,
    select_policy,
    split_rows_by_surface,
    train_models,
)
from audit_m809_selected_row_risk_profile import (  # noqa: E402
    PROFILE_FEATURES,
    selected_wrappers,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)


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
    parser.add_argument('--seed', type=int, default=8071)
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--lambda-harm', action='append', type=float)
    parser.add_argument('--model', default='logistic')
    parser.add_argument(
        '--title',
        default='M810 Feature-Guarded Mixed Selector',
    )
    return parser.parse_args()


def wrapper_value(wrapper: dict[str, Any], feature: str) -> float | None:
    value = wrapper['features'].get(feature)
    if value is None:
        return None
    return float(value)


def apply_guard(
    wrappers: dict[tuple[str, str], dict[str, Any]],
    guard: dict[str, Any] | None,
) -> dict[tuple[str, str], dict[str, Any]]:
    if guard is None or guard['feature'] == 'none':
        return {key: dict(value['row']) for key, value in wrappers.items()}
    output = {}
    feature = str(guard['feature'])
    mode = str(guard['mode'])
    threshold = float(guard['threshold'])
    for key, wrapper in wrappers.items():
        value = wrapper_value(wrapper, feature)
        if value is None:
            continue
        if mode == 'le' and value <= threshold:
            output[key] = dict(wrapper['row'])
        elif mode == 'ge' and value >= threshold:
            output[key] = dict(wrapper['row'])
    return output


def evaluate_guarded(
    *,
    guard: dict[str, Any] | None,
    split: str,
    surface_wrappers: dict[str, dict[tuple[str, str], dict[str, Any]]],
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        selected = apply_guard(surface_wrappers[surface['name']], guard)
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
    }


def candidate_guards(
    wrappers_by_surface: dict[str, dict[tuple[str, str], dict[str, Any]]],
) -> list[dict[str, Any] | None]:
    guards: list[dict[str, Any] | None] = [None]
    wrappers = [
        wrapper
        for surface_wrappers in wrappers_by_surface.values()
        for wrapper in surface_wrappers.values()
    ]
    for feature in PROFILE_FEATURES:
        values = sorted({
            wrapper_value(wrapper, feature)
            for wrapper in wrappers
            if wrapper_value(wrapper, feature) is not None
        })
        if not values:
            continue
        if len(values) > 60:
            qs = np.linspace(0.05, 0.95, 60)
            values = sorted({float(np.quantile(values, q)) for q in qs})
        for mode in ('le', 'ge'):
            for value in values:
                guards.append({
                    'feature': feature,
                    'mode': mode,
                    'threshold': float(value),
                })
    return guards


def select_guard(
    *,
    split: str,
    surface_wrappers: dict[str, dict[tuple[str, str], dict[str, Any]]],
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    candidates = []
    for guard in candidate_guards(surface_wrappers):
        result = evaluate_guarded(
            guard=guard,
            split=split,
            surface_wrappers=surface_wrappers,
            surfaces=surfaces,
        )
        candidates.append({
            'guard': guard or {'feature': 'none', 'mode': 'none', 'threshold': 0.0},
            'result': result,
        })
    clean = [
        row for row in candidates
        if row['result']['all_gate']
        and row['result']['all_no_negative_tasks']
    ]
    ranked = clean or candidates
    ranked.sort(
        key=lambda row: (
            row['result']['all_gate'],
            row['result']['all_no_negative_tasks'],
            row['result']['min_utility'],
            row['result']['mean_utility'],
            row['result']['mean_applied'],
        ),
        reverse=True,
    )
    return ranked[0]


def build_wrappers_by_surface(
    *,
    arrays_by_surface: dict[str, dict[str, Any]],
    dev: dict[str, Any],
    split: str,
    surfaces: list[dict[str, Any]],
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    return {
        surface['name']: selected_wrappers(
            surface['rows'][split],
            arrays_by_surface[surface['name']],
            harm_cap=float(dev['harm_cap']),
            threshold=float(dev['threshold']),
        )
        for surface in surfaces
    }


def run_case(
    *,
    args: argparse.Namespace,
    harm_lambda: float,
    heldout: str,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    rows: list[dict[str, Any]],
    score_names: list[str],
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
        model_name=args.model,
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
    dev_wrappers = build_wrappers_by_surface(
        arrays_by_surface=dev_arrays,
        dev=dev,
        split=args.train_split,
        surfaces=dev_surfaces,
    )
    guard = select_guard(
        split=args.train_split,
        surface_wrappers=dev_wrappers,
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
    test_wrappers = build_wrappers_by_surface(
        arrays_by_surface=test_arrays,
        dev=dev,
        split=args.eval_split,
        surfaces=test_surfaces,
    )
    test = evaluate_guarded(
        guard=guard['guard'],
        split=args.eval_split,
        surface_wrappers=test_wrappers,
        surfaces=test_surfaces,
    )
    return {
        'dev': dev,
        'guard': guard,
        'harm_lambda': float(harm_lambda),
        'heldout': heldout,
        'model': args.model,
        'test': test,
        'train_surfaces': sorted(train_names),
    }


def common_config_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[float, list[dict[str, Any]]] = {}
    for row in cases:
        grouped.setdefault(float(row['harm_lambda']), []).append(row)
    output = []
    for harm_lambda, rows in grouped.items():
        output.append({
            'all_clean': all(
                row['test']['all_gate']
                and row['test']['all_no_negative_tasks']
                for row in rows
            ),
            'harm_lambda': harm_lambda,
            'mean_utility': float(np.mean([
                row['test']['mean_utility'] for row in rows
            ])),
            'min_utility': float(np.min([
                row['test']['mean_utility'] for row in rows
            ])),
            'sum_applied': float(np.sum([
                row['test']['mean_applied'] for row in rows
            ])),
        })
    output.sort(
        key=lambda row: (
            row['all_clean'],
            row['min_utility'],
            row['mean_utility'],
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
            'M810 found a useful clean feature-guarded common config. This '
            'is eligible for one broader replay.'
        )
    clean_common = [
        row for row in common_config_rows(cases)
        if row['all_clean']
    ]
    if clean_common:
        return (
            'M810 found clean common configs, but utility is too small.'
        )
    return (
        'M810 did not find a clean useful common config. Stop query-risk '
        'selector repair unless a stronger supervision source is added.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M810 adds one qrels-free feature guard after the M807 mixed selector.',
        'The guard is selected on non-held-out dev surfaces and replayed on',
        'the held-out surface.',
        '',
        '## Held-Out Cases',
        '',
        '| Held-out | Lambda | Guard | Gate | Clean | Applied | dMAP | dNDCG | '
        'dMRR | Utility | Negative Tasks |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | --- |',
    ]
    for row in payload['cases']:
        test = row['test']
        delta = test['mean_delta']
        guard = row['guard']['guard']
        guard_label = '{feature} {mode} {threshold:.4f}'.format(
            feature=guard['feature'],
            mode=guard['mode'],
            threshold=float(guard['threshold']),
        )
        negative = []
        for surface, result in test['surface_results'].items():
            if result['negative_tasks']:
                negative.append(
                    f'{surface}:{";".join(result["negative_tasks"])}'
                )
        lines.append(
            '| {heldout} | {lam:.1f} | {guard} | {gate} | {clean} | '
            '{applied:.1f} | {dmap} | {dndcg} | {dmrr} | {utility:+.6f} | '
            '{negative} |'.format(
                heldout=row['heldout'],
                lam=float(row['harm_lambda']),
                guard=guard_label,
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                utility=float(test['mean_utility']),
                negative=', '.join(negative) or 'None',
            )
        )
    lines.extend([
        '',
        '## Common Config Check',
        '',
        '| Lambda | All Clean | Min Utility | Mean Utility | Applied Sum |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['common_configs']:
        lines.append(
            '| {lam:.1f} | {clean} | {min_util:+.6f} | {mean_util:+.6f} | '
            '{applied:.1f} |'.format(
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
    lambdas = args.lambda_harm or [3.0, 5.0]
    cases = [
        run_case(
            args=args,
            harm_lambda=harm_lambda,
            heldout=heldout,
            query_rows_by_surface=query_rows_by_surface,
            rows=rows,
            score_names=score_names,
            surface_names=surface_names,
        )
        for harm_lambda in lambdas
        for heldout in sorted(surface_names)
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
            'model': args.model,
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm810_feature_guarded_mixed_selector_v1',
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
