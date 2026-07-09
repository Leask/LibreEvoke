#!/usr/bin/env python3
"""M805 leave-surface-out robustness for M803 selectors."""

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
from audit_m794_context_bundle_proposal_generator import parse_surface  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m803_harmful_aware_generated_selector import (  # noqa: E402
    annotate_rows,
    evaluate_threshold,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
    score_rows,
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
    parser.add_argument('--seed', type=int, default=8051)
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--lambda-harm', action='append', type=float)
    parser.add_argument(
        '--title',
        default='M805 Leave-Surface-Out Harmful Selector',
    )
    return parser.parse_args()


def candidate_thresholds(scores: np.ndarray) -> list[float]:
    values = sorted({float(value) for value in scores})
    if not values:
        return [1.0]
    if len(values) <= 180:
        return values
    quantiles = np.linspace(0.50, 0.9975, 180)
    return sorted({float(np.quantile(scores, q)) for q in quantiles})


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


def score_surface_rows(
    *,
    harm_lambda: float,
    harm_model: Any,
    pos_model: Any,
    surfaces: list[dict[str, Any]],
    split: str,
) -> dict[str, np.ndarray]:
    return {
        surface['name']: score_rows(
            harm_lambda=harm_lambda,
            harm_model=harm_model,
            pos_model=pos_model,
            rows=surface['rows'][split],
        )
        for surface in surfaces
    }


def select_threshold(
    *,
    args: argparse.Namespace,
    dev_scores: dict[str, np.ndarray],
    dev_surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    thresholds = candidate_thresholds(np.concatenate(list(dev_scores.values())))
    dev_results = [
        evaluate_threshold(
            scores_by_surface=dev_scores,
            split=args.train_split,
            surfaces=dev_surfaces,
            threshold=threshold,
        )
        for threshold in thresholds
    ]
    clean = [
        row for row in dev_results
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    ranked = clean or dev_results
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
    dev_scores = score_surface_rows(
        harm_lambda=harm_lambda,
        harm_model=harm_model,
        pos_model=pos_model,
        surfaces=dev_surfaces,
        split=args.train_split,
    )
    dev = select_threshold(
        args=args,
        dev_scores=dev_scores,
        dev_surfaces=dev_surfaces,
    )
    test_scores = score_surface_rows(
        harm_lambda=harm_lambda,
        harm_model=harm_model,
        pos_model=pos_model,
        surfaces=test_surfaces,
        split=args.eval_split,
    )
    test = evaluate_threshold(
        scores_by_surface=test_scores,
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
    if useful_heldouts == heldouts:
        return (
            'M805 found useful clean leave-surface-out points for every '
            'held-out surface. The harmful-aware route is robust enough for '
            'one broader replay.'
        )
    if useful:
        return (
            'M805 found useful clean leave-surface-out points only for some '
            'surfaces. Keep the route, but add worst-surface abstention before '
            'broader replay.'
        )
    if clean_cases:
        return (
            'M805 found only tiny clean leave-surface-out points. The M803 '
            'clean point does not yet generalize at useful scale.'
        )
    return (
        'M805 found no clean leave-surface-out point. Stop selector promotion '
        'for this proposal shape.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M805 trains harmful-aware generated-bundle selectors on two surfaces',
        'and evaluates the selected threshold on the held-out surface.  This',
        'tests whether the M803 clean point is robust or surface-specific.',
        '',
        '## Best Clean Per Held-Out Surface',
        '',
        '| Held-out | Score | Model | Lambda | Gate | Clean | Applied | dMAP | '
        'dNDCG | dCUB | dO@100 | Utility |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for row in payload['best_clean_by_heldout']:
        if row is None:
            continue
        test = row['test']
        delta = test['mean_delta']
        lines.append(
            '| {heldout} | {score} | {model} | {lam:.1f} | {gate} | '
            '{clean} | {applied:.1f} | {dmap} | {dndcg} | {dcub} | '
            '{doverlap} | {utility:+.6f} |'.format(
                heldout=row['heldout'],
                score=row['score_name'],
                model=row['model'],
                lam=float(row['harm_lambda']),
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
        '| Held-out | Score | Model | Lambda | Gate | Clean | Applied | dMAP | '
        'dNDCG | Utility | Negative Tasks |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | --- |',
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
            '| {heldout} | {score} | {model} | {lam:.1f} | {gate} | '
            '{clean} | {applied:.1f} | {dmap} | {dndcg} | '
            '{utility:+.6f} | {negative} |'.format(
                heldout=row['heldout'],
                score=row['score_name'],
                model=row['model'],
                lam=float(row['harm_lambda']),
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
        for model_name in ('logistic', 'hgb')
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
        'config': {
            'feature_jsonl': str(args.feature_jsonl),
            'include_crossing_rows': bool(args.include_crossing_rows),
            'lambda_harm': lambdas,
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm805_leave_surface_out_harmful_selector_v1',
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
