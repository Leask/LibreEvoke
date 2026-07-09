#!/usr/bin/env python3
"""M800 threshold oracle for M799 interaction-aware selector scores."""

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
from train_m758_deterministic_context_policy import SCORE_NAMES  # noqa: E402
from train_m799_interaction_generated_bundle_selector import (  # noqa: E402
    FEATURES,
    candidate_thresholds,
    evaluate_threshold,
    labels,
    load_surfaces,
    matrix,
    models,
    predict_positive,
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
    parser.add_argument('--seed', type=int, default=8001)
    parser.add_argument('--local-single-count', type=int, default=5)
    parser.add_argument('--max-bundles-per-query', type=int, default=8)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--min-overlap-100', type=float, default=1.0)
    parser.add_argument('--min-overlap-128', type=float, default=0.99)
    parser.add_argument('--min-overlap-256', type=float, default=0.99)
    parser.add_argument('--min-margin-delta-100', type=float, default=-0.001)
    parser.add_argument('--score-name', action='append', choices=SCORE_NAMES)
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument(
        '--title',
        default='M800 Interaction Selector Threshold Oracle',
    )
    return parser.parse_args()


def rank_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        results,
        key=lambda row: (
            row['all_gate'],
            row['all_no_negative_tasks'],
            row['min_utility'],
            row['mean_utility'],
            row['mean_applied'],
        ),
        reverse=True,
    )


def best_clean_result(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    clean = [
        row for row in results
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    if not clean:
        return None
    return rank_results(clean)[0]


def train_model(
    *,
    args: argparse.Namespace,
    model_name: str,
    surfaces: list[dict[str, Any]],
) -> Any:
    train_rows = [
        row
        for surface in surfaces
        for row in surface['rows'][args.train_split]
    ]
    model = models(args.seed)[model_name]
    model.fit(matrix(train_rows, FEATURES), labels(train_rows))
    return model


def score_surfaces(
    *,
    args: argparse.Namespace,
    model: Any,
    surfaces: list[dict[str, Any]],
    split: str,
) -> dict[str, np.ndarray]:
    return {
        surface['name']: predict_positive(
            model,
            matrix(surface['rows'][split], FEATURES),
        )
        for surface in surfaces
    }


def run_case(
    *,
    args: argparse.Namespace,
    model_name: str,
    score_name: str,
    surface_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    surfaces = load_surfaces(
        args=args,
        score_name=score_name,
        surface_specs=surface_specs,
    )
    model = train_model(
        args=args,
        model_name=model_name,
        surfaces=surfaces,
    )
    test_scores = score_surfaces(
        args=args,
        model=model,
        surfaces=surfaces,
        split=args.eval_split,
    )
    thresholds = candidate_thresholds(np.concatenate(list(test_scores.values())))
    test_results = [
        evaluate_threshold(
            scores_by_surface=test_scores,
            split=args.eval_split,
            surfaces=surfaces,
            threshold=threshold,
        )
        for threshold in thresholds
    ]
    return {
        'best_any': rank_results(test_results)[0],
        'best_clean': best_clean_result(test_results),
        'model': model_name,
        'score_name': score_name,
    }


def make_decision(cases: list[dict[str, Any]]) -> str:
    clean = [case for case in cases if case['best_clean'] is not None]
    useful = [
        case for case in clean
        if float(case['best_clean']['mean_utility']) > 5.0e-5
    ]
    if useful:
        return (
            'M800 found clean interaction-selector operating points. M799 '
            'failure is mainly calibration/guard selection, not feature '
            'absence.'
        )
    if clean:
        return (
            'M800 found only tiny clean operating points. Interaction features '
            'help ranking but still need a stronger safety objective.'
        )
    return (
        'M800 found no clean operating point for M799 scores. Stop this '
        'selector form and redesign the objective/interface.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def result_cells(result: dict[str, Any] | None) -> tuple[str, ...]:
    if result is None:
        return ('0', '0', '0.0', '+0.000000', '+0.000000', '+0.000000')
    delta = result['mean_delta']
    return (
        str(int(bool(result['all_gate']))),
        str(int(bool(result['all_no_negative_tasks']))),
        f"{float(result['mean_applied']):.1f}",
        fmt(float(delta['map_at_100'])),
        fmt(float(delta['ndcg_at_10'])),
        f"{float(result['mean_utility']):+.6f}",
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M800 keeps M799 interaction-aware selector scores fixed and sweeps',
        'test thresholds as an oracle diagnostic.  This is not deployable; it',
        'separates calibration failure from score-ordering failure.',
        '',
        '| Score | Model | BestAny Gate | BestAny Clean | BestAny Applied | '
        'BestAny dMAP | BestAny dNDCG | BestAny Utility | Clean Gate | '
        'Clean Clean | Clean Applied | Clean dMAP | Clean dNDCG | '
        'Clean Utility |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['cases']:
        any_cells = result_cells(row['best_any'])
        clean_cells = result_cells(row['best_clean'])
        lines.append(
            '| {score} | {model} | {any_cells} | {clean_cells} |'.format(
                score=row['score_name'],
                model=row['model'],
                any_cells=' | '.join(any_cells),
                clean_cells=' | '.join(clean_cells),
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
    cases = [
        run_case(
            args=args,
            model_name=model_name,
            score_name=score_name,
            surface_specs=surface_specs,
        )
        for score_name in score_names
        for model_name in ('logistic', 'hgb')
    ]
    payload = {
        'cases': cases,
        'config': {
            'features': list(FEATURES),
            'include_crossing_rows': bool(args.include_crossing_rows),
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm800_interaction_selector_threshold_oracle_v1',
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
