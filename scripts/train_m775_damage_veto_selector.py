#!/usr/bin/env python3
"""M775 damage-veto accept selector.

This is a bounded follow-up to M774.  It trains the same global selector, then
searches one global qrels-free damage veto on dev surfaces before replaying on
test surfaces.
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

from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m774_failure_aware_accept_selector import (  # noqa: E402
    DEFAULT_TASKS,
    evaluate_selected,
    feature_names,
    fmt,
    labels,
    load_surface,
    matrix,
    models,
    parse_surface,
    predict_positive,
)


VETO_FEATURES = (
    'cross_rate_at_10',
    'cross_rate_at_20',
    'cross_rate_at_50',
    'cross_rate_at_100',
    'cross_rate_at_128',
    'cross_rate_at_256',
    'trace_mean_abs_at_20',
    'trace_mean_abs_at_50',
    'trace_mean_abs_at_100',
    'trace_mean_drop_at_50',
    'trace_mean_drop_at_100',
    'trace_p95_abs_at_100',
    'trace_p95_abs_at_256',
    'rr_min_delta_at_50',
    'rr_min_delta_at_100',
    'rr_mean_delta_at_100',
    'tail_abs_share_at_100',
    'entropy_delta_at_100',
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
    parser.add_argument('--seed', type=int, default=7751)
    parser.add_argument('--title', default='M775 Damage-Veto Selector')
    return parser.parse_args()


def score_thresholds(scores: np.ndarray) -> list[float]:
    quantiles = np.linspace(0.55, 0.995, 32)
    return sorted({float(np.quantile(scores, q)) for q in quantiles})


def feature_thresholds(rows: list[dict[str, Any]], feature: str) -> list[float]:
    values = np.asarray(
        [row['features'][feature] for row in rows if feature in row['features']],
        dtype=np.float64,
    )
    if values.size == 0:
        return []
    quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)
    return sorted({float(np.quantile(values, q)) for q in quantiles})


def keep_by_veto(row: dict[str, Any], veto: dict[str, Any] | None) -> bool:
    if veto is None:
        return True
    value = row['features'].get(veto['feature'])
    if value is None:
        return False
    if veto['mode'] == 'le':
        return float(value) <= float(veto['threshold'])
    if veto['mode'] == 'ge':
        return float(value) >= float(veto['threshold'])
    raise ValueError(f"unsupported veto mode: {veto['mode']}")


def selected_by_policy(
    *,
    rows: list[dict[str, Any]],
    scores: np.ndarray,
    score_threshold: float,
    veto: dict[str, Any] | None,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected = {}
    for row, score in zip(rows, scores, strict=True):
        if float(score) < score_threshold:
            continue
        if not keep_by_veto(row, veto):
            continue
        selected[row['key']] = row['row']
    return selected


def evaluate_policy(
    *,
    scores_by_surface: dict[str, np.ndarray],
    score_threshold: float,
    split: str,
    surfaces: list[dict[str, Any]],
    veto: dict[str, Any] | None,
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        selected = selected_by_policy(
            rows=surface['rows'][split],
            scores=scores_by_surface[surface['name']],
            score_threshold=score_threshold,
            veto=veto,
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
        'score_threshold': score_threshold,
        'surface_results': results,
        'veto': veto,
    }


def veto_specs(rows: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    specs: list[dict[str, Any] | None] = [None]
    for feature in VETO_FEATURES:
        thresholds = feature_thresholds(rows, feature)
        if not thresholds:
            continue
        modes = ('le',)
        if feature.startswith('rr_'):
            modes = ('ge',)
        elif feature.startswith('entropy_delta'):
            modes = ('le', 'ge')
        for mode in modes:
            for threshold in thresholds:
                specs.append({
                    'feature': feature,
                    'mode': mode,
                    'threshold': threshold,
                })
    return specs


def train_and_search(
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
    model.fit(matrix(train_rows, feature_names_), labels(train_rows, label))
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
    score_values = score_thresholds(np.concatenate(list(dev_scores.values())))
    specs = veto_specs(train_rows)
    dev_results = []
    for score_threshold in score_values:
        for veto in specs:
            dev_results.append(evaluate_policy(
                scores_by_surface=dev_scores,
                score_threshold=score_threshold,
                split=args.train_split,
                surfaces=surfaces,
                veto=veto,
            ))
    valid = [
        row for row in dev_results
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    ranked = valid or dev_results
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
    test = evaluate_policy(
        scores_by_surface=test_scores,
        score_threshold=float(best_dev['score_threshold']),
        split=args.eval_split,
        surfaces=surfaces,
        veto=best_dev['veto'],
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
            'M775 found no clean damage-veto selector; selector route needs '
            'task-damage constraints or a new proposal surface.'
        )
    best = max(passing, key=lambda row: row['test']['mean_utility'])
    if best['test']['mean_utility'] <= 5.0e-5:
        return (
            'M775 passes only at diagnostic scale; do not promote before a '
            'larger native replay.'
        )
    return 'M775 found a clean damage-veto selector worth broader replay.'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M775 adds one global qrels-free damage veto on top of the M774',
        'selector score.  The veto is selected on dev surfaces and replayed',
        'unchanged on test surfaces.',
        '',
        '## Test Results',
        '',
        '| Model | Label | Gate | Clean | Applied | dMAP | dNDCG | dMRR | '
        'dCUB | dO@100 | Utility | Veto | Negative Surfaces |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | --- | --- |',
    ]
    for row in payload['candidates']:
        test = row['test']
        delta = test['mean_delta']
        negative = []
        for surface, result in test['surface_results'].items():
            if result['negative_tasks']:
                negative.append(
                    f"{surface}:{','.join(result['negative_tasks'])}"
                )
        veto = test['veto']
        veto_text = 'None'
        if veto is not None:
            veto_text = (
                f"{veto['feature']} {veto['mode']} "
                f"{float(veto['threshold']):.6g}"
            )
        lines.append(
            '| {model} | {label} | {gate} | {clean} | {applied:.1f} | '
            '{dmap} | {dndcg} | {dmrr} | {dcub} | {doverlap} | '
            '{utility:+.6f} | `{veto}` | {negative} |'.format(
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
                veto=veto_text,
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
            candidates.append(train_and_search(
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
            'policy_json': str(args.policy_json),
            'surfaces': [
                {
                    'name': parse_surface(raw)['name'],
                    'raw': raw,
                }
                for raw in args.surface
            ],
            'veto_features': VETO_FEATURES,
        },
        'schema': 'm775_damage_veto_selector_v1',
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
