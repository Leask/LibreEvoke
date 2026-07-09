#!/usr/bin/env python3
"""M809 selected-row risk profile for M807 mixed selector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m760_context_policy_task_breakdown import (  # noqa: E402
    query_keys_by_task,
    task_metrics,
)
from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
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
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)


PROFILE_FEATURES = (
    'boosted_lex_coverage_mean',
    'demoted_lex_coverage_mean',
    'lex_coverage_delta_mean',
    'source_score_mean',
    'source_score_min',
    'total_scale',
    'trace_mean_abs_at_100',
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
        default='M809 Selected Row Risk Profile',
    )
    return parser.parse_args()


def selected_wrappers(
    rows: list[dict[str, Any]],
    arrays: dict[str, Any],
    *,
    harm_cap: float,
    threshold: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    best_scores: dict[tuple[str, str], float] = {}
    for idx, row in enumerate(rows):
        score = float(arrays['score'][idx])
        harm = float(arrays['harm'][idx])
        pos = float(arrays['pos'][idx])
        if score < threshold or harm > harm_cap:
            continue
        key = (str(row['task']), str(row['query_id']))
        if key not in best_scores or score > best_scores[key]:
            best_scores[key] = score
            selected[key] = {
                **row,
                'p_harm': harm,
                'p_pos': pos,
                'selector_score': score,
            }
    return selected


def build_case(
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
    test_surface = make_eval_surface(
        name=heldout,
        query_rows_by_surface=query_rows_by_surface,
        rows_by_split={args.eval_split: test_rows_by_surface[heldout]},
    )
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
        surfaces=[test_surface],
        split=args.eval_split,
    )
    wrappers = selected_wrappers(
        test_surface['rows'][args.eval_split],
        test_arrays[heldout],
        harm_cap=float(dev['harm_cap']),
        threshold=float(dev['threshold']),
    )
    selected = {
        key: dict(wrapper['row'])
        for key, wrapper in wrappers.items()
    }
    tasks = query_keys_by_task(test_surface['query_rows'], args.eval_split)
    task_rows = [
        task_metrics(
            query_rows=test_surface['query_rows'],
            selected=selected,
            split=args.eval_split,
            task=task,
            query_ids=query_ids,
        )
        for task, query_ids in sorted(tasks.items())
    ]
    negative_tasks = {row['task'] for row in task_rows if not row['gate']}
    selected_rows = []
    for (task, query_id), wrapper in sorted(wrappers.items()):
        selected_rows.append({
            'harmful': bool(wrapper['harmful']),
            'in_negative_task': task in negative_tasks,
            'p_harm': float(wrapper['p_harm']),
            'p_pos': float(wrapper['p_pos']),
            'query_id': query_id,
            'score_name': str(wrapper['score_name']),
            'selector_score': float(wrapper['selector_score']),
            'strict_positive': bool(wrapper['strict_positive']),
            'task': task,
            'features': {
                name: wrapper['features'].get(name)
                for name in PROFILE_FEATURES
            },
        })
    return {
        'dev': dev,
        'harm_lambda': float(harm_lambda),
        'heldout': heldout,
        'negative_tasks': sorted(negative_tasks),
        'selected_rows': selected_rows,
        'task_rows': task_rows,
    }


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def avg(key: str) -> float:
        values = [float(row[key]) for row in rows]
        return float(mean(values)) if values else 0.0

    def feature_avg(name: str) -> float:
        values = [
            float(row['features'][name])
            for row in rows
            if row['features'].get(name) is not None
        ]
        return float(mean(values)) if values else 0.0

    return {
        'count': len(rows),
        'harmful_rate': (
            sum(1 for row in rows if row['harmful']) / len(rows)
            if rows else 0.0
        ),
        'mean_p_harm': avg('p_harm'),
        'mean_p_pos': avg('p_pos'),
        'mean_selector_score': avg('selector_score'),
        'strict_positive_rate': (
            sum(1 for row in rows if row['strict_positive']) / len(rows)
            if rows else 0.0
        ),
        'features': {
            name: feature_avg(name)
            for name in PROFILE_FEATURES
        },
    }


def summarize_case(case: dict[str, Any]) -> dict[str, Any]:
    selected = case['selected_rows']
    risky = [row for row in selected if row['in_negative_task']]
    safe = [row for row in selected if not row['in_negative_task']]
    return {
        'harm_lambda': case['harm_lambda'],
        'heldout': case['heldout'],
        'negative_tasks': case['negative_tasks'],
        'risky': summarize_group(risky),
        'safe': summarize_group(safe),
    }


def make_decision(summaries: list[dict[str, Any]]) -> str:
    risky = [
        summary['risky']
        for summary in summaries
        if summary['risky']['count'] > 0
    ]
    if not risky:
        return 'M809 found no selected rows in negative tasks.'
    harmful_rates = [row['harmful_rate'] for row in risky]
    if max(harmful_rates) >= 0.5:
        return (
            'M809 shows negative-task selected rows are often already '
            'query-level harmful. A stricter harmful-head cap is plausible.'
        )
    return (
        'M809 shows negative-task selected rows are not reliably labeled '
        'harmful at query level. More selector tuning is unlikely to solve '
        'the task-risk issue alone.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M809 profiles selected rows from the M807 mixed selector.  It compares',
        'rows selected inside task-level negative tasks against rows selected',
        'inside non-negative tasks.',
        '',
        '## Summary',
        '',
        '| Held-out | Lambda | Negative Tasks | Risk Rows | Risk Harmful | '
        'Risk p_harm | Safe Rows | Safe Harmful | Safe p_harm |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for summary in payload['summaries']:
        lines.append(
            '| {heldout} | {lam:.1f} | {tasks} | {risk_count} | '
            '{risk_harm:.3f} | {risk_pharm:.3f} | {safe_count} | '
            '{safe_harm:.3f} | {safe_pharm:.3f} |'.format(
                heldout=summary['heldout'],
                lam=float(summary['harm_lambda']),
                tasks=', '.join(summary['negative_tasks']) or 'None',
                risk_count=int(summary['risky']['count']),
                risk_harm=float(summary['risky']['harmful_rate']),
                risk_pharm=float(summary['risky']['mean_p_harm']),
                safe_count=int(summary['safe']['count']),
                safe_harm=float(summary['safe']['harmful_rate']),
                safe_pharm=float(summary['safe']['mean_p_harm']),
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
        build_case(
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
    summaries = [summarize_case(case) for case in cases]
    payload = {
        'cases': cases,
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
        'schema': 'm809_selected_row_risk_profile_v1',
        'summaries': summaries,
    }
    payload['decision'] = make_decision(summaries)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
