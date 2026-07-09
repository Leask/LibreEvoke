#!/usr/bin/env python3
"""M808 task-risk audit for M807 mixed score-family selector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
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
    select_by_policy,
    select_policy,
    split_rows_by_surface,
    train_models,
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
        default='M808 Mixed Selector Task-Risk Audit',
    )
    return parser.parse_args()


def selected_for_case(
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
    selected = select_by_policy(
        test_surface['rows'][args.eval_split],
        test_arrays[heldout],
        harm_cap=float(dev['harm_cap']),
        threshold=float(dev['threshold']),
    )
    return {
        'dev': dev,
        'heldout': heldout,
        'selected': selected,
        'test_surface': test_surface,
    }


def task_rows_for_case(
    *,
    args: argparse.Namespace,
    case: dict[str, Any],
    harm_lambda: float,
) -> dict[str, Any]:
    query_rows = case['test_surface']['query_rows']
    tasks = query_keys_by_task(query_rows, args.eval_split)
    task_rows = [
        task_metrics(
            query_rows=query_rows,
            selected=case['selected'],
            split=args.eval_split,
            task=task,
            query_ids=query_ids,
        )
        for task, query_ids in sorted(tasks.items())
    ]
    task_rows.sort(
        key=lambda row: (
            row['gate'],
            row['delta']['map_at_100'],
            row['delta']['ndcg_at_10'],
        )
    )
    return {
        'dev': case['dev'],
        'harm_lambda': float(harm_lambda),
        'heldout': case['heldout'],
        'negative_tasks': [
            row['task'] for row in task_rows if not row['gate']
        ],
        'task_rows': task_rows,
    }


def make_decision(cases: list[dict[str, Any]]) -> str:
    negatives = {
        (case['heldout'], task)
        for case in cases
        for task in case['negative_tasks']
    }
    if not negatives:
        return 'M808 found no task-level risk for audited configs.'
    if len(negatives) <= 4:
        return (
            'M808 found concentrated task-level risk. A task-risk or '
            'query-risk abstention audit is justified before stopping M807.'
        )
    return (
        'M808 found broad task-level risk. Do not keep optimizing the mixed '
        'selector without a stronger supervision source.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M808 rebuilds the M807 mixed selector for selected common lambdas and',
        'prints per-task deltas.  The goal is to distinguish concentrated',
        'task-risk from broad unsafe behavior.',
        '',
        '## Negative Task Summary',
        '',
        '| Held-out | Lambda | Negative Tasks |',
        '| --- | ---: | --- |',
    ]
    for case in payload['cases']:
        lines.append(
            '| {heldout} | {lam:.1f} | {tasks} |'.format(
                heldout=case['heldout'],
                lam=float(case['harm_lambda']),
                tasks=', '.join(case['negative_tasks']) or 'None',
            )
        )
    lines.extend([
        '',
        '## Worst Task Rows',
        '',
        '| Held-out | Lambda | Task | Gate | Applied | dMAP | dNDCG | dMRR | '
        'dCUB | dO@100 |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ])
    for case in payload['cases']:
        for row in case['task_rows'][:10]:
            delta = row['delta']
            lines.append(
                '| {heldout} | {lam:.1f} | {task} | {gate} | {applied} | '
                '{dmap} | {dndcg} | {dmrr} | {dcub} | {doverlap} |'.format(
                    heldout=case['heldout'],
                    lam=float(case['harm_lambda']),
                    task=row['task'],
                    gate=int(bool(row['gate'])),
                    applied=int(row['applied_queries']),
                    dmap=fmt(float(delta['map_at_100'])),
                    dndcg=fmt(float(delta['ndcg_at_10'])),
                    dmrr=fmt(float(delta['mrr_at_20'])),
                    dcub=fmt(float(delta['candidate_upper_bound'])),
                    doverlap=fmt(float(delta['dense_overlap_at_100'])),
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
    cases = []
    for harm_lambda in lambdas:
        for heldout in sorted(surface_names):
            case = selected_for_case(
                args=args,
                harm_lambda=harm_lambda,
                heldout=heldout,
                query_rows_by_surface=query_rows_by_surface,
                rows=rows,
                score_names=score_names,
                surface_names=surface_names,
            )
            cases.append(
                task_rows_for_case(
                    args=args,
                    case=case,
                    harm_lambda=harm_lambda,
                )
            )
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
        'schema': 'm808_mixed_selector_task_risk_v1',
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
