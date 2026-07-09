#!/usr/bin/env python3
"""M795 failure audit for M794 query-local bundle proposals.

M794 was clean only because the selected threshold kept almost no queries.
This audit asks whether the generated bundle pool itself contains deployable
signal, or whether the proposal shape is already too weak before selection.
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
from audit_m779_stable_bundle_oracle import METRICS  # noqa: E402
from audit_m779_stable_bundle_oracle import row_utility  # noqa: E402
from audit_m794_context_bundle_proposal_generator import (  # noqa: E402
    build_query_bundles,
    evaluate_generated_bundles,
    load_scale_rows,
    parse_surface,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import SCORE_NAMES  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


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
    parser.add_argument('--seed', type=int, default=7951)
    parser.add_argument('--local-single-count', type=int, default=5)
    parser.add_argument('--max-bundles-per-query', type=int, default=8)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--min-overlap-100', type=float, default=1.0)
    parser.add_argument('--min-overlap-128', type=float, default=0.99)
    parser.add_argument('--min-overlap-256', type=float, default=0.99)
    parser.add_argument('--min-margin-delta-100', type=float, default=-0.001)
    parser.add_argument('--score-name', action='append', choices=SCORE_NAMES)
    parser.add_argument(
        '--title',
        default='M795 Context-Bundle Failure Audit',
    )
    return parser.parse_args()


def metric_delta(row: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    return {
        metric: float(row.get(metric, 0.0)) - float(baseline.get(metric, 0.0))
        for metric in METRICS
    }


def row_query_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['task']), str(row['query_id'])


def select_best(
    rows: list[dict[str, Any]],
    *,
    baseline_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    mode: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    scores: dict[tuple[str, str], tuple[float, ...]] = {}
    for row in rows:
        key = row_query_key(row)
        baseline_key = (
            str(row['task']),
            str(row['query_id']),
            str(row['split']),
            'm549_frozen',
        )
        baseline = baseline_rows[baseline_key]
        delta = metric_delta(row, baseline)
        utility = row_utility(delta)
        if mode == 'best_utility':
            keep = True
            score = (
                utility,
                delta['map_at_100'],
                delta['ndcg_at_10'],
                delta['candidate_upper_bound'],
            )
        elif mode == 'strict_positive':
            keep = bool(row.get('query_strict_positive', False))
            score = (
                utility,
                delta['map_at_100'],
                delta['ndcg_at_10'],
                delta['candidate_upper_bound'],
            )
        elif mode == 'utility_positive':
            keep = bool(row.get('query_utility_positive', False))
            score = (
                utility,
                delta['dense_overlap_at_100'],
                delta['map_at_100'],
                delta['candidate_upper_bound'],
            )
        elif mode == 'no_dense_spend_best':
            keep = delta['dense_overlap_at_100'] >= -1.0e-12
            score = (
                utility,
                delta['map_at_100'],
                delta['ndcg_at_10'],
                delta['candidate_upper_bound'],
            )
        else:
            raise ValueError(f'unsupported mode: {mode}')
        if not keep:
            continue
        if key not in scores or score > scores[key]:
            scores[key] = score
            selected[key] = row
    return selected


def summarize_rows(
    rows: list[dict[str, Any]],
    *,
    baseline_rows: dict[tuple[str, str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    if not rows:
        return {
            'candidate_rows': 0,
            'dense_spend_rows': 0,
            'query_count': 0,
            'strict_positive_rows': 0,
            'utility_positive_rows': 0,
            'utility_quantiles': {},
        }
    utilities = []
    dense_spend_rows = 0
    for row in rows:
        baseline_key = (
            str(row['task']),
            str(row['query_id']),
            str(row['split']),
            'm549_frozen',
        )
        delta = metric_delta(row, baseline_rows[baseline_key])
        utilities.append(row_utility(delta))
        dense_spend_rows += int(delta['dense_overlap_at_100'] < -1.0e-12)
    utility_values = np.asarray(utilities, dtype=np.float64)
    return {
        'candidate_rows': len(rows),
        'dense_spend_rows': dense_spend_rows,
        'query_count': len({row_query_key(row) for row in rows}),
        'strict_positive_rows': sum(
            int(bool(row.get('query_strict_positive', False)))
            for row in rows
        ),
        'utility_positive_rows': sum(
            int(bool(row.get('query_utility_positive', False)))
            for row in rows
        ),
        'utility_quantiles': {
            'p50': float(np.quantile(utility_values, 0.50)),
            'p90': float(np.quantile(utility_values, 0.90)),
            'p99': float(np.quantile(utility_values, 0.99)),
        },
    }


def evaluate_modes(
    *,
    baseline_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    rows: list[dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    output = {}
    for mode in (
        'best_utility',
        'utility_positive',
        'no_dense_spend_best',
        'strict_positive',
    ):
        selected = select_best(
            rows,
            baseline_rows=baseline_rows,
            mode=mode,
        )
        output[mode] = evaluate_selected(
            query_rows=baseline_rows,
            selected=selected,
            split=split,
        )
    return output


def load_surface_rows(
    *,
    args: argparse.Namespace,
    score_name: str,
    surface: dict[str, Any],
) -> dict[str, Any]:
    scale_rows = load_scale_rows(surface['scale_rows'])
    query_rows = query_metric_rows(iter_jsonl(surface['query_rows']))
    bundles = build_query_bundles(
        scale_rows,
        args=args,
        score_name=score_name,
    )
    rows = evaluate_generated_bundles(
        args=args,
        bundles_by_query=bundles,
        query_rows=query_rows,
        surface_name=surface['name'],
    )
    return {
        **surface,
        'bundle_count': sum(len(value) for value in bundles.values()),
        'query_rows': query_rows,
        'rows': rows,
    }


def run_score(
    *,
    args: argparse.Namespace,
    score_name: str,
    surface_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    surfaces = []
    for surface in surface_specs:
        loaded = load_surface_rows(
            args=args,
            score_name=score_name,
            surface=surface,
        )
        split_payload = {}
        for split in (args.train_split, args.eval_split):
            rows = loaded['rows'][split]
            split_payload[split] = {
                'mode_results': evaluate_modes(
                    baseline_rows=loaded['query_rows'],
                    rows=rows,
                    split=split,
                ),
                'row_summary': summarize_rows(
                    rows,
                    baseline_rows=loaded['query_rows'],
                ),
            }
        surfaces.append({
            'bundle_count': loaded['bundle_count'],
            'name': loaded['name'],
            'splits': split_payload,
        })
    return {
        'score_name': score_name,
        'surfaces': surfaces,
    }


def mode_mean(score_payload: dict[str, Any], mode: str, split: str) -> dict[str, Any]:
    results = [
        surface['splits'][split]['mode_results'][mode]
        for surface in score_payload['surfaces']
    ]
    return {
        'all_gate': all(bool(row['gate']) for row in results),
        'all_no_negative_tasks': all(
            not row['negative_tasks']
            for row in results
        ),
        'mean_applied': float(np.mean([
            row['applied_queries'] for row in results
        ])),
        'mean_delta': {
            metric: float(np.mean([row['delta'][metric] for row in results]))
            for metric in results[0]['delta']
        },
        'mean_utility': float(np.mean([row['utility'] for row in results])),
    }


def make_decision(payload: dict[str, Any]) -> str:
    clean_strict = []
    useful_unsafe = []
    for score in payload['scores']:
        strict = mode_mean(score, 'strict_positive', 'test')
        utility = mode_mean(score, 'best_utility', 'test')
        if (
            strict['all_gate']
            and strict['all_no_negative_tasks']
            and strict['mean_utility'] > 5.0e-5
        ):
            clean_strict.append(score['score_name'])
        if utility['mean_utility'] > 5.0e-5:
            useful_unsafe.append(score['score_name'])
    if clean_strict:
        return (
            'M795 found a clean strict-positive oracle in the generated '
            'bundle pool. This route deserves a selector redesign.'
        )
    if useful_unsafe:
        return (
            'M795 found utility only in unsafe/non-strict oracle choices. '
            'The query-local bundle shape is not a deployable next route.'
        )
    return (
        'M795 found no meaningful oracle ceiling in M794 bundles. Stop this '
        'proposal shape and return to a richer retrieval-conditioned compiler.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M795 audits the M794 generated bundle pool before selector training.',
        'It separates proposal-ceiling failure from threshold-selection',
        'failure by evaluating oracle modes over the same generated rows.',
        '',
        '## Test Oracle Means',
        '',
        '| Score | Mode | Gate | Clean | Applied | dMAP | dNDCG | dRecall | '
        'dMRR | dCUB | dO@100 | Utility |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for score in payload['scores']:
        for mode in (
            'best_utility',
            'utility_positive',
            'no_dense_spend_best',
            'strict_positive',
        ):
            result = mode_mean(score, mode, 'test')
            delta = result['mean_delta']
            lines.append(
                '| {score} | {mode} | {gate} | {clean} | {applied:.1f} | '
                '{dmap} | {dndcg} | {drecall} | {dmrr} | {dcub} | '
                '{doverlap} | {utility:+.6f} |'.format(
                    score=score['score_name'],
                    mode=mode,
                    gate=int(bool(result['all_gate'])),
                    clean=int(bool(result['all_no_negative_tasks'])),
                    applied=float(result['mean_applied']),
                    dmap=fmt(float(delta['map_at_100'])),
                    dndcg=fmt(float(delta['ndcg_at_10'])),
                    drecall=fmt(float(delta['recall_at_100'])),
                    dmrr=fmt(float(delta['mrr_at_20'])),
                    dcub=fmt(float(delta['candidate_upper_bound'])),
                    doverlap=fmt(float(delta['dense_overlap_at_100'])),
                    utility=float(result['mean_utility']),
                )
            )
    lines.extend([
        '',
        '## Proposal Pool Summary',
        '',
        '| Score | Surface | Split | Bundles | Rows | Queries | Strict+ | '
        'Utility+ | Dense Spend | Utility p90 | Utility p99 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ])
    for score in payload['scores']:
        for surface in score['surfaces']:
            for split, split_payload in surface['splits'].items():
                summary = split_payload['row_summary']
                quantiles = summary['utility_quantiles']
                lines.append(
                    '| {score} | {surface} | {split} | {bundles} | {rows} | '
                    '{queries} | {strict} | {utility} | {spend} | '
                    '{p90:+.6f} | {p99:+.6f} |'.format(
                        score=score['score_name'],
                        surface=surface['name'],
                        split=split,
                        bundles=surface['bundle_count'],
                        rows=summary['candidate_rows'],
                        queries=summary['query_count'],
                        strict=summary['strict_positive_rows'],
                        utility=summary['utility_positive_rows'],
                        spend=summary['dense_spend_rows'],
                        p90=float(quantiles.get('p90', 0.0)),
                        p99=float(quantiles.get('p99', 0.0)),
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
    payload = {
        'config': {
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm795_context_bundle_failure_audit_v1',
        'scores': [
            run_score(
                args=args,
                score_name=score_name,
                surface_specs=surface_specs,
            )
            for score_name in score_names
        ],
    }
    payload['decision'] = make_decision(payload)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
