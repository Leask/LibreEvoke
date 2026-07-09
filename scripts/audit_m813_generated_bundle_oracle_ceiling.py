#!/usr/bin/env python3
"""M813 generated-bundle oracle ceiling audit."""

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
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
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
    parser.add_argument('--split', action='append', default=None)
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument(
        '--title',
        default='M813 Generated-Bundle Oracle Ceiling',
    )
    return parser.parse_args()


def utility(delta: dict[str, float]) -> float:
    return float(
        delta['map_at_100']
        + delta['ndcg_at_10']
        + 0.2 * delta['mrr_at_20']
        + 0.5 * delta['candidate_upper_bound']
        + 0.2 * delta['recall_at_100']
    )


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


def row_score(row: dict[str, Any], *, mode: str) -> float:
    delta = row['delta']
    if mode == 'safe_positive':
        if risk_amount(delta) > 0.0 or utility(delta) <= 0.0:
            return -1.0e9
        return utility(delta)
    if mode == 'strict_positive':
        if not row['strict_positive']:
            return -1.0e9
        return utility(delta)
    if mode == 'unrestricted':
        return utility(delta) - 5.0 * risk_amount(delta)
    raise ValueError(f'unknown mode: {mode}')


def select_oracle(
    rows: list[dict[str, Any]],
    *,
    mode: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    best_score: dict[tuple[str, str], float] = {}
    for row in rows:
        score = row_score(row, mode=mode)
        if score <= -1.0e8:
            continue
        key = (str(row['task']), str(row['query_id']))
        if key not in best_score or score > best_score[key]:
            best_score[key] = score
            selected[key] = dict(row['row'])
    return selected


def run_case(
    *,
    include_crossing_rows: bool,
    mode: str,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    rows: list[dict[str, Any]],
    split: str,
    surface: str,
) -> dict[str, Any]:
    surface_rows = [
        row for row in rows
        if row['surface'] == surface and row['split'] == split
    ]
    filtered = filter_rows(
        surface_rows,
        include_crossing_rows=include_crossing_rows,
    )
    selected = select_oracle(filtered, mode=mode)
    result = evaluate_selected(
        query_rows=query_rows_by_surface[surface],
        selected=selected,
        split=split,
    )
    query_count = len({
        (row['task'], row['query_id']) for row in filtered
    })
    positive_rows = sum(
        1 for row in filtered
        if utility(row['delta']) > 0.0 and risk_amount(row['delta']) == 0.0
    )
    risky_positive_rows = sum(
        1 for row in filtered
        if utility(row['delta']) > 0.0 and risk_amount(row['delta']) > 0.0
    )
    return {
        'mode': mode,
        'positive_rows': positive_rows,
        'query_count': query_count,
        'result': result,
        'risky_positive_rows': risky_positive_rows,
        'row_count': len(filtered),
        'split': split,
        'surface': surface,
    }


def make_decision(cases: list[dict[str, Any]]) -> str:
    safe_cases = [
        row for row in cases
        if row['mode'] == 'safe_positive'
    ]
    useful_clean = [
        row for row in safe_cases
        if row['result']['gate']
        and not row['result']['negative_tasks']
        and row['result']['utility'] > 5.0e-5
    ]
    if useful_clean:
        return (
            'M813 found a clean useful safe-oracle ceiling. The proposal pool '
            'has enough signal; M812 failed because supervision/modeling is '
            'not extracting the safe subset.'
        )
    weak = [
        row for row in safe_cases
        if row['result']['gate'] and not row['result']['negative_tasks']
    ]
    if weak:
        return (
            'M813 found clean but weak safe-oracle signal. More selector '
            'training is unlikely to produce a large breakthrough without '
            'better generated bundles.'
        )
    return (
        'M813 found no clean safe-oracle ceiling. The bottleneck is the '
        'generated-bundle proposal/data surface, not just the selector loss.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M813 measures whether the current generated-bundle pool contains a',
        'deployable safe oracle.  If the safe oracle is weak or absent, more',
        'selector tuning cannot be the main breakthrough path.',
        '',
        '## Results',
        '',
        '| Surface | Split | Mode | Gate | Clean | Applied | dMAP | dNDCG | '
        'dMRR | dCUB | dO@100 | Utility | Pos Rows | Risky Pos Rows |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['cases']:
        result = row['result']
        delta = result['delta']
        lines.append(
            '| {surface} | {split} | {mode} | {gate} | {clean} | {applied} | '
            '{dmap} | {dndcg} | {dmrr} | {dcub} | {doverlap} | '
            '{utility:+.6f} | {pos_rows} | {risky_pos_rows} |'.format(
                surface=row['surface'],
                split=row['split'],
                mode=row['mode'],
                gate=int(bool(result['gate'])),
                clean=int(not result['negative_tasks']),
                applied=int(result['applied_queries']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                doverlap=fmt(float(delta['dense_overlap_at_100'])),
                utility=float(result['utility']),
                pos_rows=int(row['positive_rows']),
                risky_pos_rows=int(row['risky_positive_rows']),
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
    surface_names = [surface['name'] for surface in surface_specs]
    query_rows_by_surface = load_query_rows(surface_specs)
    rows = annotate_rows(
        iter_feature_rows(args.feature_jsonl),
        query_rows_by_surface=query_rows_by_surface,
    )
    splits = args.split or ['dev', 'test']
    cases = [
        run_case(
            include_crossing_rows=args.include_crossing_rows,
            mode=mode,
            query_rows_by_surface=query_rows_by_surface,
            rows=rows,
            split=split,
            surface=surface,
        )
        for surface in surface_names
        for split in splits
        for mode in ('safe_positive', 'strict_positive', 'unrestricted')
    ]
    payload = {
        'cases': cases,
        'config': {
            'feature_jsonl': str(args.feature_jsonl),
            'include_crossing_rows': bool(args.include_crossing_rows),
            'splits': splits,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm813_generated_bundle_oracle_ceiling_v1',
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
