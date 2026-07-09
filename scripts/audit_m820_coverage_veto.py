#!/usr/bin/env python3
"""M820 coverage veto for M816 base-selected queries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import evaluate_selected  # noqa: E402
from audit_m794_context_bundle_proposal_generator import parse_surface  # noqa: E402
from audit_m807_mixed_score_family_selector import (  # noqa: E402
    all_score_names,
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
)
from audit_m815_pairwise_oracle_separability import (  # noqa: E402
    build_pairs,
    grouped_rows,
    is_safe_positive,
    models,
)
from audit_m815b_pairwise_winner_selector_replay import (  # noqa: E402
    fmt,
    score_groups,
)
from audit_m815c_pairwise_ranker_abstention_replay import (  # noqa: E402
    abstain_matrix,
    fit_abstainer,
    predict_abstainer,
    summarize_selected_tasks,
)
from audit_m816_safe_existence_separability import (  # noqa: E402
    build_model as build_existence_model,
    make_examples,
)
from audit_m816b_existence_guarded_replay import (  # noqa: E402
    combine_probabilities,
    predict_existence_for_scored,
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
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--seed', type=int, default=8162)
    parser.add_argument('--base-threshold', type=float, default=0.50)
    parser.add_argument('--ranker-model', default='hgb', choices=['hgb', 'logistic'])
    parser.add_argument(
        '--abstain-model',
        default='hgb',
        choices=['hgb', 'logistic', 'consensus'],
    )
    parser.add_argument(
        '--existence-model',
        default='hgb',
        choices=['hgb', 'logistic'],
    )
    parser.add_argument(
        '--combine',
        default='product',
        choices=['product', 'min', 'existence_only'],
    )
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--max-losers-per-query', type=int, default=12)
    parser.add_argument('--risk-penalty', type=float, default=4.0)
    parser.add_argument(
        '--title',
        default='M820 Coverage Veto',
    )
    return parser.parse_args()


def selected_by_veto(
    scored_rows: list[dict[str, Any]],
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    existence_floor: float,
    existence_prob: np.ndarray,
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    selected: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for item, base, existence in zip(
        scored_rows,
        base_prob,
        existence_prob,
        strict=True,
    ):
        if float(base) < base_threshold:
            continue
        if float(existence) < existence_floor:
            continue
        surface, task, query_id = item['key']
        selected.setdefault(surface, {})[(task, query_id)] = dict(item['row']['row'])
    return selected


def evaluate_floor(
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    existence_floor: float,
    existence_prob: np.ndarray,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    scored_rows: list[dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    selected_by_surface = selected_by_veto(
        scored_rows,
        base_prob=base_prob,
        base_threshold=base_threshold,
        existence_floor=existence_floor,
        existence_prob=existence_prob,
    )
    surface_results = {}
    for surface in sorted({row['key'][0] for row in scored_rows}):
        surface_results[surface] = evaluate_selected(
            query_rows=query_rows_by_surface[surface],
            selected=selected_by_surface.get(surface, {}),
            split=split,
        )
    utilities = [
        float(row['utility']) for row in surface_results.values()
    ]
    clean = all(
        bool(row['gate']) and not row['negative_tasks']
        for row in surface_results.values()
    )
    return {
        'clean': clean,
        'existence_floor': existence_floor,
        'mean_utility': float(np.mean(utilities)) if utilities else 0.0,
        'surface_results': surface_results,
    }


def floor_candidates(values: np.ndarray) -> list[float]:
    if values.size == 0:
        return [0.0]
    candidates = {float(np.quantile(values, q)) for q in np.linspace(0, 0.99, 48)}
    candidates.add(float(np.min(values)) - 1.0e-6)
    candidates.add(float(np.max(values)) + 1.0e-6)
    return sorted(candidates)


def floor_score(row: dict[str, Any], *, risk_penalty: float) -> float:
    penalty = 0.0 if row['clean'] else risk_penalty
    negative_tasks = sum(
        len(result['negative_tasks'])
        for result in row['surface_results'].values()
    )
    penalty += risk_penalty * float(negative_tasks)
    return float(row['mean_utility']) - penalty


def choose_floor(
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    existence_prob: np.ndarray,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    risk_penalty: float,
    scored_rows: list[dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    base_mask = base_prob >= base_threshold
    values = existence_prob[base_mask]
    cases = [
        evaluate_floor(
            base_prob=base_prob,
            base_threshold=base_threshold,
            existence_floor=floor,
            existence_prob=existence_prob,
            query_rows_by_surface=query_rows_by_surface,
            scored_rows=scored_rows,
            split=split,
        )
        for floor in floor_candidates(values)
    ]
    clean_cases = [row for row in cases if row['clean']]
    pool = clean_cases or cases
    pool.sort(
        key=lambda row: floor_score(row, risk_penalty=risk_penalty),
        reverse=True,
    )
    best = dict(pool[0])
    best['clean_floor_available'] = bool(clean_cases)
    best['candidate_count'] = len(cases)
    return best


def make_state(
    *,
    args: argparse.Namespace,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    score_names: Sequence[str],
) -> dict[str, Any]:
    x_pair, y_pair, stats = build_pairs(
        groups,
        max_losers_per_query=args.max_losers_per_query,
        score_names=score_names,
    )
    ranker = models(args.seed)[args.ranker_model]
    ranker.fit(x_pair, y_pair)
    scored = score_groups(ranker, groups, score_names=score_names)
    x_abstain = abstain_matrix(scored, score_names=score_names)
    y_abstain = np.asarray([
        int(item['safe_positive']) for item in scored
    ], dtype=np.int64)
    abstainer = fit_abstainer(
        model_name=args.abstain_model,
        seed=args.seed + 17,
        x_train=x_abstain,
        y_train=y_abstain,
    )
    x_exist, y_exist, _ = make_examples(groups, score_names=score_names)
    existence_model = build_existence_model(args.seed + 31, args.existence_model)
    existence_model.fit(x_exist, y_exist)
    return {
        'abstainer': abstainer,
        'existence_model': existence_model,
        'ranker': ranker,
        'stats': stats,
    }


def score_state(
    *,
    args: argparse.Namespace,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    score_names: Sequence[str],
    state: dict[str, Any],
) -> dict[str, Any]:
    scored = score_groups(state['ranker'], groups, score_names=score_names)
    top_prob = predict_abstainer(
        state['abstainer'],
        abstain_matrix(scored, score_names=score_names),
    )
    existence_prob = predict_existence_for_scored(
        state['existence_model'],
        groups,
        scored,
        score_names=score_names,
    )
    base_prob = combine_probabilities(
        mode=args.combine,
        existence_prob=existence_prob,
        top_prob=top_prob,
    )
    return {
        'base_prob': base_prob,
        'existence_prob': existence_prob,
        'scored': scored,
        'top_prob': top_prob,
    }


def summarize(
    scored_rows: list[dict[str, Any]],
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    existence_floor: float,
    existence_prob: np.ndarray,
) -> dict[str, Any]:
    base_selected = []
    selected = []
    for item, base, existence in zip(
        scored_rows,
        base_prob,
        existence_prob,
        strict=True,
    ):
        if float(base) >= base_threshold:
            base_selected.append(item)
        if float(base) >= base_threshold and float(existence) >= existence_floor:
            selected.append(item)
    return {
        'base_selected_count': len(base_selected),
        'coverage_vetoed_count': len(base_selected) - len(selected),
        'query_count': len(scored_rows),
        'safe_positive_rate': float(np.mean([
            item['safe_positive'] for item in selected
        ])) if selected else 0.0,
        'selected_count': len(selected),
        'selection_rate': len(selected) / max(1, len(scored_rows)),
    }


def task_summary(
    scored_rows: list[dict[str, Any]],
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    existence_floor: float,
    existence_prob: np.ndarray,
) -> dict[str, dict[str, Any]]:
    selected = []
    for item, base, existence in zip(
        scored_rows,
        base_prob,
        existence_prob,
        strict=True,
    ):
        if float(base) >= base_threshold and float(existence) >= existence_floor:
            selected.append(item)
    return summarize_selected_tasks(
        selected,
        np.ones(len(selected), dtype=float),
        threshold=0.5,
    )


def run_case(
    *,
    args: argparse.Namespace,
    heldout: str,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    rows: list[dict[str, Any]],
    score_names: Sequence[str],
    surface_names: set[str],
) -> dict[str, Any]:
    train_groups = grouped_rows(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        split=args.train_split,
        surfaces=surface_names - {heldout},
    )
    eval_groups = grouped_rows(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        split=args.eval_split,
        surfaces={heldout},
    )
    state = make_state(args=args, groups=train_groups, score_names=score_names)
    train_state = score_state(
        args=args,
        groups=train_groups,
        score_names=score_names,
        state=state,
    )
    eval_state = score_state(
        args=args,
        groups=eval_groups,
        score_names=score_names,
        state=state,
    )
    floor_info = choose_floor(
        base_prob=train_state['base_prob'],
        base_threshold=args.base_threshold,
        existence_prob=train_state['existence_prob'],
        query_rows_by_surface=query_rows_by_surface,
        risk_penalty=args.risk_penalty,
        scored_rows=train_state['scored'],
        split=args.train_split,
    )
    floor = float(floor_info['existence_floor'])
    eval_result_all = evaluate_floor(
        base_prob=eval_state['base_prob'],
        base_threshold=args.base_threshold,
        existence_floor=floor,
        existence_prob=eval_state['existence_prob'],
        query_rows_by_surface=query_rows_by_surface,
        scored_rows=eval_state['scored'],
        split=args.eval_split,
    )
    eval_result = eval_result_all['surface_results'][heldout]
    return {
        'eval_result': eval_result,
        'eval_summary': summarize(
            eval_state['scored'],
            base_prob=eval_state['base_prob'],
            base_threshold=args.base_threshold,
            existence_floor=floor,
            existence_prob=eval_state['existence_prob'],
        ),
        'eval_task_summary': task_summary(
            eval_state['scored'],
            base_prob=eval_state['base_prob'],
            base_threshold=args.base_threshold,
            existence_floor=floor,
            existence_prob=eval_state['existence_prob'],
        ),
        'existence_floor': floor,
        'floor_info': floor_info,
        'heldout': heldout,
        'train_stats': state['stats'],
    }


def make_decision(cases: list[dict[str, Any]]) -> str:
    useful_clean = [
        row for row in cases
        if row['eval_result']['gate']
        and not row['eval_result']['negative_tasks']
        and row['eval_result']['utility'] > 5.0e-5
    ]
    if len(useful_clean) == len(cases):
        return (
            'M820 passed common useful clean replay. Coverage veto is a '
            'deployable guard for the M816 base selector.'
        )
    clean = [
        row for row in cases
        if row['eval_result']['gate']
        and not row['eval_result']['negative_tasks']
    ]
    if len(clean) == len(cases):
        return (
            'M820 passed clean replay but utility is too small. Coverage veto '
            'is useful for safety but not enough for a recall breakthrough.'
        )
    return (
        'M820 did not pass clean replay. Query-level coverage veto cannot '
        'reliably remove no-safe residuals.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M820 applies a separate safe-existence floor to M816 floor-selected',
        'queries.  It targets no-safe residuals such as seed7643/nfcorpus',
        'PLAIN-660 without changing the ranker or proposal pool.',
        '',
        '## Held-out Replay',
        '',
        '| Held-out | Existence Floor | Clean | Applied | Vetoed | dMAP | '
        'dNDCG | dMRR | dCUB | Utility | Safe Rate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for row in payload['cases']:
        result = row['eval_result']
        delta = result['delta']
        summary = row['eval_summary']
        lines.append(
            '| {heldout} | {floor:.4f} | {clean} | {applied} | {vetoed} | '
            '{dmap} | {dndcg} | {dmrr} | {dcub} | {utility:+.6f} | '
            '{safe:.3f} |'.format(
                heldout=row['heldout'],
                floor=float(row['existence_floor']),
                clean=int(bool(result['gate']) and not result['negative_tasks']),
                applied=int(result['applied_queries']),
                vetoed=int(summary['coverage_vetoed_count']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                utility=float(result['utility']),
                safe=float(summary['safe_positive_rate']),
            )
        )
    lines.extend([
        '',
        '## Held-out Selected Task Summary',
        '',
        '| Held-out | Task | Selected | Safe Rate | Mean Utility | Sum Utility |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['cases']:
        for task, summary in row['eval_task_summary'].items():
            lines.append(
                '| {heldout} | {task} | {selected} | {safe_rate:.3f} | '
                '{mean_utility:+.6f} | {sum_utility:+.6f} |'.format(
                    heldout=row['heldout'],
                    task=task,
                    selected=int(summary['selected_count']),
                    safe_rate=float(summary['safe_positive_rate']),
                    mean_utility=float(summary['mean_utility']),
                    sum_utility=float(summary['sum_utility']),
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
    rows = filter_rows(rows, include_crossing_rows=args.include_crossing_rows)
    score_names = all_score_names(rows)
    cases = [
        run_case(
            args=args,
            heldout=heldout,
            query_rows_by_surface=query_rows_by_surface,
            rows=rows,
            score_names=score_names,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
    ]
    payload = {
        'base_threshold': args.base_threshold,
        'cases': cases,
        'decision': make_decision(cases),
        'feature_jsonl': str(args.feature_jsonl),
        'schema': 'm820_coverage_veto_v1',
    }
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_markdown(args.output_md, args.title, payload)
    return payload


if __name__ == '__main__':
    result = run(parse_args())
    print(json.dumps({
        'decision': result['decision'],
        'schema': result['schema'],
    }, ensure_ascii=False, sort_keys=True))
