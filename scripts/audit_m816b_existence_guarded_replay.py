#!/usr/bin/env python3
"""M816B existence-guarded pairwise selector replay."""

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
    models,
)
from audit_m815b_pairwise_winner_selector_replay import (  # noqa: E402
    fmt,
    score_groups,
)
from audit_m815c_pairwise_ranker_abstention_replay import (  # noqa: E402
    abstain_matrix,
    build_abstain_model,
    evaluate_probability_threshold,
    fit_abstainer,
    predict_abstainer,
    summarize,
    summarize_selected_tasks,
    threshold_candidates,
    threshold_score,
)
from audit_m816_safe_existence_separability import (  # noqa: E402
    build_model as build_existence_model,
    make_examples,
    query_vector,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m803_harmful_aware_generated_selector import (  # noqa: E402
    predict_positive,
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
    parser.add_argument('--threshold-floor', type=float, default=0.0)
    parser.add_argument(
        '--title',
        default='M816B Existence-Guarded Pairwise Replay',
    )
    return parser.parse_args()


def predict_existence_for_scored(
    model: Any,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    scored_rows: list[dict[str, Any]],
    *,
    score_names: Sequence[str],
) -> np.ndarray:
    vectors = [
        query_vector(groups[row['key']], score_names=score_names)
        for row in scored_rows
    ]
    return predict_positive(model, np.asarray(vectors, dtype=np.float32))


def combine_probabilities(
    *,
    mode: str,
    existence_prob: np.ndarray,
    top_prob: np.ndarray,
) -> np.ndarray:
    if mode == 'product':
        return existence_prob * top_prob
    if mode == 'min':
        return np.minimum(existence_prob, top_prob)
    if mode == 'existence_only':
        return existence_prob
    raise ValueError(f'unknown combine mode: {mode}')


def choose_threshold(
    *,
    probabilities: np.ndarray,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    scored_rows: list[dict[str, Any]],
    split: str,
    risk_penalty: float,
) -> dict[str, Any]:
    cases = [
        evaluate_probability_threshold(
            probabilities=probabilities,
            query_rows_by_surface=query_rows_by_surface,
            scored_rows=scored_rows,
            split=split,
            threshold=threshold,
        )
        for threshold in threshold_candidates(probabilities)
    ]
    clean_cases = [row for row in cases if row['clean']]
    pool = clean_cases or cases
    pool.sort(
        key=lambda row: threshold_score(row, risk_penalty=risk_penalty),
        reverse=True,
    )
    best = dict(pool[0])
    best['clean_threshold_available'] = bool(clean_cases)
    best['candidate_count'] = len(cases)
    return best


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
    x_pair, y_pair, train_stats = build_pairs(
        train_groups,
        max_losers_per_query=args.max_losers_per_query,
        score_names=score_names,
    )
    ranker = models(args.seed)[args.ranker_model]
    ranker.fit(x_pair, y_pair)
    train_scored = score_groups(
        ranker,
        train_groups,
        score_names=score_names,
    )
    eval_scored = score_groups(
        ranker,
        eval_groups,
        score_names=score_names,
    )

    x_abstain = abstain_matrix(train_scored, score_names=score_names)
    y_abstain = np.asarray([
        int(row['safe_positive']) for row in train_scored
    ], dtype=np.int64)
    abstainer = fit_abstainer(
        model_name=args.abstain_model,
        seed=args.seed + 17,
        x_train=x_abstain,
        y_train=y_abstain,
    )
    train_top_prob = predict_abstainer(abstainer, x_abstain)
    eval_top_prob = predict_abstainer(
        abstainer,
        abstain_matrix(eval_scored, score_names=score_names),
    )

    x_exist, y_exist, _ = make_examples(
        train_groups,
        score_names=score_names,
    )
    existence_model = build_existence_model(args.seed + 31, args.existence_model)
    existence_model.fit(x_exist, y_exist)
    train_existence_prob = predict_existence_for_scored(
        existence_model,
        train_groups,
        train_scored,
        score_names=score_names,
    )
    eval_existence_prob = predict_existence_for_scored(
        existence_model,
        eval_groups,
        eval_scored,
        score_names=score_names,
    )

    train_prob = combine_probabilities(
        mode=args.combine,
        existence_prob=train_existence_prob,
        top_prob=train_top_prob,
    )
    eval_prob = combine_probabilities(
        mode=args.combine,
        existence_prob=eval_existence_prob,
        top_prob=eval_top_prob,
    )
    threshold_info = choose_threshold(
        probabilities=train_prob,
        query_rows_by_surface=query_rows_by_surface,
        scored_rows=train_scored,
        split=args.train_split,
        risk_penalty=args.risk_penalty,
    )
    threshold = max(float(threshold_info['threshold']), args.threshold_floor)
    eval_threshold = evaluate_probability_threshold(
        probabilities=eval_prob,
        query_rows_by_surface=query_rows_by_surface,
        scored_rows=eval_scored,
        split=args.eval_split,
        threshold=threshold,
    )
    eval_oracle_threshold = choose_threshold(
        probabilities=eval_prob,
        query_rows_by_surface=query_rows_by_surface,
        scored_rows=eval_scored,
        split=args.eval_split,
        risk_penalty=args.risk_penalty,
    )
    return {
        'eval_result': eval_threshold['surface_results'][heldout],
        'eval_oracle_threshold_info': eval_oracle_threshold,
        'eval_summary': summarize(
            eval_scored,
            eval_prob,
            threshold=threshold,
        ),
        'eval_task_summary': summarize_selected_tasks(
            eval_scored,
            eval_prob,
            threshold=threshold,
        ),
        'heldout': heldout,
        'threshold': threshold,
        'threshold_info': threshold_info,
        'threshold_floor': args.threshold_floor,
        'train_stats': train_stats,
        'train_summary': summarize(
            train_scored,
            train_prob,
            threshold=threshold,
        ),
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
            'M816B passed common clean held-out replay. Query-level '
            'safe-existence is a valid guard for generated bundle selection.'
        )
    partial = [
        row for row in cases
        if row['eval_result']['utility'] > 0.0
    ]
    if partial:
        return (
            'M816B improves selector safety but remains partial. Keep the '
            'existence guard, then inspect remaining failed task/query modes.'
        )
    return (
        'M816B did not convert safe-existence signal into native replay gains. '
        'The top-bundle selector or proposal family remains the bottleneck.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M816B combines a query-level safe-existence model with the M815',
        'pairwise top-bundle selector and top-bundle abstainer.',
        '',
        '## Held-out Replay',
        '',
        '| Held-out | Threshold | Clean | Applied | dMAP | dNDCG | dMRR | '
        'dRecall | dCUB | dO@100 | Utility | Eval Sel Rate | Eval Safe Rate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ]
    for row in payload['cases']:
        result = row['eval_result']
        delta = result['delta']
        summary = row['eval_summary']
        lines.append(
            '| {heldout} | {threshold:.4f} | {clean} | {applied} | {dmap} | '
            '{dndcg} | {dmrr} | {drecall} | {dcub} | {doverlap} | '
            '{utility:+.6f} | {sel_rate:.3f} | {safe_rate:.3f} |'.format(
                heldout=row['heldout'],
                threshold=float(row['threshold']),
                clean=int(bool(result['gate']) and not result['negative_tasks']),
                applied=int(result['applied_queries']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                drecall=fmt(float(delta['recall_at_100'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                doverlap=fmt(float(delta['dense_overlap_at_100'])),
                utility=float(result['utility']),
                sel_rate=float(summary['selection_rate']),
                safe_rate=float(summary['safe_positive_rate']),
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
        '## Held-out Oracle Threshold Ceiling',
        '',
        '| Held-out | Clean Threshold Exists | Oracle Threshold | '
        'Oracle Mean Utility |',
        '| --- | ---: | ---: | ---: |',
    ])
    for row in payload['cases']:
        oracle = row['eval_oracle_threshold_info']
        lines.append(
            '| {heldout} | {clean_exists} | {threshold:.4f} | '
            '{utility:+.6f} |'.format(
                heldout=row['heldout'],
                clean_exists=int(bool(oracle['clean_threshold_available'])),
                threshold=float(oracle['threshold']),
                utility=float(oracle['mean_utility']),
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
    rows = filter_rows(
        rows,
        include_crossing_rows=args.include_crossing_rows,
    )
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
        'abstain_model': args.abstain_model,
        'cases': cases,
        'combine': args.combine,
        'decision': make_decision(cases),
        'existence_model': args.existence_model,
        'feature_jsonl': str(args.feature_jsonl),
        'ranker_model': args.ranker_model,
        'schema': 'm816b_existence_guarded_replay_v1',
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
