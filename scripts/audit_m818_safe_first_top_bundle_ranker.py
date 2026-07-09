#!/usr/bin/env python3
"""M818 safe-first top-bundle ranker replay."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    grouped_rows,
    is_safe_positive,
    row_identity,
    row_vector,
    utility,
)
from audit_m815b_pairwise_winner_selector_replay import (  # noqa: E402
    fmt,
    score_groups,
)
from audit_m815c_pairwise_ranker_abstention_replay import (  # noqa: E402
    summarize_selected_tasks,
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
    parser.add_argument('--seed', type=int, default=8181)
    parser.add_argument('--model', default='hgb', choices=['hgb', 'logistic'])
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--max-negatives-per-query', type=int, default=12)
    parser.add_argument('--max-positives-per-query', type=int, default=4)
    parser.add_argument('--risk-penalty', type=float, default=4.0)
    parser.add_argument('--threshold-floor', type=float, default=0.0)
    parser.add_argument(
        '--title',
        default='M818 Safe-First Top-Bundle Ranker',
    )
    return parser.parse_args()


def build_model(seed: int, model_name: str) -> Any:
    if model_name == 'hgb':
        return HistGradientBoostingClassifier(
            l2_regularization=0.75,
            learning_rate=0.025,
            max_iter=180,
            max_leaf_nodes=8,
            min_samples_leaf=20,
            random_state=seed,
        )
    if model_name == 'logistic':
        return make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                C=0.2,
                class_weight='balanced',
                max_iter=1000,
                random_state=seed,
            ),
        )
    raise ValueError(f'unknown model: {model_name}')


def build_safe_pairs(
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    *,
    max_negatives_per_query: int,
    max_positives_per_query: int,
    score_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    x_rows = []
    y_rows = []
    query_count = 0
    pair_query_count = 0
    for rows in groups.values():
        query_count += 1
        safe_rows = [row for row in rows if is_safe_positive(row)]
        unsafe_rows = [
            row for row in rows
            if not is_safe_positive(row)
        ]
        if not safe_rows or not unsafe_rows:
            continue
        safe_rows.sort(key=lambda row: utility(row['delta']), reverse=True)
        unsafe_rows.sort(key=lambda row: utility(row['delta']), reverse=True)
        safe_rows = safe_rows[:max_positives_per_query]
        unsafe_rows = unsafe_rows[:max_negatives_per_query]
        pair_query_count += 1
        for safe_row in safe_rows:
            safe_vec = row_vector(safe_row, score_names=score_names)
            for unsafe_row in unsafe_rows:
                if row_identity(safe_row) == row_identity(unsafe_row):
                    continue
                unsafe_vec = row_vector(unsafe_row, score_names=score_names)
                diff = safe_vec - unsafe_vec
                x_rows.append(diff)
                y_rows.append(1)
                x_rows.append(-diff)
                y_rows.append(0)
    feature_count = len(row_vector(next(iter(next(iter(groups.values())))), score_names=score_names)) if groups else 0
    if not x_rows:
        return (
            np.zeros((0, feature_count), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            {
                'pair_count': 0,
                'pair_query_count': pair_query_count,
                'query_count': query_count,
            },
        )
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.int64),
        {
            'pair_count': len(y_rows),
            'pair_query_count': pair_query_count,
            'query_count': query_count,
        },
    )


def threshold_candidates(scored_rows: list[dict[str, Any]]) -> list[float]:
    scores = np.asarray([
        float(row['model_score']) for row in scored_rows
    ], dtype=float)
    if scores.size == 0:
        return [1.0]
    values = {float(np.quantile(scores, q)) for q in np.linspace(0, 0.995, 48)}
    values.add(float(np.min(scores)) - 1.0e-6)
    return sorted(values)


def select_by_threshold(
    scored_rows: list[dict[str, Any]],
    *,
    threshold: float,
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    selected: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for item in scored_rows:
        if float(item['model_score']) < threshold:
            continue
        surface, task, query_id = item['key']
        selected.setdefault(surface, {})[(task, query_id)] = dict(item['row']['row'])
    return selected


def evaluate_threshold(
    *,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    scored_rows: list[dict[str, Any]],
    split: str,
    threshold: float,
) -> dict[str, Any]:
    selected_by_surface = select_by_threshold(scored_rows, threshold=threshold)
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
        'mean_utility': float(np.mean(utilities)) if utilities else 0.0,
        'surface_results': surface_results,
        'threshold': threshold,
    }


def threshold_score(row: dict[str, Any], *, risk_penalty: float) -> float:
    penalty = 0.0 if row['clean'] else risk_penalty
    negative_tasks = sum(
        len(result['negative_tasks'])
        for result in row['surface_results'].values()
    )
    penalty += risk_penalty * float(negative_tasks)
    return float(row['mean_utility']) - penalty


def choose_threshold(
    *,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    risk_penalty: float,
    scored_rows: list[dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    cases = [
        evaluate_threshold(
            query_rows_by_surface=query_rows_by_surface,
            scored_rows=scored_rows,
            split=split,
            threshold=threshold,
        )
        for threshold in threshold_candidates(scored_rows)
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


def summarize(
    scored_rows: list[dict[str, Any]],
    *,
    threshold: float,
) -> dict[str, Any]:
    selected = [
        row for row in scored_rows
        if float(row['model_score']) >= threshold
    ]
    if not scored_rows:
        return {
            'query_count': 0,
            'safe_positive_rate': 0.0,
            'selected_count': 0,
            'selection_rate': 0.0,
        }
    return {
        'query_count': len(scored_rows),
        'safe_positive_rate': float(np.mean([
            row['safe_positive'] for row in selected
        ])) if selected else 0.0,
        'selected_count': len(selected),
        'selection_rate': len(selected) / len(scored_rows),
    }


def task_summary(
    scored_rows: list[dict[str, Any]],
    *,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    selected = [
        row for row in scored_rows
        if float(row['model_score']) >= threshold
    ]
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
    x_train, y_train, train_stats = build_safe_pairs(
        train_groups,
        max_negatives_per_query=args.max_negatives_per_query,
        max_positives_per_query=args.max_positives_per_query,
        score_names=score_names,
    )
    if x_train.shape[0] == 0 or len(set(y_train.tolist())) < 2:
        raise ValueError('M818 needs safe-first pair label variation')
    model = build_model(args.seed, args.model)
    model.fit(x_train, y_train)
    train_scored = score_groups(model, train_groups, score_names=score_names)
    eval_scored = score_groups(model, eval_groups, score_names=score_names)
    threshold_info = choose_threshold(
        query_rows_by_surface=query_rows_by_surface,
        risk_penalty=args.risk_penalty,
        scored_rows=train_scored,
        split=args.train_split,
    )
    threshold = max(float(threshold_info['threshold']), args.threshold_floor)
    eval_result_all = evaluate_threshold(
        query_rows_by_surface=query_rows_by_surface,
        scored_rows=eval_scored,
        split=args.eval_split,
        threshold=threshold,
    )
    eval_result = eval_result_all['surface_results'][heldout]
    eval_oracle_threshold = choose_threshold(
        query_rows_by_surface=query_rows_by_surface,
        risk_penalty=args.risk_penalty,
        scored_rows=eval_scored,
        split=args.eval_split,
    )
    return {
        'eval_oracle_threshold_info': eval_oracle_threshold,
        'eval_result': eval_result,
        'eval_summary': summarize(eval_scored, threshold=threshold),
        'eval_task_summary': task_summary(eval_scored, threshold=threshold),
        'heldout': heldout,
        'threshold': threshold,
        'threshold_info': threshold_info,
        'train_stats': train_stats,
        'train_summary': summarize(train_scored, threshold=threshold),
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
            'M818 passed common useful clean replay. Safe-first pairwise '
            'ranking fixes the top-bundle harmful selection bottleneck.'
        )
    partial = [
        row for row in cases
        if row['eval_result']['utility'] > 0.0
    ]
    if partial:
        return (
            'M818 produced partial positive replay but did not pass the common '
            'clean gate. Inspect whether safe-first ranking improves the '
            'nfcorpus failure before scaling.'
        )
    return (
        'M818 failed to produce useful replay. Rebuilding the current pairwise '
        'teacher is insufficient; the generated-bundle proposal family should '
        'be redesigned.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M818 changes the top-bundle teacher: safe-positive bundles must',
        'outrank unsafe or neutral bundles.  This tests whether harmful',
        'top-bundle selection can be fixed at the ranker objective level.',
        '',
        '## Held-out Replay',
        '',
        '| Held-out | Threshold | Clean | Applied | dMAP | dNDCG | dMRR | '
        'dRecall | dCUB | dO@100 | Utility | Safe Rate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for row in payload['cases']:
        result = row['eval_result']
        delta = result['delta']
        summary = row['eval_summary']
        lines.append(
            '| {heldout} | {threshold:.4f} | {clean} | {applied} | {dmap} | '
            '{dndcg} | {dmrr} | {drecall} | {dcub} | {doverlap} | '
            '{utility:+.6f} | {safe:.3f} |'.format(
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
                safe=float(summary['safe_positive_rate']),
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
        'cases': cases,
        'decision': make_decision(cases),
        'feature_jsonl': str(args.feature_jsonl),
        'model': args.model,
        'schema': 'm818_safe_first_top_bundle_ranker_v1',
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
