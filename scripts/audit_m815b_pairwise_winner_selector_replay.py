#!/usr/bin/env python3
"""M815B pairwise oracle-winner selector replay.

M815A showed that M813 safe-oracle winners are separable from rejected
generated bundles.  M815B converts that signal into an actual selector: train
a leave-surface-out pairwise winner model, choose a global confidence threshold
on training surfaces, then replay the selected bundles through the native
metric evaluator on the held-out surface.
"""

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
    oracle_winner,
    row_identity,
    row_vector,
    utility,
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
    parser.add_argument('--seed', type=int, default=8152)
    parser.add_argument('--model', default='hgb', choices=['hgb', 'logistic'])
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--max-losers-per-query', type=int, default=12)
    parser.add_argument('--risk-penalty', type=float, default=4.0)
    parser.add_argument(
        '--title',
        default='M815B Pairwise Winner Selector Replay',
    )
    return parser.parse_args()


def score_candidates(
    model: Any,
    candidates: list[dict[str, Any]],
    *,
    score_names: Sequence[str],
) -> tuple[dict[str, Any], float]:
    vectors = np.array([
        row_vector(row, score_names=score_names)
        for row in candidates
    ], dtype=float)
    diffs = []
    owners = []
    for idx in range(len(candidates)):
        for other_idx in range(len(candidates)):
            if idx == other_idx:
                continue
            diffs.append(vectors[idx] - vectors[other_idx])
            owners.append(idx)
    if not diffs:
        return candidates[0], 0.0
    predicted_wins = predict_positive(model, np.array(diffs, dtype=float))
    score_sums = np.zeros(len(candidates), dtype=float)
    score_counts = np.zeros(len(candidates), dtype=float)
    for owner, score in zip(owners, predicted_wins, strict=True):
        score_sums[owner] += float(score)
        score_counts[owner] += 1.0
    scores = score_sums / np.maximum(score_counts, 1.0)
    best_idx = int(np.argmax(scores))
    return candidates[best_idx], float(scores[best_idx])


def score_groups(
    model: Any,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    *,
    score_names: Sequence[str],
) -> list[dict[str, Any]]:
    diffs = []
    owners = []
    prepared = []
    for group_idx, (key, candidates) in enumerate(groups.items()):
        if len(candidates) < 2:
            continue
        vectors = np.array([
            row_vector(row, score_names=score_names)
            for row in candidates
        ], dtype=float)
        prepared.append((key, candidates))
        prepared_idx = len(prepared) - 1
        for idx in range(len(candidates)):
            for other_idx in range(len(candidates)):
                if idx == other_idx:
                    continue
                diffs.append(vectors[idx] - vectors[other_idx])
                owners.append((prepared_idx, idx))
    if not prepared:
        return []
    score_sums = [
        np.zeros(len(candidates), dtype=float)
        for _, candidates in prepared
    ]
    score_counts = [
        np.zeros(len(candidates), dtype=float)
        for _, candidates in prepared
    ]
    predicted_wins = predict_positive(model, np.array(diffs, dtype=float))
    for (group_idx, candidate_idx), score in zip(
        owners,
        predicted_wins,
        strict=True,
    ):
        score_sums[group_idx][candidate_idx] += float(score)
        score_counts[group_idx][candidate_idx] += 1.0
    rows = []
    for group_idx, (key, candidates) in enumerate(prepared):
        winner = oracle_winner(candidates)
        scores = score_sums[group_idx] / np.maximum(
            score_counts[group_idx],
            1.0,
        )
        best_idx = int(np.argmax(scores))
        sorted_scores = np.sort(scores)
        second_score = (
            float(sorted_scores[-2])
            if len(sorted_scores) > 1
            else 0.0
        )
        predicted = candidates[best_idx]
        score = float(scores[best_idx])
        rows.append({
            'hit_oracle_winner': (
                winner is not None
                and row_identity(predicted) == row_identity(winner)
            ),
            'key': key,
            'model_score': score,
            'row': predicted,
            'safe_positive': is_safe_positive(predicted),
            'score_gap': score - second_score,
            'second_score': second_score,
            'selected_utility': utility(predicted['delta']),
            'winner_utility': utility(winner['delta']) if winner else 0.0,
        })
    return rows


def threshold_candidates(scored_rows: list[dict[str, Any]]) -> list[float]:
    scores = np.asarray([
        float(row['model_score']) for row in scored_rows
    ], dtype=float)
    if scores.size == 0:
        return [1.0]
    quantiles = np.linspace(0.0, 0.98, 36)
    values = {float(np.quantile(scores, q)) for q in quantiles}
    values.add(float(np.min(scores)) - 1.0e-6)
    return sorted(values)


def selected_by_threshold(
    scored_rows: list[dict[str, Any]],
    *,
    threshold: float,
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    selected: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for item in scored_rows:
        surface, task, query_id = item['key']
        if float(item['model_score']) < threshold:
            continue
        selected.setdefault(surface, {})[(task, query_id)] = dict(item['row']['row'])
    return selected


def evaluate_threshold(
    *,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    scored_rows: list[dict[str, Any]],
    split: str,
    threshold: float,
) -> dict[str, Any]:
    selected_by_surface = selected_by_threshold(
        scored_rows,
        threshold=threshold,
    )
    surface_results = {}
    for surface in sorted({row['key'][0] for row in scored_rows}):
        selected = selected_by_surface.get(surface, {})
        surface_results[surface] = evaluate_selected(
            query_rows=query_rows_by_surface[surface],
            selected=selected,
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
    penalty = 0.0
    if not row['clean']:
        penalty += risk_penalty
    negative_tasks = sum(
        len(result['negative_tasks'])
        for result in row['surface_results'].values()
    )
    penalty += risk_penalty * float(negative_tasks)
    return float(row['mean_utility']) - penalty


def choose_threshold(
    *,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    scored_rows: list[dict[str, Any]],
    split: str,
    risk_penalty: float,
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
    x_train, y_train, train_stats = build_pairs(
        train_groups,
        max_losers_per_query=args.max_losers_per_query,
        score_names=score_names,
    )
    model = models(args.seed)[args.model]
    if x_train.shape[0] == 0 or len(set(y_train.tolist())) < 2:
        raise ValueError('M815B needs train pair label variation')
    model.fit(x_train, y_train)
    train_scored = score_groups(
        model,
        train_groups,
        score_names=score_names,
    )
    eval_scored = score_groups(
        model,
        eval_groups,
        score_names=score_names,
    )
    threshold_info = choose_threshold(
        query_rows_by_surface=query_rows_by_surface,
        scored_rows=train_scored,
        split=args.train_split,
        risk_penalty=args.risk_penalty,
    )
    threshold = float(threshold_info['threshold'])
    eval_result = evaluate_threshold(
        query_rows_by_surface=query_rows_by_surface,
        scored_rows=eval_scored,
        split=args.eval_split,
        threshold=threshold,
    )
    return {
        'eval_result': eval_result['surface_results'][heldout],
        'eval_scored_summary': summarize_scored(eval_scored, threshold=threshold),
        'heldout': heldout,
        'model': args.model,
        'threshold': threshold,
        'threshold_info': threshold_info,
        'train_scored_summary': summarize_scored(
            train_scored,
            threshold=threshold,
        ),
        'train_stats': train_stats,
    }


def summarize_scored(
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
            'oracle_hit_rate': 0.0,
            'query_count': 0,
            'safe_positive_rate': 0.0,
            'selected_count': 0,
            'selection_rate': 0.0,
        }
    return {
        'oracle_hit_rate': float(np.mean([
            row['hit_oracle_winner'] for row in scored_rows
        ])),
        'query_count': len(scored_rows),
        'safe_positive_rate': float(np.mean([
            row['safe_positive'] for row in selected
        ])) if selected else 0.0,
        'selected_count': len(selected),
        'selection_rate': len(selected) / len(scored_rows),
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
            'M815B converted M815A separability into clean held-out replay '
            'gains on every surface. Proceed to broader native validation.'
        )
    partial = [
        row for row in cases
        if row['eval_result']['utility'] > 0.0
    ]
    if partial:
        return (
            'M815B recovered positive utility on some held-out surfaces but '
            'did not pass the common clean replay gate. Add calibrated '
            'abstention or richer oracle-explanation features before scaling.'
        )
    return (
        'M815B did not convert pairwise separability into native replay gain. '
        'The pairwise winner signal is not sufficient as a deployable selector.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M815B trains a pairwise oracle-winner model leave-surface-out,',
        'chooses one global threshold on training surfaces, and replays the',
        'selected generated bundles through the native evaluator.',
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
        summary = row['eval_scored_summary']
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
        '## Threshold Training Summary',
        '',
        '| Held-out | Train Clean Threshold | Train Mean Utility | '
        'Train Sel Rate | Train Safe Rate | Train Oracle Hit |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['cases']:
        threshold_info = row['threshold_info']
        summary = row['train_scored_summary']
        lines.append(
            '| {heldout} | {clean_threshold} | {utility:+.6f} | '
            '{sel_rate:.3f} | {safe_rate:.3f} | {hit:.3f} |'.format(
                heldout=row['heldout'],
                clean_threshold=int(
                    bool(threshold_info['clean_threshold_available'])
                ),
                utility=float(threshold_info['mean_utility']),
                sel_rate=float(summary['selection_rate']),
                safe_rate=float(summary['safe_positive_rate']),
                hit=float(summary['oracle_hit_rate']),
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
        'schema': 'm815b_pairwise_winner_selector_replay_v1',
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
