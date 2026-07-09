#!/usr/bin/env python3
"""M823 union-pool pairwise winner selector smoke.

M822 showed that pointwise safe-candidate classifiers cannot recover the
M821 clean union oracle.  M823 changes only the selector objective: train on
within-query oracle-winner-vs-loser pairs over the same
mixed-direction old+expanded proposal pool.
"""

from __future__ import annotations

import argparse
import json
import math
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
    utility,
)
from audit_m819_residual_proposal_teacher import selected_map  # noqa: E402
from audit_m821_proposal_diversity_smoke import (  # noqa: E402
    best_safe_candidate,
    candidate_identity,
    expanded_groups_for_mode,
    expanded_oracle_map,
    merge_group_maps,
    old_selected_items_for_heldout,
)
from audit_m822_union_proposal_selector_smoke import (  # noqa: E402
    FEATURES,
    clean,
    row_features,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m758_deterministic_context_policy import SCORE_NAMES  # noqa: E402
from train_m803_harmful_aware_generated_selector import predict_positive  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-jsonl', required=True, type=Path)
    parser.add_argument('--surface', action='append', required=True)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument(
        '--tasks',
        default=(
            'nfcorpus,scifact,fiqa,arguana,scidocs,trec-covid,'
            'cqadupstack,webis-touche2020'
        ),
    )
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
    parser.add_argument('--seed', type=int, default=8231)
    parser.add_argument('--threshold-floor', type=float, default=0.50)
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
    parser.add_argument('--max-losers-per-query', type=int, default=24)
    parser.add_argument('--local-single-count', type=int, default=24)
    parser.add_argument('--max-bundles-per-query', type=int, default=96)
    parser.add_argument('--max-total-scale', type=float, default=0.12)
    parser.add_argument('--min-overlap-100', type=float, default=1.0)
    parser.add_argument('--min-overlap-128', type=float, default=0.99)
    parser.add_argument('--min-overlap-256', type=float, default=0.99)
    parser.add_argument('--min-margin-delta-100', type=float, default=-0.002)
    parser.add_argument('--score-name', action='append', choices=SCORE_NAMES)
    parser.add_argument('--model', default='hgb', choices=['hgb', 'logistic'])
    parser.add_argument(
        '--title',
        default='M823 Union-Pool Pairwise Selector Smoke',
    )
    return parser.parse_args()


def models(seed: int) -> dict[str, Any]:
    return {
        'hgb': HistGradientBoostingClassifier(
            l2_regularization=0.5,
            learning_rate=0.03,
            max_iter=240,
            max_leaf_nodes=8,
            min_samples_leaf=16,
            random_state=seed,
        ),
        'logistic': make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                C=0.2,
                class_weight='balanced',
                max_iter=1000,
                random_state=seed,
            ),
        ),
    }


def pairwise_matrix(
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    *,
    items: list[dict[str, Any]],
    max_losers_per_query: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    x_rows = []
    y_rows = []
    query_count = 0
    winner_count = 0
    for item in items:
        rows = groups.get(item['key'], [])
        query_count += 1
        winner = best_safe_candidate(rows)
        if winner is None:
            continue
        winner_count += 1
        winner_id = candidate_identity(winner)
        losers = [
            row for row in rows
            if candidate_identity(row) != winner_id
        ]
        losers.sort(key=lambda row: utility(row['delta']), reverse=True)
        winner_vec = np.asarray(row_features(winner), dtype=np.float32)
        for loser in losers[:max_losers_per_query]:
            loser_vec = np.asarray(row_features(loser), dtype=np.float32)
            diff = winner_vec - loser_vec
            x_rows.append(diff)
            y_rows.append(1)
            x_rows.append(-diff)
            y_rows.append(0)
    if not x_rows:
        return (
            np.zeros((0, len(FEATURES)), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            {'pair_count': 0, 'query_count': query_count, 'winner_count': 0},
        )
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.int64),
        {
            'pair_count': len(y_rows),
            'query_count': query_count,
            'winner_count': winner_count,
        },
    )


def train_pairwise_model(
    *,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    items: list[dict[str, Any]],
    max_losers_per_query: int,
    model_name: str,
    seed: int,
) -> tuple[Any, dict[str, int]]:
    x_train, y_train, stats = pairwise_matrix(
        groups,
        items=items,
        max_losers_per_query=max_losers_per_query,
    )
    if len(set(y_train.tolist())) < 2:
        raise ValueError('M823 needs pairwise label variation')
    model = models(seed)[model_name]
    model.fit(x_train, y_train)
    return model, stats


def pairwise_scores(model: Any, rows: list[dict[str, Any]]) -> np.ndarray:
    if not rows:
        return np.zeros((0,), dtype=np.float32)
    vectors = np.asarray([row_features(row) for row in rows], dtype=np.float32)
    diffs = []
    owners = []
    for idx in range(len(rows)):
        for other_idx in range(len(rows)):
            if idx == other_idx:
                continue
            diffs.append(vectors[idx] - vectors[other_idx])
            owners.append(idx)
    scores = np.zeros(len(rows), dtype=np.float64)
    counts = np.zeros(len(rows), dtype=np.float64)
    if diffs:
        predictions = predict_positive(model, np.asarray(diffs, dtype=np.float32))
        for owner, prediction in zip(owners, predictions, strict=True):
            scores[owner] += float(prediction)
            counts[owner] += 1.0
    return scores / np.maximum(counts, 1.0)


def best_pairwise_candidate(
    *,
    model: Any,
    rows: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, float, float]:
    if not rows:
        return None, -math.inf, 0.0
    scores = pairwise_scores(model, rows)
    best_idx = int(np.argmax(scores))
    sorted_scores = np.sort(scores)
    second = float(sorted_scores[-2]) if len(sorted_scores) > 1 else 0.0
    best = float(scores[best_idx])
    return rows[best_idx], best, best - second


def selected_by_threshold(
    *,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    items: list[dict[str, Any]],
    model: Any,
    threshold: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected = {}
    for item in items:
        surface, task, query_id = item['key']
        candidate, score, _ = best_pairwise_candidate(
            model=model,
            rows=groups.get((surface, task, query_id), []),
        )
        if candidate is not None and score >= threshold:
            selected[(task, query_id)] = dict(candidate['row'])
        else:
            selected[(task, query_id)] = dict(item['row']['row'])
    return selected


def evaluate_policy(
    *,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    items_by_surface: dict[str, list[dict[str, Any]]],
    model: Any,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    split: str,
    surfaces: set[str],
    threshold: float,
) -> dict[str, Any]:
    results = {}
    for surface in sorted(surfaces):
        selected = selected_by_threshold(
            groups=groups,
            items=items_by_surface[surface],
            model=model,
            threshold=threshold,
        )
        results[surface] = evaluate_selected(
            query_rows=query_rows_by_surface[surface],
            selected=selected,
            split=split,
        )
    utilities = [float(result['utility']) for result in results.values()]
    return {
        'all_clean': all(clean(result) for result in results.values()),
        'mean_utility': float(np.mean(utilities)) if utilities else 0.0,
        'results': results,
        'threshold': float(threshold),
    }


def threshold_candidates(scores: np.ndarray) -> list[float]:
    if scores.size == 0:
        return [math.inf]
    values = {float(np.min(scores)) - 1.0e-6, math.inf}
    for q in np.linspace(0.0, 0.98, 60):
        values.add(float(np.quantile(scores, q)))
    return sorted(values)


def best_scores_for_items(
    *,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    items: list[dict[str, Any]],
    model: Any,
) -> list[float]:
    scores = []
    for item in items:
        _, score, _ = best_pairwise_candidate(
            model=model,
            rows=groups.get(item['key'], []),
        )
        if math.isfinite(score):
            scores.append(score)
    return scores


def choose_threshold(
    *,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    items_by_surface: dict[str, list[dict[str, Any]]],
    model: Any,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    split: str,
    train_surfaces: set[str],
) -> dict[str, Any]:
    best_scores = []
    for surface in train_surfaces:
        best_scores.extend(best_scores_for_items(
            groups=groups,
            items=items_by_surface[surface],
            model=model,
        ))
    candidates = []
    for threshold in threshold_candidates(np.asarray(best_scores, dtype=float)):
        row = evaluate_policy(
            groups=groups,
            items_by_surface=items_by_surface,
            model=model,
            query_rows_by_surface=query_rows_by_surface,
            split=split,
            surfaces=train_surfaces,
            threshold=threshold,
        )
        candidates.append(row)
    clean_rows = [row for row in candidates if row['all_clean']]
    pool = clean_rows or candidates
    pool.sort(key=lambda row: row['mean_utility'], reverse=True)
    selected = dict(pool[0])
    selected['clean_threshold_available'] = bool(clean_rows)
    return selected


def train_items(
    items_by_surface: dict[str, list[dict[str, Any]]],
    *,
    surfaces: set[str],
) -> list[dict[str, Any]]:
    return [
        item for surface in sorted(surfaces)
        for item in items_by_surface[surface]
    ]


def run_case(
    *,
    args: argparse.Namespace,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    heldout: str,
    items_by_surface: dict[str, list[dict[str, Any]]],
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    surface_names: set[str],
) -> dict[str, Any]:
    train_surfaces = surface_names - {heldout}
    model, train_stats = train_pairwise_model(
        groups=groups,
        items=train_items(items_by_surface, surfaces=train_surfaces),
        max_losers_per_query=args.max_losers_per_query,
        model_name=args.model,
        seed=args.seed,
    )
    threshold = choose_threshold(
        groups=groups,
        items_by_surface=items_by_surface,
        model=model,
        query_rows_by_surface=query_rows_by_surface,
        split=args.eval_split,
        train_surfaces=train_surfaces,
    )
    policy_selected = selected_by_threshold(
        groups=groups,
        items=items_by_surface[heldout],
        model=model,
        threshold=float(threshold['threshold']),
    )
    baseline_result = evaluate_selected(
        query_rows=query_rows_by_surface[heldout],
        selected=selected_map(items_by_surface[heldout]),
        split=args.eval_split,
    )
    policy_result = evaluate_selected(
        query_rows=query_rows_by_surface[heldout],
        selected=policy_selected,
        split=args.eval_split,
    )
    oracle_selected, oracle_audit = expanded_oracle_map(
        items_by_surface[heldout],
        groups,
    )
    oracle_result = evaluate_selected(
        query_rows=query_rows_by_surface[heldout],
        selected=oracle_selected,
        split=args.eval_split,
    )
    return {
        'baseline_result': baseline_result,
        'heldout': heldout,
        'oracle_result': oracle_result,
        'oracle_upgrade_count': sum(
            1 for row in oracle_audit
            if row['action'] in {'replace_with_safe', 'upgrade_safe'}
        ),
        'policy_result': policy_result,
        'threshold': threshold,
        'train_stats': train_stats,
    }


def make_decision(cases: list[dict[str, Any]]) -> str:
    policy_clean = all(clean(case['policy_result']) for case in cases)
    oracle_clean = all(clean(case['oracle_result']) for case in cases)
    policy_gain = float(np.mean([
        case['policy_result']['utility'] - case['baseline_result']['utility']
        for case in cases
    ]))
    if policy_clean and policy_gain > 5.0e-5:
        return (
            'M823 found a clean useful pairwise selector. Scale this selector '
            'to broader native replay.'
        )
    if oracle_clean:
        return (
            'M823 still leaves a clean oracle gap. Pairwise objective alone '
            'does not make the union pool deployable; add richer interaction '
            'features or pause this route.'
        )
    return (
        'M823 lost the clean oracle ceiling; re-check union proposal assembly.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M823 trains a within-query pairwise winner selector over the M821',
        '`mixed_direction_old_plus_expanded` union pool.',
        '',
        '## Replay',
        '',
        '| Held-out | Pairs | Winner Queries | Train Clean Threshold | '
        'Threshold | Base Clean | Base Utility | Policy Clean | '
        'Policy Utility | Oracle Clean | Oracle Utility | Oracle Upgrades | '
        'Negative Tasks |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | --- |',
    ]
    for case in payload['cases']:
        threshold = case['threshold']
        baseline = case['baseline_result']
        policy = case['policy_result']
        oracle = case['oracle_result']
        stats = case['train_stats']
        negative = ','.join(policy['negative_tasks']) or 'none'
        lines.append(
            '| {heldout} | {pairs} | {winners} | {train_clean} | '
            '{threshold:.6f} | {base_clean} | {base_utility} | '
            '{policy_clean} | {policy_utility} | {oracle_clean} | '
            '{oracle_utility} | {upgrades} | {negative} |'.format(
                heldout=case['heldout'],
                pairs=int(stats['pair_count']),
                winners=int(stats['winner_count']),
                train_clean=int(bool(threshold['clean_threshold_available'])),
                threshold=float(threshold['threshold']),
                base_clean=int(clean(baseline)),
                base_utility=fmt(float(baseline['utility'])),
                policy_clean=int(clean(policy)),
                policy_utility=fmt(float(policy['utility'])),
                oracle_clean=int(clean(oracle)),
                oracle_utility=fmt(float(oracle['utility'])),
                upgrades=int(case['oracle_upgrade_count']),
                negative=negative,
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
    selector_score_names = all_score_names(rows)
    proposal_score_names = args.score_name or list(SCORE_NAMES)
    items_by_surface = {
        heldout: old_selected_items_for_heldout(
            args=args,
            heldout=heldout,
            rows=rows,
            score_names=selector_score_names,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
    }
    old_eval_groups = grouped_rows(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        split=args.eval_split,
        surfaces=surface_names,
    )
    expanded_groups, proposal_stats = expanded_groups_for_mode(
        allow_mixed_direction=True,
        args=args,
        query_rows_by_surface=query_rows_by_surface,
        score_names=proposal_score_names,
        surface_specs=surface_specs,
    )
    groups = merge_group_maps(old_eval_groups, expanded_groups)
    cases = [
        run_case(
            args=args,
            groups=groups,
            heldout=heldout,
            items_by_surface=items_by_surface,
            query_rows_by_surface=query_rows_by_surface,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
    ]
    payload = {
        'cases': cases,
        'config': {
            'features': list(FEATURES),
            'max_losers_per_query': args.max_losers_per_query,
            'model': args.model,
            'proposal_mode': 'mixed_direction_old_plus_expanded',
            'threshold_floor': args.threshold_floor,
        },
        'proposal_stats': proposal_stats,
        'schema': 'm823_union_pairwise_selector_smoke_v1',
    }
    payload['decision'] = make_decision(cases)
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
