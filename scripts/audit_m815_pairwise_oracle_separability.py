#!/usr/bin/env python3
"""M815A pairwise oracle-winner separability audit.

M813 showed that the generated-bundle pool contains clean safe-oracle winners.
M815A tests whether those winners are separable from rejected bundles using
only inference-available row features.  This is a data gate before any larger
training run.
"""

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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from audit_m794_context_bundle_proposal_generator import parse_surface  # noqa: E402
from audit_m807_mixed_score_family_selector import (  # noqa: E402
    all_score_names,
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m799_interaction_generated_bundle_selector import FEATURES  # noqa: E402
from train_m799_interaction_generated_bundle_selector import safe_float  # noqa: E402
from train_m803_harmful_aware_generated_selector import predict_positive  # noqa: E402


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
    parser.add_argument('--seed', type=int, default=8151)
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--model', action='append', default=None)
    parser.add_argument('--max-losers-per-query', type=int, default=12)
    parser.add_argument(
        '--title',
        default='M815A Pairwise Oracle Separability',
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


def is_safe_positive(row: dict[str, Any]) -> bool:
    return risk_amount(row['delta']) == 0.0 and utility(row['delta']) > 0.0


def row_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    data = row['row']
    return (
        str(row['score_name']),
        tuple(data.get('dims', [])),
        tuple(data.get('directions', [])),
        tuple(data.get('scales', [])),
    )


def row_vector(
    row: dict[str, Any],
    *,
    score_names: Sequence[str],
) -> np.ndarray:
    values = [safe_float(row['features'].get(name)) for name in FEATURES]
    values.extend(
        1.0 if str(row['score_name']) == score_name else 0.0
        for score_name in score_names
    )
    return np.asarray(values, dtype=np.float32)


def grouped_rows(
    rows: list[dict[str, Any]],
    *,
    include_crossing_rows: bool,
    split: str,
    surfaces: set[str],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    selected = [
        row for row in rows
        if row['split'] == split and row['surface'] in surfaces
    ]
    selected = filter_rows(
        selected,
        include_crossing_rows=include_crossing_rows,
    )
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in selected:
        key = (str(row['surface']), str(row['task']), str(row['query_id']))
        groups.setdefault(key, []).append(row)
    return groups


def oracle_winner(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    safe = [row for row in rows if is_safe_positive(row)]
    if not safe:
        return None
    safe.sort(key=lambda row: utility(row['delta']), reverse=True)
    return safe[0]


def build_pairs(
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    *,
    max_losers_per_query: int,
    score_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    x_rows = []
    y_rows = []
    query_count = 0
    pair_query_count = 0
    winner_count = 0
    for rows in groups.values():
        query_count += 1
        winner = oracle_winner(rows)
        if winner is None:
            continue
        winner_count += 1
        losers = [
            row for row in rows
            if row_identity(row) != row_identity(winner)
        ]
        if not losers:
            continue
        losers.sort(key=lambda row: utility(row['delta']), reverse=True)
        losers = losers[:max_losers_per_query]
        winner_vec = row_vector(winner, score_names=score_names)
        pair_query_count += 1
        for loser in losers:
            loser_vec = row_vector(loser, score_names=score_names)
            diff = winner_vec - loser_vec
            x_rows.append(diff)
            y_rows.append(1)
            x_rows.append(-diff)
            y_rows.append(0)
    if not x_rows:
        return (
            np.zeros((0, len(FEATURES) + len(score_names)), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            {
                'pair_count': 0,
                'pair_query_count': pair_query_count,
                'query_count': query_count,
                'winner_count': winner_count,
            },
        )
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.int64),
        {
            'pair_count': len(y_rows),
            'pair_query_count': pair_query_count,
            'query_count': query_count,
            'winner_count': winner_count,
        },
    )


def models(seed: int) -> dict[str, Any]:
    return {
        'hgb': HistGradientBoostingClassifier(
            l2_regularization=0.5,
            learning_rate=0.025,
            max_iter=220,
            max_leaf_nodes=8,
            min_samples_leaf=32,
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


def evaluate_top1(
    model: Any,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    *,
    score_names: Sequence[str],
) -> dict[str, Any]:
    rows = []
    for key, candidates in groups.items():
        winner = oracle_winner(candidates)
        if winner is None or len(candidates) < 2:
            continue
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
        predicted_wins = predict_positive(model, np.array(diffs, dtype=float))
        score_sums = np.zeros(len(candidates), dtype=float)
        score_counts = np.zeros(len(candidates), dtype=float)
        for owner, score in zip(owners, predicted_wins, strict=True):
            score_sums[owner] += float(score)
            score_counts[owner] += 1.0
        scores = score_sums / np.maximum(score_counts, 1.0)
        best_idx = int(np.argmax(scores))
        predicted = candidates[best_idx]
        random_baseline = 1.0 / len(candidates)
        rows.append({
            'hit': row_identity(predicted) == row_identity(winner),
            'predicted_safe_positive': is_safe_positive(predicted),
            'predicted_utility': utility(predicted['delta']),
            'query': key,
            'random_baseline': random_baseline,
            'winner_utility': utility(winner['delta']),
        })
    if not rows:
        return {
            'evaluated_queries': 0,
            'mean_predicted_utility': 0.0,
            'mean_random_baseline': 0.0,
            'mean_winner_utility': 0.0,
            'safe_positive_rate': 0.0,
            'top1_winner_recall': 0.0,
        }
    return {
        'evaluated_queries': len(rows),
        'mean_predicted_utility': float(np.mean([
            row['predicted_utility'] for row in rows
        ])),
        'mean_random_baseline': float(np.mean([
            row['random_baseline'] for row in rows
        ])),
        'mean_winner_utility': float(np.mean([
            row['winner_utility'] for row in rows
        ])),
        'safe_positive_rate': float(np.mean([
            row['predicted_safe_positive'] for row in rows
        ])),
        'top1_winner_recall': float(np.mean([row['hit'] for row in rows])),
    }


def run_case(
    *,
    args: argparse.Namespace,
    heldout: str,
    model_name: str,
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
    test_groups = grouped_rows(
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
    x_test, y_test, test_stats = build_pairs(
        test_groups,
        max_losers_per_query=args.max_losers_per_query,
        score_names=score_names,
    )
    model = models(args.seed)[model_name]
    if x_train.shape[0] == 0 or len(set(y_train.tolist())) < 2:
        raise ValueError('M815A needs train pair label variation')
    model.fit(x_train, y_train)
    if x_test.shape[0] and len(set(y_test.tolist())) > 1:
        y_score = predict_positive(model, x_test)
        pair_auc = float(roc_auc_score(y_test, y_score))
    else:
        pair_auc = 0.5
    top1 = evaluate_top1(model, test_groups, score_names=score_names)
    return {
        'heldout': heldout,
        'model': model_name,
        'pair_auc': pair_auc,
        'test_stats': test_stats,
        'top1': top1,
        'train_stats': train_stats,
    }


def common_model_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in cases:
        grouped.setdefault(str(row['model']), []).append(row)
    output = []
    for model_name, rows in grouped.items():
        output.append({
            'mean_auc': float(np.mean([row['pair_auc'] for row in rows])),
            'mean_random': float(np.mean([
                row['top1']['mean_random_baseline'] for row in rows
            ])),
            'mean_top1_recall': float(np.mean([
                row['top1']['top1_winner_recall'] for row in rows
            ])),
            'min_auc': float(np.min([row['pair_auc'] for row in rows])),
            'min_top1_lift': float(np.min([
                row['top1']['top1_winner_recall']
                - row['top1']['mean_random_baseline']
                for row in rows
            ])),
            'model': model_name,
        })
    output.sort(
        key=lambda row: (
            row['min_auc'],
            row['min_top1_lift'],
            row['mean_top1_recall'],
        ),
        reverse=True,
    )
    return output


def make_decision(cases: list[dict[str, Any]]) -> str:
    passing = [
        row for row in common_model_rows(cases)
        if row['min_auc'] >= 0.65 and row['min_top1_lift'] >= 0.10
    ]
    if passing:
        return (
            'M815A found robust pairwise separability. Proceed to M815B '
            'pairwise winner selector replay.'
        )
    weak = [
        row for row in common_model_rows(cases)
        if row['mean_auc'] >= 0.60 and row['mean_top1_recall'] > row['mean_random']
    ]
    if weak:
        return (
            'M815A found partial separability, but not enough for training '
            'promotion. Add oracle-explanation features before M815B.'
        )
    return (
        'M815A did not find pairwise separability. Existing features cannot '
        'explain the M813 oracle winners.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M815A tests whether M813 safe-oracle winners are separable from',
        'rejected generated bundles using only inference-available features.',
        '',
        '## Leave-Surface-Out Results',
        '',
        '| Held-out | Model | Pair AUC | Winner Recall | Random Top1 | '
        'Safe Pred Rate | Pred Utility | Oracle Utility | Train Pairs | '
        'Test Pairs |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ]
    for row in payload['cases']:
        top1 = row['top1']
        lines.append(
            '| {heldout} | {model} | {auc:.4f} | {recall:.4f} | '
            '{random:.4f} | {safe:.4f} | {pred_util:+.6f} | '
            '{oracle_util:+.6f} | {train_pairs} | {test_pairs} |'.format(
                heldout=row['heldout'],
                model=row['model'],
                auc=float(row['pair_auc']),
                recall=float(top1['top1_winner_recall']),
                random=float(top1['mean_random_baseline']),
                safe=float(top1['safe_positive_rate']),
                pred_util=float(top1['mean_predicted_utility']),
                oracle_util=float(top1['mean_winner_utility']),
                train_pairs=int(row['train_stats']['pair_count']),
                test_pairs=int(row['test_stats']['pair_count']),
            )
        )
    lines.extend([
        '',
        '## Common Model Check',
        '',
        '| Model | Min AUC | Mean AUC | Mean Winner Recall | Mean Random | '
        'Min Top1 Lift |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['common_models']:
        lines.append(
            '| {model} | {min_auc:.4f} | {mean_auc:.4f} | {recall:.4f} | '
            '{random:.4f} | {lift:+.4f} |'.format(
                model=row['model'],
                min_auc=float(row['min_auc']),
                mean_auc=float(row['mean_auc']),
                recall=float(row['mean_top1_recall']),
                random=float(row['mean_random']),
                lift=float(row['min_top1_lift']),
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
    model_names = args.model or ['logistic', 'hgb']
    cases = [
        run_case(
            args=args,
            heldout=heldout,
            model_name=model_name,
            rows=rows,
            score_names=score_names,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
        for model_name in model_names
    ]
    payload = {
        'cases': cases,
        'common_models': common_model_rows(cases),
        'config': {
            'feature_jsonl': str(args.feature_jsonl),
            'include_crossing_rows': bool(args.include_crossing_rows),
            'max_losers_per_query': int(args.max_losers_per_query),
            'models': model_names,
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm815a_pairwise_oracle_separability_v1',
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
