#!/usr/bin/env python3
"""M815C pairwise ranker with calibrated abstention replay."""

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
    build_pairs,
    grouped_rows,
    models,
    row_vector,
)
from audit_m815b_pairwise_winner_selector_replay import (  # noqa: E402
    fmt,
    score_groups,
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
    parser.add_argument('--seed', type=int, default=8153)
    parser.add_argument('--ranker-model', default='hgb', choices=['hgb', 'logistic'])
    parser.add_argument(
        '--abstain-model',
        default='hgb',
        choices=['hgb', 'logistic', 'consensus'],
    )
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--max-losers-per-query', type=int, default=12)
    parser.add_argument('--risk-penalty', type=float, default=4.0)
    parser.add_argument(
        '--title',
        default='M815C Pairwise Ranker Abstention Replay',
    )
    return parser.parse_args()


def build_abstain_model(seed: int, name: str) -> Any:
    if name == 'hgb':
        return HistGradientBoostingClassifier(
            l2_regularization=0.5,
            learning_rate=0.025,
            max_iter=160,
            max_leaf_nodes=8,
            min_samples_leaf=24,
            random_state=seed,
        )
    if name == 'logistic':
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
    raise ValueError(f'unknown abstain model: {name}')


def fit_abstainer(
    *,
    model_name: str,
    seed: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> Any:
    if model_name == 'consensus':
        hgb = build_abstain_model(seed, 'hgb')
        logistic = build_abstain_model(seed + 1, 'logistic')
        hgb.fit(x_train, y_train)
        logistic.fit(x_train, y_train)
        return (hgb, logistic)
    model = build_abstain_model(seed, model_name)
    model.fit(x_train, y_train)
    return model


def predict_abstainer(model: Any, x_data: np.ndarray) -> np.ndarray:
    if isinstance(model, tuple):
        predictions = [
            predict_positive(item, x_data)
            for item in model
        ]
        return np.min(np.vstack(predictions), axis=0)
    return predict_positive(model, x_data)


def abstain_matrix(
    rows: list[dict[str, Any]],
    *,
    score_names: Sequence[str],
) -> np.ndarray:
    output = []
    for item in rows:
        values = row_vector(item['row'], score_names=score_names).tolist()
        values.extend([
            float(item['model_score']),
            float(item['second_score']),
            float(item['score_gap']),
        ])
        output.append(values)
    if not output:
        return np.zeros((0, len(score_names) + 3), dtype=np.float32)
    return np.asarray(output, dtype=np.float32)


def threshold_candidates(values: np.ndarray) -> list[float]:
    if values.size == 0:
        return [1.0]
    quantiles = np.linspace(0.0, 0.995, 48)
    candidates = {float(np.quantile(values, q)) for q in quantiles}
    candidates.add(float(np.min(values)) - 1.0e-6)
    return sorted(candidates)


def selected_by_probability(
    scored_rows: list[dict[str, Any]],
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    selected: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for item, probability in zip(scored_rows, probabilities, strict=True):
        if float(probability) < threshold:
            continue
        surface, task, query_id = item['key']
        selected.setdefault(surface, {})[(task, query_id)] = dict(item['row']['row'])
    return selected


def evaluate_probability_threshold(
    *,
    probabilities: np.ndarray,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    scored_rows: list[dict[str, Any]],
    split: str,
    threshold: float,
) -> dict[str, Any]:
    selected_by_surface = selected_by_probability(
        scored_rows,
        probabilities,
        threshold=threshold,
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


def summarize(
    scored_rows: list[dict[str, Any]],
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    selected = [
        row for row, probability in zip(scored_rows, probabilities, strict=True)
        if float(probability) >= threshold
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


def summarize_selected_tasks(
    scored_rows: list[dict[str, Any]],
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row, probability in zip(scored_rows, probabilities, strict=True):
        if float(probability) < threshold:
            continue
        _, task, _ = row['key']
        grouped.setdefault(task, []).append(row)
    output = {}
    for task, rows in sorted(grouped.items()):
        output[task] = {
            'mean_utility': float(np.mean([
                row['selected_utility'] for row in rows
            ])),
            'safe_positive_rate': float(np.mean([
                row['safe_positive'] for row in rows
            ])),
            'selected_count': len(rows),
            'sum_utility': float(sum(
                row['selected_utility'] for row in rows
            )),
        }
    return output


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
    ranker = models(args.seed)[args.ranker_model]
    ranker.fit(x_train, y_train)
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
    if len(set(y_abstain.tolist())) < 2:
        raise ValueError('M815C needs abstention label variation')
    abstainer = fit_abstainer(
        model_name=args.abstain_model,
        seed=args.seed + 17,
        x_train=x_abstain,
        y_train=y_abstain,
    )
    train_prob = predict_abstainer(abstainer, x_abstain)
    eval_prob = predict_abstainer(
        abstainer,
        abstain_matrix(eval_scored, score_names=score_names),
    )
    threshold_info = choose_threshold(
        probabilities=train_prob,
        query_rows_by_surface=query_rows_by_surface,
        scored_rows=train_scored,
        split=args.train_split,
        risk_penalty=args.risk_penalty,
    )
    threshold = float(threshold_info['threshold'])
    eval_threshold = evaluate_probability_threshold(
        probabilities=eval_prob,
        query_rows_by_surface=query_rows_by_surface,
        scored_rows=eval_scored,
        split=args.eval_split,
        threshold=threshold,
    )
    return {
        'eval_result': eval_threshold['surface_results'][heldout],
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
            'M815C passed common clean held-out replay. Pairwise ranker plus '
            'calibrated abstention is a deployable selector candidate.'
        )
    partial = [
        row for row in cases
        if row['eval_result']['utility'] > 0.0
    ]
    if partial:
        return (
            'M815C improves abstention but still has only partial held-out '
            'replay gains. Inspect failed surfaces before scaling.'
        )
    return (
        'M815C failed to recover held-out native replay gains. The current '
        'top1 abstention supervision is insufficient.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M815C keeps the M815 pairwise ranker but adds a second global',
        'abstention classifier trained on whether the selected top bundle is',
        'safe-positive under native replay labels.',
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
        '## Train Abstention Summary',
        '',
        '| Held-out | Clean Threshold | Train Mean Utility | Train Sel Rate | '
        'Train Safe Rate |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['cases']:
        threshold_info = row['threshold_info']
        summary = row['train_summary']
        lines.append(
            '| {heldout} | {clean_threshold} | {utility:+.6f} | '
            '{sel_rate:.3f} | {safe_rate:.3f} |'.format(
                heldout=row['heldout'],
                clean_threshold=int(
                    bool(threshold_info['clean_threshold_available'])
                ),
                utility=float(threshold_info['mean_utility']),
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
        'decision': make_decision(cases),
        'feature_jsonl': str(args.feature_jsonl),
        'ranker_model': args.ranker_model,
        'schema': 'm815c_pairwise_ranker_abstention_replay_v1',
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
