#!/usr/bin/env python3
"""M817 risk-first top-bundle veto replay.

M816 showed that query-level safe-existence is learnable, but applying the
top bundle still fails on nfcorpus/trec-covid style held-out rows.  M817 keeps
the M816 candidate score and adds a separate risk-first veto over the selected
top bundle.  The veto uses only inference-available top-row, query-existence,
and disagreement features; it does not use task identity.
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
    is_safe_positive,
    models,
    row_vector,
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
    query_vector,
)
from audit_m816b_existence_guarded_replay import (  # noqa: E402
    combine_probabilities,
    predict_existence_for_scored,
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
    parser.add_argument('--seed', type=int, default=8171)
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
        '--risk-model',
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
    parser.add_argument('--base-threshold-floor', type=float, default=0.50)
    parser.add_argument('--risk-penalty', type=float, default=4.0)
    parser.add_argument(
        '--title',
        default='M817 Risk-First Top-Bundle Veto',
    )
    return parser.parse_args()


def build_risk_model(seed: int, name: str) -> Any:
    if name == 'hgb':
        return HistGradientBoostingClassifier(
            l2_regularization=0.75,
            learning_rate=0.025,
            max_iter=160,
            max_leaf_nodes=8,
            min_samples_leaf=20,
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
    raise ValueError(f'unknown risk model: {name}')


def risk_matrix(
    scored_rows: list[dict[str, Any]],
    *,
    base_prob: np.ndarray,
    existence_prob: np.ndarray,
    score_names: Sequence[str],
    top_prob: np.ndarray,
) -> np.ndarray:
    output = []
    for idx, item in enumerate(scored_rows):
        values = row_vector(item['row'], score_names=score_names).tolist()
        existence = float(existence_prob[idx])
        top = float(top_prob[idx])
        base = float(base_prob[idx])
        values.extend([
            float(item['model_score']),
            float(item['second_score']),
            float(item['score_gap']),
            existence,
            top,
            base,
            existence - top,
            top - existence,
            min(existence, top),
            max(existence, top),
        ])
        output.append(values)
    if not output:
        return np.zeros((0, len(score_names) + 10), dtype=np.float32)
    return np.asarray(output, dtype=np.float32)


def risk_label(item: dict[str, Any]) -> int:
    return int(not is_safe_positive(item['row']))


def cap_candidates(values: np.ndarray) -> list[float]:
    if values.size == 0:
        return [0.0]
    quantiles = np.linspace(0.01, 0.99, 64)
    candidates = {float(np.quantile(values, q)) for q in quantiles}
    candidates.add(float(np.max(values)) + 1.0e-6)
    return sorted(candidates)


def select_with_veto(
    scored_rows: list[dict[str, Any]],
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    risk_cap: float,
    risk_prob: np.ndarray,
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    selected: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for item, base, risk in zip(
        scored_rows,
        base_prob,
        risk_prob,
        strict=True,
    ):
        if float(base) < base_threshold or float(risk) > risk_cap:
            continue
        surface, task, query_id = item['key']
        selected.setdefault(surface, {})[(task, query_id)] = dict(item['row']['row'])
    return selected


def evaluate_veto(
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    risk_cap: float,
    risk_prob: np.ndarray,
    scored_rows: list[dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    selected_by_surface = select_with_veto(
        scored_rows,
        base_prob=base_prob,
        base_threshold=base_threshold,
        risk_cap=risk_cap,
        risk_prob=risk_prob,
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
        'risk_cap': risk_cap,
        'surface_results': surface_results,
    }


def cap_score(row: dict[str, Any], *, risk_penalty: float) -> float:
    penalty = 0.0 if row['clean'] else risk_penalty
    negative_tasks = sum(
        len(result['negative_tasks'])
        for result in row['surface_results'].values()
    )
    penalty += risk_penalty * float(negative_tasks)
    return float(row['mean_utility']) - penalty


def choose_risk_cap(
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    risk_penalty: float,
    risk_prob: np.ndarray,
    scored_rows: list[dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    cases = [
        evaluate_veto(
            base_prob=base_prob,
            base_threshold=base_threshold,
            query_rows_by_surface=query_rows_by_surface,
            risk_cap=cap,
            risk_prob=risk_prob,
            scored_rows=scored_rows,
            split=split,
        )
        for cap in cap_candidates(risk_prob)
    ]
    clean_cases = [row for row in cases if row['clean']]
    pool = clean_cases or cases
    pool.sort(
        key=lambda row: cap_score(row, risk_penalty=risk_penalty),
        reverse=True,
    )
    best = dict(pool[0])
    best['clean_cap_available'] = bool(clean_cases)
    best['candidate_count'] = len(cases)
    return best


def summarize_selected(
    scored_rows: list[dict[str, Any]],
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    risk_cap: float,
    risk_prob: np.ndarray,
) -> dict[str, Any]:
    selected = [
        item for item, base, risk in zip(
            scored_rows,
            base_prob,
            risk_prob,
            strict=True,
        )
        if float(base) >= base_threshold and float(risk) <= risk_cap
    ]
    base_selected = [
        item for item, base in zip(scored_rows, base_prob, strict=True)
        if float(base) >= base_threshold
    ]
    if not scored_rows:
        return {
            'base_selected_count': 0,
            'query_count': 0,
            'safe_positive_rate': 0.0,
            'selected_count': 0,
            'selection_rate': 0.0,
            'vetoed_count': 0,
        }
    return {
        'base_selected_count': len(base_selected),
        'query_count': len(scored_rows),
        'safe_positive_rate': float(np.mean([
            item['safe_positive'] for item in selected
        ])) if selected else 0.0,
        'selected_count': len(selected),
        'selection_rate': len(selected) / len(scored_rows),
        'vetoed_count': len(base_selected) - len(selected),
    }


def summarize_selected_tasks_after_veto(
    scored_rows: list[dict[str, Any]],
    *,
    base_prob: np.ndarray,
    base_threshold: float,
    risk_cap: float,
    risk_prob: np.ndarray,
) -> dict[str, dict[str, Any]]:
    kept = []
    for item, base, risk in zip(
        scored_rows,
        base_prob,
        risk_prob,
        strict=True,
    ):
        if float(base) >= base_threshold and float(risk) <= risk_cap:
            kept.append(item)
    return summarize_selected_tasks(
        kept,
        np.ones(len(kept), dtype=float),
        threshold=0.5,
    )


def make_scored_state(
    *,
    args: argparse.Namespace,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    ranker: Any,
    abstainer: Any,
    existence_model: Any,
    score_names: Sequence[str],
) -> dict[str, Any]:
    scored = score_groups(ranker, groups, score_names=score_names)
    top_prob = predict_abstainer(
        abstainer,
        abstain_matrix(scored, score_names=score_names),
    )
    existence_prob = predict_existence_for_scored(
        existence_model,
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
    x_abstain = abstain_matrix(train_scored, score_names=score_names)
    y_abstain = np.asarray([
        int(item['safe_positive']) for item in train_scored
    ], dtype=np.int64)
    abstainer = fit_abstainer(
        model_name=args.abstain_model,
        seed=args.seed + 17,
        x_train=x_abstain,
        y_train=y_abstain,
    )
    x_exist, y_exist, _ = make_examples(train_groups, score_names=score_names)
    existence_model = build_existence_model(args.seed + 31, args.existence_model)
    existence_model.fit(x_exist, y_exist)

    train_state = make_scored_state(
        args=args,
        groups=train_groups,
        ranker=ranker,
        abstainer=abstainer,
        existence_model=existence_model,
        score_names=score_names,
    )
    eval_state = make_scored_state(
        args=args,
        groups=eval_groups,
        ranker=ranker,
        abstainer=abstainer,
        existence_model=existence_model,
        score_names=score_names,
    )
    x_risk = risk_matrix(
        train_state['scored'],
        base_prob=train_state['base_prob'],
        existence_prob=train_state['existence_prob'],
        score_names=score_names,
        top_prob=train_state['top_prob'],
    )
    y_risk = np.asarray([
        risk_label(item) for item in train_state['scored']
    ], dtype=np.int64)
    if len(set(y_risk.tolist())) < 2:
        raise ValueError('M817 needs risk label variation')
    risk_model = build_risk_model(args.seed + 43, args.risk_model)
    risk_model.fit(x_risk, y_risk)
    train_risk_prob = predict_positive(risk_model, x_risk)
    eval_risk_prob = predict_positive(
        risk_model,
        risk_matrix(
            eval_state['scored'],
            base_prob=eval_state['base_prob'],
            existence_prob=eval_state['existence_prob'],
            score_names=score_names,
            top_prob=eval_state['top_prob'],
        ),
    )
    cap_info = choose_risk_cap(
        base_prob=train_state['base_prob'],
        base_threshold=args.base_threshold_floor,
        query_rows_by_surface=query_rows_by_surface,
        risk_penalty=args.risk_penalty,
        risk_prob=train_risk_prob,
        scored_rows=train_state['scored'],
        split=args.train_split,
    )
    risk_cap = float(cap_info['risk_cap'])
    eval_result_all = evaluate_veto(
        base_prob=eval_state['base_prob'],
        base_threshold=args.base_threshold_floor,
        query_rows_by_surface=query_rows_by_surface,
        risk_cap=risk_cap,
        risk_prob=eval_risk_prob,
        scored_rows=eval_state['scored'],
        split=args.eval_split,
    )
    eval_result = eval_result_all['surface_results'][heldout]
    eval_summary = summarize_selected(
        eval_state['scored'],
        base_prob=eval_state['base_prob'],
        base_threshold=args.base_threshold_floor,
        risk_cap=risk_cap,
        risk_prob=eval_risk_prob,
    )
    return {
        'base_threshold': args.base_threshold_floor,
        'eval_result': eval_result,
        'eval_summary': eval_summary,
        'eval_task_summary': summarize_selected_tasks_after_veto(
            eval_state['scored'],
            base_prob=eval_state['base_prob'],
            base_threshold=args.base_threshold_floor,
            risk_cap=risk_cap,
            risk_prob=eval_risk_prob,
        ),
        'heldout': heldout,
        'risk_cap': risk_cap,
        'risk_cap_info': cap_info,
        'train_stats': train_stats,
        'train_summary': summarize_selected(
            train_state['scored'],
            base_prob=train_state['base_prob'],
            base_threshold=args.base_threshold_floor,
            risk_cap=risk_cap,
            risk_prob=train_risk_prob,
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
            'M817 passed common clean held-out replay. The risk-first veto '
            'keeps useful generated-bundle gains while removing harmful rows.'
        )
    clean = [
        row for row in cases
        if row['eval_result']['gate']
        and not row['eval_result']['negative_tasks']
    ]
    partial = [
        row for row in cases
        if row['eval_result']['utility'] > 0.0
    ]
    if clean and partial:
        return (
            'M817 partially improves harmful-row control, but does not pass '
            'the common useful clean gate. Inspect remaining failures before '
            'scaling.'
        )
    return (
        'M817 failed to recover a useful clean selector. If this is the best '
        'risk-first veto, pause generated-bundle selection and rebuild the '
        'proposal/top-bundle teacher.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M817 keeps the M816 existence-guarded selector but adds a separate',
        'risk-first top-bundle veto.  The veto is trained on selected top',
        'bundles only and uses no task identity.',
        '',
        '## Held-out Replay',
        '',
        '| Held-out | Base Thr | Risk Cap | Clean | Applied | Vetoed | dMAP | '
        'dNDCG | dMRR | dRecall | dCUB | dO@100 | Utility | Safe Rate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['cases']:
        result = row['eval_result']
        delta = result['delta']
        summary = row['eval_summary']
        lines.append(
            '| {heldout} | {base:.3f} | {cap:.4f} | {clean} | {applied} | '
            '{vetoed} | {dmap} | {dndcg} | {dmrr} | {drecall} | {dcub} | '
            '{doverlap} | {utility:+.6f} | {safe:.3f} |'.format(
                heldout=row['heldout'],
                base=float(row['base_threshold']),
                cap=float(row['risk_cap']),
                clean=int(bool(result['gate']) and not result['negative_tasks']),
                applied=int(result['applied_queries']),
                vetoed=int(summary['vetoed_count']),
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
        'base_threshold_floor': args.base_threshold_floor,
        'cases': cases,
        'combine': args.combine,
        'decision': make_decision(cases),
        'feature_jsonl': str(args.feature_jsonl),
        'risk_model': args.risk_model,
        'schema': 'm817_risk_first_top_bundle_veto_v1',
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
