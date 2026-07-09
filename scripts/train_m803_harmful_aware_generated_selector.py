#!/usr/bin/env python3
"""M803 harmful-aware selector over the M802 feature table."""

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

from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from audit_m764_rank_trace_feedback import evaluate_selected  # noqa: E402
from audit_m770_proposal_quality import metric_deltas  # noqa: E402
from audit_m770_proposal_quality import row_label  # noqa: E402
from audit_m794_context_bundle_proposal_generator import parse_surface  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402
from train_m799_interaction_generated_bundle_selector import FEATURES  # noqa: E402
from train_m799_interaction_generated_bundle_selector import safe_float  # noqa: E402
from train_m799_interaction_generated_bundle_selector import select_cross_zero  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-jsonl', required=True, type=Path)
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
    parser.add_argument('--score-name', action='append')
    parser.add_argument('--seed', type=int, default=8031)
    parser.add_argument(
        '--include-crossing-rows',
        action='store_true',
        help='Disable default cross-zero safety filter.',
    )
    parser.add_argument(
        '--lambda-harm',
        action='append',
        type=float,
        default=None,
    )
    parser.add_argument(
        '--min-meaningful-utility',
        type=float,
        default=5.0e-5,
    )
    parser.add_argument(
        '--title',
        default='M803 Harmful-Aware Generated Selector',
    )
    return parser.parse_args()


def load_query_rows(
    surface_specs: list[dict[str, Any]],
) -> dict[str, dict[tuple[str, str, str, str], dict[str, Any]]]:
    return {
        surface['name']: query_metric_rows(iter_jsonl(surface['query_rows']))
        for surface in surface_specs
    }


def iter_feature_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def harmful_from_delta(delta: dict[str, float]) -> bool:
    eps = 1.0e-12
    return (
        delta['dense_overlap_at_100'] < -eps
        or delta['candidate_upper_bound'] < -eps
        or delta['map_at_100'] < -eps
        or delta['ndcg_at_10'] < -eps
        or delta['mrr_at_20'] < -eps
    )


def annotate_rows(
    rows: list[dict[str, Any]],
    *,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        surface = str(row['surface'])
        key = (
            str(row['task']),
            str(row['query_id']),
            str(row['split']),
            'm549_frozen',
        )
        baseline = query_rows_by_surface[surface][key]
        delta = metric_deltas(row['row'], baseline)
        labels = row_label(delta)
        output.append({
            **row,
            'delta': delta,
            'harmful': harmful_from_delta(delta),
            'strict_positive': bool(labels['query_strict_positive']),
            'strict_safe': bool(labels['query_strict_safe']),
        })
    return output


def filter_rows(
    rows: list[dict[str, Any]],
    *,
    include_crossing_rows: bool,
) -> list[dict[str, Any]]:
    if include_crossing_rows:
        return rows
    return select_cross_zero(rows)


def matrix(rows: list[dict[str, Any]], features: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [
            [safe_float(row['features'].get(feature)) for feature in features]
            for row in rows
        ],
        dtype=np.float32,
    )


def labels(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    return np.asarray([int(bool(row[key])) for row in rows], dtype=np.int64)


def models(seed: int) -> dict[str, Any]:
    return {
        'hgb': HistGradientBoostingClassifier(
            l2_regularization=0.5,
            learning_rate=0.025,
            max_iter=180,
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


def predict_positive(model: Any, x_data: np.ndarray) -> np.ndarray:
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(x_data)[:, 1]
    scores = model.decision_function(x_data)
    return 1.0 / (1.0 + np.exp(-scores))


def candidate_thresholds(scores: np.ndarray) -> list[float]:
    values = sorted({float(value) for value in scores})
    if not values:
        return [1.0]
    if len(values) <= 180:
        return values
    quantiles = np.linspace(0.50, 0.9975, 180)
    return sorted({float(np.quantile(scores, q)) for q in quantiles})


def split_surface_rows(
    rows: list[dict[str, Any]],
    *,
    score_name: str,
    split: str,
    surfaces: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    names = {surface['name'] for surface in surfaces}
    return [
        row for row in rows
        if row['score_name'] == score_name
        and row['split'] == split
        and row['surface'] in names
    ]


def select_by_scores(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
    threshold: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    best_scores: dict[tuple[str, str], float] = {}
    for row, score in zip(rows, scores, strict=True):
        score = float(score)
        if score < threshold:
            continue
        key = (str(row['task']), str(row['query_id']))
        if key not in best_scores or score > best_scores[key]:
            best_scores[key] = score
            selected[key] = dict(row['row'])
    return selected


def evaluate_threshold(
    *,
    scores_by_surface: dict[str, np.ndarray],
    split: str,
    surfaces: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        rows = surface['rows'][split]
        selected = select_by_scores(
            rows,
            scores_by_surface[surface['name']],
            threshold,
        )
        results[surface['name']] = evaluate_selected(
            query_rows=surface['query_rows'],
            selected=selected,
            split=split,
        )
    utilities = [float(row['utility']) for row in results.values()]
    return {
        'all_gate': all(bool(row['gate']) for row in results.values()),
        'all_no_negative_tasks': all(
            not row['negative_tasks']
            for row in results.values()
        ),
        'mean_applied': float(np.mean([
            row['applied_queries'] for row in results.values()
        ])),
        'mean_delta': {
            metric: float(np.mean([
                row['delta'][metric] for row in results.values()
            ]))
            for metric in next(iter(results.values()))['delta']
        },
        'mean_utility': float(np.mean(utilities)),
        'min_utility': float(np.min(utilities)),
        'surface_results': results,
        'threshold': float(threshold),
    }


def build_surfaces(
    *,
    rows: list[dict[str, Any]],
    score_name: str,
    split_rows: dict[str, dict[str, list[dict[str, Any]]]],
    surface_specs: list[dict[str, Any]],
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
) -> list[dict[str, Any]]:
    surfaces = []
    for surface in surface_specs:
        name = surface['name']
        surfaces.append({
            'name': name,
            'query_rows': query_rows_by_surface[name],
            'rows': {
                split: split_rows[split][name]
                for split in split_rows
            },
            'score_name': score_name,
        })
    return surfaces


def train_models(
    *,
    model_name: str,
    seed: int,
    train_rows: list[dict[str, Any]],
) -> tuple[Any, Any]:
    model_map = models(seed)
    pos_model = model_map[model_name]
    harm_model = models(seed + 1)[model_name]
    x_train = matrix(train_rows, FEATURES)
    y_pos = labels(train_rows, 'strict_positive')
    y_harm = labels(train_rows, 'harmful')
    if len(set(y_pos.tolist())) < 2 or len(set(y_harm.tolist())) < 2:
        raise ValueError('M803 needs positive and harmful label variation')
    pos_model.fit(x_train, y_pos)
    harm_model.fit(x_train, y_harm)
    return pos_model, harm_model


def score_rows(
    *,
    harm_lambda: float,
    harm_model: Any,
    pos_model: Any,
    rows: list[dict[str, Any]],
) -> np.ndarray:
    x_data = matrix(rows, FEATURES)
    return (
        predict_positive(pos_model, x_data)
        - harm_lambda * predict_positive(harm_model, x_data)
    )


def train_and_score(
    *,
    args: argparse.Namespace,
    harm_lambda: float,
    model_name: str,
    score_name: str,
    surfaces: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    pos_model, harm_model = train_models(
        model_name=model_name,
        seed=args.seed,
        train_rows=train_rows,
    )
    dev_scores = {
        surface['name']: score_rows(
            harm_lambda=harm_lambda,
            harm_model=harm_model,
            pos_model=pos_model,
            rows=surface['rows'][args.train_split],
        )
        for surface in surfaces
    }
    test_scores = {
        surface['name']: score_rows(
            harm_lambda=harm_lambda,
            harm_model=harm_model,
            pos_model=pos_model,
            rows=surface['rows'][args.eval_split],
        )
        for surface in surfaces
    }
    thresholds = candidate_thresholds(np.concatenate(list(dev_scores.values())))
    dev_results = [
        evaluate_threshold(
            scores_by_surface=dev_scores,
            split=args.train_split,
            surfaces=surfaces,
            threshold=threshold,
        )
        for threshold in thresholds
    ]
    clean_dev = [
        row for row in dev_results
        if row['all_gate'] and row['all_no_negative_tasks']
    ]
    ranked = clean_dev or dev_results
    ranked.sort(
        key=lambda row: (
            row['all_gate'],
            row['all_no_negative_tasks'],
            row['min_utility'],
            row['mean_utility'],
            row['mean_applied'],
        ),
        reverse=True,
    )
    best_dev = ranked[0]
    test = evaluate_threshold(
        scores_by_surface=test_scores,
        split=args.eval_split,
        surfaces=surfaces,
        threshold=float(best_dev['threshold']),
    )
    return {
        'dev': best_dev,
        'harm_lambda': float(harm_lambda),
        'model': model_name,
        'score_name': score_name,
        'test': test,
    }


def run_score_name(
    *,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    score_name: str,
    surface_specs: list[dict[str, Any]],
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
) -> list[dict[str, Any]]:
    split_rows = {
        split: {
            surface['name']: filter_rows(
                split_surface_rows(
                    rows,
                    score_name=score_name,
                    split=split,
                    surfaces=[surface],
                ),
                include_crossing_rows=args.include_crossing_rows,
            )
            for surface in surface_specs
        }
        for split in (args.train_split, args.eval_split)
    }
    train_rows = [
        row
        for surface_rows in split_rows[args.train_split].values()
        for row in surface_rows
    ]
    surfaces = build_surfaces(
        rows=rows,
        score_name=score_name,
        split_rows=split_rows,
        surface_specs=surface_specs,
        query_rows_by_surface=query_rows_by_surface,
    )
    lambdas = args.lambda_harm or [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    return [
        train_and_score(
            args=args,
            harm_lambda=harm_lambda,
            model_name=model_name,
            score_name=score_name,
            surfaces=surfaces,
            train_rows=train_rows,
        )
        for model_name in ('logistic', 'hgb')
        for harm_lambda in lambdas
    ]


def make_decision(
    *,
    candidates: list[dict[str, Any]],
    min_meaningful_utility: float,
) -> str:
    passing = [
        row for row in candidates
        if row['test']['all_gate'] and row['test']['all_no_negative_tasks']
    ]
    if not passing:
        return (
            'M803 found no clean harmful-aware selector. The current feature '
            'table is still insufficient for deployable selection.'
        )
    best = max(passing, key=lambda row: row['test']['mean_utility'])
    if float(best['test']['mean_utility']) < min_meaningful_utility:
        return (
            'M803 is clean but too small. Harmful supervision helps safety but '
            'does not recover useful scale.'
        )
    return (
        'M803 found a clean harmful-aware selector worth one broader replay.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M803 uses the M802 cached feature table and trains separate',
        'strict-positive and harmful-row heads.  Candidate score is',
        '`p_positive - lambda * p_harmful`; dev selects a global threshold',
        'under the same strict surface gate.',
        '',
        '## Test Results',
        '',
        '| Score | Model | Lambda | Gate | Clean | Applied | dMAP | dNDCG | '
        'dRecall | dMRR | dCUB | dO@100 | Utility | Negative Surfaces |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['candidates']:
        test = row['test']
        delta = test['mean_delta']
        negative = []
        for surface, result in test['surface_results'].items():
            if result['negative_tasks']:
                tasks = ','.join(result['negative_tasks'])
                negative.append(f'{surface}:{tasks}')
        lines.append(
            '| {score} | {model} | {lam:.1f} | {gate} | {clean} | '
            '{applied:.1f} | {dmap} | {dndcg} | {drecall} | {dmrr} | '
            '{dcub} | {doverlap} | {utility:+.6f} | {negative} |'.format(
                score=row['score_name'],
                model=row['model'],
                lam=float(row['harm_lambda']),
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
                drecall=fmt(float(delta['recall_at_100'])),
                dmrr=fmt(float(delta['mrr_at_20'])),
                dcub=fmt(float(delta['candidate_upper_bound'])),
                doverlap=fmt(float(delta['dense_overlap_at_100'])),
                utility=float(test['mean_utility']),
                negative='; '.join(negative) or 'None',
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
    query_rows_by_surface = load_query_rows(surface_specs)
    rows = annotate_rows(
        iter_feature_rows(args.feature_jsonl),
        query_rows_by_surface=query_rows_by_surface,
    )
    score_names = args.score_name or sorted({
        str(row['score_name']) for row in rows
    })
    candidates = [
        candidate
        for score_name in score_names
        for candidate in run_score_name(
            args=args,
            rows=rows,
            score_name=score_name,
            surface_specs=surface_specs,
            query_rows_by_surface=query_rows_by_surface,
        )
    ]
    candidates.sort(
        key=lambda row: (
            row['test']['all_gate'],
            row['test']['all_no_negative_tasks'],
            row['test']['mean_utility'],
        ),
        reverse=True,
    )
    payload = {
        'candidates': candidates,
        'config': {
            'feature_jsonl': str(args.feature_jsonl),
            'features': list(FEATURES),
            'include_crossing_rows': bool(args.include_crossing_rows),
            'lambda_harm': args.lambda_harm or [0.0, 0.5, 1.0, 2.0, 3.0, 5.0],
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surface_specs, args.surface, strict=True)
            ],
        },
        'schema': 'm803_harmful_aware_generated_selector_v1',
    }
    payload['decision'] = make_decision(
        candidates=candidates,
        min_meaningful_utility=args.min_meaningful_utility,
    )
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
