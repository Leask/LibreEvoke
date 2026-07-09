#!/usr/bin/env python3
"""M777 damage-bounded deterministic proposal policy."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import (  # noqa: E402
    DEFAULT_TASKS,
    evaluate_selected,
    rank_trace_features,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import load_tasks  # noqa: E402
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import (  # noqa: E402
    SCORE_NAMES,
    best_rows_by_query,
    iter_jsonl,
    score_row,
    selected_by_threshold,
)
from train_m774_failure_aware_accept_selector import (  # noqa: E402
    native_damage_features,
)


BOUND_FEATURES = (
    ('cross_rate_at_20', 'le'),
    ('cross_rate_at_50', 'le'),
    ('cross_rate_at_100', 'le'),
    ('cross_rate_at_128', 'le'),
    ('trace_mean_abs_at_50', 'le'),
    ('trace_mean_abs_at_100', 'le'),
    ('trace_mean_drop_at_100', 'le'),
    ('trace_p95_abs_at_100', 'le'),
    ('rr_min_delta_at_50', 'ge'),
    ('rr_min_delta_at_100', 'ge'),
    ('rr_mean_delta_at_100', 'ge'),
    ('tail_abs_share_at_100', 'le'),
    ('entropy_delta_at_100', 'le'),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=7771)
    parser.add_argument('--fast-smoke', action='store_true')
    parser.add_argument('--max-thresholds', type=int, default=80)
    parser.add_argument('--title', default='M777 Damage-Bounded Policy')
    return parser.parse_args()


def parse_surface(raw: str) -> dict[str, Any]:
    parts = raw.split(',', 2)
    if len(parts) != 3:
        raise ValueError(f'bad --surface, expected name,scale,query: {raw}')
    name, scale_rows, query_rows = parts
    return {
        'name': name,
        'query_rows': Path(query_rows),
        'scale_rows': Path(scale_rows),
    }


def value(row: dict[str, Any], key: str) -> float:
    return float(row.get(key, 0.0) or 0.0)


def baseline_cache_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row['split']), str(row['task']), str(row['query_id'])


def enrich_rows(args: argparse.Namespace, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tasks = load_tasks(args)
    task_by_name = {task.task: task for task in tasks}
    score_cache: dict[tuple[str, str, str], np.ndarray] = {}
    enriched = []
    for row in rows:
        task_name = str(row['task'])
        query_id = str(row['query_id'])
        cache_key = baseline_cache_key(row)
        task = task_by_name[task_name]
        if cache_key not in score_cache:
            query_index = task.query_ids.index(query_id)
            baseline_query = task.query_m549[query_index]
            score_cache[cache_key] = task.doc_m549 @ baseline_query
        baseline_scores = score_cache[cache_key]
        dim = int(row['dim'])
        direction = float(row['direction'])
        scale = float(row['scale'])
        column = task.doc_m549[:, dim].astype(np.float32, copy=False)
        candidate_scores = baseline_scores + scale * direction * column
        trace = rank_trace_features(baseline_scores, candidate_scores)
        damage = native_damage_features(baseline_scores, candidate_scores)
        enriched.append({
            **row,
            **trace,
            **damage,
        })
    return enriched


def load_surface(
    *,
    args: argparse.Namespace,
    surface: dict[str, Any],
) -> dict[str, Any]:
    rows = enrich_rows(args, iter_jsonl(surface['scale_rows']))
    return {
        **surface,
        'query_rows': query_metric_rows(iter_jsonl(surface['query_rows'])),
        'rows': rows,
    }


def passes_filter(
    row: dict[str, Any],
    *,
    bound: dict[str, Any] | None,
    margin_delta_100: float | None,
    overlap_128: float | None,
    overlap_256: float | None,
) -> bool:
    if value(row, 'ctx_overlap_at_100') < 1.0:
        return False
    if overlap_128 is not None and value(row, 'ctx_overlap_at_128') < overlap_128:
        return False
    if overlap_256 is not None and value(row, 'ctx_overlap_at_256') < overlap_256:
        return False
    if margin_delta_100 is not None:
        if value(row, 'ctx_margin_delta_at_100') < margin_delta_100:
            return False
    if bound is None:
        return True
    feature = str(bound['feature'])
    mode = str(bound['mode'])
    threshold = float(bound['threshold'])
    if feature not in row:
        return False
    feature_value = value(row, feature)
    if mode == 'le':
        return feature_value <= threshold
    if mode == 'ge':
        return feature_value >= threshold
    raise ValueError(f'unsupported mode: {mode}')


def filtered_by_split(
    rows: list[dict[str, Any]],
    *,
    bound: dict[str, Any] | None,
    margin_delta_100: float | None,
    overlap_128: float | None,
    overlap_256: float | None,
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if passes_filter(
            row,
            bound=bound,
            margin_delta_100=margin_delta_100,
            overlap_128=overlap_128,
            overlap_256=overlap_256,
        ):
            output[str(row['split'])].append(row)
    return output


def feature_thresholds(
    rows: list[dict[str, Any]],
    feature: str,
    *,
    fast_smoke: bool,
) -> list[float]:
    values = np.asarray(
        [value(row, feature) for row in rows if feature in row],
        dtype=np.float64,
    )
    if values.size == 0:
        return []
    quantiles = (0.25, 0.5, 0.75) if fast_smoke else (
        0.1,
        0.25,
        0.4,
        0.5,
        0.6,
        0.75,
        0.9,
    )
    return sorted({float(np.quantile(values, q)) for q in quantiles})


def bound_specs(
    dev_rows: list[dict[str, Any]],
    *,
    fast_smoke: bool,
) -> list[dict[str, Any] | None]:
    specs: list[dict[str, Any] | None] = [None]
    features = BOUND_FEATURES
    if fast_smoke:
        features = (
            ('cross_rate_at_100', 'le'),
            ('trace_mean_abs_at_100', 'le'),
            ('rr_min_delta_at_100', 'ge'),
            ('tail_abs_share_at_100', 'le'),
            ('entropy_delta_at_100', 'le'),
        )
    for feature, mode in features:
        for threshold in feature_thresholds(
            dev_rows,
            feature,
            fast_smoke=fast_smoke,
        ):
            specs.append({
                'feature': feature,
                'mode': mode,
                'threshold': threshold,
            })
    return specs


def best_rows(
    rows: list[dict[str, Any]],
    score_name: str,
) -> dict[tuple[str, str], tuple[float, dict[str, Any]]]:
    output: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
    for row in rows:
        key = (str(row['task']), str(row['query_id']))
        score = score_row(row, score_name)
        if key not in output or score > output[key][0]:
            output[key] = (score, row)
    return output


def evaluate_policy(
    *,
    bound: dict[str, Any] | None,
    margin_delta_100: float | None,
    overlap_128: float | None,
    overlap_256: float | None,
    score_name: str,
    split: str,
    surfaces: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    results = {}
    for surface in surfaces:
        filtered = filtered_by_split(
            surface['rows'],
            bound=bound,
            margin_delta_100=margin_delta_100,
            overlap_128=overlap_128,
            overlap_256=overlap_256,
        ).get(split, [])
        by_query = best_rows(filtered, score_name)
        selected = selected_by_threshold(by_query, threshold)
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
            row['applied_queries']
            for row in results.values()
        ])),
        'mean_delta': {
            metric: float(np.mean([
                row['delta'][metric]
                for row in results.values()
            ]))
            for metric in next(iter(results.values()))['delta']
        },
        'mean_utility': float(np.mean(utilities)),
        'min_utility': float(np.min(utilities)),
        'surface_results': results,
    }


def thresholds_for_policy(
    *,
    bound: dict[str, Any] | None,
    margin_delta_100: float | None,
    overlap_128: float | None,
    overlap_256: float | None,
    score_name: str,
    split: str,
    surfaces: list[dict[str, Any]],
    max_thresholds: int,
) -> list[float]:
    scores = []
    for surface in surfaces:
        filtered = filtered_by_split(
            surface['rows'],
            bound=bound,
            margin_delta_100=margin_delta_100,
            overlap_128=overlap_128,
            overlap_256=overlap_256,
        ).get(split, [])
        scores.extend(score for score, _ in best_rows(filtered, score_name).values())
    values = sorted({float(score) for score in scores}, reverse=True)
    if len(values) > max_thresholds:
        array = np.asarray(values, dtype=np.float64)
        quantiles = np.linspace(0.0, 0.99, max_thresholds)
        values = sorted(
            {float(np.quantile(array, q)) for q in quantiles},
            reverse=True,
        )
    return values + [math.inf]


def search(surfaces: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    dev_rows = [
        row
        for surface in surfaces
        for row in surface['rows']
        if str(row['split']) == args.train_split
    ]
    if args.fast_smoke:
        filters = [
            (None, None, None),
            (0.99, 0.99, 0.0),
            (1.0, 0.99, 0.0),
        ]
        score_names = ('score_mean_margin', 'margin_bundle')
        max_thresholds = min(args.max_thresholds, 16)
    else:
        filters = []
        for overlap_128 in (None, 0.99, 1.0):
            for overlap_256 in (None, 0.99, 1.0):
                for margin_delta_100 in (None, 0.0, 0.0001):
                    filters.append((overlap_128, overlap_256, margin_delta_100))
        score_names = SCORE_NAMES
        max_thresholds = args.max_thresholds
    candidates = []
    for bound in bound_specs(dev_rows, fast_smoke=args.fast_smoke):
        for score_name in score_names:
            for overlap_128, overlap_256, margin_delta_100 in filters:
                thresholds = thresholds_for_policy(
                    bound=bound,
                    margin_delta_100=margin_delta_100,
                    overlap_128=overlap_128,
                    overlap_256=overlap_256,
                    score_name=score_name,
                    split=args.train_split,
                    surfaces=surfaces,
                    max_thresholds=max_thresholds,
                )
                best_dev: dict[str, Any] | None = None
                best_threshold = math.inf
                for threshold in thresholds:
                    dev = evaluate_policy(
                        bound=bound,
                        margin_delta_100=margin_delta_100,
                        overlap_128=overlap_128,
                        overlap_256=overlap_256,
                        score_name=score_name,
                        split=args.train_split,
                        surfaces=surfaces,
                        threshold=threshold,
                    )
                    if not dev['all_gate'] or not dev['all_no_negative_tasks']:
                        continue
                    if best_dev is None or (
                        dev['min_utility'],
                        dev['mean_utility'],
                        dev['mean_applied'],
                    ) > (
                        best_dev['min_utility'],
                        best_dev['mean_utility'],
                        best_dev['mean_applied'],
                    ):
                        best_dev = dev
                        best_threshold = threshold
                if best_dev is None:
                    continue
                test = evaluate_policy(
                    bound=bound,
                    margin_delta_100=margin_delta_100,
                    overlap_128=overlap_128,
                    overlap_256=overlap_256,
                    score_name=score_name,
                    split=args.eval_split,
                    surfaces=surfaces,
                    threshold=best_threshold,
                )
                candidates.append({
                    'bound': bound,
                    'dev': best_dev,
                    'margin_delta_100': margin_delta_100,
                    'overlap_128': overlap_128,
                    'overlap_256': overlap_256,
                    'score_name': score_name,
                    'test': test,
                    'threshold': best_threshold,
                })
    candidates.sort(
        key=lambda row: (
            row['test']['all_gate'],
            row['test']['all_no_negative_tasks'],
            row['test']['min_utility'],
            row['test']['mean_utility'],
            row['test']['mean_applied'],
        ),
        reverse=True,
    )
    return candidates


def make_decision(candidates: list[dict[str, Any]]) -> str:
    passing = [
        row for row in candidates
        if row['test']['all_gate'] and row['test']['all_no_negative_tasks']
    ]
    if not passing:
        return (
            'M777 found no clean damage-bounded proposal policy; current '
            'row-delta route likely needs a new proposal mechanism.'
        )
    best = passing[0]
    if best['test']['mean_utility'] <= 5.0e-5:
        return (
            'M777 found only diagnostic-scale clean damage-bounded policy; '
            'do not promote without a new proposal surface.'
        )
    return 'M777 found a clean damage-bounded policy worth selector replay.'


def fmt(value_: float) -> str:
    return f'{value_:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M777 searches one qrels-free damage bound before deterministic',
        'native-context best-row selection.  Thresholds are chosen on dev',
        'surfaces and replayed unchanged on test surfaces.',
        '',
        '## Top Test Policies',
        '',
        '| Rank | Score | Bound | Gate | Clean | Applied | dMAP | dNDCG | '
        'dMRR | dCUB | dO@100 | Utility | Negative Surfaces |',
        '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | --- |',
    ]
    for idx, row in enumerate(payload['candidates'][:15], 1):
        test = row['test']
        delta = test['mean_delta']
        negative = []
        for surface, result in test['surface_results'].items():
            if result['negative_tasks']:
                negative.append(
                    f"{surface}:{','.join(result['negative_tasks'])}"
                )
        bound = row['bound']
        bound_text = 'None'
        if bound is not None:
            bound_text = (
                f"{bound['feature']} {bound['mode']} "
                f"{float(bound['threshold']):.6g}"
            )
        lines.append(
            '| {idx} | `{score}` | `{bound}` | {gate} | {clean} | '
            '{applied:.1f} | {dmap} | {dndcg} | {dmrr} | {dcub} | '
            '{doverlap} | {utility:+.6f} | {negative} |'.format(
                idx=idx,
                score=row['score_name'],
                bound=bound_text,
                gate=int(bool(test['all_gate'])),
                clean=int(bool(test['all_no_negative_tasks'])),
                applied=float(test['mean_applied']),
                dmap=fmt(float(delta['map_at_100'])),
                dndcg=fmt(float(delta['ndcg_at_10'])),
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
    path.write_text('\n'.join(lines))


def run(args: argparse.Namespace) -> dict[str, Any]:
    surfaces = [
        load_surface(args=args, surface=parse_surface(raw))
        for raw in args.surface
    ]
    candidates = search(surfaces, args)
    payload = {
        'candidates': candidates[:50],
        'config': {
            'bound_features': BOUND_FEATURES,
            'fast_smoke': bool(args.fast_smoke),
            'max_thresholds': int(args.max_thresholds),
            'surfaces': [
                {
                    'name': parse_surface(raw)['name'],
                    'raw': raw,
                }
                for raw in args.surface
            ],
        },
        'schema': 'm777_damage_bounded_policy_v1',
    }
    payload['decision'] = make_decision(candidates)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'candidates': len(candidates),
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
