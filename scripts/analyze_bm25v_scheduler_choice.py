#!/usr/bin/env python3
"""Analyze whether BM25v query telemetry can choose a scheduler variant."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import statistics
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = Path('/tmp/bm25v-scheduler-choice/summary.json')
DEFAULT_REPORT = Path('/tmp/bm25v-scheduler-choice/report.md')


PREQUERY_FEATURES = {
    'stream_query_label_count': (
        'field_term_block_stream_query_metadata.query_label_count'
    ),
    'stream_matched_label_count': (
        'field_term_block_stream_query_metadata.matched_label_count'
    ),
    'stream_missing_label_count': (
        'field_term_block_stream_query_metadata.missing_label_count'
    ),
    'stream_label_count': 'field_term_block_stream_query_metadata.label_count',
    'stream_block_ref_count': (
        'field_term_block_stream_query_metadata.block_ref_count'
    ),
    'stream_best_block_ref_count': (
        'field_term_block_stream_query_metadata.best_block_ref_count'
    ),
    'stream_bytes': 'field_term_block_stream_query_metadata.bytes',
    'stream_best_bytes': 'field_term_block_stream_query_metadata.best_bytes',
    'stream_streams_bytes': (
        'field_term_block_stream_query_metadata.streams_bytes'
    ),
    'stream_to_fixed_ref_ratio': (
        'field_term_block_stream_query_metadata.stream_to_fixed_ref_ratio'
    ),
    'block_query_label_count': (
        'field_term_block_query_metadata.query_label_count'
    ),
    'block_query_matched_label_count': (
        'field_term_block_query_metadata.matched_label_count'
    ),
    'block_query_missing_label_count': (
        'field_term_block_query_metadata.missing_label_count'
    ),
    'block_query_block_ref_count': (
        'field_term_block_query_metadata.block_ref_count'
    ),
    'block_query_best_single_layout_block_refs': (
        'field_term_block_query_metadata.best_single_layout_block_refs'
    ),
    'block_query_bytes': 'field_term_block_query_metadata.bytes',
    'block_query_best_single_layout_bytes': (
        'field_term_block_query_metadata.best_single_layout_bytes'
    ),
}


DIAGNOSTIC_FEATURES = {
    'baseline_exact_score_evaluations': (
        'source_summary.exact_score_evaluations'
    ),
    'baseline_bound_checked_rows': (
        'source_summary.source_union_probe_bound_checked_rows'
    ),
    'baseline_bound_skipped_rows': (
        'source_summary.source_union_probe_bound_skipped_rows'
    ),
    'baseline_vector_cache_misses': (
        'source_summary.bm25_bound_vector_upper_cache_misses'
    ),
    'baseline_vector_prefetch_rows': (
        'source_summary.bm25_bound_vector_upper_prefetch_rows'
    ),
    'baseline_tail_rows': 'source_summary.bm25_bound_tail_rows',
    'baseline_stream_decoded_refs': (
        'source_summary.'
        'bm25_bound_vector_upper_prefetch_field_term_stream_decoded_refs'
    ),
    'baseline_stream_decoded_bytes': (
        'source_summary.'
        'bm25_bound_vector_upper_prefetch_field_term_stream_decoded_bytes'
    ),
    'baseline_stream_matched_labels': (
        'source_summary.'
        'bm25_bound_vector_upper_prefetch_field_term_stream_matched_labels'
    ),
    'baseline_stream_decode_ms': (
        'source_summary.'
        'bm25_bound_vector_upper_prefetch_field_term_stream_decode_ms'
    ),
}


@dataclasses.dataclass(frozen=True)
class QueryRow:
    """Paired baseline/candidate timing for one query."""

    dataset: str
    query_index: int
    baseline_ms: float
    candidate_ms: float
    prequery_features: dict[str, float]
    diagnostic_features: dict[str, float]


@dataclasses.dataclass(frozen=True)
class Rule:
    """Single-threshold selector rule."""

    feature: str
    direction: str
    threshold: float

    def selects_candidate(self, row: QueryRow, feature_group: str) -> bool:
        features = select_feature_group(row, feature_group)
        value = features.get(self.feature)
        if value is None:
            return False
        if self.direction == '<=':
            return value <= self.threshold
        if self.direction == '>=':
            return value >= self.threshold
        raise ValueError(f'unknown direction: {self.direction}')

    def to_json(self) -> dict[str, Any]:
        return {
            'feature': self.feature,
            'direction': self.direction,
            'threshold': self.threshold,
        }

    def describe(self) -> str:
        return f'{self.feature} {self.direction} {self.threshold:g}'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Compare a baseline BM25v scheduler with a candidate scheduler '
            'using paired per-query benchmark JSON files. The analyzer '
            'evaluates always-on policies, an oracle selector, and simple '
            'leave-one-dataset-out telemetry rules.'
        ),
    )
    parser.add_argument(
        '--baseline-case-output',
        action='append',
        default=[],
        metavar='CASE=PATH',
        help='Baseline per-case output JSON.',
    )
    parser.add_argument(
        '--candidate-case-output',
        action='append',
        default=[],
        metavar='CASE=PATH',
        help='Candidate per-case output JSON for the same case.',
    )
    parser.add_argument('--candidate-name', default='candidate')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def parse_case_paths(raw_items: list[str], flag: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for item in raw_items:
        if '=' not in item:
            raise ValueError(f'{flag} must use CASE=PATH syntax')
        case, raw_path = item.split('=', 1)
        case = case.strip()
        if not case:
            raise ValueError(f'{flag} case name must not be empty')
        paths[case] = Path(raw_path).expanduser()
    return paths


def read_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'expected object JSON: {path}')
    return payload


def nested_get(payload: dict[str, Any], dotted: str) -> Any:
    current: Any = payload
    for key in dotted.split('.'):
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        result = float(value)
        if math.isfinite(result):
            return result
    return None


def query_index(query: dict[str, Any], offset: int) -> int:
    value = query.get('query_index')
    if isinstance(value, int):
        return value
    return offset


def query_mean_ms(query: dict[str, Any]) -> float:
    timing = query.get('timing_stats') or {}
    value = as_float(timing.get('mean_ms'))
    if value is not None:
        return value
    value = as_float(query.get('mean_ms'))
    if value is not None:
        return value
    raise ValueError('query is missing mean timing')


def extract_features(
    query: dict[str, Any],
    feature_paths: dict[str, str],
) -> dict[str, float]:
    features: dict[str, float] = {}
    for name, dotted in feature_paths.items():
        value = as_float(nested_get(query, dotted))
        if value is not None:
            features[name] = value
    return features


def load_query_map(path: Path) -> dict[int, dict[str, Any]]:
    payload = read_json(path)
    queries = payload.get('queries')
    if not isinstance(queries, list):
        raise ValueError(f'missing queries array: {path}')
    result: dict[int, dict[str, Any]] = {}
    for offset, query in enumerate(queries):
        if not isinstance(query, dict):
            raise ValueError(f'query is not an object in {path}')
        result[query_index(query, offset)] = query
    return result


def load_rows(
    baseline_paths: dict[str, Path],
    candidate_paths: dict[str, Path],
) -> list[QueryRow]:
    if set(baseline_paths) != set(candidate_paths):
        raise ValueError('baseline and candidate cases must match exactly')
    rows: list[QueryRow] = []
    for dataset in sorted(baseline_paths):
        baseline_queries = load_query_map(baseline_paths[dataset])
        candidate_queries = load_query_map(candidate_paths[dataset])
        if set(baseline_queries) != set(candidate_queries):
            raise ValueError(f'query indexes do not match for {dataset}')
        for qid in sorted(baseline_queries):
            baseline_query = baseline_queries[qid]
            candidate_query = candidate_queries[qid]
            rows.append(
                QueryRow(
                    dataset=dataset,
                    query_index=qid,
                    baseline_ms=query_mean_ms(baseline_query),
                    candidate_ms=query_mean_ms(candidate_query),
                    prequery_features=extract_features(
                        baseline_query,
                        PREQUERY_FEATURES,
                    ),
                    diagnostic_features=extract_features(
                        baseline_query,
                        DIAGNOSTIC_FEATURES,
                    ),
                )
            )
    return rows


def mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def select_feature_group(row: QueryRow, feature_group: str) -> dict[str, float]:
    if feature_group == 'prequery':
        return row.prequery_features
    if feature_group == 'diagnostic':
        return row.diagnostic_features
    raise ValueError(f'unknown feature group: {feature_group}')


def policy_summary(
    rows: list[QueryRow],
    name: str,
    predicted_values: list[float],
    candidate_selected: list[bool],
) -> dict[str, Any]:
    baseline = [row.baseline_ms for row in rows]
    candidate = [row.candidate_ms for row in rows]
    selected_count = sum(1 for selected in candidate_selected if selected)
    win_count = sum(
        1
        for row, selected in zip(rows, candidate_selected, strict=True)
        if selected and row.candidate_ms < row.baseline_ms
    )
    regress_count = sum(
        1
        for row, selected in zip(rows, candidate_selected, strict=True)
        if selected and row.candidate_ms > row.baseline_ms
    )
    predicted_mean = mean(predicted_values)
    baseline_mean = mean(baseline)
    candidate_mean = mean(candidate)
    return {
        'name': name,
        'query_count': len(rows),
        'mean_ms': predicted_mean,
        'baseline_mean_ms': baseline_mean,
        'candidate_mean_ms': candidate_mean,
        'delta_vs_baseline_ms': predicted_mean - baseline_mean,
        'delta_vs_baseline_pct': percent_delta(predicted_mean, baseline_mean),
        'candidate_selected': selected_count,
        'candidate_selected_pct': (
            (selected_count / len(rows)) * 100.0
            if rows else 0.0
        ),
        'candidate_win_count': win_count,
        'candidate_regress_count': regress_count,
    }


def percent_delta(value: float, baseline: float) -> float:
    if baseline == 0.0:
        return 0.0
    return ((value - baseline) / baseline) * 100.0


def always_summary(rows: list[QueryRow], candidate_name: str) -> dict[str, Any]:
    return {
        'baseline': policy_summary(
            rows,
            'always_baseline',
            [row.baseline_ms for row in rows],
            [False for _ in rows],
        ),
        candidate_name: policy_summary(
            rows,
            f'always_{candidate_name}',
            [row.candidate_ms for row in rows],
            [True for _ in rows],
        ),
        'oracle': policy_summary(
            rows,
            'per_query_oracle',
            [min(row.baseline_ms, row.candidate_ms) for row in rows],
            [row.candidate_ms < row.baseline_ms for row in rows],
        ),
    }


def evaluate_rule(
    rows: list[QueryRow],
    rule: Rule,
    feature_group: str,
) -> dict[str, Any]:
    selected = [
        rule.selects_candidate(row, feature_group)
        for row in rows
    ]
    predicted = [
        row.candidate_ms if is_selected else row.baseline_ms
        for row, is_selected in zip(rows, selected, strict=True)
    ]
    result = policy_summary(rows, rule.describe(), predicted, selected)
    result['rule'] = rule.to_json()
    return result


def candidate_rules(rows: list[QueryRow], feature_group: str) -> list[Rule]:
    feature_values: dict[str, set[float]] = {}
    for row in rows:
        for feature, value in select_feature_group(row, feature_group).items():
            feature_values.setdefault(feature, set()).add(value)

    rules: list[Rule] = []
    for feature, values in sorted(feature_values.items()):
        for threshold in sorted(values):
            rules.append(Rule(feature, '<=', threshold))
            rules.append(Rule(feature, '>=', threshold))
    return rules


def best_rule(rows: list[QueryRow], feature_group: str) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for rule in candidate_rules(rows, feature_group):
        result = evaluate_rule(rows, rule, feature_group)
        if best is None:
            best = result
            continue
        key = (
            result['mean_ms'],
            result['candidate_regress_count'],
            result['candidate_selected'],
        )
        best_key = (
            best['mean_ms'],
            best['candidate_regress_count'],
            best['candidate_selected'],
        )
        if key < best_key:
            best = result
    if best is None:
        return {
            'name': 'no_rule',
            'query_count': len(rows),
            'mean_ms': mean([row.baseline_ms for row in rows]),
            'rule': None,
        }
    return best


def leave_one_dataset_out(
    rows: list[QueryRow],
    feature_group: str,
) -> list[dict[str, Any]]:
    datasets = sorted({row.dataset for row in rows})
    folds: list[dict[str, Any]] = []
    for dataset in datasets:
        train = [row for row in rows if row.dataset != dataset]
        test = [row for row in rows if row.dataset == dataset]
        train_best = best_rule(train, feature_group)
        rule_payload = train_best.get('rule')
        if not isinstance(rule_payload, dict):
            test_result = policy_summary(
                test,
                'no_rule',
                [row.baseline_ms for row in test],
                [False for _ in test],
            )
        else:
            rule = Rule(
                str(rule_payload['feature']),
                str(rule_payload['direction']),
                float(rule_payload['threshold']),
            )
            test_result = evaluate_rule(test, rule, feature_group)
        folds.append(
            {
                'held_out': dataset,
                'feature_group': feature_group,
                'train': train_best,
                'test': test_result,
            }
        )
    return folds


def feature_names(rows: list[QueryRow], feature_group: str) -> list[str]:
    names: set[str] = set()
    for row in rows:
        names.update(select_feature_group(row, feature_group))
    return sorted(names)


@dataclasses.dataclass(frozen=True)
class FeatureScaler:
    """Train-only feature centering, scaling, and missing-value fill."""

    names: list[str]
    fill: dict[str, float]
    center: dict[str, float]
    scale: dict[str, float]

    @classmethod
    def fit(
        cls,
        rows: list[QueryRow],
        feature_group: str,
        names: list[str],
    ) -> FeatureScaler:
        fill: dict[str, float] = {}
        center: dict[str, float] = {}
        scale: dict[str, float] = {}
        for name in names:
            values = [
                select_feature_group(row, feature_group)[name]
                for row in rows
                if name in select_feature_group(row, feature_group)
            ]
            if values:
                fill_value = float(statistics.median(values))
                mean_value = float(statistics.fmean(values))
                stdev_value = float(statistics.pstdev(values))
            else:
                fill_value = 0.0
                mean_value = 0.0
                stdev_value = 0.0
            fill[name] = fill_value
            center[name] = mean_value
            scale[name] = stdev_value if stdev_value > 0.0 else 1.0
        return cls(names=names, fill=fill, center=center, scale=scale)

    def vector(self, row: QueryRow, feature_group: str) -> list[float]:
        features = select_feature_group(row, feature_group)
        result = [1.0]
        for name in self.names:
            value = features.get(name, self.fill[name])
            result.append((value - self.center[name]) / self.scale[name])
        return result


def solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    size = len(rhs)
    augmented = [
        [float(matrix[row][col]) for col in range(size)] + [float(rhs[row])]
        for row in range(size)
    ]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1.0e-12:
            continue
        if pivot != col:
            augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        pivot_value = augmented[col][col]
        for idx in range(col, size + 1):
            augmented[col][idx] /= pivot_value
        for row in range(size):
            if row == col:
                continue
            factor = augmented[row][col]
            if factor == 0.0:
                continue
            for idx in range(col, size + 1):
                augmented[row][idx] -= factor * augmented[col][idx]
    return [augmented[row][size] for row in range(size)]


def train_ridge_delta_model(
    train: list[QueryRow],
    feature_group: str,
    names: list[str],
    ridge_lambda: float = 1.0,
) -> tuple[FeatureScaler, list[float]]:
    scaler = FeatureScaler.fit(train, feature_group, names)
    dim = len(names) + 1
    xtx = [[0.0 for _ in range(dim)] for _ in range(dim)]
    xty = [0.0 for _ in range(dim)]
    for row in train:
        x = scaler.vector(row, feature_group)
        y = row.candidate_ms - row.baseline_ms
        for i in range(dim):
            xty[i] += x[i] * y
            for j in range(dim):
                xtx[i][j] += x[i] * x[j]
    for idx in range(1, dim):
        xtx[idx][idx] += ridge_lambda
    return scaler, solve_linear_system(xtx, xty)


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def learned_policy_summary(
    rows: list[QueryRow],
    name: str,
    predicted_delta: list[float],
) -> dict[str, Any]:
    selected = [delta < 0.0 for delta in predicted_delta]
    predicted = [
        row.candidate_ms if is_selected else row.baseline_ms
        for row, is_selected in zip(rows, selected, strict=True)
    ]
    result = policy_summary(rows, name, predicted, selected)
    if predicted_delta:
        result['predicted_delta_mean_ms'] = mean(predicted_delta)
        result['predicted_delta_min_ms'] = min(predicted_delta)
        result['predicted_delta_max_ms'] = max(predicted_delta)
    return result


def leave_one_dataset_out_ridge(
    rows: list[QueryRow],
    feature_group: str,
) -> list[dict[str, Any]]:
    datasets = sorted({row.dataset for row in rows})
    names = feature_names(rows, feature_group)
    folds: list[dict[str, Any]] = []
    for dataset in datasets:
        train = [row for row in rows if row.dataset != dataset]
        test = [row for row in rows if row.dataset == dataset]
        scaler, weights = train_ridge_delta_model(train, feature_group, names)
        predicted_delta = [
            dot(scaler.vector(row, feature_group), weights)
            for row in test
        ]
        folds.append(
            {
                'held_out': dataset,
                'feature_group': feature_group,
                'feature_count': len(names),
                'test': learned_policy_summary(
                    test,
                    'ridge_delta_predictor',
                    predicted_delta,
                ),
            }
        )
    return folds


def squared_distance(left: list[float], right: list[float]) -> float:
    return sum((a - b) * (a - b) for a, b in zip(left, right, strict=True))


def leave_one_dataset_out_knn(
    rows: list[QueryRow],
    feature_group: str,
    k: int = 5,
) -> list[dict[str, Any]]:
    datasets = sorted({row.dataset for row in rows})
    names = feature_names(rows, feature_group)
    folds: list[dict[str, Any]] = []
    for dataset in datasets:
        train = [row for row in rows if row.dataset != dataset]
        test = [row for row in rows if row.dataset == dataset]
        scaler = FeatureScaler.fit(train, feature_group, names)
        train_vectors = [
            (
                scaler.vector(row, feature_group),
                row.candidate_ms - row.baseline_ms,
            )
            for row in train
        ]
        neighbor_count = min(k, len(train_vectors))
        predicted_delta: list[float] = []
        for row in test:
            vector = scaler.vector(row, feature_group)
            neighbors = sorted(
                train_vectors,
                key=lambda item: squared_distance(vector, item[0]),
            )[:neighbor_count]
            predicted_delta.append(mean([delta for _, delta in neighbors]))
        folds.append(
            {
                'held_out': dataset,
                'feature_group': feature_group,
                'feature_count': len(names),
                'neighbors': neighbor_count,
                'test': learned_policy_summary(
                    test,
                    f'knn_{neighbor_count}_delta_predictor',
                    predicted_delta,
                ),
            }
        )
    return folds


def dataset_summaries(rows: list[QueryRow], candidate_name: str) -> list[Any]:
    result = []
    for dataset in sorted({row.dataset for row in rows}):
        subset = [row for row in rows if row.dataset == dataset]
        summary = always_summary(subset, candidate_name)
        result.append(
            {
                'dataset': dataset,
                'query_count': len(subset),
                **summary,
            }
        )
    return result


def analyze(rows: list[QueryRow], candidate_name: str) -> dict[str, Any]:
    global_policies = always_summary(rows, candidate_name)
    feature_groups = {}
    for group in ('prequery', 'diagnostic'):
        feature_groups[group] = {
            'global_best_stump': best_rule(rows, group),
            'leave_one_dataset_out': leave_one_dataset_out(rows, group),
            'learned_leave_one_dataset_out': {
                'ridge_delta': leave_one_dataset_out_ridge(rows, group),
                'knn_delta': leave_one_dataset_out_knn(rows, group),
            },
        }
    return {
        'candidate_name': candidate_name,
        'query_count': len(rows),
        'datasets': dataset_summaries(rows, candidate_name),
        'global_policies': global_policies,
        'feature_groups': feature_groups,
        'recommendation': recommendation(global_policies, feature_groups),
    }


def recommendation(
    global_policies: dict[str, Any],
    feature_groups: dict[str, Any],
) -> dict[str, str]:
    prequery_folds = feature_groups['prequery']['leave_one_dataset_out']
    improves_all = all(
        fold['test']['delta_vs_baseline_ms'] < 0.0
        for fold in prequery_folds
    )
    regresses_none = all(
        fold['test']['candidate_regress_count'] == 0
        for fold in prequery_folds
    )
    if improves_all and regresses_none:
        return {
            'decision': 'continue_learned_classifier',
            'reason': (
                'Pre-query leave-one-dataset-out rules improved every held-out '
                'dataset without selecting regressing candidate queries.'
            ),
        }
    learned_groups = feature_groups['prequery']['learned_leave_one_dataset_out']
    learned_folds = (
        learned_groups['ridge_delta'] +
        learned_groups['knn_delta']
    )
    learned_improves_all = all(
        fold['test']['delta_vs_baseline_ms'] < 0.0
        for fold in learned_folds
    )
    learned_regresses_none = all(
        fold['test']['candidate_regress_count'] == 0
        for fold in learned_folds
    )
    if learned_improves_all and learned_regresses_none:
        return {
            'decision': 'prototype_learned_classifier',
            'reason': (
                'Pre-query learned models improved every held-out dataset '
                'without selecting regressing candidate queries.'
            ),
        }
    oracle_delta = global_policies['oracle']['delta_vs_baseline_pct']
    if oracle_delta < -5.0:
        return {
            'decision': 'collect_broader_telemetry_before_hot_path_change',
            'reason': (
                'The per-query oracle has visible headroom, but the current '
                'pre-query rules do not generalize safely across datasets.'
            ),
        }
    return {
        'decision': 'pivot_to_candidate_materialization',
        'reason': (
            'Current paired telemetry does not show enough robust selector '
            'headroom to justify adding another scheduler branch.'
        ),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def fmt_ms(value: Any) -> str:
    if not isinstance(value, int | float):
        return 'n/a'
    return f'{float(value):.3f}'


def fmt_pct(value: Any) -> str:
    if not isinstance(value, int | float):
        return 'n/a'
    return f'{float(value):+.1f}%'


def render_policy_row(label: str, payload: dict[str, Any]) -> str:
    return (
        f'| {label} | {fmt_ms(payload.get("mean_ms"))} | '
        f'{fmt_pct(payload.get("delta_vs_baseline_pct"))} | '
        f'{payload.get("candidate_selected", 0)} | '
        f'{payload.get("candidate_win_count", 0)} | '
        f'{payload.get("candidate_regress_count", 0)} |'
    )


def render_report(payload: dict[str, Any]) -> str:
    candidate_name = payload['candidate_name']
    lines = [
        '# BM25v Scheduler Choice Analysis',
        '',
        'This report compares the current scheduler with a candidate scheduler '
        'using paired per-query benchmark output. The classifier experiments '
        'are offline only; they do not change the PostgreSQL hot path.',
        '',
        f'Candidate: `{candidate_name}`',
        f'Queries: `{payload["query_count"]}`',
        '',
        '## Global Policies',
        '',
        '| Policy | Mean ms | Delta vs baseline | Candidate selected | '
        'Candidate wins | Candidate regressions |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    policies = payload['global_policies']
    lines.append(render_policy_row('always baseline', policies['baseline']))
    lines.append(render_policy_row(f'always {candidate_name}', policies[
        candidate_name
    ]))
    lines.append(render_policy_row('per-query oracle', policies['oracle']))
    lines.extend(['', '## Dataset Breakdown', ''])
    lines.extend([
        '| Dataset | Baseline ms | Candidate ms | Candidate delta | '
        'Candidate faster queries |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset in payload['datasets']:
        cand = dataset[candidate_name]
        lines.append(
            f'| {dataset["dataset"]} | '
            f'{fmt_ms(cand.get("baseline_mean_ms"))} | '
            f'{fmt_ms(cand.get("candidate_mean_ms"))} | '
            f'{fmt_pct(cand.get("delta_vs_baseline_pct"))} | '
            f'{cand.get("candidate_win_count", 0)}/'
            f'{dataset["query_count"]} |'
        )
    lines.extend(['', '## Leave-One-Dataset-Out Rules', ''])
    lines.append(
        'The `prequery` feature group uses query metadata available before '
        'scheduler selection. The `diagnostic` group uses baseline-run '
        'telemetry and is useful for analysis, but it is not a clean '
        'production selector without an earlier lightweight probe.'
    )
    for group_name, group in payload['feature_groups'].items():
        lines.extend(['', f'### {group_name}', ''])
        lines.extend([
            '| Held out | Train rule | Test mean ms | Test delta | '
            'Selected | Wins | Regressions |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for fold in group['leave_one_dataset_out']:
            test = fold['test']
            rule = fold['train'].get('rule')
            rule_text = 'none'
            if isinstance(rule, dict):
                rule_text = (
                    f'`{rule["feature"]} {rule["direction"]} '
                    f'{float(rule["threshold"]):g}`'
                )
            lines.append(
                f'| {fold["held_out"]} | {rule_text} | '
                f'{fmt_ms(test.get("mean_ms"))} | '
                f'{fmt_pct(test.get("delta_vs_baseline_pct"))} | '
                f'{test.get("candidate_selected", 0)} | '
                f'{test.get("candidate_win_count", 0)} | '
                f'{test.get("candidate_regress_count", 0)} |'
            )
        lines.extend(['', f'### {group_name} learned selectors', ''])
        lines.extend([
            '| Model | Held out | Test mean ms | Test delta | Selected | '
            'Wins | Regressions |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        learned = group['learned_leave_one_dataset_out']
        for model_name, folds in learned.items():
            for fold in folds:
                test = fold['test']
                lines.append(
                    f'| {model_name} | {fold["held_out"]} | '
                    f'{fmt_ms(test.get("mean_ms"))} | '
                    f'{fmt_pct(test.get("delta_vs_baseline_pct"))} | '
                    f'{test.get("candidate_selected", 0)} | '
                    f'{test.get("candidate_win_count", 0)} | '
                    f'{test.get("candidate_regress_count", 0)} |'
                )
    rec = payload['recommendation']
    lines.extend([
        '',
        '## Recommendation',
        '',
        f'Decision: `{rec["decision"]}`',
        '',
        rec['reason'],
        '',
    ])
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    baseline_paths = parse_case_paths(
        args.baseline_case_output,
        '--baseline-case-output',
    )
    candidate_paths = parse_case_paths(
        args.candidate_case_output,
        '--candidate-case-output',
    )
    if not baseline_paths:
        raise ValueError('at least one baseline case is required')
    rows = load_rows(baseline_paths, candidate_paths)
    payload = analyze(rows, args.candidate_name)
    payload['inputs'] = {
        'baseline': {
            case: str(path)
            for case, path in sorted(baseline_paths.items())
        },
        'candidate': {
            case: str(path)
            for case, path in sorted(candidate_paths.items())
        },
    }
    write_json(args.output, payload)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(payload), encoding='utf-8')


if __name__ == '__main__':
    main()
