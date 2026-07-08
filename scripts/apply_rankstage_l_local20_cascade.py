#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from rankstage_l_common import (
    METRIC_KEYS,
    cohort_for_first_positive,
    dataset_from_id,
    first_positive_rank,
    paired_bootstrap,
    per_query_metrics,
    read_jsonl,
    split_for_query,
    summarize_metric_rows,
    write_csv,
    write_json,
)


DEFAULT_MANIFEST = Path(
    '/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/'
    'rankstage_l_eval_manifest.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Apply a RankStage-L rerank cascade to B800 candidate rows.'
    )
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--candidate-scores', type=Path, action='append', required=True)
    parser.add_argument('--fallback-candidate-scores', type=Path, action='append', default=[])
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--split', choices=('all', 'train', 'validation', 'test'), default='all')
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--rerank-depth', type=int, default=20)
    parser.add_argument('--expected-score-depth', type=int, default=20)
    parser.add_argument('--fallback-rerank-depth', type=int, default=20)
    parser.add_argument('--fallback-expected-score-depth', type=int, default=20)
    parser.add_argument(
        '--gate',
        help='Optional runtime-visible gate, for example dense_mean_top20>=0.202536.',
    )
    parser.add_argument(
        '--gate-missing-action',
        choices=('b800', 'fallback_score', 'skip', 'fail'),
        default='b800',
        help='Action when a gated feature is unavailable. Serving default is b800.',
    )
    parser.add_argument(
        '--gate-fail-action',
        choices=('b800', 'fallback_score'),
        default='b800',
        help='Action when a gate is evaluated and does not pass.',
    )
    parser.add_argument(
        '--missing-score-action',
        choices=('b800', 'skip', 'fail'),
        default='b800',
        help='Serving default is b800: missing score rows keep original B800 order.',
    )
    parser.add_argument(
        '--policy-violation-action',
        choices=('b800', 'skip', 'fail'),
        default='fail',
        help='Policy violations should fail package builds; b800 is available for emergency fallback.',
    )
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    parser.add_argument('--write-rank-rows', action='store_true')
    return parser.parse_args()


def should_include(row: dict[str, Any], split: str) -> bool:
    if split == 'all':
        return True
    return split_for_query(str(row.get('query_id') or '')) == split


def load_score_rows(paths: Sequence[Path]) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_keys: list[dict[str, str]] = []
    malformed_rows = 0
    source_counts: Counter[str] = Counter()
    for path in paths:
        source_counts[str(path)] = 0
        for row in read_jsonl(path):
            surface = str(row.get('surface') or '')
            query_id = str(row.get('query_id') or '')
            if not surface or not query_id:
                malformed_rows += 1
                continue
            key = (surface, query_id)
            if key in rows:
                duplicate_keys.append({'surface': surface, 'query_id': query_id, 'path': str(path)})
                continue
            rows[key] = row
            source_counts[str(path)] += 1
    return rows, {
        'score_files': [str(path) for path in paths],
        'score_rows': len(rows),
        'source_counts': dict(source_counts),
        'duplicate_score_rows': len(duplicate_keys),
        'duplicate_samples': duplicate_keys[:20],
        'malformed_score_rows': malformed_rows,
    }


def indexed_order(
    scores: Sequence[float],
    *,
    rerank_depth: int,
    total_docs: int,
) -> list[int]:
    depth = min(rerank_depth, total_docs, len(scores))
    head = list(range(depth))
    head.sort(key=lambda index: (-float(scores[index]), index))
    return head + list(range(depth, total_docs))


def rerank_action_name(rerank_depth: int) -> str:
    return 'local20' if rerank_depth == 20 else f'depth{rerank_depth}'


def policy_name(rerank_depth: int, *, gated: bool) -> str:
    if rerank_depth == 20:
        return 'gated_local20_top20_only' if gated else 'local20_top20_only'
    return f"{'gated_' if gated else ''}depth{rerank_depth}_cascade"


def strip_outer_parens(text: str) -> str:
    text = text.strip()
    while text.startswith('(') and text.endswith(')'):
        level = 0
        balanced = True
        for index, char in enumerate(text):
            if char == '(':
                level += 1
            elif char == ')':
                level -= 1
                if level == 0 and index != len(text) - 1:
                    balanced = False
                    break
            if level < 0:
                balanced = False
                break
        if not balanced or level != 0:
            break
        text = text[1:-1].strip()
    return text


def split_boolean_expression(text: str, operator: str) -> list[str] | None:
    pattern = re.compile(rf'\s+{operator}\s+', re.IGNORECASE)
    parts: list[str] = []
    level = 0
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == '(':
            level += 1
            index += 1
            continue
        if char == ')':
            level -= 1
            index += 1
            continue
        if level == 0:
            match = pattern.match(text, index)
            if match is not None:
                parts.append(text[start:index].strip())
                start = match.end()
                index = match.end()
                continue
        index += 1
    if not parts:
        return None
    parts.append(text[start:].strip())
    return parts


def parse_gate(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    text = strip_outer_parens(text)
    for operator in ('OR', 'AND'):
        parts = split_boolean_expression(text, operator)
        if parts is not None:
            children = [parse_gate(part) for part in parts]
            if any(child is None for child in children):
                raise ValueError(f'invalid gate expression: {text}')
            return {
                'expression': text,
                'type': operator.lower(),
                'children': children,
            }
    for op in ('>=', '<='):
        if op in text:
            feature, threshold = text.split(op, 1)
            feature = feature.strip()
            if not feature:
                raise ValueError(f'missing gate feature: {text}')
            return {
                'expression': text,
                'type': 'condition',
                'feature': feature,
                'op': op,
                'threshold': float(threshold.strip()),
            }
    raise ValueError(f'gate must contain >= or <=: {text}')


def numeric_head(values: Any, depth: int) -> list[float]:
    if not isinstance(values, list):
        return []
    output: list[float] = []
    for value in values[:depth]:
        try:
            output.append(float(value))
        except (TypeError, ValueError):
            output.append(0.0)
    return output


def safe_mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def score_order(scores: Sequence[float], depth: int) -> list[int]:
    indexes = list(range(min(depth, len(scores))))
    indexes.sort(key=lambda index: (-scores[index], index))
    return indexes


def score_runtime_feature_value(
    score_row: dict[str, Any] | None,
    feature: str,
    *,
    depth: int,
) -> float | None:
    if score_row is None:
        return None
    scores = numeric_head(score_row.get('scores'), depth)
    if not scores:
        return None
    order = score_order(scores, depth)
    top20_original_ranks = [index + 1 for index in order[:20]]
    promoted = [rank for rank in top20_original_ranks if rank > 20]
    promoted_21_50 = [rank for rank in promoted if rank <= 50]
    promoted_51_100 = [rank for rank in promoted if rank > 50]
    rank_by_original = {index: rank + 1 for rank, index in enumerate(order)}
    sorted_scores = [scores[index] for index in order]

    if feature == 'score_top1_original_rank':
        return float(top20_original_ranks[0]) if top20_original_ranks else None
    if feature == 'score_top3_min_original_rank':
        return float(min(top20_original_ranks[:3])) if top20_original_ranks else None
    if feature == 'score_top5_original_rank_mean':
        return safe_mean([float(value) for value in top20_original_ranks[:5]])
    if feature == 'promoted_to_top20_count':
        return float(len(promoted))
    if feature == 'promoted_21_50_count':
        return float(len(promoted_21_50))
    if feature == 'promoted_51_100_count':
        return float(len(promoted_51_100))
    if feature == 'promoted_to_top10_count':
        return float(sum(1 for rank in top20_original_ranks[:10] if rank > 20))
    if feature == 'max_promoted_original_rank':
        return float(max(promoted) if promoted else 0)
    if feature == 'original_top20_retained_count':
        return float(20 - len(promoted))
    if feature == 'b800_rank1_rerank_rank':
        return float(rank_by_original.get(0, depth + 1))
    if feature == 'b800_rank20_rerank_rank':
        return float(rank_by_original.get(19, depth + 1))
    if feature == 'score_margin_1_2':
        return sorted_scores[0] - sorted_scores[1] if len(sorted_scores) >= 2 else 0.0
    if feature == 'score_margin_1_20':
        return sorted_scores[0] - sorted_scores[19] if len(sorted_scores) >= 20 else 0.0
    if feature == 'score_margin_20_21':
        return sorted_scores[19] - sorted_scores[20] if len(sorted_scores) >= 21 else 0.0
    if feature == 'score_mean_top20':
        return safe_mean(sorted_scores[:20])
    if feature == 'score_mean_21_100':
        return safe_mean(sorted_scores[20:100])
    if feature == 'score_std_top100':
        mean = safe_mean(scores)
        return safe_mean([(value - mean) ** 2 for value in scores]) ** 0.5
    if feature == 'score_range_top100':
        return max(scores) - min(scores)
    return None


def runtime_feature_value(
    row: dict[str, Any],
    feature: str,
    *,
    depth: int,
    score_row: dict[str, Any] | None = None,
) -> float | None:
    value = row.get(feature)
    if isinstance(value, (int, float)):
        return float(value)

    score_value = score_runtime_feature_value(score_row, feature, depth=depth)
    if score_value is not None:
        return score_value

    if feature.startswith('dense_'):
        values = numeric_head(row.get('dense_scores'), depth)
    elif feature.startswith('bm25_'):
        values = numeric_head(row.get('bm25_scores'), depth)
    else:
        values = []

    if not values:
        return None

    sorted_values = sorted(values, reverse=True)
    if feature.endswith('_mean_top20'):
        return safe_mean(values[:20])
    if feature.endswith('_max_top20'):
        return max(values[:20])
    if feature.endswith('_zero_frac_top20'):
        top20 = values[:20]
        return sum(1 for item in top20 if item == 0.0) / len(top20)
    if feature.endswith('_mean_top100'):
        return safe_mean(values[:100])
    if feature.endswith('_max_top100'):
        return max(values[:100])
    if feature.endswith('_zero_frac_top100'):
        top100 = values[:100]
        return sum(1 for item in top100 if item == 0.0) / len(top100)
    if feature.endswith('_margin_1_2'):
        return sorted_values[0] - sorted_values[1] if len(sorted_values) >= 2 else 0.0
    return None


def evaluate_runtime_gate(
    row: dict[str, Any],
    gate: dict[str, Any] | None,
    *,
    depth: int,
    score_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if gate is None:
        return {'enabled': False, 'passed': True}
    gate_type = str(gate.get('type') or 'condition')
    if gate_type in {'and', 'or'}:
        children = [
            evaluate_runtime_gate(row, child, depth=depth, score_row=score_row)
            for child in gate.get('children', [])
        ]
        child_passes = [child.get('passed') for child in children]
        if gate_type == 'and':
            passed = False if False in child_passes else None if None in child_passes else True
        else:
            passed = True if True in child_passes else None if None in child_passes else False
        return {
            'enabled': True,
            'expression': gate.get('expression'),
            'type': gate_type,
            'passed': passed,
            'children': children,
        }

    value = runtime_feature_value(
        row,
        str(gate['feature']),
        depth=depth,
        score_row=score_row,
    )
    if value is None:
        return {
            **gate,
            'enabled': True,
            'value': None,
            'passed': None,
        }
    threshold = float(gate['threshold'])
    passed = value >= threshold if gate['op'] == '>=' else value <= threshold
    return {
        **gate,
        'enabled': True,
        'value': value,
        'passed': passed,
    }


def reorder_aligned_lists(row: dict[str, Any], order: Sequence[int], *, doc_count: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, list) and len(value) == doc_count:
            output[key] = [value[index] for index in order]
        else:
            output[key] = value
    return output


def score_policy_violations(
    *,
    manifest_doc_ids: Sequence[str],
    score_row: dict[str, Any],
    expected_depth: int,
) -> list[str]:
    scored_doc_ids = [str(value) for value in score_row.get('candidate_doc_ids') or []]
    scores = score_row.get('scores') or []
    expected_doc_ids = list(manifest_doc_ids[:expected_depth])
    violations: list[str] = []
    if scored_doc_ids != expected_doc_ids:
        violations.append('top20_doc_order_or_membership_mismatch')
    if len(scores) != len(scored_doc_ids):
        violations.append('score_length_mismatch')
    if len(scored_doc_ids) != min(expected_depth, len(manifest_doc_ids)):
        violations.append('score_depth_mismatch')
    rerank_depth = int(score_row.get('rerank_depth') or len(scored_doc_ids))
    if rerank_depth > expected_depth:
        violations.append('score_row_rerank_depth_above_expected')
    calibration = score_row.get('calibration') or {}
    calibration_depth = int(calibration.get('depth') or len(scored_doc_ids))
    if calibration_depth > expected_depth:
        violations.append('calibration_depth_above_expected')
    return violations


def action_order(
    *,
    row: dict[str, Any],
    score_row: dict[str, Any] | None,
    rerank_depth: int,
) -> tuple[list[int], list[float], str]:
    doc_count = len(row.get('candidate_doc_ids') or [])
    if score_row is None:
        return list(range(doc_count)), [], 'b800_missing_score'
    scores = [float(value) for value in score_row.get('scores') or []]
    order = indexed_order(scores, rerank_depth=rerank_depth, total_docs=doc_count)
    return order, scores, rerank_action_name(rerank_depth)


def metric_row(
    *,
    surface: str,
    source_row: dict[str, Any],
    labels: Sequence[float],
    label: str,
    baseline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query_id = str(source_row.get('query_id') or '')
    metrics = per_query_metrics(labels)
    first_rank = metrics.get('first_positive_rank')
    baseline_rank = (
        baseline_metrics.get('first_positive_rank')
        if baseline_metrics is not None
        else first_positive_rank([float(value) for value in source_row.get('labels') or []])
    )
    output: dict[str, Any] = {
        'surface': surface,
        'query_id': query_id,
        'label': label,
        'split': split_for_query(query_id),
        'dataset': dataset_from_id(query_id),
        'source_family': str(source_row.get('source_family') or ''),
        'candidate_depth': len(source_row.get('candidate_doc_ids') or []),
        'first_positive_rank': first_rank,
        'baseline_first_positive_rank': baseline_rank,
        'baseline_cohort': cohort_for_first_positive(
            int(baseline_rank) if baseline_rank is not None else None
        ),
    }
    output.update(metrics)
    if baseline_metrics is not None:
        for key in METRIC_KEYS:
            output[f'delta_{key}'] = float(metrics[key]) - float(baseline_metrics[key])
        output['delta_first_positive_rank'] = (
            None
            if first_rank is None or baseline_rank is None
            else int(baseline_rank) - int(first_rank)
        )
        output['win_loss_ndcg@20'] = (
            'win'
            if output['delta_ndcg@20'] > 1.0e-12
            else 'loss'
            if output['delta_ndcg@20'] < -1.0e-12
            else 'tie'
        )
    return output


def noharm_summary(
    baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    by_cohort: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for base, candidate in zip(baseline_rows, candidate_rows):
        by_cohort[str(base.get('baseline_cohort') or 'unknown')].append((base, candidate))
    output: dict[str, Any] = {}
    for cohort, pairs in sorted(by_cohort.items()):
        row: dict[str, Any] = {'queries': len(pairs)}
        for key in ('ndcg@20', 'hit@20', 'hit@50', 'hit@100'):
            row[f'delta_{key}'] = sum(
                float(candidate[key]) - float(base[key]) for base, candidate in pairs
            ) / len(pairs)
        for key in ('hit@20', 'hit@50', 'hit@100'):
            row[f'lost_{key}'] = sum(
                1 for base, candidate in pairs if float(base[key]) > float(candidate[key])
            )
        output[cohort] = row
    return output


def paired_group_deltas(
    baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
    group_key: str,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for base, candidate in zip(baseline_rows, candidate_rows):
        group = str(candidate.get(group_key) or base.get(group_key) or 'unknown')
        groups[group].append((base, candidate))
    output: dict[str, dict[str, Any]] = {}
    for group, pairs in sorted(groups.items()):
        base_metrics = summarize_metric_rows([base for base, _candidate in pairs])
        candidate_metrics = summarize_metric_rows([candidate for _base, candidate in pairs])
        output[group] = {
            'queries': len(pairs),
            'baseline': base_metrics,
            'candidate': candidate_metrics,
            'deltas': {
                key: candidate_metrics[key] - base_metrics[key]
                for key in METRIC_KEYS
            },
        }
    return output


def write_rank_rows(
    path: Path,
    rows: Iterable[dict[str, Any]],
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ('surface', 'query_id', 'rank', 'doc_id', 'score', 'action')
    count = 0
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def cascade(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    score_rows, score_summary = load_score_rows(args.candidate_scores)
    fallback_score_rows, fallback_score_summary = (
        load_score_rows(args.fallback_candidate_scores)
        if args.fallback_candidate_scores
        else ({}, {
            'score_files': [],
            'score_rows': 0,
            'source_counts': {},
            'duplicate_score_rows': 0,
            'duplicate_samples': [],
            'malformed_score_rows': 0,
        })
    )
    gate = parse_gate(args.gate)

    output_rows: list[dict[str, Any]] = []
    rank_rows: list[dict[str, Any]] = []
    baseline_metric_rows: list[dict[str, Any]] = []
    candidate_metric_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    by_surface: dict[str, Counter[str]] = defaultdict(Counter)
    policy_violations: Counter[str] = Counter()
    policy_violation_samples: list[dict[str, Any]] = []
    missing_score_samples: list[dict[str, Any]] = []

    for surface, surface_info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        for source_row in read_jsonl(Path(surface_info['candidate_rows'])):
            if not should_include(source_row, args.split):
                continue
            query_id = str(source_row.get('query_id') or '')
            doc_ids = [str(value) for value in source_row.get('candidate_doc_ids') or []]
            labels = [float(value) for value in source_row.get('labels') or []]
            key = (surface, query_id)
            counts['selected_rows'] += 1
            by_surface[surface]['selected_rows'] += 1

            goto_emit = False
            score_row: dict[str, Any] | None = None
            score_row_assigned = False
            active_rerank_depth = args.rerank_depth
            active_expected_score_depth = args.expected_score_depth
            primary_score_row = score_rows.get(key)
            gate_result = evaluate_runtime_gate(
                source_row,
                gate,
                depth=args.rerank_depth,
                score_row=primary_score_row,
            )
            if gate is not None:
                counts['gate_evaluated_rows'] += 1
                by_surface[surface]['gate_evaluated_rows'] += 1
                if gate_result.get('passed') is True:
                    counts['gate_pass_rows'] += 1
                    by_surface[surface]['gate_pass_rows'] += 1
                elif gate_result.get('passed') is False:
                    counts['gate_fail_rows'] += 1
                    by_surface[surface]['gate_fail_rows'] += 1
                    if args.gate_fail_action == 'fallback_score':
                        score_row = fallback_score_rows.get(key)
                        score_row_assigned = True
                        active_rerank_depth = args.fallback_rerank_depth
                        active_expected_score_depth = args.fallback_expected_score_depth
                        if score_row is None:
                            counts['missing_fallback_score_rows'] += 1
                            by_surface[surface]['missing_fallback_score_rows'] += 1
                            if len(missing_score_samples) < 20:
                                missing_score_samples.append({'surface': surface, 'query_id': query_id, 'score_source': 'fallback'})
                            if args.missing_score_action == 'fail':
                                continue
                            if args.missing_score_action == 'skip':
                                counts['skipped_rows'] += 1
                                by_surface[surface]['skipped_rows'] += 1
                                continue
                            order = list(range(len(doc_ids)))
                            local_scores: list[float] = []
                            action = 'b800_missing_score'
                            goto_emit = True
                    else:
                        order = list(range(len(doc_ids)))
                        local_scores = []
                        action = 'b800_gate_fallback'
                        score_row = None
                        goto_emit = True
                else:
                    counts['gate_missing_rows'] += 1
                    by_surface[surface]['gate_missing_rows'] += 1
                    if args.gate_missing_action == 'fail':
                        continue
                    if args.gate_missing_action == 'skip':
                        counts['skipped_rows'] += 1
                        by_surface[surface]['skipped_rows'] += 1
                        continue
                    if args.gate_missing_action == 'fallback_score':
                        score_row = fallback_score_rows.get(key)
                        score_row_assigned = True
                        active_rerank_depth = args.fallback_rerank_depth
                        active_expected_score_depth = args.fallback_expected_score_depth
                        if score_row is None:
                            counts['missing_fallback_score_rows'] += 1
                            by_surface[surface]['missing_fallback_score_rows'] += 1
                            if len(missing_score_samples) < 20:
                                missing_score_samples.append({'surface': surface, 'query_id': query_id, 'score_source': 'fallback'})
                            if args.missing_score_action == 'fail':
                                continue
                            if args.missing_score_action == 'skip':
                                counts['skipped_rows'] += 1
                                by_surface[surface]['skipped_rows'] += 1
                                continue
                            order = list(range(len(doc_ids)))
                            local_scores = []
                            action = 'b800_missing_score'
                            goto_emit = True
                    else:
                        order = list(range(len(doc_ids)))
                        local_scores = []
                        action = 'b800_gate_missing'
                        score_row = None
                        goto_emit = True
            if not goto_emit and not score_row_assigned:
                score_row = primary_score_row
            if not goto_emit and score_row is None:
                counts['missing_score_rows'] += 1
                by_surface[surface]['missing_score_rows'] += 1
                if len(missing_score_samples) < 20:
                    missing_score_samples.append({'surface': surface, 'query_id': query_id, 'score_source': 'primary'})
                if args.missing_score_action == 'fail':
                    continue
                if args.missing_score_action == 'skip':
                    counts['skipped_rows'] += 1
                    by_surface[surface]['skipped_rows'] += 1
                    continue

            if not goto_emit:
                violations = (
                    []
                    if score_row is None
                    else score_policy_violations(
                        manifest_doc_ids=doc_ids,
                        score_row=score_row,
                        expected_depth=active_expected_score_depth,
                    )
                )
                if violations:
                    counts['policy_violation_rows'] += 1
                    by_surface[surface]['policy_violation_rows'] += 1
                    for violation in violations:
                        policy_violations[violation] += 1
                    if len(policy_violation_samples) < 20:
                        policy_violation_samples.append({
                            'surface': surface,
                            'query_id': query_id,
                            'violations': violations,
                        })
                    if args.policy_violation_action == 'fail':
                        continue
                    if args.policy_violation_action == 'skip':
                        counts['skipped_rows'] += 1
                        by_surface[surface]['skipped_rows'] += 1
                        continue
                    score_row = None

                order, local_scores, action = action_order(
                    row=source_row,
                    score_row=score_row,
                    rerank_depth=active_rerank_depth,
                )
            output = reorder_aligned_lists(source_row, order, doc_count=len(doc_ids))
            output['surface'] = surface
            output['rankstage_l_cascade'] = {
                'label': args.label,
                'policy': policy_name(args.rerank_depth, gated=gate is not None),
                'surface': surface,
                'action': action,
                'source_score_model_id': score_row.get('model_id') if score_row is not None else None,
                'rerank_depth': active_rerank_depth if score_row is not None else 0,
                'expected_score_depth': active_expected_score_depth if score_row is not None else 0,
                'primary_rerank_depth': args.rerank_depth,
                'fallback_rerank_depth': args.fallback_rerank_depth,
                'gate': gate_result,
                'gate_fail_action': args.gate_fail_action,
                'gate_missing_action': args.gate_missing_action,
                'missing_score_action': args.missing_score_action,
                'policy_violation_action': args.policy_violation_action,
                'top20_membership_preserved': args.rerank_depth <= 20,
                'rerank_scope_membership_preserved': True,
            }
            output['rankstage_l_original_ranks'] = [index + 1 for index in order]
            output_rows.append(output)

            counts['emitted_rows'] += 1
            by_surface[surface]['emitted_rows'] += 1
            counts[f'action_{action}'] += 1
            by_surface[surface][f'action_{action}'] += 1

            baseline = metric_row(
                surface=surface,
                source_row=source_row,
                labels=labels,
                label='b800_rrf',
            )
            candidate_labels = [labels[index] for index in order]
            candidate = metric_row(
                surface=surface,
                source_row=source_row,
                labels=candidate_labels,
                label=args.label,
                baseline_metrics=baseline,
            )
            baseline_metric_rows.append(baseline)
            candidate_metric_rows.append(candidate)

            if args.write_rank_rows:
                score_by_doc = (
                    dict(zip([str(value) for value in score_row.get('candidate_doc_ids') or []], local_scores))
                    if score_row is not None
                    else {}
                )
                for rank, doc_id in enumerate(output.get('candidate_doc_ids') or [], start=1):
                    rank_rows.append({
                        'surface': surface,
                        'query_id': query_id,
                        'rank': rank,
                        'doc_id': doc_id,
                        'score': score_by_doc.get(str(doc_id), -float(rank)),
                        'action': action,
                    })

    if args.missing_score_action == 'fail' and counts['missing_score_rows']:
        raise RuntimeError(f"missing score rows: {counts['missing_score_rows']}")
    if args.policy_violation_action == 'fail' and counts['policy_violation_rows']:
        raise RuntimeError(f"policy violation rows: {counts['policy_violation_rows']}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    candidate_rows_path = args.output_root / f'{args.label}_candidate_rows.jsonl'
    with candidate_rows_path.open('w', encoding='utf-8') as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')

    rank_rows_path = None
    rank_row_count = 0
    if args.write_rank_rows:
        rank_rows_path = args.output_root / f'{args.label}_rank_rows.tsv'
        rank_row_count = write_rank_rows(rank_rows_path, rank_rows)

    metrics = summarize_metric_rows(candidate_metric_rows)
    baseline_metrics = summarize_metric_rows(baseline_metric_rows)
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'manifest': str(args.manifest),
        'manifest_id': manifest.get('manifest_id'),
        'label': args.label,
        'split': args.split,
        'surfaces': sorted(selected_surfaces),
        'policy': {
            'name': policy_name(args.rerank_depth, gated=gate is not None),
            'rerank_depth': args.rerank_depth,
            'expected_score_depth': args.expected_score_depth,
            'fallback_rerank_depth': args.fallback_rerank_depth,
            'fallback_expected_score_depth': args.fallback_expected_score_depth,
            'gate': gate,
            'gate_fail_action': args.gate_fail_action,
            'gate_missing_action': args.gate_missing_action,
            'missing_score_action': args.missing_score_action,
            'policy_violation_action': args.policy_violation_action,
        },
        'score_inputs': score_summary,
        'fallback_score_inputs': fallback_score_summary,
        'counts': {
            **dict(counts),
            'policy_violations': dict(sorted(policy_violations.items())),
        },
        'by_surface': {
            surface: dict(counter)
            for surface, counter in sorted(by_surface.items())
        },
        'missing_score_samples': missing_score_samples,
        'policy_violation_samples': policy_violation_samples,
        'query_count': len(candidate_metric_rows),
        'baseline_query_count': len(baseline_metric_rows),
        'metrics': metrics,
        'baseline_metrics_on_emitted_queries': baseline_metrics,
        'deltas': {
            key: metrics[key] - baseline_metrics[key]
            for key in METRIC_KEYS
        },
        'bootstrap': paired_bootstrap(
            baseline_metric_rows,
            candidate_metric_rows,
            metrics=METRIC_KEYS,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        ),
        'win_loss_ndcg@20': dict(
            sorted(Counter(str(row.get('win_loss_ndcg@20')) for row in candidate_metric_rows).items())
        ),
        'noharm': noharm_summary(baseline_metric_rows, candidate_metric_rows),
        'paired_by_surface': paired_group_deltas(baseline_metric_rows, candidate_metric_rows, 'surface'),
        'paired_by_dataset': paired_group_deltas(baseline_metric_rows, candidate_metric_rows, 'dataset'),
        'paired_by_cohort': paired_group_deltas(
            baseline_metric_rows,
            candidate_metric_rows,
            'baseline_cohort',
        ),
        'outputs': {
            'candidate_rows': str(candidate_rows_path),
            'rank_rows': str(rank_rows_path) if rank_rows_path is not None else None,
            'rank_row_count': rank_row_count,
            'candidate_per_query': str(args.output_root / f'{args.label}_per_query.csv'),
            'baseline_per_query': str(args.output_root / f'{args.label}_baseline_per_query.csv'),
            'summary': str(args.output_root / f'{args.label}_summary.json'),
            'report': str(args.output_root / f'{args.label}_report.md'),
        },
    }
    write_csv(args.output_root / f'{args.label}_per_query.csv', candidate_metric_rows)
    write_csv(args.output_root / f'{args.label}_baseline_per_query.csv', baseline_metric_rows)
    return summary


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L Local20 Cascade: {summary['label']}",
        '',
        f"- Generated at: `{summary['generated_at']}`",
        f"- Split: `{summary['split']}`",
        f"- Query count: `{summary['query_count']}`",
        f"- Candidate rows: `{summary['outputs']['candidate_rows']}`",
        '',
        '## Deltas vs B800',
        '',
        '| metric | delta | bootstrap 95% CI |',
        '|---|---:|---|',
    ]
    for key in METRIC_KEYS:
        boot = summary.get('bootstrap', {}).get(key, {})
        lines.append(
            f"| {key} | {fmt(summary['deltas'].get(key, 0.0))} | "
            f"[{fmt(boot.get('ci95_low', 0.0))}, {fmt(boot.get('ci95_high', 0.0))}] |"
        )
    lines.extend([
        '',
        '## Policy Counts',
        '',
        '```json',
        json.dumps(summary['counts'], indent=2, sort_keys=True),
        '```',
        '',
        '## No-Harm',
        '',
        '| cohort | queries | delta hit@20 | delta hit@50 | delta hit@100 | lost hit@20 | lost hit@50 | lost hit@100 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for cohort, row in summary.get('noharm', {}).items():
        lines.append(
            f"| {cohort} | {row['queries']} | {fmt(row['delta_hit@20'])} | "
            f"{fmt(row['delta_hit@50'])} | {fmt(row['delta_hit@100'])} | "
            f"{row['lost_hit@20']} | {row['lost_hit@50']} | {row['lost_hit@100']} |"
        )
    lines.extend([
        '',
        '## Outputs',
        '',
    ])
    for key, value in summary['outputs'].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    if args.rerank_depth <= 0 or args.expected_score_depth <= 0:
        raise ValueError('--rerank-depth and --expected-score-depth must be positive')
    summary = cascade(args)
    write_json(Path(summary['outputs']['summary']), summary)
    Path(summary['outputs']['report']).write_text(render_markdown(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
