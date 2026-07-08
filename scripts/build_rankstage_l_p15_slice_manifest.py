#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from rankstage_l_common import read_jsonl, write_csv, write_json, write_jsonl


TARGET_FRACTIONS = {
    'guard_depth_loses_top20': 0.20,
    'guard_depth_loses_top50_only': 0.10,
    'accepted_gate_hit20_promotion': 0.20,
    'accepted_gate_ndcg20_win': 0.20,
    'blocked_headroom_hit20_promotion': 0.10,
    'blocked_headroom_ndcg20_win': 0.10,
    'depth_worse_than_local20': 0.05,
    'neutral_control': 0.05,
}

P15B_TARGET_FRACTIONS = {
    'guard_depth_loses_top20': 0.08,
    'guard_teacher_loses_top20_positive': 0.08,
    'guard_teacher_conflict_top20': 0.12,
    'guard_depth_loses_top50_only': 0.04,
    'accepted_gate_hit20_promotion': 0.18,
    'accepted_gate_ndcg20_win': 0.12,
    'blocked_headroom_hit20_promotion': 0.10,
    'blocked_headroom_ndcg20_win': 0.05,
    'natural_positive_21_100_recovery': 0.08,
    'depth_worse_than_local20': 0.10,
    'guard_safe_control': 0.03,
    'neutral_control': 0.02,
}


METRICS = ('ndcg@10', 'ndcg@20', 'ndcg@100', 'mrr@20', 'hit@20', 'hit@50', 'hit@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build P15 depth100/local20 slice manifest and optional weighted slate.'
    )
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--depth-per-query', type=Path, required=True)
    parser.add_argument('--fallback-per-query', type=Path, required=True)
    parser.add_argument('--baseline-per-query', type=Path, required=True)
    parser.add_argument('--train-slate', type=Path)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument(
        '--accepted-gate',
        default='dense_mean_top20>=2.31069 OR score_top5_original_rank_mean>=18.4',
    )
    parser.add_argument(
        '--slice-mode',
        choices=('p15', 'p15b'),
        default='p15',
        help='p15 keeps the original actual-loss slice taxonomy; p15b adds natural guard/headroom slices.',
    )
    parser.add_argument('--weighted-slate-size', type=int, default=512)
    parser.add_argument(
        '--max-replacement-per-query',
        type=int,
        default=0,
        help='If >0, cap duplicate weighted-slate emissions for each (surface, query_id).',
    )
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get('surface') or ''), str(row.get('query_id') or '')


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == '':
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def read_csv_by_key(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return {key(row): row for row in csv.DictReader(handle)}


def strip_outer_parens(text: str) -> str:
    text = text.strip()
    while text.startswith('(') and text.endswith(')'):
        level = 0
        valid = True
        for index, char in enumerate(text):
            if char == '(':
                level += 1
            elif char == ')':
                level -= 1
                if level == 0 and index != len(text) - 1:
                    valid = False
                    break
            if level < 0:
                valid = False
                break
        if not valid or level != 0:
            break
        text = text[1:-1].strip()
    return text


def split_boolean(text: str, operator: str) -> list[str] | None:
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


def parse_gate(text: str) -> dict[str, Any]:
    text = strip_outer_parens(text)
    for operator in ('OR', 'AND'):
        parts = split_boolean(text, operator)
        if parts is not None:
            return {
                'type': operator.lower(),
                'expression': text,
                'children': [parse_gate(part) for part in parts],
            }
    for op in ('>=', '<='):
        if op in text:
            feature, threshold = text.split(op, 1)
            return {
                'type': 'condition',
                'expression': text,
                'feature': feature.strip(),
                'op': op,
                'threshold': float(threshold.strip()),
            }
    raise ValueError(f'invalid gate expression: {text}')


def eval_gate(row: dict[str, Any], gate: dict[str, Any]) -> bool:
    if gate['type'] == 'and':
        return all(eval_gate(row, child) for child in gate['children'])
    if gate['type'] == 'or':
        return any(eval_gate(row, child) for child in gate['children'])
    value = safe_float(row.get(gate['feature']), default=float('nan'))
    threshold = float(gate['threshold'])
    return value >= threshold if gate['op'] == '>=' else value <= threshold


def boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    return text in {'1', 'true', 'yes', 'y'}


def slate_diagnostics(row: dict[str, Any]) -> dict[str, Any]:
    candidates = list(row.get('candidates') or [])
    guards = [
        candidate for candidate in candidates
        if bool(candidate.get('b800_top20_positive_guard'))
    ]
    positives_21_100 = [
        candidate for candidate in candidates
        if safe_float(candidate.get('label')) > 0.0
        and 21 <= safe_int(candidate.get('original_rank'), default=10**9) <= 100
    ]
    guard_conflicts = [
        candidate for candidate in guards
        if safe_int(candidate.get('teacher_rank_depth100'), default=10**9) > 20
    ]
    recovered_21_100 = [
        candidate for candidate in positives_21_100
        if safe_int(candidate.get('teacher_rank_depth100'), default=10**9) <= 20
    ]
    top20_guard_count = safe_int(row.get('b800_top20_positive_guard_count'), default=len(guards))
    conflict_count = safe_int(
        row.get('b800_top20_positive_teacher_conflict_count'),
        default=len(guard_conflicts),
    )
    query_loss = boolish(row.get('b800_top20_positive_query_loss'))
    if guards and len(guard_conflicts) >= len(guards):
        query_loss = True
    return {
        'slate_b800_top20_positive_guard_count': top20_guard_count,
        'slate_b800_top20_positive_teacher_conflict_count': conflict_count,
        'slate_b800_top20_positive_query_loss': int(query_loss),
        'slate_positive_21_100_count': len(positives_21_100),
        'slate_teacher_top20_positive_21_100_count': len(recovered_21_100),
        'slate_recovered_positive_21_100_to_top20': int(bool(recovered_21_100)),
    }


def classify(row: dict[str, Any], *, gate_passed: bool, slice_mode: str) -> str:
    depth_lost20 = safe_int(row.get('depth_lost_hit@20')) > 0
    depth_lost50 = safe_int(row.get('depth_lost_hit@50')) > 0
    extra_ndcg20 = safe_float(row.get('depth_extra_vs_fallback_ndcg@20'))
    extra_hit20 = safe_float(row.get('depth_extra_vs_fallback_hit@20'))
    if depth_lost20:
        return 'guard_depth_loses_top20'
    if slice_mode == 'p15b':
        if safe_int(row.get('slate_b800_top20_positive_query_loss')) > 0:
            return 'guard_teacher_loses_top20_positive'
        if safe_int(row.get('slate_b800_top20_positive_teacher_conflict_count')) > 0:
            return 'guard_teacher_conflict_top20'
    if depth_lost50:
        return 'guard_depth_loses_top50_only'
    if gate_passed and extra_hit20 > 1.0e-12:
        return 'accepted_gate_hit20_promotion'
    if gate_passed and extra_ndcg20 > 1.0e-12:
        return 'accepted_gate_ndcg20_win'
    if not gate_passed and extra_hit20 > 1.0e-12:
        return 'blocked_headroom_hit20_promotion'
    if not gate_passed and extra_ndcg20 > 1.0e-12:
        return 'blocked_headroom_ndcg20_win'
    if slice_mode == 'p15b' and safe_int(row.get('slate_recovered_positive_21_100_to_top20')) > 0:
        return 'natural_positive_21_100_recovery'
    if extra_ndcg20 < -1.0e-12:
        return 'depth_worse_than_local20'
    if slice_mode == 'p15b' and safe_int(row.get('slate_b800_top20_positive_guard_count')) > 0:
        return 'guard_safe_control'
    return 'neutral_control'


def merged_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    features = read_csv_by_key(args.features)
    depth = read_csv_by_key(args.depth_per_query)
    fallback = read_csv_by_key(args.fallback_per_query)
    baseline = read_csv_by_key(args.baseline_per_query)
    slate_stats_by_key = {}
    if args.train_slate is not None:
        slate_stats_by_key = {key(row): slate_diagnostics(row) for row in read_jsonl(args.train_slate)}
    gate = parse_gate(args.accepted_gate)
    rows = []
    coverage = Counter()
    for row_key in sorted(set(features) | set(depth) | set(fallback) | set(baseline)):
        if not all(row_key in source for source in (features, depth, fallback, baseline)):
            coverage['missing_join_rows'] += 1
            continue
        feat = dict(features[row_key])
        deep = depth[row_key]
        local = fallback[row_key]
        base = baseline[row_key]
        gate_passed = eval_gate(feat, gate)
        row = {
            'surface': row_key[0],
            'query_id': row_key[1],
            'split': str(deep.get('split') or feat.get('split') or ''),
            'dataset': str(deep.get('dataset') or feat.get('dataset') or ''),
            'source_family': str(deep.get('source_family') or feat.get('source_family') or ''),
            'baseline_cohort': str(base.get('baseline_cohort') or feat.get('baseline_cohort') or ''),
            'baseline_first_positive_rank': base.get('first_positive_rank'),
            'fallback_first_positive_rank': local.get('first_positive_rank'),
            'depth_first_positive_rank': deep.get('first_positive_rank'),
            'depth_win_loss_ndcg@20': deep.get('win_loss_ndcg@20'),
            'accepted_gate_passed': int(gate_passed),
        }
        for name in (
            'dense_mean_top20',
            'score_top5_original_rank_mean',
            'promoted_51_100_count',
            'max_promoted_original_rank',
            'b800_rank1_rerank_rank',
        ):
            row[name] = safe_float(feat.get(name))
        row.update(slate_stats_by_key.get(row_key, {}))
        for metric in METRICS:
            row[f'baseline_{metric}'] = safe_float(base.get(metric))
            row[f'fallback_{metric}'] = safe_float(local.get(metric))
            row[f'depth_{metric}'] = safe_float(deep.get(metric))
            row[f'depth_extra_vs_fallback_{metric}'] = row[f'depth_{metric}'] - row[f'fallback_{metric}']
        row['depth_lost_hit@20'] = int(row['baseline_hit@20'] > row['depth_hit@20'])
        row['depth_lost_hit@50'] = int(row['baseline_hit@50'] > row['depth_hit@50'])
        row['primary_slice'] = classify(row, gate_passed=gate_passed, slice_mode=args.slice_mode)
        rows.append(row)
        coverage['joined_rows'] += 1
    coverage.update({
        'features_rows': len(features),
        'depth_rows': len(depth),
        'fallback_rows': len(fallback),
        'baseline_rows': len(baseline),
        'train_slate_rows': len(slate_stats_by_key),
    })
    return rows, dict(coverage)


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'queries': 0}
    return {
        'queries': len(rows),
        'accepted_gate_passed': sum(safe_int(row.get('accepted_gate_passed')) for row in rows),
        'depth_lost_hit@20': sum(safe_int(row.get('depth_lost_hit@20')) for row in rows),
        'depth_lost_hit@50': sum(safe_int(row.get('depth_lost_hit@50')) for row in rows),
        'mean_depth_extra_vs_fallback_ndcg@20': sum(
            safe_float(row.get('depth_extra_vs_fallback_ndcg@20')) for row in rows
        ) / len(rows),
        'mean_depth_extra_vs_fallback_hit@20': sum(
            safe_float(row.get('depth_extra_vs_fallback_hit@20')) for row in rows
        ) / len(rows),
    }


def grouped(rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(str(row.get(field) or '') for field in fields)].append(row)
    output = []
    for key_values, group_rows in groups.items():
        item = {field: value for field, value in zip(fields, key_values)}
        item.update(summarize(group_rows))
        output.append(item)
    output.sort(key=lambda row: tuple(str(row.get(field) or '') for field in fields))
    return output


def target_fractions_for_mode(slice_mode: str) -> dict[str, float]:
    return P15B_TARGET_FRACTIONS if slice_mode == 'p15b' else TARGET_FRACTIONS


def sampling_plan(rows: Sequence[dict[str, Any]], *, target_fractions: dict[str, float]) -> list[dict[str, Any]]:
    total = len(rows)
    counts = Counter(str(row.get('primary_slice') or '') for row in rows)
    output = []
    for name, target_fraction in target_fractions.items():
        observed = counts.get(name, 0)
        observed_fraction = observed / total if total else 0.0
        multiplier = None if observed_fraction == 0.0 else target_fraction / observed_fraction
        output.append({
            'primary_slice': name,
            'observed_queries': observed,
            'observed_fraction': observed_fraction,
            'target_fraction': target_fraction,
            'sampling_multiplier': multiplier,
            'needs_replacement': bool(multiplier is None or multiplier > 1.0),
        })
    return output


def build_weighted_slate(
    rows: Sequence[dict[str, Any]],
    *,
    train_slate: Path,
    size: int,
    seed: int,
    target_fractions: dict[str, float],
    max_replacement_per_query: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if size <= 0:
        return [], {'enabled': False}
    slate_by_key = {key(row): row for row in read_jsonl(train_slate)}
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing_slate = 0
    for row in rows:
        if key(row) in slate_by_key:
            by_slice[str(row['primary_slice'])].append(row)
        else:
            missing_slate += 1
    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    target_counts: dict[str, int] = {}
    names = list(target_fractions)
    assigned = 0
    for name in names[:-1]:
        count = int(round(size * target_fractions[name]))
        target_counts[name] = count
        assigned += count
    target_counts[names[-1]] = max(0, size - assigned)
    sampled_counts = Counter()
    unique_counts = Counter()
    emitted_by_key = Counter()
    empty_target_deficit: dict[str, int] = {}
    cap_limited_deficit: dict[str, int] = {}

    def emit_choice(name: str, slice_row: dict[str, Any], sample_index: int) -> None:
        emitted_by_key[key(slice_row)] += 1
        slate_row = dict(slate_by_key[key(slice_row)])
        slate_row['p15_slice'] = name
        slate_row['p15_weighted_sample_index'] = sample_index
        slate_row['p15_depth_extra_vs_fallback_ndcg@20'] = safe_float(
            slice_row.get('depth_extra_vs_fallback_ndcg@20')
        )
        slate_row['p15_depth_extra_vs_fallback_hit@20'] = safe_float(
            slice_row.get('depth_extra_vs_fallback_hit@20')
        )
        for field in (
            'slate_b800_top20_positive_guard_count',
            'slate_b800_top20_positive_teacher_conflict_count',
            'slate_b800_top20_positive_query_loss',
            'slate_positive_21_100_count',
            'slate_teacher_top20_positive_21_100_count',
            'slate_recovered_positive_21_100_to_top20',
        ):
            if field in slice_row:
                slate_row[f'p15_{field}'] = slice_row[field]
        sampled.append(slate_row)
        sampled_counts[name] += 1

    def eligible(pool: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if max_replacement_per_query <= 0:
            return list(pool)
        return [row for row in pool if emitted_by_key[key(row)] < max_replacement_per_query]

    def sample_pool(name: str, pool: Sequence[dict[str, Any]], target: int) -> list[dict[str, Any]]:
        if target <= 0:
            return []
        if max_replacement_per_query <= 0:
            if len(pool) >= target:
                return rng.sample(list(pool), target)
            return [rng.choice(list(pool)) for _ in range(target)]
        choices: list[dict[str, Any]] = []
        while len(choices) < target:
            options = eligible(pool)
            if not options:
                break
            chosen = rng.choice(options)
            emitted_by_key[key(chosen)] += 1
            choices.append(chosen)
        for chosen in choices:
            emitted_by_key[key(chosen)] -= 1
        if len(choices) < target:
            cap_limited_deficit[name] = target - len(choices)
        return choices

    for name in names:
        pool = by_slice.get(name, [])
        target = target_counts[name]
        if not pool:
            if target > 0:
                empty_target_deficit[name] = target
            continue
        choices = sample_pool(name, pool, target)
        unique_counts[name] = len({key(row) for row in choices})
        for sample_index, slice_row in enumerate(choices):
            emit_choice(name, slice_row, sample_index)
    if len(sampled) < size:
        refill_pool = [
            row
            for name in names
            for row in by_slice.get(name, [])
            if name != 'neutral_control'
        ] or [row for pool in by_slice.values() for row in pool]
        while refill_pool and len(sampled) < size:
            options = eligible(refill_pool)
            if not options:
                break
            slice_row = rng.choice(options)
            name = str(slice_row.get('primary_slice') or 'unknown')
            emit_choice(name, slice_row, sampled_counts[name])
    rng.shuffle(sampled)
    return sampled, {
        'enabled': True,
        'train_slate': str(train_slate),
        'requested_size': size,
        'emitted_rows': len(sampled),
        'missing_slate_rows': missing_slate,
        'target_counts': target_counts,
        'empty_target_deficit': empty_target_deficit,
        'cap_limited_deficit': cap_limited_deficit,
        'max_replacement_per_query': max_replacement_per_query,
        'max_emitted_per_query': max(emitted_by_key.values()) if emitted_by_key else 0,
        'sampled_counts': dict(sorted(sampled_counts.items())),
        'unique_counts': dict(sorted(unique_counts.items())),
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6f}'
    if value is None:
        return ''
    return str(value)


def render_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> list[str]:
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join('---' if index == 0 else '---:' for index, _ in enumerate(columns)) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(fmt(row.get(column, '')) for column in columns) + ' |')
    return lines


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L P15 Slice Manifest: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- slice_mode: `{summary['slice_mode']}`",
        f"- accepted_gate: `{summary['accepted_gate']}`",
        '',
        '## Slices',
        '',
        *render_table(summary['by_slice'], [
            'primary_slice',
            'queries',
            'accepted_gate_passed',
            'depth_lost_hit@20',
            'depth_lost_hit@50',
            'mean_depth_extra_vs_fallback_ndcg@20',
            'mean_depth_extra_vs_fallback_hit@20',
        ]),
        '',
        '## Sampling Plan',
        '',
        *render_table(summary['sampling_plan'], [
            'primary_slice',
            'observed_queries',
            'observed_fraction',
            'target_fraction',
            'sampling_multiplier',
            'needs_replacement',
        ]),
        '',
    ]
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows, coverage = merged_rows(args)
    target_fractions = target_fractions_for_mode(args.slice_mode)
    weighted_slate_rows: list[dict[str, Any]] = []
    weighted_summary: dict[str, Any] = {'enabled': False}
    weighted_slate_path = args.output_root / f'{args.label}_weighted_slate.jsonl'
    if args.train_slate is not None:
        weighted_slate_rows, weighted_summary = build_weighted_slate(
            rows,
            train_slate=args.train_slate,
            size=args.weighted_slate_size,
            seed=args.seed,
            target_fractions=target_fractions,
            max_replacement_per_query=args.max_replacement_per_query,
        )
        write_jsonl(weighted_slate_path, weighted_slate_rows)
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'slice_mode': args.slice_mode,
        'accepted_gate': args.accepted_gate,
        'inputs': {
            'features': str(args.features),
            'depth_per_query': str(args.depth_per_query),
            'fallback_per_query': str(args.fallback_per_query),
            'baseline_per_query': str(args.baseline_per_query),
            'train_slate': str(args.train_slate) if args.train_slate is not None else None,
        },
        'coverage': coverage,
        'overall': summarize(rows),
        'by_slice': grouped(rows, ['primary_slice']),
        'by_dataset_slice': grouped(rows, ['dataset', 'primary_slice']),
        'target_fractions': target_fractions,
        'sampling_plan': sampling_plan(rows, target_fractions=target_fractions),
        'weighted_slate': weighted_summary,
        'outputs': {
            'summary': str(args.output_root / f'{args.label}_slice_manifest_summary.json'),
            'report': str(args.output_root / f'{args.label}_slice_manifest_report.md'),
            'query_slices': str(args.output_root / f'{args.label}_query_slices.csv'),
            'by_dataset_slice': str(args.output_root / f'{args.label}_by_dataset_slice.csv'),
            'weighted_slate': str(weighted_slate_path) if args.train_slate is not None else None,
        },
    }
    write_csv(Path(summary['outputs']['query_slices']), rows)
    write_csv(Path(summary['outputs']['by_dataset_slice']), summary['by_dataset_slice'])
    write_json(Path(summary['outputs']['summary']), summary)
    Path(summary['outputs']['report']).write_text(render_report(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
