#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable


METRICS = ('ndcg@20', 'ndcg@10', 'mrr@20')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Analyze RankStage-L2 delta-scale fixed and oracle policies.',
    )
    parser.add_argument(
        '--scale-input',
        action='append',
        required=True,
        help='Scale input as scale=/path/to/per_query_deltas.jsonl, e.g. 0.75=...',
    )
    parser.add_argument(
        '--baseline',
        default='',
        help='Optional baseline as label=/path/to/per_query_deltas.jsonl.',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    return parser.parse_args()


def parse_labeled_path(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise ValueError(f'expected label=path, got: {value}')
    label, path = value.split('=', 1)
    label = label.strip()
    if not label:
        raise ValueError(f'empty label in: {value}')
    return label, Path(path)


def scale_sort_key(label: str) -> float:
    try:
        return float(label)
    except ValueError:
        try:
            return float(label.replace('scale', '').replace('p', '.'))
        except ValueError:
            return float('inf')


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get('bank') or ''),
        str(row.get('row_id') or ''),
        str(row.get('query_id') or ''),
    )


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def safe_rank(value: Any) -> int | None:
    if value is None:
        return None
    try:
        rank = int(value)
    except (TypeError, ValueError):
        return None
    return rank if rank > 0 else None


def mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def head_delta(row: dict[str, Any], metric: str = 'ndcg@20') -> float:
    return safe_float(row.get(f'delta_{metric}'))


def teacher_delta(row: dict[str, Any], metric: str = 'ndcg@20') -> float:
    return safe_float(row.get(f'teacher_{metric}')) - safe_float(row.get(f'm6e_{metric}'))


def teacher_action(row: dict[str, Any]) -> str:
    base_rank = safe_rank(row.get('m6e_first_positive_rank'))
    teacher_rank = safe_rank(row.get('teacher_first_positive_rank'))
    delta = teacher_delta(row)
    if base_rank == 1 and teacher_rank == 1:
        return 'base_teacher_rank1_agree_noop'
    if delta >= 0.01:
        return 'teacher_helpful_move'
    if delta <= -0.01:
        return 'teacher_harmful_move'
    return 'teacher_ambiguous_small_delta'


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = [head_delta(row) for row in rows]
    teacher_deltas = [teacher_delta(row) for row in rows]
    positives = sum(1 for value in deltas if value > 1.0e-12)
    negatives = sum(1 for value in deltas if value < -1.0e-12)
    teacher_mean = mean(teacher_deltas)
    head_mean = mean(deltas)
    return {
        'rows': len(rows),
        'positive_rows': positives,
        'negative_rows': negatives,
        'zero_rows': len(rows) - positives - negatives,
        'mean_delta_ndcg@20': head_mean,
        'mean_delta_ndcg@10': mean([head_delta(row, 'ndcg@10') for row in rows]),
        'mean_delta_mrr@20': mean([head_delta(row, 'mrr@20') for row in rows]),
        'mean_teacher_delta_ndcg@20': teacher_mean,
        'teacher_capture_rate_ndcg@20': (
            head_mean / teacher_mean if abs(teacher_mean) > 1.0e-12 else 0.0
        ),
    }


def noharm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    monitor = [
        row
        for row in rows
        if safe_rank(row.get('m6e_first_positive_rank')) == 1
        and safe_rank(row.get('teacher_first_positive_rank')) == 1
    ]
    demoted = [
        row
        for row in monitor
        if safe_rank(row.get('head_first_positive_rank')) != 1
    ]
    large_loss = [row for row in monitor if head_delta(row) <= -0.05]
    return {
        **summarize(monitor),
        'rank1_demotion_rows': len(demoted),
        'rank1_demotion_rate': len(demoted) / len(monitor) if monitor else 0.0,
        'large_loss_rows': len(large_loss),
        'large_loss_rate': len(large_loss) / len(monitor) if monitor else 0.0,
    }


def grouped(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(str(row.get(key) or 'unknown'), []).append(row)
    return {value: summarize(group_rows) for value, group_rows in sorted(buckets.items())}


def add_policy_meta(rows: list[dict[str, Any]], policy: str) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        copied = dict(row)
        copied['policy'] = policy
        copied['teacher_action'] = teacher_action(row)
        output.append(copied)
    return output


def index_scale_rows(
    scale_inputs: list[tuple[str, Path]],
) -> tuple[list[str], dict[str, dict[tuple[str, str, str], dict[str, Any]]], list[tuple[str, str, str]]]:
    labels = sorted([label for label, _path in scale_inputs], key=scale_sort_key)
    by_label: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    reference_keys: list[tuple[str, str, str]] | None = None
    for label, path in scale_inputs:
        rows = read_jsonl(path)
        indexed = {row_key(row): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f'duplicate row keys in {path}')
        keys = sorted(indexed)
        if reference_keys is None:
            reference_keys = keys
        elif keys != reference_keys:
            missing = sorted(set(reference_keys) - set(keys))[:5]
            extra = sorted(set(keys) - set(reference_keys))[:5]
            raise ValueError(
                f'row keys mismatch for {label}: missing={missing}, extra={extra}',
            )
        by_label[label] = indexed
    if reference_keys is None:
        raise ValueError('no scale inputs')
    return labels, by_label, reference_keys


def select_fixed(
    label: str,
    keys: list[tuple[str, str, str]],
    by_label: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
) -> list[dict[str, Any]]:
    return [dict(by_label[label][key], selected_scale=label) for key in keys]


def select_per_row_best(
    labels: list[str],
    keys: list[tuple[str, str, str]],
    by_label: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
) -> list[dict[str, Any]]:
    selected = []
    for key in keys:
        best_label = max(
            labels,
            key=lambda label: (
                head_delta(by_label[label][key]),
                -scale_sort_key(label),
            ),
        )
        selected.append(dict(by_label[best_label][key], selected_scale=best_label))
    return selected


def best_scale_for_rows(
    labels: list[str],
    keys: list[tuple[str, str, str]],
    by_label: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
) -> str:
    return max(
        labels,
        key=lambda label: (
            mean([head_delta(by_label[label][key]) for key in keys]),
            -scale_sort_key(label),
        ),
    )


def keys_where(
    keys: list[tuple[str, str, str]],
    reference: dict[tuple[str, str, str], dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool],
) -> list[tuple[str, str, str]]:
    return [key for key in keys if predicate(reference[key])]


def select_by_mapping(
    mapping: dict[str, str],
    fallback_label: str,
    keys: list[tuple[str, str, str]],
    by_label: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    reference: dict[tuple[str, str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    selected = []
    for key in keys:
        action = teacher_action(reference[key])
        label = mapping.get(action, fallback_label)
        selected.append(dict(by_label[label][key], selected_scale=label))
    return selected


def selected_scale_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row.get('selected_scale') or 'unknown')] = (
            counts.get(str(row.get('selected_scale') or 'unknown'), 0) + 1
        )
    return dict(sorted(counts.items(), key=lambda item: scale_sort_key(item[0])))


def policy_summary(rows: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    human_rows = [row for row in rows if row.get('row_category') == 'human_qrel']
    return {
        'policy': policy,
        'all': summarize(rows),
        'human_qrel': summarize(human_rows),
        'noharm_rank1_monitor': noharm_summary(rows),
        'by_bank': grouped(rows, 'bank'),
        'by_teacher_action': grouped(rows, 'teacher_action'),
        'selected_scale_counts': selected_scale_counts(rows),
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:+.6f}' if abs(value) > 1.0e-12 else '0.000000'
    return str(value)


def markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> list[str]:
    lines = [
        '| ' + ' | '.join(title for title, _key in columns) + ' |',
        '| ' + ' | '.join('---' for _title, _key in columns) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(fmt(row.get(key, '')) for _title, key in columns) + ' |')
    return lines


def compact_policy_row(summary: dict[str, Any]) -> dict[str, Any]:
    all_summary = summary['all']
    human = summary['human_qrel']
    noharm = summary['noharm_rank1_monitor']
    return {
        'policy': summary['policy'],
        'rows': all_summary['rows'],
        'mean_delta_ndcg@20': all_summary['mean_delta_ndcg@20'],
        'teacher_capture_rate_ndcg@20': all_summary['teacher_capture_rate_ndcg@20'],
        'negative_rows': all_summary['negative_rows'],
        'human_delta': human['mean_delta_ndcg@20'],
        'rank1_demotion_rate': noharm['rank1_demotion_rate'],
        'rank1_demotion_rows': noharm['rank1_demotion_rows'],
        'large_loss_rate': noharm['large_loss_rate'],
        'selected_scales': ', '.join(
            f'{scale}:{count}'
            for scale, count in summary.get('selected_scale_counts', {}).items()
        ),
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    policy_rows = [compact_policy_row(item) for item in payload['policies'].values()]
    lines = [
        f'# {payload["run_name"]}',
        '',
        '## Policies',
        '',
        *markdown_table(
            policy_rows,
            [
                ('policy', 'policy'),
                ('rows', 'rows'),
                ('mean delta NDCG@20', 'mean_delta_ndcg@20'),
                ('teacher capture', 'teacher_capture_rate_ndcg@20'),
                ('negative rows', 'negative_rows'),
                ('human_qrel delta', 'human_delta'),
                ('rank1 demotion rate', 'rank1_demotion_rate'),
                ('rank1 demotion rows', 'rank1_demotion_rows'),
                ('large loss rate', 'large_loss_rate'),
                ('selected scales', 'selected_scales'),
            ],
        ),
        '',
        '## Action Scale Maps',
        '',
    ]
    for name, mapping in payload['action_scale_maps'].items():
        lines.append(f'### {name}')
        lines.append('')
        for action, scale in mapping.items():
            lines.append(f'- {action}: {scale}')
        lines.append('')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    scale_inputs = [parse_labeled_path(value) for value in args.scale_input]
    labels, by_label, keys = index_scale_rows(scale_inputs)
    reference = by_label[labels[0]]

    policies: dict[str, dict[str, Any]] = {}
    action_scale_maps: dict[str, dict[str, str]] = {}

    for label in labels:
        rows = add_policy_meta(select_fixed(label, keys, by_label), f'fixed_scale_{label}')
        policies[f'fixed_scale_{label}'] = policy_summary(rows, f'fixed_scale_{label}')

    validation_keys = keys_where(
        keys,
        reference,
        lambda row: str(row.get('bank') or '').startswith('validation_'),
    )
    test_keys = keys_where(
        keys,
        reference,
        lambda row: str(row.get('bank') or '').startswith('test_'),
    )
    if not validation_keys or not test_keys:
        raise ValueError(
            f'expected non-empty validation/test banks, got '
            f'validation={len(validation_keys)} test={len(test_keys)}',
        )
    overall_best = best_scale_for_rows(labels, keys, by_label)
    validation_best = best_scale_for_rows(labels, validation_keys, by_label)
    test_best = best_scale_for_rows(labels, test_keys, by_label)

    for name, label in [
        ('fixed_overall_best', overall_best),
        ('fixed_validation_best_applied_all', validation_best),
        ('fixed_test_best_oracle', test_best),
    ]:
        rows = add_policy_meta(select_fixed(label, keys, by_label), name)
        policies[name] = policy_summary(rows, name)

    rows = add_policy_meta(select_per_row_best(labels, keys, by_label), 'per_row_oracle')
    policies['per_row_oracle'] = policy_summary(rows, 'per_row_oracle')

    action_groups = sorted({teacher_action(row) for row in reference.values()})
    action_all_best: dict[str, str] = {}
    action_validation_best: dict[str, str] = {}
    for action in action_groups:
        action_keys = keys_where(keys, reference, lambda row, action=action: teacher_action(row) == action)
        action_all_best[action] = best_scale_for_rows(labels, action_keys, by_label)
        validation_action_keys = [key for key in action_keys if key in set(validation_keys)]
        if validation_action_keys:
            action_validation_best[action] = best_scale_for_rows(
                labels,
                validation_action_keys,
                by_label,
            )
        else:
            action_validation_best[action] = validation_best

    action_scale_maps['action_all_oracle'] = action_all_best
    action_scale_maps['action_validation_tuned'] = action_validation_best
    action_scale_maps['hand_noop0p30_helpful0p75_harm0p00_amb0p50'] = {
        'base_teacher_rank1_agree_noop': '0.30',
        'teacher_helpful_move': '0.75',
        'teacher_harmful_move': '0.00',
        'teacher_ambiguous_small_delta': '0.50',
    }
    action_scale_maps['hand_noop0p30_helpful1p00_harm0p00_amb0p75'] = {
        'base_teacher_rank1_agree_noop': '0.30',
        'teacher_helpful_move': '1.00',
        'teacher_harmful_move': '0.00',
        'teacher_ambiguous_small_delta': '0.75',
    }

    for name, mapping in action_scale_maps.items():
        rows = add_policy_meta(
            select_by_mapping(mapping, overall_best, keys, by_label, reference),
            name,
        )
        policies[name] = policy_summary(rows, name)

    baseline_summary = None
    if args.baseline:
        baseline_label, baseline_path = parse_labeled_path(str(args.baseline))
        baseline_rows = add_policy_meta(read_jsonl(baseline_path), baseline_label)
        baseline_summary = policy_summary(baseline_rows, baseline_label)

    payload = {
        'run_name': str(args.run_name),
        'scale_inputs': {label: str(path) for label, path in scale_inputs},
        'scale_labels': labels,
        'row_count': len(keys),
        'overall_best_scale': overall_best,
        'validation_best_scale': validation_best,
        'test_best_scale': test_best,
        'action_scale_maps': action_scale_maps,
        'baseline': baseline_summary,
        'policies': policies,
    }
    if baseline_summary is not None:
        payload['policies'] = {baseline_summary['policy']: baseline_summary, **policies}

    write_json(args.output_dir / 'rankstage_l2_delta_scale_oracle_summary.json', payload)
    write_markdown(args.output_dir / 'rankstage_l2_delta_scale_oracle_summary.md', payload)
    print(
        json.dumps(
            {
                'output_dir': str(args.output_dir),
                'overall_best_scale': overall_best,
                'validation_best_scale': validation_best,
                'test_best_scale': test_best,
                'row_count': len(keys),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
