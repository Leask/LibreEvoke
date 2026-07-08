#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from rankstage_l_common import METRIC_KEYS, write_json


DEFAULT_THRESHOLDS = tuple(round(index / 100.0, 2) for index in range(0, 101, 2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep conservative thresholds for RankStage-L2 learned action policy.'
    )
    parser.add_argument('--selection-name', default='validation')
    parser.add_argument('--selection-ledger', type=Path, required=True)
    parser.add_argument('--selection-predictions', type=Path, required=True)
    parser.add_argument(
        '--eval-ledger',
        action='append',
        required=True,
        metavar='NAME=PATH',
    )
    parser.add_argument(
        '--eval-predictions',
        action='append',
        required=True,
        metavar='NAME=PATH',
    )
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--depth100-threshold', action='append', type=float, default=[])
    parser.add_argument('--local20-threshold', action='append', type=float, default=[])
    parser.add_argument('--depth-variant', default='qwen4_depth100')
    parser.add_argument('--local-variant', default='qwen4_local20')
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def parse_named_paths(specs: Sequence[str]) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for spec in specs:
        if '=' not in spec:
            raise ValueError(f'invalid named path {spec!r}; expected NAME=PATH')
        name, path = spec.split('=', 1)
        name = name.strip()
        if not name:
            raise ValueError(f'invalid named path {spec!r}; empty name')
        output[name] = Path(path)
    return output


def key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get('surface') or ''), str(row.get('query_id') or '')


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_joined(ledger_path: Path, prediction_path: Path) -> list[dict[str, Any]]:
    ledger = {key(row): row for row in read_csv(ledger_path)}
    rows: list[dict[str, Any]] = []
    for pred in read_csv(prediction_path):
        row_key = key(pred)
        ledger_row = ledger.get(row_key)
        if ledger_row is None:
            continue
        rows.append({**ledger_row, **{f'policy_{k}': v for k, v in pred.items()}})
    return rows


def choose_action(row: dict[str, Any], *, depth_threshold: float, local_threshold: float) -> str:
    p_depth = safe_float(row.get('policy_prob_depth100'))
    p_local = safe_float(row.get('policy_prob_local20'))
    p_fallback = safe_float(row.get('policy_prob_fallback'))
    if p_depth >= depth_threshold and p_depth >= p_local and p_depth >= p_fallback:
        return 'depth100'
    if p_local >= local_threshold and p_local >= p_fallback:
        return 'local20'
    return 'fallback'


def metric_value(row: dict[str, Any], action: str, metric: str, depth_variant: str, local_variant: str) -> float:
    if action == 'depth100':
        return safe_float(row.get(f'{depth_variant}_{metric}'))
    if action == 'local20':
        return safe_float(row.get(f'{local_variant}_{metric}'))
    return safe_float(row.get(f'b800_{metric}'))


def action_available(row: dict[str, Any], action: str, depth_variant: str, local_variant: str) -> bool:
    if action == 'depth100':
        return int(safe_float(row.get(f'{depth_variant}_available'))) == 1
    if action == 'local20':
        return int(safe_float(row.get(f'{local_variant}_available'))) == 1
    return True


def evaluate(
    rows: Sequence[dict[str, Any]],
    *,
    depth_threshold: float,
    local_threshold: float,
    depth_variant: str,
    local_variant: str,
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    sums = {metric: 0.0 for metric in METRIC_KEYS}
    base_sums = {metric: 0.0 for metric in METRIC_KEYS}
    lost = {'hit@20': 0, 'hit@50': 0, 'hit@100': 0}
    unsafe_depth100 = 0
    unsafe_depth100_false_positive = 0
    for row in rows:
        action = choose_action(
            row,
            depth_threshold=depth_threshold,
            local_threshold=local_threshold,
        )
        if not action_available(row, action, depth_variant, local_variant):
            action = 'fallback'
        counts[f'action_{action}'] += 1
        gold = str(row.get('counterfactual_action_label') or '')
        if action != 'depth100' and gold == 'depth100':
            counts['missed_gold_depth100'] += 1
        if action == 'depth100' and gold != 'depth100':
            counts['depth100_false_positive'] += 1
        depth_unsafe = (
            safe_float(row.get(f'{depth_variant}_lost_hit@20')) > 0
            or safe_float(row.get(f'{depth_variant}_lost_hit@50')) > 0
            or safe_float(row.get(f'{depth_variant}_lost_top20_positive_count')) > 0
            or safe_float(row.get(f'{depth_variant}_lost_top50_positive_count')) > 0
        )
        if action == 'depth100' and depth_unsafe:
            unsafe_depth100 += 1
            if gold != 'depth100':
                unsafe_depth100_false_positive += 1
        for metric in METRIC_KEYS:
            base = safe_float(row.get(f'b800_{metric}'))
            value = metric_value(row, action, metric, depth_variant, local_variant)
            sums[metric] += value
            base_sums[metric] += base
        for metric in lost:
            if metric_value(row, action, metric, depth_variant, local_variant) < safe_float(row.get(f'b800_{metric}')):
                lost[metric] += 1
    n = len(rows)
    metrics = {metric: sums[metric] / n if n else 0.0 for metric in METRIC_KEYS}
    baseline = {metric: base_sums[metric] / n if n else 0.0 for metric in METRIC_KEYS}
    deltas = {metric: metrics[metric] - baseline[metric] for metric in METRIC_KEYS}
    return {
        'rows': n,
        'depth100_threshold': depth_threshold,
        'local20_threshold': local_threshold,
        'metrics': metrics,
        'baseline_metrics': baseline,
        'deltas': deltas,
        'lost_hit@20': lost['hit@20'],
        'lost_hit@50': lost['hit@50'],
        'lost_hit@100': lost['hit@100'],
        'unsafe_depth100_selected': unsafe_depth100,
        'unsafe_depth100_false_positive': unsafe_depth100_false_positive,
        'counts': dict(sorted(counts.items())),
    }


def rank_key(row: dict[str, Any]) -> tuple[int, int, float, int]:
    total_lost = int(row['lost_hit@20']) + int(row['lost_hit@50']) + int(row['lost_hit@100'])
    unsafe = int(row['unsafe_depth100_false_positive'])
    delta = float(row['deltas']['ndcg@20'])
    depth_actions = int(row['counts'].get('action_depth100', 0))
    return total_lost, unsafe, -delta, -depth_actions


def write_sweep(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'depth100_threshold',
        'local20_threshold',
        'delta_ndcg@20',
        'delta_hit@20',
        'lost_hit@20',
        'lost_hit@50',
        'lost_hit@100',
        'unsafe_depth100_selected',
        'unsafe_depth100_false_positive',
        'action_depth100',
        'action_local20',
        'action_fallback',
    ]
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            counts = row.get('counts', {})
            writer.writerow({
                'depth100_threshold': row['depth100_threshold'],
                'local20_threshold': row['local20_threshold'],
                'delta_ndcg@20': row['deltas']['ndcg@20'],
                'delta_hit@20': row['deltas']['hit@20'],
                'lost_hit@20': row['lost_hit@20'],
                'lost_hit@50': row['lost_hit@50'],
                'lost_hit@100': row['lost_hit@100'],
                'unsafe_depth100_selected': row['unsafe_depth100_selected'],
                'unsafe_depth100_false_positive': row['unsafe_depth100_false_positive'],
                'action_depth100': counts.get('action_depth100', 0),
                'action_local20': counts.get('action_local20', 0),
                'action_fallback': counts.get('action_fallback', 0),
            })


def write_actions(
    path: Path,
    rows: Sequence[dict[str, Any]],
    *,
    depth_threshold: float,
    local_threshold: float,
    depth_variant: str,
    local_variant: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'surface',
        'query_id',
        'predicted_action',
        'prob_depth100',
        'prob_local20',
        'prob_fallback',
        'gold_counterfactual',
        'gold_p14_package',
    ]
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            action = choose_action(row, depth_threshold=depth_threshold, local_threshold=local_threshold)
            if not action_available(row, action, depth_variant, local_variant):
                action = 'fallback'
            writer.writerow({
                'surface': row.get('surface'),
                'query_id': row.get('query_id'),
                'predicted_action': action,
                'prob_depth100': row.get('policy_prob_depth100'),
                'prob_local20': row.get('policy_prob_local20'),
                'prob_fallback': row.get('policy_prob_fallback'),
                'gold_counterfactual': row.get('counterfactual_action_label'),
                'gold_p14_package': row.get('package_action'),
            })


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L2 S19 Policy Threshold Sweep: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- selected depth100 threshold: `{summary['selected']['depth100_threshold']}`",
        f"- selected local20 threshold: `{summary['selected']['local20_threshold']}`",
        '',
        '| split | rows | depth100 | local20 | fallback | delta ndcg@20 | delta hit@20 | lost hit@20 | lost hit@50 | unsafe depth100 FP |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, row in summary['evals'].items():
        counts = row['counts']
        lines.append(
            '| {} | {} | {} | {} | {} | {:+.6f} | {:+.6f} | {} | {} | {} |'.format(
                name,
                row['rows'],
                counts.get('action_depth100', 0),
                counts.get('action_local20', 0),
                counts.get('action_fallback', 0),
                row['deltas']['ndcg@20'],
                row['deltas']['hit@20'],
                row['lost_hit@20'],
                row['lost_hit@50'],
                row['unsafe_depth100_false_positive'],
            )
        )
    lines.extend(['', '## Outputs', ''])
    for key, value in summary['outputs'].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    eval_ledgers = parse_named_paths(args.eval_ledger)
    eval_predictions = parse_named_paths(args.eval_predictions)
    if set(eval_ledgers) != set(eval_predictions):
        raise ValueError('eval ledger/prediction names must match')
    depth_thresholds = args.depth100_threshold or list(DEFAULT_THRESHOLDS)
    local_thresholds = args.local20_threshold or list(DEFAULT_THRESHOLDS)
    selection_rows = load_joined(args.selection_ledger, args.selection_predictions)
    sweep_rows = [
        evaluate(
            selection_rows,
            depth_threshold=depth_threshold,
            local_threshold=local_threshold,
            depth_variant=args.depth_variant,
            local_variant=args.local_variant,
        )
        for depth_threshold in depth_thresholds
        for local_threshold in local_thresholds
    ]
    sweep_rows.sort(key=rank_key)
    selected = sweep_rows[0]
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    evals: dict[str, Any] = {}
    action_paths: dict[str, str] = {}
    for name in sorted(eval_ledgers):
        rows = load_joined(eval_ledgers[name], eval_predictions[name])
        row = evaluate(
            rows,
            depth_threshold=float(selected['depth100_threshold']),
            local_threshold=float(selected['local20_threshold']),
            depth_variant=args.depth_variant,
            local_variant=args.local_variant,
        )
        evals[name] = row
        action_path = output_root / f'{args.label}_{name}_threshold_actions.csv'
        write_actions(
            action_path,
            rows,
            depth_threshold=float(selected['depth100_threshold']),
            local_threshold=float(selected['local20_threshold']),
            depth_variant=args.depth_variant,
            local_variant=args.local_variant,
        )
        action_paths[name] = str(action_path)

    sweep_path = output_root / f'{args.label}_sweep.csv'
    summary_path = output_root / f'{args.label}_summary.json'
    report_path = output_root / f'{args.label}_report.zh.md'
    write_sweep(sweep_path, sweep_rows)
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'selection_name': args.selection_name,
        'selection_ledger': str(args.selection_ledger),
        'selection_predictions': str(args.selection_predictions),
        'selected': selected,
        'evals': evals,
        'outputs': {
            'sweep_csv': str(sweep_path),
            'summary_json': str(summary_path),
            'report': str(report_path),
            **{f'actions_{name}': path for name, path in action_paths.items()},
        },
    }
    write_json(summary_path, summary)
    report_path.write_text(render_report(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
