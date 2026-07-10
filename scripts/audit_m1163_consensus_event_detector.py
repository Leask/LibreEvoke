#!/usr/bin/env python3
"""M1163 consensus event detector audit.

M1162 showed that M1161 is a clean event-query recovery policy, but its
full-surface impact is limited by event coverage.  M1163 checks whether the
existing M1144 and M1145 deployable predictions can be combined into a useful
high-precision event detector, without training another model.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_M1144_ROOT = Path('runs/m1144_native_tail_gate_features_v1')
DEFAULT_M1145_ROOT = Path('runs/m1145_candidate_boundary_tail_gate_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1163_consensus_event_detector_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)
GUARD_METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1144/M1145 consensus event detectors.',
    )
    parser.add_argument('--m1144-root', type=Path, default=DEFAULT_M1144_ROOT)
    parser.add_argument('--m1145-root', type=Path, default=DEFAULT_M1145_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def row_map(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    payload = load_json(root / 'features_predictions.json')
    return {
        (str(row['dataset']), str(row['query_id'])): row
        for row in payload['rows']
    }


def zero_metrics() -> dict[str, float]:
    return {metric: 0.0 for metric in METRICS}


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for metric in METRICS:
        left[metric] += float(right[metric])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {metric: value / count for metric, value in total.items()}


def is_guarded(delta: dict[str, float]) -> bool:
    return all(delta[metric] >= -1.0e-12 for metric in GUARD_METRICS)


def action_delta(row: dict[str, Any], action: str) -> dict[str, float]:
    if action == 'abstain':
        return zero_metrics()
    return {
        metric: float(row['deltas'][action][metric])
        for metric in METRICS
    }


def m1144_action(row44: dict[str, Any], threshold: float) -> str:
    action = str(row44['predicted_action'])
    if action == 'abstain':
        return 'abstain'
    if float(row44['predicted_confidence']) < threshold:
        return 'abstain'
    return action


def m1145_action(row45: dict[str, Any], threshold: float) -> str:
    action = str(row45['predicted_action'])
    if float(row45['predicted_confidence']) < threshold:
        return 'abstain'
    return action


def consensus_action(
    row44: dict[str, Any],
    row45: dict[str, Any],
    *,
    mode: str,
    threshold44: float,
    threshold45: float,
) -> str:
    action44 = str(row44['predicted_action'])
    action45 = str(row45['predicted_action'])
    prob44 = row44['class_probabilities']
    prob45 = row45['action_probabilities']
    if mode == 'm1144':
        return m1144_action(row44, threshold44)
    if mode == 'm1145':
        return m1145_action(row45, threshold45)
    if mode == 'same':
        if action44 == 'abstain' or action44 != action45:
            return 'abstain'
        if float(row44['predicted_confidence']) < threshold44:
            return 'abstain'
        if float(row45['predicted_confidence']) < threshold45:
            return 'abstain'
        return action44
    if mode == 'm1144_supported_by_m1145':
        action = m1144_action(row44, threshold44)
        if action == 'abstain':
            return 'abstain'
        if float(prob45.get(action, 0.0)) < threshold45:
            return 'abstain'
        return action
    if mode == 'm1145_supported_by_m1144':
        action = m1145_action(row45, threshold45)
        if action == 'abstain':
            return 'abstain'
        if float(prob44.get(action, 0.0)) < threshold44:
            return 'abstain'
        return action
    raise ValueError(f'unknown mode: {mode}')


def summarize_policy(
    rows44: dict[tuple[str, str], dict[str, Any]],
    rows45: dict[tuple[str, str], dict[str, Any]],
    *,
    mode: str,
    threshold44: float,
    threshold45: float,
) -> dict[str, Any]:
    keys = sorted(set(rows44) & set(rows45))
    total = zero_metrics()
    by_dataset: dict[str, dict[str, float]] = defaultdict(zero_metrics)
    counts_by_dataset: dict[str, int] = defaultdict(int)
    label_non_abstain = 0
    non_abstain = 0
    correct_action = 0
    correct_non_abstain = 0
    action_counts: dict[str, int] = defaultdict(int)
    for key in keys:
        row44 = rows44[key]
        row45 = rows45[key]
        action = consensus_action(
            row44,
            row45,
            mode=mode,
            threshold44=threshold44,
            threshold45=threshold45,
        )
        label = str(row44['action_label'])
        delta = action_delta(row44, action)
        add_metrics(total, delta)
        add_metrics(by_dataset[key[0]], delta)
        counts_by_dataset[key[0]] += 1
        action_counts[action] += 1
        if label != 'abstain':
            label_non_abstain += 1
        if action != 'abstain':
            non_abstain += 1
            if action == label:
                correct_action += 1
            if label != 'abstain':
                correct_non_abstain += 1
    per_dataset = {
        dataset: mean_metrics(total_row, counts_by_dataset[dataset])
        for dataset, total_row in by_dataset.items()
    }
    min_dataset_delta = {
        metric: min(row[metric] for row in per_dataset.values())
        for metric in METRICS
    }
    macro = mean_metrics(total, len(keys))
    return {
        'action_counts': dict(action_counts),
        'action_precision': (
            correct_action / non_abstain if non_abstain else 0.0
        ),
        'event_recall': (
            correct_non_abstain / label_non_abstain
            if label_non_abstain else 0.0
        ),
        'guarded': is_guarded(macro),
        'macro_delta': macro,
        'min_dataset_delta': min_dataset_delta,
        'mode': mode,
        'non_abstain': non_abstain,
        'query_count': len(keys),
        'row_floor_clean': all(
            value >= -1.0e-12 for value in min_dataset_delta.values()
        ),
        'threshold44': threshold44,
        'threshold45': threshold45,
    }


def policy_score(row: dict[str, Any]) -> float:
    delta = row['macro_delta']
    penalty = 0.0 if row['row_floor_clean'] else 1.0
    return (
        float(delta['recall_at_100'])
        + float(delta['map_at_100'])
        + float(delta['ndcg_at_10'])
        + float(delta['mrr_at_20'])
        + float(delta['candidate_upper_bound'])
        - penalty
    )


def threshold_grid() -> list[float]:
    return [
        0.0,
        0.05,
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        0.95,
        0.98,
        0.99,
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows44 = row_map(args.m1144_root)
    rows45 = row_map(args.m1145_root)
    policies = []
    modes = (
        'm1144',
        'm1145',
        'same',
        'm1144_supported_by_m1145',
        'm1145_supported_by_m1144',
    )
    for mode in modes:
        for threshold44 in threshold_grid():
            for threshold45 in threshold_grid():
                if mode == 'm1144' and threshold45 != 0.0:
                    continue
                if mode == 'm1145' and threshold44 != 0.0:
                    continue
                policies.append(summarize_policy(
                    rows44,
                    rows45,
                    mode=mode,
                    threshold44=threshold44,
                    threshold45=threshold45,
                ))
    policies.sort(key=policy_score, reverse=True)
    clean = [
        row for row in policies
        if row['row_floor_clean'] and row['non_abstain'] > 0
    ]
    clean.sort(key=policy_score, reverse=True)
    return {
        'best_clean': clean[:30],
        'best_overall': policies[:30],
        'clean_count': len(clean),
        'schema': 'm1163_consensus_event_detector_v1',
    }


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f'{metrics["candidate_upper_bound"]:+.6f} | '
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f}'
    )


def policy_line(row: dict[str, Any]) -> str:
    return (
        f'| `{row["mode"]}` | {row["threshold44"]:.2f} | '
        f'{row["threshold45"]:.2f} | {row["non_abstain"]} | '
        f'{row["action_precision"]:.6f} | {row["event_recall"]:.6f} | '
        f'{row["row_floor_clean"]} | {metric_row(row["macro_delta"])} |'
    )


def write_table_header(lines: list[str]) -> None:
    lines.extend([
        '| Mode | t44 | t45 | non-abstain | precision | event_recall | '
        'row_floor_clean | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | '
        'dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ])


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1163 Consensus Event Detector',
        '',
        'Audit over existing M1144 and M1145 LODO predictions.  No new model is',
        'trained.  The purpose is to test whether their agreement or mutual',
        'support can produce a high-precision, row-floor-clean event detector.',
        '',
        f'- clean_count: `{payload["clean_count"]}`',
        '',
        '## Best Row-Floor Clean Policies',
        '',
    ]
    write_table_header(lines)
    if payload['best_clean']:
        for row in payload['best_clean']:
            lines.append(policy_line(row))
    else:
        lines.append('| none |  |  |  |  |  |  |  |  |  |  |  |')
    lines.extend([
        '',
        '## Best Overall Policies',
        '',
    ])
    write_table_header(lines)
    for row in payload['best_overall'][:20]:
        lines.append(policy_line(row))
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If only tiny clean policies survive, existing M1144/M1145 features',
        '  are still insufficient for event detection.',
        '- If a clean policy recovers meaningful Recall/MAP without CUB/NDCG/MRR',
        '  loss, it becomes the candidate detector before expanding M1161.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'consensus_event_detector.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps({
        'best_clean': payload['best_clean'][:8],
        'best_overall': payload['best_overall'][:8],
        'clean_count': payload['clean_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
