#!/usr/bin/env python3
"""M1176 deployable proxy for M1175 tail rank-teacher ceiling.

M1175 found a clean oracle ceiling by applying tail_full only on M1174
`tail_rank_teacher` rows.  M1176 asks whether the existing query/native feature
set can approximate that oracle under leave-one-dataset-out validation.  If it
cannot, the next branch should avoid another selector loop and move to a direct
rank-distillation objective with harm penalties.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1163_consensus_event_detector import DEFAULT_M1144_ROOT
from audit_m1163_consensus_event_detector import DEFAULT_M1145_ROOT
from audit_m1163_consensus_event_detector import row_map


DEFAULT_M1174_ROOT = Path('runs/m1174_tail_doc_teacher_movement_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1176_tail_rank_teacher_proxy_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)
THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train deployable tail rank-teacher proxy gates.',
    )
    parser.add_argument('--m1144-root', type=Path, default=DEFAULT_M1144_ROOT)
    parser.add_argument('--m1145-root', type=Path, default=DEFAULT_M1145_ROOT)
    parser.add_argument('--m1174-root', type=Path, default=DEFAULT_M1174_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def zero_metrics() -> dict[str, float]:
    return {metric: 0.0 for metric in METRICS}


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for metric in METRICS:
        left[metric] += float(right[metric])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {metric: value / count for metric, value in total.items()}


def metric_delta(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(right[metric]) - float(left[metric])
        for metric in METRICS
    }


def utility(delta: dict[str, float]) -> float:
    return (
        float(delta['map_at_100'])
        + float(delta['ndcg_at_10'])
        + float(delta['mrr_at_20'])
        + float(delta['recall_at_100'])
    )


def numeric_dict_values(row: dict[str, Any]) -> list[float]:
    return [float(row[key]) for key in sorted(row)]


def feature_row(
    row: dict[str, Any],
    *,
    row44: dict[str, Any],
    row45: dict[str, Any],
) -> list[float]:
    action = str(row['action'])
    action_features = row45['action_features'].get(action, {})
    return (
        numeric_dict_values(row44['features'])
        + numeric_dict_values(row44['class_probabilities'])
        + [
            float(row44['predicted_confidence']),
            float(row45['predicted_confidence']),
            float(row45['action_probabilities'].get(action, 0.0)),
            float(action == 'protect5'),
            float(action == 'protect20'),
        ]
        + numeric_dict_values(action_features)
    )


def labels_for(row: dict[str, Any]) -> dict[str, bool]:
    teacher_class = str(row['teacher_class'])
    return {
        'no_harm': teacher_class != 'tail_harm',
        'rank_teacher': teacher_class == 'tail_rank_teacher',
    }


def load_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    payload = load_json(args.m1174_root / 'tail_doc_teacher_movement.json')
    rows44 = row_map(args.m1144_root)
    rows45 = row_map(args.m1145_root)
    rows = []
    for row in payload['rows']:
        key = (str(row['dataset']), str(row['query_id']))
        if key not in rows44 or key not in rows45:
            continue
        rows.append({
            **row,
            'features': feature_row(row, row44=rows44[key], row45=rows45[key]),
            'labels': labels_for(row),
        })
    return rows


def train_lodo_scores(
    rows: list[dict[str, Any]],
    *,
    label_name: str,
) -> dict[tuple[str, str], float]:
    scores: dict[tuple[str, str], float] = {}
    datasets = sorted({str(row['dataset']) for row in rows})
    for heldout in datasets:
        train = [row for row in rows if str(row['dataset']) != heldout]
        test = [row for row in rows if str(row['dataset']) == heldout]
        y_train = np.asarray(
            [int(row['labels'][label_name]) for row in train],
            dtype=np.int32,
        )
        if len(set(y_train.tolist())) < 2:
            fallback = float(y_train.mean()) if len(y_train) else 0.0
            for row in test:
                scores[(str(row['dataset']), str(row['query_id']))] = fallback
            continue
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1176,
            ),
        )
        model.fit(
            np.asarray([row['features'] for row in train], dtype=np.float32),
            y_train,
        )
        probs = model.predict_proba(
            np.asarray([row['features'] for row in test], dtype=np.float32),
        )[:, 1]
        for row, prob in zip(test, probs):
            scores[(str(row['dataset']), str(row['query_id']))] = float(prob)
    return scores


def auc_for(
    rows: list[dict[str, Any]],
    scores: dict[tuple[str, str], float],
    *,
    label_name: str,
) -> float | None:
    y_true = [int(row['labels'][label_name]) for row in rows]
    if len(set(y_true)) < 2:
        return None
    y_score = [
        scores[(str(row['dataset']), str(row['query_id']))]
        for row in rows
    ]
    return float(roc_auc_score(y_true, y_score))


def chosen_delta(
    row: dict[str, Any],
    *,
    accepted: set[tuple[str, str]],
) -> dict[str, float]:
    key = (str(row['dataset']), str(row['query_id']))
    if key not in accepted:
        return {
            metric: float(row['direct_delta'][metric])
            for metric in METRICS
        }
    tail_gap = row['tail_minus_direct_delta']
    return {
        metric: float(row['direct_delta'][metric]) + float(tail_gap[metric])
        for metric in METRICS
    }


def summarize_policy(
    rows: list[dict[str, Any]],
    *,
    accepted: set[tuple[str, str]],
) -> dict[str, Any]:
    direct_total = zero_metrics()
    gate_total = zero_metrics()
    gap_total = zero_metrics()
    by_dataset_gap: dict[str, dict[str, float]] = defaultdict(zero_metrics)
    dataset_counts = Counter(str(row['dataset']) for row in rows)
    accepted_class_counts = Counter()
    false_harm_accepts = 0
    true_rank_accepts = 0
    for row in rows:
        key = (str(row['dataset']), str(row['query_id']))
        direct = {
            metric: float(row['direct_delta'][metric])
            for metric in METRICS
        }
        chosen = chosen_delta(row, accepted=accepted)
        add_metrics(direct_total, direct)
        add_metrics(gate_total, chosen)
        gap = metric_delta(direct, chosen)
        add_metrics(gap_total, gap)
        add_metrics(by_dataset_gap[str(row['dataset'])], gap)
        if key in accepted:
            teacher_class = str(row['teacher_class'])
            accepted_class_counts[teacher_class] += 1
            if teacher_class == 'tail_harm':
                false_harm_accepts += 1
            if teacher_class == 'tail_rank_teacher':
                true_rank_accepts += 1
    min_dataset_gap = {
        metric: min(
            by_dataset_gap[dataset][metric] / count
            for dataset, count in dataset_counts.items()
        )
        for metric in METRICS
    }
    return {
        'accepted_class_counts': dict(accepted_class_counts),
        'accepted_count': len(accepted),
        'direct_delta_mean': mean_metrics(direct_total, len(rows)),
        'false_harm_accept_count': false_harm_accepts,
        'gate_delta_mean': mean_metrics(gate_total, len(rows)),
        'gate_minus_direct_mean': mean_metrics(gap_total, len(rows)),
        'min_dataset_gate_minus_direct': min_dataset_gap,
        'precision_rank_teacher': (
            true_rank_accepts / len(accepted) if accepted else 0.0
        ),
        'recall_rank_teacher': true_rank_accepts / max(
            1,
            sum(row['labels']['rank_teacher'] for row in rows),
        ),
        'row_floor_clean': all(
            value >= -1.0e-12 for value in min_dataset_gap.values()
        ),
        'true_rank_accept_count': true_rank_accepts,
    }


def policy_grid(
    rows: list[dict[str, Any]],
    scores: dict[str, dict[tuple[str, str], float]],
) -> dict[str, Any]:
    policies = {}
    for rank_t in THRESHOLDS:
        for safe_t in THRESHOLDS:
            accepted = set()
            for row in rows:
                key = (str(row['dataset']), str(row['query_id']))
                if scores['rank_teacher'][key] < rank_t:
                    continue
                if scores['no_harm'][key] < safe_t:
                    continue
                accepted.add(key)
            name = f'rank{rank_t:.2f}_noharm{safe_t:.2f}'
            policies[name] = summarize_policy(rows, accepted=accepted)
    clean = {
        name: row
        for name, row in policies.items()
        if row['row_floor_clean'] and row['accepted_count'] > 0
    }
    best_clean = sorted(
        clean.items(),
        key=lambda item: (
            item[1]['gate_minus_direct_mean']['mrr_at_20'],
            item[1]['gate_minus_direct_mean']['ndcg_at_10'],
            item[1]['gate_minus_direct_mean']['map_at_100'],
        ),
        reverse=True,
    )
    best_any = sorted(
        policies.items(),
        key=lambda item: utility(item[1]['gate_minus_direct_mean']),
        reverse=True,
    )
    return {
        'best_any': [{'name': name, **row} for name, row in best_any[:10]],
        'best_clean': [{'name': name, **row} for name, row in best_clean[:10]],
        'policies': policies,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = load_rows(args)
    scores = {
        label: train_lodo_scores(rows, label_name=label)
        for label in ('rank_teacher', 'no_harm')
    }
    aucs = {
        label: auc_for(rows, scores[label], label_name=label)
        for label in scores
    }
    grid = policy_grid(rows, scores)
    return {
        'aucs': aucs,
        'best_any': grid['best_any'],
        'best_clean': grid['best_clean'],
        'label_counts': {
            label: int(sum(row['labels'][label] for row in rows))
            for label in scores
        },
        'policies': grid['policies'],
        'query_count': len(rows),
        'schema': 'm1176_tail_rank_teacher_proxy_v1',
    }


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f'{metrics["candidate_upper_bound"]:+.6f} | '
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f}'
    )


def write_policy_table(
    lines: list[str],
    *,
    title: str,
    rows: list[dict[str, Any]],
) -> None:
    lines.extend([
        '',
        f'## {title}',
        '',
        '| Policy | Clean | Accepted | Precision | Recall | Harm accepts | '
        'dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ])
    for row in rows[:8]:
        lines.append(
            f'| `{row["name"]}` | `{row["row_floor_clean"]}` | '
            f'{row["accepted_count"]} | '
            f'{row["precision_rank_teacher"]:.3f} | '
            f'{row["recall_rank_teacher"]:.3f} | '
            f'{row["false_harm_accept_count"]} | '
            f'{metric_row(row["gate_minus_direct_mean"])} |'
        )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1176 Tail Rank-Teacher Proxy',
        '',
        'M1176 tests whether M1144/M1145 deployable query/native features can',
        'approximate the M1175 oracle `tail_rank_teacher` selector under',
        'leave-one-dataset-out validation.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- label_counts: `{payload["label_counts"]}`',
        f'- aucs: `{payload["aucs"]}`',
        '',
    ]
    write_policy_table(
        lines,
        title='Best Row-Floor-Clean Policies',
        rows=payload['best_clean'],
    )
    if not payload['best_clean']:
        lines.append('')
        lines.append('No non-empty row-floor-clean deployable policy found.')
    write_policy_table(
        lines,
        title='Best Any Policies',
        rows=payload['best_any'],
    )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If LODO AUC and clean policy are weak, the rank-teacher ceiling is not',
        '  recoverable by this selector feature set.',
        '- In that case the next branch should train a rank-distillation objective',
        '  directly with harm penalties instead of adding more selector gates.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'tail_rank_teacher_proxy.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'aucs': payload['aucs'],
        'best_any': payload['best_any'][:3],
        'best_clean': payload['best_clean'][:3],
        'label_counts': payload['label_counts'],
        'query_count': payload['query_count'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
