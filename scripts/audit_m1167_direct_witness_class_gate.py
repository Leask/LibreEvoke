#!/usr/bin/env python3
"""M1167 deployable class gate for M1166 direct-action witnesses.

M1166 found that M1163-selected protected-tail actions are a typed mixture.
M1167 checks whether clean/no-exit/useful direct actions can be predicted from
query-time M1144/M1145 features under leave-one-dataset-out validation.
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

from audit_m1153_admission_policy_proxy import utility
from audit_m1163_consensus_event_detector import DEFAULT_M1144_ROOT
from audit_m1163_consensus_event_detector import DEFAULT_M1145_ROOT
from audit_m1163_consensus_event_detector import row_map


DEFAULT_M1166_ROOT = Path('runs/m1166_direct_action_witness_teacher_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1167_direct_witness_class_gate_v1')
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
        description='Train LODO class gates for M1166 direct witnesses.',
    )
    parser.add_argument('--m1144-root', type=Path, default=DEFAULT_M1144_ROOT)
    parser.add_argument('--m1145-root', type=Path, default=DEFAULT_M1145_ROOT)
    parser.add_argument('--m1166-root', type=Path, default=DEFAULT_M1166_ROOT)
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


def numeric_dict_values(row: dict[str, Any]) -> list[float]:
    return [float(row[key]) for key in sorted(row)]


def feature_row(
    witness: dict[str, Any],
    *,
    row44: dict[str, Any],
    row45: dict[str, Any],
) -> list[float]:
    action = str(witness['action'])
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
    return {
        'clean_entry': str(row['class']) == 'clean_relevant_entry',
        'no_relevant_exit': float(row['exit_relevant_count']) <= 0.0,
        'useful_direct': utility(row['delta']) > 1.0e-12,
    }


def load_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    payload = load_json(args.m1166_root / 'direct_action_witness_teacher.json')
    rows44 = row_map(args.m1144_root)
    rows45 = row_map(args.m1145_root)
    rows = []
    for row in payload['rows']:
        key = (str(row['dataset']), str(row['query_id']))
        if key not in rows44 or key not in rows45:
            continue
        labels = labels_for(row)
        rows.append({
            **row,
            'features': feature_row(row, row44=rows44[key], row45=rows45[key]),
            'labels': labels,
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
                random_state=1167,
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


def summarize_policy(
    rows: list[dict[str, Any]],
    *,
    accepted: set[tuple[str, str]],
    total_query_count: int,
) -> dict[str, Any]:
    total = zero_metrics()
    by_dataset: dict[str, dict[str, float]] = defaultdict(zero_metrics)
    dataset_counts = Counter(str(row['dataset']) for row in rows)
    class_counts = Counter()
    action_counts = Counter()
    accepted_count = 0
    for row in rows:
        key = (str(row['dataset']), str(row['query_id']))
        if key not in accepted:
            continue
        accepted_count += 1
        class_counts[str(row['class'])] += 1
        action_counts[str(row['action'])] += 1
        add_metrics(total, row['delta'])
        add_metrics(by_dataset[str(row['dataset'])], row['delta'])
    per_dataset = {
        dataset: mean_metrics(by_dataset[dataset], dataset_counts[dataset])
        for dataset in dataset_counts
    }
    min_dataset_delta = {
        metric: min(row[metric] for row in per_dataset.values())
        for metric in METRICS
    }
    return {
        'accepted_count': accepted_count,
        'action_counts': dict(action_counts),
        'class_counts': dict(class_counts),
        'delta_per_all_queries': mean_metrics(total, total_query_count),
        'delta_per_selected_queries': mean_metrics(total, len(rows)),
        'min_dataset_delta': min_dataset_delta,
        'row_floor_clean': all(
            value >= -1.0e-12 for value in min_dataset_delta.values()
        ),
    }


def policy_grid(
    rows: list[dict[str, Any]],
    scores: dict[str, dict[tuple[str, str], float]],
) -> dict[str, Any]:
    total_query_count = 1342
    policies = {}
    for clean_t in THRESHOLDS:
        for no_exit_t in THRESHOLDS:
            for useful_t in (0.10, 0.30, 0.50):
                accepted = set()
                for row in rows:
                    key = (str(row['dataset']), str(row['query_id']))
                    if scores['clean_entry'][key] < clean_t:
                        continue
                    if scores['no_relevant_exit'][key] < no_exit_t:
                        continue
                    if scores['useful_direct'][key] < useful_t:
                        continue
                    accepted.add(key)
                name = (
                    f'clean{clean_t:.2f}_noexit{no_exit_t:.2f}_'
                    f'useful{useful_t:.2f}'
                )
                policies[name] = summarize_policy(
                    rows,
                    accepted=accepted,
                    total_query_count=total_query_count,
                )
    clean = {
        name: row
        for name, row in policies.items()
        if row['row_floor_clean'] and row['accepted_count'] > 0
    }
    best_clean = sorted(
        clean.items(),
        key=lambda item: (
            item[1]['delta_per_all_queries']['recall_at_100'],
            item[1]['delta_per_all_queries']['map_at_100'],
            item[1]['delta_per_all_queries']['ndcg_at_10'],
        ),
        reverse=True,
    )
    return {
        'best_clean': [
            {'name': name, **row}
            for name, row in best_clean[:10]
        ],
        'policies': policies,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = load_rows(args)
    scores = {
        label: train_lodo_scores(rows, label_name=label)
        for label in ('clean_entry', 'no_relevant_exit', 'useful_direct')
    }
    aucs = {
        label: auc_for(rows, scores[label], label_name=label)
        for label in scores
    }
    grid = policy_grid(rows, scores)
    return {
        'aucs': aucs,
        'label_counts': {
            label: int(sum(row['labels'][label] for row in rows))
            for label in scores
        },
        'policies': grid['policies'],
        'best_clean': grid['best_clean'],
        'query_count': len(rows),
        'schema': 'm1167_direct_witness_class_gate_v1',
    }


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f'{metrics["candidate_upper_bound"]:+.6f} | '
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f}'
    )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1167 Direct Witness Class Gate',
        '',
        'M1167 trains leave-one-dataset-out logistic class gates on M1166',
        'direct-action witness rows using only M1144/M1145 query-time features.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- label_counts: `{payload["label_counts"]}`',
        f'- aucs: `{payload["aucs"]}`',
        '',
        '## Best Row-Floor-Clean Policies',
        '',
        '| Policy | Accepted | Classes | Actions | dCUB | dRecall | dMAP | '
        'dNDCG | dMRR |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['best_clean']:
        lines.append(
            f'| `{row["name"]}` | {row["accepted_count"]} | '
            f'`{row["class_counts"]}` | `{row["action_counts"]}` | '
            f'{metric_row(row["delta_per_all_queries"])} |'
        )
    if not payload['best_clean']:
        lines.append('| none | 0 | `{}` | `{}` | +0.000000 | +0.000000 | '
                     '+0.000000 | +0.000000 | +0.000000 |')
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- High clean/no-exit AUC would support a deployable teacher gate.',
        '- Weak AUC means the next generated-atom teacher must remain guarded by',
        '  native replay and cannot rely on a blind query-time classifier.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'direct_witness_class_gate.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'aucs': payload['aucs'],
        'best_clean': payload['best_clean'][:3],
        'label_counts': payload['label_counts'],
        'query_count': payload['query_count'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
