#!/usr/bin/env python3
"""M1171 deployable gate for tail_full surface routing.

M1170 showed that tail_full can improve ranking metrics over direct protected
tail on selected queries, with tiny aggregate Recall loss.  M1171 tests whether
that tail-vs-direct decision can be learned from query-time M1144/M1145
features under leave-one-dataset-out validation.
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


DEFAULT_M1170_ROOT = Path('runs/m1170_selected_tail_surface_router_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1171_tail_surface_gate_v1')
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
        description='Train LODO tail-vs-direct surface gates.',
    )
    parser.add_argument('--m1144-root', type=Path, default=DEFAULT_M1144_ROOT)
    parser.add_argument('--m1145-root', type=Path, default=DEFAULT_M1145_ROOT)
    parser.add_argument('--m1170-root', type=Path, default=DEFAULT_M1170_ROOT)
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


def metric_delta(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {
        metric: float(right[metric]) - float(left[metric])
        for metric in METRICS
    }


def utility(delta: dict[str, float]) -> float:
    return (
        float(delta['recall_at_100'])
        + float(delta['map_at_100'])
        + float(delta['ndcg_at_10'])
        + float(delta['mrr_at_20'])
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
    gap = row['tail_minus_direct']
    rank_gain = (
        float(gap['map_at_100'])
        + float(gap['ndcg_at_10'])
        + float(gap['mrr_at_20'])
    )
    return {
        'tail_better': utility(gap) > 1.0e-12,
        'tail_rank_gain': rank_gain > 1.0e-12,
        'tail_safe': (
            float(gap['candidate_upper_bound']) >= -1.0e-12
            and float(gap['recall_at_100']) >= -1.0e-12
        ),
    }


def load_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, int]]:
    payload = load_json(args.m1170_root / 'selected_tail_surface_router.json')
    rows44 = row_map(args.m1144_root)
    rows45 = row_map(args.m1145_root)
    dataset_counts = Counter(dataset for dataset, _query_id in rows44)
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
    return rows, dict(dataset_counts)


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
                random_state=1171,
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
    dataset_counts: dict[str, int],
    accepted: set[tuple[str, str]],
) -> dict[str, Any]:
    direct_total = zero_metrics()
    gate_total = zero_metrics()
    gap_total = zero_metrics()
    by_dataset_gap: dict[str, dict[str, float]] = defaultdict(zero_metrics)
    class_counts = Counter()
    for row in rows:
        key = (str(row['dataset']), str(row['query_id']))
        add_metrics(direct_total, row['direct_delta'])
        if key in accepted:
            chosen = row['tail_delta']
            class_counts[str(row['class'])] += 1
        else:
            chosen = row['direct_delta']
        add_metrics(gate_total, chosen)
        gap = metric_delta(row['direct_delta'], chosen)
        add_metrics(gap_total, gap)
        add_metrics(by_dataset_gap[str(row['dataset'])], gap)
    total_query_count = sum(dataset_counts.values())
    min_dataset_gap = {
        metric: min(
            by_dataset_gap[dataset][metric] / count
            for dataset, count in dataset_counts.items()
        )
        for metric in METRICS
    }
    return {
        'accepted_count': len(accepted),
        'accepted_class_counts': dict(class_counts),
        'direct_delta_per_all_queries': mean_metrics(
            direct_total,
            total_query_count,
        ),
        'gate_delta_per_all_queries': mean_metrics(
            gate_total,
            total_query_count,
        ),
        'gate_minus_direct_per_all_queries': mean_metrics(
            gap_total,
            total_query_count,
        ),
        'min_dataset_gate_minus_direct': min_dataset_gap,
        'row_floor_clean': all(value >= -1.0e-12
                               for value in min_dataset_gap.values()),
    }


def policy_grid(
    rows: list[dict[str, Any]],
    dataset_counts: dict[str, int],
    scores: dict[str, dict[tuple[str, str], float]],
) -> dict[str, Any]:
    policies = {}
    for better_t in THRESHOLDS:
        for safe_t in THRESHOLDS:
            for rank_t in (0.10, 0.30, 0.50, 0.70):
                accepted = set()
                for row in rows:
                    key = (str(row['dataset']), str(row['query_id']))
                    if scores['tail_better'][key] < better_t:
                        continue
                    if scores['tail_safe'][key] < safe_t:
                        continue
                    if scores['tail_rank_gain'][key] < rank_t:
                        continue
                    accepted.add(key)
                name = (
                    f'better{better_t:.2f}_safe{safe_t:.2f}_'
                    f'rank{rank_t:.2f}'
                )
                policies[name] = summarize_policy(
                    rows,
                    dataset_counts,
                    accepted,
                )
    clean = {
        name: row
        for name, row in policies.items()
        if row['row_floor_clean'] and row['accepted_count'] > 0
    }
    best_clean = sorted(
        clean.items(),
        key=lambda item: (
            item[1]['gate_minus_direct_per_all_queries']['mrr_at_20'],
            item[1]['gate_minus_direct_per_all_queries']['ndcg_at_10'],
            item[1]['gate_minus_direct_per_all_queries']['map_at_100'],
            item[1]['gate_minus_direct_per_all_queries']['recall_at_100'],
        ),
        reverse=True,
    )
    best_any = sorted(
        policies.items(),
        key=lambda item: utility(item[1]['gate_minus_direct_per_all_queries']),
        reverse=True,
    )
    return {
        'best_any': [{'name': name, **row} for name, row in best_any[:10]],
        'best_clean': [{'name': name, **row} for name, row in best_clean[:10]],
        'policies': policies,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows, dataset_counts = load_rows(args)
    scores = {
        label: train_lodo_scores(rows, label_name=label)
        for label in ('tail_better', 'tail_rank_gain', 'tail_safe')
    }
    aucs = {
        label: auc_for(rows, scores[label], label_name=label)
        for label in scores
    }
    grid = policy_grid(rows, dataset_counts, scores)
    return {
        'aucs': aucs,
        'best_any': grid['best_any'],
        'best_clean': grid['best_clean'],
        'dataset_counts': dataset_counts,
        'label_counts': {
            label: int(sum(row['labels'][label] for row in rows))
            for label in scores
        },
        'policies': grid['policies'],
        'query_count': len(rows),
        'schema': 'm1171_tail_surface_gate_v1',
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
        '# M1171 Tail Surface Gate',
        '',
        'M1171 trains leave-one-dataset-out gates to choose tail_full instead',
        'of direct_protect for M1170 selected queries.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- label_counts: `{payload["label_counts"]}`',
        f'- aucs: `{payload["aucs"]}`',
        '',
        '## Best Row-Floor-Clean Policies',
        '',
        '| Policy | Accepted | Classes | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['best_clean']:
        lines.append(
            f'| `{row["name"]}` | {row["accepted_count"]} | '
            f'`{row["accepted_class_counts"]}` | '
            f'{metric_row(row["gate_minus_direct_per_all_queries"])} |'
        )
    if not payload['best_clean']:
        lines.append('| none | 0 | `{}` | +0.000000 | +0.000000 | '
                     '+0.000000 | +0.000000 | +0.000000 |')
    lines.extend([
        '',
        '## Best Any Policies',
        '',
        '| Policy | Clean | Accepted | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['best_any'][:5]:
        lines.append(
            f'| `{row["name"]}` | `{row["row_floor_clean"]}` | '
            f'{row["accepted_count"]} | '
            f'{metric_row(row["gate_minus_direct_per_all_queries"])} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- A clean positive policy means the surface-router branch is deployable.',
        '- If only non-clean policies improve, tail_full is useful but requires',
        '  a stronger guard than current query-time features.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'tail_surface_gate.json').write_text(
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
