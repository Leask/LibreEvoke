#!/usr/bin/env python3
"""Audit query-level protected-tail gate headroom for M1143.

This script is intentionally offline over existing M1142 eval JSON files.  It
does not re-query PostgreSQL and does not claim a deployable gate.  Its job is
to answer one narrower question: if a query-level policy could choose between
abstain, protect5, and protect20, is there enough safe headroom to justify a
native feature gate as the next stage?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT_ROOT = Path(
    'runs/m1142_shared15_table_replay_partial_k5000_v1',
)
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1143_protected_tail_query_gate_audit_v1',
)
DEFAULT_DATASETS = (
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
)
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)
EPSILON = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1143 query-level protected-tail gate headroom.',
    )
    parser.add_argument('--input-root', type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def load_eval(root: Path, dataset: str, protect_k: int) -> dict[str, Any]:
    path = root / dataset / f'protect{protect_k}_k5000.json'
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding='utf-8'))


def rows_by_query(payload: dict[str, Any], section: str) -> dict[str, Any]:
    rows = payload[section]['query_rows']
    return {str(row['query_id']): row for row in rows}


def zero_metrics() -> dict[str, float]:
    return {key: 0.0 for key in METRICS}


def metric_delta(
    base_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate_metrics.get(key, 0.0))
        - float(base_metrics.get(key, 0.0))
        for key in METRICS
    }


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for key in METRICS:
        left[key] += float(right[key])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {key: value / count for key, value in total.items()}


def option_score(delta: dict[str, float]) -> tuple[float, float, float, float]:
    return (
        delta['recall_at_100'],
        delta['map_at_100'],
        delta['ndcg_at_10'],
        delta['mrr_at_20'],
    )


def is_safe(delta: dict[str, float], *, require_recall_gain: bool) -> bool:
    guarded = (
        'candidate_upper_bound',
        'map_at_100',
        'ndcg_at_10',
        'mrr_at_20',
    )
    if any(delta[key] < -EPSILON for key in guarded):
        return False
    if require_recall_gain:
        return delta['recall_at_100'] > EPSILON
    return delta['recall_at_100'] >= -EPSILON


def choose_policy(
    options: dict[str, dict[str, float]],
    *,
    require_recall_gain: bool,
) -> str:
    safe = [
        (name, delta)
        for name, delta in options.items()
        if is_safe(delta, require_recall_gain=require_recall_gain)
    ]
    if not safe:
        return 'abstain'
    return max(safe, key=lambda item: option_score(item[1]))[0]


def aggregate_dataset(
    *,
    dataset: str,
    root: Path,
) -> dict[str, Any]:
    protect5 = load_eval(root, dataset, 5)
    protect20 = load_eval(root, dataset, 20)
    base_rows = rows_by_query(protect5, 'baseline')
    p5_rows = rows_by_query(protect5, 'candidate')
    p20_rows = rows_by_query(protect20, 'candidate')
    query_ids = sorted(set(base_rows) & set(p5_rows) & set(p20_rows))
    totals = {
        'fixed5': zero_metrics(),
        'fixed20': zero_metrics(),
        'oracle_safe': zero_metrics(),
        'oracle_recall_gain': zero_metrics(),
    }
    choices = {
        'oracle_safe': {'abstain': 0, 'protect5': 0, 'protect20': 0},
        'oracle_recall_gain': {'abstain': 0, 'protect5': 0, 'protect20': 0},
    }
    query_rows = []
    for query_id in query_ids:
        base_metrics = base_rows[query_id]['metrics']
        fixed5 = metric_delta(base_metrics, p5_rows[query_id]['metrics'])
        fixed20 = metric_delta(base_metrics, p20_rows[query_id]['metrics'])
        options = {
            'abstain': zero_metrics(),
            'protect5': fixed5,
            'protect20': fixed20,
        }
        safe_choice = choose_policy(options, require_recall_gain=False)
        recall_choice = choose_policy(options, require_recall_gain=True)
        add_metrics(totals['fixed5'], fixed5)
        add_metrics(totals['fixed20'], fixed20)
        add_metrics(totals['oracle_safe'], options[safe_choice])
        add_metrics(totals['oracle_recall_gain'], options[recall_choice])
        choices['oracle_safe'][safe_choice] += 1
        choices['oracle_recall_gain'][recall_choice] += 1
        query_rows.append({
            'dataset': dataset,
            'fixed20_delta': fixed20,
            'fixed5_delta': fixed5,
            'oracle_recall_gain_choice': recall_choice,
            'oracle_safe_choice': safe_choice,
            'query_id': query_id,
        })
    aggregates = {
        name: mean_metrics(total, len(query_ids))
        for name, total in totals.items()
    }
    return {
        'choices': choices,
        'dataset': dataset,
        'policies': aggregates,
        'query_count': len(query_ids),
        'query_rows': query_rows,
    }


def macro_rows(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    policy_names = sorted(dataset_rows[0]['policies'])
    macro = {}
    for policy in policy_names:
        total = zero_metrics()
        for row in dataset_rows:
            add_metrics(total, row['policies'][policy])
        macro[policy] = mean_metrics(total, len(dataset_rows))
    return macro


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1143 Query-Level Protected-Tail Gate Audit',
        '',
        'This is an oracle audit over existing M1142 k=5000 eval JSON.  It',
        'does not train or deploy a gate.  It estimates whether a future',
        'query-level gate has enough safe headroom to justify implementation.',
        '',
        '## Macro',
        '',
        '| policy | dCUB | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for policy, metrics in payload['macro'].items():
        lines.append(
            f'| {policy} | '
            f'{metrics["candidate_upper_bound"]:+.6f} | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} |'
        )
    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| dataset | policy | dCUB | dRecall@100 | dMAP@100 | '
        'dNDCG@10 | dMRR@20 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['datasets']:
        for policy, metrics in row['policies'].items():
            lines.append(
                f'| `{row["dataset"]}` | `{policy}` | '
                f'{metrics["candidate_upper_bound"]:+.6f} | '
                f'{metrics["recall_at_100"]:+.6f} | '
                f'{metrics["map_at_100"]:+.6f} | '
                f'{metrics["ndcg_at_10"]:+.6f} | '
                f'{metrics["mrr_at_20"]:+.6f} |'
            )
    lines.extend([
        '',
        '## Oracle Choices',
        '',
        '| dataset | oracle | abstain | protect5 | protect20 |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for row in payload['datasets']:
        for oracle_name, counts in row['choices'].items():
            lines.append(
                f'| `{row["dataset"]}` | `{oracle_name}` | '
                f'{counts["abstain"]} | {counts["protect5"]} | '
                f'{counts["protect20"]} |'
            )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    datasets = parse_csv(args.datasets) or list(DEFAULT_DATASETS)
    args.output_root.mkdir(parents=True, exist_ok=True)
    dataset_rows = [
        aggregate_dataset(dataset=dataset, root=args.input_root)
        for dataset in datasets
    ]
    payload = {
        'datasets': dataset_rows,
        'input_root': str(args.input_root),
        'macro': macro_rows(dataset_rows),
        'schema': 'm1143_protected_tail_query_gate_audit_v1',
    }
    (args.output_root / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
