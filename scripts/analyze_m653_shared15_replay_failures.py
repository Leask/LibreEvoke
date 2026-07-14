#!/usr/bin/env python3
"""Analyze why the M653 shared15 replay failed the dense-equivalence gate."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


DEFAULT_REPLAY_ROOT = Path(
    'runs/m653_dense_boundary_compiler_shared15_replay_v1/'
    'm653_dense_boundary_compiler_id432_shared15_replay',
)
DEFAULT_REPORT = Path('docs/research-reports/m0600-m0699/ii42-m653-shared15-replay-failure-analysis.md')


METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_10',
    'dense_overlap_at_50',
    'dense_overlap_at_100',
    'dense_overlap_at_256',
    'dense_top100_rank_corr',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
    'source_boundary_error',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Analyze M653 shared15 replay failure distribution.',
    )
    parser.add_argument('--replay-root', type=Path, default=DEFAULT_REPLAY_ROOT)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def load_query_rows(path: Path) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in iter_jsonl(path):
        key = (str(row['dataset']), str(row['query_id']))
        grouped[key][str(row['source'])] = row
    return dict(grouped)


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def summarize_pairs(
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_dataset: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )
    query_deltas = []
    for (dataset, query_id), sources in sorted(grouped.items()):
        p1 = sources.get('p1_native')
        m653 = sources.get('m653_dense_boundary')
        if not p1 or not m653:
            continue
        row = {'dataset': dataset, 'query_id': query_id}
        for metric in METRICS:
            delta = float(m653.get(metric, 0.0) - p1.get(metric, 0.0))
            row[f'd_{metric}'] = delta
            per_dataset[dataset][f'd_{metric}'].append(delta)
        query_deltas.append(row)

    dataset_rows = []
    for dataset, values in sorted(per_dataset.items()):
        d_o256 = values['d_dense_overlap_at_256']
        d_o100 = values['d_dense_overlap_at_100']
        d_recall = values['d_recall_at_100']
        dataset_rows.append({
            'dataset': dataset,
            'queries': len(d_o256),
            'mean_d_o100': mean(d_o100),
            'mean_d_o256': mean(d_o256),
            'mean_d_recall_at_100': mean(d_recall),
            'mean_d_map_at_100': mean(values['d_map_at_100']),
            'mean_d_ndcg_at_10': mean(values['d_ndcg_at_10']),
            'mean_d_mrr_at_20': mean(values['d_mrr_at_20']),
            'o256_negative_queries': int(sum(1 for value in d_o256 if value < 0)),
            'o256_positive_queries': int(sum(1 for value in d_o256 if value > 0)),
            'o256_zero_queries': int(sum(1 for value in d_o256 if value == 0)),
            'o100_positive_o256_negative_queries': int(sum(
                1 for o100, o256 in zip(d_o100, d_o256, strict=True)
                if o100 > 0 and o256 < 0
            )),
            'recall_positive_o256_negative_queries': int(sum(
                1 for recall, o256 in zip(d_recall, d_o256, strict=True)
                if recall > 0 and o256 < 0
            )),
        })

    macro = {
        'queries': len(query_deltas),
        'mean_d_o100': mean([row['d_dense_overlap_at_100'] for row in query_deltas]),
        'mean_d_o256': mean([row['d_dense_overlap_at_256'] for row in query_deltas]),
        'mean_d_recall_at_100': mean([row['d_recall_at_100'] for row in query_deltas]),
        'mean_d_map_at_100': mean([row['d_map_at_100'] for row in query_deltas]),
        'mean_d_ndcg_at_10': mean([row['d_ndcg_at_10'] for row in query_deltas]),
        'mean_d_mrr_at_20': mean([row['d_mrr_at_20'] for row in query_deltas]),
        'o256_negative_queries': int(sum(
            1 for row in query_deltas
            if row['d_dense_overlap_at_256'] < 0
        )),
        'o256_positive_queries': int(sum(
            1 for row in query_deltas
            if row['d_dense_overlap_at_256'] > 0
        )),
        'o256_zero_queries': int(sum(
            1 for row in query_deltas
            if row['d_dense_overlap_at_256'] == 0
        )),
        'o100_positive_o256_negative_queries': int(sum(
            1 for row in query_deltas
            if (
                row['d_dense_overlap_at_100'] > 0
                and row['d_dense_overlap_at_256'] < 0
            )
        )),
        'recall_positive_o256_negative_queries': int(sum(
            1 for row in query_deltas
            if (
                row['d_recall_at_100'] > 0
                and row['d_dense_overlap_at_256'] < 0
            )
        )),
    }
    worst_o256 = sorted(
        query_deltas,
        key=lambda row: row['d_dense_overlap_at_256'],
    )[:20]
    best_recall = sorted(
        query_deltas,
        key=lambda row: row['d_recall_at_100'],
        reverse=True,
    )[:20]
    return {
        'macro': macro,
        'per_dataset': dataset_rows,
        'worst_o256_queries': worst_o256,
        'best_recall_queries': best_recall,
    }, query_deltas


def render_report(path: Path, *, payload: dict[str, Any]) -> None:
    macro = payload['macro']
    lines = [
        '# M653 Shared15 Replay Failure Analysis',
        '',
        'This report analyzes the full shared15 replay of the M653-E id432',
        'query-side compiler.  It uses only replay query rows and compares',
        '`m653_dense_boundary` against the frozen `p1_native` baseline.',
        '',
        '## Macro Signal',
        '',
        '| Queries | dO@100 | dO@256 | dR@100 | dMAP@100 | dNDCG@10 | '
        'dMRR@20 | O256- queries | O256+ queries |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| {macro['queries']} | {macro['mean_d_o100']:+.8f} | "
            f"{macro['mean_d_o256']:+.8f} | "
            f"{macro['mean_d_recall_at_100']:+.8f} | "
            f"{macro['mean_d_map_at_100']:+.8f} | "
            f"{macro['mean_d_ndcg_at_10']:+.8f} | "
            f"{macro['mean_d_mrr_at_20']:+.8f} | "
            f"{macro['o256_negative_queries']} | "
            f"{macro['o256_positive_queries']} |"
        ),
        '',
        '## Per Dataset Delta',
        '',
        '| Dataset | Q | dO@100 | dO@256 | dR@100 | dMAP@100 | dNDCG@10 | '
        'O256- | O256+ | O100+ and O256- | R100+ and O256- |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for row in payload['per_dataset']:
        lines.append(
            f"| `{row['dataset']}` | {row['queries']} | "
            f"{row['mean_d_o100']:+.8f} | {row['mean_d_o256']:+.8f} | "
            f"{row['mean_d_recall_at_100']:+.8f} | "
            f"{row['mean_d_map_at_100']:+.8f} | "
            f"{row['mean_d_ndcg_at_10']:+.8f} | "
            f"{row['o256_negative_queries']} | "
            f"{row['o256_positive_queries']} | "
            f"{row['o100_positive_o256_negative_queries']} | "
            f"{row['recall_positive_o256_negative_queries']} |"
        )
    lines.extend([
        '',
        '## Worst O@256 Queries',
        '',
        '| Dataset | Query | dO@100 | dO@256 | dR@100 | dMAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['worst_o256_queries'][:10]:
        lines.append(
            f"| `{row['dataset']}` | `{row['query_id']}` | "
            f"{row['d_dense_overlap_at_100']:+.6f} | "
            f"{row['d_dense_overlap_at_256']:+.6f} | "
            f"{row['d_recall_at_100']:+.6f} | "
            f"{row['d_map_at_100']:+.6f} |"
        )
    lines.extend([
        '',
        '## Conclusion',
        '',
        conclusion(payload),
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def conclusion(payload: dict[str, Any]) -> str:
    macro = payload['macro']
    return (
        'The failure is a tail-preservation failure, not a support failure.  '
        f"Across {macro['queries']} replayed queries, O@100 moved "
        f"{macro['mean_d_o100']:+.8f} and Recall@100 moved "
        f"{macro['mean_d_recall_at_100']:+.8f}, but O@256 moved "
        f"{macro['mean_d_o256']:+.8f}.  The next experiment should keep the "
        'same frozen-doc/query-side setup but add an explicit top256/listwise '
        'tail-preservation selection guard before increasing capacity.  If that '
        'cannot preserve O@256 while keeping the small Recall/O@100 gains, the '
        'current boundary-only objective is too underconstrained for first-stage '
        'promotion.'
    )


def main() -> int:
    args = parse_args()
    query_rows = (
        args.replay_root
        / f'{args.replay_root.name}_query_rows.jsonl'
    )
    grouped = load_query_rows(query_rows)
    payload, _query_deltas = summarize_pairs(grouped)
    payload['input_query_rows'] = str(query_rows)
    output_json = args.replay_root / 'm653_shared15_failure_analysis.json'
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_report(args.report, payload=payload)
    render_report(
        args.replay_root / 'm653_shared15_failure_analysis.md',
        payload=payload,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
