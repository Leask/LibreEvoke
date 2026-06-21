#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence


METRICS = ('mrr@20', 'ndcg@10', 'map@100', 'recall@100')
EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit query-level full-corpus ranking deltas.',
    )
    parser.add_argument('--teacher-rankings', type=Path)
    parser.add_argument('--baseline-rankings', type=Path, required=True)
    parser.add_argument('--new-rankings', type=Path, required=True)
    parser.add_argument('--reference-rankings', type=Path, action='append', default=[])
    parser.add_argument('--reference-label', action='append', default=[])
    parser.add_argument('--cases', type=Path)
    parser.add_argument('--policy', default='bm25_latent_bm25_score_fusion')
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--topn', type=int, default=30)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_rankings(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        rows[str(row['query_id'])] = row
    return rows


def read_case_ids(path: Path | None) -> tuple[set[str], dict[str, dict[str, Any]]]:
    if path is None:
        return set(), {}
    case_ids: set[str] = set()
    cases: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        query_id = str(row['query_id'])
        case_ids.add(query_id)
        cases[query_id] = row
    return case_ids, cases


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def ranked_doc_ids(row: dict[str, Any], policy: str) -> list[str]:
    if policy not in row:
        raise KeyError(f'missing policy {policy!r} for query {row.get("query_id")}')
    return [str(doc_id) for doc_id, _score in row[policy]]


def relevant_set(row: dict[str, Any]) -> set[str]:
    return {str(doc_id) for doc_id in row.get('relevant', [])}


def first_positive_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return index
    return None


def ranking_metrics(ranked: Sequence[str], relevant: set[str]) -> dict[str, Any]:
    rel_count = max(1, len(relevant))
    rank = first_positive_rank(ranked, relevant)
    mrr20 = 1.0 / rank if rank is not None and rank <= 20 else 0.0

    dcg = 0.0
    for index, doc_id in enumerate(ranked[:10], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(len(relevant), 10) + 1)
    )

    hits_so_far = 0.0
    precision_sum = 0.0
    for index, doc_id in enumerate(ranked[:100], start=1):
        if doc_id in relevant:
            hits_so_far += 1.0
            precision_sum += hits_so_far / index

    return {
        'first_positive_rank': rank,
        'mrr@20': mrr20,
        'ndcg@10': dcg / ideal if ideal > 0.0 else 0.0,
        'map@100': precision_sum / rel_count,
        'recall@100': hits_so_far / rel_count,
    }


def compare_delta(delta: float) -> str:
    if delta > EPS:
        return 'improved'
    if delta < -EPS:
        return 'worsened'
    return 'tied'


def summarize_metric(rows: Sequence[dict[str, Any]], metric: str) -> dict[str, Any]:
    deltas = [float(row['deltas'][metric]) for row in rows]
    counts = Counter(compare_delta(delta) for delta in deltas)
    return {
        'improved': int(counts['improved']),
        'tied': int(counts['tied']),
        'worsened': int(counts['worsened']),
        'mean_delta': sum(deltas) / len(deltas) if deltas else 0.0,
        'sum_delta': sum(deltas),
    }


def average_metrics(rows: Sequence[dict[str, Any]], run_label: str) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: sum(float(row['runs'][run_label][metric]) for row in rows) / len(rows)
        for metric in METRICS
    }


def summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        'query_count': len(rows),
        'baseline_mean': average_metrics(rows, 'baseline'),
        'new_mean': average_metrics(rows, 'new'),
        'delta': {metric: summarize_metric(rows, metric) for metric in METRICS},
    }


def short_text(value: str, limit: int = 96) -> str:
    text = ' '.join(value.split())
    return text if len(text) <= limit else text[: limit - 1] + '...'


def rank_display(rank: int | None) -> str:
    return str(rank) if rank is not None else 'missing'


def metric_row(
    query_id: str,
    *,
    query_text: str,
    relevant: set[str],
    current_gap_case: bool,
    run_rows: dict[str, dict[str, Any]],
    policy: str,
    case_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    runs: dict[str, dict[str, Any]] = {}
    for label, row in run_rows.items():
        ranked = ranked_doc_ids(row, policy)
        runs[label] = ranking_metrics(ranked, relevant)
    deltas = {
        metric: float(runs['new'][metric]) - float(runs['baseline'][metric])
        for metric in METRICS
    }
    rank_delta = None
    baseline_rank = runs['baseline']['first_positive_rank']
    new_rank = runs['new']['first_positive_rank']
    if baseline_rank is not None and new_rank is not None:
        rank_delta = int(new_rank) - int(baseline_rank)
    return {
        'query_id': query_id,
        'query_text': query_text,
        'current_gap_case': current_gap_case,
        'relevant': sorted(relevant),
        'relevant_count': len(relevant),
        'runs': runs,
        'deltas': deltas,
        'first_positive_rank_delta_new_minus_baseline': rank_delta,
        'case_payload': case_payload,
    }


def build_markdown(
    *,
    summary: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    case_rows: Sequence[dict[str, Any]],
    topn: int,
) -> str:
    improved = sorted(rows, key=lambda row: float(row['deltas']['mrr@20']), reverse=True)[:topn]
    worsened = sorted(rows, key=lambda row: float(row['deltas']['mrr@20']))[:topn]

    lines: list[str] = [
        '# M392 Full-Corpus Delta Audit',
        '',
        '## Summary',
        '',
        f"- Policy: `{summary['policy']}`",
        f"- Common queries: {summary['common_query_count']}",
        f"- Current-gap cases in common set: {summary['current_gap_case_count']}",
        '',
        '## Overall Delta',
        '',
        '| Metric | Improved | Tied | Worsened | Mean Delta |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for metric in METRICS:
        item = summary['overall']['delta'][metric]
        lines.append(
            f"| `{metric}` | {item['improved']} | {item['tied']} | "
            f"{item['worsened']} | {item['mean_delta']:.9f} |"
        )

    lines.extend([
        '',
        '## Current-Gap Case Subset',
        '',
        '| Metric | Improved | Tied | Worsened | Mean Delta |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for metric in METRICS:
        item = summary['current_gap_cases']['delta'][metric]
        lines.append(
            f"| `{metric}` | {item['improved']} | {item['tied']} | "
            f"{item['worsened']} | {item['mean_delta']:.9f} |"
        )

    lines.extend([
        '',
        '## Top Improved Queries',
        '',
        '| Query | MRR Delta | NDCG Delta | Baseline Rank | New Rank | Teacher Rank | Text |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in improved:
        lines.append(
            f"| `{row['query_id']}` | {row['deltas']['mrr@20']:.9f} | "
            f"{row['deltas']['ndcg@10']:.9f} | "
            f"{rank_display(row['runs']['baseline']['first_positive_rank'])} | "
            f"{rank_display(row['runs']['new']['first_positive_rank'])} | "
            f"{rank_display(row['runs'].get('teacher', {}).get('first_positive_rank'))} | "
            f"{short_text(row['query_text'])} |"
        )

    lines.extend([
        '',
        '## Top Worsened Queries',
        '',
        '| Query | MRR Delta | NDCG Delta | Baseline Rank | New Rank | Teacher Rank | Text |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in worsened:
        lines.append(
            f"| `{row['query_id']}` | {row['deltas']['mrr@20']:.9f} | "
            f"{row['deltas']['ndcg@10']:.9f} | "
            f"{rank_display(row['runs']['baseline']['first_positive_rank'])} | "
            f"{rank_display(row['runs']['new']['first_positive_rank'])} | "
            f"{rank_display(row['runs'].get('teacher', {}).get('first_positive_rank'))} | "
            f"{short_text(row['query_text'])} |"
        )

    lines.extend([
        '',
        '## Current-Gap Cases',
        '',
        '| Query | Baseline Rank | New Rank | Teacher Rank | MRR Delta | NDCG Delta | Text |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in sorted(case_rows, key=lambda item: item['query_id']):
        lines.append(
            f"| `{row['query_id']}` | "
            f"{rank_display(row['runs']['baseline']['first_positive_rank'])} | "
            f"{rank_display(row['runs']['new']['first_positive_rank'])} | "
            f"{rank_display(row['runs'].get('teacher', {}).get('first_positive_rank'))} | "
            f"{row['deltas']['mrr@20']:.9f} | "
            f"{row['deltas']['ndcg@10']:.9f} | "
            f"{short_text(row['query_text'])} |"
        )
    lines.append('')
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if len(args.reference_rankings) != len(args.reference_label):
        raise ValueError('--reference-rankings and --reference-label counts must match')

    rankings: dict[str, dict[str, dict[str, Any]]] = {
        'baseline': read_rankings(args.baseline_rankings),
        'new': read_rankings(args.new_rankings),
    }
    if args.teacher_rankings is not None:
        rankings['teacher'] = read_rankings(args.teacher_rankings)
    for label, path in zip(args.reference_label, args.reference_rankings):
        if label in rankings:
            raise ValueError(f'duplicate run label: {label}')
        rankings[label] = read_rankings(path)

    common_ids = set.intersection(*(set(rows) for rows in rankings.values()))
    case_ids, case_payloads = read_case_ids(args.cases)

    output_rows: list[dict[str, Any]] = []
    for query_id in sorted(common_ids):
        base_row = rankings['baseline'][query_id]
        relevant = relevant_set(base_row)
        row = metric_row(
            query_id,
            query_text=str(base_row.get('query_text', '')),
            relevant=relevant,
            current_gap_case=query_id in case_ids,
            run_rows={label: rows[query_id] for label, rows in rankings.items()},
            policy=args.policy,
            case_payload=case_payloads.get(query_id),
        )
        output_rows.append(row)

    case_rows = [row for row in output_rows if row['current_gap_case']]
    summary = {
        'policy': args.policy,
        'inputs': {
            'teacher_rankings': str(args.teacher_rankings) if args.teacher_rankings else None,
            'baseline_rankings': str(args.baseline_rankings),
            'new_rankings': str(args.new_rankings),
            'reference_rankings': [str(path) for path in args.reference_rankings],
            'reference_labels': list(args.reference_label),
            'cases': str(args.cases) if args.cases else None,
        },
        'run_labels': list(rankings),
        'query_counts_by_run': {label: len(rows) for label, rows in rankings.items()},
        'common_query_count': len(output_rows),
        'case_query_count': len(case_ids),
        'current_gap_case_count': len(case_rows),
        'missing_case_query_ids': sorted(case_ids - {row['query_id'] for row in case_rows}),
        'overall': summarize_rows(output_rows),
        'current_gap_cases': summarize_rows(case_rows),
        'top_improved_by_mrr20': [
            {
                'query_id': row['query_id'],
                'delta_mrr@20': row['deltas']['mrr@20'],
                'delta_ndcg@10': row['deltas']['ndcg@10'],
                'baseline_rank': row['runs']['baseline']['first_positive_rank'],
                'new_rank': row['runs']['new']['first_positive_rank'],
                'teacher_rank': row['runs'].get('teacher', {}).get('first_positive_rank'),
                'query_text': row['query_text'],
            }
            for row in sorted(output_rows, key=lambda item: item['deltas']['mrr@20'], reverse=True)[
                : args.topn
            ]
        ],
        'top_worsened_by_mrr20': [
            {
                'query_id': row['query_id'],
                'delta_mrr@20': row['deltas']['mrr@20'],
                'delta_ndcg@10': row['deltas']['ndcg@10'],
                'baseline_rank': row['runs']['baseline']['first_positive_rank'],
                'new_rank': row['runs']['new']['first_positive_rank'],
                'teacher_rank': row['runs'].get('teacher', {}).get('first_positive_rank'),
                'query_text': row['query_text'],
            }
            for row in sorted(output_rows, key=lambda item: item['deltas']['mrr@20'])[: args.topn]
        ],
        'current_gap_case_table': [
            {
                'query_id': row['query_id'],
                'baseline_rank': row['runs']['baseline']['first_positive_rank'],
                'new_rank': row['runs']['new']['first_positive_rank'],
                'teacher_rank': row['runs'].get('teacher', {}).get('first_positive_rank'),
                'delta_mrr@20': row['deltas']['mrr@20'],
                'delta_ndcg@10': row['deltas']['ndcg@10'],
                'baseline_mrr@20': row['runs']['baseline']['mrr@20'],
                'new_mrr@20': row['runs']['new']['mrr@20'],
                'teacher_mrr@20': row['runs'].get('teacher', {}).get('mrr@20'),
                'query_text': row['query_text'],
            }
            for row in sorted(case_rows, key=lambda item: item['query_id'])
        ],
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / 'm392_full_corpus_delta_audit_summary.json'
    rows_path = args.output_root / 'm392_full_corpus_delta_audit_rows.jsonl'
    md_path = args.output_root / 'm392_full_corpus_delta_audit.md'
    write_json(summary_path, summary)
    write_jsonl(rows_path, output_rows)
    md_path.write_text(
        build_markdown(summary=summary, rows=output_rows, case_rows=case_rows, topn=args.topn),
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'common_query_count': len(output_rows),
                'current_gap_case_count': len(case_rows),
                'output_root': str(args.output_root),
            },
            sort_keys=True,
        )
    )


if __name__ == '__main__':
    main()
