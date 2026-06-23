#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare per-query top-rank gaps from M311/M110 ranking JSONL outputs.',
    )
    parser.add_argument('--ranking-root', type=Path, required=True)
    parser.add_argument('--surface-name', default='m311')
    parser.add_argument(
        '--rankings-filename',
        default='m311_full_corpus_latent_bm25_rankings.jsonl',
    )
    parser.add_argument('--scorer-key', default='bm25_latent_bm25_score_fusion')
    parser.add_argument('--label', action='append', required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--main-label', required=True)
    parser.add_argument('--compare-label', action='append', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--max-examples', type=int, default=25)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rank_of_first_relevant(
    ranking: list[Any],
    relevant: set[str],
) -> tuple[int | None, str | None]:
    for index, pair in enumerate(ranking, start=1):
        if not pair:
            continue
        doc_id = str(pair[0])
        if doc_id in relevant:
            return index, doc_id
    return None, None


def rank_value(rank: int | None) -> float:
    return float(rank) if rank is not None else math.inf


def reciprocal_at(rank: int | None, cutoff: int) -> float:
    if rank is None or rank > cutoff:
        return 0.0
    return 1.0 / float(rank)


def hit_at(rank: int | None, cutoff: int) -> float:
    return 1.0 if rank is not None and rank <= cutoff else 0.0


def query_metrics(row: dict[str, Any], scorer_key: str) -> dict[str, Any]:
    relevant = {str(value) for value in row.get('relevant') or []}
    ranking = row.get(scorer_key)
    if ranking is None:
        raise KeyError(f'missing scorer key {scorer_key!r} for query {row.get("query_id")}')
    rank, doc_id = rank_of_first_relevant(ranking, relevant)
    return {
        'query_id': str(row.get('query_id')),
        'query_text': str(row.get('query_text') or ''),
        'relevant': sorted(relevant),
        'first_relevant_rank': rank,
        'first_relevant_doc_id': doc_id,
        'hit10': hit_at(rank, 10),
        'hit20': hit_at(rank, 20),
        'hit100': hit_at(rank, 100),
        'rr20': reciprocal_at(rank, 20),
        'top5_doc_ids': [str(pair[0]) for pair in ranking[:5]],
        'top20_doc_ids': [str(pair[0]) for pair in ranking[:20]],
    }


def aggregate(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    values = list(rows.values())
    count = len(values)
    finite_ranks = [
        float(row['first_relevant_rank'])
        for row in values
        if row['first_relevant_rank'] is not None
    ]
    return {
        'queries': count,
        'hit10': sum(row['hit10'] for row in values) / count if count else 0.0,
        'hit20': sum(row['hit20'] for row in values) / count if count else 0.0,
        'hit100': sum(row['hit100'] for row in values) / count if count else 0.0,
        'mrr20': sum(row['rr20'] for row in values) / count if count else 0.0,
        'mean_first_relevant_rank_if_found': (
            sum(finite_ranks) / len(finite_ranks) if finite_ranks else None
        ),
        'missing_first_relevant': sum(
            1 for row in values if row['first_relevant_rank'] is None
        ),
    }


def load_surface(args: argparse.Namespace) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    loaded: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for label in args.label:
        loaded[label] = {}
        for dataset in args.dataset:
            path = (
                args.ranking_root
                / label
                / dataset
                / 'eval'
                / args.rankings_filename
            )
            rows = load_jsonl(path)
            by_query: dict[str, dict[str, Any]] = {}
            for row in rows:
                metrics = query_metrics(row, args.scorer_key)
                by_query[metrics['query_id']] = metrics
            loaded[label][dataset] = by_query
    return loaded


def compare_dataset(
    *,
    main_rows: dict[str, dict[str, Any]],
    other_rows: dict[str, dict[str, Any]],
    main_label: str,
    other_label: str,
    max_examples: int,
) -> dict[str, Any]:
    common = sorted(set(main_rows) & set(other_rows))
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    main_better = 0
    other_better = 0
    tied = 0
    top20_to_miss20 = 0
    miss20_to_top20 = 0
    top100_to_miss100 = 0
    miss100_to_top100 = 0
    finite_rank_deltas: list[float] = []

    for query_id in common:
        main = main_rows[query_id]
        other = other_rows[query_id]
        main_rank = main['first_relevant_rank']
        other_rank = other['first_relevant_rank']
        main_value = rank_value(main_rank)
        other_value = rank_value(other_rank)
        if main_value < other_value:
            main_better += 1
        elif other_value < main_value:
            other_better += 1
        else:
            tied += 1
        if other['hit20'] and not main['hit20']:
            top20_to_miss20 += 1
        if main['hit20'] and not other['hit20']:
            miss20_to_top20 += 1
        if other['hit100'] and not main['hit100']:
            top100_to_miss100 += 1
        if main['hit100'] and not other['hit100']:
            miss100_to_top100 += 1
        if math.isfinite(main_value) and math.isfinite(other_value):
            finite_rank_deltas.append(main_value - other_value)

        payload = {
            'query_id': query_id,
            'query_text': main['query_text'],
            'relevant': main['relevant'],
            f'{main_label}_rank': main_rank,
            f'{other_label}_rank': other_rank,
            f'{main_label}_doc': main['first_relevant_doc_id'],
            f'{other_label}_doc': other['first_relevant_doc_id'],
            f'{main_label}_top5': main['top5_doc_ids'],
            f'{other_label}_top5': other['top5_doc_ids'],
            'rank_delta_main_minus_other': (
                None
                if not math.isfinite(main_value) or not math.isfinite(other_value)
                else main_value - other_value
            ),
        }
        if other_value < main_value:
            regressions.append(payload)
        elif main_value < other_value:
            improvements.append(payload)

    def regression_sort_key(row: dict[str, Any]) -> tuple[float, float]:
        main_rank = rank_value(row[f'{main_label}_rank'])
        other_rank = rank_value(row[f'{other_label}_rank'])
        return (main_rank - other_rank, -other_rank)

    def improvement_sort_key(row: dict[str, Any]) -> tuple[float, float]:
        main_rank = rank_value(row[f'{main_label}_rank'])
        other_rank = rank_value(row[f'{other_label}_rank'])
        return (other_rank - main_rank, -main_rank)

    regressions = sorted(regressions, key=regression_sort_key, reverse=True)
    improvements = sorted(improvements, key=improvement_sort_key, reverse=True)
    return {
        'queries_common': len(common),
        'main_better_queries': main_better,
        'compare_better_queries': other_better,
        'tied_queries': tied,
        'compare_top20_to_main_miss20': top20_to_miss20,
        'main_top20_from_compare_miss20': miss20_to_top20,
        'compare_top100_to_main_miss100': top100_to_miss100,
        'main_top100_from_compare_miss100': miss100_to_top100,
        'mean_rank_delta_main_minus_compare_if_both_found': (
            sum(finite_rank_deltas) / len(finite_rank_deltas)
            if finite_rank_deltas
            else None
        ),
        'top_regressions': regressions[:max_examples],
        'top_improvements': improvements[:max_examples],
    }


def render_md(payload: dict[str, Any]) -> str:
    lines = [
        f"# {payload['surface_name']} Top-Rank Gap Audit",
        '',
        '## Aggregate',
        '',
    ]
    for label, by_dataset in payload['aggregate'].items():
        lines.append(f"### {label}")
        lines.append('')
        lines.append('| dataset | queries | hit20 | hit100 | mrr20 | missing |')
        lines.append('|---|---:|---:|---:|---:|---:|')
        for dataset, stats in by_dataset.items():
            lines.append(
                '| {dataset} | {queries} | {hit20:.6f} | {hit100:.6f} | '
                '{mrr20:.6f} | {missing} |'.format(
                    dataset=dataset,
                    queries=stats['queries'],
                    hit20=stats['hit20'],
                    hit100=stats['hit100'],
                    mrr20=stats['mrr20'],
                    missing=stats['missing_first_relevant'],
                ),
            )
        lines.append('')
    lines.extend(['## Comparisons', ''])
    for compare_label, by_dataset in payload['comparisons'].items():
        lines.append(f"### {payload['main_label']} vs {compare_label}")
        lines.append('')
        lines.append(
            '| dataset | main better | compare better | tied | '
            'compare top20 -> main miss20 | compare top100 -> main miss100 |'
        )
        lines.append('|---|---:|---:|---:|---:|---:|')
        for dataset, stats in by_dataset.items():
            lines.append(
                '| {dataset} | {main_better} | {compare_better} | {tied} | '
                '{top20_miss} | {top100_miss} |'.format(
                    dataset=dataset,
                    main_better=stats['main_better_queries'],
                    compare_better=stats['compare_better_queries'],
                    tied=stats['tied_queries'],
                    top20_miss=stats['compare_top20_to_main_miss20'],
                    top100_miss=stats['compare_top100_to_main_miss100'],
                ),
            )
        lines.append('')
        for dataset, stats in by_dataset.items():
            lines.append(f"#### Largest Regressions: {dataset}")
            lines.append('')
            examples = stats['top_regressions'][:5]
            if not examples:
                lines.append('No regressions.')
                lines.append('')
                continue
            lines.append('| query_id | main rank | compare rank | query |')
            lines.append('|---|---:|---:|---|')
            for row in examples:
                query = row['query_text'].replace('|', '\\|')[:160]
                lines.append(
                    f"| {row['query_id']} | {row[payload['main_label'] + '_rank']} | "
                    f"{row[compare_label + '_rank']} | {query} |",
                )
            lines.append('')
    return '\n'.join(lines).rstrip() + '\n'


def main() -> int:
    args = parse_args()
    data = load_surface(args)
    aggregate_payload: dict[str, dict[str, Any]] = {}
    for label, by_dataset in data.items():
        aggregate_payload[label] = {
            dataset: aggregate(rows)
            for dataset, rows in by_dataset.items()
        }
    comparisons: dict[str, dict[str, Any]] = {}
    for compare_label in args.compare_label:
        comparisons[compare_label] = {}
        for dataset in args.dataset:
            comparisons[compare_label][dataset] = compare_dataset(
                main_rows=data[args.main_label][dataset],
                other_rows=data[compare_label][dataset],
                main_label=args.main_label,
                other_label=compare_label,
                max_examples=args.max_examples,
            )
    payload = {
        'surface_name': args.surface_name,
        'ranking_root': str(args.ranking_root),
        'rankings_filename': args.rankings_filename,
        'scorer_key': args.scorer_key,
        'labels': args.label,
        'datasets': args.dataset,
        'main_label': args.main_label,
        'compare_labels': args.compare_label,
        'aggregate': aggregate_payload,
        'comparisons': comparisons,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render_md(payload), encoding='utf-8')
    print(json.dumps({
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
