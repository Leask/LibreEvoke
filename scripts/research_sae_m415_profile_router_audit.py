#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


METRICS = ('mrr@20', 'ndcg@10', 'map@100', 'recall@100')
EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit query-level q32/q48 profile routing headroom.',
    )
    parser.add_argument('--baseline-rankings', type=Path, required=True)
    parser.add_argument('--new-rankings', type=Path, required=True)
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


def read_case_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    return {str(row['query_id']) for row in read_jsonl(path)}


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


def ranked(row: dict[str, Any], policy: str) -> list[str]:
    if policy not in row:
        raise KeyError(f'missing policy {policy!r} for query {row.get("query_id")}')
    return [str(doc_id) for doc_id, _score in row[policy]]


def scored(row: dict[str, Any], policy: str) -> list[tuple[str, float]]:
    if policy not in row:
        raise KeyError(f'missing policy {policy!r} for query {row.get("query_id")}')
    return [(str(doc_id), float(score)) for doc_id, score in row[policy]]


def relevant_set(row: dict[str, Any]) -> set[str]:
    return {str(doc_id) for doc_id in row.get('relevant') or []}


def first_positive_rank(ranking: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant:
            return index
    return None


def ranking_metrics(ranking: Sequence[str], relevant: set[str]) -> dict[str, float | int | None]:
    rel_count = max(1, len(relevant))
    rank = first_positive_rank(ranking, relevant)
    mrr20 = 1.0 / rank if rank is not None and rank <= 20 else 0.0

    dcg = 0.0
    for index, doc_id in enumerate(ranking[:10], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(len(relevant), 10) + 1)
    )

    hits = 0.0
    precision_sum = 0.0
    for index, doc_id in enumerate(ranking[:100], start=1):
        if doc_id in relevant:
            hits += 1.0
            precision_sum += hits / index

    return {
        'first_positive_rank': rank,
        'mrr@20': mrr20,
        'ndcg@10': dcg / ideal if ideal > 0.0 else 0.0,
        'map@100': precision_sum / rel_count,
        'recall@100': hits / rel_count,
    }


def objective(metrics: dict[str, Any]) -> float:
    return (
        float(metrics.get('ndcg@10', 0.0))
        + 0.5 * float(metrics.get('map@100', 0.0))
        + 0.25 * float(metrics.get('mrr@20', 0.0))
        + 0.25 * float(metrics.get('recall@100', 0.0))
    )


def average(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {metric: 0.0 for metric in METRICS}
    return {
        metric: sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
        for metric in METRICS
    }


def rank_map(ranking: Sequence[str]) -> dict[str, int]:
    return {doc_id: rank for rank, doc_id in enumerate(ranking, start=1)}


def rank_of(ranking: Sequence[str], doc_id: str | None) -> int | None:
    if doc_id is None:
        return None
    return rank_map(ranking).get(doc_id)


def overlap(left: Sequence[str], right: Sequence[str], k: int) -> float:
    left_set = set(left[:k])
    right_set = set(right[:k])
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / max(1, min(len(left_set), len(right_set)))


def score_margin(row: dict[str, Any], policy: str) -> dict[str, float]:
    ranking = scored(row, policy)
    if not ranking:
        return {'raw': 0.0, 'relative': 0.0}
    top = ranking[0][1]
    second = ranking[1][1] if len(ranking) > 1 else top
    raw = top - second
    return {
        'raw': raw,
        'relative': raw / max(abs(top), EPS),
    }


def quantiles(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    ordered = sorted(float(value) for value in values)
    output: list[float] = []
    for ratio in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        index = min(len(ordered) - 1, max(0, round(ratio * (len(ordered) - 1))))
        output.append(ordered[index])
    return sorted(set(output))


def compare_delta(delta: float) -> str:
    if delta > EPS:
        return 'improved'
    if delta < -EPS:
        return 'worsened'
    return 'tied'


def build_query_rows(
    baseline_rows: dict[str, dict[str, Any]],
    new_rows: dict[str, dict[str, Any]],
    *,
    case_ids: set[str],
    policy: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for query_id in sorted(set(baseline_rows) & set(new_rows)):
        baseline_row = baseline_rows[query_id]
        new_row = new_rows[query_id]
        relevant = relevant_set(baseline_row) or relevant_set(new_row)
        baseline_ranked = ranked(baseline_row, policy)
        new_ranked = ranked(new_row, policy)
        baseline_metrics = ranking_metrics(baseline_ranked, relevant)
        new_metrics = ranking_metrics(new_ranked, relevant)
        baseline_top1 = baseline_ranked[0] if baseline_ranked else None
        new_top1 = new_ranked[0] if new_ranked else None
        new_bm25 = ranked(new_row, 'bm25') if new_row.get('bm25') else []
        new_latent = ranked(new_row, 'latent_bm25') if new_row.get('latent_bm25') else []
        new_fusion = new_ranked
        row = {
            'query_id': query_id,
            'query_text': str(new_row.get('query_text') or baseline_row.get('query_text') or ''),
            'is_case': query_id in case_ids,
            'relevant_count': len(relevant),
            'baseline_metrics': baseline_metrics,
            'new_metrics': new_metrics,
            'delta_new_minus_baseline': {
                metric: float(new_metrics[metric]) - float(baseline_metrics[metric])
                for metric in METRICS
            },
            'feature': {
                'baseline_new_overlap3': overlap(baseline_ranked, new_ranked, 3),
                'baseline_new_overlap10': overlap(baseline_ranked, new_ranked, 10),
                'baseline_new_overlap20': overlap(baseline_ranked, new_ranked, 20),
                'baseline_new_overlap100': overlap(baseline_ranked, new_ranked, 100),
                'baseline_top1_in_new_rank': rank_of(new_ranked, baseline_top1),
                'new_top1_in_baseline_rank': rank_of(baseline_ranked, new_top1),
                'new_bm25_latent_overlap3': overlap(new_bm25, new_latent, 3),
                'new_bm25_latent_overlap10': overlap(new_bm25, new_latent, 10),
                'new_bm25_latent_overlap20': overlap(new_bm25, new_latent, 20),
                'new_fusion_top1_in_bm25_rank': rank_of(new_bm25, new_top1),
                'new_fusion_top1_in_latent_rank': rank_of(new_latent, new_top1),
                'new_margin_relative': score_margin(new_row, policy)['relative'],
                'baseline_margin_relative': score_margin(baseline_row, policy)['relative'],
            },
        }
        rows.append(row)
    return rows


Rule = tuple[str, Callable[[dict[str, Any]], bool]]


def build_rules(rows: Sequence[dict[str, Any]], *, has_cases: bool) -> list[Rule]:
    rules: list[Rule] = [
        ('always_baseline_q32', lambda _row: False),
        ('always_new_q48', lambda _row: True),
        (
            'oracle_by_objective_non_deployable',
            lambda row: objective(row['new_metrics']) > objective(row['baseline_metrics']),
        ),
        (
            'oracle_by_mrr_non_deployable',
            lambda row: float(row['new_metrics']['mrr@20'])
            > float(row['baseline_metrics']['mrr@20']),
        ),
    ]
    if has_cases:
        rules.append(('q48_for_case_ids_else_q32_diagnostic', lambda row: bool(row['is_case'])))

    for k in (1, 3, 5, 10, 20, 50, 100):
        rules.append((
            f'q48_if_new_top1_in_q32_top{k}',
            lambda row, cutoff=k: (
                row['feature']['new_top1_in_baseline_rank'] is not None
                and row['feature']['new_top1_in_baseline_rank'] <= cutoff
            ),
        ))
        rules.append((
            f'q48_if_q32_top1_in_new_top{k}',
            lambda row, cutoff=k: (
                row['feature']['baseline_top1_in_new_rank'] is not None
                and row['feature']['baseline_top1_in_new_rank'] <= cutoff
            ),
        ))

    for feature_name, label in (
        ('baseline_new_overlap3', 'q32_q48_overlap3'),
        ('baseline_new_overlap10', 'q32_q48_overlap10'),
        ('baseline_new_overlap20', 'q32_q48_overlap20'),
        ('new_bm25_latent_overlap3', 'q48_bm25_latent_overlap3'),
        ('new_bm25_latent_overlap10', 'q48_bm25_latent_overlap10'),
        ('new_bm25_latent_overlap20', 'q48_bm25_latent_overlap20'),
    ):
        for threshold in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            suffix = str(threshold).replace('.', 'p')
            rules.append((
                f'q48_if_{label}_ge{suffix}',
                lambda row, key=feature_name, value=threshold: row['feature'][key] >= value,
            ))

    for feature_name, label in (
        ('new_fusion_top1_in_bm25_rank', 'q48_fusion_top1_in_bm25'),
        ('new_fusion_top1_in_latent_rank', 'q48_fusion_top1_in_latent'),
    ):
        for k in (1, 3, 5, 10, 20, 50, 100):
            rules.append((
                f'q48_if_{label}_top{k}',
                lambda row, key=feature_name, cutoff=k: (
                    row['feature'][key] is not None
                    and row['feature'][key] <= cutoff
                ),
            ))

    new_margins = [row['feature']['new_margin_relative'] for row in rows]
    baseline_margins = [row['feature']['baseline_margin_relative'] for row in rows]
    for threshold in quantiles(new_margins):
        suffix = f'{threshold:.6g}'.replace('.', 'p').replace('-', 'm')
        rules.append((
            f'q48_if_new_margin_ge{suffix}',
            lambda row, value=threshold: row['feature']['new_margin_relative'] >= value,
        ))
    for threshold in quantiles(baseline_margins):
        suffix = f'{threshold:.6g}'.replace('.', 'p').replace('-', 'm')
        rules.append((
            f'q48_if_q32_margin_lt{suffix}',
            lambda row, value=threshold: row['feature']['baseline_margin_relative'] < value,
        ))

    return rules


def evaluate_rule(
    rows: Sequence[dict[str, Any]],
    *,
    name: str,
    selector: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    selected_metrics: list[dict[str, Any]] = []
    selected_new = 0
    delta_counts: dict[str, Counter[str]] = {metric: Counter() for metric in METRICS}
    selected_case = 0
    for row in rows:
        use_new = bool(selector(row))
        selected_new += int(use_new)
        selected_case += int(use_new and row['is_case'])
        selected = row['new_metrics'] if use_new else row['baseline_metrics']
        selected_metrics.append(selected)
        for metric in METRICS:
            baseline_value = float(row['baseline_metrics'][metric])
            selected_value = float(selected[metric])
            delta_counts[metric][compare_delta(selected_value - baseline_value)] += 1
    metrics = average(selected_metrics)
    return {
        'policy': name,
        'metrics': metrics,
        'objective': objective(metrics),
        'selected_new_count': selected_new,
        'selected_new_ratio': selected_new / len(rows) if rows else 0.0,
        'selected_case_count': selected_case,
        'delta_vs_baseline_counts': {
            metric: {
                'improved': int(delta_counts[metric]['improved']),
                'tied': int(delta_counts[metric]['tied']),
                'worsened': int(delta_counts[metric]['worsened']),
            }
            for metric in METRICS
        },
    }


def summarize_win_loss(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in METRICS:
        counts = Counter(
            compare_delta(float(row['delta_new_minus_baseline'][metric]))
            for row in rows
        )
        output[metric] = {
            'improved': int(counts['improved']),
            'tied': int(counts['tied']),
            'worsened': int(counts['worsened']),
            'mean_delta': (
                sum(float(row['delta_new_minus_baseline'][metric]) for row in rows)
                / len(rows)
                if rows else 0.0
            ),
        }
    return output


def short_text(text: str, limit: int = 92) -> str:
    clean = ' '.join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 1] + '...'


def build_markdown(payload: dict[str, Any], rows: Sequence[dict[str, Any]], topn: int) -> str:
    top_policies = sorted(
        payload['policy_metrics'],
        key=lambda item: float(item['objective']),
        reverse=True,
    )[:topn]
    baseline = payload['baseline_metrics']
    lines = [
        '# M415 Profile Router Audit',
        '',
        '## Summary',
        '',
        f"- Common queries: {payload['common_query_count']}",
        f"- Policy: `{payload['policy']}`",
        f"- Case ids: {payload['case_count']}",
        '',
        '## Top Routing Policies',
        '',
        '| Policy | Objective | NDCG@10 | MRR@20 | MAP@100 | Recall@100 | q48 selected |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in top_policies:
        metrics = row['metrics']
        lines.append(
            '| '
            + ' | '.join([
                f"`{row['policy']}`",
                f"{row['objective']:.6f}",
                f"{metrics['ndcg@10']:.6f}",
                f"{metrics['mrr@20']:.6f}",
                f"{metrics['map@100']:.6f}",
                f"{metrics['recall@100']:.6f}",
                f"{row['selected_new_ratio']:.3f}",
            ])
            + ' |',
        )
    lines.extend([
        '',
        '## Beat Baseline',
        '',
        '| Policy | Delta objective | Delta NDCG | Delta MRR | Delta MAP | Delta Recall | q48 selected |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    beating = [
        row for row in payload['policy_metrics']
        if (
            float(row['metrics']['ndcg@10']) >= float(baseline['ndcg@10']) - EPS
            and float(row['metrics']['mrr@20']) >= float(baseline['mrr@20']) - EPS
            and float(row['metrics']['map@100']) >= float(baseline['map@100']) - EPS
            and float(row['metrics']['recall@100']) >= float(baseline['recall@100']) - EPS
            and row['policy'] != 'always_baseline_q32'
        )
    ]
    if beating:
        for row in sorted(beating, key=lambda item: float(item['objective']), reverse=True)[:topn]:
            metrics = row['metrics']
            lines.append(
                '| '
                + ' | '.join([
                    f"`{row['policy']}`",
                    f"{row['objective'] - payload['baseline_objective']:+.6f}",
                    f"{metrics['ndcg@10'] - baseline['ndcg@10']:+.6f}",
                    f"{metrics['mrr@20'] - baseline['mrr@20']:+.6f}",
                    f"{metrics['map@100'] - baseline['map@100']:+.6f}",
                    f"{metrics['recall@100'] - baseline['recall@100']:+.6f}",
                    f"{row['selected_new_ratio']:.3f}",
                ])
                + ' |',
            )
    else:
        lines.append('| none |  |  |  |  |  |  |')

    lines.extend([
        '',
        '## New Minus Baseline Query Delta',
        '',
        '| Metric | Improved | Tied | Worsened | Mean Delta |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for metric in METRICS:
        item = payload['new_minus_baseline'][metric]
        lines.append(
            f"| `{metric}` | {item['improved']} | {item['tied']} | "
            f"{item['worsened']} | {item['mean_delta']:.9f} |"
        )

    improved = sorted(
        rows,
        key=lambda row: float(row['delta_new_minus_baseline']['mrr@20']),
        reverse=True,
    )[: min(10, topn)]
    worsened = sorted(
        rows,
        key=lambda row: float(row['delta_new_minus_baseline']['mrr@20']),
    )[: min(10, topn)]
    for title, selected in (('Top Improved', improved), ('Top Worsened', worsened)):
        lines.extend([
            '',
            f'## {title}',
            '',
            '| Query | Delta MRR | Delta NDCG | q32 rank | q48 rank | case | Text |',
            '| --- | ---: | ---: | ---: | ---: | --- | --- |',
        ])
        for row in selected:
            lines.append(
                '| '
                + ' | '.join([
                    f"`{row['query_id']}`",
                    f"{row['delta_new_minus_baseline']['mrr@20']:+.6f}",
                    f"{row['delta_new_minus_baseline']['ndcg@10']:+.6f}",
                    str(row['baseline_metrics']['first_positive_rank']),
                    str(row['new_metrics']['first_positive_rank']),
                    'yes' if row['is_case'] else 'no',
                    short_text(row['query_text']),
                ])
                + ' |',
            )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    baseline_rows = read_rankings(args.baseline_rankings)
    new_rows = read_rankings(args.new_rankings)
    case_ids = read_case_ids(args.cases)
    rows = build_query_rows(
        baseline_rows,
        new_rows,
        case_ids=case_ids,
        policy=args.policy,
    )
    rules = build_rules(rows, has_cases=bool(case_ids))
    policy_metrics = [
        evaluate_rule(rows, name=name, selector=selector)
        for name, selector in rules
    ]
    baseline_metrics = next(
        row['metrics'] for row in policy_metrics
        if row['policy'] == 'always_baseline_q32'
    )
    new_metrics = next(
        row['metrics'] for row in policy_metrics
        if row['policy'] == 'always_new_q48'
    )
    payload = {
        'baseline_metrics': baseline_metrics,
        'baseline_objective': objective(baseline_metrics),
        'case_count': len(case_ids & {row['query_id'] for row in rows}),
        'common_query_count': len(rows),
        'config': {
            'baseline_rankings': str(args.baseline_rankings),
            'cases': str(args.cases) if args.cases else None,
            'new_rankings': str(args.new_rankings),
            'policy': str(args.policy),
        },
        'new_metrics': new_metrics,
        'new_objective': objective(new_metrics),
        'new_minus_baseline': summarize_win_loss(rows),
        'policy': str(args.policy),
        'policy_metrics': sorted(
            policy_metrics,
            key=lambda item: float(item['objective']),
            reverse=True,
        ),
    }
    summary_path = args.output_root / 'm415_profile_router_audit_summary.json'
    rows_path = args.output_root / 'm415_profile_router_audit_rows.jsonl'
    md_path = args.output_root / 'm415_profile_router_audit.md'
    write_json(summary_path, payload)
    write_jsonl(rows_path, rows)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(build_markdown(payload, rows, args.topn), encoding='utf-8')
    print(json.dumps({
        'baseline_metrics': baseline_metrics,
        'best_policy': payload['policy_metrics'][0],
        'new_metrics': new_metrics,
        'output_md': str(md_path),
        'output_rows': str(rows_path),
        'output_summary': str(summary_path),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
