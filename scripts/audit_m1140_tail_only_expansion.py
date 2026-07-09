#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from audit_m1110_candidate_score_profile_replay import metric_row
from audit_m1111_profile_choice_oracle import aggregate, delta
from audit_m1122_query_tradeoff import load_data
from audit_m1132_atom_score_shape_transform import shaped_scores
from research_sae_common import write_json


METRICS = ('recall_at_100', 'mrr_at_20', 'ndcg_at_10', 'map_at_100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1140 protected top-rank, tail-only expansion replay.',
    )
    parser.add_argument('--base-candidate-glob', required=True)
    parser.add_argument('--base-query-glob', required=True)
    parser.add_argument('--tail-candidate-glob', required=True)
    parser.add_argument('--tail-query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--split', default='heldout')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--base-alpha', type=float, default=0.60)
    parser.add_argument('--base-gamma', type=float, default=1.00)
    parser.add_argument('--tail-alpha', type=float, default=0.50)
    parser.add_argument('--tail-gamma', type=float, default=0.50)
    parser.add_argument('--protect-ks', default='10,20,50,75,90')
    return parser.parse_args()


def parse_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(',') if item.strip()]
    if not values:
        raise ValueError('at least one protect-k is required')
    return sorted(set(values))


def rank_docs(scores: Mapping[str, float]) -> list[str]:
    return [
        doc_id for doc_id, _score in sorted(
            scores.items(),
            key=lambda item: (float(item[1]), item[0]),
            reverse=True,
        )
    ]


def append_unique(out: list[str], docs: Sequence[str], seen: set[str]) -> None:
    for doc_id in docs:
        if doc_id in seen:
            continue
        out.append(doc_id)
        seen.add(doc_id)


def protect_then_tail(query: Mapping[str, Any], protect_k: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    append_unique(out, query['rankings']['base'][:protect_k], seen)
    append_unique(out, query['rankings']['tail'], seen)
    append_unique(out, query['rankings']['base'], seen)
    return out


def load_queries(args: argparse.Namespace) -> list[dict[str, Any]]:
    base_meta, base_candidates = load_data(
        args.base_candidate_glob,
        args.base_query_glob,
    )
    tail_meta, tail_candidates = load_data(
        args.tail_candidate_glob,
        args.tail_query_glob,
    )
    queries: list[dict[str, Any]] = []
    for query_key in sorted(set(base_meta) & set(tail_meta)):
        meta = base_meta[query_key]
        if meta.get('split') != args.split:
            continue
        query = {
            'query_key': query_key,
            'dataset': str(meta['dataset']),
            'meta': meta,
            'labels': {},
            'rankings': {},
        }
        for name, alpha, gamma, rows in (
            (
                'base',
                args.base_alpha,
                args.base_gamma,
                base_candidates.get(query_key, []),
            ),
            (
                'tail',
                args.tail_alpha,
                args.tail_gamma,
                tail_candidates.get(query_key, []),
            ),
        ):
            query['labels'].update({
                str(row['doc_id']): int(row.get('label', 0))
                for row in rows
            })
            scores = shaped_scores(rows, alpha=alpha, gamma=gamma)
            query['rankings'][name] = rank_docs(scores)
        queries.append(query)
    return queries


def evaluate_policy(
    queries: Sequence[Mapping[str, Any]],
    policy: Callable[[Mapping[str, Any]], Sequence[str]],
    *,
    top_k: int,
) -> dict[str, Any]:
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for query in queries:
        by_dataset[str(query['dataset'])].append(
            metric_row(
                policy(query),
                query['labels'],
                relevant_count=int(query['meta'].get('relevant_count', 0)),
                top_k=top_k,
            ),
        )
    by_dataset_metrics = {
        dataset: aggregate(rows)
        for dataset, rows in sorted(by_dataset.items())
    }
    return {
        'macro': aggregate([
            by_dataset_metrics[dataset]
            for dataset in sorted(by_dataset_metrics)
        ]),
        'by_dataset': by_dataset_metrics,
    }


def classify_queries(
    queries: Sequence[Mapping[str, Any]],
    *,
    protect_k: int,
    top_k: int,
) -> dict[str, int]:
    counts = defaultdict(int)
    for query in queries:
        base_metrics = metric_row(
            query['rankings']['base'],
            query['labels'],
            relevant_count=int(query['meta'].get('relevant_count', 0)),
            top_k=top_k,
        )
        policy_metrics = metric_row(
            protect_then_tail(query, protect_k),
            query['labels'],
            relevant_count=int(query['meta'].get('relevant_count', 0)),
            top_k=top_k,
        )
        diff = delta(policy_metrics, base_metrics)
        gain = any(float(diff[metric]) > 1.0e-12 for metric in METRICS)
        loss = any(float(diff[metric]) < -1.0e-12 for metric in METRICS)
        if gain and not loss:
            key = 'clean_gain'
        elif gain and loss:
            key = 'mixed'
        elif loss:
            key = 'damage'
        else:
            key = 'unchanged'
        counts[key] += 1
    return dict(sorted(counts.items()))


def count_protect_underfill(
    queries: Sequence[Mapping[str, Any]],
    protect_k: int,
) -> int:
    return sum(
        1 for query in queries
        if len(query['rankings']['base']) < protect_k
    )


def fmt(metrics: Mapping[str, float]) -> str:
    return (
        f'{metrics["recall_at_100"]:.6f} | '
        f'{metrics["mrr_at_20"]:.6f} | '
        f'{metrics["ndcg_at_10"]:.6f} | '
        f'{metrics["map_at_100"]:.6f}'
    )


def fmt_delta(metrics: Mapping[str, float]) -> str:
    return (
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f}'
    )


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    summary = payload['summary']
    protect_ks = payload['protect_ks']
    lines = [
        '# ii42 M1140 Tail-Only Expansion Replay',
        '',
        '## Objective',
        '',
        (
            'Test a structural rank-composition policy instead of another '
            'gamma, alpha, or selector loop. The policy keeps the base top '
            'ranks fixed and only uses the tail run as an expansion source.'
        ),
        '',
        '## Macro Results',
        '',
        '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
        f'| `base` | {fmt(summary["base"]["macro"])} |',
        f'| `tail` | {fmt(summary["tail"]["macro"])} |',
    ]
    for protect_k in protect_ks:
        name = f'protect{protect_k}_then_tail'
        lines.append(f'| `{name}` | {fmt(summary[name]["macro"])} |')

    lines.extend([
        '',
        '## Delta Versus Base',
        '',
        '| Policy | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
        f'| `tail` | '
        f'{fmt_delta(delta(summary["tail"]["macro"], summary["base"]["macro"]))} |',
    ])
    for protect_k in protect_ks:
        name = f'protect{protect_k}_then_tail'
        lines.append(
            f'| `{name}` | '
            f'{fmt_delta(delta(summary[name]["macro"], summary["base"]["macro"]))} |',
        )

    best_name = payload['selected_policy']
    lines.extend([
        '',
        f'## `{best_name}` Per-Dataset Delta',
        '',
        '| Dataset | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset in sorted(summary['base']['by_dataset']):
        diff = delta(
            summary[best_name]['by_dataset'][dataset],
            summary['base']['by_dataset'][dataset],
        )
        lines.append(f'| `{dataset}` | {fmt_delta(diff)} |')

    lines.extend([
        '',
        '## Query-Level Classes',
        '',
    ])
    for key, value in payload['query_class_counts'].items():
        lines.append(f'- `{key}`: {value}')

    lines.extend([
        '',
        '## Protect Underfill',
        '',
        (
            f'For the selected policy, `{payload["protect_underfill"]}` queries '
            'had fewer base candidates than the protected rank count. In those '
            'cases the tail run fills the missing ranks.'
        ),
        '',
        '## Verdict',
        '',
        (
            'If the selected protected-tail policy improves all macro metrics, '
            'promote it to the next validation route. It should still be '
            'replayed on another split/seed or a native path before becoming a '
            'training target.'
        ),
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    protect_ks = parse_ints(args.protect_ks)
    queries = load_queries(args)
    summary: dict[str, Any] = {
        'base': evaluate_policy(
            queries,
            lambda query: query['rankings']['base'],
            top_k=args.top_k,
        ),
        'tail': evaluate_policy(
            queries,
            lambda query: query['rankings']['tail'],
            top_k=args.top_k,
        ),
    }
    for protect_k in protect_ks:
        summary[f'protect{protect_k}_then_tail'] = evaluate_policy(
            queries,
            lambda query, protect_k=protect_k: protect_then_tail(
                query,
                protect_k,
            ),
            top_k=args.top_k,
        )

    selected_policy = f'protect{protect_ks[0]}_then_tail'
    payload = {
        'base': {
            'alpha': args.base_alpha,
            'gamma': args.base_gamma,
            'candidate_glob': args.base_candidate_glob,
            'query_glob': args.base_query_glob,
        },
        'tail': {
            'alpha': args.tail_alpha,
            'gamma': args.tail_gamma,
            'candidate_glob': args.tail_candidate_glob,
            'query_glob': args.tail_query_glob,
        },
        'split': args.split,
        'top_k': args.top_k,
        'protect_ks': protect_ks,
        'selected_policy': selected_policy,
        'protect_underfill': count_protect_underfill(
            queries,
            protect_ks[0],
        ),
        'query_class_counts': classify_queries(
            queries,
            protect_k=protect_ks[0],
            top_k=args.top_k,
        ),
        'summary': summary,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)


if __name__ == '__main__':
    main()
