#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from research_sae_common import write_json
from research_sae_m310_latent_bm25_canary import (
    additive_fusion,
    atom_scores,
    rank,
    source_fusion,
)


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str
    weights: tuple[float, ...] = ()


POLICIES = (
    Policy('lin_latent1_bm250p75_sae1', 'lin', (1.0, 0.75, 1.0)),
    Policy('lin_latent1p25_bm250p75_sae0p5', 'lin', (1.25, 0.75, 0.5)),
    Policy('bm25_plus_latent_binary_bm25_additive_w0p35', 'additive', (0.35,)),
    Policy('bm25_plus_latent_binary_bm25_additive_w0p5', 'additive', (0.5,)),
    Policy('latent_binary_bm25', 'source'),
    Policy('sae', 'source'),
    Policy('bm25', 'source'),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare SciFact query-level ranking movement between two M310 surfaces.',
    )
    parser.add_argument('--old-surface', type=Path, required=True)
    parser.add_argument('--new-surface', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--query-k3', type=float, default=8.0)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def first_surface_file(root: Path) -> Path:
    if root.is_file():
        return root
    path = root / 'posting_surface.jsonl'
    if path.exists():
        return path
    files = sorted(root.glob('*/posting_surface.jsonl'))
    if files:
        return files[0]
    raise FileNotFoundError(f'no posting_surface.jsonl under {root}')


def reciprocal_rank(ranked_doc_ids: Sequence[str], relevant: set[str], cutoff: int) -> float:
    for index, doc_id in enumerate(ranked_doc_ids[:cutoff], start=1):
        if doc_id in relevant:
            return 1.0 / index
    return 0.0


def recall_at(ranked_doc_ids: Sequence[str], relevant: set[str], cutoff: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_doc_ids[:cutoff]) & relevant) / len(relevant)


def average_precision(ranked_doc_ids: Sequence[str], relevant: set[str], cutoff: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for index, doc_id in enumerate(ranked_doc_ids[:cutoff], start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / index
    return total / len(relevant)


def ndcg_at(ranked_doc_ids: Sequence[str], relevant: set[str], cutoff: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for index, doc_id in enumerate(ranked_doc_ids[:cutoff], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal_hits = min(len(relevant), cutoff)
    ideal = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / ideal if ideal > 0.0 else 0.0


def first_relevant_rank(ranked_doc_ids: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant:
            return index
    return None


def summarize_top_false(
    ranked: list[tuple[str, float]],
    relevant: set[str],
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rank_index, (doc_id, score) in enumerate(ranked, start=1):
        if doc_id in relevant:
            continue
        rows.append({'rank': rank_index, 'doc_id': doc_id, 'score': score})
        if len(rows) >= limit:
            break
    return rows


def score_rows(
    row: dict[str, Any],
    *,
    top_k: int,
    k1: float,
    b: float,
    query_k3: float,
) -> dict[str, Any]:
    candidates = row.get('candidates') or []
    relevant = set(str(value) for value in row.get('relevant') or [])
    doc_ids = [str(candidate['doc_id']) for candidate in candidates]
    bm25_scores = [float(candidate.get('bm25_score') or 0.0) for candidate in candidates]
    sae_scores = [float(candidate.get('sae_score') or 0.0) for candidate in candidates]
    latent_scores = atom_scores(
        candidates,
        k1=k1,
        b=b,
        query_k3=query_k3,
        strict=False,
        row_path=str(row.get('query_id') or '<unknown>'),
    )
    latent_binary = latent_scores['latent_binary_bm25']
    base_scores: dict[str, Sequence[float]] = {
        'bm25': bm25_scores,
        'sae': sae_scores,
        'latent_binary_bm25': latent_binary,
    }
    policy_scores: dict[str, Sequence[float]] = dict(base_scores)
    for policy in POLICIES:
        if policy.kind == 'lin':
            latent_weight, bm25_weight, sae_weight = policy.weights
            policy_scores[policy.name] = source_fusion(
                latent=latent_binary,
                bm25=bm25_scores,
                sae=sae_scores,
                latent_weight=latent_weight,
                bm25_weight=bm25_weight,
                sae_weight=sae_weight,
            )
        elif policy.kind == 'additive':
            (weight,) = policy.weights
            policy_scores[policy.name] = additive_fusion(
                primary=latent_binary,
                secondary=bm25_scores,
                weight=weight,
            )

    policies: dict[str, Any] = {}
    for policy in POLICIES:
        scores = policy_scores[policy.name]
        ranked = rank(doc_ids, scores, top_k=top_k)
        ranked_ids = [doc_id for doc_id, _score in ranked]
        positive_ranks = [
            index
            for index, doc_id in enumerate(ranked_ids, start=1)
            if doc_id in relevant
        ]
        policies[policy.name] = {
            'first_relevant_rank': first_relevant_rank(ranked_ids, relevant),
            'positive_ranks': positive_ranks,
            'rr@20': reciprocal_rank(ranked_ids, relevant, 20),
            'ndcg@10': ndcg_at(ranked_ids, relevant, 10),
            'map@100': average_precision(ranked_ids, relevant, 100),
            'recall@100': recall_at(ranked_ids, relevant, 100),
            'top_false': summarize_top_false(ranked, relevant),
        }

    return {
        'query_id': str(row.get('query_id') or ''),
        'query_terms': [str(value) for value in row.get('query_terms') or []],
        'relevant': sorted(relevant),
        'candidate_count': len(candidates),
        'positive_candidate_count': int((row.get('diagnostics') or {}).get('positive_candidate_count') or 0),
        'policies': policies,
    }


def compact_rows(
    path: Path,
    *,
    top_k: int,
    k1: float,
    b: float,
    query_k3: float,
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        summary = score_rows(row, top_k=top_k, k1=k1, b=b, query_k3=query_k3)
        rows[summary['query_id']] = summary
    return rows


def avg(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compare_policy(
    old_rows: dict[str, dict[str, Any]],
    new_rows: dict[str, dict[str, Any]],
    policy: str,
) -> dict[str, Any]:
    query_rows: list[dict[str, Any]] = []
    for query_id in sorted(set(old_rows) & set(new_rows)):
        old = old_rows[query_id]
        new = new_rows[query_id]
        old_policy = old['policies'][policy]
        new_policy = new['policies'][policy]
        old_rank = old_policy['first_relevant_rank']
        new_rank = new_policy['first_relevant_rank']
        rank_delta = None
        if old_rank is not None and new_rank is not None:
            rank_delta = new_rank - old_rank
        query_rows.append({
            'query_id': query_id,
            'query_terms': new['query_terms'],
            'candidate_count_old': old['candidate_count'],
            'candidate_count_new': new['candidate_count'],
            'positive_candidate_count_old': old['positive_candidate_count'],
            'positive_candidate_count_new': new['positive_candidate_count'],
            'old_first_relevant_rank': old_rank,
            'new_first_relevant_rank': new_rank,
            'rank_delta': rank_delta,
            'old': {
                key: old_policy[key]
                for key in ('rr@20', 'ndcg@10', 'map@100', 'recall@100')
            },
            'new': {
                key: new_policy[key]
                for key in ('rr@20', 'ndcg@10', 'map@100', 'recall@100')
            },
            'delta': {
                key: new_policy[key] - old_policy[key]
                for key in ('rr@20', 'ndcg@10', 'map@100', 'recall@100')
            },
            'new_top_false': new_policy['top_false'],
        })

    deltas = [row['rank_delta'] for row in query_rows if row['rank_delta'] is not None]
    metric_names = ('rr@20', 'ndcg@10', 'map@100', 'recall@100')
    summary = {
        'queries': len(query_rows),
        'rank_improved': sum(1 for value in deltas if value < 0),
        'rank_worsened': sum(1 for value in deltas if value > 0),
        'rank_same': sum(1 for value in deltas if value == 0),
        'crossed_into_top10': sum(
            1
            for row in query_rows
            if (row['old_first_relevant_rank'] or 10**9) > 10
            and (row['new_first_relevant_rank'] or 10**9) <= 10
        ),
        'crossed_out_of_top10': sum(
            1
            for row in query_rows
            if (row['old_first_relevant_rank'] or 10**9) <= 10
            and (row['new_first_relevant_rank'] or 10**9) > 10
        ),
        'mean_rank_delta': avg([float(value) for value in deltas]),
        'metric_deltas': {
            metric: avg([row['delta'][metric] for row in query_rows])
            for metric in metric_names
        },
    }
    return {
        'summary': summary,
        'most_improved_rank': sorted(
            [row for row in query_rows if row['rank_delta'] is not None],
            key=lambda row: (row['rank_delta'], row['query_id']),
        )[:20],
        'most_worsened_rank': sorted(
            [row for row in query_rows if row['rank_delta'] is not None],
            key=lambda row: (-(row['rank_delta'] or 0), row['query_id']),
        )[:20],
        'largest_ndcg_gain': sorted(
            query_rows,
            key=lambda row: (-row['delta']['ndcg@10'], row['query_id']),
        )[:20],
        'largest_ndcg_loss': sorted(
            query_rows,
            key=lambda row: (row['delta']['ndcg@10'], row['query_id']),
        )[:20],
    }


def md_table(rows: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        '| query | terms | old_rank | new_rank | rank_delta | d_ndcg@10 | d_rr@20 | d_map@100 | d_recall@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        terms = ' '.join(row['query_terms'])
        lines.append(
            '| {query} | {terms} | {old} | {new} | {rank_delta} | {ndcg:+.6f} | {rr:+.6f} | {ap:+.6f} | {recall:+.6f} |'.format(
                query=row['query_id'],
                terms=terms.replace('|', '/'),
                old=row['old_first_relevant_rank'],
                new=row['new_first_relevant_rank'],
                rank_delta=row['rank_delta'],
                ndcg=row['delta']['ndcg@10'],
                rr=row['delta']['rr@20'],
                ap=row['delta']['map@100'],
                recall=row['delta']['recall@100'],
            ),
        )
    return lines


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M433 SciFact Query Delta Audit',
        '',
        f"- old_surface: `{payload['config']['old_surface']}`",
        f"- new_surface: `{payload['config']['new_surface']}`",
        f"- top_k: `{payload['config']['top_k']}`",
        '',
    ]
    for policy, result in payload['policies'].items():
        summary = result['summary']
        lines.extend([
            f'## {policy}',
            '',
            f"- queries: `{summary['queries']}`",
            f"- rank_improved / worsened / same: `{summary['rank_improved']}` / `{summary['rank_worsened']}` / `{summary['rank_same']}`",
            f"- crossed_into_top10 / out_of_top10: `{summary['crossed_into_top10']}` / `{summary['crossed_out_of_top10']}`",
            f"- mean_rank_delta: `{summary['mean_rank_delta']:.6f}`",
            f"- mean metric deltas: `rr@20={summary['metric_deltas']['rr@20']:+.6f}` `ndcg@10={summary['metric_deltas']['ndcg@10']:+.6f}` `map@100={summary['metric_deltas']['map@100']:+.6f}` `recall@100={summary['metric_deltas']['recall@100']:+.6f}`",
            '',
            '### Most Improved By Rank',
            '',
            *md_table(result['most_improved_rank'][:10]),
            '',
            '### Most Worsened By Rank',
            '',
            *md_table(result['most_worsened_rank'][:10]),
            '',
        ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    old_file = first_surface_file(args.old_surface)
    new_file = first_surface_file(args.new_surface)
    old_rows = compact_rows(
        old_file,
        top_k=args.top_k,
        k1=args.k1,
        b=args.b,
        query_k3=args.query_k3,
    )
    new_rows = compact_rows(
        new_file,
        top_k=args.top_k,
        k1=args.k1,
        b=args.b,
        query_k3=args.query_k3,
    )
    payload = {
        'config': {
            'old_surface': str(old_file),
            'new_surface': str(new_file),
            'top_k': args.top_k,
            'k1': args.k1,
            'b': args.b,
            'query_k3': args.query_k3,
            'old_queries': len(old_rows),
            'new_queries': len(new_rows),
        },
        'policies': {
            policy.name: compare_policy(old_rows, new_rows, policy.name)
            for policy in POLICIES
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_json, payload)
    write_markdown(args.output_md, payload)
    print(json.dumps({
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
        'old_queries': len(old_rows),
        'new_queries': len(new_rows),
        'policy_summaries': {
            policy: result['summary']
            for policy, result in payload['policies'].items()
        },
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
