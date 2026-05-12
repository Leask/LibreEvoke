#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from research_sae_block_max_sim import (
    doc_impacts,
    exact_scores,
    latent_df,
    query_terms,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    write_json,
)


DEFAULT_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Simulate exact impact-ordered SAE threshold traversal.',
    )
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument('--query-active-dims', type=int, default=0)
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--check-interval', type=int, default=64)
    return parser.parse_args()


def build_impact_postings(
    impacts: Sequence[dict[int, float]],
) -> dict[int, list[tuple[int, float]]]:
    postings: dict[int, list[tuple[int, float]]] = {}
    for doc_index, row in enumerate(impacts):
        for dim, impact in row.items():
            postings.setdefault(dim, []).append((doc_index, impact))
    for rows in postings.values():
        rows.sort(key=lambda item: (-item[1], item[0]))
    return postings


def exact_rankings_for_terms(
    *,
    documents: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    impacts: Sequence[dict[int, float]],
    df: dict[int, int],
    max_df: int,
    query_active_dims: int,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    rankings = {}
    for query in query_latents:
        terms = query_terms(
            query,
            df=df,
            max_df=max_df,
            active_dims=query_active_dims,
        )
        scores = exact_scores(terms, impacts)
        rows = sorted(
            (
                (documents[doc_index].record_id, score)
                for doc_index, score in scores.items()
            ),
            key=lambda row: (-row[1], row[0]),
        )
        rankings[query.record_id] = rows[:top_k]
    return rankings


def current_top_docs(
    scores: dict[int, float],
    *,
    documents: Sequence[EmbeddingRecord],
    top_k: int,
) -> list[int]:
    return [
        doc_index
        for doc_index, _score in sorted(
            scores.items(),
            key=lambda row: (-row[1], documents[row[0]].record_id),
        )[:top_k]
    ]


def kth_threshold(
    scores: dict[int, float],
    *,
    documents: Sequence[EmbeddingRecord],
    top_k: int,
) -> float:
    if len(scores) < top_k:
        return 0.0
    rows = sorted(
        scores.items(),
        key=lambda row: (-row[1], documents[row[0]].record_id),
    )
    return rows[top_k - 1][1]


def can_stop_exactly(
    *,
    scores: dict[int, float],
    seen_masks: dict[int, int],
    remaining: Sequence[float],
    documents: Sequence[EmbeddingRecord],
    top_k: int,
) -> tuple[bool, list[int]]:
    if len(scores) < top_k:
        return False, []
    top_docs = current_top_docs(scores, documents=documents, top_k=top_k)
    top_set = set(top_docs)
    threshold = kth_threshold(scores, documents=documents, top_k=top_k)
    unseen_upper = sum(remaining)
    if unseen_upper > threshold:
        return False, top_docs
    for doc_index, score in scores.items():
        if doc_index in top_set:
            continue
        mask = seen_masks.get(doc_index, 0)
        upper = score
        for term_index, value in enumerate(remaining):
            if not (mask & (1 << term_index)):
                upper += value
        if upper > threshold:
            return False, top_docs
    return True, top_docs


def final_rank_top_docs(
    *,
    docs: Sequence[int],
    terms: Sequence[tuple[int, float]],
    documents: Sequence[EmbeddingRecord],
    impacts: Sequence[dict[int, float]],
    top_k: int,
) -> list[tuple[str, float]]:
    rows = []
    for doc_index in docs:
        score = sum(
            query_weight * impacts[doc_index].get(dim, 0.0)
            for dim, query_weight in terms
        )
        if score > 0.0:
            rows.append((documents[doc_index].record_id, score))
    rows.sort(key=lambda row: (-row[1], row[0]))
    return rows[:top_k]


def run_impact_query(
    *,
    query: LatentRecord,
    documents: Sequence[EmbeddingRecord],
    impacts: Sequence[dict[int, float]],
    postings: dict[int, list[tuple[int, float]]],
    df: dict[int, int],
    max_df: int,
    query_active_dims: int,
    top_k: int,
    check_interval: int,
) -> tuple[list[tuple[str, float]], dict[str, Any]]:
    terms = query_terms(
        query,
        df=df,
        max_df=max_df,
        active_dims=query_active_dims,
    )
    lists: list[list[tuple[int, float]]] = []
    for dim, query_weight in terms:
        rows = [
            (doc_index, query_weight * impact)
            for doc_index, impact in postings.get(dim, [])
        ]
        rows = [row for row in rows if row[1] > 0.0]
        rows.sort(key=lambda row: (-row[1], documents[row[0]].record_id))
        if rows:
            lists.append(rows)

    positions = [0] * len(lists)
    remaining = [
        rows[0][1] if rows else 0.0
        for rows in lists
    ]
    scores: dict[int, float] = {}
    seen_masks: dict[int, int] = {}
    postings_touched = 0
    stop_checks = 0
    top_docs: list[int] = []

    while True:
        best_term = -1
        best_score = 0.0
        for term_index, rows in enumerate(lists):
            pos = positions[term_index]
            if pos < len(rows) and rows[pos][1] > best_score:
                best_term = term_index
                best_score = rows[pos][1]
        if best_term < 0:
            top_docs = current_top_docs(
                scores,
                documents=documents,
                top_k=min(top_k, len(scores)),
            )
            break

        doc_index, contribution = lists[best_term][positions[best_term]]
        positions[best_term] += 1
        postings_touched += 1
        scores[doc_index] = scores.get(doc_index, 0.0) + contribution
        seen_masks[doc_index] = seen_masks.get(doc_index, 0) | (1 << best_term)
        pos = positions[best_term]
        remaining[best_term] = (
            lists[best_term][pos][1]
            if pos < len(lists[best_term])
            else 0.0
        )

        if postings_touched % check_interval != 0:
            continue
        stop_checks += 1
        can_stop, top_docs = can_stop_exactly(
            scores=scores,
            seen_masks=seen_masks,
            remaining=remaining,
            documents=documents,
            top_k=top_k,
        )
        if can_stop:
            break

    rows = final_rank_top_docs(
        docs=top_docs,
        terms=terms,
        documents=documents,
        impacts=impacts,
        top_k=top_k,
    )
    return rows, {
        'query_id': query.record_id,
        'query_terms': len(terms),
        'active_terms': len(lists),
        'touched_docs': len(scores),
        'postings_touched': postings_touched,
        'stop_checks': stop_checks,
    }


def simulate_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.work_dir / dataset
    latent_dir = dataset_dir / f'sae_{args.latent_dims}_{args.active_dims}'
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = load_latent_records(latent_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_dir / 'query_latents.jsonl')
    impacts = doc_impacts(doc_latents, score_mode=args.score_mode)
    df = latent_df(doc_latents)
    max_df = max(1, int(len(documents) * args.sae_query_max_df_ratio))
    postings = build_impact_postings(impacts)
    qrels = qrels_from_queries(queries)
    exact = exact_rankings_for_terms(
        documents=documents,
        query_latents=query_latents,
        impacts=impacts,
        df=df,
        max_df=max_df,
        query_active_dims=args.query_active_dims,
        top_k=args.top_k,
    )
    rankings = {}
    traces = []
    for query in query_latents:
        rows, trace = run_impact_query(
            query=query,
            documents=documents,
            impacts=impacts,
            postings=postings,
            df=df,
            max_df=max_df,
            query_active_dims=args.query_active_dims,
            top_k=args.top_k,
            check_interval=args.check_interval,
        )
        rankings[query.record_id] = rows
        exact_ids = [doc_id for doc_id, _score in exact.get(query.record_id, [])]
        trace['exact_match'] = [doc_id for doc_id, _score in rows] == exact_ids
        traces.append(trace)

    def mean(key: str) -> float:
        values = [trace[key] for trace in traces]
        return statistics.fmean(values) if values else 0.0

    posting_count = sum(len(rows) for rows in postings.values())
    return {
        'dataset': dataset,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'postings': posting_count,
        },
        'exact_matches': sum(1 for trace in traces if trace['exact_match']),
        'queries': len(traces),
        'mean_query_terms': mean('query_terms'),
        'mean_active_terms': mean('active_terms'),
        'mean_touched_docs': mean('touched_docs'),
        'mean_touched_doc_fraction': mean('touched_docs') / max(1, len(documents)),
        'mean_postings_touched': mean('postings_touched'),
        'mean_stop_checks': mean('stop_checks'),
        'metrics': evaluate_rankings(rankings, qrels, ks=(20, args.top_k)),
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    top_k = payload['config']['top_k']
    lines = [
        '# SAE Impact-Ordered Threshold Simulation',
        '',
        'This simulates an exact impact-ordered traversal. It pops the highest '
        'remaining SAE contribution first and stops only when no seen or unseen '
        'document can still enter top-k.',
        '',
        f'| Dataset | Exact | Touched docs | Postings touched | Recall@{top_k} |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        lines.append(
            f"| `{dataset}` | {result['exact_matches']}/{result['queries']} | "
            f"{result['mean_touched_doc_fraction']:.3f} | "
            f"{result['mean_postings_touched']:.1f} | "
            f"{result['metrics'][f'recall_at_{top_k}']:.4f} |"
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.query_active_dims < 0:
        raise ValueError('--query-active-dims must be non-negative.')
    if not 0.0 < args.sae_query_max_df_ratio <= 1.0:
        raise ValueError('--sae-query-max-df-ratio must be in (0, 1].')
    if args.check_interval <= 0:
        raise ValueError('--check-interval must be positive.')

    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'work_dir': str(args.work_dir),
            'datasets': args.datasets,
            'latent_dims': args.latent_dims,
            'active_dims': args.active_dims,
            'query_active_dims': args.query_active_dims,
            'sae_query_max_df_ratio': args.sae_query_max_df_ratio,
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'check_interval': args.check_interval,
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] simulating impact-ordered traversal', flush=True)
        payload['results'][dataset] = simulate_dataset(dataset, args)
        write_json(args.output_dir / 'sae_impact_ordered_sim.json', payload)
        render_markdown(payload, args.output_dir / 'sae_impact_ordered_sim.md')
    payload['elapsed_seconds'] = time.perf_counter() - started
    write_json(args.output_dir / 'sae_impact_ordered_sim.json', payload)
    render_markdown(payload, args.output_dir / 'sae_impact_ordered_sim.md')
    print(f'wrote SAE impact-ordered simulation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
