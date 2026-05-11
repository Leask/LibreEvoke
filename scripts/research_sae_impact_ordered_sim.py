#!/usr/bin/env python3

from __future__ import annotations

import argparse
import heapq
import statistics
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import (
    LatentRecord,
    compute_idf,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    sparse_rankings,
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
        description='Simulate impact-ordered SAE postings traversal.',
    )
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--stop-scale',
        type=float,
        default=1.0,
        help=(
            'Stop when the global unseen impact bound is below '
            'threshold * stop_scale. This is an approximate MaxScore-style '
            'candidate generator, not an exact WAND implementation.'
        ),
    )
    return parser.parse_args()


def build_postings(
    doc_latents: Sequence[LatentRecord],
    *,
    score_mode: str,
) -> dict[int, list[tuple[int, float]]]:
    idf = compute_idf(doc_latents)
    postings: dict[int, list[tuple[int, float]]] = {}
    for doc_index, row in enumerate(doc_latents):
        norm = row.norm or 1.0
        for dim, weight in zip(row.dimensions, row.weights):
            impact = weight
            if score_mode in {'normalized_idf_dot', 'normalized_dot'}:
                impact = impact / norm
            if score_mode in {'idf_dot', 'normalized_idf_dot'}:
                impact *= idf.get(dim, 1.0)
            elif score_mode not in {'dot', 'normalized_dot'}:
                raise ValueError(f'Unsupported score mode: {score_mode}')
            if impact > 0.0:
                postings.setdefault(dim, []).append((doc_index, impact))
    for rows in postings.values():
        rows.sort(key=lambda item: (-item[1], item[0]))
    return postings


def impact_ordered_query(
    query: LatentRecord,
    *,
    doc_ids: Sequence[str],
    postings: dict[int, list[tuple[int, float]]],
    top_k: int,
    stop_scale: float,
) -> tuple[list[tuple[str, float]], dict[str, Any]]:
    term_lists = []
    for dim, query_weight in zip(query.dimensions, query.weights):
        rows = [
            (doc_index, query_weight * impact)
            for doc_index, impact in postings.get(dim, [])
            if query_weight * impact > 0.0
        ]
        if rows:
            term_lists.append(rows)

    heap: list[tuple[float, int, int, int, float]] = []
    next_impacts = []
    for term_index, rows in enumerate(term_lists):
        doc_index, impact = rows[0]
        next_impacts.append(float(impact))
        heapq.heappush(heap, (-impact, term_index, 0, doc_index, impact))

    scores: dict[int, float] = {}
    postings_touched = 0
    threshold = 0.0
    while heap:
        unseen_bound = sum(next_impacts)
        if len(scores) >= top_k and unseen_bound <= threshold * stop_scale:
            break

        _, term_index, offset, doc_index, impact = heapq.heappop(heap)
        if next_impacts[term_index] == impact:
            next_impacts[term_index] = 0.0
        scores[doc_index] = scores.get(doc_index, 0.0) + impact
        postings_touched += 1

        next_offset = offset + 1
        rows = term_lists[term_index]
        if next_offset < len(rows):
            next_doc, next_impact = rows[next_offset]
            next_impacts[term_index] = float(next_impact)
            heapq.heappush(
                heap,
                (-next_impact, term_index, next_offset, next_doc, next_impact),
            )

        if len(scores) >= top_k:
            threshold = sorted(scores.values(), reverse=True)[top_k - 1]

    ranking = sorted(
        ((doc_ids[index], score) for index, score in scores.items()),
        key=lambda item: (-item[1], item[0]),
    )[:top_k]
    return ranking, {
        'postings_touched': postings_touched,
        'candidate_docs': len(scores),
        'query_terms': len(term_lists),
        'total_query_postings': sum(len(rows) for rows in term_lists),
    }


def topk_overlap(
    left: dict[str, list[tuple[str, float]]],
    right: dict[str, list[tuple[str, float]]],
    *,
    top_k: int,
) -> float:
    overlaps = []
    for query_id, rows in left.items():
        left_ids = {doc_id for doc_id, _ in rows[:top_k]}
        right_ids = {doc_id for doc_id, _ in right.get(query_id, [])[:top_k]}
        denom = max(1, min(len(left_ids), len(right_ids), top_k))
        overlaps.append(len(left_ids & right_ids) / denom)
    return statistics.fmean(overlaps) if overlaps else 0.0


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.work_dir / dataset
    latent_dir = dataset_dir / f'sae_{args.latent_dims}_{args.active_dims}'
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = load_latent_records(latent_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_dir / 'query_latents.jsonl')
    doc_ids = [row.record_id for row in documents]
    qrels = qrels_from_queries(queries)
    postings = build_postings(doc_latents, score_mode=args.score_mode)
    exact = sparse_rankings(
        doc_latents,
        query_latents,
        top_k=args.top_k,
        score_mode=args.score_mode,
    )

    rankings = {}
    traces = []
    for query in query_latents:
        rows, trace = impact_ordered_query(
            query,
            doc_ids=doc_ids,
            postings=postings,
            top_k=args.top_k,
            stop_scale=args.stop_scale,
        )
        rankings[query.record_id] = rows
        traces.append(trace)

    def mean(key: str) -> float:
        values = [trace[key] for trace in traces]
        return statistics.fmean(values) if values else 0.0

    return {
        'dataset': dataset,
        'documents': len(documents),
        'queries': len(queries),
        'metrics': evaluate_rankings(rankings, qrels, ks=(20, args.top_k)),
        'exact_metrics': evaluate_rankings(exact, qrels, ks=(20, args.top_k)),
        'topk_overlap': topk_overlap(exact, rankings, top_k=args.top_k),
        'mean_postings_touched': mean('postings_touched'),
        'mean_total_query_postings': mean('total_query_postings'),
        'mean_candidate_docs': mean('candidate_docs'),
        'mean_query_terms': mean('query_terms'),
        'postings_touched_ratio': (
            mean('postings_touched') / max(1.0, mean('total_query_postings'))
        ),
        'candidate_doc_ratio': mean('candidate_docs') / max(1, len(documents)),
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    top_k = payload['config']['top_k']
    lines = [
        '# SAE Impact-Ordered Simulation',
        '',
        'This is an approximate MaxScore-style candidate-generation simulator. '
        'It traverses SAE postings by impact and stops when a global unseen '
        'impact bound drops below the current top-k threshold.',
        '',
        f'| Dataset | Recall@{top_k} | Exact Recall@{top_k} | MRR@20 | '
        'Top-k overlap | Postings touched | Touch ratio | Candidate docs |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        lines.append(
            f"| `{dataset}` | "
            f"{result['metrics'][f'recall_at_{top_k}']:.4f} | "
            f"{result['exact_metrics'][f'recall_at_{top_k}']:.4f} | "
            f"{result['metrics']['mrr_at_20']:.4f} | "
            f"{result['topk_overlap']:.4f} | "
            f"{result['mean_postings_touched']:.1f} | "
            f"{result['postings_touched_ratio']:.3f} | "
            f"{result['candidate_doc_ratio']:.3f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.stop_scale <= 0.0:
        raise ValueError('--stop-scale must be positive.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'config': {
            'work_dir': str(args.work_dir),
            'datasets': args.datasets,
            'latent_dims': args.latent_dims,
            'active_dims': args.active_dims,
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'stop_scale': args.stop_scale,
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] simulating impact-ordered traversal', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        write_json(args.output_dir / 'impact_ordered_sim.json', payload)
        render_markdown(payload, args.output_dir / 'impact_ordered_sim.md')
    print(f'wrote impact-ordered simulation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
