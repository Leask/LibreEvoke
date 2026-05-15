#!/usr/bin/env python3

from __future__ import annotations

import argparse
import heapq
import time
from pathlib import Path
from typing import Any, NamedTuple

from research_sae_block_max_sql_sidecar import build_artifact
from research_sae_common import (
    load_embedding_records,
    load_latent_records,
    write_json,
)
from research_sae_packed_microblock_benchmark import (
    DEFAULT_DATASETS,
    dataset_paths,
)


class Posting(NamedTuple):
    impact: float
    doc_ord: int


class QueryResult(NamedTuple):
    doc_ords: list[int]
    elapsed: float
    entry_visits: int
    unique_docs: int
    exact_score_terms: int
    max_frontier: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate impact-ordered SAE sparse threshold skipping.',
    )
    parser.add_argument(
        '--data-root',
        type=Path,
        default=Path('/Volumes/Betty/Tmp/psql_bm25s_sae_quality_matrix'),
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('results/sae/phase46/impact-ordered-skip'),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--layout', default='sae_overlap_greedy')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--query-active-dims', type=int, default=0)
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--signature-dims', type=int, default=4)
    parser.add_argument('--simhash-bits', type=int, default=16)
    parser.add_argument('--tree-min-balance', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_doc_maps(artifact) -> tuple[dict[int, str], dict[int, dict[int, float]]]:
    doc_id_by_ord = {
        int(doc_ord): document_id
        for _run_id, doc_ord, _doc_index, document_id, _block_id in (
            artifact.doc_table
        )
    }
    impacts_by_doc: dict[int, dict[int, float]] = {}
    for (
        _run_id,
        global_dim_id,
        _block_id,
        doc_ord,
        impact,
        _posting_ord,
    ) in artifact.impact_postings:
        impacts_by_doc.setdefault(int(doc_ord), {})[int(global_dim_id)] = float(
            impact,
        )
    return doc_id_by_ord, impacts_by_doc


def build_postings_by_dim(artifact) -> dict[int, list[Posting]]:
    postings: dict[int, list[Posting]] = {}
    for (
        _run_id,
        global_dim_id,
        _block_id,
        doc_ord,
        impact,
        _posting_ord,
    ) in artifact.impact_postings:
        postings.setdefault(int(global_dim_id), []).append(
            Posting(float(impact), int(doc_ord)),
        )
    for rows in postings.values():
        rows.sort(key=lambda item: (-item.impact, item.doc_ord))
    return postings


def query_dims_by_id(artifact) -> dict[str, list[tuple[int, float]]]:
    rows_by_query: dict[str, list[tuple[int, float]]] = {}
    for _run_id, query_id, global_dim_id, query_weight in (
        artifact.query_dimensions
    ):
        rows_by_query.setdefault(query_id, []).append(
            (int(global_dim_id), float(query_weight)),
        )
    return {
        query_id: sorted(rows)
        for query_id, rows in rows_by_query.items()
    }


def exact_doc_score(
    *,
    doc_ord: int,
    query_dims: list[tuple[int, float]],
    impacts_by_doc: dict[int, dict[int, float]],
) -> float:
    doc_impacts = impacts_by_doc.get(doc_ord, {})
    return sum(
        query_weight * doc_impacts.get(global_dim_id, 0.0)
        for global_dim_id, query_weight in query_dims
    )


def impact_ordered_query(
    *,
    query_dims: list[tuple[int, float]],
    postings_by_dim: dict[int, list[Posting]],
    impacts_by_doc: dict[int, dict[int, float]],
    top_k: int,
) -> QueryResult:
    started = time.perf_counter()
    active_dims: list[tuple[int, float, list[Posting]]] = []
    for global_dim_id, query_weight in query_dims:
        if query_weight <= 0.0:
            continue
        postings = postings_by_dim.get(global_dim_id, [])
        if postings:
            active_dims.append((global_dim_id, query_weight, postings))

    pointers = [0] * len(active_dims)
    heads = [
        query_weight * postings[0].impact
        for _global_dim_id, query_weight, postings in active_dims
    ]
    frontier = sum(heads)
    heap = [
        (-head, index)
        for index, head in enumerate(heads)
        if head > 0.0
    ]
    heapq.heapify(heap)

    seen_scores: dict[int, float] = {}
    top_heap: list[float] = []
    entry_visits = 0
    max_frontier = frontier
    threshold = float('-inf')
    while heap:
        if len(top_heap) >= top_k:
            threshold = top_heap[0]
            if frontier < threshold:
                break

        neg_head, dim_index = heapq.heappop(heap)
        head = -neg_head
        if head != heads[dim_index]:
            continue
        _global_dim_id, query_weight, postings = active_dims[dim_index]
        pointer = pointers[dim_index]
        if pointer >= len(postings):
            continue

        posting = postings[pointer]
        contribution = query_weight * posting.impact
        entry_visits += 1
        if posting.doc_ord not in seen_scores:
            exact_score = exact_doc_score(
                doc_ord=posting.doc_ord,
                query_dims=query_dims,
                impacts_by_doc=impacts_by_doc,
            )
            seen_scores[posting.doc_ord] = exact_score
            if exact_score > 0.0:
                if len(top_heap) < top_k:
                    heapq.heappush(top_heap, exact_score)
                elif exact_score > top_heap[0]:
                    heapq.heapreplace(top_heap, exact_score)

        pointers[dim_index] = pointer + 1
        next_head = (
            query_weight * postings[pointer + 1].impact
            if pointer + 1 < len(postings)
            else 0.0
        )
        frontier += next_head - contribution
        heads[dim_index] = next_head
        max_frontier = max(max_frontier, frontier)
        if next_head > 0.0:
            heapq.heappush(heap, (-next_head, dim_index))

    ordered = sorted(
        (
            (score, doc_ord)
            for doc_ord, score in seen_scores.items()
            if score > 0.0
        ),
        key=lambda item: (-item[0], item[1]),
    )[:top_k]
    return QueryResult(
        doc_ords=[doc_ord for _score, doc_ord in ordered],
        elapsed=time.perf_counter() - started,
        entry_visits=entry_visits,
        unique_docs=len(seen_scores),
        exact_score_terms=len(seen_scores) * len(query_dims),
        max_frontier=max_frontier,
    )


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    paths = dataset_paths(
        data_root=args.data_root,
        dataset=dataset,
        run_name=args.run_name,
    )
    documents = load_embedding_records(paths['documents'])
    queries = load_embedding_records(paths['queries'])
    doc_latents = load_latent_records(paths['doc_latents'])
    query_latents = load_latent_records(paths['query_latents'])
    artifact = build_artifact(
        run_id=dataset,
        documents=documents,
        queries=queries,
        doc_latents=doc_latents,
        query_latents=query_latents,
        score_mode=args.score_mode,
        layout_name=args.layout,
        block_size=1,
        query_active_dims=args.query_active_dims,
        sae_query_max_df_ratio=args.sae_query_max_df_ratio,
        signature_dims=args.signature_dims,
        simhash_bits=args.simhash_bits,
        tree_min_balance=args.tree_min_balance,
        seed=args.seed,
        top_k=args.top_k,
    )
    doc_id_by_ord, impacts_by_doc = build_doc_maps(artifact)
    postings_by_dim = build_postings_by_dim(artifact)
    dims_by_query = query_dims_by_id(artifact)

    query_ids = list(artifact.expected_rankings)
    if args.max_queries > 0:
        query_ids = query_ids[:args.max_queries]

    exact_matches = 0
    query_ms: list[float] = []
    entry_visits: list[float] = []
    unique_docs: list[float] = []
    exact_score_terms: list[float] = []
    max_frontiers: list[float] = []
    doc_bound_visits: list[float] = []
    for query_id in query_ids:
        result = impact_ordered_query(
            query_dims=dims_by_query.get(query_id, []),
            postings_by_dim=postings_by_dim,
            impacts_by_doc=impacts_by_doc,
            top_k=args.top_k,
        )
        actual_ids = [doc_id_by_ord[doc_ord] for doc_ord in result.doc_ords]
        expected_ids = [
            document_id
            for document_id, _score in artifact.expected_rankings[query_id]
        ]
        if actual_ids != expected_ids:
            raise AssertionError(
                f'{dataset} impact-ordered mismatch for {query_id}: '
                f'expected={expected_ids[:5]} actual={actual_ids[:5]}'
            )
        exact_matches += 1
        query_ms.append(result.elapsed * 1000.0)
        entry_visits.append(float(result.entry_visits))
        unique_docs.append(float(result.unique_docs))
        exact_score_terms.append(float(result.exact_score_terms))
        max_frontiers.append(result.max_frontier)
        doc_bound_visits.append(
            float(
                sum(
                    len(postings_by_dim.get(global_dim_id, []))
                    for global_dim_id, _weight in dims_by_query.get(query_id, [])
                )
            )
        )

    return {
        'dataset': dataset,
        'documents': len(documents),
        'queries': len(query_ids),
        'exact_matches': exact_matches,
        'index': artifact.stats,
        'mean_query_ms': mean(query_ms),
        'mean_entry_visits': mean(entry_visits),
        'mean_unique_docs': mean(unique_docs),
        'mean_exact_score_terms': mean(exact_score_terms),
        'mean_doc_bound_visits': mean(doc_bound_visits),
        'mean_visit_ratio': (
            mean(entry_visits) / mean(doc_bound_visits)
            if mean(doc_bound_visits) > 0.0
            else 0.0
        ),
        'mean_max_frontier': mean(max_frontiers),
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Phase 4.6 Impact-Ordered Skip Simulation',
        '',
        'This read-only simulation evaluates a threshold algorithm over '
        'impact-ordered SAE postings. It uses exact random-access scoring for '
        'each first-seen document and stops when the residual frontier cannot '
        'beat visible top-k.',
        '',
        '| Dataset | Exact | Query ms | Entry visits | Doc-bound visits | '
        'Visit ratio | Unique docs | Exact score terms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['datasets'].values():
        lines.append(
            f"| `{row['dataset']}` | "
            f"{row['exact_matches']}/{row['queries']} | "
            f"{row['mean_query_ms']:.3f} | "
            f"{row['mean_entry_visits']:.2f} | "
            f"{row['mean_doc_bound_visits']:.2f} | "
            f"{row['mean_visit_ratio']:.3f} | "
            f"{row['mean_unique_docs']:.2f} | "
            f"{row['mean_exact_score_terms']:.2f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- A ratio below 1.0 means impact-ordered sorted access visited fewer '
        'postings than the flat doc-bound range scan.',
        '- `unique_docs` and `exact_score_terms` are the cost of the current '
        'random-access exact scoring assumption.',
        '- If entry visits fall but unique docs remain near corpus size, the '
        'next native design needs row-wise doc payloads or deferred exact '
        'scoring to make the algorithm practical.',
    ])
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'run_name': args.run_name,
            'top_k': args.top_k,
            'layout': args.layout,
            'score_mode': args.score_mode,
            'query_active_dims': args.query_active_dims,
            'sae_query_max_df_ratio': args.sae_query_max_df_ratio,
            'max_queries': args.max_queries,
        },
        'datasets': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] impact-ordered skip simulation', flush=True)
        payload['datasets'][dataset] = run_dataset(dataset, args)
        write_json(args.output_dir / 'impact_ordered_skip.json', payload)
        render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote impact-ordered skip simulation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
