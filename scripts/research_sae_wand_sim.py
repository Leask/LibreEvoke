#!/usr/bin/env python3

from __future__ import annotations

import argparse
import bisect
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from research_sae_block_max_sim import (
    build_layout,
    doc_impacts,
    exact_scores,
    latent_df,
    parse_str_list,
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


@dataclass
class TermCursor:
    dim: int
    upper_bound: float
    doc_ords: list[int]
    impacts: list[float]
    pos: int = 0

    def exhausted(self) -> bool:
        return self.pos >= len(self.doc_ords)

    def current_doc(self) -> int:
        return self.doc_ords[self.pos]

    def current_score(self) -> float:
        return self.impacts[self.pos]

    def advance_to(self, target: int) -> int:
        old = self.pos
        self.pos = bisect.bisect_left(self.doc_ords, target, lo=self.pos)
        return self.pos - old


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Simulate exact SAE WAND traversal over sparse postings.',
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
    parser.add_argument('--layouts', default='sae_tree,simhash,natural')
    parser.add_argument('--signature-dims', type=int, default=4)
    parser.add_argument('--simhash-bits', type=int, default=16)
    parser.add_argument('--tree-min-balance', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def better_score_row(
    left: tuple[int, float],
    right: tuple[int, float],
    document_ids_by_ord: Sequence[str],
) -> bool:
    if left[1] != right[1]:
        return left[1] > right[1]
    return document_ids_by_ord[left[0]] < document_ids_by_ord[right[0]]


def sorted_score_rows(
    rows: Sequence[tuple[int, float]],
    document_ids_by_ord: Sequence[str],
) -> list[tuple[int, float]]:
    return sorted(
        rows,
        key=lambda row: (-row[1], document_ids_by_ord[row[0]]),
    )


def topk_threshold(
    top_rows: Sequence[tuple[int, float]],
    *,
    top_k: int,
    document_ids_by_ord: Sequence[str],
) -> float:
    if len(top_rows) < top_k:
        return 0.0
    worst = sorted_score_rows(top_rows, document_ids_by_ord)[-1]
    return worst[1]


def consider_topk(
    top_rows: list[tuple[int, float]],
    candidate: tuple[int, float],
    *,
    top_k: int,
    document_ids_by_ord: Sequence[str],
) -> None:
    if candidate[1] <= 0.0:
        return
    if len(top_rows) < top_k:
        top_rows.append(candidate)
        return
    ordered = sorted_score_rows(top_rows, document_ids_by_ord)
    worst = ordered[-1]
    if better_score_row(candidate, worst, document_ids_by_ord):
        top_rows.remove(worst)
        top_rows.append(candidate)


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


def build_postings(
    *,
    impacts: Sequence[dict[int, float]],
    doc_index_to_ord: dict[int, int],
) -> dict[int, list[tuple[int, float]]]:
    postings: dict[int, list[tuple[int, float]]] = {}
    for doc_index, row in enumerate(impacts):
        doc_ord = doc_index_to_ord[doc_index]
        for dim, impact in row.items():
            postings.setdefault(dim, []).append((doc_ord, impact))
    for rows in postings.values():
        rows.sort(key=lambda item: item[0])
    return postings


def make_term_cursors(
    *,
    terms: Sequence[tuple[int, float]],
    postings: dict[int, list[tuple[int, float]]],
) -> list[TermCursor]:
    cursors = []
    for dim, query_weight in terms:
        rows = postings.get(dim, [])
        if not rows:
            continue
        doc_ords = [doc_ord for doc_ord, _impact in rows]
        scores = [query_weight * impact for _doc_ord, impact in rows]
        upper = max(scores) if scores else 0.0
        if upper > 0.0:
            cursors.append(
                TermCursor(
                    dim=dim,
                    upper_bound=upper,
                    doc_ords=doc_ords,
                    impacts=scores,
                )
            )
    return cursors


def run_wand_query(
    *,
    query: LatentRecord,
    postings: dict[int, list[tuple[int, float]]],
    df: dict[int, int],
    max_df: int,
    query_active_dims: int,
    document_ids_by_ord: Sequence[str],
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[str, Any]]:
    terms = query_terms(
        query,
        df=df,
        max_df=max_df,
        active_dims=query_active_dims,
    )
    cursors = make_term_cursors(terms=terms, postings=postings)
    top_rows: list[tuple[int, float]] = []
    scored_docs = 0
    pivot_iterations = 0
    pointer_advances = 0
    postings_touched = 0

    while cursors:
        cursors = [cursor for cursor in cursors if not cursor.exhausted()]
        if not cursors:
            break
        cursors.sort(key=lambda cursor: cursor.current_doc())
        threshold = topk_threshold(
            top_rows,
            top_k=top_k,
            document_ids_by_ord=document_ids_by_ord,
        )
        upper_sum = 0.0
        pivot_pos = -1
        for index, cursor in enumerate(cursors):
            upper_sum += cursor.upper_bound
            if len(top_rows) < top_k or upper_sum >= threshold:
                pivot_pos = index
                break
        if pivot_pos < 0:
            break

        pivot_iterations += 1
        pivot_doc = cursors[pivot_pos].current_doc()
        min_doc = cursors[0].current_doc()
        if min_doc != pivot_doc:
            for cursor in cursors[:pivot_pos]:
                pointer_advances += cursor.advance_to(pivot_doc)
            continue

        score = 0.0
        for cursor in cursors:
            if cursor.exhausted():
                continue
            if cursor.current_doc() == pivot_doc:
                score += cursor.current_score()
                cursor.pos += 1
                postings_touched += 1
        scored_docs += 1
        consider_topk(
            top_rows,
            (pivot_doc, score),
            top_k=top_k,
            document_ids_by_ord=document_ids_by_ord,
        )

    rows = [
        (document_ids_by_ord[doc_ord], score)
        for doc_ord, score in sorted_score_rows(top_rows, document_ids_by_ord)
    ]
    return rows, {
        'query_id': query.record_id,
        'query_terms': len(terms),
        'active_terms': len(make_term_cursors(terms=terms, postings=postings)),
        'scored_docs': scored_docs,
        'pivot_iterations': pivot_iterations,
        'pointer_advances': pointer_advances,
        'postings_touched': postings_touched,
    }


def estimate_memory_bytes(
    *,
    documents: int,
    dimensions: int,
    postings: int,
) -> dict[str, int]:
    return {
        'wand_doc_postings_bytes': postings * 8 + dimensions * 16 + documents * 8,
        'blockmax_size1_bytes': postings * 48 + documents * 20,
    }


def simulate_prebuilt_layout(
    *,
    documents: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    impacts: Sequence[dict[int, float]],
    df: dict[int, int],
    max_df: int,
    query_active_dims: int,
    layout,
    top_k: int,
) -> dict[str, Any]:
    doc_index_to_ord = {
        doc_index: doc_ord
        for doc_ord, doc_index in enumerate(layout.doc_order)
    }
    document_ids_by_ord = [
        documents[doc_index].record_id
        for doc_index in layout.doc_order
    ]
    postings = build_postings(
        impacts=impacts,
        doc_index_to_ord=doc_index_to_ord,
    )
    exact = exact_rankings_for_terms(
        documents=documents,
        query_latents=query_latents,
        impacts=impacts,
        df=df,
        max_df=max_df,
        query_active_dims=query_active_dims,
        top_k=top_k,
    )
    rankings = {}
    traces = []
    for query in query_latents:
        rows, trace = run_wand_query(
            query=query,
            postings=postings,
            df=df,
            max_df=max_df,
            query_active_dims=query_active_dims,
            document_ids_by_ord=document_ids_by_ord,
            top_k=top_k,
        )
        rankings[query.record_id] = rows
        exact_ids = [doc_id for doc_id, _score in exact.get(query.record_id, [])]
        trace['exact_match'] = [doc_id for doc_id, _score in rows] == exact_ids
        traces.append(trace)

    def mean(key: str) -> float:
        values = [trace[key] for trace in traces]
        return statistics.fmean(values) if values else 0.0

    posting_count = sum(len(rows) for rows in postings.values())
    memory = estimate_memory_bytes(
        documents=len(documents),
        dimensions=len(postings),
        postings=posting_count,
    )
    return {
        'layout': layout.name,
        'queries': len(query_latents),
        'exact_matches': sum(1 for trace in traces if trace['exact_match']),
        'mean_query_terms': mean('query_terms'),
        'mean_active_terms': mean('active_terms'),
        'mean_scored_docs': mean('scored_docs'),
        'mean_scored_doc_fraction': mean('scored_docs') / max(1, len(documents)),
        'mean_pivot_iterations': mean('pivot_iterations'),
        'mean_pointer_advances': mean('pointer_advances'),
        'mean_postings_touched': mean('postings_touched'),
        'rankings': rankings,
        'memory': memory,
        'posting_count': posting_count,
    }


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.work_dir / dataset
    latent_dir = dataset_dir / f'sae_{args.latent_dims}_{args.active_dims}'
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = load_latent_records(latent_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_dir / 'query_latents.jsonl')
    impacts = doc_impacts(doc_latents, score_mode=args.score_mode)
    df = latent_df(doc_latents)
    max_df = max(1, int(len(documents) * args.sae_query_max_df_ratio))
    qrels = qrels_from_queries(queries)
    runs = []
    for layout_name in parse_str_list(args.layouts):
        layout = build_layout(
            name=layout_name,
            documents=documents,
            doc_latents=doc_latents,
            block_size=1,
            seed=args.seed,
            signature_dims=args.signature_dims,
            simhash_bits=args.simhash_bits,
            tree_min_balance=args.tree_min_balance,
        )
        run = simulate_prebuilt_layout(
            documents=documents,
            query_latents=query_latents,
            impacts=impacts,
            df=df,
            max_df=max_df,
            query_active_dims=args.query_active_dims,
            layout=layout,
            top_k=args.top_k,
        )
        run['metrics'] = evaluate_rankings(
            run['rankings'],
            qrels,
            ks=(20, args.top_k),
        )
        del run['rankings']
        runs.append(run)

    exact_runs = [
        row for row in runs
        if row['exact_matches'] == row['queries']
    ]
    best_pool = exact_runs or runs
    best = min(
        best_pool,
        key=lambda row: (
            row['mean_scored_doc_fraction'],
            row['mean_pointer_advances'],
        ),
    )
    return {
        'dataset': dataset,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(values) for values in qrels.values()),
        },
        'runs': runs,
        'best_by_scored_docs': best,
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    top_k = payload['config']['top_k']
    lines = [
        '# SAE WAND Simulation',
        '',
        'This simulates exact document-level WAND over SAE sparse postings. '
        'It is the physical alternative to using `block_size=1` block-max '
        'metadata.',
        '',
        '## Dataset Summary',
        '',
        f'| Dataset | Best layout | Exact | Scored docs | Advances | '
        f'Recall@{top_k} | WAND bytes | Block-1 bytes |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        best = result['best_by_scored_docs']
        memory = best['memory']
        lines.append(
            f"| `{dataset}` | `{best['layout']}` | "
            f"{best['exact_matches']}/{best['queries']} | "
            f"{best['mean_scored_doc_fraction']:.3f} | "
            f"{best['mean_pointer_advances']:.1f} | "
            f"{best['metrics'][f'recall_at_{top_k}']:.4f} | "
            f"{memory['wand_doc_postings_bytes']} | "
            f"{memory['blockmax_size1_bytes']} |"
        )

    lines.extend([
        '',
        '## All Runs',
        '',
        f'| Dataset | Layout | Exact | Scored docs | Pivots | Advances | '
        f'Postings touched | Recall@{top_k} |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, result in payload['results'].items():
        for run in result['runs']:
            lines.append(
                f"| `{dataset}` | `{run['layout']}` | "
                f"{run['exact_matches']}/{run['queries']} | "
                f"{run['mean_scored_doc_fraction']:.3f} | "
                f"{run['mean_pivot_iterations']:.1f} | "
                f"{run['mean_pointer_advances']:.1f} | "
                f"{run['mean_postings_touched']:.1f} | "
                f"{run['metrics'][f'recall_at_{top_k}']:.4f} |"
            )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.query_active_dims < 0:
        raise ValueError('--query-active-dims must be non-negative.')
    if not 0.0 < args.sae_query_max_df_ratio <= 1.0:
        raise ValueError('--sae-query-max-df-ratio must be in (0, 1].')

    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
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
            'layouts': parse_str_list(args.layouts),
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] simulating SAE WAND traversal', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        write_json(args.output_dir / 'sae_wand_sim.json', payload)
        render_markdown(payload, args.output_dir / 'sae_wand_sim.md')
    payload['elapsed_seconds'] = time.perf_counter() - started
    write_json(args.output_dir / 'sae_wand_sim.json', payload)
    render_markdown(payload, args.output_dir / 'sae_wand_sim.md')
    print(f'wrote SAE WAND simulation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
