#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    tokenize,
    write_json,
)
from research_sae_dense_replacement_eval import percentile
from research_sae_unified_sparse_eval import (
    Postings,
    build_bm25_postings_for_mode,
    build_sae_postings,
)


DEFAULT_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]


@dataclass(frozen=True)
class QuerySpec:
    query_id: str
    bm25_terms: list[tuple[str, float]]
    sae_terms: list[tuple[str, float]]


@dataclass(frozen=True)
class BlockLayout:
    name: str
    block_size: int
    doc_order: list[int]
    doc_to_block: list[int]
    block_docs: list[list[int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Simulate block-upper pruning for BM25+SAE impacts.',
    )
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument(
        '--query-active-dims',
        type=int,
        default=0,
        help='Keep only the strongest query SAE dims; 0 keeps all dims.',
    )
    parser.add_argument(
        '--sae-query-max-df-ratio',
        type=float,
        default=1.0,
        help='Drop query SAE dims appearing in more than this doc ratio.',
    )
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--title-weight', type=float, default=2.0)
    parser.add_argument('--body-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=3.0)
    parser.add_argument(
        '--score-contract',
        choices=('raw', 'sat'),
        default='sat',
    )
    parser.add_argument('--saturation-percentile', type=float, default=90.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--block-sizes', default='16,32,64,128')
    parser.add_argument(
        '--layouts',
        default='natural,sae_primary,sae_pair,random',
    )
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def parse_int_list(value: str) -> list[int]:
    return [int(part) for part in value.split(',') if part.strip()]


def parse_str_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(',') if part.strip()]


def dominant_dims(latents: Sequence[LatentRecord]) -> list[tuple[int, int]]:
    output = []
    for row in latents:
        if not row.dimensions:
            output.append((-1, -1))
            continue
        pairs = sorted(
            zip(row.weights, row.dimensions),
            key=lambda item: (-item[0], item[1]),
        )
        primary = pairs[0][1]
        secondary = pairs[1][1] if len(pairs) > 1 else -1
        output.append((primary, secondary))
    return output


def build_layout(
    *,
    name: str,
    documents: Sequence[EmbeddingRecord],
    doc_latents: Sequence[LatentRecord],
    block_size: int,
    seed: int,
) -> BlockLayout:
    doc_count = len(documents)
    order = list(range(doc_count))
    if name == 'natural':
        pass
    elif name in {'sae_primary', 'sae_pair'}:
        dims = dominant_dims(doc_latents)
        if name == 'sae_primary':
            order.sort(
                key=lambda index: (
                    dims[index][0],
                    documents[index].record_id,
                )
            )
        else:
            order.sort(
                key=lambda index: (
                    dims[index][0],
                    dims[index][1],
                    documents[index].record_id,
                )
            )
    elif name == 'random':
        rng = random.Random(seed)
        rng.shuffle(order)
    else:
        raise ValueError(f'Unsupported layout: {name}')

    block_docs = [
        order[start:start + block_size]
        for start in range(0, len(order), block_size)
    ]
    doc_to_block = [0] * doc_count
    for block_index, docs in enumerate(block_docs):
        for doc_index in docs:
            doc_to_block[doc_index] = block_index
    return BlockLayout(
        name=name,
        block_size=block_size,
        doc_order=order,
        doc_to_block=doc_to_block,
        block_docs=block_docs,
    )


def build_block_max(
    postings: Postings,
    layout: BlockLayout,
) -> dict[tuple[str, str], dict[int, float]]:
    block_max: dict[tuple[str, str], dict[int, float]] = {}
    for key, rows in postings.items():
        maxima: dict[int, float] = {}
        for doc_index, impact in rows:
            block = layout.doc_to_block[doc_index]
            previous = maxima.get(block, 0.0)
            if impact > previous:
                maxima[block] = impact
        block_max[key] = maxima
    return block_max


def query_specs(
    queries: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    *,
    bm25_mode: str,
    title_weight: float,
    body_weight: float,
    query_active_dims: int,
    sae_df: dict[int, int],
    sae_max_df: int,
) -> list[QuerySpec]:
    latents_by_id = {row.record_id: row for row in query_latents}
    specs: list[QuerySpec] = []
    for query in queries:
        bm25_terms = []
        for term in set(tokenize(query.text)):
            if bm25_mode == 'plain':
                bm25_terms.append((term, 1.0))
            else:
                bm25_terms.append((f'title:{term}', title_weight))
                bm25_terms.append((f'body:{term}', body_weight))
        latent = latents_by_id.get(query.record_id)
        if latent is None:
            continue
        latent_terms = list(zip(latent.dimensions, latent.weights))
        latent_terms = [
            (dim, weight)
            for dim, weight in latent_terms
            if sae_df.get(dim, 0) <= sae_max_df
        ]
        if query_active_dims > 0:
            latent_terms.sort(key=lambda item: (-abs(item[1]), item[0]))
            latent_terms = latent_terms[:query_active_dims]
        sae_terms = [(str(dim), weight) for dim, weight in latent_terms]
        specs.append(
            QuerySpec(
                query_id=query.record_id,
                bm25_terms=bm25_terms,
                sae_terms=sae_terms,
            )
        )
    return specs


def collect_source_scores(
    *,
    spec: QuerySpec,
    postings: Postings,
) -> dict[int, dict[str, float]]:
    scores: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for dim, query_weight in spec.bm25_terms:
        for doc_index, impact in postings.get(('bm25', dim), []):
            scores[doc_index]['bm25'] += query_weight * impact
    for dim, query_weight in spec.sae_terms:
        for doc_index, impact in postings.get(('sae', dim), []):
            scores[doc_index]['sae'] += query_weight * impact
    return {
        doc_index: dict(values)
        for doc_index, values in scores.items()
    }


def source_score_percentiles(
    specs: Sequence[QuerySpec],
    postings: Postings,
    pct: float,
) -> dict[str, float]:
    bm25_values = []
    sae_values = []
    for spec in specs:
        scores = collect_source_scores(spec=spec, postings=postings)
        for values in scores.values():
            bm25 = values.get('bm25', 0.0)
            sae = values.get('sae', 0.0)
            if bm25 > 0.0:
                bm25_values.append(bm25)
            if sae > 0.0:
                sae_values.append(sae)
    return {
        'bm25_tau': percentile(bm25_values, pct),
        'sae_tau': percentile(sae_values, pct),
    }


def latent_df(doc_latents: Sequence[LatentRecord]) -> dict[int, int]:
    df: dict[int, int] = {}
    for latent in doc_latents:
        for dim in set(latent.dimensions):
            df[dim] = df.get(dim, 0) + 1
    return df


def final_score(
    *,
    bm25: float,
    sae: float,
    contract: str,
    sae_weight: float,
    bm25_tau: float,
    sae_tau: float,
) -> float:
    if contract == 'raw':
        return bm25 + sae_weight * sae
    if contract == 'sat':
        return (
            1.0
            - math.exp(-bm25 / bm25_tau)
            + sae_weight * (1.0 - math.exp(-sae / sae_tau))
        )
    raise ValueError(f'Unsupported score contract: {contract}')


def exact_ranking(
    *,
    documents: Sequence[EmbeddingRecord],
    scores: dict[int, dict[str, float]],
    contract: str,
    sae_weight: float,
    bm25_tau: float,
    sae_tau: float,
    top_k: int,
) -> list[tuple[str, float]]:
    rows = []
    for doc_index, values in scores.items():
        score = final_score(
            bm25=values.get('bm25', 0.0),
            sae=values.get('sae', 0.0),
            contract=contract,
            sae_weight=sae_weight,
            bm25_tau=bm25_tau,
            sae_tau=sae_tau,
        )
        if score > 0.0:
            rows.append((documents[doc_index].record_id, score))
    rows.sort(key=lambda row: (-row[1], row[0]))
    return rows[:top_k]


def block_source_upper(
    *,
    spec: QuerySpec,
    block_max: dict[tuple[str, str], dict[int, float]],
    block: int,
    source: str,
) -> float:
    total = 0.0
    terms = spec.bm25_terms if source == 'bm25' else spec.sae_terms
    for dim, query_weight in terms:
        total += query_weight * block_max.get((source, dim), {}).get(block, 0.0)
    return total


def simulate_query(
    *,
    documents: Sequence[EmbeddingRecord],
    spec: QuerySpec,
    postings: Postings,
    layout: BlockLayout,
    block_max: dict[tuple[str, str], dict[int, float]],
    contract: str,
    sae_weight: float,
    bm25_tau: float,
    sae_tau: float,
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[str, Any]]:
    scores = collect_source_scores(spec=spec, postings=postings)
    exact = exact_ranking(
        documents=documents,
        scores=scores,
        contract=contract,
        sae_weight=sae_weight,
        bm25_tau=bm25_tau,
        sae_tau=sae_tau,
        top_k=top_k,
    )
    exact_ids = [doc_id for doc_id, _ in exact]

    block_bounds = []
    for block in range(len(layout.block_docs)):
        bm25_upper = block_source_upper(
            spec=spec,
            block_max=block_max,
            block=block,
            source='bm25',
        )
        sae_upper = block_source_upper(
            spec=spec,
            block_max=block_max,
            block=block,
            source='sae',
        )
        upper = final_score(
            bm25=bm25_upper,
            sae=sae_upper,
            contract=contract,
            sae_weight=sae_weight,
            bm25_tau=bm25_tau,
            sae_tau=sae_tau,
        )
        if upper > 0.0:
            block_bounds.append((block, upper))
    block_bounds.sort(key=lambda row: (-row[1], row[0]))

    scored_rows: dict[str, float] = {}
    opened_blocks = 0
    opened_docs = 0
    threshold = -math.inf
    for index, (block, upper) in enumerate(block_bounds):
        if len(scored_rows) >= top_k and upper <= threshold:
            break
        opened_blocks += 1
        docs = layout.block_docs[block]
        opened_docs += len(docs)
        for doc_index in docs:
            values = scores.get(doc_index)
            if not values:
                continue
            score = final_score(
                bm25=values.get('bm25', 0.0),
                sae=values.get('sae', 0.0),
                contract=contract,
                sae_weight=sae_weight,
                bm25_tau=bm25_tau,
                sae_tau=sae_tau,
            )
            if score > 0.0:
                scored_rows[documents[doc_index].record_id] = score
        if len(scored_rows) >= top_k:
            threshold = sorted(scored_rows.values(), reverse=True)[top_k - 1]
        if index + 1 == len(block_bounds):
            break

    result_rows = sorted(
        scored_rows.items(),
        key=lambda row: (-row[1], row[0]),
    )[:top_k]
    result_ids = [doc_id for doc_id, _ in result_rows]
    exact_match = result_ids == exact_ids
    return result_rows, {
        'query_id': spec.query_id,
        'exact_match': exact_match,
        'opened_blocks': opened_blocks,
        'total_positive_blocks': len(block_bounds),
        'opened_docs': opened_docs,
        'candidate_docs': len(scores),
        'doc_count': len(documents),
    }


def simulate_layout(
    *,
    documents: Sequence[EmbeddingRecord],
    specs: Sequence[QuerySpec],
    qrels: dict[str, set[str]],
    postings: Postings,
    layout: BlockLayout,
    contract: str,
    sae_weight: float,
    bm25_tau: float,
    sae_tau: float,
    top_k: int,
) -> dict[str, Any]:
    block_max = build_block_max(postings, layout)
    rankings: dict[str, list[tuple[str, float]]] = {}
    traces = []
    for spec in specs:
        rows, trace = simulate_query(
            documents=documents,
            spec=spec,
            postings=postings,
            layout=layout,
            block_max=block_max,
            contract=contract,
            sae_weight=sae_weight,
            bm25_tau=bm25_tau,
            sae_tau=sae_tau,
            top_k=top_k,
        )
        rankings[spec.query_id] = rows
        traces.append(trace)

    def mean(key: str) -> float:
        values = [trace[key] for trace in traces]
        return statistics.fmean(values) if values else 0.0

    return {
        'layout': layout.name,
        'block_size': layout.block_size,
        'metrics': evaluate_rankings(rankings, qrels, ks=(20, top_k)),
        'exact_matches': sum(1 for trace in traces if trace['exact_match']),
        'queries': len(traces),
        'mean_opened_blocks': mean('opened_blocks'),
        'mean_positive_blocks': mean('total_positive_blocks'),
        'mean_opened_docs': mean('opened_docs'),
        'mean_candidate_docs': mean('candidate_docs'),
        'mean_opened_doc_fraction': mean('opened_docs')
        / max(1, len(documents)),
        'mean_candidate_doc_fraction': mean('candidate_docs')
        / max(1, len(documents)),
    }


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.work_dir / dataset
    latent_dir = dataset_dir / f'sae_{args.latent_dims}_{args.active_dims}'
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = load_latent_records(latent_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_dir / 'query_latents.jsonl')
    qrels = qrels_from_queries(queries)

    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)
    sae_df = latent_df(doc_latents)
    sae_max_df = max(1, int(len(documents) * args.sae_query_max_df_ratio))
    specs = query_specs(
        queries,
        query_latents,
        bm25_mode=args.bm25_mode,
        title_weight=args.title_weight,
        body_weight=args.body_weight,
        query_active_dims=args.query_active_dims,
        sae_df=sae_df,
        sae_max_df=sae_max_df,
    )
    taus = source_score_percentiles(
        specs,
        postings,
        args.saturation_percentile,
    )

    runs = []
    for layout_name in parse_str_list(args.layouts):
        for block_size in parse_int_list(args.block_sizes):
            layout = build_layout(
                name=layout_name,
                documents=documents,
                doc_latents=doc_latents,
                block_size=block_size,
                seed=args.seed,
            )
            runs.append(
                simulate_layout(
                    documents=documents,
                    specs=specs,
                    qrels=qrels,
                    postings=postings,
                    layout=layout,
                    contract=args.score_contract,
                    sae_weight=args.sae_weight,
                    bm25_tau=taus['bm25_tau'],
                    sae_tau=taus['sae_tau'],
                    top_k=args.top_k,
                )
            )

    best = min(
        runs,
        key=lambda row: (
            row['mean_opened_doc_fraction'],
            -row['metrics'][f'recall_at_{args.top_k}'],
        ),
    )
    return {
        'dataset': dataset,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(values) for values in qrels.values()),
        },
        'index': {
            'bm25': bm25_stats,
            'sae': sae_stats,
            'total_dimensions': len(postings),
            'total_postings': (
                bm25_stats['postings'] + sae_stats['postings']
            ),
        },
        'taus': taus,
        'runs': runs,
        'best_by_opened_docs': best,
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    top_k = payload['config']['top_k']
    lines = [
        '# SAE Unified Impact Bound Simulation',
        '',
        'This is an offline physical-index simulation. It scores the same '
        'BM25+SAE impact formula but opens blocks by conservative source '
        'upper bounds, then stops when the next block cannot enter top-k.',
        '',
        '## Dataset Summary',
        '',
        f'| Dataset | Best layout | Block | Recall@{top_k} | Exact | '
        'Opened docs | Candidate docs |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        best = result['best_by_opened_docs']
        lines.append(
            f"| `{dataset}` | `{best['layout']}` | {best['block_size']} | "
            f"{best['metrics'][f'recall_at_{top_k}']:.4f} | "
            f"{best['exact_matches']}/{best['queries']} | "
            f"{best['mean_opened_doc_fraction']:.3f} | "
            f"{best['mean_candidate_doc_fraction']:.3f} |"
        )
    lines.extend([
        '',
        '## All Runs',
        '',
        f'| Dataset | Layout | Block | Exact | Opened docs | Recall@{top_k} | MRR@20 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, result in payload['results'].items():
        for run in sorted(
            result['runs'],
            key=lambda row: (
                row['mean_opened_doc_fraction'],
                row['layout'],
                row['block_size'],
            ),
        ):
            lines.append(
                f"| `{dataset}` | `{run['layout']}` | {run['block_size']} | "
                f"{run['exact_matches']}/{run['queries']} | "
                f"{run['mean_opened_doc_fraction']:.3f} | "
                f"{run['metrics'][f'recall_at_{top_k}']:.4f} | "
                f"{run['metrics']['mrr_at_20']:.4f} |"
            )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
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
            'bm25_mode': args.bm25_mode,
            'title_weight': args.title_weight,
            'body_weight': args.body_weight,
            'sae_weight': args.sae_weight,
            'score_contract': args.score_contract,
            'saturation_percentile': args.saturation_percentile,
            'top_k': args.top_k,
            'block_sizes': parse_int_list(args.block_sizes),
            'layouts': parse_str_list(args.layouts),
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] simulating block bounds', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        write_json(args.output_dir / 'impact_bound_sim.json', payload)
        render_markdown(payload, args.output_dir / 'impact_bound_sim.md')
    payload['elapsed_seconds'] = time.perf_counter() - started
    write_json(args.output_dir / 'impact_bound_sim.json', payload)
    render_markdown(payload, args.output_dir / 'impact_bound_sim.md')
    print(f'wrote impact bound simulation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
