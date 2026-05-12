#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import random
import statistics
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import (
    EmbeddingRecord,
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


@dataclass(frozen=True)
class BlockLayout:
    name: str
    block_size: int
    doc_order: list[int]
    doc_to_block: list[int]
    block_docs: list[list[int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Simulate SAE block-max pruning.',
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
        help='Keep only the strongest query dims; 0 keeps all exported dims.',
    )
    parser.add_argument(
        '--sae-query-max-df-ratio',
        type=float,
        default=1.0,
        help='Drop query dims appearing in more than this document ratio.',
    )
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--block-sizes', default='8,16,32,64,128')
    parser.add_argument(
        '--layouts',
        default=(
            'natural,sae_primary,sae_pair,sae_signature,simhash,sae_tree,'
            'random'
        ),
    )
    parser.add_argument('--signature-dims', type=int, default=4)
    parser.add_argument('--simhash-bits', type=int, default=16)
    parser.add_argument('--tree-min-balance', type=float, default=0.05)
    parser.add_argument('--overlap-top-dims', type=int, default=16)
    parser.add_argument('--overlap-candidate-limit', type=int, default=512)
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def parse_int_list(value: str) -> list[int]:
    return [int(part) for part in value.split(',') if part.strip()]


def parse_str_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(',') if part.strip()]


def doc_impacts(
    records: Sequence[LatentRecord],
    *,
    score_mode: str,
) -> list[dict[int, float]]:
    idf = compute_idf(records)
    output: list[dict[int, float]] = []
    for record in records:
        norm = record.norm or 1.0
        row: dict[int, float] = {}
        for dim, weight in zip(record.dimensions, record.weights):
            impact = weight
            if score_mode in {'normalized_idf_dot', 'normalized_dot'}:
                impact = impact / norm
            if score_mode in {'idf_dot', 'normalized_idf_dot'}:
                impact *= idf.get(dim, 1.0)
            elif score_mode not in {'dot', 'normalized_dot'}:
                raise ValueError(f'Unsupported score mode: {score_mode}')
            if impact > 0.0:
                row[int(dim)] = float(impact)
        output.append(row)
    return output


def latent_df(records: Sequence[LatentRecord]) -> dict[int, int]:
    df: dict[int, int] = {}
    for record in records:
        for dim in set(record.dimensions):
            df[int(dim)] = df.get(int(dim), 0) + 1
    return df


def dominant_dims(records: Sequence[LatentRecord]) -> list[tuple[int, int]]:
    output = []
    for record in records:
        pairs = sorted(
            zip(record.weights, record.dimensions),
            key=lambda item: (-item[0], item[1]),
        )
        primary = int(pairs[0][1]) if pairs else -1
        secondary = int(pairs[1][1]) if len(pairs) > 1 else -1
        output.append((primary, secondary))
    return output


def latent_signature(record: LatentRecord, *, width: int) -> tuple[int, ...]:
    pairs = sorted(
        zip(record.weights, record.dimensions),
        key=lambda item: (-item[0], item[1]),
    )
    dims = [int(dim) for _, dim in pairs[:width]]
    while len(dims) < width:
        dims.append(-1)
    return tuple(dims)


def stable_sign(*, dim: int, bit: int, seed: int) -> int:
    payload = f'{seed}:{bit}:{dim}'.encode('utf-8')
    return 1 if zlib.crc32(payload) & 1 else -1


def simhash_signature(
    record: LatentRecord,
    *,
    bits: int,
    seed: int,
) -> int:
    scores = [0.0] * bits
    for dim, weight in zip(record.dimensions, record.weights):
        dim_int = int(dim)
        for bit in range(bits):
            scores[bit] += stable_sign(dim=dim_int, bit=bit, seed=seed) * weight
    signature = 0
    for bit, score in enumerate(scores):
        if score >= 0.0:
            signature |= 1 << bit
    return signature


def fallback_signature_order(
    indices: Sequence[int],
    *,
    documents: Sequence[EmbeddingRecord],
    doc_latents: Sequence[LatentRecord],
    signature_dims: int,
) -> list[int]:
    return sorted(
        indices,
        key=lambda index: (
            latent_signature(doc_latents[index], width=signature_dims),
            documents[index].record_id,
        ),
    )


def sae_tree_order(
    *,
    documents: Sequence[EmbeddingRecord],
    doc_latents: Sequence[LatentRecord],
    block_size: int,
    min_balance: float,
    signature_dims: int,
) -> list[int]:
    dim_sets = [
        {int(dim) for dim in record.dimensions}
        for record in doc_latents
    ]
    weights = [
        {
            int(dim): abs(float(weight))
            for dim, weight in zip(record.dimensions, record.weights)
        }
        for record in doc_latents
    ]

    def recurse(indices: list[int]) -> list[int]:
        if len(indices) <= block_size:
            return fallback_signature_order(
                indices,
                documents=documents,
                doc_latents=doc_latents,
                signature_dims=signature_dims,
            )

        stats: dict[int, list[float]] = {}
        for index in indices:
            for dim, weight in weights[index].items():
                row = stats.setdefault(dim, [0.0, 0.0])
                row[0] += 1.0
                row[1] += weight

        best_dim = None
        best_score = -1.0
        total = float(len(indices))
        for dim, (count, weight_sum) in stats.items():
            if count <= 0.0 or count >= total:
                continue
            balance = min(count, total - count) / total
            if balance < min_balance:
                continue
            score = balance * math.log1p(weight_sum)
            if score > best_score:
                best_dim = dim
                best_score = score

        if best_dim is None:
            return fallback_signature_order(
                indices,
                documents=documents,
                doc_latents=doc_latents,
                signature_dims=signature_dims,
            )

        present = [index for index in indices if best_dim in dim_sets[index]]
        absent = [index for index in indices if best_dim not in dim_sets[index]]
        return recurse(present) + recurse(absent)

    return recurse(list(range(len(documents))))


def weighted_top_dims(
    record: LatentRecord,
    *,
    width: int,
) -> dict[int, float]:
    pairs = sorted(
        zip(record.weights, record.dimensions),
        key=lambda item: (-abs(float(item[0])), int(item[1])),
    )
    return {
        int(dim): abs(float(weight))
        for weight, dim in pairs[:width]
        if float(weight) > 0.0
    }


def overlap_score(
    group_weights: dict[int, float],
    candidate: dict[int, float],
) -> float:
    score = 0.0
    for dim, weight in group_weights.items():
        other = candidate.get(dim)
        if other is not None:
            score += min(weight, other)
    return score


def sae_overlap_greedy_order(
    *,
    documents: Sequence[EmbeddingRecord],
    doc_latents: Sequence[LatentRecord],
    block_size: int,
    signature_dims: int,
    overlap_top_dims: int,
    overlap_candidate_limit: int,
) -> list[int]:
    features = [
        weighted_top_dims(record, width=overlap_top_dims)
        for record in doc_latents
    ]
    seed_order = fallback_signature_order(
        list(range(len(documents))),
        documents=documents,
        doc_latents=doc_latents,
        signature_dims=signature_dims,
    )
    inverted: dict[int, list[tuple[float, int]]] = {}
    for index, row in enumerate(features):
        for dim, weight in row.items():
            inverted.setdefault(dim, []).append((weight, index))
    for dim, rows in inverted.items():
        rows.sort(key=lambda item: (-item[0], documents[item[1]].record_id))
        if overlap_candidate_limit > 0:
            del rows[overlap_candidate_limit:]

    used = [False] * len(documents)
    output: list[int] = []
    fallback_cursor = 0

    def next_unused_seed() -> int | None:
        nonlocal fallback_cursor
        while fallback_cursor < len(seed_order):
            candidate = seed_order[fallback_cursor]
            fallback_cursor += 1
            if not used[candidate]:
                return candidate
        return None

    for seed in seed_order:
        if used[seed]:
            continue
        group = [seed]
        group_weights = dict(features[seed])
        used[seed] = True
        while len(group) < block_size:
            candidates: set[int] = set()
            for dim in group_weights:
                for _weight, candidate in inverted.get(dim, []):
                    if used[candidate]:
                        continue
                    candidates.add(candidate)
            candidate_scores = {
                candidate: overlap_score(group_weights, features[candidate])
                for candidate in candidates
            }
            if candidate_scores:
                chosen = min(
                    candidate_scores,
                    key=lambda index: (
                        -candidate_scores[index],
                        len(features[index]),
                        documents[index].record_id,
                    ),
                )
            else:
                chosen_seed = next_unused_seed()
                if chosen_seed is None:
                    break
                chosen = chosen_seed
            used[chosen] = True
            group.append(chosen)
            for dim, weight in features[chosen].items():
                group_weights[dim] = max(group_weights.get(dim, 0.0), weight)
        output.extend(group)

    return output


def build_layout(
    *,
    name: str,
    documents: Sequence[EmbeddingRecord],
    doc_latents: Sequence[LatentRecord],
    block_size: int,
    seed: int,
    signature_dims: int,
    simhash_bits: int,
    tree_min_balance: float,
    overlap_top_dims: int = 16,
    overlap_candidate_limit: int = 512,
) -> BlockLayout:
    order = list(range(len(documents)))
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
    elif name == 'sae_signature':
        order.sort(
            key=lambda index: (
                latent_signature(doc_latents[index], width=signature_dims),
                documents[index].record_id,
            )
        )
    elif name == 'simhash':
        order.sort(
            key=lambda index: (
                simhash_signature(
                    doc_latents[index],
                    bits=simhash_bits,
                    seed=seed,
                ),
                documents[index].record_id,
            )
        )
    elif name == 'sae_tree':
        order = sae_tree_order(
            documents=documents,
            doc_latents=doc_latents,
            block_size=block_size,
            min_balance=tree_min_balance,
            signature_dims=signature_dims,
        )
    elif name == 'sae_overlap_greedy':
        order = sae_overlap_greedy_order(
            documents=documents,
            doc_latents=doc_latents,
            block_size=block_size,
            signature_dims=signature_dims,
            overlap_top_dims=overlap_top_dims,
            overlap_candidate_limit=overlap_candidate_limit,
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
    doc_to_block = [0] * len(documents)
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
    impacts: Sequence[dict[int, float]],
    layout: BlockLayout,
) -> dict[int, dict[int, float]]:
    maxima: dict[int, dict[int, float]] = {}
    for doc_index, row in enumerate(impacts):
        block = layout.doc_to_block[doc_index]
        for dim, impact in row.items():
            per_block = maxima.setdefault(dim, {})
            if impact > per_block.get(block, 0.0):
                per_block[block] = impact
    return maxima


def query_terms(
    query: LatentRecord,
    *,
    df: dict[int, int],
    max_df: int,
    active_dims: int,
) -> list[tuple[int, float]]:
    terms = [
        (int(dim), float(weight))
        for dim, weight in zip(query.dimensions, query.weights)
        if weight > 0.0 and df.get(int(dim), 0) <= max_df
    ]
    if active_dims > 0:
        terms.sort(key=lambda item: (-abs(item[1]), item[0]))
        terms = terms[:active_dims]
    return terms


def score_doc(
    terms: Sequence[tuple[int, float]],
    row: dict[int, float],
) -> float:
    return sum(query_weight * row.get(dim, 0.0) for dim, query_weight in terms)


def exact_scores(
    terms: Sequence[tuple[int, float]],
    impacts: Sequence[dict[int, float]],
) -> dict[int, float]:
    scores = {}
    for doc_index, row in enumerate(impacts):
        score = score_doc(terms, row)
        if score > 0.0:
            scores[doc_index] = score
    return scores


def block_upper(
    terms: Sequence[tuple[int, float]],
    block_max: dict[int, dict[int, float]],
    block: int,
) -> float:
    total = 0.0
    for dim, query_weight in terms:
        total += query_weight * block_max.get(dim, {}).get(block, 0.0)
    return total


def block_actual_max(
    terms: Sequence[tuple[int, float]],
    impacts: Sequence[dict[int, float]],
    docs: Sequence[int],
) -> float:
    best = 0.0
    for doc_index in docs:
        score = score_doc(terms, impacts[doc_index])
        if score > best:
            best = score
    return best


def bound_slack(upper: float, actual: float) -> float:
    if upper <= 0.0 or actual <= 0.0:
        return 0.0
    return upper / actual


def simulate_query(
    query: LatentRecord,
    *,
    documents: Sequence[EmbeddingRecord],
    impacts: Sequence[dict[int, float]],
    df: dict[int, int],
    max_df: int,
    query_active_dims: int,
    layout: BlockLayout,
    block_max: dict[int, dict[int, float]],
    exact: list[tuple[str, float]],
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[str, Any]]:
    terms = query_terms(
        query,
        df=df,
        max_df=max_df,
        active_dims=query_active_dims,
    )
    block_bounds = []
    actual_by_block: dict[int, float] = {}
    for block in range(len(layout.block_docs)):
        upper = block_upper(terms, block_max, block)
        if upper > 0.0:
            actual_by_block[block] = block_actual_max(
                terms,
                impacts,
                layout.block_docs[block],
            )
            block_bounds.append((block, upper))
    block_bounds.sort(key=lambda item: (-item[1], item[0]))

    scored: dict[int, float] = {}
    opened_blocks = 0
    opened_docs = 0
    opened_slacks = []
    threshold = -float('inf')
    for block, upper in block_bounds:
        if len(scored) >= top_k and upper <= threshold:
            break
        opened_blocks += 1
        opened_slacks.append(bound_slack(upper, actual_by_block.get(block, 0.0)))
        docs = layout.block_docs[block]
        opened_docs += len(docs)
        for doc_index in docs:
            score = score_doc(terms, impacts[doc_index])
            if score > 0.0:
                scored[doc_index] = score
        if len(scored) >= top_k:
            threshold = sorted(scored.values(), reverse=True)[top_k - 1]

    rows = sorted(
        (
            (documents[doc_index].record_id, score)
            for doc_index, score in scored.items()
        ),
        key=lambda item: (-item[1], item[0]),
    )[:top_k]
    exact_ids = [doc_id for doc_id, _ in exact]
    result_ids = [doc_id for doc_id, _ in rows]
    positive_slacks = [
        bound_slack(upper, actual_by_block.get(block, 0.0))
        for block, upper in block_bounds
    ]
    return rows, {
        'query_id': query.record_id,
        'query_terms': len(terms),
        'exact_match': result_ids == exact_ids,
        'opened_blocks': opened_blocks,
        'positive_blocks': len(block_bounds),
        'opened_block_fraction': (
            opened_blocks / max(1, len(block_bounds))
        ),
        'opened_docs': opened_docs,
        'scored_docs': len(scored),
        'exact_candidate_docs': len(exact_scores(terms, impacts)),
        'doc_count': len(documents),
        'mean_positive_bound_slack': (
            statistics.fmean(positive_slacks) if positive_slacks else 0.0
        ),
        'mean_opened_bound_slack': (
            statistics.fmean(opened_slacks) if opened_slacks else 0.0
        ),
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


def simulate_layout(
    *,
    documents: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    exact: dict[str, list[tuple[str, float]]],
    impacts: Sequence[dict[int, float]],
    df: dict[int, int],
    max_df: int,
    qrels: dict[str, set[str]],
    query_active_dims: int,
    layout: BlockLayout,
    top_k: int,
) -> dict[str, Any]:
    block_max = build_block_max(impacts, layout)
    rankings: dict[str, list[tuple[str, float]]] = {}
    traces = []
    for query in query_latents:
        rows, trace = simulate_query(
            query,
            documents=documents,
            impacts=impacts,
            df=df,
            max_df=max_df,
            query_active_dims=query_active_dims,
            layout=layout,
            block_max=block_max,
            exact=exact.get(query.record_id, []),
            top_k=top_k,
        )
        rankings[query.record_id] = rows
        traces.append(trace)

    def mean(key: str) -> float:
        values = [trace[key] for trace in traces]
        return statistics.fmean(values) if values else 0.0

    doc_count = max(1, len(documents))
    return {
        'layout': layout.name,
        'block_size': layout.block_size,
        'metrics': evaluate_rankings(rankings, qrels, ks=(20, top_k)),
        'topk_overlap': topk_overlap(exact, rankings, top_k=top_k),
        'exact_matches': sum(1 for trace in traces if trace['exact_match']),
        'queries': len(traces),
        'mean_query_terms': mean('query_terms'),
        'mean_opened_blocks': mean('opened_blocks'),
        'mean_positive_blocks': mean('positive_blocks'),
        'mean_opened_block_fraction': mean('opened_block_fraction'),
        'mean_opened_docs': mean('opened_docs'),
        'mean_scored_docs': mean('scored_docs'),
        'mean_exact_candidate_docs': mean('exact_candidate_docs'),
        'mean_positive_bound_slack': mean('mean_positive_bound_slack'),
        'mean_opened_bound_slack': mean('mean_opened_bound_slack'),
        'mean_opened_doc_fraction': mean('opened_docs') / doc_count,
        'mean_scored_doc_fraction': mean('scored_docs') / doc_count,
        'mean_exact_candidate_doc_fraction': (
            mean('exact_candidate_docs') / doc_count
        ),
    }


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.work_dir / dataset
    latent_dir = dataset_dir / f'sae_{args.latent_dims}_{args.active_dims}'
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = load_latent_records(latent_dir / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_dir / 'query_latents.jsonl')
    qrels = qrels_from_queries(queries)
    impacts = doc_impacts(doc_latents, score_mode=args.score_mode)
    df = latent_df(doc_latents)
    max_df = max(1, int(len(documents) * args.sae_query_max_df_ratio))
    exact = sparse_rankings(
        doc_latents,
        query_latents,
        top_k=args.top_k,
        score_mode=args.score_mode,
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
                signature_dims=args.signature_dims,
                simhash_bits=args.simhash_bits,
                tree_min_balance=args.tree_min_balance,
                overlap_top_dims=args.overlap_top_dims,
                overlap_candidate_limit=args.overlap_candidate_limit,
            )
            runs.append(
                simulate_layout(
                    documents=documents,
                    query_latents=query_latents,
                    exact=exact,
                    impacts=impacts,
                    df=df,
                    max_df=max_df,
                    qrels=qrels,
                    query_active_dims=args.query_active_dims,
                    layout=layout,
                    top_k=args.top_k,
                )
            )

    best = min(
        runs,
        key=lambda row: (
            row['mean_opened_doc_fraction'],
            -row['topk_overlap'],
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
            'sae_dimensions': len(df),
            'sae_postings': sum(len(row.dimensions) for row in doc_latents),
        },
        'runs': runs,
        'best_by_opened_docs': best,
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    top_k = payload['config']['top_k']
    lines = [
        '# SAE Block-Max Simulation',
        '',
        'This simulates an SAE-only block-max physical index. It computes '
        'safe per-block upper bounds from maximum latent impact per block, '
        'opens blocks by descending bound, and stops when the next block '
        'cannot enter the current top-k threshold.',
        '',
        '## Dataset Summary',
        '',
        f'| Dataset | Best layout | Block | Recall@{top_k} | Exact | '
        'Opened docs | Scored docs | Exact candidates |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        best = result['best_by_opened_docs']
        lines.append(
            f"| `{dataset}` | `{best['layout']}` | {best['block_size']} | "
            f"{best['metrics'][f'recall_at_{top_k}']:.4f} | "
            f"{best['exact_matches']}/{best['queries']} | "
            f"{best['mean_opened_doc_fraction']:.3f} | "
            f"{best['mean_scored_doc_fraction']:.3f} | "
            f"{best['mean_exact_candidate_doc_fraction']:.3f} |"
        )

    lines.extend([
        '',
        '## All Runs',
        '',
        f'| Dataset | Layout | Block | Exact | Opened docs | '
        f'Scored docs | Bound slack | Recall@{top_k} | MRR@20 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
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
                f"{run['mean_scored_doc_fraction']:.3f} | "
                f"{run['mean_opened_bound_slack']:.2f} | "
                f"{run['metrics'][f'recall_at_{top_k}']:.4f} | "
                f"{run['metrics']['mrr_at_20']:.4f} |"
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
            'block_sizes': parse_int_list(args.block_sizes),
            'layouts': parse_str_list(args.layouts),
            'signature_dims': args.signature_dims,
            'simhash_bits': args.simhash_bits,
            'tree_min_balance': args.tree_min_balance,
            'overlap_top_dims': args.overlap_top_dims,
            'overlap_candidate_limit': args.overlap_candidate_limit,
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] simulating SAE block-max pruning', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        write_json(args.output_dir / 'sae_block_max_sim.json', payload)
        render_markdown(payload, args.output_dir / 'sae_block_max_sim.md')
    payload['elapsed_seconds'] = time.perf_counter() - started
    write_json(args.output_dir / 'sae_block_max_sim.json', payload)
    render_markdown(payload, args.output_dir / 'sae_block_max_sim.md')
    print(f'wrote SAE block-max simulation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
