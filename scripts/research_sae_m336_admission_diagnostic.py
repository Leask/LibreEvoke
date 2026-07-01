#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from research_sae_common import write_json
from research_sae_m1020_token_hidden_posting_sae import (
    load_qrels,
    normalize_scores,
)
from research_sae_m1050_broad_atom_posting_terms import (
    normalize_qrel_doc_ids,
    prepare_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M336: diagnose why an M335 candidate/admission surface fails '
            'to admit qrel positives for a dataset.'
        ),
    )
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--dataset', default='trec-covid')
    parser.add_argument('--candidate-cache-path', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--variant', default='df_le_0p25')
    parser.add_argument('--seed', type=int, default=1050)
    parser.add_argument('--split-seed', type=int)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=64)
    parser.add_argument('--max-pairs-per-dataset', type=int, default=512)
    parser.add_argument('--positives-per-query', type=int, default=2)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--background-docs-per-dataset', type=int, default=0)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument(
        '--unified-candidate-scale',
        type=float,
        action='append',
        default=[],
    )
    parser.add_argument('--max-examples', type=int, default=20)
    return parser.parse_args()


def load_surface(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f'{path}: expected dict payload')
    if 'surface' not in payload:
        raise KeyError(f'{path}: missing surface')
    config = payload.get('config', {})
    surface = payload['surface']
    if not isinstance(surface, dict):
        raise TypeError(f'{path}: expected dict surface')
    return dict(config), surface


def top_doc_ids(
    rows: Sequence[tuple[str, float]],
    top_k: int,
) -> set[str]:
    return {str(doc_id) for doc_id, _score in rows[:top_k]}


def rank_of(
    doc_ids: set[str],
    rows: Sequence[tuple[str, float]],
) -> int | None:
    for rank, (doc_id, _score) in enumerate(rows, start=1):
        if str(doc_id) in doc_ids:
            return rank
    return None


def sorted_unified_doc_ids(
    *,
    doc_ids: Sequence[str],
    lex_scores: Mapping[int, float],
    atom_scores: Mapping[int, float],
    scales: Sequence[float],
    top_k: int,
) -> dict[str, list[str]]:
    lex_norm = normalize_scores(lex_scores)
    atom_norm = normalize_scores(atom_scores)
    all_indexes = set(lex_norm) | set(atom_norm)
    output: dict[str, list[str]] = {}
    for scale in scales:
        scored = [
            (
                float(lex_norm.get(index, 0.0))
                + float(scale) * float(atom_norm.get(index, 0.0)),
                -int(index),
                int(index),
            )
            for index in all_indexes
        ]
        scored.sort(reverse=True)
        key = f'unified_{scale:g}'.replace('.', 'p')
        output[key] = [
            doc_ids[index]
            for _score, _neg_index, index in scored[:top_k]
        ]
    return output


def set_stats(
    *,
    query_ids: Sequence[str],
    qrels: Mapping[str, set[str]],
    doc_ids: set[str],
) -> dict[str, Any]:
    relevant_counts = [len(qrels.get(query_id, set())) for query_id in query_ids]
    missing_counts = [
        len([doc_id for doc_id in qrels.get(query_id, set()) if doc_id not in doc_ids])
        for query_id in query_ids
    ]
    return {
        'queries': len(query_ids),
        'positive_queries': sum(1 for count in relevant_counts if count > 0),
        'qrel_docs': sum(relevant_counts),
        'qrel_docs_missing_from_corpus': sum(missing_counts),
        'min_qrels_per_query': min(relevant_counts) if relevant_counts else 0,
        'max_qrels_per_query': max(relevant_counts) if relevant_counts else 0,
    }


def inspect_split(
    *,
    split_name: str,
    query_ids: Sequence[str],
    qrels: Mapping[str, set[str]],
    surface: Mapping[str, Any],
    variant: str,
    candidate_k: int,
    unified_scales: Sequence[float],
    max_examples: int,
) -> dict[str, Any]:
    all_query_ids = [str(query_id) for query_id in surface['query_ids']]
    query_index_by_id = {
        query_id: index
        for index, query_id in enumerate(all_query_ids)
    }
    doc_ids = [str(doc_id) for doc_id in surface['doc_ids']]
    variant_surface = surface[variant]
    counters = {
        'queries': 0,
        'qrel_docs': 0,
        'bm25_hit': 0,
        'atom_hit': 0,
        'unified_hit': 0,
        'candidate_hit': 0,
        'candidate_miss': 0,
        'cache_label_hit': 0,
        'bm25_qrel_docs': 0,
        'atom_qrel_docs': 0,
        'unified_qrel_docs': 0,
        'candidate_qrel_docs': 0,
        'cache_label_qrel_docs': 0,
    }
    examples: list[dict[str, Any]] = []
    for query_id in query_ids:
        relevant = set(qrels.get(query_id, set()))
        if not relevant:
            continue
        query_index = query_index_by_id.get(query_id)
        if query_index is None:
            raise KeyError(f'{split_name}: query id missing from cache {query_id}')
        counters['queries'] += 1
        lex_rows = surface['lex_rankings'][query_index]
        atom_rows = variant_surface['atom_rankings'][query_index]
        lex_top = top_doc_ids(lex_rows, candidate_k)
        atom_top = top_doc_ids(atom_rows, candidate_k)
        unified_rows = sorted_unified_doc_ids(
            doc_ids=doc_ids,
            lex_scores=surface['lex_scores'][query_index],
            atom_scores=variant_surface['atom_scores'][query_index],
            scales=unified_scales,
            top_k=candidate_k,
        )
        unified_top = set().union(*[set(rows) for rows in unified_rows.values()])
        candidate_docs = lex_top | atom_top | unified_top
        bm25_hit = bool(relevant & lex_top)
        atom_hit = bool(relevant & atom_top)
        unified_hit = bool(relevant & unified_top)
        candidate_hit = bool(relevant & candidate_docs)
        cache_score_doc_indexes = (
            set(surface['lex_scores'][query_index])
            | set(variant_surface['atom_scores'][query_index])
        )
        cache_score_docs = {
            doc_ids[index]
            for index in cache_score_doc_indexes
            if 0 <= int(index) < len(doc_ids)
        }
        cache_label_hit = bool(relevant & cache_score_docs)
        counters['qrel_docs'] += len(relevant)
        counters['bm25_hit'] += int(bm25_hit)
        counters['atom_hit'] += int(atom_hit)
        counters['unified_hit'] += int(unified_hit)
        counters['candidate_hit'] += int(candidate_hit)
        counters['candidate_miss'] += int(not candidate_hit)
        counters['cache_label_hit'] += int(cache_label_hit)
        counters['bm25_qrel_docs'] += len(relevant & lex_top)
        counters['atom_qrel_docs'] += len(relevant & atom_top)
        counters['unified_qrel_docs'] += len(relevant & unified_top)
        counters['candidate_qrel_docs'] += len(relevant & candidate_docs)
        counters['cache_label_qrel_docs'] += len(relevant & cache_score_docs)
        if (not candidate_hit or len(examples) < max_examples) and len(examples) < max_examples:
            examples.append({
                'query_id': query_id,
                'qrel_count': len(relevant),
                'candidate_hit': candidate_hit,
                'cache_score_hit': cache_label_hit,
                'bm25_rank': rank_of(relevant, lex_rows),
                'atom_rank': rank_of(relevant, atom_rows),
                'unified_ranks': {
                    name: next(
                        (
                            rank
                            for rank, doc_id in enumerate(rows, start=1)
                            if doc_id in relevant
                        ),
                        None,
                    )
                    for name, rows in unified_rows.items()
                },
                'bm25_top5': [doc_id for doc_id, _score in lex_rows[:5]],
                'atom_top5': [doc_id for doc_id, _score in atom_rows[:5]],
                'qrel_sample': sorted(relevant)[:10],
            })
    denom = max(1, counters['queries'])
    rates = {
        f'{key}_rate': value / denom
        for key, value in counters.items()
        if key not in {'queries', 'qrel_docs'}
    }
    qrel_denom = max(1, counters['qrel_docs'])
    coverage = {
        'bm25_qrel_recall': counters['bm25_qrel_docs'] / qrel_denom,
        'atom_qrel_recall': counters['atom_qrel_docs'] / qrel_denom,
        'unified_qrel_recall': counters['unified_qrel_docs'] / qrel_denom,
        'candidate_qrel_recall': counters['candidate_qrel_docs'] / qrel_denom,
        'cache_label_qrel_recall': (
            counters['cache_label_qrel_docs'] / qrel_denom
        ),
    }
    return {
        'split': split_name,
        **counters,
        **rates,
        **coverage,
        'examples': examples,
    }


def main() -> int:
    args = parse_args()
    dataset_args = copy.copy(args)
    if args.split_seed is not None:
        dataset_args.seed = int(args.split_seed)
    dataset_info = prepare_dataset(args.dataset, args=dataset_args)
    config, surface = load_surface(args.candidate_cache_path)
    if config.get('dataset') != args.dataset:
        raise ValueError(
            f'cache dataset mismatch: {config.get("dataset")} != {args.dataset}',
        )
    if args.variant not in surface:
        raise KeyError(f'cache missing variant {args.variant}')
    root = args.datasets_root / args.dataset
    raw_qrels = load_qrels(root / 'quality_qrels.json')
    doc_rows = dataset_info['doc_rows']
    normalized_qrels = normalize_qrel_doc_ids(raw_qrels, doc_rows)
    doc_id_set = {str(row.get('id')) for row in doc_rows}
    all_query_ids = [str(row.get('id')) for row in dataset_info['query_rows']]
    train_ids = [str(query_id) for query_id in dataset_info['train_ids']]
    heldout_ids = [str(query_id) for query_id in dataset_info['heldout_ids']]
    output = {
        'config': {
            'dataset': args.dataset,
            'candidate_cache_path': str(args.candidate_cache_path),
            'variant': args.variant,
            'candidate_k': args.candidate_k,
            'unified_candidate_scale': list(args.unified_candidate_scale),
            'seed': args.seed,
            'split_seed': args.split_seed,
        },
        'cache_config': config,
        'raw_qrels': set_stats(
            query_ids=list(raw_qrels),
            qrels=raw_qrels,
            doc_ids=doc_id_set,
        ),
        'normalized_qrels': set_stats(
            query_ids=all_query_ids,
            qrels=normalized_qrels,
            doc_ids=doc_id_set,
        ),
        'splits': {
            'all': inspect_split(
                split_name='all',
                query_ids=all_query_ids,
                qrels=normalized_qrels,
                surface=surface,
                variant=args.variant,
                candidate_k=args.candidate_k,
                unified_scales=args.unified_candidate_scale,
                max_examples=args.max_examples,
            ),
            'train': inspect_split(
                split_name='train',
                query_ids=train_ids,
                qrels=normalized_qrels,
                surface=surface,
                variant=args.variant,
                candidate_k=args.candidate_k,
                unified_scales=args.unified_candidate_scale,
                max_examples=args.max_examples,
            ),
            'heldout': inspect_split(
                split_name='heldout',
                query_ids=heldout_ids,
                qrels=normalized_qrels,
                surface=surface,
                variant=args.variant,
                candidate_k=args.candidate_k,
                unified_scales=args.unified_candidate_scale,
                max_examples=args.max_examples,
            ),
        },
    }
    write_json(args.output_json, output)
    heldout = output['splits']['heldout']
    print(
        'M336_DIAGNOSTIC_DONE '
        f'dataset={args.dataset} '
        f'heldout_queries={heldout["queries"]} '
        f'candidate_hit_rate={heldout["candidate_hit_rate"]:.4f} '
        f'candidate_qrel_recall={heldout["candidate_qrel_recall"]:.4f} '
        f'bm25_hit_rate={heldout["bm25_hit_rate"]:.4f} '
        f'bm25_qrel_recall={heldout["bm25_qrel_recall"]:.4f} '
        f'atom_hit_rate={heldout["atom_hit_rate"]:.4f} '
        f'cache_label_hit_rate={heldout["cache_label_hit_rate"]:.4f}',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
