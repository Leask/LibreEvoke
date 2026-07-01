#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch

from research_sae_m1020_token_hidden_posting_sae import (
    atom_bm25_rankings,
    average,
    build_atom_index,
    build_lexical_index,
    lexical_rankings,
    normalize_scores,
)
from research_sae_m1050_broad_atom_posting_terms import prepare_dataset
import research_sae_m322_candidate_pool_scorer as scorer
from research_sae_m321_atom_pruning_diagnostic import (
    atom_df_counts,
    prune_vectors,
)


def log(message: str) -> None:
    print(f'[m335_sharded_cache] {message}', flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build one M322/M334 candidate cache with query sharding and '
            'compact per-query score maps. This is intended for large BEIR '
            'datasets where the legacy all-query builder exceeds RAM.'
        ),
    )
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--checkpoint-path', type=Path, required=True)
    parser.add_argument('--model-id', default='perplexity-ai/pplx-embed-v1-0.6B')
    parser.add_argument('--seed', type=int, default=1050)
    parser.add_argument('--split-seed', type=int)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--doc-post-active-k', type=int, default=96)
    parser.add_argument('--query-post-active-k', type=int, default=80)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=64)
    parser.add_argument('--max-pairs-per-dataset', type=int, default=512)
    parser.add_argument('--positives-per-query', type=int, default=2)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--background-docs-per-dataset', type=int, default=0)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--max-atom-df-ratio', type=float, action='append')
    parser.add_argument(
        '--unified-candidate-scale',
        type=float,
        action='append',
        default=[],
    )
    parser.add_argument('--teacher-candidate-k', type=int, default=0)
    parser.add_argument(
        '--teacher-candidate-split',
        choices=['none', 'train', 'all'],
        default='none',
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--surface-cache-dir', type=Path, required=True)
    parser.add_argument('--candidate-cache-dir', type=Path, required=True)
    parser.add_argument('--query-shard-size', type=int, default=32)
    parser.add_argument('--query-start', type=int, default=0)
    parser.add_argument('--query-end', type=int)
    parser.add_argument('--partial-output-dir', type=Path)
    parser.add_argument('--merge-partial-dir', type=Path)
    return parser.parse_args()


def scorer_args(args: argparse.Namespace) -> argparse.Namespace:
    # Reuse the canonical M322 cache naming/config functions. Unused training
    # fields are intentionally omitted because candidate_cache_config only
    # depends on the fields assigned here.
    return argparse.Namespace(
        datasets_root=args.datasets_root,
        checkpoint_path=args.checkpoint_path,
        model_id=args.model_id,
        max_length=args.max_length,
        doc_post_active_k=args.doc_post_active_k,
        query_post_active_k=args.query_post_active_k,
        candidate_k=args.candidate_k,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        teacher_candidate_k=args.teacher_candidate_k,
        teacher_candidate_split=args.teacher_candidate_split,
        unified_candidate_scale=list(args.unified_candidate_scale),
        max_atom_df_ratio=args.max_atom_df_ratio,
        surface_cache_dir=args.surface_cache_dir,
        candidate_cache_dir=args.candidate_cache_dir,
    )


def merge_costs(costs: Sequence[tuple[int, Mapping[str, float]]]) -> dict[str, float]:
    total = sum(count for count, _cost in costs)
    if total <= 0:
        return {}
    keys = sorted({key for _count, cost in costs for key in cost})
    return {
        key: sum(count * float(cost.get(key, 0.0)) for count, cost in costs) / total
        for key in keys
    }


def add_top_ids(
    keep: set[int],
    rows: Sequence[tuple[str, float]],
    *,
    doc_index_by_id: Mapping[str, int],
) -> None:
    for doc_id, _score in rows:
        doc_index = doc_index_by_id.get(doc_id)
        if doc_index is not None:
            keep.add(int(doc_index))


def unified_top_ids(
    *,
    lex_scores: Mapping[int, float],
    atom_scores: Mapping[int, float],
    scales: Sequence[float],
    top_k: int,
) -> set[int]:
    keep: set[int] = set()
    if not scales:
        return keep
    lex_norm = normalize_scores(lex_scores)
    atom_norm = normalize_scores(atom_scores)
    doc_indexes = set(lex_norm) | set(atom_norm)
    for scale in scales:
        scored = [
            (
                float(lex_norm.get(doc_index, 0.0))
                + float(scale) * float(atom_norm.get(doc_index, 0.0)),
                -int(doc_index),
                int(doc_index),
            )
            for doc_index in doc_indexes
        ]
        scored.sort(reverse=True)
        keep.update(doc_index for _score, _neg_index, doc_index in scored[:top_k])
    return keep


def compact_scores(
    scores: Mapping[int, float],
    keep: set[int],
) -> dict[int, float]:
    return {
        int(doc_index): float(score)
        for doc_index, score in scores.items()
        if int(doc_index) in keep
    }


def build_compact_maps(
    *,
    query_ids: Sequence[str],
    lex_rankings_rows: Sequence[Sequence[tuple[str, float]]],
    atom_rankings_rows: Sequence[Sequence[tuple[str, float]]],
    lex_scores_rows: Sequence[Mapping[int, float]],
    atom_scores_rows: Sequence[Mapping[int, float]],
    doc_index_by_id: Mapping[str, int],
    qrels: Mapping[str, set[str]],
    train_ids: set[str],
    candidate_k: int,
    unified_candidate_scales: Sequence[float],
) -> tuple[list[dict[int, float]], list[dict[int, float]]]:
    compact_lex: list[dict[int, float]] = []
    compact_atom: list[dict[int, float]] = []
    for offset, query_id in enumerate(query_ids):
        keep: set[int] = set()
        add_top_ids(
            keep,
            lex_rankings_rows[offset][:candidate_k],
            doc_index_by_id=doc_index_by_id,
        )
        add_top_ids(
            keep,
            atom_rankings_rows[offset][:candidate_k],
            doc_index_by_id=doc_index_by_id,
        )
        keep.update(unified_top_ids(
            lex_scores=lex_scores_rows[offset],
            atom_scores=atom_scores_rows[offset],
            scales=unified_candidate_scales,
            top_k=candidate_k,
        ))
        if query_id in train_ids:
            keep.update(
                doc_index_by_id[doc_id]
                for doc_id in qrels.get(query_id, set())
                if doc_id in doc_index_by_id
            )
        compact_lex.append(compact_scores(lex_scores_rows[offset], keep))
        compact_atom.append(compact_scores(atom_scores_rows[offset], keep))
    return compact_lex, compact_atom


def partial_cache_path(
    *,
    dataset: str,
    args: argparse.Namespace,
    cache_args: argparse.Namespace,
    query_start: int,
    query_end: int,
) -> Path:
    if args.partial_output_dir is None:
        raise ValueError('--partial-output-dir is required')
    final_path = scorer.candidate_cache_path(dataset=dataset, args=cache_args)
    if final_path is None:
        raise ValueError('--candidate-cache-dir is required')
    return (
        args.partial_output_dir
        / f'{final_path.stem}.part_{query_start}_{query_end}.pt'
    )


def ratio_variant_names(args: argparse.Namespace) -> list[tuple[float, str]]:
    return [
        (float(ratio), f'df_le_{ratio:g}'.replace('.', 'p'))
        for ratio in (args.max_atom_df_ratio or [1.0, 0.75, 0.5, 0.25])
    ]


def write_partial_cache(
    *,
    dataset: str,
    args: argparse.Namespace,
    cache_args: argparse.Namespace,
    query_start: int,
    query_end: int,
    total_queries: int,
    query_ids: Sequence[str],
    lex_rankings: Sequence[Sequence[tuple[str, float]]],
    lex_scores: Sequence[Mapping[int, float]],
    lex_cost: Mapping[str, float],
    variants: Mapping[str, Mapping[str, Any]],
) -> None:
    path = partial_cache_path(
        dataset=dataset,
        args=args,
        cache_args=cache_args,
        query_start=query_start,
        query_end=query_end,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'format': 'm335_sharded_candidate_partial_v1',
        'config': scorer.candidate_cache_config(dataset=dataset, args=cache_args),
        'dataset': dataset,
        'query_start': int(query_start),
        'query_end': int(query_end),
        'total_queries': int(total_queries),
        'query_ids': list(query_ids),
        'lex_rankings': list(lex_rankings),
        'lex_scores': list(lex_scores),
        'lex_cost': dict(lex_cost),
        'variants': {
            name: {
                'atom_rankings': list(variant['atom_rankings']),
                'atom_scores': list(variant['atom_scores']),
                'atom_cost': dict(variant['atom_cost']),
            }
            for name, variant in variants.items()
        },
    }
    torch.save(payload, path)
    log(f'wrote partial cache path={path}')


def checked_list(values: Sequence[Any], *, label: str) -> list[Any]:
    output = list(values)
    if any(value is None for value in output):
        missing = sum(1 for value in output if value is None)
        raise RuntimeError(f'{label}: missing {missing} rows after merge')
    return output


def merge_partial_caches(
    *,
    dataset: str,
    args: argparse.Namespace,
    cache_args: argparse.Namespace,
    dataset_info: Mapping[str, Any],
    doc_vectors: Sequence[Sequence[tuple[int, float]]],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
) -> None:
    if args.merge_partial_dir is None:
        raise ValueError('--merge-partial-dir is required')
    final_path = scorer.candidate_cache_path(dataset=dataset, args=cache_args)
    if final_path is None:
        raise ValueError('--candidate-cache-dir is required')
    expected_config = scorer.candidate_cache_config(dataset=dataset, args=cache_args)
    partial_paths = sorted(args.merge_partial_dir.glob(
        f'{final_path.stem}.part_*.pt',
    ))
    if not partial_paths:
        raise RuntimeError(f'{dataset}: no partial caches in {args.merge_partial_dir}')
    doc_rows = dataset_info['doc_rows']
    query_rows = dataset_info['query_rows']
    doc_ids = [str(row.get('id')) for row in doc_rows]
    query_ids = [str(row.get('id')) for row in query_rows]
    total_queries = len(query_ids)
    lex_rankings: list[Any] = [None] * total_queries
    lex_scores: list[Any] = [None] * total_queries
    lex_costs: list[tuple[int, Mapping[str, float]]] = []
    variant_names = [name for _ratio, name in ratio_variant_names(args)]
    atom_rankings: dict[str, list[Any]] = {
        name: [None] * total_queries
        for name in variant_names
    }
    atom_scores: dict[str, list[Any]] = {
        name: [None] * total_queries
        for name in variant_names
    }
    atom_costs: dict[str, list[tuple[int, Mapping[str, float]]]] = {
        name: []
        for name in variant_names
    }
    covered = [False] * total_queries
    for path in partial_paths:
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload.get('format') != 'm335_sharded_candidate_partial_v1':
            raise RuntimeError(f'{path}: unexpected partial format')
        if payload.get('config') != expected_config:
            raise RuntimeError(f'{path}: stale or incompatible config')
        if payload.get('dataset') != dataset:
            raise RuntimeError(f'{path}: wrong dataset {payload.get("dataset")}')
        if int(payload.get('total_queries', -1)) != total_queries:
            raise RuntimeError(f'{path}: total query count mismatch')
        start = int(payload['query_start'])
        end = int(payload['query_end'])
        if start < 0 or end > total_queries or start >= end:
            raise RuntimeError(f'{path}: invalid query range {start}:{end}')
        if payload.get('query_ids') != query_ids[start:end]:
            raise RuntimeError(f'{path}: query id range mismatch {start}:{end}')
        if any(covered[start:end]):
            raise RuntimeError(f'{path}: overlapping query range {start}:{end}')
        covered[start:end] = [True] * (end - start)
        row_count = end - start
        lex_rankings[start:end] = payload['lex_rankings']
        lex_scores[start:end] = payload['lex_scores']
        lex_costs.append((row_count, payload['lex_cost']))
        for name in variant_names:
            variant = payload['variants'][name]
            atom_rankings[name][start:end] = variant['atom_rankings']
            atom_scores[name][start:end] = variant['atom_scores']
            atom_costs[name].append((row_count, variant['atom_cost']))
    if not all(covered):
        missing = sum(1 for value in covered if not value)
        raise RuntimeError(f'{dataset}: partial caches missing {missing} queries')
    base_df = atom_df_counts(doc_vectors)
    variants: dict[str, Any] = {}
    for ratio, variant_name in ratio_variant_names(args):
        log(f'merge atom variant={variant_name}')
        pruned_docs = prune_vectors(
            doc_vectors,
            df=base_df,
            doc_count=len(doc_vectors),
            max_df_ratio=ratio,
        )
        pruned_queries = prune_vectors(
            query_vectors,
            df=base_df,
            doc_count=len(doc_vectors),
            max_df_ratio=ratio,
        )
        atom_index = build_atom_index(doc_ids, pruned_docs)
        variants[variant_name] = {
            'doc_vectors': pruned_docs,
            'query_vectors': pruned_queries,
            'df': atom_index['df'],
            'atom_rankings': checked_list(
                atom_rankings[variant_name],
                label=f'{variant_name}.atom_rankings',
            ),
            'atom_scores': checked_list(
                atom_scores[variant_name],
                label=f'{variant_name}.atom_scores',
            ),
            'atom_cost': merge_costs(atom_costs[variant_name]),
            'atom_df': scorer.df_diagnostics(atom_index),
        }
    surface = {
        'doc_ids': doc_ids,
        'query_ids': query_ids,
        'lex_rankings': checked_list(lex_rankings, label='lex_rankings'),
        'lex_scores': checked_list(lex_scores, label='lex_scores'),
        'lex_cost': merge_costs(lex_costs),
        **variants,
    }
    scorer.write_candidate_cache(dataset=dataset, args=cache_args, surface=surface)
    log(f'merged {len(partial_paths)} partial caches into path={final_path}')


def main() -> int:
    args = parse_args()
    if args.query_shard_size <= 0:
        raise ValueError('--query-shard-size must be positive')
    random.seed(args.seed)
    cache_args = scorer_args(args)
    if scorer.load_candidate_cache(dataset=args.dataset, args=cache_args) is not None:
        log(f'candidate cache already valid dataset={args.dataset}')
        return 0
    dataset_args = copy.copy(args)
    if args.split_seed is not None:
        dataset_args.seed = int(args.split_seed)
    dataset_info = prepare_dataset(args.dataset, args=dataset_args)
    cached = scorer.load_surface_cache(dataset=args.dataset, args=cache_args)
    if cached is None:
        raise RuntimeError(
            f'{args.dataset}: valid surface cache is required for sharded build',
        )
    doc_vectors, query_vectors = cached
    if args.merge_partial_dir is not None:
        merge_partial_caches(
            dataset=args.dataset,
            args=args,
            cache_args=cache_args,
            dataset_info=dataset_info,
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
        )
        return 0
    doc_rows = dataset_info['doc_rows']
    query_rows = dataset_info['query_rows']
    doc_ids = [str(row.get('id')) for row in doc_rows]
    query_ids = [str(row.get('id')) for row in query_rows]
    query_start = max(0, int(args.query_start))
    query_end = len(query_rows) if args.query_end is None else int(args.query_end)
    query_end = min(query_end, len(query_rows))
    if query_start >= query_end:
        raise ValueError(f'invalid query range {query_start}:{query_end}')
    if (
        (query_start != 0 or query_end != len(query_rows))
        and args.partial_output_dir is None
    ):
        raise ValueError('partial query ranges require --partial-output-dir')
    doc_index_by_id = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    train_ids = set(dataset_info['train_ids'])
    log(
        f'build lexical index dataset={args.dataset} '
        f'docs={len(doc_rows)} queries={len(query_rows)} '
        f'range={query_start}:{query_end}',
    )
    lexical_index = build_lexical_index(doc_rows)
    base_df = atom_df_counts(doc_vectors)
    variants: dict[str, Any] = {}
    lex_rankings_all: list[list[tuple[str, float]]] | None = None
    lex_scores_all: list[dict[int, float]] | None = None
    lex_cost: dict[str, float] | None = None
    for ratio, variant_name in ratio_variant_names(args):
        log(f'prepare atom variant={variant_name}')
        pruned_docs = prune_vectors(
            doc_vectors,
            df=base_df,
            doc_count=len(doc_vectors),
            max_df_ratio=ratio,
        )
        pruned_queries = prune_vectors(
            query_vectors,
            df=base_df,
            doc_count=len(doc_vectors),
            max_df_ratio=ratio,
        )
        atom_index = build_atom_index(doc_ids, pruned_docs)
        is_first_variant = not variants
        variant_lex_rankings: list[list[tuple[str, float]]] = []
        variant_lex_scores: list[dict[int, float]] = []
        variant_lex_costs: list[tuple[int, Mapping[str, float]]] = []
        atom_rankings_all: list[list[tuple[str, float]]] = []
        atom_scores_all: list[dict[int, float]] = []
        atom_costs: list[tuple[int, Mapping[str, float]]] = []
        for start in range(query_start, query_end, args.query_shard_size):
            end = min(start + args.query_shard_size, len(query_rows))
            end = min(end, query_end)
            log(f'shard variant={variant_name} {start}:{end}')
            lex_rankings, lex_scores, lex_shard_cost = lexical_rankings(
                query_rows[start:end],
                lexical_index,
                top_k=args.candidate_k,
                k1=args.bm25_k1,
                b=args.bm25_b,
            )
            atom_rankings, atom_scores, atom_cost = atom_bm25_rankings(
                pruned_queries[start:end],
                atom_index,
                top_k=args.candidate_k,
                k1=args.bm25_k1,
                b=args.bm25_b,
            )
            compact_lex, compact_atom = build_compact_maps(
                query_ids=query_ids[start:end],
                lex_rankings_rows=lex_rankings,
                atom_rankings_rows=atom_rankings,
                lex_scores_rows=lex_scores,
                atom_scores_rows=atom_scores,
                doc_index_by_id=doc_index_by_id,
                qrels=dataset_info['qrels'],
                train_ids=train_ids,
                candidate_k=args.candidate_k,
                unified_candidate_scales=args.unified_candidate_scale,
            )
            if is_first_variant:
                variant_lex_rankings.extend(lex_rankings)
                variant_lex_scores.extend(compact_lex)
                variant_lex_costs.append((end - start, lex_shard_cost))
            atom_rankings_all.extend(atom_rankings)
            atom_scores_all.extend(compact_atom)
            atom_costs.append((end - start, atom_cost))
        if is_first_variant:
            lex_rankings_all = variant_lex_rankings
            lex_scores_all = variant_lex_scores
            lex_cost = merge_costs(variant_lex_costs)
        variants[variant_name] = {
            'doc_vectors': pruned_docs,
            'query_vectors': pruned_queries,
            'df': atom_index['df'],
            'atom_rankings': atom_rankings_all,
            'atom_scores': atom_scores_all,
            'atom_cost': merge_costs(atom_costs),
            'atom_df': scorer.df_diagnostics(atom_index),
        }
    if lex_rankings_all is None or lex_scores_all is None or lex_cost is None:
        raise RuntimeError(f'{args.dataset}: no candidate variants were built')
    if args.partial_output_dir is not None:
        write_partial_cache(
            dataset=args.dataset,
            args=args,
            cache_args=cache_args,
            query_start=query_start,
            query_end=query_end,
            total_queries=len(query_rows),
            query_ids=query_ids[query_start:query_end],
            lex_rankings=lex_rankings_all,
            lex_scores=lex_scores_all,
            lex_cost=lex_cost,
            variants=variants,
        )
        return 0
    surface = {
        'doc_ids': doc_ids,
        'query_ids': query_ids,
        'lex_rankings': lex_rankings_all,
        'lex_scores': lex_scores_all,
        'lex_cost': lex_cost,
        **variants,
    }
    scorer.write_candidate_cache(
        dataset=args.dataset,
        args=cache_args,
        surface=surface,
    )
    path = scorer.candidate_cache_path(dataset=args.dataset, args=cache_args)
    log(f'wrote sharded compact candidate cache path={path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
