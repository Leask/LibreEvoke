#!/usr/bin/env python3
"""Audit frozen-base additive residual key capacity and observability."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from train_m1600_balanced_discrete_posting import (
    DensePool,
    build_group_postings,
    hard_keys,
    resolve_device,
    source_signature,
)
from train_m1600_balanced_query_router import load_pool, load_source
from train_m1722_residual_native_router import (
    BM25Surface,
    fixed_overlap,
    load_or_build_bm25,
    valid_bm25_indices,
)


SCHEMA = 'm1727_additive_residual_namespace_v1'


@dataclass(frozen=True)
class KeySurface:
    query_keys: np.ndarray
    document_keys: np.ndarray
    query_scores: np.ndarray
    postings: tuple[np.ndarray, ...]
    costs: np.ndarray
    groups: int
    keys_per_group: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-cache', type=Path, required=True)
    parser.add_argument('--validation-text-data', type=Path, required=True)
    parser.add_argument('--codebook-checkpoint', type=Path, required=True)
    parser.add_argument('--bm25-cache', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--bm25-top', type=int, default=256)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--base-probes', type=int, default=8)
    parser.add_argument('--read-cap', type=float, default=0.18)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1727] {message}', flush=True)


def flatten_key(group: int, key: int, keys_per_group: int) -> int:
    return group * keys_per_group + key


def unflatten_key(key_id: int, keys_per_group: int) -> tuple[int, int]:
    return divmod(key_id, keys_per_group)


@torch.no_grad()
def query_logits(
    model: Any,
    queries: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    rows = []
    for start in range(0, len(queries), batch_size):
        values = torch.from_numpy(queries[start:start + batch_size]).to(device)
        logits = model.logits(values)
        rows.append(logits.cpu().numpy().reshape(len(values), -1))
    return np.concatenate(rows).astype(np.float32, copy=False)


def build_key_surface(
    model: Any,
    pool: DensePool,
    *,
    device: torch.device,
    base_probes: int,
) -> KeySurface:
    query_keys, _query_confidence = hard_keys(
        model,
        pool.queries,
        device=device,
        top_keys=base_probes,
    )
    document_keys, _document_confidence = hard_keys(
        model,
        pool.documents,
        device=device,
        top_keys=1,
    )
    grouped_postings, _df = build_group_postings(
        document_keys,
        document_probes=1,
    )
    vocabulary = model.groups * model.keys_per_group
    postings = []
    costs = np.zeros((vocabulary,), dtype=np.int32)
    for key_id in range(vocabulary):
        group, key = unflatten_key(key_id, model.keys_per_group)
        posting = grouped_postings.get((group, key))
        if posting is None:
            posting = np.empty((0,), dtype=np.int32)
        postings.append(posting)
        costs[key_id] = len(posting)
    return KeySurface(
        query_keys=query_keys,
        document_keys=document_keys,
        query_scores=query_logits(
            model,
            pool.queries,
            device=device,
        ),
        postings=tuple(postings),
        costs=costs,
        groups=model.groups,
        keys_per_group=model.keys_per_group,
    )


def base_key_ids(
    query_keys: np.ndarray,
    *,
    keys_per_group: int,
) -> tuple[int, ...]:
    values = []
    for group in range(query_keys.shape[0]):
        for key in query_keys[group].tolist():
            values.append(flatten_key(group, int(key), keys_per_group))
    return tuple(values)


def posting_union(
    key_ids: Iterable[int],
    postings: Sequence[np.ndarray],
) -> set[int]:
    documents: set[int] = set()
    for key_id in key_ids:
        documents.update(int(value) for value in postings[key_id].tolist())
    return documents


def weighted_gain(mask: int, weights: Sequence[float]) -> float:
    gain = 0.0
    while mask:
        bit = mask & -mask
        gain += float(weights[bit.bit_length() - 1])
        mask ^= bit
    return gain


def greedy_residual_keys(
    dense_top: np.ndarray,
    base_candidates: set[int],
    document_keys: np.ndarray,
    costs: np.ndarray,
    excluded_keys: set[int],
    *,
    keys_per_group: int,
    read_budget: int,
) -> list[int]:
    masks: dict[int, int] = {}
    weights: list[float] = []
    for rank, document_index_raw in enumerate(dense_top.tolist()):
        document_index = int(document_index_raw)
        if document_index in base_candidates:
            continue
        position = len(weights)
        weights.append(10.0 if rank < 100 else 1.0)
        bit = 1 << position
        for group, key_raw in enumerate(
            document_keys[document_index, :, 0].tolist()
        ):
            key_id = flatten_key(group, int(key_raw), keys_per_group)
            if key_id in excluded_keys:
                continue
            masks[key_id] = masks.get(key_id, 0) | bit

    uncovered = (1 << len(weights)) - 1 if weights else 0
    remaining = set(masks)
    selected = []
    reads = 0
    while uncovered and remaining:
        best_key = None
        best_utility = 0.0
        best_cost = 0
        for key_id in remaining:
            cost = int(costs[key_id])
            if cost <= 0 or reads + cost > read_budget:
                continue
            gain = weighted_gain(masks[key_id] & uncovered, weights)
            utility = gain / cost
            if utility > best_utility:
                best_key = key_id
                best_utility = utility
                best_cost = cost
        if best_key is None or best_utility <= 0.0:
            break
        selected.append(best_key)
        reads += best_cost
        uncovered &= ~masks[best_key]
        remaining.remove(best_key)
    return selected


def logit_residual_keys(
    scores: np.ndarray,
    costs: np.ndarray,
    excluded_keys: set[int],
    *,
    read_budget: int,
) -> list[int]:
    selected = []
    reads = 0
    for key_id_raw in np.argsort(-scores, kind='stable').tolist():
        key_id = int(key_id_raw)
        if key_id in excluded_keys:
            continue
        cost = int(costs[key_id])
        if cost <= 0 or reads + cost > read_budget:
            continue
        selected.append(key_id)
        reads += cost
    return selected


def rank_with_dense(
    pool: DensePool,
    query_index: int,
    candidates: set[int],
) -> list[int]:
    candidate = np.asarray(sorted(candidates), dtype=np.int32)
    if not len(candidate):
        return []
    scores = pool.documents[candidate] @ pool.queries[query_index]
    order = np.argsort(-scores, kind='stable')[:256]
    return candidate[order].tolist()


def binary_auc(scores: np.ndarray, positives: set[int]) -> float | None:
    if not positives or len(positives) == len(scores):
        return None
    order = np.argsort(scores, kind='stable')
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(scores) + 1)
    positive_ranks = sum(int(ranks[index]) for index in positives)
    positive_count = len(positives)
    negative_count = len(scores) - positive_count
    return (
        positive_ranks - positive_count * (positive_count + 1) / 2
    ) / (positive_count * negative_count)


def mean_or_zero(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def evaluate(
    pool: DensePool,
    bm25: BM25Surface,
    surface: KeySurface,
    *,
    read_cap: float,
) -> dict[str, Any]:
    metrics = {
        name: {
            'overlap_100': [],
            'overlap_256': [],
            'recovery_100': [],
            'recovery_256': [],
            'reads': [],
            'incremental_reads': [],
            'candidate_ratio': [],
            'selected_keys': [],
        }
        for name in ('base', 'oracle', 'frozen_logit')
    }
    aucs = []
    matched_recalls = []
    reciprocal_ranks = []
    document_count = len(pool.documents)
    base_read_counts = [
        sum(
            int(surface.costs[key_id])
            for key_id in base_key_ids(
                keys,
                keys_per_group=surface.keys_per_group,
            )
        )
        for keys in surface.query_keys
    ]
    base_mean_ratio = mean_or_zero(base_read_counts) / document_count
    incremental_limit = max(
        int((read_cap - base_mean_ratio) * document_count),
        0,
    )

    for query_index, dense_top in enumerate(pool.dense_top256):
        base_ids = base_key_ids(
            surface.query_keys[query_index],
            keys_per_group=surface.keys_per_group,
        )
        base_id_set = set(base_ids)
        base_semantic = posting_union(base_ids, surface.postings)
        bm25_set = {
            int(value)
            for value in valid_bm25_indices(bm25, query_index).tolist()
        }
        base_candidates = base_semantic | bm25_set
        base_reads = base_read_counts[query_index]
        oracle_keys = greedy_residual_keys(
            dense_top,
            base_candidates,
            surface.document_keys,
            surface.costs,
            base_id_set,
            keys_per_group=surface.keys_per_group,
            read_budget=incremental_limit,
        )
        logit_keys = logit_residual_keys(
            surface.query_scores[query_index],
            surface.costs,
            base_id_set,
            read_budget=incremental_limit,
        )

        available_scores = surface.query_scores[query_index].copy()
        available_scores[list(base_id_set)] = -np.inf
        oracle_set = set(oracle_keys)
        if oracle_set:
            finite = np.flatnonzero(np.isfinite(available_scores))
            remap = {int(key): offset for offset, key in enumerate(finite)}
            local_positive = {remap[key] for key in oracle_set}
            auc = binary_auc(available_scores[finite], local_positive)
            if auc is not None:
                aucs.append(auc)
            ordered = np.argsort(-available_scores, kind='stable')
            matched = set(int(value) for value in ordered[:len(oracle_set)])
            matched_recalls.append(len(matched & oracle_set) / len(oracle_set))
            positions = np.flatnonzero(np.isin(ordered, list(oracle_set)))
            if len(positions):
                reciprocal_ranks.append(1.0 / (int(positions[0]) + 1))

        variants = {
            'base': ([], base_candidates),
            'oracle': (
                oracle_keys,
                base_candidates | posting_union(oracle_keys, surface.postings),
            ),
            'frozen_logit': (
                logit_keys,
                base_candidates | posting_union(logit_keys, surface.postings),
            ),
        }
        dense_list = dense_top.tolist()
        for name, (extra_keys, candidates) in variants.items():
            ranking = rank_with_dense(pool, query_index, candidates)
            semantic = base_semantic | posting_union(
                extra_keys,
                surface.postings,
            )
            extra_reads = sum(
                int(surface.costs[key_id]) for key_id in extra_keys
            )
            for depth in (100, 256):
                metrics[name][f'overlap_{depth}'].append(
                    fixed_overlap(ranking, dense_list, depth)
                )
                residual = set(dense_list[:depth]) - bm25_set
                metrics[name][f'recovery_{depth}'].append(
                    len(residual & semantic) / max(len(residual), 1)
                )
            metrics[name]['reads'].append(
                (base_reads + extra_reads) / document_count
            )
            metrics[name]['incremental_reads'].append(
                extra_reads / document_count
            )
            metrics[name]['candidate_ratio'].append(
                len(candidates) / document_count
            )
            metrics[name]['selected_keys'].append(len(extra_keys))

        if (query_index + 1) % 100 == 0:
            log(f'evaluated {query_index + 1} queries')

    result = {}
    for name, values in metrics.items():
        result[name] = {
            'unified_overlap_at_100': mean_or_zero(values['overlap_100']),
            'unified_overlap_at_256': mean_or_zero(values['overlap_256']),
            'residual_recovery_at_100': mean_or_zero(
                values['recovery_100']
            ),
            'residual_recovery_at_256': mean_or_zero(
                values['recovery_256']
            ),
            'semantic_posting_read_ratio': mean_or_zero(values['reads']),
            'incremental_read_ratio': mean_or_zero(
                values['incremental_reads']
            ),
            'candidate_union_ratio': mean_or_zero(
                values['candidate_ratio']
            ),
            'selected_extra_keys_mean': mean_or_zero(
                values['selected_keys']
            ),
            'max_df_ratio': float(
                surface.costs.max(initial=0) / max(document_count, 1)
            ),
        }
    result['observability'] = {
        'oracle_key_auc': mean_or_zero(aucs),
        'oracle_key_matched_count_recall': mean_or_zero(matched_recalls),
        'oracle_key_mean_reciprocal_rank': mean_or_zero(reciprocal_ranks),
        'queries_with_oracle_keys': len(aucs),
    }
    result['budget'] = {
        'base_mean_read_ratio': base_mean_ratio,
        'fixed_incremental_read_ratio': (
            incremental_limit / max(document_count, 1)
        ),
        'fixed_incremental_posting_reads': incremental_limit,
    }
    return result


def gains(
    candidate: Mapping[str, float],
    base: Mapping[str, float],
) -> dict[str, float]:
    names = (
        'unified_overlap_at_100',
        'unified_overlap_at_256',
        'residual_recovery_at_100',
        'residual_recovery_at_256',
    )
    return {name: candidate[name] - base[name] for name in names}


def gain_capture(
    observed: Mapping[str, float],
    oracle: Mapping[str, float],
) -> dict[str, float]:
    result = {}
    for name, oracle_gain in oracle.items():
        result[name] = (
            observed[name] / oracle_gain if oracle_gain > 1.0e-12 else 0.0
        )
    return result


def decide(result: Mapping[str, Any], read_cap: float) -> tuple[str, dict[str, Any]]:
    base = result['base']
    oracle = result['oracle']
    observed = result['frozen_logit']
    oracle_gain = gains(oracle, base)
    observed_gain = gains(observed, base)
    capture = gain_capture(observed_gain, oracle_gain)
    observability = result['observability']
    gate = {
        'capacity_o100': oracle_gain['unified_overlap_at_100'] >= 0.01,
        'capacity_o256': oracle_gain['unified_overlap_at_256'] >= 0.005,
        'capacity_r100': oracle_gain['residual_recovery_at_100'] >= 0.01,
        'capacity_r256': oracle_gain['residual_recovery_at_256'] >= 0.005,
        'capacity_read': oracle['semantic_posting_read_ratio'] <= read_cap,
        'capacity_max_df': oracle['max_df_ratio'] <= 0.02,
        'capture_o100': capture['unified_overlap_at_100'] >= 0.20,
        'capture_o256': capture['unified_overlap_at_256'] >= 0.20,
        'observable_auc': observability['oracle_key_auc'] >= 0.60,
        'observable_recall': (
            observability['oracle_key_matched_count_recall'] >= 0.10
        ),
        'frozen_logit_read': (
            observed['semantic_posting_read_ratio'] <= read_cap
        ),
        'frozen_logit_max_df': observed['max_df_ratio'] <= 0.02,
        'oracle_gains': oracle_gain,
        'frozen_logit_gains': observed_gain,
        'frozen_logit_gain_capture': capture,
    }
    capacity_names = [
        'capacity_o100',
        'capacity_o256',
        'capacity_r100',
        'capacity_r256',
        'capacity_read',
        'capacity_max_df',
    ]
    if not all(bool(gate[name]) for name in capacity_names):
        return 'stop_additive_same_source_capacity', gate
    direct = bool(
        gate['capture_o100']
        and gate['capture_o256']
        and gate['frozen_logit_read']
        and gate['frozen_logit_max_df']
    )
    trainable = bool(gate['observable_auc'] and gate['observable_recall'])
    if direct:
        return 'authorize_native_frozen_logit_expansion', gate
    if trainable:
        return 'authorize_residual_only_router_canary', gate
    return 'stop_additive_same_source_unobservable', gate


def render(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1727 Additive Residual Namespace Audit',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Policy | O@100 | O@256 | R@100 | R@256 | Reads | Extra reads | Extra keys |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name in ('base', 'oracle', 'frozen_logit'):
        row = summary['result'][name]
        lines.append(
            f'| {name} | {row["unified_overlap_at_100"]:.6f} | '
            f'{row["unified_overlap_at_256"]:.6f} | '
            f'{row["residual_recovery_at_100"]:.6f} | '
            f'{row["residual_recovery_at_256"]:.6f} | '
            f'{row["semantic_posting_read_ratio"]:.6f}x | '
            f'{row["incremental_read_ratio"]:.6f}x | '
            f'{row["selected_extra_keys_mean"]:.3f} |'
        )
    lines.extend(
        [
            '',
            '## Observability',
            '',
            '```json',
            json.dumps(
                summary['result']['observability'],
                indent=2,
                sort_keys=True,
            ),
            '```',
            '',
            '## Gate',
            '',
            '```json',
            json.dumps(summary['gate'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    device = resolve_device(args.device)
    pool = load_pool(args.validation_cache)
    bm25 = load_or_build_bm25(
        args.bm25_cache,
        text_data=args.validation_text_data,
        dense_cache=args.validation_cache,
        pool=pool,
        documents_per_row=args.documents_per_row,
        top_k=args.bm25_top,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    model = load_source(args.codebook_checkpoint, device=device)
    surface = build_key_surface(
        model,
        pool,
        device=device,
        base_probes=args.base_probes,
    )
    result = evaluate(pool, bm25, surface, read_cap=args.read_cap)
    decision, gate = decide(result, args.read_cap)
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'base_probes': args.base_probes,
            'read_cap': args.read_cap,
        },
        'inputs': {
            'validation_cache': source_signature(args.validation_cache),
            'validation_text_data': source_signature(
                args.validation_text_data
            ),
            'codebook_checkpoint': source_signature(
                args.codebook_checkpoint
            ),
        },
        'result': result,
        'gate': gate,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    log(f'completed decision={decision}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
