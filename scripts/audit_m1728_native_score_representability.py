#!/usr/bin/env python3
"""Audit native posting scores over the frozen M1727 expansion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

import numpy as np

from audit_m1727_additive_residual_namespace import (
    base_key_ids,
    build_key_surface,
    logit_residual_keys,
    posting_union,
    rank_with_dense,
)
from train_m1600_balanced_discrete_posting import resolve_device, source_signature
from train_m1600_balanced_query_router import load_pool, load_source
from train_m1722_residual_native_router import (
    fixed_overlap,
    load_or_build_bm25,
    valid_bm25_indices,
)


SCHEMA = 'm1728_native_score_representability_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-cache', type=Path, required=True)
    parser.add_argument('--validation-text-data', type=Path, required=True)
    parser.add_argument('--codebook-checkpoint', type=Path, required=True)
    parser.add_argument('--bm25-cache', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--base-probes', type=int, default=8)
    parser.add_argument('--read-cap', type=float, default=0.18)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1728] {message}', flush=True)


def document_key_ids(
    document_keys: np.ndarray,
    *,
    keys_per_group: int,
) -> np.ndarray:
    groups = np.arange(document_keys.shape[1], dtype=np.int32)
    return groups[None, :] * keys_per_group + document_keys[:, :, 0]


def native_scores(
    candidates: np.ndarray,
    selected_keys: Sequence[int],
    query_scores: np.ndarray,
    document_keys: np.ndarray,
    *,
    score_kind: str,
) -> np.ndarray:
    selected = np.zeros((len(query_scores),), dtype=np.bool_)
    selected[np.asarray(selected_keys, dtype=np.int32)] = True
    keys = document_keys[candidates]
    active = selected[keys]
    if score_kind == 'key_hit_count':
        return active.sum(axis=1).astype(np.float32)
    if score_kind == 'query_logit_sum':
        return (query_scores[keys] * active).sum(axis=1)
    raise ValueError(f'unknown score kind: {score_kind}')


def rank_native(
    candidates: set[int],
    selected_keys: Sequence[int],
    query_scores: np.ndarray,
    document_keys: np.ndarray,
    *,
    score_kind: str,
) -> list[int]:
    values = np.asarray(sorted(candidates), dtype=np.int32)
    if not len(values):
        return []
    scores = native_scores(
        values,
        selected_keys,
        query_scores,
        document_keys,
        score_kind=score_kind,
    )
    order = np.lexsort((values, -scores))[:256]
    return values[order].tolist()


def mean_or_zero(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def evaluate(
    pool: Any,
    bm25: Any,
    surface: Any,
    *,
    read_cap: float,
) -> dict[str, Any]:
    flat_documents = document_key_ids(
        surface.document_keys,
        keys_per_group=surface.keys_per_group,
    )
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
    document_count = len(pool.documents)
    base_mean_ratio = mean_or_zero(base_read_counts) / document_count
    incremental_limit = max(
        int((read_cap - base_mean_ratio) * document_count),
        0,
    )
    names = (
        'dense_upper_base',
        'dense_upper_expanded',
        'key_hit_count_base',
        'key_hit_count_expanded',
        'query_logit_sum_base',
        'query_logit_sum_expanded',
    )
    rows = {
        name: {depth: [] for depth in (10, 100, 256)}
        for name in names
    }
    expanded_reads = []

    for query_index, dense_top in enumerate(pool.dense_top256):
        base_ids = base_key_ids(
            surface.query_keys[query_index],
            keys_per_group=surface.keys_per_group,
        )
        base_set = set(base_ids)
        extra = logit_residual_keys(
            surface.query_scores[query_index],
            surface.costs,
            base_set,
            read_budget=incremental_limit,
        )
        expanded_ids = (*base_ids, *extra)
        bm25_set = {
            int(value)
            for value in valid_bm25_indices(bm25, query_index).tolist()
        }
        base_candidates = posting_union(base_ids, surface.postings) | bm25_set
        expanded_candidates = (
            base_candidates | posting_union(extra, surface.postings)
        )
        rankings = {
            'dense_upper_base': rank_with_dense(
                pool,
                query_index,
                base_candidates,
            ),
            'dense_upper_expanded': rank_with_dense(
                pool,
                query_index,
                expanded_candidates,
            ),
            'key_hit_count_base': rank_native(
                base_candidates,
                base_ids,
                surface.query_scores[query_index],
                flat_documents,
                score_kind='key_hit_count',
            ),
            'key_hit_count_expanded': rank_native(
                expanded_candidates,
                expanded_ids,
                surface.query_scores[query_index],
                flat_documents,
                score_kind='key_hit_count',
            ),
            'query_logit_sum_base': rank_native(
                base_candidates,
                base_ids,
                surface.query_scores[query_index],
                flat_documents,
                score_kind='query_logit_sum',
            ),
            'query_logit_sum_expanded': rank_native(
                expanded_candidates,
                expanded_ids,
                surface.query_scores[query_index],
                flat_documents,
                score_kind='query_logit_sum',
            ),
        }
        dense_list = dense_top.tolist()
        for name, ranking in rankings.items():
            for depth in (10, 100, 256):
                rows[name][depth].append(
                    fixed_overlap(ranking, dense_list, depth)
                )
        extra_reads = sum(int(surface.costs[key_id]) for key_id in extra)
        expanded_reads.append(
            (base_read_counts[query_index] + extra_reads) / document_count
        )
        if (query_index + 1) % 100 == 0:
            log(f'evaluated {query_index + 1} queries')

    result = {
        name: {
            f'unified_overlap_at_{depth}': mean_or_zero(values[depth])
            for depth in (10, 100, 256)
        }
        for name, values in rows.items()
    }
    result['cost'] = {
        'base_mean_read_ratio': base_mean_ratio,
        'expanded_mean_read_ratio': mean_or_zero(expanded_reads),
        'fixed_incremental_posting_reads': incremental_limit,
        'max_df_ratio': float(
            surface.costs.max(initial=0) / max(document_count, 1)
        ),
    }
    return result


def score_gate(
    result: Mapping[str, Any],
    score_kind: str,
) -> dict[str, float | bool]:
    upper_base = result['dense_upper_base']
    upper_expanded = result['dense_upper_expanded']
    base = result[f'{score_kind}_base']
    expanded = result[f'{score_kind}_expanded']
    upper_gain_100 = (
        upper_expanded['unified_overlap_at_100']
        - upper_base['unified_overlap_at_100']
    )
    upper_gain_256 = (
        upper_expanded['unified_overlap_at_256']
        - upper_base['unified_overlap_at_256']
    )
    gain_100 = (
        expanded['unified_overlap_at_100']
        - base['unified_overlap_at_100']
    )
    gain_256 = (
        expanded['unified_overlap_at_256']
        - base['unified_overlap_at_256']
    )
    capture_100 = gain_100 / max(upper_gain_100, 1.0e-12)
    capture_256 = gain_256 / max(upper_gain_256, 1.0e-12)
    return {
        'o10_non_regression': (
            expanded['unified_overlap_at_10']
            >= base['unified_overlap_at_10'] - 0.001
        ),
        'o100_gain': gain_100,
        'o256_gain': gain_256,
        'o100_gain_positive': gain_100 > 0.0,
        'o256_gain_positive': gain_256 > 0.0,
        'o100_gain_capture': capture_100,
        'o256_gain_capture': capture_256,
        'o100_capture_pass': capture_100 >= 0.50,
        'o256_capture_pass': capture_256 >= 0.50,
    }


def decide(result: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    gates = {
        kind: score_gate(result, kind)
        for kind in ('key_hit_count', 'query_logit_sum')
    }
    cost = result['cost']
    cost_gate = {
        'read_pass': cost['expanded_mean_read_ratio'] <= 0.18,
        'max_df_pass': cost['max_df_ratio'] <= 0.02,
    }
    required = (
        'o10_non_regression',
        'o100_gain_positive',
        'o256_gain_positive',
        'o100_capture_pass',
        'o256_capture_pass',
    )
    passing = [
        kind
        for kind, gate in gates.items()
        if all(bool(gate[name]) for name in required)
    ]
    if passing and all(cost_gate.values()):
        decision = 'authorize_global_posting_score_calibration'
    else:
        decision = 'stop_additive_native_score_unrepresentable'
    return decision, {
        'scores': gates,
        'cost': cost_gate,
        'passing_scores': passing,
    }


def render(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1728 Native Score Representability Audit',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Surface | O@10 | O@100 | O@256 |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name, row in summary['result'].items():
        if name == 'cost':
            continue
        lines.append(
            f'| {name} | {row["unified_overlap_at_10"]:.6f} | '
            f'{row["unified_overlap_at_100"]:.6f} | '
            f'{row["unified_overlap_at_256"]:.6f} |'
        )
    lines.extend(
        [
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
        top_k=256,
        k1=0.9,
        b=0.4,
    )
    model = load_source(args.codebook_checkpoint, device=device)
    surface = build_key_surface(
        model,
        pool,
        device=device,
        base_probes=args.base_probes,
    )
    result = evaluate(pool, bm25, surface, read_cap=args.read_cap)
    decision, gate = decide(result)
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
