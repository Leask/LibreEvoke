#!/usr/bin/env python3
"""Audit finer multi-assignment M1600 posting capacity before retraining."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import torch

from train_m1600_balanced_discrete_posting import (
    M1565_ROUTE2048,
    SCHEMA,
    BalancedMultiCodePosting,
    DensePool,
    build_group_postings,
    evaluate_source,
    hard_keys,
    overlap_indices,
    resolve_device,
)


AUDIT_SCHEMA = 'm1600_multicode_source_capacity_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-cache', type=Path, required=True)
    parser.add_argument('--validation-cache', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1601)
    parser.add_argument('--groups', type=int, default=8)
    parser.add_argument('--keys-per-group', type=int, default=512)
    parser.add_argument('--adapter-rank', type=int, default=32)
    parser.add_argument('--kmeans-samples', type=int, default=20000)
    parser.add_argument('--kmeans-steps', type=int, default=10)
    parser.add_argument('--query-policies', default='6x1,8x1,8x2,8x4,8x8')
    parser.add_argument('--document-probes', default='1,2')
    parser.add_argument('--oracle-read-budgets', default='0.075,0.15,0.30')
    return parser.parse_args()


def load_pool(path: Path) -> DensePool:
    payload = np.load(path, allow_pickle=False)
    return DensePool(
        queries=payload['queries'],
        documents=payload['documents'],
        candidates=payload['candidates'],
        dense_top256=payload['dense_top256'],
        query_ids=tuple(str(value) for value in payload['query_ids']),
        document_ids=tuple(str(value) for value in payload['document_ids']),
    )


def parse_policies(raw: str) -> tuple[tuple[int, int], ...]:
    output = []
    for value in raw.split(','):
        groups, probes = value.strip().lower().split('x', maxsplit=1)
        output.append((int(groups), int(probes)))
    return tuple(output)


def parse_ints(raw: str) -> tuple[int, ...]:
    return tuple(int(value.strip()) for value in raw.split(',') if value.strip())


def parse_floats(raw: str) -> tuple[float, ...]:
    return tuple(
        float(value.strip()) for value in raw.split(',') if value.strip()
    )


def oracle_query(
    *,
    postings: dict[tuple[int, int], np.ndarray],
    document_keys: np.ndarray,
    dense_top: np.ndarray,
    read_budget: int,
) -> tuple[set[int], int]:
    head = set(int(value) for value in dense_top[:100])
    tail = set(int(value) for value in dense_top[100:256])
    candidate_keys = {
        (group, int(key))
        for document_index in dense_top.tolist()
        for group, values in enumerate(document_keys[int(document_index)])
        for key in values.tolist()
    }
    candidates: set[int] = set()
    reads = 0
    remaining = set(candidate_keys)
    while remaining:
        best_key = None
        best_value = 0.0
        best_cost = 0
        for key in remaining:
            posting = postings.get(key)
            if posting is None or reads + len(posting) > read_budget:
                continue
            values = set(int(value) for value in posting.tolist())
            head_gain = len((values & head) - candidates)
            tail_gain = len((values & tail) - candidates)
            utility = (10.0 * head_gain + tail_gain) / max(len(posting), 1)
            if utility > best_value:
                best_key = key
                best_value = utility
                best_cost = len(posting)
        if best_key is None or best_value <= 0.0:
            break
        posting = postings[best_key]
        candidates.update(int(value) for value in posting.tolist())
        reads += best_cost
        remaining.remove(best_key)
    return candidates, reads


def evaluate_oracle(
    pool: DensePool,
    document_keys: np.ndarray,
    *,
    document_probes: int,
    read_ratio: float,
) -> dict[str, float]:
    postings, df = build_group_postings(
        document_keys,
        document_probes=document_probes,
    )
    overlaps: dict[int, list[float]] = {10: [], 100: [], 256: []}
    reads = []
    unions = []
    budget = max(1, int(read_ratio * len(pool.documents)))
    active_document_keys = document_keys[..., :document_probes]
    for query_index, dense_top in enumerate(pool.dense_top256):
        candidates, read_count = oracle_query(
            postings=postings,
            document_keys=active_document_keys,
            dense_top=dense_top,
            read_budget=budget,
        )
        indices = np.asarray(sorted(candidates), dtype=np.int32)
        if len(indices):
            scores = pool.documents[indices] @ pool.queries[query_index]
            order = np.argsort(-scores, kind='stable')[:256]
            ranking = indices[order].tolist()
        else:
            ranking = []
        dense = dense_top.tolist()
        for depth in overlaps:
            overlaps[depth].append(overlap_indices(ranking, dense, depth))
        reads.append(read_count / len(pool.documents))
        unions.append(len(indices) / len(pool.documents))
    df_ratio = df / len(pool.documents)
    return {
        'dense_overlap_at_10': statistics.fmean(overlaps[10]),
        'dense_overlap_at_100': statistics.fmean(overlaps[100]),
        'dense_overlap_at_256': statistics.fmean(overlaps[256]),
        'posting_read_ratio': statistics.fmean(reads),
        'candidate_union_ratio': statistics.fmean(unions),
        'max_df_ratio': float(df_ratio.max()),
        'p99_df_ratio': float(np.percentile(df_ratio, 99)),
    }


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1600 Multi-Code Source Capacity Audit',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '## Deterministic Query Policies',
        '',
        '| Doc keys | Query policy | O@100 | O@256 | Reads | Union | Max DF |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for document_probes, policies in summary['deterministic'].items():
        for policy, row in policies.items():
            lines.append(
                f'| {document_probes} | {policy} | '
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{row['posting_read_ratio']:.6f}x | "
                f"{row['candidate_union_ratio']:.6f} | "
                f"{row['max_df_ratio']:.6f} |"
            )
    lines.extend(
        [
            '',
            '## Dense-Teacher Source Oracle',
            '',
            '| Doc keys | Read cap | O@100 | O@256 | Reads | Union |',
            '| ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for document_probes, budgets in summary['oracle'].items():
        for budget, row in budgets.items():
            lines.append(
                f'| {document_probes} | {budget}x | '
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{row['posting_read_ratio']:.6f}x | "
                f"{row['candidate_union_ratio']:.6f} |"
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
    train_pool = load_pool(args.train_cache)
    validation_pool = load_pool(args.validation_cache)
    model = BalancedMultiCodePosting(
        train_pool.documents.shape[1],
        groups=args.groups,
        keys_per_group=args.keys_per_group,
        adapter_rank=args.adapter_rank,
        seed=args.seed,
    ).to(device)
    model.initialize_codebooks(
        torch.from_numpy(train_pool.documents).to(device),
        samples=args.kmeans_samples,
        steps=args.kmeans_steps,
        seed=args.seed,
    )
    policies = parse_policies(args.query_policies)
    document_probe_values = parse_ints(args.document_probes)
    deterministic = {}
    for document_probes in document_probe_values:
        deterministic[str(document_probes)] = evaluate_source(
            model,
            validation_pool,
            device=device,
            policies=policies,
            document_probes=document_probes,
        )
    max_document_probes = max(document_probe_values)
    document_keys, _ = hard_keys(
        model,
        validation_pool.documents,
        device=device,
        top_keys=max_document_probes,
    )
    oracle = {}
    for document_probes in document_probe_values:
        oracle[str(document_probes)] = {}
        for read_ratio in parse_floats(args.oracle_read_budgets):
            oracle[str(document_probes)][f'{read_ratio:.3f}'] = evaluate_oracle(
                validation_pool,
                document_keys,
                document_probes=document_probes,
                read_ratio=read_ratio,
            )
    deterministic_rows = [
        row
        for policies_by_doc in deterministic.values()
        for row in policies_by_doc.values()
        if row['posting_read_ratio'] <= 0.30
    ]
    oracle_rows = [
        row
        for budgets in oracle.values()
        for row in budgets.values()
        if row['posting_read_ratio'] <= 0.30
    ]
    best_deterministic = max(
        deterministic_rows,
        key=lambda row: (
            min(
                row['dense_overlap_at_100'] / 0.95,
                row['dense_overlap_at_256'] / 0.90,
            ),
            -row['posting_read_ratio'],
        ),
    )
    best_oracle = max(
        oracle_rows,
        key=lambda row: (
            min(
                row['dense_overlap_at_100'] / 0.95,
                row['dense_overlap_at_256'] / 0.90,
            ),
            -row['posting_read_ratio'],
        ),
    )
    gate = {
        'oracle_dense_equivalence': (
            best_oracle['dense_overlap_at_100'] >= 0.95
            and best_oracle['dense_overlap_at_256'] >= 0.90
        ),
        'deterministic_dense_equivalence': (
            best_deterministic['dense_overlap_at_100'] >= 0.95
            and best_deterministic['dense_overlap_at_256'] >= 0.90
        ),
        'deterministic_beats_m1565_o100': (
            best_deterministic['dense_overlap_at_100']
            > M1565_ROUTE2048['dense_overlap_at_100']
        ),
        'deterministic_beats_m1565_o256': (
            best_deterministic['dense_overlap_at_256']
            > M1565_ROUTE2048['dense_overlap_at_256']
        ),
        'max_read_budget': 0.30,
    }
    if gate['deterministic_dense_equivalence']:
        decision = 'authorize_direct_cross_corpus_audit'
    elif gate['oracle_dense_equivalence']:
        decision = 'authorize_balanced_query_router_training'
    else:
        decision = 'stop_multicode_source'
    torch.save(
        {
            'schema': f'{SCHEMA}_capacity_initialization_v1',
            'audit_schema': AUDIT_SCHEMA,
            'model': model.state_dict(),
            'dimension': model.dimension,
            'groups': model.groups,
            'keys_per_group': model.keys_per_group,
            'adapter_rank': args.adapter_rank,
        },
        args.output_dir / 'codebook-initial.pt',
    )
    summary = {
        'schema': AUDIT_SCHEMA,
        'decision': decision,
        'config': vars(args) | {
            'train_cache': str(args.train_cache),
            'validation_cache': str(args.validation_cache),
            'output_dir': str(args.output_dir),
        },
        'deterministic': deterministic,
        'oracle': oracle,
        'best_deterministic': best_deterministic,
        'best_oracle': best_oracle,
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
    print(json.dumps({'decision': decision, 'gate': gate}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
