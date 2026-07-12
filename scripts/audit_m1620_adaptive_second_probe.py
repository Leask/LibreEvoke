#!/usr/bin/env python3
"""Audit adaptive second-probe actions over the locked M1610B source."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from audit_m1610_token_query_budget import load_model, load_tokens
from train_m1600_balanced_discrete_posting import resolve_device
from train_m1610_contextual_token_source import (
    DensePool,
    build_postings,
    load_dense_pool,
    parse_read_ratios,
    rank_candidates,
    route_tokens,
)


SCHEMA = 'm1620_adaptive_second_probe_v2'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense-cache-dir', type=Path, required=True)
    parser.add_argument('--token-cache-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--query-topk', type=int, default=2)
    parser.add_argument('--document-topk', type=int, default=2)
    parser.add_argument('--first-probe-ratio', type=float, default=0.03)
    parser.add_argument('--evidence-depths', default='8,32')
    parser.add_argument('--action-limit', type=int, default=128)
    parser.add_argument('--read-ratios', default='0.075,0.15')
    return parser.parse_args()


def parse_positive_ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(value.strip()) for value in raw.split(',') if value)
    if not values or any(value <= 0 for value in values):
        raise ValueError('values must be positive integers')
    return values


def as_map(route: tuple[np.ndarray, np.ndarray]) -> dict[int, float]:
    keys, weights = route
    return {
        int(key): float(weight)
        for key, weight in zip(keys.tolist(), weights.tolist())
    }


def consume_keys(
    postings: dict[int, np.ndarray],
    keys: list[int],
    *,
    budget: int,
) -> tuple[set[int], int]:
    candidates: set[int] = set()
    reads = 0
    for key in keys:
        posting = postings.get(int(key))
        if posting is None or reads + len(posting) > budget:
            continue
        candidates.update(int(value) for value in posting.tolist())
        reads += len(posting)
    return candidates, reads


def score_first_probe_documents(
    query_route: tuple[np.ndarray, np.ndarray],
    document_routes: list[tuple[np.ndarray, np.ndarray]],
    candidates: set[int],
) -> list[tuple[int, float]]:
    query = as_map(query_route)
    scored = []
    for document in candidates:
        score = sum(
            query.get(key, 0.0) * weight
            for key, weight in as_map(document_routes[document]).items()
        )
        scored.append((document, score))
    return sorted(scored, key=lambda item: (-item[1], item[0]))


def normalized_score_evidence(
    ranked: list[tuple[int, float]],
) -> list[float]:
    if not ranked:
        return []
    scores = np.asarray([score for _document, score in ranked], dtype=np.float64)
    scale = max(float(scores.std()), 1.0e-6)
    logits = np.clip((scores - scores.max()) / scale, -30.0, 0.0)
    weights = np.exp(logits)
    total = float(weights.sum())
    if total <= 0.0:
        return [1.0 / len(ranked)] * len(ranked)
    return (weights / total).tolist()


def bridge_actions(
    seed_route: tuple[np.ndarray, np.ndarray],
    document_routes: list[tuple[np.ndarray, np.ndarray]],
    ranked_documents: list[tuple[int, float]],
    df: np.ndarray,
    *,
    corpus_size: int,
    depth: int,
    limit: int,
    policy: str,
) -> list[tuple[int, float]]:
    seed = set(int(value) for value in seed_route[0].tolist())
    evidence_rows = ranked_documents[:depth]
    score_evidence = normalized_score_evidence(evidence_rows)
    action_scores: dict[int, float] = {}
    for rank, ((document, _score), score_weight) in enumerate(
        zip(evidence_rows, score_evidence)
    ):
        if policy == 'rank_idf':
            evidence = 1.0 / math.log2(rank + 2.0)
        elif policy == 'score_idf':
            evidence = score_weight
        else:
            raise ValueError(f'unsupported bridge policy: {policy}')
        for key, impact in as_map(document_routes[document]).items():
            if key in seed or df[key] <= 0:
                continue
            idf = math.log((corpus_size + 1.0) / (float(df[key]) + 1.0))
            action_scores[key] = action_scores.get(key, 0.0) + (
                evidence * max(impact, 0.0) * max(idf, 0.0)
            )
    ordered = sorted(
        action_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return ordered[:limit]


def oracle_actions_after_seed(
    postings: dict[int, np.ndarray],
    document_routes: list[tuple[np.ndarray, np.ndarray]],
    dense_top: np.ndarray,
    seed_keys: list[int],
    *,
    budget: int,
) -> list[int]:
    candidates, reads = consume_keys(postings, seed_keys, budget=budget)
    head = set(int(value) for value in dense_top[:100].tolist())
    tail = set(int(value) for value in dense_top[100:256].tolist())
    remaining = {
        int(key)
        for document in dense_top.tolist()
        for key in document_routes[int(document)][0].tolist()
        if int(key) not in seed_keys
    }
    selected = []
    while remaining:
        best_key = None
        best_utility = 0.0
        for key in remaining:
            posting = postings.get(key)
            if posting is None or reads + len(posting) > budget:
                continue
            values = set(int(value) for value in posting.tolist())
            gain = 10 * len((values & head) - candidates)
            gain += len((values & tail) - candidates)
            utility = gain / max(len(posting), 1)
            if utility > best_utility:
                best_key = key
                best_utility = utility
        if best_key is None or best_utility <= 0.0:
            break
        posting = postings[best_key]
        candidates.update(int(value) for value in posting.tolist())
        reads += len(posting)
        selected.append(best_key)
        remaining.remove(best_key)
    return selected


def expanded_routes(
    pool: DensePool,
    query_routes: list[tuple[np.ndarray, np.ndarray]],
    document_routes: list[tuple[np.ndarray, np.ndarray]],
    *,
    key_count: int,
    first_probe_ratio: float,
    evidence_depth: int,
    action_limit: int,
    policy: str,
    oracle_budget_ratio: float,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray]],
    list[tuple[np.ndarray, np.ndarray]],
    dict[str, float],
]:
    postings, df = build_postings(document_routes, key_count=key_count)
    first_budget = max(1, int(first_probe_ratio * len(pool.documents)))
    oracle_budget = max(1, int(oracle_budget_ratio * len(pool.documents)))
    output = []
    oracle_output = []
    first_candidates = []
    first_reads = []
    action_recalls = []
    action_precisions = []
    oracle_counts = []
    for query_index, seed_route in enumerate(query_routes):
        seed_keys = [int(value) for value in seed_route[0].tolist()]
        candidates, reads = consume_keys(
            postings,
            seed_keys,
            budget=first_budget,
        )
        ranked = score_first_probe_documents(
            seed_route,
            document_routes,
            candidates,
        )
        actions = bridge_actions(
            seed_route,
            document_routes,
            ranked,
            df,
            corpus_size=len(pool.documents),
            depth=evidence_depth,
            limit=action_limit,
            policy=policy,
        )
        oracle = oracle_actions_after_seed(
            postings,
            document_routes,
            pool.dense_top256[query_index],
            seed_keys,
            budget=oracle_budget,
        )
        action_keys = [key for key, _score in actions]
        oracle_set = set(oracle)
        hits = len(set(action_keys) & oracle_set)
        action_recalls.append(hits / max(len(oracle_set), 1))
        action_precisions.append(hits / max(len(action_keys), 1))
        oracle_counts.append(len(oracle))
        first_candidates.append(len(candidates))
        first_reads.append(reads / len(pool.documents))
        output.append(
            (
                np.asarray(seed_keys + action_keys, dtype=np.int32),
                np.asarray(
                    seed_route[1].tolist() + [score for _key, score in actions],
                    dtype=np.float32,
                ),
            )
        )
        oracle_output.append(
            (
                np.asarray(seed_keys + oracle, dtype=np.int32),
                np.ones(len(seed_keys) + len(oracle), dtype=np.float32),
            )
        )
    diagnostics = {
        'action_recall_mean': statistics.fmean(action_recalls),
        'action_precision_mean': statistics.fmean(action_precisions),
        'first_candidates_mean': statistics.fmean(first_candidates),
        'first_reads_mean': statistics.fmean(first_reads),
        'oracle_actions_mean': statistics.fmean(oracle_counts),
    }
    return output, oracle_output, diagnostics


def gap_recovery(
    value: float,
    baseline: float,
    oracle: float,
) -> float:
    return (value - baseline) / max(oracle - baseline, 1.0e-9)


def fixed_depth_overlap(
    ranking: list[int],
    dense: list[int],
    depth: int,
) -> float:
    denominator = min(depth, len(dense))
    if denominator <= 0:
        return 0.0
    return len(
        set(ranking[:depth]) & set(dense[:depth])
    ) / denominator


def evaluate_routes_strict(
    pool: DensePool,
    query_routes: list[tuple[np.ndarray, np.ndarray]],
    document_routes: list[tuple[np.ndarray, np.ndarray]],
    *,
    key_count: int,
    read_ratios: tuple[float, ...],
) -> dict[str, dict[str, float]]:
    postings, df = build_postings(document_routes, key_count=key_count)
    output = {}
    for read_ratio in read_ratios:
        budget = max(1, int(read_ratio * len(pool.documents)))
        overlaps: dict[int, list[float]] = defaultdict(list)
        reads = []
        unions = []
        for query_index, (keys, _weights) in enumerate(query_routes):
            candidates, read_count = consume_keys(
                postings,
                [int(value) for value in keys.tolist()],
                budget=budget,
            )
            ranking = rank_candidates(
                pool.queries[query_index],
                pool.documents,
                candidates,
            )
            dense = pool.dense_top256[query_index].tolist()
            for depth in (10, 100, 256):
                overlaps[depth].append(
                    fixed_depth_overlap(ranking, dense, depth)
                )
            reads.append(read_count / len(pool.documents))
            unions.append(len(candidates) / len(pool.documents))
        df_ratio = df / len(pool.documents)
        output[f'{read_ratio:.3f}'] = {
            'dense_overlap_at_10': statistics.fmean(overlaps[10]),
            'dense_overlap_at_100': statistics.fmean(overlaps[100]),
            'dense_overlap_at_256': statistics.fmean(overlaps[256]),
            'posting_read_ratio': statistics.fmean(reads),
            'candidate_union_ratio': statistics.fmean(unions),
            'max_df_ratio': float(df_ratio.max()),
            'p99_df_ratio': float(np.percentile(df_ratio, 99)),
            'active_keys': float(np.count_nonzero(df)),
            'query_keys_mean': statistics.fmean(
                len(keys) for keys, _weights in query_routes
            ),
            'document_keys_mean': statistics.fmean(
                len(keys) for keys, _weights in document_routes
            ),
        }
    return output


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1620 Adaptive Second-Probe Audit',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Policy | Depth | Cap | O@10 | O@100 | O@256 | Reads | Action R |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, policy in summary['policies'].items():
        for ratio, row in policy['metrics'].items():
            lines.append(
                f'| `{name}` | {policy["evidence_depth"]} | {ratio}x | '
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{row['posting_read_ratio']:.6f}x | "
                f"{policy['diagnostics']['action_recall_mean']:.6f} |"
            )
    lines.extend(
        [
            '',
            '## References',
            '',
            '```json',
            json.dumps(
                {
                    'baseline': summary['baseline'],
                    'conditional_oracle': summary['conditional_oracle'],
                    'gate': summary['gate'],
                },
                indent=2,
                sort_keys=True,
            ),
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
    depths = parse_positive_ints(args.evidence_depths)
    ratios = parse_read_ratios(args.read_ratios)
    device = resolve_device(args.device)
    pool = load_dense_pool(args.dense_cache_dir / 'validation.npz')
    tokens = load_tokens(args.token_cache_dir / 'validation.npz')
    model = load_model(args.checkpoint, device=device)
    document_routes = route_tokens(
        model,
        tokens.document_states,
        tokens.document_mask,
        topk=args.document_topk,
        device=device,
    )
    seed_routes = route_tokens(
        model,
        tokens.query_states,
        tokens.query_mask,
        topk=args.query_topk,
        device=device,
    )
    baseline = evaluate_routes_strict(
        pool,
        seed_routes,
        document_routes,
        key_count=model.keys,
        read_ratios=ratios,
    )
    policies = {}
    conditional_oracle = None
    for policy_name in ('rank_idf', 'score_idf'):
        for depth in depths:
            routes, oracle_routes, diagnostics = expanded_routes(
                pool,
                seed_routes,
                document_routes,
                key_count=model.keys,
                first_probe_ratio=args.first_probe_ratio,
                evidence_depth=depth,
                action_limit=args.action_limit,
                policy=policy_name,
                oracle_budget_ratio=max(ratios),
            )
            name = f'{policy_name}_top{depth}'
            policies[name] = {
                'evidence_depth': depth,
                'diagnostics': diagnostics,
                'metrics': evaluate_routes_strict(
                    pool,
                    routes,
                    document_routes,
                    key_count=model.keys,
                    read_ratios=ratios,
                ),
            }
            if conditional_oracle is None:
                conditional_oracle = evaluate_routes_strict(
                    pool,
                    oracle_routes,
                    document_routes,
                    key_count=model.keys,
                    read_ratios=(max(ratios),),
                )[f'{max(ratios):.3f}']
    target_ratio = f'{max(ratios):.3f}'
    base = baseline[target_ratio]
    passing = []
    details = {}
    assert conditional_oracle is not None
    for name, policy in policies.items():
        row = policy['metrics'][target_ratio]
        delta_o100 = row['dense_overlap_at_100'] - base['dense_overlap_at_100']
        delta_o256 = row['dense_overlap_at_256'] - base['dense_overlap_at_256']
        recovery_o100 = gap_recovery(
            row['dense_overlap_at_100'],
            base['dense_overlap_at_100'],
            conditional_oracle['dense_overlap_at_100'],
        )
        recovery_o256 = gap_recovery(
            row['dense_overlap_at_256'],
            base['dense_overlap_at_256'],
            conditional_oracle['dense_overlap_at_256'],
        )
        low_ratio = f'{min(ratios):.3f}'
        low = policy['metrics'][low_ratio]
        low_base = baseline[low_ratio]
        mechanism = (
            delta_o100 >= 0.05
            and delta_o256 >= 0.05
            and recovery_o100 >= 0.20
            and recovery_o256 >= 0.20
            and policy['diagnostics']['action_recall_mean'] >= 0.15
            and row['dense_overlap_at_10'] >= base['dense_overlap_at_10'] - 0.005
            and low['dense_overlap_at_100'] >= low_base['dense_overlap_at_100']
            and low['dense_overlap_at_256'] >= low_base['dense_overlap_at_256']
        )
        details[name] = {
            'delta_o100': delta_o100,
            'delta_o256': delta_o256,
            'gap_recovery_o100': recovery_o100,
            'gap_recovery_o256': recovery_o256,
            'mechanism_signal': mechanism,
        }
        if mechanism:
            passing.append(name)
    dense_equivalent = [
        name
        for name in passing
        if policies[name]['metrics'][target_ratio]['dense_overlap_at_100'] >= 0.95
        and policies[name]['metrics'][target_ratio]['dense_overlap_at_256'] >= 0.90
    ]
    gate = {
        'mechanism_signal': bool(passing),
        'passing_policies': passing,
        'dense_equivalent_policies': dense_equivalent,
        'details': details,
    }
    decision = (
        'authorize_bounded_second_probe_controller'
        if passing
        else 'stop_adaptive_second_probe'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'checkpoint': str(args.checkpoint),
            'query_topk': args.query_topk,
            'document_topk': args.document_topk,
            'first_probe_ratio': args.first_probe_ratio,
            'evidence_depths': depths,
            'action_limit': args.action_limit,
            'read_ratios': ratios,
        },
        'baseline': baseline,
        'conditional_oracle': conditional_oracle,
        'policies': policies,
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
