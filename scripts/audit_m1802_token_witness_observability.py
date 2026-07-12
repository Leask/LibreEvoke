#!/usr/bin/env python3
"""Audit local token-witness key observability for M1802."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audit_m1800_token_routed_payload import (
    TokenRoutes,
    build_posting_index,
    exact_maxsim_scores,
    load_dense_pool,
    load_positive_indices,
    load_router,
    load_token_pool,
    positive_metrics,
    project_states,
    rankings_from_scores,
    route_token_states,
    routed_query,
    source_signature,
    validate_inputs,
)


SCHEMA = 'm1802_token_witness_observability_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense-cache', type=Path, required=True)
    parser.add_argument('--token-cache', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--router-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--document-route-topk', type=int, default=2)
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--document-batch-size', type=int, default=32)
    parser.add_argument('--maxsim-document-batch-size', type=int, default=256)
    parser.add_argument('--oracle-read-ratio', type=float, default=8.0)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1802] {message}', flush=True)


def target_rank(logits: np.ndarray, targets: np.ndarray) -> tuple[int, float]:
    target_values = logits[targets]
    target_score = float(target_values.max())
    rank = int(np.count_nonzero(logits > target_score)) + 1
    non_target = logits.copy()
    non_target[targets] = -np.inf
    margin = target_score - float(non_target.max())
    return rank, margin


@torch.no_grad()
def query_logits(
    model: Any,
    states: np.ndarray,
    mask: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    output = np.zeros(
        (*mask.shape, model.keys),
        dtype=np.float32,
    )
    for start in range(0, len(states), batch_size):
        stop = min(start + batch_size, len(states))
        values = torch.from_numpy(states[start:stop]).to(device).float()
        output[start:stop] = model.logits(values).cpu().numpy()
        log(f'query logits {stop}/{len(states)}')
    return output


def witness_routes_and_metrics(
    query_states: np.ndarray,
    query_mask: np.ndarray,
    document_states: np.ndarray,
    document_mask: np.ndarray,
    document_routes: TokenRoutes,
    logits: np.ndarray,
    teacher_documents: np.ndarray,
) -> tuple[TokenRoutes, dict[str, float]]:
    target_keys = np.full(
        (*query_mask.shape, document_routes.keys.shape[-1]),
        -1,
        dtype=np.int32,
    )
    target_weights = np.ones_like(target_keys, dtype=np.float32)
    ranks = []
    margins = []
    cosines = []
    query_coverages = []
    unique_counts = []
    for query_index, document_raw in enumerate(teacher_documents.tolist()):
        document = int(document_raw)
        valid_query = np.flatnonzero(query_mask[query_index])
        valid_document = np.flatnonzero(document_mask[document])
        document_values = document_states[document, valid_document]
        covered = 0
        query_keys = set()
        for token in valid_query.tolist():
            similarities = document_values @ query_states[query_index, token]
            local_witness = int(np.argmax(similarities))
            witness = int(valid_document[local_witness])
            targets = document_routes.keys[document, witness]
            targets = targets[targets >= 0]
            if not len(targets):
                continue
            count = min(len(targets), target_keys.shape[-1])
            target_keys[query_index, token, :count] = targets[:count]
            query_keys.update(int(value) for value in targets[:count])
            rank, margin = target_rank(logits[query_index, token], targets)
            ranks.append(rank)
            margins.append(margin)
            cosines.append(float(similarities[local_witness]))
            covered += int(rank <= 64)
        if len(valid_query):
            query_coverages.append(covered / len(valid_query))
        unique_counts.append(len(query_keys))
    metrics = {
        'token_count': float(len(ranks)),
        **{
            f'target_recall_at_{depth}': statistics.fmean(
                float(rank <= depth) for rank in ranks
            )
            for depth in (1, 4, 16, 64, 256)
        },
        'target_mrr': statistics.fmean(1.0 / rank for rank in ranks),
        'target_rank_median': float(np.median(ranks)),
        'target_rank_p90': float(np.percentile(ranks, 90)),
        'target_margin_mean': statistics.fmean(margins),
        'aligned_cosine_mean': statistics.fmean(cosines),
        'aligned_cosine_p10': float(np.percentile(cosines, 10)),
        'query_target_coverage_at_64': statistics.fmean(query_coverages),
        'unique_target_keys_mean': statistics.fmean(unique_counts),
    }
    return (
        TokenRoutes(
            keys=target_keys,
            weights=target_weights,
            mask=query_mask,
        ),
        metrics,
    )


def evaluate_oracle_routes(
    query_states: np.ndarray,
    query_mask: np.ndarray,
    routes: TokenRoutes,
    index: Any,
    positives: tuple[int, ...],
    *,
    read_ratio: float,
) -> dict[str, float]:
    rankings = []
    reads = []
    candidates = []
    read_budget = max(1, int(read_ratio * index.document_count))
    route_topk = routes.keys.shape[-1]
    for query_index in range(len(query_states)):
        ranking, candidate_set, read_count, _opened = routed_query(
            query_states,
            query_mask,
            routes,
            query_index,
            index,
            index.token_states,
            query_route_topk=route_topk,
            read_budget=read_budget,
            weighted=False,
        )
        rankings.append(ranking)
        reads.append(read_count)
        candidates.append(len(candidate_set))
    return {
        **positive_metrics(rankings, positives),
        'document_equivalent_reads': statistics.fmean(reads)
        / index.document_count,
        'budget_fill': statistics.fmean(reads) / read_budget,
        'candidates_mean': statistics.fmean(candidates),
    }


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1802 Token-Witness Observability Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Teacher | R@1 | R@4 | R@16 | R@64 | Median rank | Cosine | '
        'Oracle MRR | Reads |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in summary['surfaces'].items():
        metrics = row['observability']
        oracle = row['oracle']
        lines.append(
            f'| {name} | '
            f"{metrics['target_recall_at_1']:.6f} | "
            f"{metrics['target_recall_at_4']:.6f} | "
            f"{metrics['target_recall_at_16']:.6f} | "
            f"{metrics['target_recall_at_64']:.6f} | "
            f"{metrics['target_rank_median']:.1f} | "
            f"{metrics['aligned_cosine_mean']:.6f} | "
            f"{oracle['positive_mrr_at_100']:.6f} | "
            f"{oracle['document_equivalent_reads']:.6f}x |"
        )
    lines.extend(
        [
            '',
            '## Gate',
            '',
            *[
                f'- {name}: `{value}`'
                for name, value in summary['gate'].items()
            ],
            '',
            'No qrels or dataset-specific selection was used.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    device = torch.device(
        args.device if args.device != 'cuda' or torch.cuda.is_available()
        else 'cpu'
    )
    dense = load_dense_pool(args.dense_cache)
    tokens = load_token_pool(args.token_cache)
    validate_inputs(dense, tokens)
    positives = load_positive_indices(
        args.validation_data,
        limit=len(dense.queries),
        documents_per_row=args.documents_per_row,
        expected_documents=len(dense.documents),
    )
    model = load_router(args.router_checkpoint, device)
    document_routes = route_token_states(
        model,
        tokens.document_states,
        tokens.document_mask,
        topk=args.document_route_topk,
        device=device,
        batch_size=args.document_batch_size,
    )
    logits = query_logits(
        model,
        tokens.query_states,
        tokens.query_mask,
        device=device,
        batch_size=args.query_batch_size,
    )
    normalized_query = project_states(
        tokens.query_states,
        output_dimension=tokens.query_states.shape[-1],
        seed=1802,
    )
    normalized_documents = project_states(
        tokens.document_states,
        output_dimension=tokens.document_states.shape[-1],
        seed=1802,
    )
    index = build_posting_index(
        normalized_documents,
        document_routes,
        route_topk=args.document_route_topk,
    )
    maxsim_scores = exact_maxsim_scores(
        normalized_query,
        tokens.query_mask,
        normalized_documents,
        tokens.document_mask,
        device=device,
        document_batch_size=args.maxsim_document_batch_size,
    )
    maxsim_rankings = rankings_from_scores(maxsim_scores)
    surfaces = {
        'weak_pair_positive': np.asarray(positives, dtype=np.int32),
        'pooled_dense_top1': dense.dense_top256[:, 0],
        'maxsim_top1': np.asarray(
            [ranking[0] for ranking in maxsim_rankings],
            dtype=np.int32,
        ),
    }
    output_surfaces = {}
    for name, teacher_documents in surfaces.items():
        routes, observability = witness_routes_and_metrics(
            normalized_query,
            tokens.query_mask,
            normalized_documents,
            tokens.document_mask,
            document_routes,
            logits,
            teacher_documents,
        )
        oracle = evaluate_oracle_routes(
            normalized_query,
            tokens.query_mask,
            routes,
            index,
            positives,
            read_ratio=args.oracle_read_ratio,
        )
        output_surfaces[name] = {
            'observability': observability,
            'oracle': oracle,
        }
    weak = output_surfaces['weak_pair_positive']
    maxsim_positive = positive_metrics(maxsim_rankings, positives)
    gate = {
        'target_recall_at_64': (
            weak['observability']['target_recall_at_64'] >= 0.75
        ),
        'median_rank': weak['observability']['target_rank_median'] <= 64,
        'aligned_cosine': weak['observability']['aligned_cosine_mean'] >= 0.65,
        'oracle_positive_mrr': (
            weak['oracle']['positive_mrr_at_100']
            >= maxsim_positive['positive_mrr_at_100'] - 0.02
        ),
        'oracle_cost': (
            weak['oracle']['document_equivalent_reads']
            <= args.oracle_read_ratio
        ),
    }
    decision = (
        'authorize_token_alignment_router_canary'
        if all(gate.values())
        else 'stop_token_witness_training'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'inputs': {
            'dense_cache': source_signature(args.dense_cache),
            'token_cache': source_signature(args.token_cache),
            'validation_data': source_signature(args.validation_data),
            'router_checkpoint': source_signature(args.router_checkpoint),
        },
        'counts': {
            'queries': len(dense.queries),
            'documents': len(dense.documents),
        },
        'maxsim_positive': maxsim_positive,
        'surfaces': output_surfaces,
        'gate': gate,
        'elapsed_seconds': time.monotonic() - started,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    log(f'decision={decision} output={args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
