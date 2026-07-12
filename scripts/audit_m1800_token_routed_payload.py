#!/usr/bin/env python3
"""Audit token-routed payload scoring over frozen M1610 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from train_m1610_contextual_token_source import ContextualTokenRouter


SCHEMA = 'm1800_token_routed_payload_v1'


@dataclass(frozen=True)
class DensePool:
    queries: np.ndarray
    documents: np.ndarray
    dense_top256: np.ndarray
    query_ids: tuple[str, ...]
    document_ids: tuple[str, ...]


@dataclass(frozen=True)
class TokenPool:
    query_states: np.ndarray
    query_mask: np.ndarray
    document_states: np.ndarray
    document_mask: np.ndarray


@dataclass(frozen=True)
class TokenRoutes:
    keys: np.ndarray
    weights: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class PostingIndex:
    token_states: np.ndarray
    token_documents: np.ndarray
    token_weights: np.ndarray
    postings: Mapping[int, np.ndarray]
    document_count: int
    valid_token_count: int
    routes_per_token: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense-cache', type=Path, required=True)
    parser.add_argument('--token-cache', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--router-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1800)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--query-route-topk', default='1,2,4')
    parser.add_argument('--document-route-topk', default='1,2')
    parser.add_argument('--read-budgets', default='0.15,0.50,1.00')
    parser.add_argument('--projection-dims', default='768,128,64')
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--document-batch-size', type=int, default=32)
    parser.add_argument('--maxsim-document-batch-size', type=int, default=256)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1800a] {message}', flush=True)


def parse_positive_ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(value.strip()) for value in raw.split(',') if value.strip())
    if not values or any(value <= 0 for value in values):
        raise ValueError('expected comma-separated positive integers')
    return tuple(dict.fromkeys(values))


def parse_positive_floats(raw: str) -> tuple[float, ...]:
    values = tuple(
        float(value.strip()) for value in raw.split(',') if value.strip()
    )
    if not values or any(value <= 0.0 for value in values):
        raise ValueError('expected comma-separated positive floats')
    return tuple(dict.fromkeys(values))


def source_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def load_dense_pool(path: Path) -> DensePool:
    payload = np.load(path, allow_pickle=False)
    return DensePool(
        queries=payload['queries'].astype(np.float32, copy=False),
        documents=payload['documents'].astype(np.float32, copy=False),
        dense_top256=payload['dense_top256'].astype(np.int32, copy=False),
        query_ids=tuple(str(value) for value in payload['query_ids']),
        document_ids=tuple(str(value) for value in payload['document_ids']),
    )


def load_token_pool(path: Path) -> TokenPool:
    payload = np.load(path, allow_pickle=False)
    return TokenPool(
        query_states=payload['query_states'],
        query_mask=payload['query_mask'].astype(np.bool_, copy=False),
        document_states=payload['document_states'],
        document_mask=payload['document_mask'].astype(np.bool_, copy=False),
    )


def load_router(path: Path, device: torch.device) -> ContextualTokenRouter:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('schema') != 'm1610_contextual_token_source_v1':
        raise ValueError('router checkpoint schema mismatch')
    config = payload['config']
    model = ContextualTokenRouter(
        int(payload['dimension']),
        keys=int(config['keys']),
        logit_scale=float(config['logit_scale']),
    ).to(device)
    model.load_state_dict(payload['model'])
    model.eval()
    return model


def validate_inputs(dense: DensePool, tokens: TokenPool) -> None:
    if len(dense.queries) != len(tokens.query_states):
        raise ValueError('dense/token query count mismatch')
    if len(dense.documents) != len(tokens.document_states):
        raise ValueError('dense/token document count mismatch')
    if dense.queries.shape[1] != tokens.query_states.shape[2]:
        raise ValueError('dense/token hidden dimension mismatch')
    if dense.documents.shape[1] != tokens.document_states.shape[2]:
        raise ValueError('dense/token hidden dimension mismatch')


def fixed_overlap(
    ranking: Sequence[int],
    target: Sequence[int],
    depth: int,
) -> float:
    expected = set(int(value) for value in target[:depth])
    actual = set(int(value) for value in ranking[:depth])
    return len(expected & actual) / depth


def ranking_metrics(
    rankings: Sequence[Sequence[int]],
    target: np.ndarray,
) -> dict[str, float]:
    return {
        f'overlap_at_{depth}': statistics.fmean(
            fixed_overlap(ranking, expected, depth)
            for ranking, expected in zip(rankings, target)
        )
        for depth in (10, 100, 256)
    }


def positive_metrics(
    rankings: Sequence[Sequence[int]],
    positives: Sequence[int],
) -> dict[str, float]:
    reciprocal = []
    top1 = []
    recall100 = []
    for ranking, positive in zip(rankings, positives):
        rows = [int(value) for value in ranking]
        top1.append(float(bool(rows) and rows[0] == positive))
        try:
            rank = rows.index(int(positive)) + 1
        except ValueError:
            rank = 0
        reciprocal.append(1.0 / rank if 0 < rank <= 100 else 0.0)
        recall100.append(float(0 < rank <= 100))
    return {
        'positive_top1': statistics.fmean(top1),
        'positive_mrr_at_100': statistics.fmean(reciprocal),
        'positive_recall_at_100': statistics.fmean(recall100),
    }


def load_positive_indices(
    path: Path,
    *,
    limit: int,
    documents_per_row: int,
    expected_documents: int,
) -> tuple[int, ...]:
    document_indices: dict[str, int] = {}
    positives = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if len(positives) >= limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            query = str(row.get('query') or '').strip()
            positive = str(row.get('pos') or '').strip()
            negatives = [
                str(value).strip()
                for value in list(row.get('negs') or [])
                if str(value).strip()
            ]
            documents = [positive, *negatives]
            documents = [value for value in documents if value]
            if not query or len(documents) < documents_per_row:
                continue
            for text in documents[:documents_per_row]:
                digest = hashlib.sha1(text.encode('utf-8')).hexdigest()
                if digest not in document_indices:
                    document_indices[digest] = len(document_indices)
            digest = hashlib.sha1(positive.encode('utf-8')).hexdigest()
            positives.append(document_indices[digest])
    if len(positives) != limit:
        raise ValueError('validation positive count mismatch')
    if len(document_indices) != expected_documents:
        raise ValueError('validation document order/count mismatch')
    return tuple(positives)


@torch.no_grad()
def route_token_states(
    model: ContextualTokenRouter,
    states: np.ndarray,
    mask: np.ndarray,
    *,
    topk: int,
    device: torch.device,
    batch_size: int,
) -> TokenRoutes:
    all_keys = np.full((*mask.shape, topk), -1, dtype=np.int32)
    all_weights = np.zeros((*mask.shape, topk), dtype=np.float32)
    for start in range(0, len(states), batch_size):
        stop = min(start + batch_size, len(states))
        values = torch.from_numpy(states[start:stop]).to(device).float()
        batch_mask = torch.from_numpy(mask[start:stop]).to(device)
        activations = model.activations(values)
        weights, keys = activations.topk(topk, dim=-1)
        keys = keys.masked_fill(~batch_mask[..., None], -1)
        weights = weights.masked_fill(~batch_mask[..., None], 0.0)
        all_keys[start:stop] = keys.cpu().numpy().astype(np.int32)
        all_weights[start:stop] = weights.cpu().numpy().astype(np.float32)
        log(f'routed token states {stop}/{len(states)}')
    return TokenRoutes(keys=all_keys, weights=all_weights, mask=mask)


def build_posting_index(
    states: np.ndarray,
    routes: TokenRoutes,
    *,
    route_topk: int,
) -> PostingIndex:
    valid_rows, valid_tokens = np.nonzero(routes.mask)
    token_states = states[valid_rows, valid_tokens].astype(
        np.float32,
        copy=False,
    )
    postings: dict[int, list[int]] = defaultdict(list)
    flattened_weights = []
    expanded_states = []
    expanded_documents = []
    for token_index, (document, token) in enumerate(
        zip(valid_rows.tolist(), valid_tokens.tolist())
    ):
        for route_index in range(route_topk):
            key = int(routes.keys[document, token, route_index])
            if key < 0:
                continue
            posting_index = len(expanded_states)
            expanded_states.append(token_states[token_index])
            expanded_documents.append(int(document))
            flattened_weights.append(
                float(routes.weights[document, token, route_index])
            )
            postings[key].append(posting_index)
    frozen_postings = {
        key: np.asarray(indices, dtype=np.int32)
        for key, indices in postings.items()
    }
    return PostingIndex(
        token_states=np.asarray(expanded_states, dtype=np.float32),
        token_documents=np.asarray(expanded_documents, dtype=np.int32),
        token_weights=np.asarray(flattened_weights, dtype=np.float32),
        postings=frozen_postings,
        document_count=states.shape[0],
        valid_token_count=len(valid_rows),
        routes_per_token=route_topk,
    )


def project_states(
    states: np.ndarray,
    *,
    output_dimension: int,
    seed: int,
) -> np.ndarray:
    values = states.astype(np.float32, copy=False)
    if output_dimension == values.shape[-1]:
        norms = np.linalg.norm(values, axis=-1, keepdims=True)
        return values / np.maximum(norms, 1.0e-12)
    generator = np.random.default_rng(seed + output_dimension)
    projection = generator.standard_normal(
        (values.shape[-1], output_dimension),
        dtype=np.float32,
    )
    projection /= math.sqrt(output_dimension)
    projected = values @ projection
    norms = np.linalg.norm(projected, axis=-1, keepdims=True)
    return projected / np.maximum(norms, 1.0e-12)


def quantize_dequantize(states: np.ndarray) -> tuple[np.ndarray, int]:
    values = states.astype(np.float32, copy=False)
    maximum = np.max(np.abs(values), axis=-1, keepdims=True)
    scale = np.maximum(maximum / 127.0, 1.0e-8)
    quantized = np.clip(np.rint(values / scale), -127, 127).astype(np.int8)
    restored = quantized.astype(np.float32) * scale
    return restored, quantized.shape[-1] + 2


@torch.no_grad()
def exact_maxsim_scores(
    query_states: np.ndarray,
    query_mask: np.ndarray,
    document_states: np.ndarray,
    document_mask: np.ndarray,
    *,
    device: torch.device,
    document_batch_size: int,
) -> np.ndarray:
    scores = np.zeros(
        (len(query_states), len(document_states)),
        dtype=np.float32,
    )
    documents = torch.from_numpy(document_states).to(device).float()
    masks = torch.from_numpy(document_mask).to(device)
    for query_index in range(len(query_states)):
        valid_query = query_states[query_index][query_mask[query_index]]
        query = torch.from_numpy(valid_query).to(device).float()
        for start in range(0, len(document_states), document_batch_size):
            stop = min(start + document_batch_size, len(document_states))
            batch = documents[start:stop]
            similarity = torch.einsum('qh,dth->dqt', query, batch)
            similarity = similarity.masked_fill(
                ~masks[start:stop, None, :],
                -torch.inf,
            )
            value = similarity.max(dim=-1).values.clamp_min(0.0).sum(dim=-1)
            scores[query_index, start:stop] = value.cpu().numpy()
        if (query_index + 1) % 25 == 0 or query_index + 1 == len(query_states):
            log(f'exact MaxSim {query_index + 1}/{len(query_states)}')
    return scores


def rankings_from_scores(scores: np.ndarray, topk: int = 256) -> list[list[int]]:
    return [
        np.argsort(-row, kind='stable')[:topk].astype(np.int32).tolist()
        for row in scores
    ]


def candidate_upper_ranking(
    scores: np.ndarray,
    query_index: int,
    candidates: Iterable[int],
    *,
    topk: int = 256,
) -> list[int]:
    indices = np.asarray(sorted(set(int(value) for value in candidates)))
    if not len(indices):
        return []
    order = np.argsort(-scores[query_index, indices], kind='stable')[:topk]
    return indices[order].astype(np.int32).tolist()


def routed_query(
    query_states: np.ndarray,
    query_mask: np.ndarray,
    query_routes: TokenRoutes,
    query_index: int,
    index: PostingIndex,
    payload_states: np.ndarray,
    *,
    query_route_topk: int,
    read_budget: int,
    weighted: bool,
) -> tuple[list[int], set[int], int, int]:
    token_scores: list[dict[int, float]] = []
    probes = []
    for token in np.flatnonzero(query_mask[query_index]).tolist():
        token_scores.append({})
        local = len(token_scores) - 1
        for route_index in range(query_route_topk):
            key = int(query_routes.keys[query_index, token, route_index])
            if key < 0:
                continue
            weight = float(
                query_routes.weights[query_index, token, route_index]
            )
            posting = index.postings.get(key)
            if posting is None:
                continue
            utility = weight / math.sqrt(max(len(posting), 1))
            probes.append((utility, local, token, key, weight))
    probes.sort(key=lambda row: (-row[0], row[3], row[1]))
    reads = 0
    opened = 0
    candidates: set[int] = set()
    query_values = query_states[query_index]
    for _utility, local, token, key, query_weight in probes:
        posting = index.postings[key]
        if reads + len(posting) > read_budget:
            continue
        document_ids = index.token_documents[posting]
        dots = payload_states[posting] @ query_values[token]
        dots = np.maximum(dots, 0.0)
        if weighted:
            dots *= np.sqrt(
                np.maximum(query_weight * index.token_weights[posting], 0.0)
            )
        best = token_scores[local]
        for document, score in zip(document_ids.tolist(), dots.tolist()):
            document = int(document)
            best[document] = max(best.get(document, 0.0), float(score))
            candidates.add(document)
        reads += len(posting)
        opened += 1
    scores: dict[int, float] = defaultdict(float)
    for values in token_scores:
        for document, value in values.items():
            scores[document] += value
    ranking = [
        document
        for document, _score in sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:256]
    ]
    return ranking, candidates, reads, opened


def dense_control(dense: DensePool) -> tuple[np.ndarray, list[list[int]]]:
    scores = dense.queries @ dense.documents.T
    rankings = rankings_from_scores(scores)
    metrics = ranking_metrics(rankings, dense.dense_top256)
    if min(metrics.values()) < 0.999999:
        raise ValueError(f'dense control mismatch: {metrics}')
    return scores, rankings


def route_df(index: PostingIndex) -> tuple[float, float]:
    unique_ratios = []
    entry_ratios = []
    denominator = index.document_count
    for posting in index.postings.values():
        entry_ratios.append(len(posting) / denominator)
        unique_ratios.append(
            len(set(index.token_documents[posting].tolist())) / denominator
        )
    return max(unique_ratios, default=0.0), max(entry_ratios, default=0.0)


def evaluate_policy(
    dense: DensePool,
    tokens: TokenPool,
    positives: Sequence[int],
    query_routes: TokenRoutes,
    index: PostingIndex,
    payload_states: np.ndarray,
    dense_scores: np.ndarray,
    maxsim_scores: np.ndarray,
    maxsim_rankings: Sequence[Sequence[int]],
    *,
    query_route_topk: int,
    read_ratio: float,
    weighted: bool,
    bytes_per_posting: int,
) -> dict[str, Any]:
    read_budget = max(1, int(read_ratio * len(dense.documents)))
    direct = []
    dense_upper = []
    maxsim_upper = []
    reads = []
    opened = []
    candidates = []
    for query_index in range(len(dense.queries)):
        ranking, candidate_set, read_count, opened_count = routed_query(
            payload_states=payload_states,
            query_states=tokens.query_states,
            query_mask=tokens.query_mask,
            query_routes=query_routes,
            query_index=query_index,
            index=index,
            read_budget=read_budget,
            query_route_topk=query_route_topk,
            weighted=weighted,
        )
        direct.append(ranking)
        dense_upper.append(
            candidate_upper_ranking(dense_scores, query_index, candidate_set)
        )
        maxsim_upper.append(
            candidate_upper_ranking(maxsim_scores, query_index, candidate_set)
        )
        reads.append(read_count)
        opened.append(opened_count)
        candidates.append(len(candidate_set))
    direct_dense = ranking_metrics(direct, dense.dense_top256)
    direct_maxsim = ranking_metrics(direct, np.asarray(maxsim_rankings))
    dense_upper_metrics = ranking_metrics(dense_upper, dense.dense_top256)
    maxsim_upper_metrics = ranking_metrics(
        maxsim_upper,
        np.asarray(maxsim_rankings),
    )
    output = {
        'query_route_topk': query_route_topk,
        'read_budget_ratio': read_ratio,
        'weighted': weighted,
        'direct_vs_dense': direct_dense,
        'direct_vs_maxsim': direct_maxsim,
        'dense_candidate_upper': dense_upper_metrics,
        'maxsim_candidate_upper': maxsim_upper_metrics,
        'positive': positive_metrics(direct, positives),
        'decoded_entries_mean': statistics.fmean(reads),
        'decoded_entries_p95': float(np.percentile(reads, 95)),
        'document_equivalent_reads': statistics.fmean(reads) / len(
            dense.documents
        ),
        'budget_fill': statistics.fmean(reads) / read_budget,
        'opened_lists_mean': statistics.fmean(opened),
        'candidates_mean': statistics.fmean(candidates),
        'decoded_payload_bytes_mean': statistics.fmean(reads)
        * bytes_per_posting,
    }
    candidate = maxsim_upper_metrics['overlap_at_100']
    direct_score = direct_maxsim['overlap_at_100']
    output['maxsim_gain_retention_at_100'] = (
        direct_score / candidate if candidate > 0.0 else 0.0
    )
    return output


def choose_best(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    return max(
        rows,
        key=lambda row: (
            row['direct_vs_maxsim']['overlap_at_100'],
            row['direct_vs_dense']['overlap_at_100'],
            -row['document_equivalent_reads'],
        ),
    )


def render(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1800A Token-Routed Payload Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '## Controls',
        '',
        '| Surface | O@10 vs dense | O@100 | O@256 | Positive MRR@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    dense = summary['controls']['dense']
    maxsim = summary['controls']['maxsim']
    lines.append(
        '| pooled dense | 1.000000 | 1.000000 | 1.000000 | '
        f"{dense['positive_mrr_at_100']:.6f} |"
    )
    lines.append(
        '| exhaustive token MaxSim | '
        f"{maxsim['vs_dense']['overlap_at_10']:.6f} | "
        f"{maxsim['vs_dense']['overlap_at_100']:.6f} | "
        f"{maxsim['vs_dense']['overlap_at_256']:.6f} | "
        f"{maxsim['positive']['positive_mrr_at_100']:.6f} |"
    )
    lines.extend(
        [
            '',
            '## Routed Frontier',
            '',
            '| Payload | dTopK | qTopK | Cap | Weighted | Direct O@100 '
            'vs MaxSim | MaxSim upper | Retention | O@100 vs dense | '
            'Reads | KB/query |',
            '| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | '
            '---: | ---: | ---: |',
        ]
    )
    for row in summary['rows']:
        lines.append(
            f"| {row['payload']} | {row['document_route_topk']} | "
            f"{row['query_route_topk']} | "
            f"{row['read_budget_ratio']:.2f}x | "
            f"{str(row['weighted']).lower()} | "
            f"{row['direct_vs_maxsim']['overlap_at_100']:.6f} | "
            f"{row['maxsim_candidate_upper']['overlap_at_100']:.6f} | "
            f"{row['maxsim_gain_retention_at_100']:.6f} | "
            f"{row['direct_vs_dense']['overlap_at_100']:.6f} | "
            f"{row['document_equivalent_reads']:.6f}x | "
            f"{row['decoded_payload_bytes_mean'] / 1024.0:.2f} |"
        )
    lines.extend(
        [
            '',
            '## Gate',
            '',
            f"- candidate capacity: `{summary['gate']['candidate_capacity']}`",
            f"- score retention: `{summary['gate']['score_retention']}`",
            f"- compact payload: `{summary['gate']['compact_payload']}`",
            f"- positive floor: `{summary['gate']['positive_floor']}`",
            f"- cost: `{summary['gate']['cost']}`",
            '',
            'No qrels or dataset-specific selection was used.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    query_topk_values = parse_positive_ints(args.query_route_topk)
    document_topk_values = parse_positive_ints(args.document_route_topk)
    read_budgets = parse_positive_floats(args.read_budgets)
    projection_dims = parse_positive_ints(args.projection_dims)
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
    max_query_topk = max(query_topk_values)
    max_document_topk = max(document_topk_values)
    query_routes = route_token_states(
        model,
        tokens.query_states,
        tokens.query_mask,
        topk=max_query_topk,
        device=device,
        batch_size=args.query_batch_size,
    )
    document_routes = route_token_states(
        model,
        tokens.document_states,
        tokens.document_mask,
        topk=max_document_topk,
        device=device,
        batch_size=args.document_batch_size,
    )
    dense_scores, dense_rankings = dense_control(dense)
    controls: dict[str, Any] = {
        'dense': {
            **ranking_metrics(dense_rankings, dense.dense_top256),
            **positive_metrics(dense_rankings, positives),
        }
    }
    full_query = project_states(
        tokens.query_states,
        output_dimension=tokens.query_states.shape[-1],
        seed=args.seed,
    )
    full_document = project_states(
        tokens.document_states,
        output_dimension=tokens.document_states.shape[-1],
        seed=args.seed,
    )
    maxsim_scores = exact_maxsim_scores(
        full_query,
        tokens.query_mask,
        full_document,
        tokens.document_mask,
        device=device,
        document_batch_size=args.maxsim_document_batch_size,
    )
    maxsim_rankings = rankings_from_scores(maxsim_scores)
    controls['maxsim'] = {
        'vs_dense': ranking_metrics(maxsim_rankings, dense.dense_top256),
        'positive': positive_metrics(maxsim_rankings, positives),
    }
    rows = []
    payload_cache = {}
    for dimension in projection_dims:
        if dimension > tokens.query_states.shape[-1]:
            raise ValueError('projection dimension exceeds hidden dimension')
        query_payload = project_states(
            tokens.query_states,
            output_dimension=dimension,
            seed=args.seed,
        )
        document_payload = project_states(
            tokens.document_states,
            output_dimension=dimension,
            seed=args.seed,
        )
        if dimension == tokens.query_states.shape[-1]:
            payload_name = f'fp16-{dimension}'
            bytes_per_vector = 2 * dimension
        else:
            query_payload, _query_bytes = quantize_dequantize(query_payload)
            document_payload, bytes_per_vector = quantize_dequantize(
                document_payload
            )
            payload_name = f'rp-int8-{dimension}'
        payload_cache[dimension] = (query_payload, document_payload)
        for document_topk in document_topk_values:
            index = build_posting_index(
                document_payload,
                document_routes,
                route_topk=document_topk,
            )
            max_unique_df, max_entry_df = route_df(index)
            bytes_per_posting = bytes_per_vector + 8
            index_bytes_per_document = (
                len(index.token_states) * bytes_per_posting
                / len(dense.documents)
            )
            for query_topk in query_topk_values:
                for read_ratio in read_budgets:
                    for weighted in (False, True):
                        row = evaluate_policy(
                            dense,
                            TokenPool(
                                query_states=query_payload,
                                query_mask=tokens.query_mask,
                                document_states=document_payload,
                                document_mask=tokens.document_mask,
                            ),
                            positives,
                            query_routes,
                            index,
                            index.token_states,
                            dense_scores,
                            maxsim_scores,
                            maxsim_rankings,
                            query_route_topk=query_topk,
                            read_ratio=read_ratio,
                            weighted=weighted,
                            bytes_per_posting=bytes_per_posting,
                        )
                        row.update(
                            {
                                'payload': payload_name,
                                'payload_dimension': dimension,
                                'document_route_topk': document_topk,
                                'index_bytes_per_document': (
                                    index_bytes_per_document
                                ),
                                'max_unique_document_df_ratio': max_unique_df,
                                'max_token_entry_df_ratio': max_entry_df,
                            }
                        )
                        rows.append(row)
    reference_dimension = max(projection_dims)
    reference_rows = [
        row for row in rows
        if row['payload_dimension'] == reference_dimension
    ]
    best_full = choose_best(reference_rows)
    compact_rows = [
        row for row in rows
        if row['payload_dimension'] < reference_dimension
    ]
    comparable_compact = [
        row
        for row in compact_rows
        if row['document_route_topk'] == best_full['document_route_topk']
        and row['query_route_topk'] == best_full['query_route_topk']
        and row['read_budget_ratio'] == best_full['read_budget_ratio']
        and row['weighted'] == best_full['weighted']
    ]
    best_compact = (
        choose_best(comparable_compact)
        if comparable_compact
        else best_full
    )
    dense_positive = controls['dense']['positive_mrr_at_100']
    gate = {
        'candidate_capacity': (
            best_full['maxsim_candidate_upper']['overlap_at_100'] >= 0.90
        ),
        'score_retention': (
            best_full['maxsim_gain_retention_at_100'] >= 0.80
        ),
        'compact_payload': (
            best_compact['direct_vs_maxsim']['overlap_at_100']
            >= 0.95 * best_full['direct_vs_maxsim']['overlap_at_100']
        ),
        'positive_floor': (
            best_full['positive']['positive_mrr_at_100']
            >= dense_positive - 0.02
        ),
        'cost': best_full['document_equivalent_reads'] <= 1.0,
    }
    decision = (
        'authorize_frozen_router_training'
        if all(gate.values())
        else 'stop_before_training'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'seed': args.seed,
            'query_route_topk': query_topk_values,
            'document_route_topk': document_topk_values,
            'read_budgets': read_budgets,
            'projection_dims': projection_dims,
        },
        'inputs': {
            'dense_cache': source_signature(args.dense_cache),
            'token_cache': source_signature(args.token_cache),
            'validation_data': source_signature(args.validation_data),
            'router_checkpoint': source_signature(args.router_checkpoint),
        },
        'counts': {
            'queries': len(dense.queries),
            'documents': len(dense.documents),
            'valid_query_tokens': int(tokens.query_mask.sum()),
            'valid_document_tokens': int(tokens.document_mask.sum()),
        },
        'controls': controls,
        'best_full': best_full,
        'best_compact': best_compact,
        'gate': gate,
        'rows': rows,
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
