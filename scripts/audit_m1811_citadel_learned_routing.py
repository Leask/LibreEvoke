#!/usr/bin/env python3
"""Audit official CITADEL learned routing in one payload posting index."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from audit_m1800_token_routed_payload import (
    PostingIndex,
    TokenRoutes,
    build_posting_index,
    candidate_upper_ranking,
    exact_maxsim_scores,
    fixed_overlap,
    load_positive_indices,
    positive_metrics,
    quantize_dequantize,
    rankings_from_scores,
    source_signature,
)
from train_m1600_balanced_discrete_posting import load_text_pool


SCHEMA = 'm1811_citadel_learned_routing_v1'


@dataclass(frozen=True)
class CITADELPool:
    token_states: np.ndarray
    token_mask: np.ndarray
    cls_states: np.ndarray
    route_keys: np.ndarray
    route_weights: np.ndarray

    @property
    def routes(self) -> TokenRoutes:
        return TokenRoutes(
            keys=self.route_keys,
            weights=self.route_weights,
            mask=self.token_mask,
        )


class CITADELEncoder(nn.Module):
    """Minimal loader for the official shared CITADEL checkpoint."""

    def __init__(self, checkpoint: Path, model_name: str) -> None:
        super().__init__()
        from transformers import BertConfig, BertForMaskedLM

        config = BertConfig.from_pretrained(model_name)
        config.output_hidden_states = True
        self.transformer = BertForMaskedLM(config)
        self.token_project = nn.Linear(config.hidden_size, 32)
        self.cls_project = nn.Linear(config.hidden_size, 128)

        payload = torch.load(
            checkpoint,
            map_location='cpu',
            weights_only=False,
        )
        state = payload['state_dict']
        prefix = 'query_encoder.'
        encoder_state = {
            key.removeprefix(prefix): value
            for key, value in state.items()
            if key.startswith(prefix)
        }
        transformer_state = {
            key.removeprefix('transformer.'): value
            for key, value in encoder_state.items()
            if key.startswith('transformer.')
            and key != 'transformer.bert.embeddings.position_ids'
        }
        missing, unexpected = self.transformer.load_state_dict(
            transformer_state,
            strict=False,
        )
        allowed_missing = {
            'bert.embeddings.position_ids',
        }
        if set(missing) - allowed_missing or unexpected:
            raise ValueError(
                f'CITADEL transformer mismatch missing={missing} '
                f'unexpected={unexpected}'
            )
        self.token_project.load_state_dict(
            {
                'weight': encoder_state['tok_project.0.weight'],
                'bias': encoder_state['tok_project.0.bias'],
            }
        )
        self.cls_project.load_state_dict(
            {
                'weight': encoder_state['cls_project.0.weight'],
                'bias': encoder_state['cls_project.0.bias'],
            }
        )
        del payload, state, encoder_state, transformer_state

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        route_topk: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            output_hidden_states=True,
        )
        hidden = outputs.hidden_states[-1]
        token_hidden = hidden[:, 1:, :]
        token_mask = attention_mask[:, 1:].bool()
        token_states = self.token_project(token_hidden)
        token_states = token_states * token_mask[..., None]
        route_logits = outputs.logits[:, 1:, :]
        route_values = torch.log1p(functional.relu(route_logits))
        route_values = route_values * token_mask[..., None]
        route_weights, route_keys = route_values.topk(route_topk, dim=-1)
        cls_states = self.cls_project(hidden[:, 0, :])
        return token_states, cls_states, route_keys, route_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-name', default='bert-base-uncased')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1811)
    parser.add_argument('--validation-limit', type=int, default=250)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--query-max-length', type=int, default=32)
    parser.add_argument('--document-max-length', type=int, default=128)
    parser.add_argument('--encode-batch-size', type=int, default=16)
    parser.add_argument('--max-route-topk', type=int, default=5)
    parser.add_argument('--query-route-topk', default='1,2')
    parser.add_argument('--document-route-topk', default='1,2,5')
    parser.add_argument('--pruning-thresholds', default='0,0.5,0.9')
    parser.add_argument('--read-budgets', default='1,2,4,8,16')
    parser.add_argument('--maxsim-document-batch-size', type=int, default=128)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1811] {message}', flush=True)


def parse_ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(value.strip()) for value in raw.split(',') if value.strip())
    if not values or any(value <= 0 for value in values):
        raise ValueError('expected positive integer list')
    return tuple(dict.fromkeys(values))


def parse_floats(
    raw: str,
    *,
    allow_zero: bool = False,
) -> tuple[float, ...]:
    values = tuple(
        float(value.strip()) for value in raw.split(',') if value.strip()
    )
    minimum = 0.0 if allow_zero else np.nextafter(0.0, 1.0)
    if not values or any(value < minimum for value in values):
        raise ValueError('expected non-negative float list')
    return tuple(dict.fromkeys(values))


def cache_manifest(
    source: Path,
    checkpoint: Path,
    *,
    kind: str,
    limit: int,
    documents_per_row: int,
    max_length: int,
    route_topk: int,
) -> dict[str, Any]:
    return {
        'schema': f'{SCHEMA}_cache_v1',
        'source': source_signature(source),
        'checkpoint': source_signature(checkpoint),
        'kind': kind,
        'limit': limit,
        'documents_per_row': documents_per_row,
        'max_length': max_length,
        'route_topk': route_topk,
    }


@torch.no_grad()
def encode_texts(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model: CITADELEncoder,
    device: torch.device,
    max_length: int,
    route_topk: int,
    batch_size: int,
    kind: str,
) -> CITADELPool:
    token_length = max_length - 1
    token_states = np.zeros((len(texts), token_length, 32), dtype=np.float16)
    token_mask = np.zeros((len(texts), token_length), dtype=np.bool_)
    cls_states = np.zeros((len(texts), 128), dtype=np.float16)
    route_keys = np.full(
        (len(texts), token_length, route_topk),
        -1,
        dtype=np.int32,
    )
    route_weights = np.zeros(
        (len(texts), token_length, route_topk),
        dtype=np.float16,
    )
    for start in range(0, len(texts), batch_size):
        stop = min(start + batch_size, len(texts))
        encoded = tokenizer(
            texts[start:stop],
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
        )
        attention_mask = encoded['attention_mask'][:, 1:].bool()
        values, cls, keys, weights = model(
            encoded['input_ids'].to(device),
            encoded['attention_mask'].to(device),
            route_topk=route_topk,
        )
        keys = keys.masked_fill(~attention_mask.to(device)[..., None], -1)
        weights = weights.masked_fill(
            ~attention_mask.to(device)[..., None],
            0.0,
        )
        token_states[start:stop] = values.cpu().numpy().astype(np.float16)
        token_mask[start:stop] = attention_mask.numpy()
        cls_states[start:stop] = cls.cpu().numpy().astype(np.float16)
        route_keys[start:stop] = keys.cpu().numpy().astype(np.int32)
        route_weights[start:stop] = weights.cpu().numpy().astype(np.float16)
        log(f'encoded {kind} {stop}/{len(texts)}')
    return CITADELPool(
        token_states=token_states,
        token_mask=token_mask,
        cls_states=cls_states,
        route_keys=route_keys,
        route_weights=route_weights,
    )


def prepare_pool(
    cache_path: Path,
    texts: Sequence[str],
    *,
    source: Path,
    checkpoint: Path,
    tokenizer: Any,
    model: CITADELEncoder,
    device: torch.device,
    kind: str,
    limit: int,
    documents_per_row: int,
    max_length: int,
    route_topk: int,
    batch_size: int,
) -> CITADELPool:
    manifest = cache_manifest(
        source,
        checkpoint,
        kind=kind,
        limit=limit,
        documents_per_row=documents_per_row,
        max_length=max_length,
        route_topk=route_topk,
    )
    manifest_path = cache_path.with_suffix('.manifest.json')
    if cache_path.is_file() and manifest_path.is_file():
        actual = json.loads(manifest_path.read_text(encoding='utf-8'))
        if actual == manifest:
            payload = np.load(cache_path, allow_pickle=False)
            log(f'validated cache {cache_path}')
            return CITADELPool(
                token_states=payload['token_states'],
                token_mask=payload['token_mask'],
                cls_states=payload['cls_states'],
                route_keys=payload['route_keys'],
                route_weights=payload['route_weights'],
            )
    pool = encode_texts(
        texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=max_length,
        route_topk=route_topk,
        batch_size=batch_size,
        kind=kind,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp.npz')
    np.savez(
        temporary,
        token_states=pool.token_states,
        token_mask=pool.token_mask,
        cls_states=pool.cls_states,
        route_keys=pool.route_keys,
        route_weights=pool.route_weights,
    )
    temporary.replace(cache_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return pool


def prune_routes(
    routes: TokenRoutes,
    *,
    route_topk: int,
    threshold: float,
) -> TokenRoutes:
    keys = routes.keys[..., :route_topk].copy()
    weights = routes.weights[..., :route_topk].copy()
    keep = weights > threshold
    keys[~keep] = -1
    weights[~keep] = 0.0
    return TokenRoutes(keys=keys, weights=weights, mask=routes.mask)


def overlap_metrics(
    rankings: Sequence[Sequence[int]],
    target: Sequence[Sequence[int]],
) -> dict[str, float]:
    return {
        f'overlap_at_{depth}': statistics.fmean(
            fixed_overlap(ranking, expected, depth)
            for ranking, expected in zip(rankings, target)
        )
        for depth in (10, 100, 256)
    }


def routed_query_product(
    query_states: np.ndarray,
    query_mask: np.ndarray,
    query_routes: TokenRoutes,
    query_index: int,
    index: PostingIndex,
    *,
    query_route_topk: int,
    read_budget: int,
) -> tuple[list[int], set[int], int, int, np.ndarray]:
    token_scores: list[dict[int, float]] = []
    probes = []
    for token in np.flatnonzero(query_mask[query_index]).tolist():
        token_scores.append({})
        local = len(token_scores) - 1
        for route_index in range(query_route_topk):
            key = int(query_routes.keys[query_index, token, route_index])
            if key < 0:
                continue
            query_weight = float(
                query_routes.weights[query_index, token, route_index]
            )
            posting = index.postings.get(key)
            if posting is None:
                continue
            utility = query_weight / math.sqrt(max(len(posting), 1))
            probes.append((utility, local, token, key, query_weight))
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
        dots = index.token_states[posting] @ query_values[token]
        dots *= query_weight * index.token_weights[posting]
        dots = np.maximum(dots, 0.0)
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
    score_vector = np.zeros(index.document_count, dtype=np.float32)
    for document, value in scores.items():
        score_vector[document] = value
    return ranking, candidates, reads, opened, score_vector


def exact_route_control(
    query_pool: CITADELPool,
    document_pool: CITADELPool,
    query_routes: TokenRoutes,
    document_routes: TokenRoutes,
    *,
    query_topk: int,
    document_topk: int,
) -> tuple[PostingIndex, list[list[int]], np.ndarray, list[int]]:
    index = build_posting_index(
        document_pool.token_states,
        document_routes,
        route_topk=document_topk,
    )
    rankings = []
    score_rows = []
    reads = []
    full_budget = len(index.token_states) + 1
    for query_index in range(len(query_pool.token_states)):
        ranking, _candidates, read_count, _opened, scores = (
            routed_query_product(
                query_pool.token_states,
                query_pool.token_mask,
                query_routes,
                query_index,
                index,
                query_route_topk=query_topk,
                read_budget=full_budget,
            )
        )
        rankings.append(ranking)
        score_rows.append(scores)
        reads.append(read_count)
    return index, rankings, np.stack(score_rows), reads


def evaluate_frontier(
    query_pool: CITADELPool,
    document_pool: CITADELPool,
    positives: tuple[int, ...],
    maxsim_rankings: list[list[int]],
    *,
    query_topks: tuple[int, ...],
    document_topks: tuple[int, ...],
    thresholds: tuple[float, ...],
    read_budgets: tuple[float, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    controls = []
    for threshold in thresholds:
        for document_topk in document_topks:
            document_routes = prune_routes(
                document_pool.routes,
                route_topk=document_topk,
                threshold=threshold,
            )
            for query_topk in query_topks:
                query_routes = prune_routes(
                    query_pool.routes,
                    route_topk=query_topk,
                    threshold=0.0,
                )
                exact_index, exact_rankings, exact_scores, exact_reads = (
                    exact_route_control(
                        query_pool,
                        document_pool,
                        query_routes,
                        document_routes,
                        query_topk=query_topk,
                        document_topk=document_topk,
                    )
                )
                exact_positive = positive_metrics(exact_rankings, positives)
                exact_vs_maxsim = overlap_metrics(
                    exact_rankings,
                    maxsim_rankings,
                )
                cls_scores = (
                    query_pool.cls_states.astype(np.float32)
                    @ document_pool.cls_states.astype(np.float32).T
                )
                with_cls = rankings_from_scores(exact_scores + cls_scores)
                controls.append(
                    {
                        'query_route_topk': query_topk,
                        'document_route_topk': document_topk,
                        'pruning_threshold': threshold,
                        'exact_vs_maxsim': exact_vs_maxsim,
                        'exact_positive': exact_positive,
                        'with_cls_positive': positive_metrics(
                            with_cls,
                            positives,
                        ),
                        'reads_mean': statistics.fmean(exact_reads),
                        'index_entries': len(exact_index.token_states),
                        'max_posting_length': max(
                            (len(value) for value in exact_index.postings.values()),
                            default=0,
                        ),
                    }
                )
                for payload_name in ('fp16-32', 'int8-32'):
                    query_payload = query_pool.token_states.astype(
                        np.float32,
                        copy=False,
                    )
                    document_payload = document_pool.token_states.astype(
                        np.float32,
                        copy=False,
                    )
                    bytes_per_vector = 64
                    if payload_name == 'int8-32':
                        query_payload, _ = quantize_dequantize(query_payload)
                        document_payload, bytes_per_vector = (
                            quantize_dequantize(document_payload)
                        )
                    index = build_posting_index(
                        document_payload,
                        document_routes,
                        route_topk=document_topk,
                    )
                    bytes_per_posting = bytes_per_vector + 8
                    index_bytes_per_document = (
                        len(index.token_states) * bytes_per_posting
                        / len(document_pool.token_states)
                    )
                    for read_ratio in read_budgets:
                        read_budget = max(
                            1,
                            int(read_ratio * len(document_pool.token_states)),
                        )
                        direct = []
                        upper = []
                        reads = []
                        candidates = []
                        for query_index in range(len(query_pool.token_states)):
                            ranking, candidate_set, read_count, _opened, _ = (
                                routed_query_product(
                                    query_payload,
                                    query_pool.token_mask,
                                    query_routes,
                                    query_index,
                                    index,
                                    query_route_topk=query_topk,
                                    read_budget=read_budget,
                                )
                            )
                            direct.append(ranking)
                            upper.append(
                                candidate_upper_ranking(
                                    exact_scores,
                                    query_index,
                                    candidate_set,
                                )
                            )
                            reads.append(read_count)
                            candidates.append(len(candidate_set))
                        direct_metrics = overlap_metrics(
                            direct,
                            exact_rankings,
                        )
                        upper_metrics = overlap_metrics(
                            upper,
                            exact_rankings,
                        )
                        upper_o100 = upper_metrics['overlap_at_100']
                        direct_o100 = direct_metrics['overlap_at_100']
                        rows.append(
                            {
                                'payload': payload_name,
                                'query_route_topk': query_topk,
                                'document_route_topk': document_topk,
                                'pruning_threshold': threshold,
                                'read_budget_ratio': read_ratio,
                                'exact_vs_maxsim': exact_vs_maxsim,
                                'exact_positive': exact_positive,
                                'candidate_upper_vs_exact': upper_metrics,
                                'direct_vs_exact': direct_metrics,
                                'score_retention_at_100': (
                                    direct_o100 / upper_o100
                                    if upper_o100 > 0.0 else 0.0
                                ),
                                'direct_positive': positive_metrics(
                                    direct,
                                    positives,
                                ),
                                'document_equivalent_reads': (
                                    statistics.fmean(reads)
                                    / len(document_pool.token_states)
                                ),
                                'decoded_entries_mean': statistics.fmean(reads),
                                'decoded_payload_bytes_mean': (
                                    statistics.fmean(reads)
                                    * bytes_per_posting
                                ),
                                'candidates_mean': statistics.fmean(candidates),
                                'index_bytes_per_document': (
                                    index_bytes_per_document
                                ),
                                'index_entries': len(index.token_states),
                            }
                        )
                log(
                    f'evaluated q={query_topk} d={document_topk} '
                    f'threshold={threshold}'
                )
    return rows, controls


def select_best_policy(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    compact = [row for row in rows if row['payload'] == 'int8-32']
    feasible = [
        row
        for row in compact
        if row['decoded_payload_bytes_mean'] <= 1024 * 1024
        and row['index_bytes_per_document'] <= 10 * 1024
    ]
    candidates = feasible or compact
    if not candidates:
        raise ValueError('no CITADEL policies were evaluated')
    return max(
        candidates,
        key=lambda row: (
            row['candidate_upper_vs_exact']['overlap_at_100'],
            row['direct_vs_exact']['overlap_at_100'],
            row['score_retention_at_100'],
            -row['decoded_payload_bytes_mean'],
        ),
    )


def render(summary: dict[str, Any]) -> str:
    row = summary['best_policy']
    maxsim = summary['maxsim_control']
    lines = [
        '# M1811 CITADEL Learned-Routing Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '## Representation Control',
        '',
        f"- MaxSim positive MRR@100: `{maxsim['positive_mrr_at_100']:.6f}`",
        f"- MaxSim positive Recall@100: `{maxsim['positive_recall_at_100']:.6f}`",
        '',
        '## Best Token-Only Posting Policy',
        '',
        '| qTopK | dTopK | Prune | Cap | Exact/MaxSim O@100 | '
        'Upper O@100 | Direct O@100 | Retention | Exact MRR | Direct MRR | '
        'KB/query | KB/doc |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
        (
            f"| {row['query_route_topk']} | {row['document_route_topk']} | "
            f"{row['pruning_threshold']:.1f} | "
            f"{row['read_budget_ratio']:.1f}x | "
            f"{row['exact_vs_maxsim']['overlap_at_100']:.6f} | "
            f"{row['candidate_upper_vs_exact']['overlap_at_100']:.6f} | "
            f"{row['direct_vs_exact']['overlap_at_100']:.6f} | "
            f"{row['score_retention_at_100']:.6f} | "
            f"{row['exact_positive']['positive_mrr_at_100']:.6f} | "
            f"{row['direct_positive']['positive_mrr_at_100']:.6f} | "
            f"{row['decoded_payload_bytes_mean'] / 1024.0:.2f} | "
            f"{row['index_bytes_per_document'] / 1024.0:.2f} |"
        ),
        '',
        '## Gate',
        '',
        *[
            f'- {name}: `{value}`'
            for name, value in summary['gate'].items()
        ],
        '',
        'CLS dense access is diagnostic-only and excluded from the gate.',
    ]
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device != 'cuda' or torch.cuda.is_available()
        else 'cpu'
    )
    query_topks = parse_ints(args.query_route_topk)
    document_topks = parse_ints(args.document_route_topk)
    thresholds = parse_floats(args.pruning_thresholds, allow_zero=True)
    read_budgets = parse_floats(args.read_budgets)
    if max((*query_topks, *document_topks)) > args.max_route_topk:
        raise ValueError('requested route depth exceeds cached maximum')

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = CITADELEncoder(args.checkpoint, args.model_name).to(device).eval()
    queries, documents = load_text_pool(
        args.validation_data,
        limit=args.validation_limit,
        documents_per_row=args.documents_per_row,
    )
    query_pool = prepare_pool(
        args.cache_dir / 'queries.npz',
        queries,
        source=args.validation_data,
        checkpoint=args.checkpoint,
        tokenizer=tokenizer,
        model=model,
        device=device,
        kind='query',
        limit=args.validation_limit,
        documents_per_row=args.documents_per_row,
        max_length=args.query_max_length,
        route_topk=args.max_route_topk,
        batch_size=args.encode_batch_size,
    )
    document_pool = prepare_pool(
        args.cache_dir / 'documents.npz',
        documents,
        source=args.validation_data,
        checkpoint=args.checkpoint,
        tokenizer=tokenizer,
        model=model,
        device=device,
        kind='document',
        limit=args.validation_limit,
        documents_per_row=args.documents_per_row,
        max_length=args.document_max_length,
        route_topk=args.max_route_topk,
        batch_size=args.encode_batch_size,
    )
    del model
    torch.cuda.empty_cache()
    positives = load_positive_indices(
        args.validation_data,
        limit=len(query_pool.token_states),
        documents_per_row=args.documents_per_row,
        expected_documents=len(document_pool.token_states),
    )
    maxsim_scores = exact_maxsim_scores(
        query_pool.token_states,
        query_pool.token_mask,
        document_pool.token_states,
        document_pool.token_mask,
        device=device,
        document_batch_size=args.maxsim_document_batch_size,
    )
    maxsim_rankings = rankings_from_scores(maxsim_scores)
    maxsim_control = positive_metrics(maxsim_rankings, positives)
    rows, controls = evaluate_frontier(
        query_pool,
        document_pool,
        positives,
        maxsim_rankings,
        query_topks=query_topks,
        document_topks=document_topks,
        thresholds=thresholds,
        read_budgets=read_budgets,
    )
    best = select_best_policy(rows)
    gate = {
        'maxsim_positive': maxsim_control['positive_mrr_at_100'] >= 0.70,
        'learned_route_geometry': (
            best['exact_vs_maxsim']['overlap_at_100'] >= 0.75
        ),
        'learned_route_positive': (
            best['exact_positive']['positive_mrr_at_100']
            >= maxsim_control['positive_mrr_at_100'] - 0.05
        ),
        'candidate_capacity': (
            best['candidate_upper_vs_exact']['overlap_at_100'] >= 0.90
        ),
        'score_retention': best['score_retention_at_100'] >= 0.90,
        'positive_floor': (
            best['direct_positive']['positive_mrr_at_100']
            >= best['exact_positive']['positive_mrr_at_100'] - 0.03
        ),
        'query_payload_cost': (
            best['decoded_payload_bytes_mean'] <= 1024 * 1024
        ),
        'index_payload_cost': (
            best['index_bytes_per_document'] <= 10 * 1024
        ),
    }
    decision = (
        'authorize_small_native_citadel_route'
        if all(gate.values())
        else 'stop_citadel_product_import'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'seed': args.seed,
            'query_route_topk': query_topks,
            'document_route_topk': document_topks,
            'pruning_thresholds': thresholds,
            'read_budgets': read_budgets,
            'query_max_length': args.query_max_length,
            'document_max_length': args.document_max_length,
        },
        'inputs': {
            'checkpoint': source_signature(args.checkpoint),
            'validation_data': source_signature(args.validation_data),
        },
        'counts': {
            'queries': len(query_pool.token_states),
            'documents': len(document_pool.token_states),
            'query_tokens': int(query_pool.token_mask.sum()),
            'document_tokens': int(document_pool.token_mask.sum()),
        },
        'maxsim_control': maxsim_control,
        'best_policy': best,
        'gate': gate,
        'route_controls': controls,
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
