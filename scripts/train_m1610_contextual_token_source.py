#!/usr/bin/env python3
"""Train and audit the M1610B contextual token-routed posting source."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from build_m1520_ursi_codebook import batched
from research_sae_m1540_latent_terms_reproduction import (
    init_clearml,
    load_encoder,
    resolve_device,
)
from train_m1600_balanced_discrete_posting import (
    DensePool,
    load_text_pool,
    overlap_indices,
)


SCHEMA = 'm1610_contextual_token_source_v1'


@dataclass(frozen=True)
class TokenPool:
    query_states: np.ndarray
    query_mask: np.ndarray
    query_token_ids: np.ndarray
    document_states: np.ndarray
    document_mask: np.ndarray
    document_token_ids: np.ndarray


@dataclass(frozen=True)
class RouterConfig:
    seed: int
    keys: int
    query_topk: int
    document_topk: int
    max_steps: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    logit_scale: float
    temperature: float
    margin: float
    lambda_margin: float
    lambda_balance: float
    lambda_activation: float
    lambda_anchor: float
    positive_window: int
    negative_start: int
    eval_every: int
    read_ratios: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--dense-cache-dir', type=Path, required=True)
    parser.add_argument('--token-cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1611)
    parser.add_argument('--train-limit', type=int, default=1000)
    parser.add_argument('--validation-limit', type=int, default=250)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--query-max-tokens', type=int, default=16)
    parser.add_argument('--document-max-tokens', type=int, default=32)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=128)
    parser.add_argument('--encode-batch-size', type=int, default=16)
    parser.add_argument('--keys', type=int, default=2048)
    parser.add_argument('--query-topk', type=int, default=2)
    parser.add_argument('--document-topk', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--logit-scale', type=float, default=8.0)
    parser.add_argument('--temperature', type=float, default=0.10)
    parser.add_argument('--margin', type=float, default=0.10)
    parser.add_argument('--lambda-margin', type=float, default=0.50)
    parser.add_argument('--lambda-balance', type=float, default=0.01)
    parser.add_argument('--lambda-activation', type=float, default=1.0e-4)
    parser.add_argument('--lambda-anchor', type=float, default=0.01)
    parser.add_argument('--positive-window', type=int, default=32)
    parser.add_argument('--negative-start', type=int, default=128)
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--read-ratios', default='0.075,0.15')
    parser.add_argument('--kmeans-samples', type=int, default=10000)
    parser.add_argument('--kmeans-steps', type=int, default=3)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--clearml-project', default='II42/M1610')
    parser.add_argument('--clearml-task', default='m1610b-contextual-token')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1610b] {message}', flush=True)


def parse_read_ratios(raw: str) -> tuple[float, ...]:
    values = tuple(
        float(value.strip()) for value in raw.split(',') if value.strip()
    )
    if not values or any(value <= 0.0 or value > 0.30 for value in values):
        raise ValueError('read ratios must be in (0, 0.30]')
    return values


def source_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def token_manifest(
    *,
    source: Path,
    model_path: Path,
    limit: int,
    documents_per_row: int,
    query_max_tokens: int,
    document_max_tokens: int,
    query_max_length: int,
    document_max_length: int,
) -> dict[str, Any]:
    return {
        'schema': f'{SCHEMA}_token_cache_v1',
        'source': source_signature(source),
        'model_config': source_signature(model_path / 'config.json'),
        'limit': limit,
        'documents_per_row': documents_per_row,
        'query_max_tokens': query_max_tokens,
        'document_max_tokens': document_max_tokens,
        'query_max_length': query_max_length,
        'document_max_length': document_max_length,
        'query_prefix': '',
    }


def load_dense_pool(path: Path) -> DensePool:
    payload = np.load(path, allow_pickle=False)
    return DensePool(
        queries=payload['queries'],
        documents=payload['documents'],
        candidates=payload['candidates'],
        dense_top256=payload['dense_top256'],
        query_ids=tuple(str(value) for value in payload['query_ids']),
        document_ids=tuple(str(value) for value in payload['document_ids']),
    )


@torch.no_grad()
def encode_token_texts(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    encoder: Any,
    device: torch.device,
    max_length: int,
    max_tokens: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    states = np.zeros(
        (len(texts), max_tokens, encoder.config.hidden_size),
        dtype=np.float16,
    )
    mask = np.zeros((len(texts), max_tokens), dtype=np.bool_)
    token_ids = np.zeros((len(texts), max_tokens), dtype=np.int32)
    offset = 0
    for batch in batched(list(texts), batch_size):
        encoded = tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
            return_tensors='pt',
        )
        special = encoded.pop('special_tokens_mask').bool()
        model_inputs = {key: value.to(device) for key, value in encoded.items()}
        hidden = encoder(**model_inputs).last_hidden_state.float()
        hidden = functional.normalize(hidden, dim=-1)
        valid = encoded['attention_mask'].bool() & ~special
        for row in range(len(batch)):
            indices = valid[row].nonzero(as_tuple=False).squeeze(-1)
            indices = indices[:max_tokens]
            count = len(indices)
            if not count:
                continue
            states[offset + row, :count] = (
                hidden[row, indices.to(device)].cpu().numpy().astype(np.float16)
            )
            mask[offset + row, :count] = True
            token_ids[offset + row, :count] = (
                encoded['input_ids'][row, indices].cpu().numpy()
            )
        offset += len(batch)
        if offset % 512 == 0 or offset == len(texts):
            log(f'encoded token states {offset}/{len(texts)}')
    return states, mask, token_ids


def prepare_token_pool(
    *,
    cache_path: Path,
    source: Path,
    model_path: Path,
    tokenizer: Any,
    encoder: Any,
    device: torch.device,
    limit: int,
    documents_per_row: int,
    query_max_tokens: int,
    document_max_tokens: int,
    query_max_length: int,
    document_max_length: int,
    batch_size: int,
) -> TokenPool:
    manifest = token_manifest(
        source=source,
        model_path=model_path,
        limit=limit,
        documents_per_row=documents_per_row,
        query_max_tokens=query_max_tokens,
        document_max_tokens=document_max_tokens,
        query_max_length=query_max_length,
        document_max_length=document_max_length,
    )
    manifest_path = cache_path.with_suffix('.manifest.json')
    if cache_path.is_file() and manifest_path.is_file():
        actual = json.loads(manifest_path.read_text(encoding='utf-8'))
        if actual == manifest:
            payload = np.load(cache_path, allow_pickle=False)
            log(f'validated token cache {cache_path}')
            return TokenPool(
                query_states=payload['query_states'],
                query_mask=payload['query_mask'],
                query_token_ids=payload['query_token_ids'],
                document_states=payload['document_states'],
                document_mask=payload['document_mask'],
                document_token_ids=payload['document_token_ids'],
            )
    queries, documents = load_text_pool(
        source,
        limit=limit,
        documents_per_row=documents_per_row,
    )
    log(f'encoding token pool queries={len(queries)} docs={len(documents)}')
    query_states, query_mask, query_token_ids = encode_token_texts(
        queries,
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        max_length=query_max_length,
        max_tokens=query_max_tokens,
        batch_size=batch_size,
    )
    document_states, document_mask, document_token_ids = encode_token_texts(
        documents,
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        max_length=document_max_length,
        max_tokens=document_max_tokens,
        batch_size=batch_size,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp.npz')
    np.savez(
        temporary,
        query_states=query_states,
        query_mask=query_mask,
        query_token_ids=query_token_ids,
        document_states=document_states,
        document_mask=document_mask,
        document_token_ids=document_token_ids,
    )
    temporary.replace(cache_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return TokenPool(
        query_states=query_states,
        query_mask=query_mask,
        query_token_ids=query_token_ids,
        document_states=document_states,
        document_mask=document_mask,
        document_token_ids=document_token_ids,
    )


class ContextualTokenRouter(nn.Module):
    """Shared latent-key router over frozen contextual token states."""

    def __init__(
        self,
        dimension: int,
        *,
        keys: int,
        logit_scale: float,
    ) -> None:
        super().__init__()
        if keys <= 1:
            raise ValueError('keys must exceed one')
        self.dimension = dimension
        self.keys = keys
        self.logit_scale = logit_scale
        self.codebook = nn.Parameter(torch.empty(keys, dimension))
        self.bias = nn.Parameter(torch.zeros(keys))
        self.register_buffer('initial_codebook', torch.empty(keys, dimension))
        nn.init.normal_(self.codebook, std=dimension ** -0.5)
        self.initial_codebook.copy_(
            functional.normalize(self.codebook.detach(), dim=-1)
        )

    def logits(self, states: torch.Tensor) -> torch.Tensor:
        states = functional.normalize(states.float(), dim=-1)
        codebook = functional.normalize(self.codebook, dim=-1)
        return self.logit_scale * (states @ codebook.T) + self.bias

    def activations(self, states: torch.Tensor) -> torch.Tensor:
        return torch.log1p(functional.relu(self.logits(states)))

    def pooled(
        self,
        states: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.logits(states)
        activation = torch.log1p(functional.relu(logits))
        activation = activation.masked_fill(~mask[..., None], -torch.inf)
        pooled = activation.max(dim=1).values.clamp_min(0.0)
        return pooled, logits

    @torch.no_grad()
    def initialize_codebook(
        self,
        states: torch.Tensor,
        mask: torch.Tensor,
        *,
        samples: int,
        steps: int,
        seed: int,
    ) -> None:
        values = states[mask].float()
        generator = torch.Generator(device=values.device).manual_seed(seed)
        if len(values) > samples:
            indices = torch.randperm(
                len(values),
                generator=generator,
                device=values.device,
            )[:samples]
            values = values[indices]
        values = functional.normalize(values, dim=-1)
        indices = torch.randperm(
            len(values),
            generator=generator,
            device=values.device,
        )[:self.keys]
        if len(indices) < self.keys:
            extra = torch.randint(
                len(values),
                (self.keys - len(indices),),
                generator=generator,
                device=values.device,
            )
            indices = torch.cat((indices, extra))
        centroids = values[indices].clone()
        for _step in range(steps):
            totals = torch.zeros_like(centroids)
            counts = torch.zeros(self.keys, device=values.device)
            for start in range(0, len(values), 2048):
                batch = values[start:start + 2048]
                assignment = (batch @ centroids.T).argmax(dim=-1)
                totals.index_add_(0, assignment, batch)
                counts.index_add_(
                    0,
                    assignment,
                    torch.ones_like(assignment, dtype=torch.float32),
                )
            nonempty = counts > 0
            centroids[nonempty] = (
                totals[nonempty] / counts[nonempty, None]
            )
            centroids = functional.normalize(centroids, dim=-1)
        self.codebook.copy_(centroids)
        self.initial_codebook.copy_(centroids)


def load_balance_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    values = logits[mask]
    probabilities = functional.softmax(values, dim=-1)
    marginal = probabilities.mean(dim=0)
    hard = functional.one_hot(
        values.argmax(dim=-1),
        num_classes=values.shape[-1],
    ).float().mean(dim=0)
    return values.shape[-1] * (marginal * hard).sum()


def training_loss(
    model: ContextualTokenRouter,
    query_states: torch.Tensor,
    query_mask: torch.Tensor,
    positive_states: torch.Tensor,
    positive_mask: torch.Tensor,
    negative_states: torch.Tensor,
    negative_mask: torch.Tensor,
    *,
    config: RouterConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    query, query_logits = model.pooled(query_states, query_mask)
    positive, positive_logits = model.pooled(positive_states, positive_mask)
    negative, negative_logits = model.pooled(negative_states, negative_mask)
    query = functional.normalize(query, dim=-1)
    positive = functional.normalize(positive, dim=-1)
    negative = functional.normalize(negative, dim=-1)
    scores = query @ positive.T / config.temperature
    labels = torch.arange(len(query), device=query.device)
    contrastive = functional.cross_entropy(scores, labels)
    positive_score = (query * positive).sum(dim=-1)
    negative_score = (query * negative).sum(dim=-1)
    margin = functional.softplus(
        config.margin - positive_score + negative_score
    ).mean()
    balance = (
        load_balance_loss(positive_logits, positive_mask)
        + load_balance_loss(negative_logits, negative_mask)
    ) / 2.0
    activation = (
        model.activations(query_states)[query_mask].mean()
        + model.activations(positive_states)[positive_mask].mean()
    ) / 2.0
    codebook = functional.normalize(model.codebook, dim=-1)
    anchor = (codebook - model.initial_codebook).pow(2).mean()
    total = (
        contrastive
        + config.lambda_margin * margin
        + config.lambda_balance * balance
        + config.lambda_activation * activation
        + config.lambda_anchor * anchor
    )
    diagnostics = {
        'loss': float(total.detach()),
        'contrastive': float(contrastive.detach()),
        'margin': float(margin.detach()),
        'balance': float(balance.detach()),
        'activation': float(activation.detach()),
        'anchor': float(anchor.detach()),
        'positive_score': float(positive_score.mean().detach()),
        'negative_score': float(negative_score.mean().detach()),
    }
    return total, diagnostics


@torch.no_grad()
def route_tokens(
    model: ContextualTokenRouter,
    states: np.ndarray,
    mask: np.ndarray,
    *,
    topk: int,
    device: torch.device,
    batch_size: int = 64,
) -> list[tuple[np.ndarray, np.ndarray]]:
    output = []
    for start in range(0, len(states), batch_size):
        batch_states = torch.from_numpy(states[start:start + batch_size]).to(
            device
        )
        batch_mask = torch.from_numpy(mask[start:start + batch_size]).to(device)
        activation = model.activations(batch_states)
        values, keys = activation.topk(topk, dim=-1)
        for row in range(len(batch_states)):
            key_values: dict[int, float] = {}
            for token in batch_mask[row].nonzero(as_tuple=False).squeeze(-1):
                for key, value in zip(
                    keys[row, token].tolist(),
                    values[row, token].tolist(),
                ):
                    key_values[int(key)] = max(
                        key_values.get(int(key), 0.0),
                        float(value),
                    )
            ordered = sorted(
                key_values.items(),
                key=lambda item: (-item[1], item[0]),
            )
            output.append(
                (
                    np.asarray([item[0] for item in ordered], dtype=np.int32),
                    np.asarray([item[1] for item in ordered], dtype=np.float32),
                )
            )
    return output


def lexical_routes(
    token_ids: np.ndarray,
    mask: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    output = []
    for row_ids, row_mask in zip(token_ids, mask):
        keys = sorted(set(int(value) for value in row_ids[row_mask].tolist()))
        output.append(
            (
                np.asarray(keys, dtype=np.int32),
                np.ones(len(keys), dtype=np.float32),
            )
        )
    return output


def build_postings(
    routes: list[tuple[np.ndarray, np.ndarray]],
    *,
    key_count: int,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    postings: dict[int, list[int]] = defaultdict(list)
    for document_index, (keys, _weights) in enumerate(routes):
        for key in keys.tolist():
            postings[int(key)].append(document_index)
    frozen = {
        key: np.asarray(documents, dtype=np.int32)
        for key, documents in postings.items()
    }
    df = np.zeros(key_count, dtype=np.int64)
    for key, documents in frozen.items():
        if key < key_count:
            df[key] = len(documents)
    return frozen, df


def rank_candidates(
    query: np.ndarray,
    documents: np.ndarray,
    candidates: set[int],
) -> list[int]:
    if not candidates:
        return []
    indices = np.asarray(sorted(candidates), dtype=np.int32)
    scores = documents[indices] @ query
    order = np.argsort(-scores, kind='stable')[:256]
    return indices[order].tolist()


def evaluate_routes(
    pool: DensePool,
    query_routes: list[tuple[np.ndarray, np.ndarray]],
    document_routes: list[tuple[np.ndarray, np.ndarray]],
    *,
    key_count: int,
    read_ratios: tuple[float, ...],
    lexical_order: bool = False,
) -> dict[str, dict[str, float]]:
    postings, df = build_postings(document_routes, key_count=key_count)
    output = {}
    for read_ratio in read_ratios:
        budget = max(1, int(read_ratio * len(pool.documents)))
        overlaps: dict[int, list[float]] = {10: [], 100: [], 256: []}
        reads = []
        unions = []
        for query_index, (keys, weights) in enumerate(query_routes):
            if lexical_order:
                order = sorted(
                    range(len(keys)),
                    key=lambda index: (
                        len(postings.get(int(keys[index]), ())),
                        int(keys[index]),
                    ),
                )
            else:
                order = list(range(len(keys)))
            candidates: set[int] = set()
            read_count = 0
            for index in order:
                key = int(keys[index])
                posting = postings.get(key)
                if posting is None:
                    continue
                if read_count + len(posting) > budget:
                    continue
                candidates.update(int(value) for value in posting.tolist())
                read_count += len(posting)
            ranking = rank_candidates(
                pool.queries[query_index],
                pool.documents,
                candidates,
            )
            dense = pool.dense_top256[query_index].tolist()
            for depth in overlaps:
                overlaps[depth].append(overlap_indices(ranking, dense, depth))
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


def oracle_query(
    postings: dict[int, np.ndarray],
    document_routes: list[tuple[np.ndarray, np.ndarray]],
    dense_top: np.ndarray,
    *,
    budget: int,
) -> tuple[set[int], int, int]:
    head = set(int(value) for value in dense_top[:100])
    tail = set(int(value) for value in dense_top[100:256])
    remaining = {
        int(key)
        for document in dense_top.tolist()
        for key in document_routes[int(document)][0].tolist()
    }
    candidates: set[int] = set()
    reads = 0
    selected_keys = 0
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
        selected_keys += 1
        remaining.remove(best_key)
    return candidates, reads, selected_keys


def evaluate_oracle(
    pool: DensePool,
    document_routes: list[tuple[np.ndarray, np.ndarray]],
    *,
    key_count: int,
    read_ratio: float,
) -> dict[str, float]:
    postings, df = build_postings(document_routes, key_count=key_count)
    budget = max(1, int(read_ratio * len(pool.documents)))
    overlaps: dict[int, list[float]] = {10: [], 100: [], 256: []}
    reads = []
    key_counts = []
    for query_index, dense_top in enumerate(pool.dense_top256):
        candidates, read_count, selected_keys = oracle_query(
            postings,
            document_routes,
            dense_top,
            budget=budget,
        )
        ranking = rank_candidates(
            pool.queries[query_index],
            pool.documents,
            candidates,
        )
        dense = dense_top.tolist()
        for depth in overlaps:
            overlaps[depth].append(overlap_indices(ranking, dense, depth))
        reads.append(read_count / len(pool.documents))
        key_counts.append(selected_keys)
    ratio = df / len(pool.documents)
    return {
        'dense_overlap_at_10': statistics.fmean(overlaps[10]),
        'dense_overlap_at_100': statistics.fmean(overlaps[100]),
        'dense_overlap_at_256': statistics.fmean(overlaps[256]),
        'posting_read_ratio': statistics.fmean(reads),
        'max_df_ratio': float(ratio.max()),
        'selected_keys_mean': statistics.fmean(key_counts),
    }


@torch.no_grad()
def evaluate_model(
    model: ContextualTokenRouter,
    dense_pool: DensePool,
    token_pool: TokenPool,
    *,
    config: RouterConfig,
    device: torch.device,
) -> tuple[
    dict[str, dict[str, float]],
    list[tuple[np.ndarray, np.ndarray]],
]:
    model.eval()
    query_routes = route_tokens(
        model,
        token_pool.query_states,
        token_pool.query_mask,
        topk=config.query_topk,
        device=device,
    )
    document_routes = route_tokens(
        model,
        token_pool.document_states,
        token_pool.document_mask,
        topk=config.document_topk,
        device=device,
    )
    metrics = evaluate_routes(
        dense_pool,
        query_routes,
        document_routes,
        key_count=config.keys,
        read_ratios=config.read_ratios,
    )
    return metrics, document_routes


def checkpoint_eligible(
    metrics: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
) -> bool:
    return all(
        row['max_df_ratio'] <= 0.05
        and row['posting_read_ratio']
        <= baseline[ratio]['posting_read_ratio'] + 0.005
        for ratio, row in metrics.items()
    )


def checkpoint_score(
    metrics: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
) -> tuple[float, float, float]:
    if not checkpoint_eligible(metrics, baseline):
        return (-float('inf'), -float('inf'), -float('inf'))
    deltas_100 = [
        row['dense_overlap_at_100']
        - baseline[ratio]['dense_overlap_at_100']
        for ratio, row in metrics.items()
    ]
    deltas_256 = [
        row['dense_overlap_at_256']
        - baseline[ratio]['dense_overlap_at_256']
        for ratio, row in metrics.items()
    ]
    return (
        min(min(deltas_100), min(deltas_256)),
        statistics.fmean(deltas_100),
        statistics.fmean(deltas_256),
    )


def save_checkpoint(
    path: Path,
    model: ContextualTokenRouter,
    *,
    step: int,
    config: RouterConfig,
    validation: dict[str, dict[str, float]],
) -> None:
    torch.save(
        {
            'schema': SCHEMA,
            'step': step,
            'dimension': model.dimension,
            'config': asdict(config),
            'model': model.state_dict(),
            'validation': validation,
        },
        path,
    )


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, sort_keys=True) + '\n')


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1610B Contextual Token Source Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Surface | Cap | O@10 | O@100 | O@256 | Reads | Max DF |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name in ('lexical', 'initial', 'selected', 'final'):
        for ratio, row in summary[name].items():
            lines.append(
                f'| {name} | {ratio}x | '
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{row['posting_read_ratio']:.6f}x | "
                f"{row['max_df_ratio']:.6f} |"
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


def validate_args(args: argparse.Namespace) -> tuple[float, ...]:
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.keys <= 1:
        raise ValueError('keys must exceed one')
    if not 0 < args.query_topk <= args.keys:
        raise ValueError('invalid query top-k')
    if not 0 < args.document_topk <= args.keys:
        raise ValueError('invalid document top-k')
    if args.negative_start >= 256:
        raise ValueError('negative_start must be below 256')
    return parse_read_ratios(args.read_ratios)


def main() -> int:
    args = parse_args()
    read_ratios = validate_args(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True)
    device = resolve_device(args.device)
    tokenizer, encoder = load_encoder(args.model_path, device)
    train_tokens = prepare_token_pool(
        cache_path=args.token_cache_dir / 'train.npz',
        source=args.train_data,
        model_path=args.model_path,
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        limit=args.train_limit,
        documents_per_row=args.documents_per_row,
        query_max_tokens=args.query_max_tokens,
        document_max_tokens=args.document_max_tokens,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.encode_batch_size,
    )
    validation_tokens = prepare_token_pool(
        cache_path=args.token_cache_dir / 'validation.npz',
        source=args.validation_data,
        model_path=args.model_path,
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        limit=args.validation_limit,
        documents_per_row=args.documents_per_row,
        query_max_tokens=args.query_max_tokens,
        document_max_tokens=args.document_max_tokens,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
        batch_size=args.encode_batch_size,
    )
    train_dense = load_dense_pool(args.dense_cache_dir / 'train.npz')
    validation_dense = load_dense_pool(
        args.dense_cache_dir / 'validation.npz'
    )
    if len(train_tokens.query_states) != len(train_dense.queries):
        raise ValueError('train token and dense query counts differ')
    if len(train_tokens.document_states) != len(train_dense.documents):
        raise ValueError('train token and dense document counts differ')
    if len(validation_tokens.query_states) != len(validation_dense.queries):
        raise ValueError('validation token and dense query counts differ')
    if len(validation_tokens.document_states) != len(
        validation_dense.documents
    ):
        raise ValueError('validation token and dense document counts differ')
    if args.prepare_only:
        summary = {
            'schema': SCHEMA,
            'decision': 'token_cache_prepared',
            'train_queries': len(train_dense.queries),
            'train_documents': len(train_dense.documents),
            'validation_queries': len(validation_dense.queries),
            'validation_documents': len(validation_dense.documents),
        }
        (args.output_dir / 'summary.json').write_text(
            json.dumps(summary, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        (args.output_dir / 'summary.md').write_text(
            '# M1610B Token Cache\n\nPrepared and validated.\n',
            encoding='utf-8',
        )
        return 0
    config = RouterConfig(
        seed=args.seed,
        keys=args.keys,
        query_topk=args.query_topk,
        document_topk=args.document_topk,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        logit_scale=args.logit_scale,
        temperature=args.temperature,
        margin=args.margin,
        lambda_margin=args.lambda_margin,
        lambda_balance=args.lambda_balance,
        lambda_activation=args.lambda_activation,
        lambda_anchor=args.lambda_anchor,
        positive_window=args.positive_window,
        negative_start=args.negative_start,
        eval_every=args.eval_every,
        read_ratios=read_ratios,
    )
    model = ContextualTokenRouter(
        train_tokens.document_states.shape[-1],
        keys=args.keys,
        logit_scale=args.logit_scale,
    ).to(device)
    log('initializing contextual token codebook')
    model.initialize_codebook(
        torch.from_numpy(train_tokens.document_states).to(device),
        torch.from_numpy(train_tokens.document_mask).to(device),
        samples=args.kmeans_samples,
        steps=args.kmeans_steps,
        seed=args.seed,
    )
    lexical_queries = lexical_routes(
        validation_tokens.query_token_ids,
        validation_tokens.query_mask,
    )
    lexical_documents = lexical_routes(
        validation_tokens.document_token_ids,
        validation_tokens.document_mask,
    )
    lexical_key_count = int(
        max(
            validation_tokens.query_token_ids.max(),
            validation_tokens.document_token_ids.max(),
        )
        + 1
    )
    lexical = evaluate_routes(
        validation_dense,
        lexical_queries,
        lexical_documents,
        key_count=lexical_key_count,
        read_ratios=read_ratios,
        lexical_order=True,
    )
    initial, _initial_document_routes = evaluate_model(
        model,
        validation_dense,
        validation_tokens,
        config=config,
        device=device,
    )
    save_checkpoint(
        args.output_dir / 'checkpoint-initial.pt',
        model,
        step=0,
        config=config,
        validation=initial,
    )
    clearml_task = init_clearml(args)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    rng = np.random.default_rng(args.seed)
    metrics_path = args.output_dir / 'metrics.jsonl'
    best_step = 0
    best_score = checkpoint_score(initial, initial)
    start_time = time.monotonic()
    for step in range(1, args.max_steps + 1):
        query_indices = rng.integers(
            0,
            len(train_dense.queries),
            size=args.batch_size,
        )
        positive_positions = rng.integers(
            0,
            args.positive_window,
            size=args.batch_size,
        )
        negative_positions = rng.integers(
            args.negative_start,
            256,
            size=args.batch_size,
        )
        positive_indices = train_dense.dense_top256[
            query_indices,
            positive_positions,
        ]
        negative_indices = train_dense.dense_top256[
            query_indices,
            negative_positions,
        ]
        query_states = torch.from_numpy(
            train_tokens.query_states[query_indices]
        ).to(device)
        query_mask = torch.from_numpy(
            train_tokens.query_mask[query_indices]
        ).to(device)
        positive_states = torch.from_numpy(
            train_tokens.document_states[positive_indices]
        ).to(device)
        positive_mask = torch.from_numpy(
            train_tokens.document_mask[positive_indices]
        ).to(device)
        negative_states = torch.from_numpy(
            train_tokens.document_states[negative_indices]
        ).to(device)
        negative_mask = torch.from_numpy(
            train_tokens.document_mask[negative_indices]
        ).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss, diagnostics = training_loss(
            model,
            query_states,
            query_mask,
            positive_states,
            positive_mask,
            negative_states,
            negative_mask,
            config=config,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row: dict[str, Any] = {'step': step} | diagnostics
        if step % 10 == 0:
            log(
                f"step={step} loss={diagnostics['loss']:.6f} "
                f"contrastive={diagnostics['contrastive']:.6f} "
                f"balance={diagnostics['balance']:.6f}"
            )
        if step % args.eval_every == 0 or step == args.max_steps:
            validation, _document_routes = evaluate_model(
                model,
                validation_dense,
                validation_tokens,
                config=config,
                device=device,
            )
            row['validation'] = validation
            score = checkpoint_score(validation, initial)
            target = validation[f'{max(read_ratios):.3f}']
            log(
                f"validation step={step} "
                f"o100={target['dense_overlap_at_100']:.6f} "
                f"o256={target['dense_overlap_at_256']:.6f} "
                f"reads={target['posting_read_ratio']:.6f}"
            )
            if score > best_score:
                best_score = score
                best_step = step
                save_checkpoint(
                    args.output_dir / 'checkpoint-selected.pt',
                    model,
                    step=step,
                    config=config,
                    validation=validation,
                )
        write_jsonl(metrics_path, row)
        if clearml_task is not None:
            logger = clearml_task.get_logger()
            for name, value in diagnostics.items():
                logger.report_scalar('train', name, value, step)
    final, _final_document_routes = evaluate_model(
        model,
        validation_dense,
        validation_tokens,
        config=config,
        device=device,
    )
    if best_step:
        checkpoint = torch.load(
            args.output_dir / 'checkpoint-selected.pt',
            map_location='cpu',
            weights_only=False,
        )
        model.load_state_dict(checkpoint['model'])
        selected, selected_document_routes = evaluate_model(
            model,
            validation_dense,
            validation_tokens,
            config=config,
            device=device,
        )
    else:
        selected = initial
        model.load_state_dict(
            torch.load(
                args.output_dir / 'checkpoint-initial.pt',
                map_location='cpu',
                weights_only=False,
            )['model']
        )
        selected, selected_document_routes = evaluate_model(
            model,
            validation_dense,
            validation_tokens,
            config=config,
            device=device,
        )
    oracle = evaluate_oracle(
        validation_dense,
        selected_document_routes,
        key_count=args.keys,
        read_ratio=max(read_ratios),
    )
    per_ratio = {}
    for ratio in read_ratios:
        key = f'{ratio:.3f}'
        base = initial[key]
        result = selected[key]
        per_ratio[key] = {
            'delta_o10': (
                result['dense_overlap_at_10'] - base['dense_overlap_at_10']
            ),
            'delta_o100': (
                result['dense_overlap_at_100']
                - base['dense_overlap_at_100']
            ),
            'delta_o256': (
                result['dense_overlap_at_256']
                - base['dense_overlap_at_256']
            ),
            'read_delta': (
                result['posting_read_ratio'] - base['posting_read_ratio']
            ),
        }
    gate = {
        'oracle_dense_equivalence': (
            oracle['dense_overlap_at_100'] >= 0.95
            and oracle['dense_overlap_at_256'] >= 0.90
        ),
        'selected_trained_checkpoint': best_step > 0,
        'per_ratio': per_ratio,
        'max_df_pass': all(
            row['max_df_ratio'] <= 0.05 for row in selected.values()
        ),
    }
    gate['deterministic_material_gain'] = (
        gate['oracle_dense_equivalence']
        and gate['selected_trained_checkpoint']
        and gate['max_df_pass']
        and all(
            row['delta_o10'] >= -0.001
            and row['delta_o100'] >= 0.01
            and row['delta_o256'] >= 0.005
            and row['read_delta'] <= 0.005
            for row in per_ratio.values()
        )
    )
    if not gate['oracle_dense_equivalence']:
        decision = 'stop_contextual_token_source_capacity'
    elif gate['deterministic_material_gain']:
        decision = 'authorize_exact_seed_replication'
    else:
        decision = 'stop_contextual_token_observability'
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': asdict(config),
        'data': {
            'train_queries': len(train_dense.queries),
            'train_documents': len(train_dense.documents),
            'validation_queries': len(validation_dense.queries),
            'validation_documents': len(validation_dense.documents),
        },
        'lexical': lexical,
        'initial': initial,
        'selected': selected,
        'selected_step': best_step,
        'final': final,
        'oracle': oracle,
        'gate': gate,
        'elapsed_seconds': time.monotonic() - start_time,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    log(json.dumps({'decision': decision, 'gate': gate}, sort_keys=True))
    if clearml_task is not None:
        clearml_task.upload_artifact('summary', summary)
        clearml_task.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
