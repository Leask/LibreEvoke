#!/usr/bin/env python3
"""Train the gated M1820 PPLX joint token router and payload head."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from audit_m1800_token_routed_payload import (
    TokenRoutes,
    build_posting_index,
    candidate_upper_ranking,
    load_positive_indices,
    positive_metrics,
    ranking_metrics,
    rankings_from_scores,
    source_signature,
)
from audit_m1811_citadel_learned_routing import routed_query_product
from train_m1600_balanced_discrete_posting import (
    batched,
    build_candidate_matrix,
    dense_topk,
    load_text_pool,
)


SCHEMA = 'm1820_pplx_joint_token_router_v1'


@dataclass(frozen=True)
class PPLXPool:
    query_roots: np.ndarray
    document_roots: np.ndarray
    query_states: np.ndarray
    query_mask: np.ndarray
    document_states: np.ndarray
    document_mask: np.ndarray
    query_coverage: np.ndarray
    document_coverage: np.ndarray
    candidates: np.ndarray
    dense_top256: np.ndarray


@dataclass(frozen=True)
class TrainConfig:
    phase: str
    seed: int
    router_keys: int
    payload_dims: int
    query_topk: int
    document_topk: int
    steps: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    assignment_temperature: float
    teacher_temperature: float
    student_temperature: float
    rank_margin: float
    lambda_rank: float
    lambda_score: float
    lambda_balance: float
    lambda_global_load: float
    max_df_target: float
    milestones: tuple[int, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--phase',
        choices=('signal', 'capacity', 'load'),
        default='signal',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1820)
    parser.add_argument('--train-limit', type=int, default=512)
    parser.add_argument('--validation-limit', type=int, default=128)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--query-max-tokens', type=int, default=16)
    parser.add_argument('--document-max-tokens', type=int, default=64)
    parser.add_argument('--encode-batch-size', type=int, default=8)
    parser.add_argument('--candidate-chunk', type=int, default=4096)
    parser.add_argument('--candidates', type=int, default=16)
    parser.add_argument('--teacher-top', type=int, default=12)
    parser.add_argument('--router-keys', type=int, default=4096)
    parser.add_argument('--payload-dims', type=int, default=32)
    parser.add_argument('--query-topk', type=int, default=1)
    parser.add_argument('--document-topk', type=int, default=5)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument(
        '--assignment-temperature',
        type=float,
        default=0.10,
    )
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--student-temperature', type=float, default=0.10)
    parser.add_argument('--rank-margin', type=float, default=0.05)
    parser.add_argument('--lambda-rank', type=float, default=0.25)
    parser.add_argument('--lambda-score', type=float, default=0.25)
    parser.add_argument('--lambda-balance', type=float, default=0.0)
    parser.add_argument('--lambda-global-load', type=float, default=0.0)
    parser.add_argument('--max-df-target', type=float, default=0.05)
    parser.add_argument('--milestones', default='10,25,50,100,200,400')
    parser.add_argument('--route-batch-size', type=int, default=32)
    parser.add_argument('--signal-min-gain', type=float, default=0.05)
    parser.add_argument('--signal-upper-floor', type=float, default=0.80)
    parser.add_argument('--capacity-direct-floor', type=float, default=0.95)
    parser.add_argument('--capacity-upper-floor', type=float, default=0.99)
    parser.add_argument('--clearml-project', default='II42/M1820')
    parser.add_argument('--clearml-task', default='m1820-s0-signal')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1820] {message}', flush=True)


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def parse_milestones(raw: str, steps: int) -> tuple[int, ...]:
    values = tuple(
        int(value.strip()) for value in raw.split(',') if value.strip()
    )
    if not values or any(value <= 0 or value > steps for value in values):
        raise ValueError('milestones must be in [1, steps]')
    if steps not in values:
        values = (*values, steps)
    return tuple(sorted(set(values)))


def l2_normalize(values: np.ndarray) -> np.ndarray:
    matrix = values.astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, 1.0e-12)


def candidate_dense_depth(
    document_count: int,
    *,
    candidates: int,
    teacher_top: int,
) -> int:
    """Leave enough non-teacher documents to fill random candidates."""
    if document_count <= candidates:
        raise ValueError('document count must exceed the candidate count')
    depth = min(256, document_count - candidates)
    if depth < teacher_top:
        raise ValueError('not enough documents for teacher and random rows')
    return depth


def pplx_quantize(pooled: torch.Tensor) -> torch.Tensor:
    """Apply the official hard int8/tanh PPLX sentence quantizer."""
    return torch.clamp(torch.round(torch.tanh(pooled) * 127.0), -128, 127)


def cache_manifest(
    *,
    source: Path,
    model_path: Path,
    limit: int,
    documents_per_row: int,
    query_max_tokens: int,
    document_max_tokens: int,
    candidates: int,
    teacher_top: int,
    seed: int,
) -> dict[str, Any]:
    return {
        'schema': f'{SCHEMA}_cache_v2',
        'source': source_signature(source),
        'model_config': source_signature(model_path / 'config.json'),
        'model_weights': source_signature(model_path / 'model.safetensors'),
        'limit': limit,
        'documents_per_row': documents_per_row,
        'query_max_tokens': query_max_tokens,
        'document_max_tokens': document_max_tokens,
        'candidates': candidates,
        'teacher_top': teacher_top,
        'seed': seed,
        'query_prefix': '',
        'pooling': 'attention_mean_then_hard_int8_tanh',
    }


def load_pool(path: Path) -> PPLXPool:
    payload = np.load(path, allow_pickle=False)
    return PPLXPool(
        query_roots=payload['query_roots'],
        document_roots=payload['document_roots'],
        query_states=payload['query_states'],
        query_mask=payload['query_mask'].astype(np.bool_, copy=False),
        document_states=payload['document_states'],
        document_mask=payload['document_mask'].astype(np.bool_, copy=False),
        query_coverage=payload['query_coverage'],
        document_coverage=payload['document_coverage'],
        candidates=payload['candidates'].astype(np.int32, copy=False),
        dense_top256=payload['dense_top256'].astype(np.int32, copy=False),
    )


def load_cached_pool(
    path: Path,
    manifest: Mapping[str, Any],
) -> PPLXPool | None:
    manifest_path = path.with_suffix('.manifest.json')
    if not path.is_file() or not manifest_path.is_file():
        return None
    actual = json.loads(manifest_path.read_text(encoding='utf-8'))
    if actual != dict(manifest):
        return None
    log(f'validated cache {path}')
    return load_pool(path)


def load_pplx_encoder(
    model_path: Path,
    device: torch.device,
) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        fix_mistral_regex=True,
    )
    model = AutoModel.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.float32,
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


@torch.no_grad()
def encode_pplx_texts(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    max_tokens: int,
    batch_size: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hidden_size = int(model.config.hidden_size)
    roots = np.zeros((len(texts), hidden_size), dtype=np.float32)
    states = np.zeros(
        (len(texts), max_tokens, hidden_size),
        dtype=np.float16,
    )
    masks = np.zeros((len(texts), max_tokens), dtype=np.bool_)
    coverage = np.zeros(len(texts), dtype=np.float32)
    offset = 0
    for batch in batched(list(texts), batch_size):
        encoded = tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            return_tensors='pt',
        )
        model_inputs = {key: value.to(device) for key, value in encoded.items()}
        hidden = model(**model_inputs).last_hidden_state.float()
        attention = encoded['attention_mask'].bool().to(device)
        pooled = (hidden * attention.unsqueeze(-1)).sum(dim=1)
        pooled /= attention.sum(dim=1, keepdim=True).clamp_min(1)
        root = functional.normalize(pplx_quantize(pooled), dim=-1)
        roots[offset:offset + len(batch)] = root.cpu().numpy()
        for row in range(len(batch)):
            indices = attention[row].nonzero(as_tuple=False).squeeze(-1)
            valid_count = int(len(indices))
            contextual_limit = max(max_tokens - 1, 0)
            indices = indices[:contextual_limit]
            contextual_count = int(len(indices))
            states[offset + row, 0] = (
                root[row].cpu().numpy().astype(np.float16)
            )
            masks[offset + row, 0] = True
            if contextual_count:
                values = hidden[row, indices].cpu().numpy().astype(np.float16)
                states[offset + row, 1:1 + contextual_count] = values
                masks[offset + row, 1:1 + contextual_count] = True
            coverage[offset + row] = contextual_count / max(valid_count, 1)
        offset += len(batch)
        if offset % 256 == 0 or offset == len(texts):
            log(f'encoded {label} {offset}/{len(texts)}')
    return roots, states, masks, coverage


def prepare_pool(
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
    encode_batch_size: int,
    candidate_chunk: int,
    candidates: int,
    teacher_top: int,
    seed: int,
) -> PPLXPool:
    manifest = cache_manifest(
        source=source,
        model_path=model_path,
        limit=limit,
        documents_per_row=documents_per_row,
        query_max_tokens=query_max_tokens,
        document_max_tokens=document_max_tokens,
        candidates=candidates,
        teacher_top=teacher_top,
        seed=seed,
    )
    cached = load_cached_pool(cache_path, manifest)
    if cached is not None:
        return cached
    if tokenizer is None or encoder is None:
        raise ValueError('encoder is required to build a missing cache')
    queries, documents = load_text_pool(
        source,
        limit=limit,
        documents_per_row=documents_per_row,
    )
    query_roots, query_states, query_mask, query_coverage = (
        encode_pplx_texts(
            queries,
            tokenizer=tokenizer,
            model=encoder,
            device=device,
            max_tokens=query_max_tokens,
            batch_size=encode_batch_size,
            label=f'{cache_path.stem} queries',
        )
    )
    document_roots, document_states, document_mask, document_coverage = (
        encode_pplx_texts(
            documents,
            tokenizer=tokenizer,
            model=encoder,
            device=device,
            max_tokens=document_max_tokens,
            batch_size=encode_batch_size,
            label=f'{cache_path.stem} documents',
        )
    )
    dense_depth = candidate_dense_depth(
        len(document_roots),
        candidates=candidates,
        teacher_top=teacher_top,
    )
    dense_top = dense_topk(
        query_roots,
        document_roots,
        k=dense_depth,
        chunk_size=candidate_chunk,
    )
    candidate_matrix = build_candidate_matrix(
        dense_top,
        document_count=len(document_roots),
        candidates=candidates,
        teacher_top=teacher_top,
        seed=seed,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp.npz')
    np.savez(
        temporary,
        query_roots=query_roots,
        document_roots=document_roots,
        query_states=query_states,
        query_mask=query_mask,
        document_states=document_states,
        document_mask=document_mask,
        query_coverage=query_coverage,
        document_coverage=document_coverage,
        candidates=candidate_matrix,
        dense_top256=dense_top,
    )
    temporary.replace(cache_path)
    cache_path.with_suffix('.manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return load_pool(cache_path)


def pooling_parity(pool: PPLXPool) -> dict[str, float]:
    def parity(
        roots: np.ndarray,
        states: np.ndarray,
        mask: np.ndarray,
        coverage: np.ndarray,
    ) -> tuple[float, int]:
        del coverage
        eligible = np.flatnonzero(mask[:, 0])
        if not len(eligible):
            return 0.0, 0
        candidate = functional.normalize(
            torch.from_numpy(states[eligible, 0]).float(),
            dim=-1,
        )
        teacher = torch.from_numpy(roots[eligible]).float()
        cosine = functional.cosine_similarity(candidate, teacher, dim=-1)
        return float(cosine.mean()), int(len(eligible))

    query_cosine, query_rows = parity(
        pool.query_roots,
        pool.query_states,
        pool.query_mask,
        pool.query_coverage,
    )
    document_cosine, document_rows = parity(
        pool.document_roots,
        pool.document_states,
        pool.document_mask,
        pool.document_coverage,
    )
    return {
        'query_cosine': query_cosine,
        'query_rows': query_rows,
        'query_coverage_mean': float(pool.query_coverage.mean()),
        'document_cosine': document_cosine,
        'document_rows': document_rows,
        'document_coverage_mean': float(pool.document_coverage.mean()),
    }


class JointTokenRouter(nn.Module):
    """Frozen-token learned route codebook plus signed payload projection."""

    def __init__(
        self,
        codebook: torch.Tensor,
        *,
        payload_dims: int,
        seed: int,
    ) -> None:
        super().__init__()
        normalized = functional.normalize(codebook.float(), dim=-1)
        self.codebook = nn.Parameter(normalized)
        hidden_size = normalized.shape[1]
        self.payload = nn.Linear(hidden_size, payload_dims, bias=False)
        generator = torch.Generator(device='cpu').manual_seed(seed)
        random_matrix = torch.randn(
            hidden_size,
            payload_dims,
            generator=generator,
        )
        orthogonal, _ = torch.linalg.qr(random_matrix, mode='reduced')
        with torch.no_grad():
            self.payload.weight.copy_(orthogonal.T)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.score_scale = nn.Parameter(torch.tensor(math.log(5.0)))
        self.score_bias = nn.Parameter(torch.tensor(0.0))

    @property
    def router_keys(self) -> int:
        return int(self.codebook.shape[0])

    def route_logits(self, states: torch.Tensor) -> torch.Tensor:
        values = functional.normalize(states.float(), dim=-1)
        codebook = functional.normalize(self.codebook, dim=-1)
        scale = self.logit_scale.clamp(math.log(1.0), math.log(64.0)).exp()
        return scale * (values @ codebook.T)

    def payloads(self, states: torch.Tensor) -> torch.Tensor:
        return functional.normalize(self.payload(states.float()), dim=-1)


def straight_through_topk(
    logits: torch.Tensor,
    *,
    topk: int,
    temperature: float,
) -> torch.Tensor:
    if topk <= 0 or topk > logits.shape[-1]:
        raise ValueError('topk must fit the route dimension')
    soft = functional.softmax(logits / temperature, dim=-1)
    indices = logits.topk(topk, dim=-1).indices
    selected = soft.gather(-1, indices)
    selected /= selected.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    hard = torch.zeros_like(soft).scatter(-1, indices, selected)
    return hard.detach() + soft - soft.detach()


def score_candidate_batch(
    model: JointTokenRouter,
    query_states: torch.Tensor,
    query_mask: torch.Tensor,
    document_states: torch.Tensor,
    document_mask: torch.Tensor,
    *,
    query_topk: int,
    document_topk: int,
    temperature: float,
    global_penalty: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    batch, candidates, document_tokens, hidden = document_states.shape
    query_payload = model.payloads(query_states)
    document_flat = document_states.reshape(
        batch * candidates,
        document_tokens,
        hidden,
    )
    document_payload = model.payloads(document_flat).reshape(
        batch,
        candidates,
        document_tokens,
        -1,
    )
    query_logits = model.route_logits(query_states)
    document_logits = model.route_logits(document_flat).reshape(
        batch,
        candidates,
        document_tokens,
        -1,
    )
    query_routes = straight_through_topk(
        query_logits,
        topk=query_topk,
        temperature=temperature,
    )
    document_routes = straight_through_topk(
        document_logits,
        topk=document_topk,
        temperature=temperature,
    )
    query_routes = query_routes * query_mask[..., None]
    document_routes = document_routes * document_mask[..., None]
    affinity = torch.einsum(
        'bqk,bdtk->bdqt',
        query_routes,
        document_routes,
    )
    similarity = torch.einsum(
        'bqp,bdtp->bdqt',
        query_payload,
        document_payload,
    )
    valid = query_mask[:, None, :, None] & document_mask[:, :, None, :]
    shared = affinity.detach() > 0.0
    interaction = functional.relu(similarity) * affinity
    interaction = interaction.masked_fill(~valid | ~shared, -1.0e4)
    token_best = interaction.max(dim=-1).values
    token_best = torch.where(token_best < -1.0e3, 0.0, token_best)
    token_best *= query_mask[:, None, :]
    denominator = query_mask.sum(dim=-1).clamp_min(1)[:, None]
    raw_scores = token_best.sum(dim=-1) / denominator
    scale = model.score_scale.clamp(-4.0, 4.0).exp()
    scores = scale * raw_scores + model.score_bias

    valid_documents = document_mask.float().sum().clamp_min(1.0)
    utilization = document_routes.sum(dim=(0, 1, 2)) / valid_documents
    balance = model.router_keys * utilization.square().sum() - 1.0
    if global_penalty is None:
        load = scores.new_zeros(())
    else:
        load = (document_routes * global_penalty).sum(dim=-1)
        load = (load * document_mask).sum() / valid_documents
    return scores, {
        'balance': balance,
        'global_load': load,
        'raw_score_mean': raw_scores.mean(),
    }


def standardized(values: torch.Tensor) -> torch.Tensor:
    centered = values - values.mean(dim=-1, keepdim=True)
    scale = centered.square().mean(dim=-1, keepdim=True).sqrt()
    return centered / scale.clamp_min(1.0e-6)


def distillation_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    diagnostics: Mapping[str, torch.Tensor],
    *,
    config: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    teacher_probability = functional.softmax(
        teacher / config.teacher_temperature,
        dim=-1,
    )
    listwise = functional.kl_div(
        functional.log_softmax(
            student / config.student_temperature,
            dim=-1,
        ),
        teacher_probability,
        reduction='batchmean',
    )
    score = functional.mse_loss(standardized(student), standardized(teacher))
    positive_index = teacher.argmax(dim=-1)
    positive = student.gather(1, positive_index[:, None]).squeeze(1)
    negative = student.masked_fill(
        functional.one_hot(
            positive_index,
            num_classes=student.shape[1],
        ).bool(),
        -torch.inf,
    ).max(dim=-1).values
    rank = functional.softplus(
        config.rank_margin - positive + negative
    ).mean()
    total = (
        listwise
        + config.lambda_rank * rank
        + config.lambda_score * score
        + config.lambda_balance * diagnostics['balance']
        + config.lambda_global_load * diagnostics['global_load']
    )
    return total, {
        'loss': float(total.detach()),
        'listwise': float(listwise.detach()),
        'rank': float(rank.detach()),
        'score': float(score.detach()),
        'balance': float(diagnostics['balance'].detach()),
        'global_load': float(diagnostics['global_load'].detach()),
        'student_mean': float(student.mean().detach()),
        'teacher_mean': float(teacher.mean().detach()),
    }


def sample_codebook(
    pool: PPLXPool,
    *,
    keys: int,
    seed: int,
) -> torch.Tensor:
    coordinates = np.argwhere(pool.document_mask)
    if not len(coordinates):
        raise ValueError('cannot initialize codebook without document tokens')
    rng = np.random.default_rng(seed)
    root_count = min(keys // 4, len(pool.document_roots))
    token_count = keys - root_count
    selected = rng.choice(
        len(coordinates),
        size=token_count,
        replace=len(coordinates) < token_count,
    )
    rows = coordinates[selected, 0]
    tokens = coordinates[selected, 1]
    values = [pool.document_roots[:root_count].astype(np.float32)]
    values.append(pool.document_states[rows, tokens].astype(np.float32))
    matrix = np.concatenate(values, axis=0)
    return functional.normalize(torch.from_numpy(matrix), dim=-1)


@torch.no_grad()
def hard_route_pool(
    model: JointTokenRouter,
    states: np.ndarray,
    mask: np.ndarray,
    *,
    topk: int,
    temperature: float,
    device: torch.device,
    batch_size: int,
) -> tuple[TokenRoutes, np.ndarray]:
    keys = np.full((*mask.shape, topk), -1, dtype=np.int32)
    weights = np.zeros((*mask.shape, topk), dtype=np.float32)
    payloads = np.zeros(
        (*mask.shape, model.payload.out_features),
        dtype=np.float32,
    )
    model.eval()
    for start in range(0, len(states), batch_size):
        stop = min(start + batch_size, len(states))
        values = torch.from_numpy(states[start:stop]).to(device).float()
        valid = torch.from_numpy(mask[start:stop]).to(device)
        logits = model.route_logits(values)
        selected_logits, selected_keys = logits.topk(topk, dim=-1)
        selected_weights = functional.softmax(
            selected_logits / temperature,
            dim=-1,
        )
        selected_keys = selected_keys.masked_fill(~valid[..., None], -1)
        selected_weights = selected_weights.masked_fill(
            ~valid[..., None],
            0.0,
        )
        projected = model.payloads(values)
        projected = projected.masked_fill(~valid[..., None], 0.0)
        projected = projected.to(torch.float16).float()
        keys[start:stop] = selected_keys.cpu().numpy().astype(np.int32)
        weights[start:stop] = selected_weights.cpu().numpy()
        payloads[start:stop] = projected.cpu().numpy()
    return TokenRoutes(keys=keys, weights=weights, mask=mask), payloads


def route_df_vector(routes: TokenRoutes, keys: int) -> np.ndarray:
    counts = np.zeros(keys, dtype=np.int64)
    for document in range(len(routes.mask)):
        local = routes.keys[document][routes.mask[document]]
        local = local[local >= 0]
        if len(local):
            np.add.at(counts, np.unique(local), 1)
    return counts.astype(np.float32) / max(len(routes.mask), 1)


def make_global_penalty(
    model: JointTokenRouter,
    pool: PPLXPool,
    *,
    config: TrainConfig,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    routes, _payloads = hard_route_pool(
        model,
        pool.document_states,
        pool.document_mask,
        topk=config.document_topk,
        temperature=config.assignment_temperature,
        device=device,
        batch_size=batch_size,
    )
    ratios = route_df_vector(routes, model.router_keys)
    penalty = np.maximum(ratios - config.max_df_target, 0.0)
    diagnostics = {
        'max_df_ratio': float(ratios.max(initial=0.0)),
        'p99_df_ratio': float(np.quantile(ratios, 0.99)),
        'active_keys': int(np.count_nonzero(ratios)),
        'penalized_keys': int(np.count_nonzero(penalty)),
    }
    return torch.from_numpy(penalty).to(device), diagnostics


def safe_pearson(left: np.ndarray, right: np.ndarray) -> float:
    left_values = left.reshape(-1).astype(np.float64)
    right_values = right.reshape(-1).astype(np.float64)
    if left_values.std() <= 1.0e-12 or right_values.std() <= 1.0e-12:
        return 0.0
    return float(np.corrcoef(left_values, right_values)[0, 1])


@torch.no_grad()
def evaluate_model(
    model: JointTokenRouter,
    pool: PPLXPool,
    positives: Sequence[int],
    *,
    config: TrainConfig,
    device: torch.device,
    route_batch_size: int,
) -> dict[str, Any]:
    query_routes, query_payloads = hard_route_pool(
        model,
        pool.query_states,
        pool.query_mask,
        topk=config.query_topk,
        temperature=config.assignment_temperature,
        device=device,
        batch_size=route_batch_size,
    )
    document_routes, document_payloads = hard_route_pool(
        model,
        pool.document_states,
        pool.document_mask,
        topk=config.document_topk,
        temperature=config.assignment_temperature,
        device=device,
        batch_size=route_batch_size,
    )
    index = build_posting_index(
        document_payloads,
        document_routes,
        route_topk=config.document_topk,
    )
    dense_scores = pool.query_roots @ pool.document_roots.T
    dense_rankings = rankings_from_scores(dense_scores)
    rankings = []
    candidate_upper = []
    score_rows = []
    reads = []
    candidate_counts = []
    full_budget = len(index.token_states) + 1
    for query_index in range(len(pool.query_roots)):
        ranking, candidates, read_count, _opened, scores = (
            routed_query_product(
                query_payloads,
                pool.query_mask,
                query_routes,
                query_index,
                index,
                query_route_topk=config.query_topk,
                read_budget=full_budget,
            )
        )
        rankings.append(ranking)
        candidate_upper.append(
            candidate_upper_ranking(dense_scores, query_index, candidates)
        )
        score_rows.append(scores)
        reads.append(read_count)
        candidate_counts.append(len(candidates))
    direct = ranking_metrics(rankings, pool.dense_top256)
    upper = ranking_metrics(candidate_upper, pool.dense_top256)
    dense_positive = positive_metrics(dense_rankings, positives)
    direct_positive = positive_metrics(rankings, positives)
    score_matrix = np.stack(score_rows)
    byte_per_posting = config.payload_dims * 2 + 8
    df_ratios = route_df_vector(document_routes, model.router_keys)
    return {
        'direct_vs_dense': direct,
        'dense_candidate_upper': upper,
        'dense_positive': dense_positive,
        'direct_positive': direct_positive,
        'score_pearson': safe_pearson(score_matrix, dense_scores),
        'cost': {
            'index_entries': len(index.token_states),
            'index_bytes_per_document': (
                len(index.token_states)
                * byte_per_posting
                / len(pool.document_roots)
            ),
            'decoded_entries_mean': statistics.fmean(reads),
            'decoded_payload_bytes_mean': (
                statistics.fmean(reads) * byte_per_posting
            ),
            'candidates_mean': statistics.fmean(candidate_counts),
            'max_unique_document_df_ratio': float(
                df_ratios.max(initial=0.0)
            ),
            'p99_unique_document_df_ratio': float(
                np.quantile(df_ratios, 0.99)
            ),
            'active_keys': int(np.count_nonzero(df_ratios)),
        },
    }


def save_checkpoint(
    path: Path,
    model: JointTokenRouter,
    *,
    step: int,
    config: TrainConfig,
    evaluation: Mapping[str, Any],
) -> None:
    torch.save(
        {
            'schema': SCHEMA,
            'step': step,
            'config': asdict(config),
            'model': model.state_dict(),
            'evaluation': dict(evaluation),
        },
        path,
    )


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        task.connect(vars(args))
        return task
    except Exception as exc:  # pragma: no cover - optional service.
        log(f'ClearML unavailable: {exc}')
        return None


def report_clearml(
    task: Any | None,
    *,
    step: int,
    evaluation: Mapping[str, Any],
) -> None:
    if task is None:
        return
    logger = task.get_logger()
    direct = evaluation['direct_vs_dense']
    upper = evaluation['dense_candidate_upper']
    cost = evaluation['cost']
    values = {
        'direct_o100': direct['overlap_at_100'],
        'upper_o100': upper['overlap_at_100'],
        'positive_mrr': evaluation['direct_positive'][
            'positive_mrr_at_100'
        ],
        'score_pearson': evaluation['score_pearson'],
        'max_df_ratio': cost['max_unique_document_df_ratio'],
        'query_bytes': cost['decoded_payload_bytes_mean'],
    }
    for name, value in values.items():
        logger.report_scalar('validation', name, value, iteration=step)


def selection_key(row: Mapping[str, Any]) -> tuple[float, float, float]:
    evaluation = row['evaluation']
    return (
        float(evaluation['direct_vs_dense']['overlap_at_100']),
        float(evaluation['dense_candidate_upper']['overlap_at_100']),
        -float(evaluation['cost']['decoded_payload_bytes_mean']),
    )


def decide(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    args: argparse.Namespace,
) -> tuple[str, int, dict[str, bool]]:
    initial = evaluations[0]
    selected = max(evaluations, key=selection_key)
    selected_step = int(selected['step'])
    initial_direct = initial['evaluation']['direct_vs_dense'][
        'overlap_at_100'
    ]
    direct = selected['evaluation']['direct_vs_dense']['overlap_at_100']
    upper = selected['evaluation']['dense_candidate_upper']['overlap_at_100']
    signal_gate = {
        'non_initial': selected_step > 0,
        'direct_gain': direct >= initial_direct + args.signal_min_gain,
        'candidate_upper': upper >= args.signal_upper_floor,
    }
    capacity_gate = {
        'direct': direct >= args.capacity_direct_floor,
        'candidate_upper': upper >= args.capacity_upper_floor,
    }
    if args.phase == 'signal':
        gate = signal_gate
        decision = (
            'authorize_m1820_capacity_expansion'
            if all(gate.values())
            else 'stop_m1820_joint_router_signal'
        )
    elif args.phase == 'capacity':
        gate = capacity_gate
        decision = (
            'authorize_m1820_global_load_training'
            if all(gate.values())
            else 'stop_m1820_joint_router_capacity'
        )
    else:
        gate = {
            **capacity_gate,
            'global_load_enabled': args.lambda_global_load > 0.0,
        }
        decision = (
            'authorize_m1820_native_closure'
            if all(gate.values())
            else 'stop_m1820_joint_router_load'
        )
    return decision, selected_step, gate


def render(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1820 PPLX Joint Token Router Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        f"Selected step: `{summary['selected_step']}`.",
        '',
        '| Step | Loss | Direct O@100 | Upper O@100 | Positive MRR | '
        'Score r | Max DF | KiB/query |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in summary['evaluations']:
        evaluation = row['evaluation']
        training = row.get('training') or {}
        cost = evaluation['cost']
        lines.append(
            f"| {row['step']} | {training.get('loss', 0.0):.6f} | "
            f"{evaluation['direct_vs_dense']['overlap_at_100']:.6f} | "
            f"{evaluation['dense_candidate_upper']['overlap_at_100']:.6f} | "
            f"{evaluation['direct_positive']['positive_mrr_at_100']:.6f} | "
            f"{evaluation['score_pearson']:.6f} | "
            f"{cost['max_unique_document_df_ratio']:.6f} | "
            f"{cost['decoded_payload_bytes_mean'] / 1024.0:.2f} |"
        )
    lines.extend(
        [
            '',
            'The PPLX backbone was frozen. No BM25, qrels, dataset identity, '
            'or external ANN index was used.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    if args.output_dir.exists():
        raise FileExistsError(f'output already exists: {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    device = resolve_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    milestones = parse_milestones(args.milestones, args.steps)
    config = TrainConfig(
        phase=args.phase,
        seed=args.seed,
        router_keys=args.router_keys,
        payload_dims=args.payload_dims,
        query_topk=args.query_topk,
        document_topk=args.document_topk,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        assignment_temperature=args.assignment_temperature,
        teacher_temperature=args.teacher_temperature,
        student_temperature=args.student_temperature,
        rank_margin=args.rank_margin,
        lambda_rank=args.lambda_rank,
        lambda_score=args.lambda_score,
        lambda_balance=args.lambda_balance,
        lambda_global_load=args.lambda_global_load,
        max_df_target=args.max_df_target,
        milestones=milestones,
    )
    train_cache = args.cache_dir / f'train-{args.train_limit}.npz'
    validation_cache = (
        args.cache_dir / f'validation-{args.validation_limit}.npz'
    )
    train_manifest = cache_manifest(
        source=args.train_data,
        model_path=args.model_path,
        limit=args.train_limit,
        documents_per_row=args.documents_per_row,
        query_max_tokens=args.query_max_tokens,
        document_max_tokens=args.document_max_tokens,
        candidates=args.candidates,
        teacher_top=args.teacher_top,
        seed=args.seed,
    )
    validation_manifest = cache_manifest(
        source=args.validation_data,
        model_path=args.model_path,
        limit=args.validation_limit,
        documents_per_row=args.documents_per_row,
        query_max_tokens=args.query_max_tokens,
        document_max_tokens=args.document_max_tokens,
        candidates=args.candidates,
        teacher_top=args.teacher_top,
        seed=args.seed + 1,
    )
    train_pool = load_cached_pool(train_cache, train_manifest)
    validation_pool = load_cached_pool(
        validation_cache,
        validation_manifest,
    )
    tokenizer = None
    encoder = None
    if train_pool is None or validation_pool is None:
        tokenizer, encoder = load_pplx_encoder(args.model_path, device)
    if train_pool is None:
        train_pool = prepare_pool(
            cache_path=train_cache,
            source=args.train_data,
            model_path=args.model_path,
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
            limit=args.train_limit,
            documents_per_row=args.documents_per_row,
            query_max_tokens=args.query_max_tokens,
            document_max_tokens=args.document_max_tokens,
            encode_batch_size=args.encode_batch_size,
            candidate_chunk=args.candidate_chunk,
            candidates=args.candidates,
            teacher_top=args.teacher_top,
            seed=args.seed,
        )
    if validation_pool is None:
        validation_pool = prepare_pool(
            cache_path=validation_cache,
            source=args.validation_data,
            model_path=args.model_path,
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
            limit=args.validation_limit,
            documents_per_row=args.documents_per_row,
            query_max_tokens=args.query_max_tokens,
            document_max_tokens=args.document_max_tokens,
            encode_batch_size=args.encode_batch_size,
            candidate_chunk=args.candidate_chunk,
            candidates=args.candidates,
            teacher_top=args.teacher_top,
            seed=args.seed + 1,
        )
    del encoder
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    parity = {
        'train': pooling_parity(train_pool),
        'validation': pooling_parity(validation_pool),
    }
    if min(
        parity['train']['query_cosine'],
        parity['validation']['query_cosine'],
    ) < 0.999:
        raise ValueError(f'PPLX token/root parity failed: {parity}')
    train_positives = load_positive_indices(
        args.train_data,
        limit=len(train_pool.query_roots),
        documents_per_row=args.documents_per_row,
        expected_documents=len(train_pool.document_roots),
    )
    validation_positives = load_positive_indices(
        args.validation_data,
        limit=len(validation_pool.query_roots),
        documents_per_row=args.documents_per_row,
        expected_documents=len(validation_pool.document_roots),
    )
    del train_positives
    codebook = sample_codebook(
        train_pool,
        keys=args.router_keys,
        seed=args.seed,
    )
    model = JointTokenRouter(
        codebook,
        payload_dims=args.payload_dims,
        seed=args.seed,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    task = init_clearml(args)
    clearml_task_id = getattr(task, 'id', None)
    global_penalty = None
    global_load = None
    if args.lambda_global_load > 0.0:
        global_penalty, global_load = make_global_penalty(
            model,
            train_pool,
            config=config,
            device=device,
            batch_size=args.route_batch_size,
        )

    evaluations: list[dict[str, Any]] = []
    initial_evaluation = evaluate_model(
        model,
        validation_pool,
        validation_positives,
        config=config,
        device=device,
        route_batch_size=args.route_batch_size,
    )
    initial_row = {
        'step': 0,
        'training': {},
        'evaluation': initial_evaluation,
        'global_load': global_load,
    }
    evaluations.append(initial_row)
    report_clearml(task, step=0, evaluation=initial_evaluation)
    save_checkpoint(
        args.output_dir / 'checkpoint-step0000.pt',
        model,
        step=0,
        config=config,
        evaluation=initial_evaluation,
    )
    log(
        'step=0 direct_o100='
        f"{initial_evaluation['direct_vs_dense']['overlap_at_100']:.6f}"
    )

    rng = np.random.default_rng(args.seed)
    last_training: dict[str, float] = {}
    for step in range(1, args.steps + 1):
        indices = rng.integers(
            0,
            len(train_pool.query_roots),
            size=args.batch_size,
        )
        candidates = train_pool.candidates[indices]
        query_states = torch.from_numpy(
            train_pool.query_states[indices]
        ).to(device).float()
        query_mask = torch.from_numpy(
            train_pool.query_mask[indices]
        ).to(device)
        document_states = torch.from_numpy(
            train_pool.document_states[candidates]
        ).to(device).float()
        document_mask = torch.from_numpy(
            train_pool.document_mask[candidates]
        ).to(device)
        query_roots = torch.from_numpy(
            train_pool.query_roots[indices]
        ).to(device).float()
        document_roots = torch.from_numpy(
            train_pool.document_roots[candidates]
        ).to(device).float()
        teacher_scores = torch.einsum(
            'bd,bcd->bc',
            query_roots,
            document_roots,
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        student_scores, diagnostics = score_candidate_batch(
            model,
            query_states,
            query_mask,
            document_states,
            document_mask,
            query_topk=config.query_topk,
            document_topk=config.document_topk,
            temperature=config.assignment_temperature,
            global_penalty=global_penalty,
        )
        loss, last_training = distillation_loss(
            student_scores,
            teacher_scores,
            diagnostics,
            config=config,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step not in milestones:
            continue
        if args.lambda_global_load > 0.0:
            global_penalty, global_load = make_global_penalty(
                model,
                train_pool,
                config=config,
                device=device,
                batch_size=args.route_batch_size,
            )
        evaluation = evaluate_model(
            model,
            validation_pool,
            validation_positives,
            config=config,
            device=device,
            route_batch_size=args.route_batch_size,
        )
        row = {
            'step': step,
            'training': dict(last_training),
            'evaluation': evaluation,
            'global_load': global_load,
        }
        evaluations.append(row)
        report_clearml(task, step=step, evaluation=evaluation)
        save_checkpoint(
            args.output_dir / f'checkpoint-step{step:04d}.pt',
            model,
            step=step,
            config=config,
            evaluation=evaluation,
        )
        log(
            f"step={step} loss={last_training['loss']:.6f} "
            'direct_o100='
            f"{evaluation['direct_vs_dense']['overlap_at_100']:.6f} "
            'upper_o100='
            f"{evaluation['dense_candidate_upper']['overlap_at_100']:.6f}"
        )

    decision, selected_step, gate = decide(evaluations, args=args)
    selected_path = args.output_dir / f'checkpoint-step{selected_step:04d}.pt'
    selected = torch.load(
        selected_path,
        map_location='cpu',
        weights_only=False,
    )
    torch.save(selected, args.output_dir / 'checkpoint-selected.pt')
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'selected_step': selected_step,
        'gate': gate,
        'config': asdict(config),
        'counts': {
            'train_queries': len(train_pool.query_roots),
            'train_documents': len(train_pool.document_roots),
            'validation_queries': len(validation_pool.query_roots),
            'validation_documents': len(validation_pool.document_roots),
        },
        'pooling_parity': parity,
        'inputs': {
            'model': source_signature(args.model_path / 'model.safetensors'),
            'train_data': source_signature(args.train_data),
            'validation_data': source_signature(args.validation_data),
        },
        'clearml_task_id': clearml_task_id,
        'evaluations': evaluations,
        'elapsed_seconds': time.monotonic() - started,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    log(f'decision={decision} selected_step={selected_step}')
    if task is not None:
        task.upload_artifact('summary', summary)
        task.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
