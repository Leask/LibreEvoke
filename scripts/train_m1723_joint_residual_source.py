#!/usr/bin/env python3
"""Jointly train balanced source keys and asymmetric residual query probes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
import time
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as functional

from research_sae_m1540_latent_terms_reproduction import init_clearml
from train_m1600_balanced_discrete_posting import (
    DensePool,
    assignment_temperature,
    balance_and_df_loss,
    build_group_postings,
    codebook_decorrelation_loss,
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


SCHEMA = 'm1723_joint_residual_source_v1'
TeacherKind = Literal['dense', 'residual']


@dataclass(frozen=True)
class CandidateSurface:
    indices: np.ndarray
    dense_probability: np.ndarray
    dense_positive: np.ndarray
    residual_probability: np.ndarray
    residual_positive: np.ndarray


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    max_steps: int
    batch_size: int
    candidates: int
    teacher_documents: int
    query_probes: int
    balance_batch: int
    learning_rate: float
    weight_decay: float
    student_temperature: float
    assignment_temperature_start: float
    assignment_temperature_end: float
    lambda_pair: float
    lambda_balance: float
    lambda_df: float
    lambda_decorrelation: float
    lambda_geometry_anchor: float
    lambda_codebook_anchor: float
    lambda_query_cost: float
    query_read_target: float
    corpus_df_cost: bool
    df_refresh_steps: int
    df_batch_size: int
    eval_train_cost: bool
    max_df_target: float
    eval_every: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-cache', type=Path, required=True)
    parser.add_argument('--validation-cache', type=Path, required=True)
    parser.add_argument('--train-text-data', type=Path, required=True)
    parser.add_argument('--validation-text-data', type=Path, required=True)
    parser.add_argument('--codebook-checkpoint', type=Path, required=True)
    parser.add_argument('--bm25-cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1723)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--bm25-top', type=int, default=256)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--max-steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--candidates', type=int, default=128)
    parser.add_argument('--teacher-documents', type=int, default=96)
    parser.add_argument('--query-probes', type=int, default=8)
    parser.add_argument('--balance-batch', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=1.0e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--student-temperature', type=float, default=0.10)
    parser.add_argument(
        '--assignment-temperature-start',
        type=float,
        default=1.0,
    )
    parser.add_argument(
        '--assignment-temperature-end',
        type=float,
        default=0.25,
    )
    parser.add_argument('--lambda-pair', type=float, default=0.5)
    parser.add_argument('--lambda-balance', type=float, default=1.0)
    parser.add_argument('--lambda-df', type=float, default=5.0)
    parser.add_argument('--lambda-decorrelation', type=float, default=0.01)
    parser.add_argument('--lambda-geometry-anchor', type=float, default=0.01)
    parser.add_argument('--lambda-codebook-anchor', type=float, default=0.01)
    parser.add_argument('--lambda-query-cost', type=float, default=0.0)
    parser.add_argument('--query-read-target', type=float, default=0.18)
    parser.add_argument('--corpus-df-cost', action='store_true')
    parser.add_argument('--df-refresh-steps', type=int, default=50)
    parser.add_argument('--df-batch-size', type=int, default=2048)
    parser.add_argument('--eval-train-cost', action='store_true')
    parser.add_argument('--max-df-target', type=float, default=0.02)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--clearml-project', default='II42/M1723')
    parser.add_argument(
        '--clearml-task',
        default='m1723a-joint-residual-source-canary',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1723] {message}', flush=True)


def rank_probability(
    selected: Sequence[int],
    candidate: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    positions = {int(value): rank for rank, value in enumerate(selected)}
    weights = np.zeros((len(candidate),), dtype=np.float32)
    positive = np.zeros((len(candidate),), dtype=np.bool_)
    for offset, document_index in enumerate(candidate):
        rank = positions.get(int(document_index))
        if rank is None:
            continue
        weights[offset] = 1.0 / np.log2(rank + 2.0)
        positive[offset] = True
    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError('candidate row has no teacher document')
    return weights / total, positive


def build_candidate_surface(
    pool: DensePool,
    bm25: BM25Surface,
    *,
    candidates: int,
    teacher_documents: int,
    seed: int,
) -> CandidateSurface:
    if candidates <= teacher_documents:
        raise ValueError('candidates must exceed teacher document count')
    rng = np.random.default_rng(seed)
    candidate_matrix = np.empty(
        (len(pool.queries), candidates),
        dtype=np.int32,
    )
    dense_probability = np.zeros(candidate_matrix.shape, dtype=np.float32)
    residual_probability = np.zeros_like(dense_probability)
    dense_positive = np.zeros(candidate_matrix.shape, dtype=np.bool_)
    residual_positive = np.zeros_like(dense_positive)
    all_documents = np.arange(len(pool.documents), dtype=np.int32)

    for query_index, dense_top in enumerate(pool.dense_top256):
        dense_list = [int(value) for value in dense_top.tolist()]
        bm25_list = [
            int(value)
            for value in valid_bm25_indices(bm25, query_index).tolist()
        ]
        bm25_set = set(bm25_list)
        dense_target = dense_list[:teacher_documents]
        residual_target = [
            value for value in dense_list if value not in bm25_set
        ][:teacher_documents]
        selected: list[int] = []
        selected_set: set[int] = set()

        def extend(values: Sequence[int]) -> None:
            for value in values:
                if len(selected) == candidates:
                    return
                if value in selected_set:
                    continue
                selected.append(value)
                selected_set.add(value)

        extend(dense_target)
        extend(residual_target)
        extend(bm25_list[:32])
        forbidden = set(dense_list) | bm25_set
        while len(selected) < candidates:
            draw = rng.choice(
                all_documents,
                size=min(len(all_documents), 3 * (candidates - len(selected))),
                replace=False,
            )
            for value in draw.tolist():
                value = int(value)
                if value in forbidden or value in selected_set:
                    continue
                selected.append(value)
                selected_set.add(value)
                if len(selected) == candidates:
                    break
        candidate_matrix[query_index] = np.asarray(
            selected,
            dtype=np.int32,
        )
        dense_row, dense_mask = rank_probability(dense_target, selected)
        residual_row, residual_mask = rank_probability(
            residual_target,
            selected,
        )
        dense_probability[query_index] = dense_row
        residual_probability[query_index] = residual_row
        dense_positive[query_index] = dense_mask
        residual_positive[query_index] = residual_mask

    return CandidateSurface(
        indices=candidate_matrix,
        dense_probability=dense_probability,
        dense_positive=dense_positive,
        residual_probability=residual_probability,
        residual_positive=residual_positive,
    )


def top_probe_assignments(
    model: Any,
    vectors: torch.Tensor,
    *,
    temperature: float,
    probes: int,
) -> torch.Tensor:
    soft = model.soft_assignments(vectors, temperature)
    if probes <= 0 or probes > soft.shape[-1]:
        raise ValueError('invalid query probe count')
    indices = torch.topk(soft, probes, dim=-1).indices
    hard = torch.zeros_like(soft).scatter_(-1, indices, 1.0 / probes)
    return hard + soft - soft.detach()


def expected_query_read_ratio(
    query_assignment: torch.Tensor,
    document_assignment: torch.Tensor,
    *,
    probes: int,
) -> torch.Tensor:
    document_df = document_assignment.mean(dim=0)
    per_query = probes * (
        query_assignment * document_df.unsqueeze(0)
    ).sum(dim=(-1, -2))
    return per_query.mean()


def expected_query_read_from_df(
    query_assignment: torch.Tensor,
    document_df: torch.Tensor,
    *,
    probes: int,
) -> torch.Tensor:
    per_query = probes * (
        query_assignment * document_df.unsqueeze(0)
    ).sum(dim=(-1, -2))
    return per_query.mean()


@torch.no_grad()
def hard_document_df(
    model: Any,
    documents: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    if batch_size <= 0:
        raise ValueError('DF batch size must be positive')
    counts = torch.zeros(
        (model.groups, model.keys_per_group),
        dtype=torch.float32,
        device=device,
    )
    for start in range(0, len(documents), batch_size):
        values = torch.from_numpy(
            documents[start:start + batch_size]
        ).to(device)
        indices = model.logits(values).argmax(dim=-1).transpose(0, 1)
        counts.scatter_add_(
            1,
            indices,
            torch.ones_like(indices, dtype=counts.dtype),
        )
    return counts / max(len(documents), 1)


def training_loss(
    model: Any,
    queries: torch.Tensor,
    documents: torch.Tensor,
    target_probability: torch.Tensor,
    positive_mask: torch.Tensor,
    balance_documents: torch.Tensor,
    initial_codebooks: torch.Tensor,
    *,
    config: TrainingConfig,
    temperature: float,
    query_df: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    query_assignment = top_probe_assignments(
        model,
        queries,
        temperature=temperature,
        probes=config.query_probes,
    )
    document_assignment, _indices = model.straight_through_assignments(
        documents,
        temperature,
    )
    student = torch.einsum(
        'bgk,bcgk->bc',
        query_assignment,
        document_assignment,
    )
    student_log_probability = functional.log_softmax(
        student / config.student_temperature,
        dim=-1,
    )
    listwise = -(target_probability * student_log_probability).sum(-1).mean()
    positive_anchor = torch.logsumexp(
        student.masked_fill(~positive_mask, -torch.inf),
        dim=-1,
    ) - torch.log(positive_mask.sum(dim=-1).float())
    negatives = student.masked_fill(positive_mask, -torch.inf)
    negative_scores = torch.topk(
        negatives,
        min(32, student.shape[-1]),
        dim=-1,
    ).values
    pair = functional.softplus(
        -(positive_anchor.unsqueeze(-1) - negative_scores)
    ).mean()
    balance_probability = model.soft_assignments(
        balance_documents,
        temperature,
    )
    balance_assignment, _balance_indices = (
        model.straight_through_assignments(
            balance_documents,
            temperature,
        )
    )
    balance, df_loss = balance_and_df_loss(
        balance_probability,
        max_df_target=config.max_df_target,
    )
    decorrelation = codebook_decorrelation_loss(model.codebooks)
    transformed = model.transform(balance_documents)
    geometry_anchor = (
        transformed - balance_documents
    ).pow(2).sum(dim=-1).mean()
    codebook_anchor = (
        functional.normalize(model.codebooks, dim=-1)
        - functional.normalize(initial_codebooks, dim=-1)
    ).pow(2).mean()
    if query_df is None:
        expected_reads = expected_query_read_ratio(
            query_assignment,
            balance_assignment,
            probes=config.query_probes,
        )
    else:
        expected_reads = expected_query_read_from_df(
            query_assignment,
            query_df,
            probes=config.query_probes,
        )
    query_cost = functional.relu(
        expected_reads - config.query_read_target
    ).pow(2)
    total = (
        listwise
        + config.lambda_pair * pair
        + config.lambda_balance * balance
        + config.lambda_df * df_loss
        + config.lambda_decorrelation * decorrelation
        + config.lambda_geometry_anchor * geometry_anchor
        + config.lambda_codebook_anchor * codebook_anchor
        + config.lambda_query_cost * query_cost
    )
    return total, {
        'loss': float(total.detach()),
        'listwise': float(listwise.detach()),
        'pair': float(pair.detach()),
        'balance': float(balance.detach()),
        'df': float(df_loss.detach()),
        'decorrelation': float(decorrelation.detach()),
        'geometry_anchor': float(geometry_anchor.detach()),
        'codebook_anchor': float(codebook_anchor.detach()),
        'expected_query_read_ratio': float(expected_reads.detach()),
        'query_cost': float(query_cost.detach()),
    }


def query_and_document_keys(
    model: Any,
    pool: DensePool,
    *,
    device: torch.device,
    probes: int,
) -> tuple[np.ndarray, np.ndarray]:
    document_keys, _document_confidence = hard_keys(
        model,
        pool.documents,
        device=device,
        top_keys=1,
    )
    query_keys, _query_confidence = hard_keys(
        model,
        pool.queries,
        device=device,
        top_keys=probes,
    )
    return query_keys, document_keys


def read_cost_from_keys(
    query_keys: np.ndarray,
    document_keys: np.ndarray,
    *,
    keys_per_group: int,
    probes: int,
) -> dict[str, float]:
    groups = document_keys.shape[1]
    counts = np.zeros((groups, keys_per_group), dtype=np.int64)
    for group in range(groups):
        values = document_keys[:, group, 0]
        counts[group] = np.bincount(
            values,
            minlength=keys_per_group,
        )[:keys_per_group]
    reads = []
    for keys in query_keys:
        total = 0
        for group in range(groups):
            total += int(counts[group, keys[group, :probes]].sum())
        reads.append(total / max(len(document_keys), 1))
    return {
        'semantic_posting_read_ratio': statistics.fmean(reads),
        'max_df_ratio': float(
            counts.max(initial=0) / max(len(document_keys), 1)
        ),
    }


@torch.no_grad()
def evaluate_source_cost(
    model: Any,
    pool: DensePool,
    *,
    device: torch.device,
    probes: int,
) -> dict[str, float]:
    model.eval()
    query_keys, document_keys = query_and_document_keys(
        model,
        pool,
        device=device,
        probes=probes,
    )
    result = read_cost_from_keys(
        query_keys,
        document_keys,
        keys_per_group=model.keys_per_group,
        probes=probes,
    )
    model.train()
    return result


@torch.no_grad()
def evaluate_source(
    model: Any,
    pool: DensePool,
    bm25: BM25Surface,
    *,
    device: torch.device,
    probes: int,
) -> dict[str, float]:
    model.eval()
    query_keys, document_keys = query_and_document_keys(
        model,
        pool,
        device=device,
        probes=probes,
    )
    postings, df = build_group_postings(document_keys, document_probes=1)
    overlaps: dict[int, list[float]] = {100: [], 256: []}
    recoveries: dict[int, list[float]] = {100: [], 256: []}
    reads = []
    unions = []
    for query_index, dense_top in enumerate(pool.dense_top256):
        semantic: set[int] = set()
        posting_reads = 0
        for group in range(query_keys.shape[1]):
            for key in query_keys[query_index, group, :probes].tolist():
                posting = postings.get((group, int(key)))
                if posting is None:
                    continue
                posting_reads += len(posting)
                semantic.update(int(value) for value in posting.tolist())
        bm25_set = {
            int(value)
            for value in valid_bm25_indices(bm25, query_index).tolist()
        }
        candidate = np.asarray(
            sorted(semantic | bm25_set),
            dtype=np.int32,
        )
        if len(candidate):
            scores = pool.documents[candidate] @ pool.queries[query_index]
            ranking = candidate[
                np.argsort(-scores, kind='stable')[:256]
            ].tolist()
        else:
            ranking = []
        dense_list = dense_top.tolist()
        for depth in overlaps:
            overlaps[depth].append(
                fixed_overlap(ranking, dense_list, depth)
            )
            residual = set(dense_list[:depth]) - bm25_set
            recoveries[depth].append(
                len(residual & semantic) / max(len(residual), 1)
            )
        reads.append(posting_reads / len(pool.documents))
        unions.append(len(candidate) / len(pool.documents))
    df_ratio = df / max(len(pool.documents), 1)
    model.train()
    return {
        'unified_overlap_at_100': statistics.fmean(overlaps[100]),
        'unified_overlap_at_256': statistics.fmean(overlaps[256]),
        'residual_recovery_at_100': statistics.fmean(recoveries[100]),
        'residual_recovery_at_256': statistics.fmean(recoveries[256]),
        'semantic_posting_read_ratio': statistics.fmean(reads),
        'candidate_union_ratio': statistics.fmean(unions),
        'max_df_ratio': float(df_ratio.max(initial=0.0)),
    }


def variant_score(row: Mapping[str, float]) -> float:
    return min(
        row['unified_overlap_at_100'] / 0.95,
        row['unified_overlap_at_256'] / 0.90,
        row['residual_recovery_at_100'] / 0.90,
        row['residual_recovery_at_256'] / 0.90,
    )


def improves(
    current: Mapping[str, float],
    baseline: Mapping[str, float],
) -> bool:
    protected = (
        'unified_overlap_at_100',
        'unified_overlap_at_256',
        'residual_recovery_at_100',
        'residual_recovery_at_256',
    )
    return (
        all(current[name] + 1.0e-9 >= baseline[name] for name in protected)
        and any(current[name] > baseline[name] + 1.0e-6 for name in protected)
        and current['semantic_posting_read_ratio'] <= 0.18
        and current['max_df_ratio'] <= 0.02
    )


def write_metric(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(payload), sort_keys=True) + '\n')


def train_variant(
    kind: TeacherKind,
    *,
    codebook_checkpoint: Path,
    train_pool: DensePool,
    validation_pool: DensePool,
    train_bm25: BM25Surface,
    validation_bm25: BM25Surface,
    train_candidates: CandidateSurface,
    config: TrainingConfig,
    device: torch.device,
    output_dir: Path,
    clearml_logger: Any | None,
) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    model = load_source(codebook_checkpoint, device=device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.train()
    initial_codebooks = model.codebooks.detach().clone()
    probability = (
        train_candidates.dense_probability
        if kind == 'dense'
        else train_candidates.residual_probability
    )
    positive = (
        train_candidates.dense_positive
        if kind == 'dense'
        else train_candidates.residual_positive
    )
    base = evaluate_source(
        model,
        validation_pool,
        validation_bm25,
        device=device,
        probes=config.query_probes,
    )
    if config.eval_train_cost:
        train_cost = evaluate_source_cost(
            model,
            train_pool,
            device=device,
            probes=config.query_probes,
        )
        base['train_semantic_posting_read_ratio'] = train_cost[
            'semantic_posting_read_ratio'
        ]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    rng = np.random.default_rng(config.seed)
    best = base
    best_step = 0
    selected_trained = False
    metrics_path = output_dir / f'{kind}-metrics.jsonl'
    start = time.monotonic()
    query_df = None
    for step in range(1, config.max_steps + 1):
        if config.corpus_df_cost and (
            step == 1 or (step - 1) % config.df_refresh_steps == 0
        ):
            model.eval()
            query_df = hard_document_df(
                model,
                train_pool.documents,
                device=device,
                batch_size=config.df_batch_size,
            )
            model.train()
            log(
                f'{kind} refreshed corpus DF at step={step} '
                f'max={float(query_df.max()):.6f}'
            )
        query_indices = rng.integers(
            0,
            len(train_pool.queries),
            size=config.batch_size,
        )
        balance_indices = rng.integers(
            0,
            len(train_pool.documents),
            size=config.balance_batch,
        )
        candidate_indices = train_candidates.indices[query_indices]
        queries = torch.from_numpy(train_pool.queries[query_indices]).to(device)
        documents = torch.from_numpy(
            train_pool.documents[candidate_indices]
        ).to(device)
        target = torch.from_numpy(probability[query_indices]).to(device)
        target_mask = torch.from_numpy(positive[query_indices]).to(device)
        balance_documents = torch.from_numpy(
            train_pool.documents[balance_indices]
        ).to(device)
        temperature = assignment_temperature(
            step,
            config.max_steps,
            config.assignment_temperature_start,
            config.assignment_temperature_end,
        )
        optimizer.zero_grad(set_to_none=True)
        loss, diagnostics = training_loss(
            model,
            queries,
            documents,
            target,
            target_mask,
            balance_documents,
            initial_codebooks,
            config=config,
            temperature=temperature,
            query_df=query_df,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0:
            write_metric(
                metrics_path,
                {
                    'kind': kind,
                    'step': step,
                    'temperature': temperature,
                    'elapsed_seconds': time.monotonic() - start,
                    **diagnostics,
                },
            )
            if clearml_logger is not None:
                for name, value in diagnostics.items():
                    clearml_logger.report_scalar(
                        f'train-{kind}',
                        name,
                        value,
                        iteration=step,
                    )
        if step % config.eval_every != 0 and step != config.max_steps:
            continue
        current = evaluate_source(
            model,
            validation_pool,
            validation_bm25,
            device=device,
            probes=config.query_probes,
        )
        if config.eval_train_cost:
            train_cost = evaluate_source_cost(
                model,
                train_pool,
                device=device,
                probes=config.query_probes,
            )
            current['train_semantic_posting_read_ratio'] = train_cost[
                'semantic_posting_read_ratio'
            ]
        write_metric(
            metrics_path,
            {'kind': kind, 'step': step, 'validation': current},
        )
        log(
            f'{kind} step={step} O100='
            f'{current["unified_overlap_at_100"]:.6f} O256='
            f'{current["unified_overlap_at_256"]:.6f} R100='
            f'{current["residual_recovery_at_100"]:.6f} maxDF='
            f'{current["max_df_ratio"]:.6f}'
        )
        if improves(current, base) and (
            not selected_trained
            or variant_score(current) > variant_score(best)
        ):
            best = current
            best_step = step
            selected_trained = True
            torch.save(
                {
                    'schema': SCHEMA,
                    'kind': kind,
                    'step': step,
                    'config': asdict(config),
                    'model': model.state_dict(),
                    'validation': current,
                },
                output_dir / f'{kind}-checkpoint-selected.pt',
            )
    return {
        'kind': kind,
        'base': base,
        'selected': best,
        'selected_step': best_step,
        'selected_trained_checkpoint': selected_trained,
    }


def decide(
    residual: Mapping[str, Any],
    dense: Mapping[str, Any],
) -> tuple[str, dict[str, bool | float]]:
    base = residual['base']
    selected = residual['selected']
    gains = {
        name: selected[name] - base[name]
        for name in (
            'unified_overlap_at_100',
            'unified_overlap_at_256',
            'residual_recovery_at_100',
            'residual_recovery_at_256',
        )
    }
    residual_score = variant_score(selected)
    dense_score = variant_score(dense['selected'])
    gate: dict[str, bool | float] = {
        'selected_trained_checkpoint': bool(
            residual['selected_trained_checkpoint']
        ),
        'unified_o100_gain_pass': (
            gains['unified_overlap_at_100'] >= 0.01
        ),
        'unified_o256_gain_pass': (
            gains['unified_overlap_at_256'] >= 0.005
        ),
        'residual_r100_gain_pass': (
            gains['residual_recovery_at_100'] >= 0.01
        ),
        'residual_r256_gain_pass': (
            gains['residual_recovery_at_256'] >= 0.005
        ),
        'read_pass': selected['semantic_posting_read_ratio'] <= 0.18,
        'max_df_pass': selected['max_df_ratio'] <= 0.02,
        'beats_dense_control': residual_score >= dense_score + 0.002,
        'residual_variant_score': residual_score,
        'dense_control_variant_score': dense_score,
    }
    required = [
        value
        for name, value in gate.items()
        if name.endswith('_pass')
        or name in {'selected_trained_checkpoint', 'beats_dense_control'}
    ]
    if all(bool(value) for value in required):
        return 'authorize_m1723b_full_joint_residual_source', gate
    if not gate['selected_trained_checkpoint']:
        return 'stop_joint_source_no_hard_checkpoint', gate
    return 'hold_joint_source_below_scale_gate', gate


def render(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1723 Joint Residual Source Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Variant | Surface | O@100 | O@256 | R@100 | R@256 | Reads | Max DF |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for variant_name in ('dense_control', 'residual'):
        variant = summary[variant_name]
        for surface in ('base', 'selected'):
            row = variant[surface]
            lines.append(
                f'| {variant_name} | {surface} | '
                f'{row["unified_overlap_at_100"]:.6f} | '
                f'{row["unified_overlap_at_256"]:.6f} | '
                f'{row["residual_recovery_at_100"]:.6f} | '
                f'{row["residual_recovery_at_256"]:.6f} | '
                f'{row["semantic_posting_read_ratio"]:.6f}x | '
                f'{row["max_df_ratio"]:.6f} |'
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
    config = TrainingConfig(
        seed=args.seed,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        candidates=args.candidates,
        teacher_documents=args.teacher_documents,
        query_probes=args.query_probes,
        balance_batch=args.balance_batch,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        student_temperature=args.student_temperature,
        assignment_temperature_start=args.assignment_temperature_start,
        assignment_temperature_end=args.assignment_temperature_end,
        lambda_pair=args.lambda_pair,
        lambda_balance=args.lambda_balance,
        lambda_df=args.lambda_df,
        lambda_decorrelation=args.lambda_decorrelation,
        lambda_geometry_anchor=args.lambda_geometry_anchor,
        lambda_codebook_anchor=args.lambda_codebook_anchor,
        lambda_query_cost=args.lambda_query_cost,
        query_read_target=args.query_read_target,
        corpus_df_cost=args.corpus_df_cost,
        df_refresh_steps=args.df_refresh_steps,
        df_batch_size=args.df_batch_size,
        eval_train_cost=args.eval_train_cost,
        max_df_target=args.max_df_target,
        eval_every=args.eval_every,
    )
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    train_pool = load_pool(args.train_cache)
    validation_pool = load_pool(args.validation_cache)
    train_bm25 = load_or_build_bm25(
        args.bm25_cache_dir / 'train.npz',
        text_data=args.train_text_data,
        dense_cache=args.train_cache,
        pool=train_pool,
        documents_per_row=args.documents_per_row,
        top_k=args.bm25_top,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    validation_bm25 = load_or_build_bm25(
        args.bm25_cache_dir / 'validation.npz',
        text_data=args.validation_text_data,
        dense_cache=args.validation_cache,
        pool=validation_pool,
        documents_per_row=args.documents_per_row,
        top_k=args.bm25_top,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    train_candidates = build_candidate_surface(
        train_pool,
        train_bm25,
        candidates=args.candidates,
        teacher_documents=args.teacher_documents,
        seed=args.seed,
    )
    clearml_task = init_clearml(args)
    clearml_logger = (
        clearml_task.get_logger() if clearml_task is not None else None
    )
    common = {
        'codebook_checkpoint': args.codebook_checkpoint,
        'train_pool': train_pool,
        'validation_pool': validation_pool,
        'train_bm25': train_bm25,
        'validation_bm25': validation_bm25,
        'train_candidates': train_candidates,
        'config': config,
        'device': device,
        'output_dir': args.output_dir,
        'clearml_logger': clearml_logger,
    }
    dense_control = train_variant('dense', **common)
    residual = train_variant('residual', **common)
    if clearml_task is not None:
        clearml_task.close()
    decision, gate = decide(residual, dense_control)
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': asdict(config),
        'inputs': {
            'train_cache': source_signature(args.train_cache),
            'validation_cache': source_signature(args.validation_cache),
            'codebook_checkpoint': source_signature(
                args.codebook_checkpoint
            ),
        },
        'dense_control': dense_control,
        'residual': residual,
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
