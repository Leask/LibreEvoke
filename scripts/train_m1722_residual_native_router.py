#!/usr/bin/env python3
"""Compare dense and lexical-residual query routing on one frozen source."""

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
from research_sae_m393_mteb_tail_bm25_eval import build_bm25
from train_m1600_balanced_discrete_posting import (
    DensePool,
    build_group_postings,
    hard_keys,
    load_text_pool,
    resolve_device,
    source_signature,
)
from train_m1600_balanced_query_router import (
    QueryKeyRouter,
    flatten_key,
    key_costs,
    load_pool,
    load_source,
    query_scores,
    teacher_scores,
)


SCHEMA = 'm1722_residual_native_router_v1'
TeacherKind = Literal['dense', 'residual']


@dataclass(frozen=True)
class BM25Surface:
    indices: np.ndarray
    scores: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    router_rank: int
    max_steps: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    read_ratio: float
    positive_keys: int
    hard_negatives: int
    student_temperature: float
    lambda_pair: float
    lambda_residual: float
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
    parser.add_argument('--seed', type=int, default=1722)
    parser.add_argument('--documents-per-row', type=int, default=9)
    parser.add_argument('--bm25-top', type=int, default=256)
    parser.add_argument('--bm25-k1', type=float, default=0.9)
    parser.add_argument('--bm25-b', type=float, default=0.4)
    parser.add_argument('--router-rank', type=int, default=128)
    parser.add_argument('--max-steps', type=int, default=1500)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--read-ratio', type=float, default=0.15)
    parser.add_argument('--positive-keys', type=int, default=32)
    parser.add_argument('--hard-negatives', type=int, default=32)
    parser.add_argument('--student-temperature', type=float, default=1.0)
    parser.add_argument('--lambda-pair', type=float, default=0.5)
    parser.add_argument('--lambda-residual', type=float, default=1.0e-4)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--clearml-project', default='II42/M1722')
    parser.add_argument(
        '--clearml-task',
        default='m1722a-residual-native-router-canary',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1722] {message}', flush=True)


def stable_top_positive(scores: np.ndarray, top_k: int) -> np.ndarray:
    candidates = np.flatnonzero(scores > 0.0)
    if len(candidates) > top_k:
        selected = np.argpartition(scores[candidates], -top_k)[-top_k:]
        candidates = candidates[selected]
    order = np.lexsort((candidates, -scores[candidates]))
    return candidates[order].astype(np.int32, copy=False)


def bm25_manifest(
    *,
    text_data: Path,
    dense_cache: Path,
    query_count: int,
    document_count: int,
    documents_per_row: int,
    top_k: int,
    k1: float,
    b: float,
) -> dict[str, Any]:
    return {
        'schema': f'{SCHEMA}_bm25_cache_v1',
        'text_data': source_signature(text_data),
        'dense_cache': source_signature(dense_cache),
        'query_count': query_count,
        'document_count': document_count,
        'documents_per_row': documents_per_row,
        'top_k': top_k,
        'k1': k1,
        'b': b,
    }


def load_or_build_bm25(
    cache_path: Path,
    *,
    text_data: Path,
    dense_cache: Path,
    pool: DensePool,
    documents_per_row: int,
    top_k: int,
    k1: float,
    b: float,
) -> BM25Surface:
    manifest = bm25_manifest(
        text_data=text_data,
        dense_cache=dense_cache,
        query_count=len(pool.queries),
        document_count=len(pool.documents),
        documents_per_row=documents_per_row,
        top_k=top_k,
        k1=k1,
        b=b,
    )
    manifest_path = cache_path.with_suffix('.manifest.json')
    if cache_path.is_file() and manifest_path.is_file():
        actual = json.loads(manifest_path.read_text(encoding='utf-8'))
        if actual == manifest:
            payload = np.load(cache_path, allow_pickle=False)
            return BM25Surface(
                indices=payload['indices'],
                scores=payload['scores'],
                counts=payload['counts'],
            )

    queries, documents = load_text_pool(
        text_data,
        limit=len(pool.queries),
        documents_per_row=documents_per_row,
    )
    if len(queries) != len(pool.queries):
        raise ValueError('BM25 query count does not match dense cache')
    if len(documents) != len(pool.documents):
        raise ValueError('BM25 document count does not match dense cache')

    log(
        f'building BM25 index for {len(documents)} documents and '
        f'{len(queries)} queries'
    )
    index = build_bm25(documents, k1=k1, b=b)
    indices = np.full((len(queries), top_k), -1, dtype=np.int32)
    values = np.zeros((len(queries), top_k), dtype=np.float32)
    counts = np.zeros((len(queries),), dtype=np.int32)
    for query_index, query in enumerate(queries):
        scores = index.score_query(query)
        selected = stable_top_positive(scores, top_k)
        count = len(selected)
        indices[query_index, :count] = selected
        values[query_index, :count] = scores[selected]
        counts[query_index] = count
        if (query_index + 1) % 500 == 0:
            log(f'BM25 scored {query_index + 1} queries')

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp.npz')
    np.savez(temporary, indices=indices, scores=values, counts=counts)
    temporary.replace(cache_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return BM25Surface(indices=indices, scores=values, counts=counts)


def valid_bm25_indices(surface: BM25Surface, row: int) -> np.ndarray:
    return surface.indices[row, : int(surface.counts[row])]


def bit_gain(mask: int, weights: Sequence[float]) -> float:
    gain = 0.0
    while mask:
        bit = mask & -mask
        position = bit.bit_length() - 1
        gain += float(weights[position])
        mask ^= bit
    return gain


def greedy_teacher_keys(
    dense_top: np.ndarray,
    bm25_top: np.ndarray,
    document_keys: np.ndarray,
    costs: np.ndarray,
    *,
    kind: TeacherKind,
    keys_per_group: int,
    read_budget: int,
) -> list[tuple[int, float]]:
    bm25_set = {int(value) for value in bm25_top if int(value) >= 0}
    masks: dict[int, int] = {}
    weights: list[float] = []
    for dense_rank, document_index in enumerate(dense_top.tolist()):
        if kind == 'residual' and int(document_index) in bm25_set:
            continue
        position = len(weights)
        weights.append(10.0 if dense_rank < 100 else 1.0)
        bit = 1 << position
        for group, key in enumerate(document_keys[int(document_index), :, 0]):
            key_id = flatten_key(group, int(key), keys_per_group)
            masks[key_id] = masks.get(key_id, 0) | bit

    uncovered = (1 << len(weights)) - 1 if weights else 0
    remaining = set(masks)
    selected: list[tuple[int, float]] = []
    reads = 0
    while uncovered and remaining:
        best_key = None
        best_utility = 0.0
        best_cost = 0
        for key_id in remaining:
            cost = int(costs[key_id])
            if cost <= 0 or reads + cost > read_budget:
                continue
            gain = bit_gain(masks[key_id] & uncovered, weights)
            utility = gain / cost
            if utility > best_utility:
                best_key = key_id
                best_utility = utility
                best_cost = cost
        if best_key is None or best_utility <= 0.0:
            break
        selected.append((best_key, best_utility))
        uncovered &= ~masks[best_key]
        reads += best_cost
        remaining.remove(best_key)
    return selected


def build_teacher_targets(
    pool: DensePool,
    bm25: BM25Surface,
    document_keys: np.ndarray,
    *,
    kind: TeacherKind,
    groups: int,
    keys_per_group: int,
    read_ratio: float,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    vocabulary_size = groups * keys_per_group
    probabilities = np.zeros(
        (len(pool.queries), vocabulary_size),
        dtype=np.float32,
    )
    selected_mask = np.zeros_like(probabilities, dtype=np.bool_)
    selected_order: list[list[int]] = []
    costs = key_costs(
        document_keys,
        groups=groups,
        keys_per_group=keys_per_group,
    )
    read_budget = max(1, int(read_ratio * len(pool.documents)))
    for query_index, dense_top in enumerate(pool.dense_top256):
        selected = greedy_teacher_keys(
            dense_top,
            valid_bm25_indices(bm25, query_index),
            document_keys,
            costs,
            kind=kind,
            keys_per_group=keys_per_group,
            read_budget=read_budget,
        )
        ordered = [key_id for key_id, _utility in selected]
        selected_order.append(ordered)
        if ordered:
            utility = np.asarray(
                [value for _key_id, value in selected],
                dtype=np.float32,
            )
            discount = 1.0 / np.sqrt(
                np.arange(1, len(ordered) + 1, dtype=np.float32)
            )
            weight = utility * discount
            weight /= max(float(weight.sum()), 1.0e-12)
            probabilities[query_index, ordered] = weight
            selected_mask[query_index, ordered] = True
        if (query_index + 1) % 500 == 0:
            log(f'built {kind} teacher for {query_index + 1} queries')
    return probabilities, selected_mask, selected_order


def fixed_overlap(
    ranking: Sequence[int],
    reference: Sequence[int],
    depth: int,
) -> float:
    denominator = min(depth, len(reference))
    if denominator <= 0:
        return 0.0
    return len(
        set(ranking[:depth]) & set(reference[:depth])
    ) / denominator


def evaluate_key_scores(
    pool: DensePool,
    bm25: BM25Surface,
    document_keys: np.ndarray,
    scores: np.ndarray,
    *,
    keys_per_group: int,
    read_ratio: float,
) -> dict[str, float]:
    postings, df = build_group_postings(document_keys, document_probes=1)
    flat_postings = {
        flatten_key(group, key, keys_per_group): values
        for (group, key), values in postings.items()
    }
    budget = max(1, int(read_ratio * len(pool.documents)))
    overlaps: dict[int, list[float]] = {100: [], 256: []}
    recoveries: dict[int, list[float]] = {100: [], 256: []}
    reads = []
    unions = []
    selected_keys = []
    for query_index, dense_top in enumerate(pool.dense_top256):
        order = np.argsort(-scores[query_index], kind='stable')
        semantic: set[int] = set()
        read_count = 0
        key_count = 0
        for key_id in order.tolist():
            posting = flat_postings.get(int(key_id))
            if posting is None or read_count + len(posting) > budget:
                continue
            semantic.update(int(value) for value in posting.tolist())
            read_count += len(posting)
            key_count += 1
            if read_count >= budget:
                break
        bm25_set = {
            int(value)
            for value in valid_bm25_indices(bm25, query_index).tolist()
        }
        candidate = np.asarray(
            sorted(semantic | bm25_set),
            dtype=np.int32,
        )
        if len(candidate):
            dense_scores = pool.documents[candidate] @ pool.queries[query_index]
            ranking = candidate[
                np.argsort(-dense_scores, kind='stable')[:256]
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
        reads.append(read_count / len(pool.documents))
        unions.append(len(candidate) / len(pool.documents))
        selected_keys.append(key_count)
    df_ratio = df / max(len(pool.documents), 1)
    return {
        'unified_overlap_at_100': statistics.fmean(overlaps[100]),
        'unified_overlap_at_256': statistics.fmean(overlaps[256]),
        'residual_recovery_at_100': statistics.fmean(recoveries[100]),
        'residual_recovery_at_256': statistics.fmean(recoveries[256]),
        'semantic_posting_read_ratio': statistics.fmean(reads),
        'candidate_union_ratio': statistics.fmean(unions),
        'selected_keys_mean': statistics.fmean(selected_keys),
        'max_df_ratio': float(df_ratio.max(initial=0.0)),
    }


def key_observability(
    scores: np.ndarray,
    selected_mask: np.ndarray,
) -> dict[str, float]:
    aucs = []
    recalls = []
    for row_scores, row_mask in zip(scores, selected_mask, strict=True):
        positive = np.flatnonzero(row_mask)
        if not len(positive) or len(positive) == len(row_scores):
            continue
        order = np.argsort(row_scores, kind='stable')
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        positive_ranks = ranks[positive]
        positive_count = len(positive)
        negative_count = len(row_scores) - positive_count
        rank_sum = float(positive_ranks.sum())
        auc = (
            rank_sum - positive_count * (positive_count + 1) / 2.0
        ) / (positive_count * negative_count)
        top = np.argsort(-row_scores, kind='stable')[:positive_count]
        recalls.append(len(set(top.tolist()) & set(positive.tolist())) / positive_count)
        aucs.append(auc)
    return {
        'selected_key_auc': statistics.fmean(aucs) if aucs else 0.0,
        'selected_key_recall_at_count': (
            statistics.fmean(recalls) if recalls else 0.0
        ),
    }


def router_loss(
    logits: torch.Tensor,
    residual: torch.Tensor,
    target_probability: torch.Tensor,
    selected_mask: torch.Tensor,
    *,
    hard_negatives: int,
    student_temperature: float,
    lambda_pair: float,
    lambda_residual: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = target_probability.sum(dim=-1) > 0.0
    if not bool(valid.any()):
        raise ValueError('router batch has no teacher keys')
    logits = logits[valid]
    residual = residual[valid]
    target_probability = target_probability[valid]
    selected_mask = selected_mask[valid]
    student_log_probability = functional.log_softmax(
        logits / student_temperature,
        dim=-1,
    )
    listwise = -(target_probability * student_log_probability).sum(-1).mean()
    positive_anchor = torch.logsumexp(
        logits.masked_fill(~selected_mask, -torch.inf),
        dim=-1,
    ) - torch.log(selected_mask.sum(dim=-1).float())
    negative_scores = logits.masked_fill(selected_mask, -torch.inf)
    negative_scores = torch.topk(
        negative_scores,
        min(hard_negatives, logits.shape[-1]),
        dim=-1,
    ).values
    pair = functional.softplus(
        -(positive_anchor.unsqueeze(-1) - negative_scores)
    ).mean()
    residual_penalty = residual.pow(2).mean()
    total = (
        listwise
        + lambda_pair * pair
        + lambda_residual * residual_penalty
    )
    return total, {
        'loss': float(total.detach()),
        'listwise': float(listwise.detach()),
        'pair': float(pair.detach()),
        'residual': float(residual_penalty.detach()),
    }


def capture_fraction(
    base: Mapping[str, float],
    teacher: Mapping[str, float],
    selected: Mapping[str, float],
    metric: str,
) -> float:
    denominator = teacher[metric] - base[metric]
    if denominator <= 1.0e-12:
        return 0.0
    return (selected[metric] - base[metric]) / denominator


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
        and current['semantic_posting_read_ratio'] <= 0.15 + 1.0e-6
    )


def write_metric(path: Path, row: Mapping[str, Any]) -> None:
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(row), sort_keys=True) + '\n')


def train_variant(
    kind: TeacherKind,
    *,
    source: Any,
    train_pool: DensePool,
    validation_pool: DensePool,
    train_bm25: BM25Surface,
    validation_bm25: BM25Surface,
    train_document_keys: np.ndarray,
    validation_document_keys: np.ndarray,
    config: TrainingConfig,
    device: torch.device,
    output_dir: Path,
    clearml_logger: Any | None,
) -> dict[str, Any]:
    log(f'building {kind} key teachers')
    train_probability, train_selected, _train_order = build_teacher_targets(
        train_pool,
        train_bm25,
        train_document_keys,
        kind=kind,
        groups=source.groups,
        keys_per_group=source.keys_per_group,
        read_ratio=config.read_ratio,
    )
    validation_probability, validation_selected, validation_order = (
        build_teacher_targets(
            validation_pool,
            validation_bm25,
            validation_document_keys,
            kind=kind,
            groups=source.groups,
            keys_per_group=source.keys_per_group,
            read_ratio=config.read_ratio,
        )
    )
    del validation_probability

    torch.manual_seed(config.seed)
    router = QueryKeyRouter(source, rank=config.router_rank).to(device)
    base_scores = query_scores(router, validation_pool.queries, device=device)
    base = evaluate_key_scores(
        validation_pool,
        validation_bm25,
        validation_document_keys,
        base_scores,
        keys_per_group=source.keys_per_group,
        read_ratio=config.read_ratio,
    )
    teacher = evaluate_key_scores(
        validation_pool,
        validation_bm25,
        validation_document_keys,
        teacher_scores(
            validation_order,
            source.groups * source.keys_per_group,
        ),
        keys_per_group=source.keys_per_group,
        read_ratio=config.read_ratio,
    )
    observability = key_observability(base_scores, validation_selected)
    log(
        f'{kind} base O100={base["unified_overlap_at_100"]:.6f} '
        f'O256={base["unified_overlap_at_256"]:.6f}; teacher O100='
        f'{teacher["unified_overlap_at_100"]:.6f} O256='
        f'{teacher["unified_overlap_at_256"]:.6f}'
    )

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in router.parameters()
            if parameter.requires_grad
        ],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    metrics_path = output_dir / f'{kind}-metrics.jsonl'
    rng = np.random.default_rng(config.seed)
    best = base
    best_step = 0
    selected_trained = False
    start = time.monotonic()
    router.train()
    for step in range(1, config.max_steps + 1):
        indices = rng.integers(
            0,
            len(train_pool.queries),
            size=config.batch_size,
        )
        queries = torch.from_numpy(train_pool.queries[indices]).to(device)
        probability = torch.from_numpy(train_probability[indices]).to(device)
        selected = torch.from_numpy(train_selected[indices]).to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, residual = router(queries)
        loss, diagnostics = router_loss(
            logits,
            residual,
            probability,
            selected,
            hard_negatives=config.hard_negatives,
            student_temperature=config.student_temperature,
            lambda_pair=config.lambda_pair,
            lambda_residual=config.lambda_residual,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0:
            write_metric(
                metrics_path,
                {
                    'kind': kind,
                    'step': step,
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
        current_scores = query_scores(
            router,
            validation_pool.queries,
            device=device,
        )
        current = evaluate_key_scores(
            validation_pool,
            validation_bm25,
            validation_document_keys,
            current_scores,
            keys_per_group=source.keys_per_group,
            read_ratio=config.read_ratio,
        )
        current_observability = key_observability(
            current_scores,
            validation_selected,
        )
        write_metric(
            metrics_path,
            {
                'kind': kind,
                'step': step,
                'validation': current,
                'observability': current_observability,
            },
        )
        log(
            f'{kind} step={step} O100='
            f'{current["unified_overlap_at_100"]:.6f} O256='
            f'{current["unified_overlap_at_256"]:.6f} R100='
            f'{current["residual_recovery_at_100"]:.6f}'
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
                    'router': {
                        key: value
                        for key, value in router.state_dict().items()
                        if not key.startswith('source.')
                    },
                    'validation': current,
                },
                output_dir / f'{kind}-checkpoint-selected.pt',
            )

    return {
        'kind': kind,
        'base': base,
        'teacher': teacher,
        'selected': best,
        'selected_step': best_step,
        'selected_trained_checkpoint': selected_trained,
        'teacher_selected_keys_mean': statistics.fmean(
            len(value) for value in validation_order
        ),
        'base_observability': observability,
        'capture_fraction': {
            metric: capture_fraction(base, teacher, best, metric)
            for metric in (
                'unified_overlap_at_100',
                'unified_overlap_at_256',
                'residual_recovery_at_100',
                'residual_recovery_at_256',
            )
        },
    }


def decide(
    residual: Mapping[str, Any],
    dense: Mapping[str, Any],
) -> tuple[str, dict[str, bool | float]]:
    base = residual['base']
    teacher = residual['teacher']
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
        'residual_teacher_o100_pass': (
            teacher['unified_overlap_at_100'] >= 0.95
        ),
        'residual_teacher_o256_pass': (
            teacher['unified_overlap_at_256'] >= 0.90
        ),
        'selected_trained_checkpoint': bool(
            residual['selected_trained_checkpoint']
        ),
        'unified_o100_gain_pass': (
            gains['unified_overlap_at_100'] >= 0.005
        ),
        'unified_o256_gain_pass': (
            gains['unified_overlap_at_256'] >= 0.002
        ),
        'residual_r100_gain_pass': (
            gains['residual_recovery_at_100'] >= 0.01
        ),
        'residual_r256_gain_pass': (
            gains['residual_recovery_at_256'] >= 0.005
        ),
        'capture_o100_pass': (
            residual['capture_fraction']['unified_overlap_at_100'] >= 0.05
        ),
        'capture_o256_pass': (
            residual['capture_fraction']['unified_overlap_at_256'] >= 0.05
        ),
        'beats_dense_control': residual_score >= dense_score + 0.002,
        'residual_variant_score': residual_score,
        'dense_control_variant_score': dense_score,
    }
    required = [
        value
        for name, value in gate.items()
        if name.endswith('_pass') or name in {
            'selected_trained_checkpoint',
            'beats_dense_control',
        }
    ]
    if all(bool(value) for value in required):
        return 'authorize_m1722b_full_residual_native_training', gate
    if not (
        gate['residual_teacher_o100_pass']
        and gate['residual_teacher_o256_pass']
    ):
        return 'stop_residual_source_capacity', gate
    if not gate['selected_trained_checkpoint']:
        return 'stop_residual_query_observability', gate
    return 'hold_residual_signal_below_scale_gate', gate


def render(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1722 Residual-Native Router Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Variant | Surface | O@100 | O@256 | R@100 | R@256 | Reads |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for variant_name in ('dense_control', 'residual'):
        variant = summary[variant_name]
        for surface in ('base', 'teacher', 'selected'):
            row = variant[surface]
            lines.append(
                f'| {variant_name} | {surface} | '
                f'{row["unified_overlap_at_100"]:.6f} | '
                f'{row["unified_overlap_at_256"]:.6f} | '
                f'{row["residual_recovery_at_100"]:.6f} | '
                f'{row["residual_recovery_at_256"]:.6f} | '
                f'{row["semantic_posting_read_ratio"]:.6f}x |'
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
        router_rank=args.router_rank,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        read_ratio=args.read_ratio,
        positive_keys=args.positive_keys,
        hard_negatives=args.hard_negatives,
        student_temperature=args.student_temperature,
        lambda_pair=args.lambda_pair,
        lambda_residual=args.lambda_residual,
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
    source = load_source(args.codebook_checkpoint, device=device)
    train_document_keys, _ = hard_keys(
        source,
        train_pool.documents,
        device=device,
        top_keys=1,
    )
    validation_document_keys, _ = hard_keys(
        source,
        validation_pool.documents,
        device=device,
        top_keys=1,
    )
    clearml_task = init_clearml(args)
    clearml_logger = (
        clearml_task.get_logger() if clearml_task is not None else None
    )
    dense_control = train_variant(
        'dense',
        source=source,
        train_pool=train_pool,
        validation_pool=validation_pool,
        train_bm25=train_bm25,
        validation_bm25=validation_bm25,
        train_document_keys=train_document_keys,
        validation_document_keys=validation_document_keys,
        config=config,
        device=device,
        output_dir=args.output_dir,
        clearml_logger=clearml_logger,
    )
    residual = train_variant(
        'residual',
        source=source,
        train_pool=train_pool,
        validation_pool=validation_pool,
        train_bm25=train_bm25,
        validation_bm25=validation_bm25,
        train_document_keys=train_document_keys,
        validation_document_keys=validation_document_keys,
        config=config,
        device=device,
        output_dir=args.output_dir,
        clearml_logger=clearml_logger,
    )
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
            'train_text_data': source_signature(args.train_text_data),
            'validation_text_data': source_signature(
                args.validation_text_data
            ),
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
