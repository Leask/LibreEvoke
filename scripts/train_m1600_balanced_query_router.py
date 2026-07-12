#!/usr/bin/env python3
"""Train the M1600 fixed-source, DF-aware dense-neighborhood query router."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from research_sae_m1540_latent_terms_reproduction import init_clearml
from train_m1600_balanced_discrete_posting import (
    BalancedMultiCodePosting,
    DensePool,
    build_group_postings,
    hard_keys,
    overlap_indices,
    resolve_device,
)


ROUTER_SCHEMA = 'm1600_balanced_query_router_v1'


@dataclass(frozen=True)
class RouterConfig:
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
    parser.add_argument('--codebook-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1602)
    parser.add_argument('--router-rank', type=int, default=64)
    parser.add_argument('--max-steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--read-ratio', type=float, default=0.15)
    parser.add_argument('--positive-keys', type=int, default=32)
    parser.add_argument('--hard-negatives', type=int, default=32)
    parser.add_argument('--student-temperature', type=float, default=1.0)
    parser.add_argument('--lambda-pair', type=float, default=0.50)
    parser.add_argument('--lambda-residual', type=float, default=1.0e-4)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--clearml-project', default='II42/M1600')
    parser.add_argument('--clearml-task', default='m1600a-balanced-query-router')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1600-router] {message}', flush=True)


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


def load_source(
    path: Path,
    *,
    device: torch.device,
) -> BalancedMultiCodePosting:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    model = BalancedMultiCodePosting(
        int(payload['dimension']),
        groups=int(payload['groups']),
        keys_per_group=int(payload['keys_per_group']),
        adapter_rank=int(payload['adapter_rank']),
        seed=0,
    )
    model.load_state_dict(payload['model'])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def flatten_key(group: int, key: int, keys_per_group: int) -> int:
    return group * keys_per_group + key


def key_costs(
    document_keys: np.ndarray,
    *,
    groups: int,
    keys_per_group: int,
) -> np.ndarray:
    costs = np.zeros(groups * keys_per_group, dtype=np.int32)
    for keys in document_keys[..., 0]:
        for group, key in enumerate(keys.tolist()):
            costs[flatten_key(group, int(key), keys_per_group)] += 1
    return costs


def greedy_teacher_keys(
    dense_top: np.ndarray,
    document_keys: np.ndarray,
    costs: np.ndarray,
    *,
    keys_per_group: int,
    read_budget: int,
) -> list[tuple[int, float]]:
    head_masks: dict[int, int] = {}
    tail_masks: dict[int, int] = {}
    for rank, document_index in enumerate(dense_top.tolist()):
        target = head_masks if rank < 100 else tail_masks
        bit = 1 << (rank if rank < 100 else rank - 100)
        for group, key in enumerate(document_keys[int(document_index), :, 0]):
            key_id = flatten_key(group, int(key), keys_per_group)
            target[key_id] = target.get(key_id, 0) | bit
    remaining = set(head_masks) | set(tail_masks)
    uncovered_head = (1 << min(100, len(dense_top))) - 1
    tail_count = max(min(256, len(dense_top)) - 100, 0)
    uncovered_tail = (1 << tail_count) - 1 if tail_count else 0
    selected: list[tuple[int, float]] = []
    reads = 0
    while remaining:
        best_key = None
        best_utility = 0.0
        best_cost = 0
        for key_id in remaining:
            cost = int(costs[key_id])
            if cost <= 0 or reads + cost > read_budget:
                continue
            head_gain = (
                head_masks.get(key_id, 0) & uncovered_head
            ).bit_count()
            tail_gain = (
                tail_masks.get(key_id, 0) & uncovered_tail
            ).bit_count()
            utility = (10.0 * head_gain + tail_gain) / cost
            if utility > best_utility:
                best_key = key_id
                best_utility = utility
                best_cost = cost
        if best_key is None or best_utility <= 0.0:
            break
        selected.append((best_key, best_utility))
        reads += best_cost
        uncovered_head &= ~head_masks.get(best_key, 0)
        uncovered_tail &= ~tail_masks.get(best_key, 0)
        remaining.remove(best_key)
    return selected


def build_teacher_targets(
    pool: DensePool,
    document_keys: np.ndarray,
    *,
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
            document_keys,
            costs,
            keys_per_group=keys_per_group,
            read_budget=read_budget,
        )
        ordered = [key_id for key_id, _utility in selected]
        selected_order.append(ordered)
        if ordered:
            utilities = np.asarray(
                [utility for _key_id, utility in selected],
                dtype=np.float32,
            )
            rank_discount = 1.0 / np.sqrt(
                np.arange(1, len(ordered) + 1, dtype=np.float32)
            )
            weights = utilities * rank_discount
            weights /= max(float(weights.sum()), 1.0e-12)
            probabilities[query_index, ordered] = weights
            selected_mask[query_index, ordered] = True
        if (query_index + 1) % 500 == 0:
            log(f'built teacher targets for {query_index + 1} queries')
    return probabilities, selected_mask, selected_order


class QueryKeyRouter(nn.Module):
    """Low-rank residual over frozen nearest-code query logits."""

    def __init__(
        self,
        source: BalancedMultiCodePosting,
        *,
        rank: int,
    ) -> None:
        super().__init__()
        self.source = source
        vocabulary_size = source.groups * source.keys_per_group
        self.down = nn.Linear(source.dimension, rank, bias=False)
        self.up = nn.Linear(rank, vocabulary_size, bias=False)
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.zeros_(self.up.weight)
        self.residual_log_scale = nn.Parameter(torch.tensor(-2.0))

    def forward(self, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            base = self.source.logits(queries).flatten(1)
        residual = self.up(functional.gelu(self.down(queries)))
        scaled = residual * self.residual_log_scale.exp()
        return base + scaled, scaled


def router_loss(
    logits: torch.Tensor,
    residual: torch.Tensor,
    target_probability: torch.Tensor,
    selected_mask: torch.Tensor,
    *,
    positive_keys: int,
    hard_negatives: int,
    student_temperature: float,
    lambda_pair: float,
    lambda_residual: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    student_log_probability = functional.log_softmax(
        logits / student_temperature,
        dim=-1,
    )
    listwise = -(target_probability * student_log_probability).sum(-1).mean()
    positive_count = max(
        1,
        min(positive_keys, int(selected_mask.sum(dim=-1).min().item())),
    )
    positive_scores = logits.masked_fill(~selected_mask, -torch.inf)
    positive_scores = torch.topk(
        positive_scores,
        positive_count,
        dim=-1,
    ).values
    negative_scores = logits.masked_fill(selected_mask, -torch.inf)
    negative_scores = torch.topk(
        negative_scores,
        min(hard_negatives, logits.shape[-1]),
        dim=-1,
    ).values
    pair = functional.softplus(
        -(positive_scores.unsqueeze(-1) - negative_scores.unsqueeze(-2))
    ).mean()
    residual_loss = residual.pow(2).mean()
    total = listwise + lambda_pair * pair + lambda_residual * residual_loss
    return total, {
        'loss': float(total.detach()),
        'listwise': float(listwise.detach()),
        'pair': float(pair.detach()),
        'residual': float(residual_loss.detach()),
    }


@torch.no_grad()
def query_scores(
    router: QueryKeyRouter,
    queries: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    values = []
    router.eval()
    for start in range(0, len(queries), batch_size):
        batch = torch.from_numpy(queries[start:start + batch_size]).to(device)
        logits, _residual = router(batch)
        values.append(logits.float().cpu().numpy())
    return np.concatenate(values)


def teacher_scores(
    selected_order: Sequence[Sequence[int]],
    vocabulary_size: int,
) -> np.ndarray:
    output = np.full(
        (len(selected_order), vocabulary_size),
        -1.0e6,
        dtype=np.float32,
    )
    for query_index, ordered in enumerate(selected_order):
        for rank, key_id in enumerate(ordered):
            output[query_index, key_id] = float(len(ordered) - rank)
    return output


def evaluate_key_scores(
    pool: DensePool,
    document_keys: np.ndarray,
    scores: np.ndarray,
    *,
    groups: int,
    keys_per_group: int,
    read_ratio: float,
) -> dict[str, float]:
    postings, df = build_group_postings(document_keys, document_probes=1)
    flat_postings = {
        flatten_key(group, key, keys_per_group): values
        for (group, key), values in postings.items()
    }
    budget = max(1, int(read_ratio * len(pool.documents)))
    overlaps: dict[int, list[float]] = {10: [], 100: [], 256: []}
    reads = []
    unions = []
    for query_index in range(len(pool.queries)):
        order = np.argsort(-scores[query_index], kind='stable')
        candidates: set[int] = set()
        read_count = 0
        for key_id in order.tolist():
            posting = flat_postings.get(int(key_id))
            if posting is None or read_count + len(posting) > budget:
                continue
            candidates.update(int(value) for value in posting.tolist())
            read_count += len(posting)
            if read_count >= budget:
                break
        indices = np.asarray(sorted(candidates), dtype=np.int32)
        if len(indices):
            dense_scores = pool.documents[indices] @ pool.queries[query_index]
            ranking = indices[
                np.argsort(-dense_scores, kind='stable')[:256]
            ].tolist()
        else:
            ranking = []
        dense = pool.dense_top256[query_index].tolist()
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
    }


def improves(current: Mapping[str, float], baseline: Mapping[str, float]) -> bool:
    return (
        current['dense_overlap_at_100'] > baseline['dense_overlap_at_100']
        and current['dense_overlap_at_256'] > baseline['dense_overlap_at_256']
        and current['posting_read_ratio'] <= 0.15 + 1.0e-6
    )


def selection_score(row: Mapping[str, float]) -> float:
    return min(
        row['dense_overlap_at_100'] / 0.95,
        row['dense_overlap_at_256'] / 0.90,
    )


def write_metric(path: Path, row: Mapping[str, Any]) -> None:
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(row), sort_keys=True) + '\n')


def render(summary: Mapping[str, Any]) -> str:
    lines = [
        '# M1600 Balanced Query Router Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Surface | O@10 | O@100 | O@256 | Reads | Union |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name in ('base', 'teacher', 'selected'):
        row = summary[name]
        lines.append(
            f'| {name} | {row["dense_overlap_at_10"]:.6f} | '
            f'{row["dense_overlap_at_100"]:.6f} | '
            f'{row["dense_overlap_at_256"]:.6f} | '
            f'{row["posting_read_ratio"]:.6f}x | '
            f'{row["candidate_union_ratio"]:.6f} |'
        )
    lines.extend(
        [
            '',
            f"Selected trained checkpoint: `{summary['selected_trained_checkpoint']}`.",
            f"Selected step: `{summary['selected_step']}`.",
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
    config = RouterConfig(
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
    device = resolve_device(args.device)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_pool = load_pool(args.train_cache)
    validation_pool = load_pool(args.validation_cache)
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
    log('building qrels-free dense-neighborhood key teachers')
    train_probability, train_selected, _train_order = build_teacher_targets(
        train_pool,
        train_document_keys,
        groups=source.groups,
        keys_per_group=source.keys_per_group,
        read_ratio=args.read_ratio,
    )
    _validation_probability, validation_selected, validation_order = (
        build_teacher_targets(
            validation_pool,
            validation_document_keys,
            groups=source.groups,
            keys_per_group=source.keys_per_group,
            read_ratio=args.read_ratio,
        )
    )
    router = QueryKeyRouter(source, rank=args.router_rank).to(device)
    base = evaluate_key_scores(
        validation_pool,
        validation_document_keys,
        query_scores(router, validation_pool.queries, device=device),
        groups=source.groups,
        keys_per_group=source.keys_per_group,
        read_ratio=args.read_ratio,
    )
    teacher = evaluate_key_scores(
        validation_pool,
        validation_document_keys,
        teacher_scores(
            validation_order,
            source.groups * source.keys_per_group,
        ),
        groups=source.groups,
        keys_per_group=source.keys_per_group,
        read_ratio=args.read_ratio,
    )
    log(
        f"base o100={base['dense_overlap_at_100']:.6f} "
        f"o256={base['dense_overlap_at_256']:.6f}; teacher o100="
        f"{teacher['dense_overlap_at_100']:.6f} o256="
        f"{teacher['dense_overlap_at_256']:.6f}"
    )
    teacher_pass = (
        teacher['dense_overlap_at_100'] >= 0.95
        and teacher['dense_overlap_at_256'] >= 0.90
    )
    metrics_path = args.output_dir / 'metrics.jsonl'
    best = base
    best_step = 0
    selected_trained = False
    if teacher_pass:
        clearml_task = init_clearml(args)
        optimizer = torch.optim.AdamW(
            [parameter for parameter in router.parameters() if parameter.requires_grad],
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        rng = np.random.default_rng(args.seed)
        start = time.monotonic()
        router.train()
        for step in range(1, args.max_steps + 1):
            indices = rng.integers(
                0,
                len(train_pool.queries),
                size=args.batch_size,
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
                positive_keys=args.positive_keys,
                hard_negatives=args.hard_negatives,
                student_temperature=args.student_temperature,
                lambda_pair=args.lambda_pair,
                lambda_residual=args.lambda_residual,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % 10 == 0:
                row = {
                    'step': step,
                    'elapsed_seconds': time.monotonic() - start,
                    **diagnostics,
                }
                write_metric(metrics_path, row)
                log(
                    f"step={step} loss={diagnostics['loss']:.6f} "
                    f"listwise={diagnostics['listwise']:.6f} "
                    f"pair={diagnostics['pair']:.6f}"
                )
                if clearml_task is not None:
                    logger = clearml_task.get_logger()
                    for name, value in diagnostics.items():
                        logger.report_scalar('train', name, value, iteration=step)
            if step % args.eval_every != 0 and step != args.max_steps:
                continue
            current = evaluate_key_scores(
                validation_pool,
                validation_document_keys,
                query_scores(router, validation_pool.queries, device=device),
                groups=source.groups,
                keys_per_group=source.keys_per_group,
                read_ratio=args.read_ratio,
            )
            write_metric(metrics_path, {'step': step, 'validation': current})
            log(
                f"validation step={step} o100="
                f"{current['dense_overlap_at_100']:.6f} o256="
                f"{current['dense_overlap_at_256']:.6f}"
            )
            if improves(current, base) and (
                not selected_trained
                or selection_score(current) > selection_score(best)
            ):
                best = current
                best_step = step
                selected_trained = True
                torch.save(
                    {
                        'schema': ROUTER_SCHEMA,
                        'step': step,
                        'config': asdict(config),
                        'source_checkpoint': str(args.codebook_checkpoint),
                        'router': {
                            key: value
                            for key, value in router.state_dict().items()
                            if not key.startswith('source.')
                        },
                        'validation': current,
                    },
                    args.output_dir / 'checkpoint-selected.pt',
                )
        if clearml_task is not None:
            clearml_task.close()
    gate = {
        'teacher_dense_equivalence': teacher_pass,
        'selected_trained_checkpoint': selected_trained,
        'trained_improves_both': selected_trained,
        'trained_dense_equivalence': (
            best['dense_overlap_at_100'] >= 0.95
            and best['dense_overlap_at_256'] >= 0.90
        ),
    }
    if not teacher_pass:
        decision = 'stop_query_teacher'
    elif gate['trained_dense_equivalence']:
        decision = 'authorize_m1600b_cross_corpus'
    elif selected_trained:
        decision = 'hold_router_signal_no_promotion'
    else:
        decision = 'stop_balanced_query_router'
    summary = {
        'schema': ROUTER_SCHEMA,
        'decision': decision,
        'config': asdict(config),
        'base': base,
        'teacher': teacher,
        'selected': best,
        'selected_step': best_step,
        'selected_trained_checkpoint': selected_trained,
        'teacher_selected_keys_mean': float(validation_selected.sum(1).mean()),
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
