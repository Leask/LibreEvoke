#!/usr/bin/env python3
"""Train and audit the M1610A hierarchical path-aligned posting source."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from research_sae_m1540_latent_terms_reproduction import init_clearml
from train_m1600_balanced_discrete_posting import (
    DensePool,
    overlap_indices,
    resolve_device,
)


SCHEMA = 'm1610_hierarchical_path_source_v1'


@dataclass(frozen=True)
class PathConfig:
    seed: int
    depth: int
    branching: int
    max_steps: int
    batch_size: int
    balance_batch: int
    learning_rate: float
    weight_decay: float
    logit_scale: float
    margin: float
    lambda_symmetric: float
    lambda_margin: float
    lambda_balance: float
    positive_window: int
    negative_start: int
    eval_every: int
    query_beam: int
    read_ratios: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-cache', type=Path, required=True)
    parser.add_argument('--validation-cache', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1610)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--branching', type=int, default=8)
    parser.add_argument('--max-steps', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--balance-batch', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--logit-scale', type=float, default=12.0)
    parser.add_argument('--margin', type=float, default=0.25)
    parser.add_argument('--lambda-symmetric', type=float, default=0.50)
    parser.add_argument('--lambda-margin', type=float, default=1.00)
    parser.add_argument('--lambda-balance', type=float, default=0.25)
    parser.add_argument('--positive-window', type=int, default=32)
    parser.add_argument('--negative-start', type=int, default=128)
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--query-beam', type=int, default=256)
    parser.add_argument('--read-ratios', default='0.075,0.15')
    parser.add_argument('--kmeans-samples', type=int, default=20000)
    parser.add_argument('--kmeans-steps', type=int, default=5)
    parser.add_argument('--clearml-project', default='II42/M1610')
    parser.add_argument('--clearml-task', default='m1610a-hierarchical-path')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1610a] {message}', flush=True)


def parse_read_ratios(raw: str) -> tuple[float, ...]:
    values = tuple(
        float(value.strip()) for value in raw.split(',') if value.strip()
    )
    if not values or any(value <= 0.0 or value > 0.30 for value in values):
        raise ValueError('read ratios must be in (0, 0.30]')
    return values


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


def balanced_assignment(scores: torch.Tensor) -> torch.Tensor:
    """Assign rows to columns while keeping child sizes within one item."""
    if scores.ndim != 2 or scores.shape[1] <= 1:
        raise ValueError('scores must be a row-by-child matrix')
    rows, children = scores.shape
    base, remainder = divmod(rows, children)
    capacity = [base + int(child < remainder) for child in range(children)]
    preferences = scores.argsort(dim=1, descending=True).cpu().numpy()
    top_two = scores.topk(min(2, children), dim=1).values
    if children > 1:
        confidence = top_two[:, 0] - top_two[:, 1]
    else:  # pragma: no cover - guarded above.
        confidence = top_two[:, 0]
    order = confidence.argsort(descending=True).cpu().numpy()
    assigned = np.full(rows, -1, dtype=np.int64)
    for row in order.tolist():
        for child in preferences[row].tolist():
            if capacity[child] <= 0:
                continue
            assigned[row] = child
            capacity[child] -= 1
            break
    if np.any(assigned < 0):
        raise RuntimeError('balanced assignment left rows unassigned')
    return torch.from_numpy(assigned).to(scores.device)


class HierarchicalPathIndexer(nn.Module):
    """A shared conditional tree for query and document posting paths."""

    def __init__(
        self,
        dimension: int,
        *,
        depth: int,
        branching: int,
        logit_scale: float,
    ) -> None:
        super().__init__()
        if depth <= 0 or branching <= 1:
            raise ValueError('invalid tree shape')
        self.dimension = dimension
        self.depth = depth
        self.branching = branching
        self.logit_scale = logit_scale
        self.weights = nn.ParameterList(
            nn.Parameter(
                torch.empty(branching ** level, branching, dimension)
            )
            for level in range(depth)
        )
        self.biases = nn.ParameterList(
            nn.Parameter(torch.zeros(branching ** level, branching))
            for level in range(depth)
        )
        for weight in self.weights:
            nn.init.normal_(weight, std=dimension ** -0.5)

    @property
    def leaves(self) -> int:
        return self.branching ** self.depth

    def level_logits(
        self,
        vectors: torch.Tensor,
        level: int,
        parents: torch.Tensor,
    ) -> torch.Tensor:
        normalized_vectors = functional.normalize(vectors.float(), dim=-1)
        weights = functional.normalize(self.weights[level], dim=-1)
        selected = weights[parents]
        logits = torch.einsum('bd,bkd->bk', normalized_vectors, selected)
        return self.logit_scale * logits + self.biases[level][parents]

    @torch.no_grad()
    def greedy_paths(self, vectors: torch.Tensor) -> torch.Tensor:
        parents = torch.zeros(
            len(vectors),
            dtype=torch.long,
            device=vectors.device,
        )
        path = []
        for level in range(self.depth):
            child = self.level_logits(vectors, level, parents).argmax(dim=-1)
            path.append(child)
            parents = parents * self.branching + child
        return torch.stack(path, dim=1)

    def target_logits(
        self,
        vectors: torch.Tensor,
        target_paths: torch.Tensor,
    ) -> torch.Tensor:
        if target_paths.shape != (len(vectors), self.depth):
            raise ValueError('target path shape mismatch')
        parents = torch.zeros(
            len(vectors),
            dtype=torch.long,
            device=vectors.device,
        )
        output = []
        for level in range(self.depth):
            output.append(self.level_logits(vectors, level, parents))
            parents = parents * self.branching + target_paths[:, level]
        return torch.stack(output, dim=1)

    def path_log_probability(
        self,
        vectors: torch.Tensor,
        target_paths: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.target_logits(vectors, target_paths)
        log_probability = functional.log_softmax(logits, dim=-1)
        selected = log_probability.gather(
            -1,
            target_paths.unsqueeze(-1),
        ).squeeze(-1)
        return selected.sum(dim=-1)

    @torch.no_grad()
    def beam_leaves(
        self,
        vectors: torch.Tensor,
        beam_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if beam_size <= 0:
            raise ValueError('beam size must be positive')
        beam_size = min(beam_size, self.leaves)
        batch = len(vectors)
        nodes = torch.zeros((batch, 1), dtype=torch.long, device=vectors.device)
        scores = torch.zeros((batch, 1), device=vectors.device)
        for level in range(self.depth):
            width = nodes.shape[1]
            expanded_vectors = vectors[:, None, :].expand(
                -1,
                width,
                -1,
            ).reshape(batch * width, -1)
            logits = self.level_logits(
                expanded_vectors,
                level,
                nodes.reshape(-1),
            ).reshape(batch, width, self.branching)
            candidate_scores = scores[:, :, None] + functional.log_softmax(
                logits,
                dim=-1,
            )
            candidate_nodes = (
                nodes[:, :, None] * self.branching
                + torch.arange(self.branching, device=vectors.device)
            )
            candidate_scores = candidate_scores.reshape(batch, -1)
            candidate_nodes = candidate_nodes.expand(batch, -1, -1).reshape(
                batch,
                -1,
            )
            keep = min(beam_size, candidate_scores.shape[1])
            scores, indices = candidate_scores.topk(keep, dim=-1)
            nodes = candidate_nodes.gather(1, indices)
        return nodes, scores

    @torch.no_grad()
    def initialize_tree(
        self,
        documents: torch.Tensor,
        *,
        samples: int,
        steps: int,
        seed: int,
    ) -> None:
        generator = torch.Generator(device=documents.device).manual_seed(seed)
        if len(documents) > samples:
            selected = torch.randperm(
                len(documents),
                generator=generator,
                device=documents.device,
            )[:samples]
            values = documents[selected]
        else:
            values = documents
        values = functional.normalize(values.float(), dim=-1)
        parents = torch.zeros(
            len(values),
            dtype=torch.long,
            device=values.device,
        )
        global_pool = values
        for level in range(self.depth):
            next_parents = torch.empty_like(parents)
            for node in range(self.branching ** level):
                mask = parents == node
                node_indices = mask.nonzero(as_tuple=False).squeeze(-1)
                node_values = values[node_indices]
                if not len(node_values):
                    draw = torch.randint(
                        len(global_pool),
                        (self.branching,),
                        generator=generator,
                        device=values.device,
                    )
                    centroids = global_pool[draw].clone()
                    self.weights[level][node].copy_(centroids)
                    continue
                draw = torch.randint(
                    len(node_values),
                    (self.branching,),
                    generator=generator,
                    device=values.device,
                )
                centroids = node_values[draw].clone()
                for _step in range(steps):
                    scores = node_values @ functional.normalize(
                        centroids,
                        dim=-1,
                    ).T
                    assignment = balanced_assignment(scores)
                    totals = torch.zeros_like(centroids)
                    counts = torch.zeros(
                        self.branching,
                        device=values.device,
                    )
                    totals.index_add_(0, assignment, node_values)
                    counts.index_add_(
                        0,
                        assignment,
                        torch.ones_like(assignment, dtype=torch.float32),
                    )
                    centroids = totals / counts.clamp_min(1.0)[:, None]
                    centroids = functional.normalize(centroids, dim=-1)
                self.weights[level][node].copy_(centroids)
                final_scores = node_values @ centroids.T
                assignment = balanced_assignment(final_scores)
                next_parents[node_indices] = node * self.branching + assignment
            parents = next_parents


def path_to_leaf(paths: np.ndarray, branching: int) -> np.ndarray:
    if paths.ndim != 2:
        raise ValueError('paths must have rank two')
    output = np.zeros(len(paths), dtype=np.int64)
    for level in range(paths.shape[1]):
        output = output * branching + paths[:, level]
    return output


@torch.no_grad()
def encode_document_leaves(
    model: HierarchicalPathIndexer,
    documents: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    output = []
    for start in range(0, len(documents), batch_size):
        values = torch.from_numpy(documents[start:start + batch_size]).to(device)
        paths = model.greedy_paths(values).cpu().numpy()
        output.append(path_to_leaf(paths, model.branching))
    return np.concatenate(output)


@torch.no_grad()
def encode_query_leaves(
    model: HierarchicalPathIndexer,
    queries: np.ndarray,
    *,
    device: torch.device,
    beam_size: int,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    leaves = []
    scores = []
    for start in range(0, len(queries), batch_size):
        values = torch.from_numpy(queries[start:start + batch_size]).to(device)
        batch_leaves, batch_scores = model.beam_leaves(values, beam_size)
        leaves.append(batch_leaves.cpu().numpy().astype(np.int32))
        scores.append(batch_scores.cpu().numpy().astype(np.float32))
    return np.concatenate(leaves), np.concatenate(scores)


def build_postings(
    document_leaves: np.ndarray,
    *,
    leaf_count: int,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    postings: dict[int, list[int]] = defaultdict(list)
    for document_index, leaf in enumerate(document_leaves.tolist()):
        postings[int(leaf)].append(document_index)
    frozen = {
        leaf: np.asarray(documents, dtype=np.int32)
        for leaf, documents in postings.items()
    }
    df = np.zeros(leaf_count, dtype=np.int64)
    for leaf, documents in frozen.items():
        df[leaf] = len(documents)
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


def evaluate_source(
    model: HierarchicalPathIndexer,
    pool: DensePool,
    *,
    device: torch.device,
    read_ratios: tuple[float, ...],
    beam_size: int,
) -> dict[str, dict[str, float]]:
    model.eval()
    document_leaves = encode_document_leaves(
        model,
        pool.documents,
        device=device,
    )
    query_leaves, _query_scores = encode_query_leaves(
        model,
        pool.queries,
        device=device,
        beam_size=beam_size,
    )
    postings, df = build_postings(
        document_leaves,
        leaf_count=model.leaves,
    )
    output = {}
    for read_ratio in read_ratios:
        budget = max(1, int(read_ratio * len(pool.documents)))
        overlaps: dict[int, list[float]] = {10: [], 100: [], 256: []}
        reads = []
        unions = []
        for query_index, leaves in enumerate(query_leaves):
            candidates: set[int] = set()
            read_count = 0
            for leaf in leaves.tolist():
                posting = postings.get(int(leaf))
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
        ratio = df / len(pool.documents)
        output[f'{read_ratio:.3f}'] = {
            'dense_overlap_at_10': statistics.fmean(overlaps[10]),
            'dense_overlap_at_100': statistics.fmean(overlaps[100]),
            'dense_overlap_at_256': statistics.fmean(overlaps[256]),
            'posting_read_ratio': statistics.fmean(reads),
            'candidate_union_ratio': statistics.fmean(unions),
            'max_df_ratio': float(ratio.max()),
            'p99_df_ratio': float(np.percentile(ratio, 99)),
            'active_leaves': float(np.count_nonzero(df)),
        }
    return output


def oracle_query(
    postings: dict[int, np.ndarray],
    document_leaves: np.ndarray,
    dense_top: np.ndarray,
    *,
    budget: int,
) -> tuple[set[int], int]:
    head = set(int(value) for value in dense_top[:100])
    tail = set(int(value) for value in dense_top[100:256])
    remaining = set(int(document_leaves[int(value)]) for value in dense_top)
    candidates: set[int] = set()
    reads = 0
    while remaining:
        best_leaf = None
        best_utility = 0.0
        for leaf in remaining:
            posting = postings.get(leaf)
            if posting is None or reads + len(posting) > budget:
                continue
            values = set(int(value) for value in posting.tolist())
            gain = 10 * len((values & head) - candidates)
            gain += len((values & tail) - candidates)
            utility = gain / max(len(posting), 1)
            if utility > best_utility:
                best_leaf = leaf
                best_utility = utility
        if best_leaf is None or best_utility <= 0.0:
            break
        posting = postings[best_leaf]
        candidates.update(int(value) for value in posting.tolist())
        reads += len(posting)
        remaining.remove(best_leaf)
    return candidates, reads


def evaluate_oracle(
    model: HierarchicalPathIndexer,
    pool: DensePool,
    *,
    device: torch.device,
    read_ratio: float,
) -> dict[str, float]:
    document_leaves = encode_document_leaves(
        model,
        pool.documents,
        device=device,
    )
    postings, df = build_postings(
        document_leaves,
        leaf_count=model.leaves,
    )
    budget = max(1, int(read_ratio * len(pool.documents)))
    overlaps: dict[int, list[float]] = {10: [], 100: [], 256: []}
    reads = []
    unions = []
    for query_index, dense_top in enumerate(pool.dense_top256):
        candidates, read_count = oracle_query(
            postings,
            document_leaves,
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
        unions.append(len(candidates) / len(pool.documents))
    ratio = df / len(pool.documents)
    return {
        'dense_overlap_at_10': statistics.fmean(overlaps[10]),
        'dense_overlap_at_100': statistics.fmean(overlaps[100]),
        'dense_overlap_at_256': statistics.fmean(overlaps[256]),
        'posting_read_ratio': statistics.fmean(reads),
        'candidate_union_ratio': statistics.fmean(unions),
        'max_df_ratio': float(ratio.max()),
    }


def conditional_balance_loss(
    model: HierarchicalPathIndexer,
    documents: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        paths = model.greedy_paths(documents)
    parents = torch.zeros(
        len(documents),
        dtype=torch.long,
        device=documents.device,
    )
    uniform = 1.0 / model.branching
    losses = []
    for level in range(model.depth):
        logits = model.level_logits(documents, level, parents)
        probabilities = functional.softmax(logits, dim=-1)
        for parent in parents.unique().tolist():
            marginal = probabilities[parents == parent].mean(dim=0)
            losses.append(((marginal - uniform) ** 2).mean())
        parents = parents * model.branching + paths[:, level]
    return torch.stack(losses).mean() * model.branching


def training_loss(
    model: HierarchicalPathIndexer,
    queries: torch.Tensor,
    positives: torch.Tensor,
    negatives: torch.Tensor,
    balance_documents: torch.Tensor,
    *,
    config: PathConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    with torch.no_grad():
        positive_paths = model.greedy_paths(positives)
        negative_paths = model.greedy_paths(negatives)
        query_paths = model.greedy_paths(queries)
    positive_logp = model.path_log_probability(queries, positive_paths)
    negative_logp = model.path_log_probability(queries, negative_paths)
    symmetric_logp = model.path_log_probability(positives, query_paths)
    query_loss = -(positive_logp / model.depth).mean()
    symmetric = -(symmetric_logp / model.depth).mean()
    margin = functional.softplus(
        config.margin
        - positive_logp / model.depth
        + negative_logp / model.depth
    ).mean()
    balance = conditional_balance_loss(model, balance_documents)
    total = (
        query_loss
        + config.lambda_symmetric * symmetric
        + config.lambda_margin * margin
        + config.lambda_balance * balance
    )
    diagnostics = {
        'loss': float(total.detach()),
        'query_path': float(query_loss.detach()),
        'symmetric_path': float(symmetric.detach()),
        'margin': float(margin.detach()),
        'balance': float(balance.detach()),
        'positive_path_logp': float(
            (positive_logp / model.depth).mean().detach()
        ),
        'negative_path_logp': float(
            (negative_logp / model.depth).mean().detach()
        ),
    }
    return total, diagnostics


def checkpoint_score(
    metrics: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]],
    target_ratio: str,
) -> tuple[float, float, float]:
    row = metrics[target_ratio]
    base = baseline[target_ratio]
    return (
        min(
            row['dense_overlap_at_100'] - base['dense_overlap_at_100'],
            row['dense_overlap_at_256'] - base['dense_overlap_at_256'],
        ),
        row['dense_overlap_at_100'],
        row['dense_overlap_at_256'],
    )


def save_checkpoint(
    path: Path,
    model: HierarchicalPathIndexer,
    *,
    step: int,
    config: PathConfig,
    validation: dict[str, dict[str, float]],
) -> None:
    torch.save(
        {
            'schema': SCHEMA,
            'step': step,
            'config': asdict(config),
            'dimension': model.dimension,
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
        '# M1610A Hierarchical Path Source Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '## Heldout Deterministic Source',
        '',
        '| Checkpoint | Read cap | O@10 | O@100 | O@256 | Reads | Max DF |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name in ('initial', 'selected', 'final'):
        for ratio, row in summary[name].items():
            lines.append(
                f'| {name} | {ratio}x | '
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{row['posting_read_ratio']:.6f}x | "
                f"{row['max_df_ratio']:.6f} |"
            )
    oracle = summary['oracle']
    lines.extend(
        [
            '',
            '## Source Oracle',
            '',
            f"- O@100: `{oracle['dense_overlap_at_100']:.6f}`",
            f"- O@256: `{oracle['dense_overlap_at_256']:.6f}`",
            f"- reads: `{oracle['posting_read_ratio']:.6f}x`",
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
    if args.depth <= 0 or args.branching <= 1:
        raise ValueError('invalid tree shape')
    if args.negative_start >= 256:
        raise ValueError('negative_start must be below 256')
    if args.positive_window <= 0 or args.positive_window > args.negative_start:
        raise ValueError('invalid positive window')
    return parse_read_ratios(args.read_ratios)


def main() -> int:
    args = parse_args()
    read_ratios = validate_args(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True)
    config = PathConfig(
        seed=args.seed,
        depth=args.depth,
        branching=args.branching,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        balance_batch=args.balance_batch,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        logit_scale=args.logit_scale,
        margin=args.margin,
        lambda_symmetric=args.lambda_symmetric,
        lambda_margin=args.lambda_margin,
        lambda_balance=args.lambda_balance,
        positive_window=args.positive_window,
        negative_start=args.negative_start,
        eval_every=args.eval_every,
        query_beam=args.query_beam,
        read_ratios=read_ratios,
    )
    (args.output_dir / 'config.json').write_text(
        json.dumps(asdict(config), indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    train_pool = load_pool(args.train_cache)
    validation_pool = load_pool(args.validation_cache)
    device = resolve_device(args.device)
    model = HierarchicalPathIndexer(
        train_pool.documents.shape[1],
        depth=args.depth,
        branching=args.branching,
        logit_scale=args.logit_scale,
    ).to(device)
    log('initializing balanced hierarchical source')
    model.initialize_tree(
        torch.from_numpy(train_pool.documents).to(device),
        samples=args.kmeans_samples,
        steps=args.kmeans_steps,
        seed=args.seed,
    )
    initial = evaluate_source(
        model,
        validation_pool,
        device=device,
        read_ratios=read_ratios,
        beam_size=args.query_beam,
    )
    oracle = evaluate_oracle(
        model,
        validation_pool,
        device=device,
        read_ratio=max(read_ratios),
    )
    save_checkpoint(
        args.output_dir / 'checkpoint-initial.pt',
        model,
        step=0,
        config=config,
        validation=initial,
    )
    target_ratio = f'{max(read_ratios):.3f}'
    best_step = 0
    best_validation = initial
    best_score = checkpoint_score(initial, initial, target_ratio)
    clearml_task = init_clearml(args)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    rng = np.random.default_rng(args.seed)
    metrics_path = args.output_dir / 'metrics.jsonl'
    start_time = time.monotonic()
    for step in range(1, args.max_steps + 1):
        query_indices = rng.integers(
            0,
            len(train_pool.queries),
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
        positive_indices = train_pool.dense_top256[
            query_indices,
            positive_positions,
        ]
        negative_indices = train_pool.dense_top256[
            query_indices,
            negative_positions,
        ]
        balance_indices = rng.integers(
            0,
            len(train_pool.documents),
            size=args.balance_batch,
        )
        queries = torch.from_numpy(train_pool.queries[query_indices]).to(device)
        positives = torch.from_numpy(
            train_pool.documents[positive_indices]
        ).to(device)
        negatives = torch.from_numpy(
            train_pool.documents[negative_indices]
        ).to(device)
        balance_documents = torch.from_numpy(
            train_pool.documents[balance_indices]
        ).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss, diagnostics = training_loss(
            model,
            queries,
            positives,
            negatives,
            balance_documents,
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
                f"path={diagnostics['query_path']:.6f} "
                f"margin={diagnostics['margin']:.6f}"
            )
        if step % args.eval_every == 0 or step == args.max_steps:
            validation = evaluate_source(
                model,
                validation_pool,
                device=device,
                read_ratios=read_ratios,
                beam_size=args.query_beam,
            )
            row['validation'] = validation
            score = checkpoint_score(validation, initial, target_ratio)
            target = validation[target_ratio]
            log(
                f"validation step={step} "
                f"o100={target['dense_overlap_at_100']:.6f} "
                f"o256={target['dense_overlap_at_256']:.6f}"
            )
            if score > best_score:
                best_score = score
                best_step = step
                best_validation = validation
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
    final = evaluate_source(
        model,
        validation_pool,
        device=device,
        read_ratios=read_ratios,
        beam_size=args.query_beam,
    )
    selected = best_validation
    base_row = initial[target_ratio]
    selected_row = selected[target_ratio]
    per_ratio_gate = {}
    for ratio in read_ratios:
        key = f'{ratio:.3f}'
        initial_row = initial[key]
        selected_ratio_row = selected[key]
        per_ratio_gate[key] = {
            'delta_o10': (
                selected_ratio_row['dense_overlap_at_10']
                - initial_row['dense_overlap_at_10']
            ),
            'delta_o100': (
                selected_ratio_row['dense_overlap_at_100']
                - initial_row['dense_overlap_at_100']
            ),
            'delta_o256': (
                selected_ratio_row['dense_overlap_at_256']
                - initial_row['dense_overlap_at_256']
            ),
            'read_delta': (
                selected_ratio_row['posting_read_ratio']
                - initial_row['posting_read_ratio']
            ),
        }
    gate = {
        'oracle_dense_equivalence': (
            oracle['dense_overlap_at_100'] >= 0.95
            and oracle['dense_overlap_at_256'] >= 0.90
        ),
        'selected_trained_checkpoint': best_step > 0,
        'delta_o100': (
            selected_row['dense_overlap_at_100']
            - base_row['dense_overlap_at_100']
        ),
        'delta_o256': (
            selected_row['dense_overlap_at_256']
            - base_row['dense_overlap_at_256']
        ),
        'delta_o10': (
            selected_row['dense_overlap_at_10']
            - base_row['dense_overlap_at_10']
        ),
        'max_df_pass': selected_row['max_df_ratio'] <= 0.05,
        'per_ratio': per_ratio_gate,
    }
    gate['deterministic_material_gain'] = (
        gate['selected_trained_checkpoint']
        and gate['max_df_pass']
        and all(
            row['delta_o100'] >= 0.01
            and row['delta_o256'] >= 0.005
            and row['delta_o10'] >= -0.001
            and abs(row['read_delta']) <= 0.005
            for row in per_ratio_gate.values()
        )
    )
    if not gate['oracle_dense_equivalence']:
        decision = 'stop_hierarchical_source_capacity'
    elif gate['deterministic_material_gain']:
        decision = 'authorize_exact_seed_replication'
    else:
        decision = 'stop_hierarchical_path_observability'
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': asdict(config),
        'data': {
            'train_queries': len(train_pool.queries),
            'train_documents': len(train_pool.documents),
            'validation_queries': len(validation_pool.queries),
            'validation_documents': len(validation_pool.documents),
        },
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
