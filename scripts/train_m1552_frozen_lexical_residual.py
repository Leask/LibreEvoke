#!/usr/bin/env python3
"""Train a qrels-free residual head over frozen dense-root embeddings."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


SCHEMA = 'm1552_frozen_lexical_residual_v1'
QUALITY_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


@dataclass
class ResidualDataset:
    name: str
    candidate_counts: np.ndarray
    candidate_doc_indices: np.ndarray
    dense_positions: np.ndarray
    doc_embeddings: np.ndarray
    doc_ids: np.ndarray
    query_embeddings: np.ndarray
    query_ids: np.ndarray
    teacher_order_positions: np.ndarray
    teacher_target_positions: np.ndarray
    qrels: dict[str, dict[str, float]]


@dataclass(frozen=True)
class Example:
    dataset: str
    query_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument(
        '--mode',
        choices=('dual_bilinear', 'shared_sparse', 'dual_sparse'),
        default='dual_bilinear',
    )
    parser.add_argument('--hidden-dims', type=int, default=64)
    parser.add_argument('--active-dims', type=int, default=32)
    parser.add_argument('--preserve-top-k', type=int, default=99)
    parser.add_argument('--train-candidates', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=3.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--temperature', type=float, default=0.07)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1552)
    parser.add_argument('--bounded-smoke', action='store_true')
    parser.add_argument('--clearml-project', default='II42/M1552')
    parser.add_argument('--clearml-task', default='m1552-frozen-residual')
    parser.add_argument('--no-clearml', action='store_true')
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def load_dataset(root: Path, name: str) -> ResidualDataset:
    dataset_root = root / name
    arrays = np.load(dataset_root / 'residual_teacher.npz', allow_pickle=False)
    qrels = json.loads(
        (dataset_root / 'evaluation_qrels.json').read_text(encoding='utf-8')
    )
    return ResidualDataset(
        name=name,
        candidate_counts=arrays['candidate_counts'],
        candidate_doc_indices=arrays['candidate_doc_indices'],
        dense_positions=arrays['dense_positions'],
        doc_embeddings=arrays['doc_embeddings'],
        doc_ids=arrays['doc_ids'],
        query_embeddings=arrays['query_embeddings'],
        query_ids=arrays['query_ids'],
        teacher_order_positions=arrays['teacher_order_positions'],
        teacher_target_positions=arrays['teacher_target_positions'],
        qrels=qrels,
    )


class ResidualHead(nn.Module):
    def __init__(
        self,
        *,
        dimensions: int,
        hidden_dims: int,
        active_dims: int,
        mode: str,
        temperature: float,
    ) -> None:
        super().__init__()
        self.active_dims = active_dims
        self.mode = mode
        self.temperature = temperature
        if mode == 'shared_sparse':
            self.query_projection = nn.Linear(dimensions, hidden_dims)
            self.doc_projection = self.query_projection
        else:
            self.query_projection = nn.Linear(
                dimensions,
                hidden_dims,
                bias=mode != 'dual_bilinear',
            )
            self.doc_projection = nn.Linear(
                dimensions,
                hidden_dims,
                bias=mode != 'dual_bilinear',
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.query_projection.weight)
        if self.query_projection.bias is not None:
            nn.init.constant_(self.query_projection.bias, 0.05)
        if self.doc_projection is not self.query_projection:
            nn.init.xavier_uniform_(self.doc_projection.weight)
            if self.doc_projection.bias is not None:
                nn.init.constant_(self.doc_projection.bias, 0.05)

    def activate(self, values: torch.Tensor) -> torch.Tensor:
        if self.mode == 'dual_bilinear':
            return F.normalize(values, dim=-1)
        values = F.relu(values)
        if 0 < self.active_dims < values.shape[-1]:
            indices = torch.topk(
                values,
                k=self.active_dims,
                dim=-1,
            ).indices
            mask = torch.zeros_like(values).scatter_(-1, indices, 1.0)
            values = values * mask
        return F.normalize(values, dim=-1, eps=1.0e-6)

    def forward(
        self,
        query_embeddings: torch.Tensor,
        doc_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        query = self.activate(self.query_projection(query_embeddings))
        docs = self.activate(self.doc_projection(doc_embeddings))
        scores = torch.einsum('bh,bch->bc', query, docs)
        return scores / self.temperature


def stable_validation(query_id: str) -> bool:
    digest = hashlib.sha256(query_id.encode('utf-8')).digest()
    return int.from_bytes(digest[:2], 'big') % 10 == 0


def split_examples(
    datasets: dict[str, ResidualDataset],
    *,
    holdout: str,
) -> tuple[list[Example], list[Example], list[Example]]:
    train = []
    validation = []
    test = []
    for name, dataset in datasets.items():
        for query_index, query_id in enumerate(dataset.query_ids.tolist()):
            example = Example(name, query_index)
            if name == holdout:
                test.append(example)
            elif stable_validation(str(query_id)):
                validation.append(example)
            else:
                train.append(example)
    if not validation:
        raise ValueError(f'{holdout}: validation split is empty')
    return train, validation, test


def tail_positions(
    dataset: ResidualDataset,
    query_index: int,
    preserve_top_k: int,
) -> np.ndarray:
    count = int(dataset.candidate_counts[query_index])
    head = set(
        int(value)
        for value in dataset.dense_positions[
            query_index, :preserve_top_k
        ].tolist()
    )
    return np.asarray(
        [position for position in range(count) if position not in head],
        dtype=np.int64,
    )


def sampled_tail_positions(
    dataset: ResidualDataset,
    query_index: int,
    *,
    preserve_top_k: int,
    size: int,
    rng: random.Random,
) -> tuple[np.ndarray, int]:
    tail = tail_positions(dataset, query_index, preserve_top_k)
    target = int(dataset.teacher_target_positions[query_index])
    selected = [target]
    seen = {target}
    sources = [*tail[:32].tolist(), *tail[-16:].tolist()]
    for position in sources:
        if position not in seen and len(selected) < size:
            selected.append(position)
            seen.add(position)
    remainder = [int(value) for value in tail.tolist() if value not in seen]
    rng.shuffle(remainder)
    selected.extend(remainder[:max(0, size - len(selected))])
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64), selected.index(target)


def batches(
    values: Sequence[Example],
    *,
    batch_size: int,
) -> Iterator[Sequence[Example]]:
    for offset in range(0, len(values), batch_size):
        yield values[offset:offset + batch_size]


def training_batch(
    examples: Sequence[Example],
    datasets: dict[str, ResidualDataset],
    *,
    args: argparse.Namespace,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    queries = []
    docs = []
    targets = []
    for example in examples:
        dataset = datasets[example.dataset]
        positions, target = sampled_tail_positions(
            dataset,
            example.query_index,
            preserve_top_k=args.preserve_top_k,
            size=args.train_candidates,
            rng=rng,
        )
        doc_indices = dataset.candidate_doc_indices[
            example.query_index, positions
        ]
        queries.append(dataset.query_embeddings[example.query_index])
        docs.append(dataset.doc_embeddings[doc_indices])
        targets.append(target)
    return (
        np.stack(queries).astype(np.float32),
        np.stack(docs).astype(np.float32),
        np.asarray(targets, dtype=np.int64),
    )


def complete_tail_batch(
    examples: Sequence[Example],
    datasets: dict[str, ResidualDataset],
    *,
    preserve_top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    positions_by_example = [
        tail_positions(
            datasets[example.dataset],
            example.query_index,
            preserve_top_k,
        )
        for example in examples
    ]
    sizes = {len(values) for values in positions_by_example}
    if len(sizes) != 1:
        raise ValueError(f'variable tail sizes are unsupported: {sizes}')
    queries = []
    docs = []
    targets = []
    for example, positions in zip(examples, positions_by_example, strict=True):
        dataset = datasets[example.dataset]
        target_position = int(
            dataset.teacher_target_positions[example.query_index]
        )
        target_matches = np.flatnonzero(positions == target_position)
        if len(target_matches) != 1:
            raise ValueError('teacher target is missing from tail')
        doc_indices = dataset.candidate_doc_indices[
            example.query_index, positions
        ]
        queries.append(dataset.query_embeddings[example.query_index])
        docs.append(dataset.doc_embeddings[doc_indices])
        targets.append(int(target_matches[0]))
    return (
        np.stack(queries).astype(np.float32),
        np.stack(docs).astype(np.float32),
        np.asarray(targets, dtype=np.int64),
        positions_by_example,
    )


def validation_metrics(
    model: ResidualHead,
    examples: Sequence[Example],
    datasets: dict[str, ResidualDataset],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[float, float]:
    losses = []
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for batch in batches(examples, batch_size=args.batch_size):
            queries, docs, targets, _ = complete_tail_batch(
                batch,
                datasets,
                preserve_top_k=args.preserve_top_k,
            )
            query_tensor = torch.from_numpy(queries).to(device)
            doc_tensor = torch.from_numpy(docs).to(device)
            target_tensor = torch.from_numpy(targets).to(device)
            scores = model(query_tensor, doc_tensor)
            loss = F.cross_entropy(scores, target_tensor)
            losses.append(float(loss.cpu()) * len(batch))
            correct += int((scores.argmax(dim=1) == target_tensor).sum().cpu())
            total += len(batch)
    return sum(losses) / total, correct / float(total)


def train_fold(
    datasets: dict[str, ResidualDataset],
    *,
    holdout: str,
    args: argparse.Namespace,
    device: torch.device,
    clearml_logger: Any | None,
) -> tuple[ResidualHead, dict[str, Any], list[Example]]:
    train, validation, test = split_examples(datasets, holdout=holdout)
    dimensions = datasets[holdout].query_embeddings.shape[1]
    model = ResidualHead(
        dimensions=dimensions,
        hidden_dims=args.hidden_dims,
        active_dims=args.active_dims,
        mode=args.mode,
        temperature=args.temperature,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    rng = random.Random(args.seed + sum(ord(char) for char in holdout))
    best_state = copy.deepcopy(model.state_dict())
    best_key = (-1.0, -math.inf)
    best_epoch = 0
    history = []
    stale = 0
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train)
        model.train()
        losses = []
        for batch in batches(train, batch_size=args.batch_size):
            queries, docs, targets = training_batch(
                batch,
                datasets,
                args=args,
                rng=rng,
            )
            query_tensor = torch.from_numpy(queries).to(device)
            doc_tensor = torch.from_numpy(docs).to(device)
            target_tensor = torch.from_numpy(targets).to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = model(query_tensor, doc_tensor)
            loss = F.cross_entropy(scores, target_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation_loss, validation_accuracy = validation_metrics(
            model,
            validation,
            datasets,
            args=args,
            device=device,
        )
        row = {
            'epoch': epoch,
            'train_loss': statistics.fmean(losses),
            'validation_loss': validation_loss,
            'validation_target_accuracy': validation_accuracy,
        }
        history.append(row)
        key = (validation_accuracy, -validation_loss)
        if key > best_key:
            best_key = key
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if clearml_logger is not None:
            for metric, value in row.items():
                if metric == 'epoch':
                    continue
                clearml_logger.report_scalar(
                    title=f'{holdout}/training',
                    series=metric,
                    value=float(value),
                    iteration=epoch,
                )
        print(
            f'[m1552] holdout={holdout} epoch={epoch} '
            f'train_loss={row["train_loss"]:.4f} '
            f'val_loss={validation_loss:.4f} '
            f'val_target={validation_accuracy:.4f}',
            flush=True,
        )
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, {
        'best_epoch': best_epoch,
        'best_validation_loss': -best_key[1],
        'best_validation_target_accuracy': best_key[0],
        'epochs_completed': len(history),
        'history': history,
        'train_examples': len(train),
        'validation_examples': len(validation),
    }, test


def dcg(relevance: Sequence[float]) -> float:
    return sum(
        (math.pow(2.0, value) - 1.0) / math.log2(rank + 1)
        for rank, value in enumerate(relevance, start=1)
    )


def quality_metrics(
    ranking: Sequence[str],
    qrels: dict[str, float],
    *,
    candidate_k: int,
) -> dict[str, float]:
    relevance = [qrels.get(doc_id, 0.0) for doc_id in ranking[:10]]
    ideal = dcg(sorted(qrels.values(), reverse=True)[:10])
    ndcg = dcg(relevance) / ideal if ideal > 0.0 else 0.0
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranking[:100], start=1):
        if doc_id in qrels:
            hits += 1
            precision_sum += hits / rank
    reciprocal = 0.0
    for rank, doc_id in enumerate(ranking[:20], start=1):
        if doc_id in qrels:
            reciprocal = 1.0 / rank
            break
    candidate_hits = sum(
        1 for doc_id in ranking[:candidate_k] if doc_id in qrels
    )
    relevant = max(1, len(qrels))
    return {
        'candidate_upper_bound': candidate_hits / relevant,
        'map_at_100': precision_sum / relevant,
        'mrr_at_20': reciprocal,
        'ndcg_at_10': ndcg,
        'recall_at_100': hits / relevant,
    }


def position_doc_ids(
    dataset: ResidualDataset,
    query_index: int,
    positions: Sequence[int],
) -> list[str]:
    global_indices = dataset.candidate_doc_indices[
        query_index, np.asarray(positions, dtype=np.int64)
    ]
    return [str(dataset.doc_ids[index]) for index in global_indices]


def mean_rows(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    return {
        key: statistics.fmean(row[key] for row in rows)
        for key in rows[0]
    }


def evaluate_fold(
    model: ResidualHead,
    test: Sequence[Example],
    datasets: dict[str, ResidualDataset],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    per_policy: dict[str, list[dict[str, float]]] = {
        'dense': [],
        'm1549_teacher': [],
        'residual_head': [],
    }
    model.eval()
    with torch.no_grad():
        for batch in batches(test, batch_size=args.batch_size):
            queries, docs, _, tail_by_example = complete_tail_batch(
                batch,
                datasets,
                preserve_top_k=args.preserve_top_k,
            )
            scores = model(
                torch.from_numpy(queries).to(device),
                torch.from_numpy(docs).to(device),
            ).cpu().numpy()
            for row_index, example in enumerate(batch):
                dataset = datasets[example.dataset]
                query_index = example.query_index
                count = int(dataset.candidate_counts[query_index])
                dense_positions = dataset.dense_positions[
                    query_index
                ]
                dense_positions = dense_positions[dense_positions >= 0]
                teacher_positions = dataset.teacher_order_positions[
                    query_index, :count
                ]
                tail = tail_by_example[row_index]
                predicted_tail = tail[
                    np.argsort(-scores[row_index], kind='mergesort')
                ]
                residual_positions = np.concatenate([
                    dense_positions[:args.preserve_top_k],
                    predicted_tail,
                ])
                rankings = {
                    'dense': position_doc_ids(
                        dataset,
                        query_index,
                        dense_positions,
                    ),
                    'm1549_teacher': position_doc_ids(
                        dataset,
                        query_index,
                        teacher_positions,
                    ),
                    'residual_head': position_doc_ids(
                        dataset,
                        query_index,
                        residual_positions,
                    ),
                }
                query_id = str(dataset.query_ids[query_index])
                qrels = dataset.qrels[query_id]
                teacher_target = int(
                    dataset.teacher_target_positions[query_index]
                )
                for policy, ranking in rankings.items():
                    metrics = quality_metrics(
                        ranking,
                        qrels,
                        candidate_k=(256 if policy == 'dense' else count),
                    )
                    metrics['dense_overlap_at_10'] = (
                        len(set(ranking[:10]) & set(rankings['dense'][:10]))
                        / 10.0
                    )
                    metrics['dense_head_retention_at_100'] = (
                        len(
                            set(ranking[:100])
                            & set(rankings['dense'][:args.preserve_top_k])
                        ) / float(args.preserve_top_k)
                    )
                    metrics['teacher_target_at_rank100'] = float(
                        policy == 'm1549_teacher'
                        or (
                            policy == 'residual_head'
                            and int(residual_positions[args.preserve_top_k])
                            == teacher_target
                        )
                    )
                    per_policy[policy].append(metrics)
    summary = {policy: mean_rows(rows) for policy, rows in per_policy.items()}
    dense = summary['dense']
    teacher = summary['m1549_teacher']
    residual = summary['residual_head']
    teacher_gain = teacher['recall_at_100'] - dense['recall_at_100']
    retention = None
    if teacher_gain > 1.0e-12:
        retention = (
            residual['recall_at_100'] - dense['recall_at_100']
        ) / teacher_gain
    residual['recall_gain_retention'] = retention
    residual['delta_vs_dense'] = {
        key: residual[key] - dense[key] for key in QUALITY_KEYS
    }
    teacher['delta_vs_dense'] = {
        key: teacher[key] - dense[key] for key in QUALITY_KEYS
    }
    return {
        'dataset': test[0].dataset,
        'query_count': len(test),
        'summary': summary,
    }


def macro_rows(folds: Sequence[dict[str, Any]], policy: str) -> dict[str, float]:
    rows = [fold['summary'][policy] for fold in folds]
    keys = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float))
        and value is not None
        and key != 'recall_gain_retention'
    ]
    return {
        key: statistics.fmean(float(row[key]) for row in rows)
        for key in keys
    }


def gate_result(
    folds: Sequence[dict[str, Any]],
    macro: dict[str, dict[str, float]],
    *,
    bounded_smoke: bool,
) -> dict[str, Any]:
    failures = []
    for fold in folds:
        dense = fold['summary']['dense']
        teacher = fold['summary']['m1549_teacher']
        residual = fold['summary']['residual_head']
        teacher_gain = teacher['recall_at_100'] - dense['recall_at_100']
        reasons = []
        if residual['dense_head_retention_at_100'] < 1.0 - 1.0e-12:
            reasons.append('dense_head')
        if residual['dense_overlap_at_10'] < 1.0 - 1.0e-12:
            reasons.append('dense_top10')
        if residual['ndcg_at_10'] < dense['ndcg_at_10'] - 1.0e-12:
            reasons.append('ndcg_harm')
        if residual['mrr_at_20'] < dense['mrr_at_20'] - 1.0e-12:
            reasons.append('mrr_harm')
        if teacher_gain >= 0.001:
            retention = residual.get('recall_gain_retention')
            if retention is None or retention < 0.50:
                reasons.append('row_recall_gain_retention')
        if residual['teacher_target_at_rank100'] < 0.10:
            reasons.append('target_recovery_below_signal_floor')
        if reasons:
            failures.append({'dataset': fold['dataset'], 'reasons': reasons})
    dense_recall = macro['dense']['recall_at_100']
    teacher_gain = macro['m1549_teacher']['recall_at_100'] - dense_recall
    residual_gain = macro['residual_head']['recall_at_100'] - dense_recall
    macro_retention = (
        residual_gain / teacher_gain if teacher_gain > 1.0e-12 else None
    )
    if not bounded_smoke and (
        macro_retention is None or macro_retention < 0.80
    ):
        failures.append({
            'dataset': 'macro',
            'reasons': ['macro_recall_gain_retention'],
        })
    return {
        'failures': failures,
        'macro_recall_gain_retention': macro_retention,
        'passed': not failures,
    }

def initialize_clearml(args: argparse.Namespace) -> Any | None:
    if args.no_clearml:
        return None
    try:
        from clearml import Task
    except ImportError:
        print('[m1552] clearml unavailable; continuing with local metrics')
        return None
    task = Task.init(
        project_name=args.clearml_project,
        task_name=args.clearml_task,
        reuse_last_task_id=False,
    )
    task.connect({
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    })
    return task


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M1552 Frozen Lexical Residual Head',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Holdout | Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
        'Target@100 | Gain kept |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for fold in payload['folds']:
        for policy in ('dense', 'm1549_teacher', 'residual_head'):
            row = fold['summary'][policy]
            retention = row.get('recall_gain_retention')
            retention_text = '-' if retention is None else f'{retention:.3f}'
            lines.append(
                f"| {fold['dataset']} | {policy} | "
                f"{row['ndcg_at_10']:.6f} | {row['map_at_100']:.6f} | "
                f"{row['recall_at_100']:.6f} | {row['mrr_at_20']:.6f} | "
                f"{row['teacher_target_at_rank100']:.6f} | "
                f"{retention_text} |"
            )
    lines.extend([
        '',
        '## Gate',
        '',
        f"- Passed: `{payload['gate']['passed']}`",
        f"- Macro Recall gain kept: "
        f"`{payload['gate']['macro_recall_gain_retention']}`",
        f"- Failures: `{payload['gate']['failures']}`",
    ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    if args.hidden_dims <= 0 or args.active_dims <= 0:
        raise ValueError('head dimensions must be positive')
    if args.train_candidates <= 1:
        raise ValueError('--train-candidates must exceed one')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    datasets = {
        name: load_dataset(args.data_root, name)
        for name in parse_csv(args.datasets)
    }
    dimensions = {data.query_embeddings.shape[1] for data in datasets.values()}
    if len(dimensions) != 1:
        raise ValueError(f'inconsistent embedding dimensions: {dimensions}')
    task = initialize_clearml(args)
    logger = task.get_logger() if task is not None else None
    started = time.monotonic()
    folds = []
    checkpoint_paths = []
    training = {}
    for holdout in datasets:
        model, training_row, test = train_fold(
            datasets,
            holdout=holdout,
            args=args,
            device=device,
            clearml_logger=logger,
        )
        checkpoint_path = args.output_dir / f'{holdout}.residual_head.pt'
        torch.save({
            'config': {
                'active_dims': args.active_dims,
                'dimensions': next(iter(dimensions)),
                'hidden_dims': args.hidden_dims,
                'mode': args.mode,
                'preserve_top_k': args.preserve_top_k,
                'temperature': args.temperature,
            },
            'holdout': holdout,
            'state_dict': model.state_dict(),
            'training': training_row,
        }, checkpoint_path)
        checkpoint_paths.append(str(checkpoint_path))
        training[holdout] = training_row
        folds.append(evaluate_fold(
            model,
            test,
            datasets,
            args=args,
            device=device,
        ))
    macro = {
        policy: macro_rows(folds, policy)
        for policy in ('dense', 'm1549_teacher', 'residual_head')
    }
    gate = gate_result(
        folds,
        macro,
        bounded_smoke=args.bounded_smoke,
    )
    if args.bounded_smoke:
        target_signal = macro['residual_head']['teacher_target_at_rank100']
        decision = (
            'continue_full_dual_bilinear_capacity'
            if target_signal >= 0.10
            else 'stop_dense_root_residual_no_smoke_signal'
        )
    elif args.mode == 'dual_bilinear' and gate['passed']:
        decision = 'authorize_sparse_shared_head'
    elif args.mode != 'dual_bilinear' and gate['passed']:
        decision = 'authorize_native_unified_residual_replay'
    else:
        decision = 'stop_residual_head_current_mode'
    payload = {
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'checkpoints': checkpoint_paths,
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'gate': gate,
        'macro': macro,
        'qrels_usage': 'evaluation_only_after_checkpoint_selection',
        'schema': SCHEMA,
        'training': training,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render_markdown(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('summary', artifact_object=payload)
        task.close()
    print(json.dumps({
        'decision': decision,
        'elapsed_seconds': payload['elapsed_seconds'],
        'gate': gate,
        'macro': macro,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
