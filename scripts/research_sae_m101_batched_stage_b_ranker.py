#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from research_sae_common import write_json
from research_sae_m80_trainable_dense_student import ranking_metrics
from research_sae_m98_stage_b_ranking_calibration import (
    RowFeatures,
    build_feature_rows,
)
from research_sae_m99_stage_b_candidate_residual import (
    DEFAULT_SCORE_CACHE,
    CandidateResidualRanker,
    ResidualRow,
    build_residual_rows,
    evaluate_residual_scores,
    group_residual_rows,
    load_payload,
    selection_score,
)


DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/m101-batched-stage-b-ranker-v0')
DEFAULT_M100_JSON = (
    Path('/home/huoju/leask/runs/m100-stage-b-robustness-sweep-v0')
    / 'm100_stage_b_robustness_sweep.json'
)


@dataclass(frozen=True)
class BatchedRows:
    row_ids: list[str]
    splits: list[str]
    families: list[str]
    labels: torch.Tensor
    bm25: torch.Tensor
    dense: torch.Tensor
    sae: torch.Tensor
    query_features: torch.Tensor
    candidate_features: torch.Tensor
    mask: torch.Tensor

    def to(self, device: torch.device) -> BatchedRows:
        return BatchedRows(
            row_ids=self.row_ids,
            splits=self.splits,
            families=self.families,
            labels=self.labels.to(device),
            bm25=self.bm25.to(device),
            dense=self.dense.to(device),
            sae=self.sae.to(device),
            query_features=self.query_features.to(device),
            candidate_features=self.candidate_features.to(device),
            mask=self.mask.to(device),
        )


class BatchedCandidateResidualRanker(nn.Module):
    def __init__(
        self,
        *,
        query_feature_dim: int,
        candidate_feature_dim: int,
        hidden_dim: int,
        residual_max: float,
    ) -> None:
        super().__init__()
        self.scale_head = nn.Sequential(
            nn.Linear(query_feature_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        self.cross_logit = nn.Parameter(torch.tensor(-2.0))
        self.residual_logit = nn.Parameter(torch.tensor(-1.5))
        self.residual = nn.Sequential(
            nn.Linear(candidate_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, max(8, hidden_dim // 2)),
            nn.GELU(),
            nn.Linear(max(8, hidden_dim // 2), 1),
        )
        self.residual_max = float(residual_max)

    def forward(self, batch: BatchedRows, indices: torch.Tensor) -> torch.Tensor:
        query_features = batch.query_features[indices]
        candidate_features = batch.candidate_features[indices]
        bm25 = batch.bm25[indices]
        sae = batch.sae[indices]
        raw_scale = self.scale_head(query_features).squeeze(-1)
        sae_scale = F.softplus(raw_scale) + 1.0e-4
        cross = torch.sigmoid(self.cross_logit)
        residual_weight = self.residual_max * torch.sigmoid(self.residual_logit)
        residual = torch.tanh(self.residual(candidate_features)).squeeze(-1)
        return (
            bm25
            + sae_scale[:, None] * sae
            + cross * bm25 * sae
            + residual_weight * residual
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M101 batched Stage-B candidate residual ranker.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--score-cache', type=Path, default=DEFAULT_SCORE_CACHE)
    parser.add_argument('--m100-json', type=Path, default=DEFAULT_M100_JSON)
    parser.add_argument('--epochs', type=int, default=220)
    parser.add_argument('--learning-rate', type=float, default=0.006)
    parser.add_argument('--hidden-dim', type=int, default=48)
    parser.add_argument('--residual-max', type=float, default=0.20)
    parser.add_argument('--qrel-weight', type=float, default=0.80)
    parser.add_argument('--teacher-weight', type=float, default=0.45)
    parser.add_argument('--pairwise-weight', type=float, default=0.35)
    parser.add_argument('--regularization-weight', type=float, default=0.015)
    parser.add_argument('--dense-teacher-weight', type=float, default=2.0)
    parser.add_argument('--family-penalty-weight', type=float, default=0.25)
    parser.add_argument('--broad-gap-weight', type=float, default=0.35)
    parser.add_argument('--broad-train-weight', type=float, default=1.25)
    parser.add_argument('--pairwise-negatives', type=int, default=32)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def choose_device(value: str) -> torch.device:
    if value != 'auto':
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def padded_batch(rows: Sequence[ResidualRow]) -> BatchedRows:
    max_candidates = max(row.base.labels.numel() for row in rows)
    candidate_dim = rows[0].candidate_features.shape[1]
    query_dim = rows[0].base.features.numel()
    count = len(rows)
    labels = torch.zeros((count, max_candidates), dtype=torch.float32)
    bm25 = torch.zeros_like(labels)
    dense = torch.zeros_like(labels)
    sae = torch.zeros_like(labels)
    mask = torch.zeros((count, max_candidates), dtype=torch.bool)
    candidate_features = torch.zeros(
        (count, max_candidates, candidate_dim),
        dtype=torch.float32,
    )
    query_features = torch.zeros((count, query_dim), dtype=torch.float32)
    row_ids = []
    splits = []
    families = []
    for index, row in enumerate(rows):
        size = row.base.labels.numel()
        row_ids.append(row.base.row_id)
        splits.append(row.base.split)
        families.append(row.base.family)
        labels[index, :size] = row.base.labels
        bm25[index, :size] = row.base.bm25
        dense[index, :size] = row.base.dense
        sae[index, :size] = row.base.sae
        mask[index, :size] = True
        candidate_features[index, :size] = row.candidate_features
        query_features[index] = row.base.features
    return BatchedRows(
        row_ids=row_ids,
        splits=splits,
        families=families,
        labels=labels,
        bm25=bm25,
        dense=dense,
        sae=sae,
        query_features=query_features,
        candidate_features=candidate_features,
        mask=mask,
    )


def split_indices(batch: BatchedRows, split: str) -> torch.Tensor:
    if split == 'eval':
        values = [i for i, value in enumerate(batch.splits) if value != 'train']
    else:
        values = [i for i, value in enumerate(batch.splits) if value == split]
    return torch.tensor(values, dtype=torch.long)


def masked_log_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(scores.masked_fill(~mask, -1.0e9), dim=1)


def qrel_targets(labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    target = labels.clamp_min(0.0) * mask.float()
    sums = target.sum(dim=1, keepdim=True)
    uniform = mask.float() / mask.sum(dim=1, keepdim=True).clamp_min(1)
    return torch.where(sums > 0.0, target / sums.clamp_min(1.0e-12), uniform)


def teacher_targets(
    bm25: torch.Tensor,
    dense: torch.Tensor,
    mask: torch.Tensor,
    dense_teacher_weight: float,
) -> torch.Tensor:
    teacher = bm25 + dense_teacher_weight * dense
    return torch.softmax(teacher.masked_fill(~mask, -1.0e9), dim=1)


def batched_pairwise_rank_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    teacher_scores: torch.Tensor,
    mask: torch.Tensor,
    *,
    max_negatives: int,
) -> torch.Tensor:
    positives = (labels > 0.0) & mask
    negatives = (~positives) & mask
    neg_teacher = teacher_scores.masked_fill(~negatives, -1.0e9)
    k = min(max_negatives, scores.shape[1])
    neg_values, neg_indices = torch.topk(neg_teacher, k=k, dim=1)
    neg_valid = neg_values > -1.0e8
    neg_scores = torch.gather(scores, 1, neg_indices)
    pairwise = F.softplus(0.05 - scores[:, :, None] + neg_scores[:, None, :])
    valid = positives[:, :, None] & neg_valid[:, None, :]
    summed = (pairwise * valid.float()).sum(dim=(1, 2))
    counts = valid.float().sum(dim=(1, 2))
    return torch.where(counts > 0.0, summed / counts.clamp_min(1.0), summed)


def row_weights(batch: BatchedRows, indices: torch.Tensor, broad_weight: float) -> torch.Tensor:
    values = [
        broad_weight if batch.families[int(index)] == 'broad_generated_query_surface' else 1.0
        for index in indices.cpu().tolist()
    ]
    return torch.tensor(values, dtype=torch.float32, device=indices.device)


def batched_train_loss(
    model: BatchedCandidateResidualRanker,
    batch: BatchedRows,
    indices: torch.Tensor,
    *,
    qrel_weight: float,
    teacher_weight: float,
    pairwise_weight: float,
    regularization_weight: float,
    dense_teacher_weight: float,
    broad_train_weight: float,
    pairwise_negatives: int,
) -> torch.Tensor:
    scores = model(batch, indices)
    labels = batch.labels[indices]
    bm25 = batch.bm25[indices]
    dense = batch.dense[indices]
    sae = batch.sae[indices]
    mask = batch.mask[indices]
    log_probs = masked_log_softmax(scores, mask)
    qtarget = qrel_targets(labels, mask)
    dtarget = teacher_targets(bm25, dense, mask, dense_teacher_weight)
    qloss = -(qtarget * log_probs).sum(dim=1)
    tloss = (dtarget * (torch.log(dtarget.clamp_min(1.0e-12)) - log_probs)).sum(dim=1)
    teacher_scores = bm25 + dense_teacher_weight * dense
    ploss = batched_pairwise_rank_loss(
        scores,
        labels,
        teacher_scores,
        mask,
        max_negatives=pairwise_negatives,
    )
    base_scores = bm25 + sae
    reg = ((scores - base_scores).square() * mask.float()).sum(dim=1)
    reg = reg / mask.float().sum(dim=1).clamp_min(1.0)
    weights = row_weights(batch, indices, broad_train_weight)
    loss = qrel_weight * qloss + teacher_weight * tloss
    loss = loss + pairwise_weight * ploss + regularization_weight * reg
    return (weights * loss).mean()


def metric_mean(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {
        key: sum(row.get(key, 0.0) for row in rows) / max(1, len(rows))
        for key in keys
    }


def evaluate_score_tensor(
    batch: BatchedRows,
    indices: torch.Tensor,
    scores: torch.Tensor,
) -> dict[str, Any]:
    metrics = []
    by_family: dict[str, list[dict[str, float]]] = defaultdict(list)
    cpu_indices = indices.cpu().tolist()
    scores = scores.detach().cpu()
    labels = batch.labels[indices].detach().cpu()
    masks = batch.mask[indices].detach().cpu()
    for offset, row_index in enumerate(cpu_indices):
        valid = masks[offset]
        metric = ranking_metrics(scores[offset][valid], labels[offset][valid])
        metrics.append(metric)
        by_family[batch.families[row_index]].append(metric)
    return {
        'summary': metric_mean(metrics),
        'by_family': {
            family: metric_mean(values)
            for family, values in sorted(by_family.items())
        },
    }


def fixed_scores(batch: BatchedRows, indices: torch.Tensor, run: str) -> torch.Tensor:
    bm25 = batch.bm25[indices]
    dense = batch.dense[indices]
    sae = batch.sae[indices]
    if run == 'bm25':
        return bm25
    if run == 'dense':
        return dense
    if run == 'sae':
        return sae
    if run.startswith('bm25_dense_w'):
        weight = float(run.removeprefix('bm25_dense_w'))
        return bm25 + weight * dense
    if run.startswith('bm25_sae_w'):
        weight = float(run.removeprefix('bm25_sae_w'))
        return bm25 + weight * sae
    raise ValueError(f'unknown fixed run: {run}')


def evaluate_all(
    batch: BatchedRows,
    model: BatchedCandidateResidualRanker,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for split in ['train', 'validation', 'holdout', 'eval']:
        indices = split_indices(batch, split).to(batch.labels.device)
        output[split] = {}
        for run in ['bm25', 'dense', 'bm25_dense_w2', 'bm25_sae_w2']:
            output[split][run] = evaluate_score_tensor(
                batch,
                indices,
                fixed_scores(batch, indices, run),
            )
        with torch.no_grad():
            output[split]['m101_batched_ranker'] = evaluate_score_tensor(
                batch,
                indices,
                model(batch, indices),
            )
    return output


def row_loop_scores(
    residual_rows: Sequence[ResidualRow],
    state: dict[str, Any],
    *,
    hidden_dim: int,
    residual_max: float,
) -> list[torch.Tensor]:
    model = CandidateResidualRanker(
        query_feature_dim=len(residual_rows[0].base.features),
        candidate_feature_dim=residual_rows[0].candidate_features.shape[1],
        hidden_dim=hidden_dim,
        residual_max=residual_max,
    )
    tensor_state = {
        key: torch.tensor(value, dtype=torch.float32)
        for key, value in state.items()
    }
    model.load_state_dict(tensor_state)
    model.eval()
    with torch.no_grad():
        return model.score_many(residual_rows)


def parity_report(
    residual_rows: Sequence[ResidualRow],
    batch: BatchedRows,
    state: dict[str, Any],
    *,
    hidden_dim: int,
    residual_max: float,
    top_k: int,
) -> dict[str, Any]:
    row_scores = row_loop_scores(
        residual_rows,
        state,
        hidden_dim=hidden_dim,
        residual_max=residual_max,
    )
    model = BatchedCandidateResidualRanker(
        query_feature_dim=batch.query_features.shape[1],
        candidate_feature_dim=batch.candidate_features.shape[2],
        hidden_dim=hidden_dim,
        residual_max=residual_max,
    )
    model.load_state_dict({
        key: torch.tensor(value, dtype=torch.float32)
        for key, value in state.items()
    })
    model.eval()
    indices = torch.arange(len(residual_rows), dtype=torch.long)
    with torch.no_grad():
        batch_scores = model(batch, indices)
    max_abs_delta = 0.0
    top_mismatches = 0
    for index, row_score in enumerate(row_scores):
        size = row_score.numel()
        current = batch_scores[index, :size].detach().cpu()
        delta = torch.max(torch.abs(current - row_score.detach().cpu())).item()
        max_abs_delta = max(max_abs_delta, float(delta))
        row_top = torch.argsort(row_score, descending=True)[: min(top_k, size)]
        batch_top = torch.argsort(current, descending=True)[: min(top_k, size)]
        if not torch.equal(row_top, batch_top):
            top_mismatches += 1
    return {
        'rows': len(residual_rows),
        'top_k': top_k,
        'max_abs_delta': max_abs_delta,
        'top_k_mismatches': top_mismatches,
    }


def load_best_m100_state(path: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not path.exists():
        return None, None
    payload = json.loads(path.read_text(encoding='utf-8'))
    best = max(
        payload['variants'],
        key=lambda row: row['metrics']['eval']['m100_candidate_residual']['summary'][
            'ndcg_at_10'
        ],
    )
    return best, payload


def compact_summary(metrics: dict[str, Any], split: str, run: str) -> dict[str, float]:
    row = metrics[split][run]['summary']
    return {
        'recall_at_10': row['recall_at_10'],
        'mrr': row['mrr'],
        'ndcg_at_10': row['ndcg_at_10'],
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M101 Batched Stage-B Ranker Report',
        '',
        'M101 ports the M99/M100 candidate residual ranker to a batched ',
        'tensor path and validates export/parity. Runtime features remain ',
        'BM25/SAE-only; dense remains a training/control teacher.',
        '',
        '## Main Matrix',
        '',
        '| Split | Run | Recall@10 | MRR | NDCG@10 |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    for split in ['validation', 'holdout', 'eval']:
        for run in ['bm25_dense_w2', 'bm25_sae_w2', 'm101_batched_ranker']:
            row = payload['metrics'][split][run]['summary']
            lines.append(
                f"| `{split}` | `{run}` | {row['recall_at_10']:.4f} | "
                f"{row['mrr']:.4f} | {row['ndcg_at_10']:.4f} |"
            )
    lines.extend([
        '',
        '## Training',
        '',
        f"- `best_epoch`: `{payload['training']['best_epoch']}`",
        f"- `best_validation_score`: `{payload['training']['best_validation_score']:.6f}`",
        f"- `elapsed_seconds`: `{payload['training']['elapsed_seconds']:.2f}`",
        f"- `device`: `{payload['config']['device']}`",
        '',
        '## Parity',
        '',
        '| Check | Rows | TopK | Max Abs Delta | TopK Mismatches |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['parity'].items():
        lines.append(
            f"| `{name}` | {row['rows']} | {row['top_k']} | "
            f"{row['max_abs_delta']:.8f} | {row['top_k_mismatches']} |"
        )
    lines.extend([
        '',
        '## Decision Notes',
        '',
        '- This closes the row-loop engineering gap for Stage-B research ',
        '  training and scoring.',
        '- This is still candidate-surface ranking, not native full-corpus ',
        '  retrieval.',
        '- The next step should move the exported scorer into a minimal ',
        '  runtime path and pair it with fanout-aware candidate generation.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def export_payload(
    args: argparse.Namespace,
    model: BatchedCandidateResidualRanker,
    feature_meta: dict[str, Any],
    candidate_feature_meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'kind': 'm101_batched_stage_b_ranker',
        'model': {
            'hidden_dim': args.hidden_dim,
            'residual_max': args.residual_max,
            'state_dict': {
                key: value.detach().cpu().tolist()
                for key, value in model.state_dict().items()
            },
        },
        'feature_meta': feature_meta,
        'candidate_feature_meta': candidate_feature_meta,
        'runtime_features': [
            'bm25_norm',
            'sae_norm',
            'bm25_sae_product',
            'min_bm25_sae',
            'abs_bm25_sae_diff',
            'lexical_only',
            'semantic_only',
            'bm25_rank_norm',
            'sae_rank_norm',
            'rank_product',
            'bm25_margin',
            'sae_margin',
            'bm25_positive',
            'sae_positive',
            'bm25_share',
            'sae_share',
            'query_distribution_features',
        ],
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    score_payload = load_payload(args)
    rows, feature_meta = build_feature_rows(score_payload)
    residual_rows, candidate_feature_meta = build_residual_rows(rows)
    cpu_batch = padded_batch(residual_rows)
    batch = cpu_batch.to(device)
    train_indices = split_indices(batch, 'train').to(device)
    validation_indices = split_indices(batch, 'validation').to(device)
    dense_validation = evaluate_score_tensor(
        batch,
        validation_indices,
        fixed_scores(batch, validation_indices, 'bm25_dense_w2'),
    )
    model = BatchedCandidateResidualRanker(
        query_feature_dim=batch.query_features.shape[1],
        candidate_feature_dim=batch.candidate_features.shape[2],
        hidden_dim=args.hidden_dim,
        residual_max=args.residual_max,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_score = float('-inf')
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = batched_train_loss(
            model,
            batch,
            train_indices,
            qrel_weight=args.qrel_weight,
            teacher_weight=args.teacher_weight,
            pairwise_weight=args.pairwise_weight,
            regularization_weight=args.regularization_weight,
            dense_teacher_weight=args.dense_teacher_weight,
            broad_train_weight=args.broad_train_weight,
            pairwise_negatives=args.pairwise_negatives,
        )
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                val_result = evaluate_score_tensor(
                    batch,
                    validation_indices,
                    model(batch, validation_indices),
                )
            score = selection_score(
                val_result,
                dense_validation,
                family_penalty_weight=args.family_penalty_weight,
                broad_gap_weight=args.broad_gap_weight,
            )
            history.append({
                'epoch': epoch,
                'loss': float(loss.item()),
                'validation_score': score,
                'validation_summary': val_result['summary'],
            })
            print(
                f'epoch={epoch} loss={loss.item():.6f} '
                f'val_score={score:.6f} '
                f"val_mrr={val_result['summary']['mrr']:.4f} "
                f"val_ndcg={val_result['summary']['ndcg_at_10']:.4f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
    if best_state is not None:
        model.load_state_dict({key: value.to(device) for key, value in best_state.items()})
    model.eval()
    elapsed = time.perf_counter() - started
    metrics = evaluate_all(batch, model)
    export = export_payload(args, model, feature_meta, candidate_feature_meta)
    export_path = args.output_dir / 'm101_stage_b_ranker_export.json'
    write_json(export_path, export)
    trained_parity = parity_report(
        residual_rows,
        cpu_batch,
        export['model']['state_dict'],
        hidden_dim=args.hidden_dim,
        residual_max=args.residual_max,
        top_k=10,
    )
    parity = {'m101_export_vs_row_loop': trained_parity}
    best_m100, m100_payload = load_best_m100_state(args.m100_json)
    if best_m100 is not None:
        config = best_m100['config']
        parity['best_m100_row_loop_vs_batch'] = parity_report(
            residual_rows,
            cpu_batch,
            best_m100['training']['state_dict'],
            hidden_dim=int(config['hidden_dim']),
            residual_max=float(config['residual_max']),
            top_k=10,
        )
    output = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'score_cache': str(args.score_cache),
            'm100_json': str(args.m100_json),
            'epochs': args.epochs,
            'learning_rate': args.learning_rate,
            'hidden_dim': args.hidden_dim,
            'residual_max': args.residual_max,
            'seed': args.seed,
            'device': str(device),
        },
        'data': {
            'rows': len(residual_rows),
            'train_rows': int(train_indices.numel()),
            'validation_rows': int(validation_indices.numel()),
            'max_candidates': int(batch.labels.shape[1]),
            'candidate_feature_dim': int(batch.candidate_features.shape[2]),
        },
        'training': {
            'best_epoch': best_epoch,
            'best_validation_score': best_score,
            'elapsed_seconds': elapsed,
            'history': history,
        },
        'metrics': metrics,
        'quick_eval': {
            run: compact_summary(metrics, 'eval', run)
            for run in ['bm25_dense_w2', 'bm25_sae_w2', 'm101_batched_ranker']
        },
        'parity': parity,
        'export_path': str(export_path),
        'm100_reference': {
            'best_variant': best_m100['name'] if best_m100 is not None else None,
            'best_variant_eval': (
                best_m100['metrics']['eval']['m100_candidate_residual']['summary']
                if best_m100 is not None else None
            ),
            'available': m100_payload is not None,
        },
    }
    write_json(args.output_dir / 'm101_batched_stage_b_ranker.json', output)
    render_markdown(output, args.output_dir / 'summary.md')
    print(f'wrote M101 batched Stage-B ranker -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

