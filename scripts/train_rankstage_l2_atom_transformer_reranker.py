#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    group_indices,
    load_candidate_bank,
    summarize_bank,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m130_bm25sae_stage_b_train import (
    bm25_noharm_pairwise_loss,
    positive_weighted_multi_ce,
    row_minmax,
    teacher_rank_pairwise_loss,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-s24-atom-transformer-v1'

SCALAR_FEATURE_NAMES = [
    'atom_score_norm',
    'bm25_norm',
    'atom_minus_bm25',
    'original_rank_norm',
    'original_recip_rank',
    'original_log_rank',
    'overlap_frac',
    'overlap_mass_norm',
    'product_mass_norm',
    'doc_l1_norm',
    'doc_l0_norm',
    'doc_max_norm',
]

SCALAR_ABLATION_GROUPS = {
    'none': (),
    'rank': ('original_rank_norm', 'original_recip_rank', 'original_log_rank'),
    'bm25': ('bm25_norm', 'atom_minus_bm25'),
    'all': tuple(SCALAR_FEATURE_NAMES),
}


def scalar_ablation_indices(spec: str | None) -> list[int]:
    if spec is None or str(spec).strip() in {'', 'none'}:
        return []
    names: list[str] = []
    for raw_part in str(spec).split(','):
        part = raw_part.strip()
        if not part or part == 'none':
            continue
        if part in SCALAR_ABLATION_GROUPS:
            names.extend(SCALAR_ABLATION_GROUPS[part])
        elif part in SCALAR_FEATURE_NAMES:
            names.append(part)
        else:
            raise ValueError(f'unknown scalar ablation feature/group: {part}')
    seen: set[int] = set()
    indices: list[int] = []
    for name in names:
        index = SCALAR_FEATURE_NAMES.index(name)
        if index not in seen:
            indices.append(index)
            seen.add(index)
    return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a frozen-M6E atom slate transformer reranker.',
    )
    parser.add_argument('--train-root', type=Path, required=True)
    parser.add_argument('--eval-root', type=Path, required=True)
    parser.add_argument('--test-root', action='append', type=Path, default=[])
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--n-features', type=int, default=0)
    parser.add_argument('--atom-dim', type=int, default=64)
    parser.add_argument('--pool-topk', type=int, default=96)
    parser.add_argument('--d-model', type=int, default=128)
    parser.add_argument('--transformer-layers', type=int, default=2)
    parser.add_argument('--transformer-heads', type=int, default=4)
    parser.add_argument('--transformer-ffn', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--base-bm25-weight', type=float, default=0.45)
    parser.add_argument(
        '--scalar-ablation',
        default='none',
        help=(
            'Comma-separated scalar feature names or groups to zero for both '
            'training and in-run evaluation. Built-in groups: none, rank, '
            'bm25, all.'
        ),
    )
    parser.add_argument(
        '--delta-activation',
        choices=('linear', 'tanh'),
        default='linear',
    )
    parser.add_argument('--delta-scale', type=float, default=1.0)
    parser.add_argument('--loss-multi-ce', type=float, default=0.65)
    parser.add_argument('--loss-teacher-kl', type=float, default=0.25)
    parser.add_argument('--loss-teacher-rank-pairwise', type=float, default=0.10)
    parser.add_argument('--loss-m6e-noharm', type=float, default=0.05)
    parser.add_argument('--loss-bm25-noharm', type=float, default=0.05)
    parser.add_argument('--loss-original-noharm', type=float, default=0.02)
    parser.add_argument('--loss-delta-l1', type=float, default=0.01)
    parser.add_argument('--loss-noop-top1-preserve', type=float, default=0.0)
    parser.add_argument('--loss-noop-delta-l1', type=float, default=0.0)
    parser.add_argument('--teacher-loss-noop-weight', type=float, default=1.0)
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument('--teacher-rank-positive-k', type=int, default=8)
    parser.add_argument('--teacher-rank-negative-k', type=int, default=16)
    parser.add_argument('--teacher-rank-margin', type=float, default=0.0)
    parser.add_argument('--noharm-min-positive', type=float, default=0.75)
    parser.add_argument('--noharm-margin', type=float, default=0.05)
    parser.add_argument('--noharm-top-negatives', type=int, default=16)
    parser.add_argument('--noop-margin', type=float, default=0.05)
    parser.add_argument('--noop-top-negatives', type=int, default=16)
    parser.add_argument('--selection-label', default='head_model')
    parser.add_argument('--selection-metric', default='ndcg@20')
    parser.add_argument(
        '--selection-aggregate',
        choices=('all', 'source_family_macro'),
        default='all',
    )
    parser.add_argument('--selection-min-group-rows', type=int, default=1)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--save-checkpoint-steps', default='500,1000')
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--indexed-doc-bank', action='store_true')
    parser.add_argument('--seed', type=int, default=42410)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def infer_n_features(checkpoint: Path) -> int:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    if config.get('n_features'):
        return int(config['n_features'])
    state = payload.get('model') or {}
    for key in ('query_sae.encoder.weight', 'query_sae.decoder.weight'):
        value = state.get(key)
        if value is not None:
            return int(value.shape[0])
    raise ValueError(f'cannot infer n_features from checkpoint: {checkpoint}')


def freeze_module(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def rank_metrics_with_ndcg(
    scores: torch.Tensor,
    labels: torch.Tensor,
    graded_labels: torch.Tensor | None = None,
    *,
    ks: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, float]:
    order = scores.float().argsort(dim=-1, descending=True)
    binary = (labels.float() > 0.0).float()
    graded = labels.float() if graded_labels is None else graded_labels.float()
    sorted_binary = binary.gather(1, order)
    sorted_graded = graded.gather(1, order)
    ideal_graded = graded.sort(dim=-1, descending=True).values
    total = max(1, int(labels.shape[0]))
    metrics: dict[str, float] = {}
    for k in ks:
        use_k = min(int(k), int(labels.shape[1]))
        metrics[f'hit@{int(k)}'] = float(
            (sorted_binary[:, :use_k].sum(dim=-1) > 0.0).float().mean(),
        )
        recall_denominator = binary.sum(dim=-1).clamp_min(1.0)
        metrics[f'recall@{int(k)}'] = float(
            (sorted_binary[:, :use_k].sum(dim=-1) / recall_denominator).mean(),
        )
    for k in (10, 20):
        use_k = min(int(k), int(labels.shape[1]))
        window = sorted_binary[:, :use_k] > 0.0
        first = window.float().argmax(dim=-1)
        has_hit = window.sum(dim=-1) > 0
        metrics[f'mrr@{int(k)}'] = float(
            ((1.0 / (first.float() + 1.0)) * has_hit.float()).sum() / total,
        )
        positions = torch.arange(use_k, dtype=torch.float32).unsqueeze(0) + 2.0
        discounts = torch.log2(positions)
        gains = (torch.pow(2.0, sorted_graded[:, :use_k].clamp_min(0.0)) - 1.0) / discounts
        ideal_gains = (torch.pow(2.0, ideal_graded[:, :use_k].clamp_min(0.0)) - 1.0) / discounts
        dcg = gains.sum(dim=-1)
        ideal = ideal_gains.sum(dim=-1)
        metrics[f'ndcg@{int(k)}'] = float(torch.where(ideal > 0.0, dcg / ideal, dcg * 0.0).mean())
    return metrics


def score_kl_distillation_loss(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    temp = max(float(temperature), 1.0e-6)
    student_logp = F.log_softmax(scores.float() / temp, dim=-1)
    teacher_prob = F.softmax(teacher_scores.float().detach() / temp, dim=-1)
    return F.kl_div(student_logp, teacher_prob, reduction='batchmean') * (temp * temp)


def zero_like_loss(scores: torch.Tensor) -> torch.Tensor:
    return scores.float().sum() * 0.0


def top1_positive_mask(labels: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    labels = labels.to(device=scores.device, dtype=torch.bool)
    top = scores.float().argmax(dim=-1, keepdim=True)
    return labels.gather(dim=-1, index=top).squeeze(-1)


def weighted_action_loss(
    scores: torch.Tensor,
    noop_mask: torch.Tensor,
    noop_weight: float,
    loss_fn: Any,
) -> torch.Tensor:
    noop_mask = noop_mask.to(device=scores.device, dtype=torch.bool)
    move_mask = ~noop_mask
    noop_weight = float(noop_weight)
    if noop_weight >= 0.999:
        return loss_fn(torch.ones_like(noop_mask, dtype=torch.bool))
    pieces: list[torch.Tensor] = []
    weights: list[float] = []
    if bool(move_mask.any()):
        pieces.append(loss_fn(move_mask))
        weights.append(1.0)
    if noop_weight > 0.0 and bool(noop_mask.any()):
        pieces.append(loss_fn(noop_mask))
        weights.append(noop_weight)
    if not pieces:
        return zero_like_loss(scores)
    total = sum(piece * weight for piece, weight in zip(pieces, weights))
    return total / max(sum(weights), 1.0e-6)


def noop_top1_preservation_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    base_scores: torch.Tensor,
    noop_mask: torch.Tensor,
    *,
    margin: float,
    top_negatives: int,
) -> torch.Tensor:
    scores = scores.float()
    labels = labels.to(device=scores.device, dtype=torch.bool)
    base_scores = base_scores.to(device=scores.device, dtype=scores.dtype).detach()
    noop_mask = noop_mask.to(device=scores.device, dtype=torch.bool)
    base_top = base_scores.argmax(dim=-1)
    base_top_positive = labels.gather(dim=-1, index=base_top.unsqueeze(-1)).squeeze(-1)
    valid = noop_mask & base_top_positive
    if not bool(valid.any()):
        return zero_like_loss(scores)

    valid_scores = scores[valid]
    valid_top = base_top[valid]
    anchor = valid_scores.gather(dim=-1, index=valid_top.unsqueeze(-1)).squeeze(-1)
    other_scores = valid_scores.masked_fill(
        F.one_hot(valid_top, num_classes=scores.shape[-1]).to(dtype=torch.bool),
        -1.0e9,
    )
    k = min(max(1, int(top_negatives)), int(scores.shape[-1]) - 1)
    hard = other_scores.topk(k=k, dim=-1).values
    return F.softplus(hard + float(margin) - anchor.unsqueeze(-1)).mean()


def noop_delta_l1_loss(delta: torch.Tensor, noop_mask: torch.Tensor) -> torch.Tensor:
    noop_mask = noop_mask.to(device=delta.device, dtype=torch.bool)
    if not bool(noop_mask.any()):
        return zero_like_loss(delta)
    return delta.float()[noop_mask].abs().mean()


class AtomSlateTransformer(nn.Module):
    def __init__(
        self,
        *,
        n_features: int,
        atom_dim: int,
        pool_topk: int,
        d_model: int,
        layers: int,
        heads: int,
        ffn_dim: int,
        dropout: float,
        base_bm25_weight: float,
        delta_activation: str = 'linear',
        delta_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.atom_dim = int(atom_dim)
        self.pool_topk = int(pool_topk)
        self.base_bm25_weight = float(base_bm25_weight)
        self.delta_activation = str(delta_activation)
        self.delta_scale = float(delta_scale)
        self.atom_embedding = nn.Embedding(self.n_features, self.atom_dim)
        pooled_dim = 3 * 2 * self.atom_dim
        scalar_dim = len(SCALAR_FEATURE_NAMES)
        self.candidate_encoder = nn.Sequential(
            nn.LayerNorm(pooled_dim + scalar_dim),
            nn.Linear(pooled_dim + scalar_dim, int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_model), int(d_model)),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(heads),
            dim_feedforward=int(ffn_dim),
            dropout=float(dropout),
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=int(layers),
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(int(d_model)),
            nn.Linear(int(d_model), 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.atom_embedding.weight, mean=0.0, std=0.02)
        last = self.score_head[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def pool_atoms(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float().clamp_min(0.0)
        original_shape = z.shape[:-1]
        flat = z.reshape(-1, z.shape[-1])
        k = min(max(1, self.pool_topk), int(flat.shape[-1]))
        values, indices = flat.topk(k=k, dim=-1)
        present = values > 0.0
        weights = values / values.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        embeddings = self.atom_embedding(indices)
        mean_pool = (embeddings * weights.unsqueeze(-1)).sum(dim=-2)
        masked_embeddings = embeddings.masked_fill(~present.unsqueeze(-1), -1.0e4)
        max_pool = masked_embeddings.max(dim=-2).values
        max_pool = torch.where(
            present.any(dim=-1, keepdim=True),
            max_pool,
            torch.zeros_like(max_pool),
        )
        return torch.cat([mean_pool, max_pool], dim=-1).reshape(
            *original_shape,
            2 * self.atom_dim,
        )

    def scalar_features(
        self,
        *,
        query_z: torch.Tensor,
        doc_z: torch.Tensor,
        atom_scores: torch.Tensor,
        bm25_scores: torch.Tensor,
    ) -> torch.Tensor:
        query_present = query_z > 0.0
        doc_present = doc_z > 0.0
        query_l0 = query_present.float().sum(dim=-1).clamp_min(1.0)
        overlap = doc_present & query_present.unsqueeze(1)
        overlap_count = overlap.float().sum(dim=-1)
        overlap_frac = overlap_count / query_l0.unsqueeze(-1)
        query_mask = query_present.unsqueeze(1).to(dtype=doc_z.dtype)
        overlap_mass = (doc_z.float() * query_mask).sum(dim=-1)
        product_mass = (doc_z.float() * query_z.float().unsqueeze(1)).sum(dim=-1)
        doc_l1 = doc_z.float().sum(dim=-1)
        doc_l0 = doc_present.float().sum(dim=-1)
        doc_max = doc_z.float().amax(dim=-1)

        batch, candidates = atom_scores.shape
        rank = torch.arange(
            candidates,
            dtype=torch.float32,
            device=atom_scores.device,
        ).unsqueeze(0).expand(batch, -1)
        original_rank_norm = 1.0 - rank / max(1.0, float(candidates - 1))
        reciprocal_rank = 1.0 / (rank + 1.0)
        log_rank = 1.0 / torch.log2(rank + 2.0)
        scalar_map = {
            'atom_score_norm': row_minmax(atom_scores),
            'bm25_norm': row_minmax(bm25_scores),
            'atom_minus_bm25': row_minmax(atom_scores) - row_minmax(bm25_scores),
            'original_rank_norm': original_rank_norm,
            'original_recip_rank': reciprocal_rank,
            'original_log_rank': log_rank,
            'overlap_frac': overlap_frac,
            'overlap_mass_norm': row_minmax(overlap_mass),
            'product_mass_norm': row_minmax(product_mass),
            'doc_l1_norm': row_minmax(doc_l1),
            'doc_l0_norm': row_minmax(doc_l0),
            'doc_max_norm': row_minmax(doc_max),
        }
        return torch.stack(
            [scalar_map[name] for name in SCALAR_FEATURE_NAMES],
            dim=-1,
        )

    def forward(
        self,
        *,
        query_z: torch.Tensor,
        doc_z: torch.Tensor,
        atom_scores: torch.Tensor,
        bm25_scores: torch.Tensor,
        scalar_ablation: str | None = None,
    ) -> dict[str, torch.Tensor]:
        doc_pool = self.pool_atoms(doc_z)
        overlap_z = doc_z * (query_z > 0.0).to(dtype=doc_z.dtype).unsqueeze(1)
        product_z = doc_z * query_z.unsqueeze(1)
        overlap_pool = self.pool_atoms(overlap_z)
        product_pool = self.pool_atoms(product_z)
        scalar = self.scalar_features(
            query_z=query_z,
            doc_z=doc_z,
            atom_scores=atom_scores,
            bm25_scores=bm25_scores,
        )
        ablated = scalar_ablation_indices(scalar_ablation)
        if ablated:
            scalar = scalar.clone()
            scalar[..., ablated] = 0.0
        candidate_input = torch.cat(
            [doc_pool, overlap_pool, product_pool, scalar],
            dim=-1,
        )
        encoded = self.candidate_encoder(candidate_input)
        slate = self.transformer(encoded)
        raw_delta = self.score_head(slate).squeeze(-1)
        if self.delta_activation == 'tanh':
            delta = self.delta_scale * torch.tanh(raw_delta)
        else:
            delta = self.delta_scale * raw_delta
        base = row_minmax(atom_scores) + self.base_bm25_weight * row_minmax(bm25_scores)
        return {
            'base_scores': base,
            'delta': delta,
            'final_scores': base + delta,
            'raw_delta': raw_delta,
            'scalar_features': scalar,
        }


def score_batch(
    *,
    head: AtomSlateTransformer,
    retriever: nn.Module,
    bank: CandidateBank,
    rows: torch.Tensor,
    device: torch.device,
    scalar_ablation: str | None = None,
) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        out = retriever(
            query_emb=bank.query_embeddings[rows].to(device),
            doc_embs=bank.doc_embeddings[rows].to(device),
            feature_mode='hard',
            retrieval_mode='hard',
        )
        query_z = out.query.z.detach().float()
        doc_z = out.docs.z.detach().float()
        atom_scores = out.scores.detach().float()
    payload = head(
        query_z=query_z,
        doc_z=doc_z,
        atom_scores=atom_scores,
        bm25_scores=bank.bm25_scores[rows].to(device),
        scalar_ablation=scalar_ablation,
    )
    payload['atom_scores'] = atom_scores
    return payload


def evaluate_baselines(
    bank: CandidateBank,
    rows: torch.Tensor,
) -> dict[str, dict[str, float]]:
    labels = bank.labels[rows]
    graded_labels = bank.graded_labels[rows]
    original = -torch.arange(
        bank.labels.shape[1],
        dtype=torch.float32,
    ).unsqueeze(0).expand(rows.numel(), -1)
    return {
        'qwen4_teacher': rank_metrics_with_ndcg(
            bank.dense_scores[rows],
            labels,
            graded_labels,
        ),
        'bm25': rank_metrics_with_ndcg(bank.bm25_scores[rows], labels, graded_labels),
        'original': rank_metrics_with_ndcg(original, labels, graded_labels),
    }


def evaluate_head(
    *,
    head: AtomSlateTransformer,
    retriever: nn.Module,
    bank: CandidateBank,
    rows: torch.Tensor,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str | None = None,
) -> dict[str, dict[str, float]]:
    head.eval()
    final_chunks: list[torch.Tensor] = []
    base_chunks: list[torch.Tensor] = []
    atom_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), int(batch_size)):
            batch_rows = rows[start: start + int(batch_size)]
            payload = score_batch(
                head=head,
                retriever=retriever,
                bank=bank,
                rows=batch_rows,
                device=device,
                scalar_ablation=scalar_ablation,
            )
            final_chunks.append(payload['final_scores'].detach().cpu())
            base_chunks.append(payload['base_scores'].detach().cpu())
            atom_chunks.append(payload['atom_scores'].detach().cpu())
    labels = bank.labels[rows]
    graded_labels = bank.graded_labels[rows]
    return {
        'head_model': rank_metrics_with_ndcg(
            torch.cat(final_chunks, dim=0),
            labels,
            graded_labels,
        ),
        'base_score': rank_metrics_with_ndcg(
            torch.cat(base_chunks, dim=0),
            labels,
            graded_labels,
        ),
        'm6e_atom': rank_metrics_with_ndcg(
            torch.cat(atom_chunks, dim=0),
            labels,
            graded_labels,
        ),
        **evaluate_baselines(bank, rows),
    }


def evaluate_all_groups(
    *,
    head: AtomSlateTransformer,
    retriever: nn.Module,
    bank: CandidateBank,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str | None = None,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for group, rows in group_indices(bank).items():
        output[group] = {
            **evaluate_head(
                head=head,
                retriever=retriever,
                bank=bank,
                rows=rows,
                batch_size=batch_size,
                device=device,
                scalar_ablation=scalar_ablation,
            ),
            'rows': int(rows.numel()),
        }
    return output


def selection_metric(
    metrics: dict[str, Any],
    *,
    label: str,
    metric: str,
    aggregate: str,
    min_group_rows: int,
) -> float:
    if aggregate == 'all':
        group = metrics['all']
        if label not in group:
            raise KeyError(f'selection label not found in eval metrics: {label}')
        selected = group[label]
        if metric not in selected:
            raise KeyError(f'selection metric not found in {label}: {metric}')
        return float(selected[metric])

    if aggregate != 'source_family_macro':
        raise ValueError(f'unsupported selection aggregate: {aggregate}')

    values: list[float] = []
    for group_name, group in metrics.items():
        if not group_name.startswith('family:'):
            continue
        if int(group.get('rows') or 0) < int(min_group_rows):
            continue
        if label not in group:
            raise KeyError(
                f'selection label not found in eval group {group_name}: {label}',
            )
        selected = group[label]
        if metric not in selected:
            raise KeyError(
                f'selection metric not found in {group_name}.{label}: {metric}',
            )
        values.append(float(selected[metric]))
    if not values:
        raise KeyError('no source family groups available for macro selection')
    return float(sum(values) / len(values))


def selection_group_count(
    metrics: dict[str, Any],
    *,
    aggregate: str,
    min_group_rows: int,
) -> int:
    if aggregate == 'all':
        return 1
    return sum(
        1
        for group_name, group in metrics.items()
        if group_name.startswith('family:')
        and int(group.get('rows') or 0) >= int(min_group_rows)
    )


def selection_metric_lookup(metrics: dict[str, Any], *, label: str, metric: str) -> float:
    group = metrics['all']
    selected = group[label]
    if metric not in selected:
        raise KeyError(f'selection metric not found in {label}: {metric}')
    return float(selected[metric])


def save_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    head: AtomSlateTransformer,
    event: dict[str, Any],
    train: CandidateBank,
    eval_bank: CandidateBank,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'kind': 'rankstage_l2_atom_transformer_reranker',
            'schema_version': 1,
            'run_name': str(args.run_name),
            'head_state': head.state_dict(),
            'scalar_feature_names': list(SCALAR_FEATURE_NAMES),
            'architecture': {
                'atom_dim': int(args.atom_dim),
                'base_bm25_weight': float(args.base_bm25_weight),
                'd_model': int(args.d_model),
                'delta_activation': str(args.delta_activation),
                'delta_scale': float(args.delta_scale),
                'dropout': float(args.dropout),
                'n_features': int(args.n_features),
                'pool_topk': int(args.pool_topk),
                'transformer_ffn': int(args.transformer_ffn),
                'transformer_heads': int(args.transformer_heads),
                'transformer_layers': int(args.transformer_layers),
            },
            'config': {
                **vars(args),
                'train_root': str(args.train_root),
                'eval_root': str(args.eval_root),
                'test_root': [str(path) for path in args.test_root],
                'init_checkpoint': str(args.init_checkpoint),
                'output_dir': str(args.output_dir),
            },
            'event': event,
            'bank_summary': {
                'train': summarize_bank(train),
                'eval': summarize_bank(eval_bank),
            },
        },
        path,
    )


def sample_positions(rows: torch.Tensor, batch_size: int) -> torch.Tensor:
    return rows[torch.randint(0, int(rows.numel()), (int(batch_size),))]


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def compute_losses(
    *,
    payload: dict[str, torch.Tensor],
    bank: CandidateBank,
    rows: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    scores = payload['final_scores']
    atom_scores = payload['atom_scores']
    delta = payload['delta']
    labels = bank.labels[rows].to(device)
    teacher_scores = bank.dense_scores[rows].to(device)
    bm25_scores = bank.bm25_scores[rows].to(device)
    row_weight = bank.row_weights[rows].to(device)
    noop_mask = (
        top1_positive_mask(labels, atom_scores.detach())
        & top1_positive_mask(labels, teacher_scores.detach())
    )
    original_scores = -torch.arange(
        scores.shape[1],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0).expand_as(scores)
    return {
        'multi_ce': positive_weighted_multi_ce(
            scores,
            labels,
            row_weight,
            temperature=float(args.ce_temperature),
        ),
        'teacher_kl': score_kl_distillation_loss(
            scores,
            teacher_scores,
            temperature=float(args.distill_temperature),
        )
        if float(args.teacher_loss_noop_weight) >= 0.999
        else weighted_action_loss(
            scores,
            noop_mask,
            float(args.teacher_loss_noop_weight),
            lambda mask: score_kl_distillation_loss(
                scores[mask],
                teacher_scores[mask],
                temperature=float(args.distill_temperature),
            ),
        ),
        'teacher_rank_pairwise': (
            teacher_rank_pairwise_loss(
                scores,
                teacher_scores,
                labels,
                positive_k=int(args.teacher_rank_positive_k),
                negative_k=int(args.teacher_rank_negative_k),
                margin=float(args.teacher_rank_margin),
            )
            if float(args.teacher_loss_noop_weight) >= 0.999
            else weighted_action_loss(
                scores,
                noop_mask,
                float(args.teacher_loss_noop_weight),
                lambda mask: teacher_rank_pairwise_loss(
                    scores[mask],
                    teacher_scores[mask],
                    labels[mask],
                    positive_k=int(args.teacher_rank_positive_k),
                    negative_k=int(args.teacher_rank_negative_k),
                    margin=float(args.teacher_rank_margin),
                ),
            )
        ),
        'm6e_noharm': bm25_noharm_pairwise_loss(
            scores,
            labels,
            atom_scores.detach(),
            min_positive_bm25=float(args.noharm_min_positive),
            margin=float(args.noharm_margin),
            top_negatives=int(args.noharm_top_negatives),
        ),
        'bm25_noharm': bm25_noharm_pairwise_loss(
            scores,
            labels,
            bm25_scores,
            min_positive_bm25=float(args.noharm_min_positive),
            margin=float(args.noharm_margin),
            top_negatives=int(args.noharm_top_negatives),
        ),
        'original_noharm': bm25_noharm_pairwise_loss(
            scores,
            labels,
            original_scores,
            min_positive_bm25=float(args.noharm_min_positive),
            margin=float(args.noharm_margin),
            top_negatives=int(args.noharm_top_negatives),
        ),
        'delta_l1': delta.float().abs().mean(),
        'noop_top1_preserve': noop_top1_preservation_loss(
            scores,
            labels,
            atom_scores.detach(),
            noop_mask,
            margin=float(args.noop_margin),
            top_negatives=int(args.noop_top_negatives),
        ),
        'noop_delta_l1': noop_delta_l1_loss(delta, noop_mask),
        'noop_fraction': noop_mask.float().mean(),
    }


def weighted_total_loss(
    losses: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> torch.Tensor:
    weighted = {
        'multi_ce': float(args.loss_multi_ce),
        'teacher_kl': float(args.loss_teacher_kl),
        'teacher_rank_pairwise': float(args.loss_teacher_rank_pairwise),
        'm6e_noharm': float(args.loss_m6e_noharm),
        'bm25_noharm': float(args.loss_bm25_noharm),
        'original_noharm': float(args.loss_original_noharm),
        'delta_l1': float(args.loss_delta_l1),
        'noop_top1_preserve': float(args.loss_noop_top1_preserve),
        'noop_delta_l1': float(args.loss_noop_delta_l1),
    }
    total = next(iter(losses.values())) * 0.0
    for key, weight in weighted.items():
        if weight > 0.0:
            total = total + weight * losses[key]
    return total


def main() -> int:
    args = parse_args()
    scalar_ablation_indices(str(args.scalar_ablation))
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    if int(args.n_features) <= 0:
        args.n_features = infer_n_features(args.init_checkpoint)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train = load_candidate_bank(
        args.train_root,
        name='train',
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_train_rows),
        seed=int(args.seed),
        materialize_doc_embeddings=not bool(args.indexed_doc_bank),
    )
    eval_bank = load_candidate_bank(
        args.eval_root,
        name='eval',
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_eval_rows),
        seed=int(args.seed) + 1,
        materialize_doc_embeddings=not bool(args.indexed_doc_bank),
    )
    test_banks = [
        load_candidate_bank(
            path,
            name=path.name,
            candidate_k=int(args.candidate_k),
            max_rows=0,
            seed=int(args.seed) + 10 + index,
            materialize_doc_embeddings=not bool(args.indexed_doc_bank),
        )
        for index, path in enumerate(args.test_root)
    ]

    retriever = load_retriever(args.init_checkpoint, device=device)
    freeze_module(retriever)
    frozen_trainable = sum(int(parameter.requires_grad) for parameter in retriever.parameters())
    if frozen_trainable != 0:
        raise RuntimeError('retriever freeze failed; trainable parameters remain')

    head = AtomSlateTransformer(
        n_features=int(args.n_features),
        atom_dim=int(args.atom_dim),
        pool_topk=int(args.pool_topk),
        d_model=int(args.d_model),
        layers=int(args.transformer_layers),
        heads=int(args.transformer_heads),
        ffn_dim=int(args.transformer_ffn),
        dropout=float(args.dropout),
        base_bm25_weight=float(args.base_bm25_weight),
        delta_activation=str(args.delta_activation),
        delta_scale=float(args.delta_scale),
    ).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    train_rows = torch.arange(train.kept_rows, dtype=torch.long)
    checkpoint_steps = {
        int(value)
        for value in str(args.save_checkpoint_steps).split(',')
        if value.strip()
    }
    events_path = args.output_dir / 'events.jsonl'
    best_path = args.output_dir / 'rankstage_l2_atom_transformer_best.pt'
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    saved_step_checkpoints: dict[str, str] = {}

    def emit_eval(step: int, loss_payload: dict[str, float] | None = None) -> None:
        nonlocal best_metric
        nonlocal best_event
        eval_groups = evaluate_all_groups(
            head=head,
            retriever=retriever,
            bank=eval_bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=str(args.scalar_ablation),
        )
        metric = selection_metric(
            eval_groups,
            label=str(args.selection_label),
            metric=str(args.selection_metric),
            aggregate=str(args.selection_aggregate),
            min_group_rows=int(args.selection_min_group_rows),
        )
        event: dict[str, Any] = {
            'elapsed_seconds': time.perf_counter() - started,
            'event': 'eval',
            'run_name': str(args.run_name),
            'scalar_ablation': str(args.scalar_ablation),
            'selection_aggregate': str(args.selection_aggregate),
            'selection_group_count': selection_group_count(
                eval_groups,
                aggregate=str(args.selection_aggregate),
                min_group_rows=int(args.selection_min_group_rows),
            ),
            'selection_label': str(args.selection_label),
            'selection_metric_name': str(args.selection_metric),
            'step': int(step),
            'selection_metric': float(metric),
            'eval': eval_groups,
            'trainable_parameters': {
                'head': int(sum(p.numel() for p in head.parameters() if p.requires_grad)),
                'retriever': int(sum(p.numel() for p in retriever.parameters() if p.requires_grad)),
            },
        }
        if loss_payload:
            event.update(loss_payload)
        with events_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(event, sort_keys=True) + '\n')
        print(json.dumps(event, sort_keys=True), flush=True)
        if metric > best_metric:
            best_metric = float(metric)
            best_event = event
            save_checkpoint(
                best_path,
                args=args,
                head=head,
                event=event,
                train=train,
                eval_bank=eval_bank,
            )
        if step in checkpoint_steps:
            step_path = args.output_dir / f'rankstage_l2_atom_transformer_step{step}.pt'
            save_checkpoint(
                step_path,
                args=args,
                head=head,
                event=event,
                train=train,
                eval_bank=eval_bank,
            )
            saved_step_checkpoints[str(step)] = str(step_path)

    emit_eval(0)
    last_losses: dict[str, float] = {}
    for step in range(1, int(args.steps) + 1):
        head.train()
        rows = sample_positions(train_rows, int(args.batch_size))
        payload = score_batch(
            head=head,
            retriever=retriever,
            bank=train,
            rows=rows,
            device=device,
            scalar_ablation=str(args.scalar_ablation),
        )
        losses = compute_losses(
            payload=payload,
            bank=train,
            rows=rows,
            args=args,
            device=device,
        )
        loss = weighted_total_loss(losses, args)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        last_losses = {
            'loss': float(loss.detach().cpu()),
            **{
                f'loss_{key}': float(value.detach().cpu())
                for key, value in losses.items()
            },
        }
        should_eval = (
            step == int(args.steps)
            or (int(args.eval_every) > 0 and step % int(args.eval_every) == 0)
        )
        if should_eval:
            emit_eval(step, last_losses)

    if best_path.exists():
        payload = torch.load(best_path, map_location='cpu', weights_only=False)
        head.load_state_dict(payload['head_state'])
        head.to(device)

    test_results = {
        bank.name: evaluate_all_groups(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=str(args.scalar_ablation),
        )
        for bank in test_banks
    }
    summary = {
        'best_event': best_event,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'config': json_safe(vars(args)),
        'elapsed_seconds': time.perf_counter() - started,
        'eval_summary': summarize_bank(eval_bank),
        'last_losses': last_losses,
        'run_name': str(args.run_name),
        'saved_step_checkpoints': saved_step_checkpoints,
        'scalar_feature_names': list(SCALAR_FEATURE_NAMES),
        'test': test_results,
        'test_summary': {
            bank.name: summarize_bank(bank)
            for bank in test_banks
        },
        'train_summary': summarize_bank(train),
        'trainable_parameters': {
            'head': int(sum(p.numel() for p in head.parameters() if p.requires_grad)),
            'retriever': int(sum(p.numel() for p in retriever.parameters() if p.requires_grad)),
        },
    }
    write_json(args.output_dir / 'rankstage_l2_atom_transformer_summary.json', summary)
    print(
        json.dumps(
            {
                'best_metric': best_metric,
                'best_path': str(best_path),
                'elapsed_seconds': summary['elapsed_seconds'],
                'output_dir': str(args.output_dir),
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
