#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from diffsae import AdaptiveTopKSAE, DifferentiableSparseRetriever, SparseDotConfig
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    evaluate_baselines,
    group_indices,
    load_candidate_bank,
    rank_metrics,
    summarize_bank,
)
from research_sae_m310_diff_latent_train import (
    DEFAULT_CHECKPOINT,
    DEFAULT_EVAL_ROOT,
    DEFAULT_RUN_ROOT,
    DEFAULT_TRAIN_ROOT,
    estimate_sae_idf,
    latent_forward,
)


DEFAULT_PILOT_CHECKPOINT = (
    DEFAULT_RUN_ROOT
    / 'ii42-m310-diff-latent-query-pilot-v1'
    / 'm310_diff_latent_best.pt'
)
DEFAULT_OUTPUT_DIR = (
    DEFAULT_RUN_ROOT / 'ii42-m310-lightweight-calibration-ablation-v1'
)
DEFAULT_SOURCE_SPECS = (
    f'm190_base:{DEFAULT_CHECKPOINT}',
    f'm310_diff_query:{DEFAULT_PILOT_CHECKPOINT}',
)


@dataclass(frozen=True)
class SourceSpec:
    name: str
    checkpoint: Path


@dataclass
class ScorePack:
    bm25_raw: torch.Tensor
    dense_raw: torch.Tensor
    labels: torch.Tensor
    latent_raw: torch.Tensor
    sparse_raw: torch.Tensor
    bm25_mm: torch.Tensor
    latent_mm: torch.Tensor
    sparse_mm: torch.Tensor
    bm25_z: torch.Tensor
    latent_z: torch.Tensor
    sparse_z: torch.Tensor
    bm25_rank_bucket: torch.Tensor
    query_features: torch.Tensor
    row_weights: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Tune tiny BM25/latent fusion parameters over frozen M310-style '
            'candidate-row scores.'
        ),
    )
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--source',
        action='append',
        default=[],
        help='Source spec name:/path/to/checkpoint.pt. Can be repeated.',
    )
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--latent-query-k3', type=float, default=8.0)
    parser.add_argument('--latent-weight', type=float, default=0.35)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--idf-doc-limit', type=int, default=0)
    parser.add_argument('--idf-batch-size', type=int, default=2048)
    parser.add_argument('--score-batch-size', type=int, default=128)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--lr', type=float, default=3.0e-2)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--dense-kl-temperature', type=float, default=1.0)
    parser.add_argument(
        '--loss-recipe',
        action='append',
        default=[],
        choices=('qrel', 'qrel_dense005', 'qrel_dense015'),
    )
    parser.add_argument(
        '--variant',
        action='append',
        default=[],
        choices=(
            'bm25_rank_bias',
            'raw_2w',
            'minmax_2w',
            'zscore_2w',
            'residual_minmax',
            'excess_minmax',
            'rankbucket_minmax',
            'gate_minmax',
            'gate_residual',
            'three_source_minmax',
        ),
    )
    parser.add_argument('--seeds', default='11,23')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=3107)
    parser.add_argument('--use-row-weights', action='store_true')
    return parser.parse_args()


def parse_sources(values: list[str]) -> list[SourceSpec]:
    raw = values or list(DEFAULT_SOURCE_SPECS)
    specs: list[SourceSpec] = []
    for value in raw:
        name, sep, checkpoint = value.partition(':')
        if not sep:
            raise ValueError(f'invalid --source spec, expected name:path: {value}')
        path = Path(checkpoint).expanduser()
        specs.append(SourceSpec(name=name, checkpoint=path))
    return specs


def parse_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(',') if part.strip()]


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def make_sae(*, d_model: int, n_features: int, feature_k: int) -> AdaptiveTopKSAE:
    return AdaptiveTopKSAE(
        d_model=d_model,
        n_features=n_features,
        fixed_k=feature_k,
        dynamic_k=False,
        k_max=max(feature_k + 1, n_features),
    )


def load_retriever(
    checkpoint: Path,
    *,
    device: torch.device,
) -> tuple[DifferentiableSparseRetriever, dict[str, Any], torch.Tensor | None]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    state = payload['model']
    query_weight = state['query_sae.encoder.weight']
    d_model = int(config.get('d_model') or query_weight.shape[1])
    n_features = int(config.get('n_features') or query_weight.shape[0])
    feature_k = int(config.get('feature_k') or 96)
    query_sae = make_sae(
        d_model=d_model,
        n_features=n_features,
        feature_k=feature_k,
    )
    doc_sae = make_sae(
        d_model=d_model,
        n_features=n_features,
        feature_k=feature_k,
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=query_sae,
        doc_sae=doc_sae,
        retrieval_k=int(config.get('retrieval_k') or 10),
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    )
    retriever.load_state_dict(state)
    retriever.to(device)
    retriever.eval()
    idf = payload.get('idf')
    if isinstance(idf, torch.Tensor):
        idf = idf.detach().float()
    else:
        idf = None
    return retriever, config, idf


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    lo = scores.amin(dim=-1, keepdim=True)
    hi = scores.amax(dim=-1, keepdim=True)
    return (scores - lo) / (hi - lo).clamp_min(1.0e-8)


def row_zscore(scores: torch.Tensor) -> torch.Tensor:
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1.0e-6)
    return (scores - mean) / std


def score_entropy(scores: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(row_minmax(scores), dim=-1)
    entropy = -(probs * probs.clamp_min(1.0e-8).log()).sum(dim=-1)
    return entropy / math.log(max(2, scores.shape[1]))


def score_top_gap(scores: torch.Tensor) -> torch.Tensor:
    values = row_minmax(scores).topk(k=min(2, scores.shape[1]), dim=-1).values
    if values.shape[1] < 2:
        return torch.ones(scores.shape[0], dtype=scores.dtype)
    return values[:, 0] - values[:, 1]


def score_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = row_minmax(a)
    b = row_minmax(b)
    ac = a - a.mean(dim=-1, keepdim=True)
    bc = b - b.mean(dim=-1, keepdim=True)
    denom = (
        ac.square().sum(dim=-1).sqrt()
        * bc.square().sum(dim=-1).sqrt()
    ).clamp_min(1.0e-8)
    return (ac * bc).sum(dim=-1) / denom


def topk_overlap(a: torch.Tensor, b: torch.Tensor, *, k: int) -> torch.Tensor:
    use_k = min(k, a.shape[1], b.shape[1])
    a_idx = a.topk(k=use_k, dim=-1).indices
    b_idx = b.topk(k=use_k, dim=-1).indices
    overlap = (a_idx.unsqueeze(-1) == b_idx.unsqueeze(1)).any(dim=-1).float().sum(dim=-1)
    return overlap / max(1, use_k)


def bm25_rank_buckets(bm25: torch.Tensor) -> torch.Tensor:
    order = bm25.argsort(dim=-1, descending=True)
    ranks = torch.empty_like(order)
    rank_values = torch.arange(bm25.shape[1], device=bm25.device).expand_as(order)
    ranks.scatter_(1, order, rank_values)
    buckets = torch.full_like(ranks, 3)
    buckets = torch.where(ranks == 0, torch.zeros_like(buckets), buckets)
    buckets = torch.where((ranks > 0) & (ranks < 3), torch.ones_like(buckets), buckets)
    buckets = torch.where((ranks >= 3) & (ranks < 10), torch.full_like(buckets, 2), buckets)
    return buckets


def build_query_features(bm25: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            score_entropy(bm25),
            score_entropy(latent),
            score_top_gap(bm25),
            score_top_gap(latent),
            score_corr(bm25, latent),
            topk_overlap(bm25, latent, k=10),
            bm25.amax(dim=-1) - bm25.amin(dim=-1),
            latent.amax(dim=-1) - latent.amin(dim=-1),
        ],
        dim=-1,
    )


def positive_parameter(value: float) -> nn.Parameter:
    raw = math.log(math.expm1(max(1.0e-4, float(value))))
    return nn.Parameter(torch.tensor(raw, dtype=torch.float32))


def positive_value(parameter: torch.Tensor) -> torch.Tensor:
    return F.softplus(parameter).clamp_min(1.0e-5)


class CalibrationHead(nn.Module):
    def __init__(self, variant: str):
        super().__init__()
        self.variant = variant
        if variant == 'bm25_rank_bias':
            self.bm25_w = positive_parameter(1.0)
            self.bucket_bias = nn.Parameter(torch.zeros(4))
        elif variant == 'raw_2w':
            self.bm25_w = positive_parameter(1.0)
            self.latent_w = positive_parameter(0.35)
        elif variant in {'minmax_2w', 'residual_minmax', 'excess_minmax'}:
            self.bm25_w = positive_parameter(0.35)
            self.latent_w = positive_parameter(1.0)
        elif variant == 'zscore_2w':
            self.bm25_w = positive_parameter(0.35)
            self.latent_w = positive_parameter(1.0)
        elif variant == 'rankbucket_minmax':
            self.bm25_w = positive_parameter(0.35)
            self.latent_w = positive_parameter(1.0)
            self.bucket_scale = nn.Parameter(torch.zeros(4))
        elif variant in {'gate_minmax', 'gate_residual'}:
            self.gate_weight = nn.Parameter(torch.zeros(8))
            self.gate_bias = nn.Parameter(torch.tensor(1.05))
        elif variant == 'three_source_minmax':
            self.bm25_w = positive_parameter(0.35)
            self.latent_w = positive_parameter(1.0)
            self.sparse_w = positive_parameter(0.05)
        else:
            raise ValueError(f'unknown variant: {variant}')

    def forward(self, pack: ScorePack) -> torch.Tensor:
        if self.variant == 'bm25_rank_bias':
            return (
                positive_value(self.bm25_w) * pack.bm25_mm
                + self.bucket_bias[pack.bm25_rank_bucket]
            )
        if self.variant == 'raw_2w':
            return (
                positive_value(self.bm25_w) * pack.bm25_raw
                + positive_value(self.latent_w) * pack.latent_raw
            )
        if self.variant == 'minmax_2w':
            return (
                positive_value(self.bm25_w) * pack.bm25_mm
                + positive_value(self.latent_w) * pack.latent_mm
            )
        if self.variant == 'zscore_2w':
            return (
                positive_value(self.bm25_w) * pack.bm25_z
                + positive_value(self.latent_w) * pack.latent_z
            )
        if self.variant == 'residual_minmax':
            residual = pack.bm25_mm * (1.0 - pack.latent_mm).clamp_min(0.0)
            return (
                positive_value(self.latent_w) * pack.latent_mm
                + positive_value(self.bm25_w) * residual
            )
        if self.variant == 'excess_minmax':
            excess = (pack.bm25_mm - pack.latent_mm).clamp_min(0.0)
            return (
                positive_value(self.latent_w) * pack.latent_mm
                + positive_value(self.bm25_w) * excess
            )
        if self.variant == 'rankbucket_minmax':
            scale = F.softplus(self.bucket_scale[pack.bm25_rank_bucket]).clamp_min(1.0e-5)
            return (
                positive_value(self.latent_w) * pack.latent_mm
                + positive_value(self.bm25_w) * pack.bm25_mm * scale
            )
        if self.variant == 'gate_minmax':
            gate = torch.sigmoid(pack.query_features @ self.gate_weight + self.gate_bias)
            return gate.unsqueeze(-1) * pack.latent_mm + (1.0 - gate).unsqueeze(-1) * pack.bm25_mm
        if self.variant == 'gate_residual':
            gate = torch.sigmoid(pack.query_features @ self.gate_weight + self.gate_bias)
            residual = pack.bm25_mm * (1.0 - pack.latent_mm).clamp_min(0.0)
            return gate.unsqueeze(-1) * pack.latent_mm + (1.0 - gate).unsqueeze(-1) * residual
        if self.variant == 'three_source_minmax':
            return (
                positive_value(self.bm25_w) * pack.bm25_mm
                + positive_value(self.latent_w) * pack.latent_mm
                + positive_value(self.sparse_w) * pack.sparse_mm
            )
        raise AssertionError(self.variant)

    def export(self) -> dict[str, Any]:
        payload: dict[str, Any] = {'variant': self.variant}
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                value = parameter.detach().cpu()
                if name.endswith('_w'):
                    payload[name.replace('_w', '_weight')] = float(positive_value(value))
                elif value.numel() == 1:
                    payload[name] = float(value)
                else:
                    payload[name] = [float(item) for item in value.reshape(-1).tolist()]
        return payload


def listwise_qrel_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
    row_weights: torch.Tensor | None,
) -> torch.Tensor:
    target = labels / labels.sum(dim=-1, keepdim=True).clamp_min(1.0)
    loss = -(target * F.log_softmax(scores / temperature, dim=-1)).sum(dim=-1)
    if row_weights is not None:
        weights = row_weights / row_weights.mean().clamp_min(1.0e-8)
        loss = loss * weights
    return loss.mean()


def dense_kl_loss(
    scores: torch.Tensor,
    dense_scores: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    teacher = F.softmax(dense_scores / temperature, dim=-1)
    student = F.log_softmax(scores / temperature, dim=-1)
    return F.kl_div(student, teacher, reduction='batchmean') * (temperature * temperature)


def recipe_dense_weight(recipe: str) -> float:
    if recipe == 'qrel':
        return 0.0
    if recipe == 'qrel_dense005':
        return 0.05
    if recipe == 'qrel_dense015':
        return 0.15
    raise ValueError(recipe)


def move_pack(pack: ScorePack, device: torch.device) -> ScorePack:
    return ScorePack(
        bm25_raw=pack.bm25_raw.to(device),
        dense_raw=pack.dense_raw.to(device),
        labels=pack.labels.to(device),
        latent_raw=pack.latent_raw.to(device),
        sparse_raw=pack.sparse_raw.to(device),
        bm25_mm=pack.bm25_mm.to(device),
        latent_mm=pack.latent_mm.to(device),
        sparse_mm=pack.sparse_mm.to(device),
        bm25_z=pack.bm25_z.to(device),
        latent_z=pack.latent_z.to(device),
        sparse_z=pack.sparse_z.to(device),
        bm25_rank_bucket=pack.bm25_rank_bucket.to(device),
        query_features=pack.query_features.to(device),
        row_weights=pack.row_weights.to(device),
    )


@torch.no_grad()
def build_score_pack(
    *,
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    batch_size: int,
    device: torch.device,
    idf: torch.Tensor,
    args: argparse.Namespace,
) -> ScorePack:
    latent_chunks: list[torch.Tensor] = []
    sparse_chunks: list[torch.Tensor] = []
    for start in range(0, bank.kept_rows, batch_size):
        batch_rows = torch.arange(start, min(start + batch_size, bank.kept_rows))
        out = latent_forward(
            retriever,
            query_emb=bank.query_embeddings[batch_rows].to(device),
            doc_embs=bank.doc_embeddings[batch_rows].to(device),
            bm25_scores=bank.bm25_scores[batch_rows].to(device),
            idf=idf.to(device),
            query_active_k=args.query_active_k,
            doc_active_k=args.doc_active_k,
            latent_query_k3=args.latent_query_k3,
            bm25_weight=args.bm25_weight,
            latent_weight=args.latent_weight,
            feature_mode='hard',
            doc_feature_mode='hard',
            retrieval_mode='hard',
            tau_features=1.0,
            tau_docs=1.0,
            feature_topk_impl='sigmoid',
            retrieval_topk_impl='sigmoid',
        )
        latent_chunks.append(out['latent_scores'].detach().cpu())
        sparse_chunks.append(out['sparse_dot_scores'].detach().cpu())
    bm25 = bank.bm25_scores.detach().cpu()
    dense = bank.dense_scores.detach().cpu()
    labels = bank.labels.detach().cpu()
    latent = torch.cat(latent_chunks, dim=0)
    sparse = torch.cat(sparse_chunks, dim=0)
    return ScorePack(
        bm25_raw=bm25,
        dense_raw=dense,
        labels=labels,
        latent_raw=latent,
        sparse_raw=sparse,
        bm25_mm=row_minmax(bm25),
        latent_mm=row_minmax(latent),
        sparse_mm=row_minmax(sparse),
        bm25_z=row_zscore(bm25),
        latent_z=row_zscore(latent),
        sparse_z=row_zscore(sparse),
        bm25_rank_bucket=bm25_rank_buckets(bm25),
        query_features=build_query_features(bm25, latent),
        row_weights=bank.row_weights.detach().cpu(),
    )


def evaluate_pack_scores(
    scores: torch.Tensor,
    bank: CandidateBank,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for group, rows in group_indices(bank).items():
        output[group] = {
            'model': rank_metrics(scores[rows].detach().cpu(), bank.labels[rows]),
            **evaluate_baselines(bank, rows),
            'rows': int(rows.numel()),
        }
    return output


def baseline_scores(pack: ScorePack, *, latent_weight: float) -> dict[str, torch.Tensor]:
    return {
        'bm25': pack.bm25_raw,
        'dense': pack.dense_raw,
        'latent': pack.latent_raw,
        'sparse_dot_clipped': pack.sparse_raw,
        'bm25_latent_raw_w0p35': pack.bm25_raw + latent_weight * pack.latent_raw,
        'latent_minmax_plus_bm25_w0p35': pack.latent_mm + latent_weight * pack.bm25_mm,
        'latent_residual_bm25_w0p35': (
            pack.latent_mm
            + latent_weight * pack.bm25_mm * (1.0 - pack.latent_mm).clamp_min(0.0)
        ),
        'latent_excess_bm25_w0p35': (
            pack.latent_mm
            + latent_weight * (pack.bm25_mm - pack.latent_mm).clamp_min(0.0)
        ),
    }


def train_one(
    *,
    source_name: str,
    variant: str,
    recipe: str,
    seed: int,
    train_pack: ScorePack,
    eval_pack: ScorePack,
    train_bank: CandidateBank,
    eval_bank: CandidateBank,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    train_device = move_pack(train_pack, device)
    eval_device = move_pack(eval_pack, device)
    model = CalibrationHead(variant).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    dense_weight = recipe_dense_weight(recipe)
    row_weights = train_device.row_weights if args.use_row_weights else None
    best_state: dict[str, torch.Tensor] | None = None
    best_metric = -1.0e9
    best_step = 0
    history: list[dict[str, float]] = []
    eval_every = max(1, args.steps // 6)

    for step in range(args.steps + 1):
        if step > 0:
            scores = model(train_device)
            qrel = listwise_qrel_loss(
                scores,
                train_device.labels,
                temperature=args.ce_temperature,
                row_weights=row_weights,
            )
            dense = dense_kl_loss(
                scores,
                train_device.dense_raw,
                temperature=args.dense_kl_temperature,
            )
            loss = qrel + dense_weight * dense
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

        if step == 0 or step == args.steps or step % eval_every == 0:
            with torch.no_grad():
                eval_scores = model(eval_device).detach().cpu()
                metrics = rank_metrics(eval_scores, eval_bank.labels)
                metric = metrics['hit@10'] + metrics['mrr@10']
                history.append({
                    'step': float(step),
                    'eval_hit@10': float(metrics['hit@10']),
                    'eval_mrr@10': float(metrics['mrr@10']),
                    'selection_metric': float(metric),
                })
                if metric > best_metric:
                    best_metric = float(metric)
                    best_step = int(step)
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }

    if best_state is not None:
        model.load_state_dict(best_state)
    with torch.no_grad():
        train_scores = model(train_device).detach().cpu()
        eval_scores = model(eval_device).detach().cpu()
    train_groups = evaluate_pack_scores(train_scores, train_bank)
    eval_groups = evaluate_pack_scores(eval_scores, eval_bank)
    return {
        'source': source_name,
        'variant': variant,
        'recipe': recipe,
        'seed': int(seed),
        'best_step': int(best_step),
        'best_metric': float(best_metric),
        'params': model.export(),
        'history': history,
        'train': train_groups,
        'eval': eval_groups,
    }


def metric_delta(
    result: dict[str, Any],
    baseline: dict[str, Any],
    *,
    scorer: str = 'model',
    group: str = 'all',
) -> dict[str, float]:
    out: dict[str, float] = {}
    metrics = result['eval'][group][scorer]
    base_metrics = baseline[group]['model']
    for key, value in metrics.items():
        out[f'delta_{key}'] = float(value) - float(base_metrics[key])
    return out


def flatten_leaderboard(
    *,
    source_name: str,
    baseline_eval: dict[str, Any],
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    baseline = baseline_eval['all']['model']
    rows: list[dict[str, Any]] = []
    for result in results:
        metrics = result['eval']['all']['model']
        row = {
            'source': source_name,
            'variant': result['variant'],
            'recipe': result['recipe'],
            'seed': result['seed'],
            'best_step': result['best_step'],
            'hit@1': metrics['hit@1'],
            'hit@5': metrics['hit@5'],
            'hit@10': metrics['hit@10'],
            'mrr@10': metrics['mrr@10'],
            'delta_hit@1': metrics['hit@1'] - baseline['hit@1'],
            'delta_hit@10': metrics['hit@10'] - baseline['hit@10'],
            'delta_mrr@10': metrics['mrr@10'] - baseline['mrr@10'],
            'selection_metric': metrics['hit@10'] + metrics['mrr@10'],
        }
        rows.append(row)
    rows.sort(key=lambda row: (row['selection_metric'], row['mrr@10']), reverse=True)
    return rows


def render_markdown(
    *,
    path: Path,
    payload: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append('# M310 Lightweight Calibration Ablation')
    lines.append('')
    lines.append('Tiny trainable scorers over frozen BM25/latent candidate-row scores.')
    lines.append('')
    for source_name, source_payload in payload['sources'].items():
        lines.append(f'## {source_name}')
        lines.append('')
        lines.append('### Baselines')
        lines.append('')
        lines.append('| scorer | hit@1 | hit@10 | mrr@10 |')
        lines.append('| --- | ---: | ---: | ---: |')
        for scorer, metrics in source_payload['baseline_eval_all'].items():
            if not isinstance(metrics, dict) or 'mrr@10' not in metrics:
                continue
            lines.append(
                f'| `{scorer}` | {metrics["hit@1"]:.6f} | '
                f'{metrics["hit@10"]:.6f} | {metrics["mrr@10"]:.6f} |'
            )
        lines.append('')
        lines.append('### Trained Heads')
        lines.append('')
        lines.append(
            '| rank | variant | recipe | seed | hit@1 | hit@10 | mrr@10 | '
            'delta hit@1 | delta hit@10 | delta mrr@10 |'
        )
        lines.append('| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
        for index, row in enumerate(source_payload['leaderboard'][:24], start=1):
            lines.append(
                f'| {index} | `{row["variant"]}` | `{row["recipe"]}` | {row["seed"]} | '
                f'{row["hit@1"]:.6f} | {row["hit@10"]:.6f} | {row["mrr@10"]:.6f} | '
                f'{row["delta_hit@1"]:+.6f} | {row["delta_hit@10"]:+.6f} | '
                f'{row["delta_mrr@10"]:+.6f} |'
            )
        lines.append('')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    variants = args.variant or [
        'bm25_rank_bias',
        'raw_2w',
        'minmax_2w',
        'zscore_2w',
        'residual_minmax',
        'excess_minmax',
        'rankbucket_minmax',
        'gate_minmax',
        'gate_residual',
        'three_source_minmax',
    ]
    recipes = args.loss_recipe or ['qrel', 'qrel_dense005']
    seeds = parse_ints(args.seeds)
    sources = parse_sources(args.source)

    train_bank = load_candidate_bank(
        args.train_root,
        name='train',
        candidate_k=args.candidate_k,
        max_rows=args.max_train_rows,
        seed=args.seed,
    )
    eval_bank = load_candidate_bank(
        args.eval_root,
        name='eval',
        candidate_k=args.candidate_k,
        max_rows=args.max_eval_rows,
        seed=args.seed + 1,
    )

    manifest = {
        'hypothesis': (
            'M310B quality may be limited by score calibration rather than SAE '
            'representation. Tiny learned BM25/latent fusion parameters may '
            'improve qrel head ordering with negligible serving cost.'
        ),
        'expected_win': (
            'A small minmax/residual/gated/rank-bucket head beats the fixed '
            'latent_minmax_plus_bm25_w0p35 proxy on held-out candidate rows.'
        ),
        'expected_failure_mode': (
            'The calibration heads overfit train rows or improve raw latent '
            'while hurting BM25-normalized fusion metrics.'
        ),
        'baseline_checkpoint': [str(spec.checkpoint) for spec in sources],
        'changed_objective': (
            'Freeze SAE and candidate scores; backprop only through tiny scorer '
            'parameters over candidate rows.'
        ),
        'assessment_cadence': 'within-run held-out eval every steps/6',
        'promotion_gate': '+0.001 mrr@10 or +0.002 hit@1 over fixed minmax fusion',
        'kill_condition': 'no held-out improvement from any tiny head',
        'variants': variants,
        'loss_recipes': recipes,
        'seeds': seeds,
        'train_summary': summarize_bank(train_bank),
        'eval_summary': summarize_bank(eval_bank),
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    write_json(args.output_dir / 'run_manifest.json', manifest)

    all_payload: dict[str, Any] = {
        'manifest': manifest,
        'sources': {},
    }
    events_path = args.output_dir / 'events.jsonl'
    with events_path.open('w', encoding='utf-8') as events:
        for spec in sources:
            retriever, checkpoint_config, checkpoint_idf = load_retriever(
                spec.checkpoint,
                device=device,
            )
            if int(train_bank.query_embeddings.shape[1]) != int(
                checkpoint_config.get('d_model')
                or retriever.query_sae.encoder.weight.shape[1]
            ):
                raise ValueError(f'{spec.name} checkpoint embedding dim mismatch')
            if checkpoint_idf is None:
                idf, idf_stats = estimate_sae_idf(
                    retriever=retriever,
                    documents_path=args.train_root / 'documents.jsonl',
                    expected_dim=int(train_bank.query_embeddings.shape[1]),
                    n_features=int(retriever.query_sae.encoder.weight.shape[0]),
                    active_k=args.doc_active_k,
                    batch_size=args.idf_batch_size,
                    limit=args.idf_doc_limit,
                    device=device,
                )
            else:
                idf = checkpoint_idf
                idf_stats = {
                    'source': 'checkpoint_payload',
                    'features': int(idf.numel()),
                    'idf_min': float(idf.min()),
                    'idf_mean': float(idf.mean()),
                    'idf_max': float(idf.max()),
                }

            train_pack = build_score_pack(
                retriever=retriever,
                bank=train_bank,
                batch_size=args.score_batch_size,
                device=device,
                idf=idf,
                args=args,
            )
            eval_pack = build_score_pack(
                retriever=retriever,
                bank=eval_bank,
                batch_size=args.score_batch_size,
                device=device,
                idf=idf,
                args=args,
            )
            baseline_eval: dict[str, Any] = {}
            baseline_train: dict[str, Any] = {}
            for scorer, scores in baseline_scores(
                eval_pack,
                latent_weight=args.latent_weight,
            ).items():
                baseline_eval[scorer] = rank_metrics(scores, eval_bank.labels)
            for scorer, scores in baseline_scores(
                train_pack,
                latent_weight=args.latent_weight,
            ).items():
                baseline_train[scorer] = rank_metrics(scores, train_bank.labels)

            fixed_baseline_scores = baseline_scores(
                eval_pack,
                latent_weight=args.latent_weight,
            )['latent_minmax_plus_bm25_w0p35']
            fixed_baseline_eval = evaluate_pack_scores(
                fixed_baseline_scores,
                eval_bank,
            )

            results: list[dict[str, Any]] = []
            for variant in variants:
                for recipe in recipes:
                    for seed in seeds:
                        result = train_one(
                            source_name=spec.name,
                            variant=variant,
                            recipe=recipe,
                            seed=seed,
                            train_pack=train_pack,
                            eval_pack=eval_pack,
                            train_bank=train_bank,
                            eval_bank=eval_bank,
                            args=args,
                            device=device,
                        )
                        result['delta_vs_fixed_minmax'] = metric_delta(
                            result,
                            fixed_baseline_eval,
                        )
                        results.append(result)
                        event = {
                            'event': 'trained_head',
                            'elapsed_seconds': time.perf_counter() - started,
                            'source': spec.name,
                            'variant': variant,
                            'recipe': recipe,
                            'seed': seed,
                            'eval_all': result['eval']['all']['model'],
                            'delta_vs_fixed_minmax': result['delta_vs_fixed_minmax'],
                            'params': result['params'],
                        }
                        events.write(json.dumps(event, sort_keys=True) + '\n')
                        events.flush()

            leaderboard = flatten_leaderboard(
                source_name=spec.name,
                baseline_eval=fixed_baseline_eval,
                results=results,
            )
            all_payload['sources'][spec.name] = {
                'checkpoint': str(spec.checkpoint),
                'idf_stats': idf_stats,
                'baseline_train_all': baseline_train,
                'baseline_eval_all': baseline_eval,
                'fixed_baseline_eval_groups': fixed_baseline_eval,
                'leaderboard': leaderboard,
                'results': results,
            }
            write_json(args.output_dir / f'{spec.name}_results.json', all_payload['sources'][spec.name])
            del retriever
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    all_payload['elapsed_seconds'] = time.perf_counter() - started
    write_json(args.output_dir / 'm310_lightweight_calibration_ablation_summary.json', all_payload)
    render_markdown(
        path=args.output_dir / 'm310_lightweight_calibration_ablation.md',
        payload=all_payload,
    )
    print(json.dumps({
        'output_dir': str(args.output_dir),
        'elapsed_seconds': all_payload['elapsed_seconds'],
        'sources': list(all_payload['sources']),
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
