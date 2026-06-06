#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from diffsae import AdaptiveTopKSAE, DifferentiableSparseRetriever, SparseDotConfig
from diffsae.losses import (
    k_budget_loss,
    multi_positive_cross_entropy_loss,
    reconstruction_loss,
    score_cross_entropy_loss,
    score_kl_distillation_loss,
    topk_recall_loss,
)
from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    evaluate_baselines,
    group_indices,
    load_candidate_bank,
    rank_metrics,
    summarize_bank,
)
from research_sae_query_adapter import (
    QueryAdapterSAE,
    build_query_adapter_sae,
    freeze_module,
    max_abs_param_diff,
    parameter_count,
    sae_state_from_model_state,
)


DEFAULT_TRAIN_ROOT = Path('/home/huoju/leask/runs/m130-pplx-all-data-candidate-rows')
DEFAULT_EVAL_ROOT = Path('/home/huoju/leask/runs/bm25sae-pplx-all-data-eval-candidate-rows')
DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/bm25sae-pplx16384k96-stageb-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Stage B BM25-aware ranking training for the canonical M130 '
            'bm25sae route.'
        ),
    )
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--run-name', default='bm25sae-pplx16384k96-stageb-v1')
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--n-features', type=int, default=16384)
    parser.add_argument('--feature-k', type=int, default=96)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--st-after', type=int, default=3500)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument(
        '--eval-batch-size',
        type=int,
        default=64,
        help=(
            'Batch size for periodic candidate-surface evaluation. Use 0 to '
            'match --batch-size.'
        ),
    )
    parser.add_argument('--lr', type=float, default=5.0e-5)
    parser.add_argument('--loss-recall', type=float, default=1.0)
    parser.add_argument('--loss-single-ce', type=float, default=0.2)
    parser.add_argument('--loss-multi-ce', type=float, default=0.8)
    parser.add_argument('--loss-teacher-kl', type=float, default=0.25)
    parser.add_argument('--loss-complement', type=float, default=0.35)
    parser.add_argument('--loss-final-hard-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-sae-hard-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-reconstruction', type=float, default=0.02)
    parser.add_argument('--loss-k-budget', type=float, default=0.001)
    parser.add_argument('--loss-scale-regularization', type=float, default=0.0)
    parser.add_argument('--hard-pairwise-top-negatives', type=int, default=32)
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument('--initial-sae-scale', type=float, default=1.0)
    parser.add_argument('--initial-bm25-scale', type=float, default=1.0)
    parser.add_argument(
        '--freeze-fusion-scales',
        action='store_true',
        help=(
            'Keep the global SAE/BM25 fusion scales fixed at their initial '
            'values. This is useful for loss-ablation runs where learned '
            'fusion calibration would otherwise obscure the representation '
            'training signal.'
        ),
    )
    parser.add_argument('--target-sae-scale', type=float, default=1.0)
    parser.add_argument('--target-bm25-scale', type=float, default=1.0)
    parser.add_argument(
        '--fusion-normalize-sae',
        action='store_true',
        help=(
            'Normalize SAE scores before BM25+SAE fusion. The full-corpus '
            'evaluator min-max normalizes source scores, so this option tests '
            'whether candidate-surface scale learning transfers better when '
            'the training geometry matches evaluation.'
        ),
    )
    parser.add_argument(
        '--fusion-bm25-mode',
        choices=['additive', 'residual', 'excess'],
        default='additive',
        help=(
            'How BM25 contributes to the final BM25+SAE score. residual and '
            'excess keep SAE as the primary ordering signal and use BM25 as a '
            'bounded lexical boost instead of an equal additive source.'
        ),
    )
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--eval-every', type=int, default=250)
    parser.add_argument(
        '--save-checkpoint-steps',
        default='',
        help=(
            'Comma-separated eval steps at which to save additional opt-in '
            'checkpoints, e.g. 3000,6000,9000. Empty by default.'
        ),
    )
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument(
        '--weighted-row-sampling',
        action='store_true',
        help=(
            'Sample training rows proportional to row_weight from candidate '
            'rows. M150A2 hard-row training uses this to focus on full-corpus '
            'miss categories without changing the default Stage-B path.'
        ),
    )
    parser.add_argument('--selection-hit-k', type=int, default=10)
    parser.add_argument('--selection-hit-weight', type=float, default=1.0)
    parser.add_argument('--selection-mrr-weight', type=float, default=1.0)
    parser.add_argument('--selection-scale-drift-weight', type=float, default=0.0)
    parser.add_argument(
        '--selection-group',
        default='all',
        help=(
            'Eval group used to choose best checkpoint. Use p1_gap for P1 '
            'query-adapter repair while retaining all/easy guardrails.'
        ),
    )
    parser.add_argument(
        '--selection-guardrail-group',
        action='append',
        default=[],
        help=(
            'Eval group that must stay near its first-eval value before a '
            'checkpoint can become best. Repeat for multiple guardrails.'
        ),
    )
    parser.add_argument(
        '--selection-guardrail-metric',
        default='',
        help='Metric key for guardrails, default mrr@<selection-hit-k>.',
    )
    parser.add_argument(
        '--selection-guardrail-min-delta',
        type=float,
        default=-0.001,
        help=(
            'Minimum allowed guardrail delta versus its first eval value. '
            'Negative values allow small degradation.'
        ),
    )
    parser.add_argument(
        '--query-doc-asymmetry',
        action='store_true',
        help='Use a frozen doc SAE plus a query-side adapter SAE.',
    )
    parser.add_argument(
        '--freeze-doc-sae',
        action='store_true',
        help='Freeze document SAE parameters. Required for P1 q/doc asymmetry.',
    )
    parser.add_argument(
        '--freeze-base-query-sae',
        action='store_true',
        help='Freeze the base query SAE and train only the query adapter.',
    )
    parser.add_argument(
        '--train-query-adapter-only',
        action='store_true',
        help='Validate that only query adapter parameters are trainable.',
    )
    parser.add_argument(
        '--query-adapter',
        choices=['none', 'bias', 'bias_temp', 'lora'],
        default='none',
    )
    parser.add_argument('--query-adapter-rank', type=int, default=16)
    parser.add_argument('--query-adapter-alpha', type=float, default=16.0)
    parser.add_argument('--query-adapter-dropout', type=float, default=0.0)
    parser.add_argument(
        '--query-adapter-gated',
        action='store_true',
        help='Use a query-conditioned scalar gate on LoRA residual logits.',
    )
    parser.add_argument(
        '--query-temperature-mode',
        choices=['scalar', 'per_atom'],
        default='scalar',
    )
    parser.add_argument(
        '--query-adapter-init-std',
        type=float,
        default=0.0,
        help=(
            'Optional tiny non-zero adapter init for preflight activation-diff '
            'checks. Use 0.0 for an exact base initialization.'
        ),
    )
    parser.add_argument(
        '--ignore-init-adapter-state',
        action='store_true',
        help=(
            'Load doc/query base SAE weights from --init-checkpoint but leave '
            'the newly requested query adapter freshly initialized.'
        ),
    )
    add_aim_args(parser)
    return parser.parse_args()


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    lo = scores.amin(dim=-1, keepdim=True)
    hi = scores.amax(dim=-1, keepdim=True)
    return (scores - lo) / (hi - lo).clamp_min(1.0e-8)


def positive_weighted_multi_ce(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    logits = scores / temperature
    positive_logits = logits.masked_fill(~relevant, torch.finfo(logits.dtype).min)
    row_loss = -(torch.logsumexp(positive_logits, dim=-1) - torch.logsumexp(logits, dim=-1))
    weight = row_weight.to(device=scores.device, dtype=scores.dtype).detach()
    return (row_loss * weight).sum() / weight.sum().clamp_min(1.0)


def hard_negative_pairwise_loss(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    *,
    top_negatives: int,
) -> torch.Tensor:
    """Push qrel positives above the hardest false positives in each row.

    Stage A can preserve the dense neighborhood while still compressing
    top-100 scores. This loss is intentionally ranking-first: it does not
    reduce active atoms or fanout, so Stage C can handle cost compression only
    after the useful ordering has been restored.
    """
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    negative = ~relevant
    valid = relevant.any(dim=-1) & negative.any(dim=-1)
    if not bool(valid.any()):
        return scores.sum() * 0.0

    valid_scores = scores[valid]
    valid_relevant = relevant[valid]
    positive_scores = valid_scores.masked_fill(~valid_relevant, -1.0e9)
    negative_scores = valid_scores.masked_fill(valid_relevant, -1.0e9)
    positive_anchor = torch.logsumexp(positive_scores, dim=-1)
    k = min(max(1, int(top_negatives)), valid_scores.size(-1))
    hard_negative_scores = negative_scores.topk(k=k, dim=-1).values
    return F.softplus(
        hard_negative_scores - positive_anchor.unsqueeze(-1),
    ).mean()


def final_bm25_sae_scores(
    sae_scores: torch.Tensor,
    bm25_scores: torch.Tensor,
    *,
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    normalize_sae: bool = False,
    bm25_mode: str = 'additive',
) -> torch.Tensor:
    sae = row_minmax(sae_scores) if normalize_sae else sae_scores
    sae_gate = row_minmax(sae_scores)
    bm25 = row_minmax(bm25_scores)
    if bm25_mode == 'additive':
        bm25_part = bm25
    elif bm25_mode == 'residual':
        # BM25 should fill lexical gaps, not overwrite confident SAE ranking.
        # This keeps high-SAE candidates stable while still allowing BM25-only
        # candidates to enter when SAE has weak evidence.
        bm25_part = bm25 * (1.0 - sae_gate).clamp_min(0.0)
    elif bm25_mode == 'excess':
        # Only reward the part of BM25 evidence that exceeds SAE confidence.
        bm25_part = (bm25 - sae_gate).clamp_min(0.0)
    else:
        raise ValueError(f'unsupported BM25 fusion mode: {bm25_mode}')
    return F.softplus(sae_scale) * sae + F.softplus(bm25_scale) * bm25_part


def build_retriever(
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> DifferentiableSparseRetriever:
    payload = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
    init_config = payload.get('config') or {}
    model_state = payload['model']
    d_model = int(init_config.get('d_model') or init_config.get('input_dim') or 1024)

    if args.query_doc_asymmetry or args.query_adapter != 'none':
        if args.query_adapter == 'none':
            raise ValueError('--query-doc-asymmetry requires --query-adapter != none')
        doc_sae = build_base_sae(
            d_model=d_model,
            n_features=args.n_features,
            feature_k=args.feature_k,
        )
        query_base_sae = build_base_sae(
            d_model=d_model,
            n_features=args.n_features,
            feature_k=args.feature_k,
        )
        doc_sae.load_state_dict(
            sae_state_from_model_state(
                model_state,
                preferred_prefixes=(
                    'doc_sae.',
                    'query_sae.base_sae.',
                    'query_sae.',
                ),
            ),
        )
        query_base_sae.load_state_dict(
            sae_state_from_model_state(
                model_state,
                preferred_prefixes=(
                    'query_sae.base_sae.',
                    'query_sae.',
                    'doc_sae.',
                ),
            ),
        )
        query_sae = build_query_adapter_sae(
            query_base_sae,
            adapter_type=args.query_adapter,
            rank=args.query_adapter_rank,
            alpha=args.query_adapter_alpha,
            dropout=args.query_adapter_dropout,
            gated=bool(getattr(args, 'query_adapter_gated', False)),
            temperature_mode=args.query_temperature_mode,
            init_std=args.query_adapter_init_std,
        )
        retriever = DifferentiableSparseRetriever(
            query_sae=query_sae,
            doc_sae=doc_sae,
            retrieval_k=args.retrieval_k,
            scoring=SparseDotConfig(normalize=True, score_scale=20.0),
        )
        if (
            any(key.startswith('query_sae.adapter.') for key in model_state)
            and not bool(getattr(args, 'ignore_init_adapter_state', False))
        ):
            retriever.load_state_dict(model_state)
        if args.freeze_doc_sae:
            freeze_module(retriever.doc_sae)
        if args.freeze_base_query_sae:
            if isinstance(retriever.query_sae, QueryAdapterSAE):
                freeze_module(retriever.query_sae.base_sae)
            else:
                freeze_module(retriever.query_sae)
        if args.train_query_adapter_only:
            if not isinstance(retriever.query_sae, QueryAdapterSAE):
                raise ValueError(
                    '--train-query-adapter-only requires a QueryAdapterSAE',
                )
            freeze_module(retriever.doc_sae)
            freeze_module(retriever.query_sae.base_sae)
            for parameter in retriever.query_sae.adapter.parameters():
                parameter.requires_grad_(True)
        retriever.to(device)
        return retriever

    sae = build_base_sae(
        d_model=d_model,
        n_features=args.n_features,
        feature_k=args.feature_k,
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        retrieval_k=args.retrieval_k,
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    )
    retriever.load_state_dict(model_state)
    retriever.to(device)
    return retriever


def build_base_sae(
    *,
    d_model: int,
    n_features: int,
    feature_k: int,
) -> AdaptiveTopKSAE:
    return AdaptiveTopKSAE(
        d_model=d_model,
        n_features=n_features,
        fixed_k=feature_k,
        dynamic_k=False,
        k_max=max(feature_k + 1, n_features),
    )


def evaluate_model(
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    rows: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    normalize_sae: bool,
    bm25_mode: str,
) -> dict[str, dict[str, float]]:
    retriever.eval()
    sae_chunks: list[torch.Tensor] = []
    final_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), batch_size):
            batch_rows = rows[start: start + batch_size]
            out = retriever(
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            bm25 = bank.bm25_scores[batch_rows].to(device)
            final = final_bm25_sae_scores(
                out.scores,
                bm25,
                sae_scale=sae_scale,
                bm25_scale=bm25_scale,
                normalize_sae=normalize_sae,
                bm25_mode=bm25_mode,
            )
            sae_chunks.append(out.scores.detach().cpu())
            final_chunks.append(final.detach().cpu())
    retriever.train()
    labels = bank.labels[rows]
    return {
        'bm25_sae_model': rank_metrics(torch.cat(final_chunks, dim=0), labels),
        'sae_model': rank_metrics(torch.cat(sae_chunks, dim=0), labels),
    }


def evaluate_all_groups(
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    *,
    batch_size: int,
    device: torch.device,
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    normalize_sae: bool,
    bm25_mode: str,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for group, rows in group_indices(bank).items():
        output[group] = {
            **evaluate_model(
                retriever,
                bank,
                rows,
                batch_size=batch_size,
                device=device,
                sae_scale=sae_scale,
                bm25_scale=bm25_scale,
                normalize_sae=normalize_sae,
                bm25_mode=bm25_mode,
            ),
            **evaluate_baselines(bank, rows),
            'rows': int(rows.numel()),
        }
    return output


def sample_positions(
    rows: torch.Tensor,
    *,
    batch_size: int,
    bank: CandidateBank,
    weighted: bool,
) -> torch.Tensor:
    if not weighted:
        return rows[torch.randint(0, rows.numel(), (batch_size,))]
    weights = bank.row_weights[rows].float().clamp_min(0.0)
    if float(weights.sum()) <= 0.0:
        return rows[torch.randint(0, rows.numel(), (batch_size,))]
    offsets = torch.multinomial(
        weights,
        num_samples=batch_size,
        replacement=True,
    )
    return rows[offsets]


def selection_metric(
    groups: dict[str, Any],
    *,
    group: str,
    hit_k: int,
    hit_weight: float,
    mrr_weight: float,
    scale_drift: float = 0.0,
    scale_drift_weight: float = 0.0,
) -> float:
    if group not in groups:
        raise KeyError(f'missing selection group: {group}')
    metrics = groups[group]['bm25_sae_model']
    hit_key = f'hit@{hit_k}'
    mrr_key = f'mrr@{hit_k}'
    if hit_key not in metrics:
        raise KeyError(f'missing selection metric: {hit_key}')
    if mrr_key not in metrics:
        raise KeyError(f'missing selection metric: {mrr_key}')
    return (
        float(hit_weight) * float(metrics[hit_key])
        + float(mrr_weight) * float(metrics[mrr_key])
        - float(scale_drift_weight) * float(scale_drift)
    )


def metric_value(
    groups: dict[str, Any],
    *,
    group: str,
    model: str,
    metric: str,
) -> float:
    if group not in groups:
        raise KeyError(f'missing metric group: {group}')
    if model not in groups[group]:
        raise KeyError(f'missing metric model: {group}.{model}')
    metrics = groups[group][model]
    if metric not in metrics:
        raise KeyError(f'missing metric: {group}.{model}.{metric}')
    return float(metrics[metric])


def flatten_numeric_metrics(
    payload: dict[str, Any],
    *,
    prefix: str = '',
) -> dict[str, float]:
    output: dict[str, float] = {}
    for key, value in payload.items():
        name = f'{prefix}/{key}' if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            output[name] = float(value)
        elif isinstance(value, dict):
            output.update(flatten_numeric_metrics(value, prefix=name))
    return output


def trainable_parameter_names(module: torch.nn.Module) -> list[str]:
    return [
        name
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    ]


def query_doc_asymmetry_sanity(
    *,
    args: argparse.Namespace,
    retriever: DifferentiableSparseRetriever,
    train: CandidateBank,
    device: torch.device,
) -> dict[str, Any]:
    trainable_names = trainable_parameter_names(retriever)
    payload: dict[str, Any] = {
        'doc_trainable_params': parameter_count(
            retriever.doc_sae,
            trainable_only=True,
        ),
        'query_adapter': args.query_adapter,
        'query_adapter_alpha': args.query_adapter_alpha,
        'query_adapter_dropout': args.query_adapter_dropout,
        'query_adapter_gated': bool(getattr(args, 'query_adapter_gated', False)),
        'query_adapter_init_std': args.query_adapter_init_std,
        'query_adapter_rank': args.query_adapter_rank,
        'query_doc_asymmetry': bool(args.query_doc_asymmetry),
        'query_temperature_mode': args.query_temperature_mode,
        'retriever_trainable_params': parameter_count(
            retriever,
            trainable_only=True,
        ),
        'retriever_total_params': parameter_count(retriever),
        'trainable_parameter_names': trainable_names,
    }

    if isinstance(retriever.query_sae, QueryAdapterSAE):
        query_base = retriever.query_sae.base_sae
        payload.update(
            {
                'query_adapter_trainable_params': parameter_count(
                    retriever.query_sae.adapter,
                    trainable_only=True,
                ),
                'query_base_doc_param_max_abs_diff': max_abs_param_diff(
                    query_base,
                    retriever.doc_sae,
                ),
                'query_base_trainable_params': parameter_count(
                    query_base,
                    trainable_only=True,
                ),
            },
        )
        with torch.no_grad():
            rows = torch.arange(
                min(8, train.kept_rows),
                dtype=torch.long,
            )
            sample = train.query_embeddings[rows].to(device)
            base_pre = query_base.encoder(sample)
            adapted = retriever.query_sae.encode(sample, mode='hard')
            payload['query_preactivation_diff_max_abs'] = float(
                (adapted.preactivations - base_pre).abs().max().detach().cpu(),
            )
            payload['query_activation_diff_l1'] = float(
                (
                    adapted.activations
                    - query_base.encode(sample, mode='hard').activations
                ).abs().sum().detach().cpu(),
            )
    else:
        payload.update(
            {
                'query_adapter_trainable_params': 0,
                'query_base_doc_param_max_abs_diff': 0.0,
                'query_base_trainable_params': parameter_count(
                    retriever.query_sae,
                    trainable_only=True,
                ),
                'query_preactivation_diff_max_abs': 0.0,
                'query_activation_diff_l1': 0.0,
            },
        )

    if args.query_doc_asymmetry:
        if not isinstance(retriever.query_sae, QueryAdapterSAE):
            raise ValueError('query-doc asymmetry requires QueryAdapterSAE')
        if args.freeze_doc_sae and payload['doc_trainable_params'] != 0:
            raise ValueError('doc_sae parameters are not frozen')
        if (
            args.freeze_base_query_sae
            and payload['query_base_trainable_params'] != 0
        ):
            raise ValueError('base query SAE parameters are not frozen')
        if (
            args.train_query_adapter_only
            and not all(name.startswith('query_sae.adapter.') for name in trainable_names)
        ):
            raise ValueError(
                '--train-query-adapter-only left non-adapter retriever '
                f'parameters trainable: {trainable_names}',
            )
        if payload['query_adapter_trainable_params'] <= 0:
            raise ValueError('query adapter has no trainable parameters')
        if (
            args.query_adapter_init_std > 0.0
            and payload['query_preactivation_diff_max_abs'] <= 0.0
        ):
            raise ValueError('query adapter init produced no query logit diff')

    return payload


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    retriever: DifferentiableSparseRetriever,
    event: dict[str, Any],
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    train: CandidateBank,
    eval_bank: CandidateBank,
    sanity: dict[str, Any],
) -> dict[str, Any]:
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            'd_model': int(
                getattr(
                    retriever.query_sae,
                    'd_model',
                    getattr(retriever.doc_sae, 'd_model', 1024),
                ),
            ),
            'fusion_bm25_mode': str(args.fusion_bm25_mode),
            'fusion_normalize_sae': bool(args.fusion_normalize_sae),
            'model_family': 'bm25sae',
            'p1_sanity': sanity,
            'query_adapter_trainable_params': int(
                sanity.get('query_adapter_trainable_params') or 0,
            ),
            'query_doc_asymmetry': bool(args.query_doc_asymmetry),
            'score_fusion_bm25_weight': float(F.softplus(bm25_scale).detach().cpu()),
            'score_fusion_sae_weight': float(F.softplus(sae_scale).detach().cpu()),
            'stage': 'stage_b_bm25_aware_ranking',
        },
    )
    return {
        'best_event': event,
        'config': config,
        'eval_summary': summarize_bank(eval_bank),
        'model': retriever.state_dict(),
        'train_summary': summarize_bank(train),
    }


def scale_init(value: float) -> torch.Tensor:
    raw = max(1.0e-6, float(value))
    return torch.tensor(math_log_expm1(raw), dtype=torch.float32)


def math_log_expm1(value: float) -> float:
    return torch.log(torch.expm1(torch.tensor(value))).item()


def parse_checkpoint_steps(raw: str) -> set[int]:
    steps: set[int] = set()
    if not raw:
        return steps
    for chunk in raw.split(','):
        value = chunk.strip()
        if not value:
            continue
        try:
            step = int(value)
        except ValueError as exc:
            raise ValueError(
                f'--save-checkpoint-steps must contain integers: {raw!r}',
            ) from exc
        if step <= 0:
            raise ValueError(
                f'--save-checkpoint-steps must be positive: {raw!r}',
            )
        steps.add(step)
    return steps


def scale_regularization(
    *,
    sae_scale: torch.Tensor,
    bm25_scale: torch.Tensor,
    target_sae: float,
    target_bm25: float,
) -> torch.Tensor:
    if target_sae <= 0.0 or target_bm25 <= 0.0:
        raise ValueError('target fusion scales must be positive')
    current_sae = F.softplus(sae_scale).clamp_min(1.0e-8)
    current_bm25 = F.softplus(bm25_scale).clamp_min(1.0e-8)
    target_sae_tensor = torch.tensor(
        float(target_sae),
        dtype=current_sae.dtype,
        device=current_sae.device,
    )
    target_bm25_tensor = torch.tensor(
        float(target_bm25),
        dtype=current_bm25.dtype,
        device=current_bm25.device,
    )
    sae_drift = torch.log(current_sae / target_sae_tensor)
    bm25_drift = torch.log(current_bm25 / target_bm25_tensor)
    return sae_drift.square() + bm25_drift.square()


def resolve_device(name: str) -> torch.device:
    requested = name.lower()
    if requested == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    if requested == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    if requested == 'mps' and not torch.backends.mps.is_available():
        return torch.device('cpu')
    return torch.device(name)


def main() -> int:
    args = parse_args()
    if not (
        str(args.run_name).startswith('bm25sae-')
        or str(args.run_name).startswith('ii42-')
    ):
        raise ValueError(
            'M130 mainline run names must start with bm25sae- or ii42-',
        )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.eval_batch_size < 0:
        raise ValueError('--eval-batch-size must be non-negative')
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train = load_candidate_bank(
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
    retriever = build_retriever(args=args, device=device)
    sanity = query_doc_asymmetry_sanity(
        args=args,
        retriever=retriever,
        train=train,
        device=device,
    )
    write_json(args.output_dir / 'p1_query_doc_asymmetry_sanity.json', sanity)
    sae_scale = torch.nn.Parameter(scale_init(args.initial_sae_scale).to(device))
    bm25_scale = torch.nn.Parameter(scale_init(args.initial_bm25_scale).to(device))
    retriever_trainable_params = [
        parameter for parameter in retriever.parameters() if parameter.requires_grad
    ]
    if not retriever_trainable_params:
        raise ValueError('retriever has no trainable parameters')
    optimizer_groups: list[dict[str, Any]] = [{'params': retriever_trainable_params}]
    if args.freeze_fusion_scales:
        sae_scale.requires_grad_(False)
        bm25_scale.requires_grad_(False)
    else:
        optimizer_groups.append(
            {'params': [sae_scale, bm25_scale], 'weight_decay': 0.0},
        )
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        lr=args.lr,
        weight_decay=1.0e-4,
    )

    train_rows = torch.arange(train.kept_rows, dtype=torch.long)
    eval_batch_size = args.eval_batch_size or args.batch_size
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    best_path = args.output_dir / 'bm25sae_stageb_best.pt'
    checkpoint_steps = parse_checkpoint_steps(args.save_checkpoint_steps)
    saved_step_checkpoints: dict[str, str] = {}
    guardrail_baselines: dict[str, float] = {}
    events_path = args.output_dir / 'events.jsonl'
    tracking_run = make_aim_run(
        args=args,
        run_kind='m130_bm25sae_stage_b_train',
        hparams={
            **vars(args),
            'eval_summary': summarize_bank(eval_bank),
            'p1_sanity': sanity,
            'train_summary': summarize_bank(train),
        },
    )

    try:
        with events_path.open('w', encoding='utf-8') as event_handle:
            for step in range(1, args.steps + 1):
                positions = sample_positions(
                    train_rows,
                    batch_size=args.batch_size,
                    bank=train,
                    weighted=args.weighted_row_sampling,
                )
                progress = step / max(1, args.steps)
                tau = 0.35 + (1.0 - 0.35) * (1.0 - progress)
                mode = 'soft' if step < args.st_after else 'straight_through'
                query = train.query_embeddings[positions].to(device)
                docs = train.doc_embeddings[positions].to(device)
                labels = train.labels[positions].to(device)
                positive = train.positive_index[positions].to(device)
                dense_scores = train.dense_scores[positions].to(device)
                bm25_scores = train.bm25_scores[positions].to(device)
                out = retriever(
                    query_emb=query,
                    doc_embs=docs,
                    feature_mode=mode,
                    retrieval_mode=mode,
                    tau_features=tau,
                    tau_docs=tau,
                )
                final_scores = final_bm25_sae_scores(
                    out.scores,
                    bm25_scores,
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=args.fusion_normalize_sae,
                    bm25_mode=args.fusion_bm25_mode,
                )
                bm25_norm = row_minmax(bm25_scores)
                positive_bm25 = (bm25_norm * labels).amax(dim=-1).clamp(0.0, 1.0)
                complement_weight = 1.0 - positive_bm25

                query_target = query.unsqueeze(0) if query.ndim == 1 else query
                doc_recon = retriever.doc_sae.reconstruct(
                    out.docs.z.reshape(-1, out.docs.z.size(-1)),
                ).reshape_as(docs)
                query_recon = retriever.query_sae.reconstruct(out.query.z)
                loss_reconstruction = (
                    reconstruction_loss(query_target, query_recon)
                    + reconstruction_loss(docs, doc_recon)
                )
                loss_recall = topk_recall_loss(out.retrieval_mask, labels)
                loss_single = score_cross_entropy_loss(
                    final_scores,
                    positive,
                    temperature=args.ce_temperature,
                )
                loss_multi = multi_positive_cross_entropy_loss(
                    final_scores,
                    labels,
                    temperature=args.ce_temperature,
                )
                loss_teacher = score_kl_distillation_loss(
                    final_scores,
                    dense_scores,
                    temperature=args.distill_temperature,
                )
                loss_final_hard = hard_negative_pairwise_loss(
                    final_scores,
                    labels,
                    top_negatives=args.hard_pairwise_top_negatives,
                )
                loss_sae_hard = hard_negative_pairwise_loss(
                    out.scores,
                    labels,
                    top_negatives=args.hard_pairwise_top_negatives,
                )
                loss_complement = positive_weighted_multi_ce(
                    out.scores,
                    labels,
                    complement_weight,
                    temperature=args.ce_temperature,
                )
                loss_k = (
                    k_budget_loss(out.query.k, target_mean_k=float(args.feature_k))
                    + k_budget_loss(out.docs.k, target_mean_k=float(args.feature_k))
                )
                loss_scale = scale_regularization(
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    target_sae=args.target_sae_scale,
                    target_bm25=args.target_bm25_scale,
                )
                loss = (
                    args.loss_recall * loss_recall
                    + args.loss_single_ce * loss_single
                    + args.loss_multi_ce * loss_multi
                    + args.loss_teacher_kl * loss_teacher
                    + args.loss_complement * loss_complement
                    + args.loss_final_hard_pairwise * loss_final_hard
                    + args.loss_sae_hard_pairwise * loss_sae_hard
                    + args.loss_reconstruction * loss_reconstruction
                    + args.loss_k_budget * loss_k
                    + args.loss_scale_regularization * loss_scale
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(retriever_trainable_params, 1.0)
                optimizer.step()

                should_eval = (
                    step == 1
                    or step == args.steps
                    or (args.eval_every > 0 and step % args.eval_every == 0)
                )
                if not should_eval:
                    continue
                eval_groups = evaluate_all_groups(
                    retriever,
                    eval_bank,
                    batch_size=eval_batch_size,
                    device=device,
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=args.fusion_normalize_sae,
                    bm25_mode=args.fusion_bm25_mode,
                )
                train_groups = evaluate_all_groups(
                    retriever,
                    train,
                    batch_size=eval_batch_size,
                    device=device,
                    sae_scale=sae_scale,
                    bm25_scale=bm25_scale,
                    normalize_sae=args.fusion_normalize_sae,
                    bm25_mode=args.fusion_bm25_mode,
                )
                metric = selection_metric(
                    eval_groups,
                    group=args.selection_group,
                    hit_k=args.selection_hit_k,
                    hit_weight=args.selection_hit_weight,
                    mrr_weight=args.selection_mrr_weight,
                    scale_drift=float(loss_scale.detach().cpu()),
                    scale_drift_weight=args.selection_scale_drift_weight,
                )
                guardrail_metric = (
                    args.selection_guardrail_metric
                    or f'mrr@{args.selection_hit_k}'
                )
                guardrails: dict[str, Any] = {}
                guardrail_pass = True
                for group in args.selection_guardrail_group:
                    value = metric_value(
                        eval_groups,
                        group=group,
                        model='bm25_sae_model',
                        metric=guardrail_metric,
                    )
                    baseline = guardrail_baselines.setdefault(group, value)
                    threshold = baseline + args.selection_guardrail_min_delta
                    passed = value >= threshold
                    guardrail_pass = guardrail_pass and passed
                    guardrails[group] = {
                        'baseline': float(baseline),
                        'delta': float(value - baseline),
                        'metric': guardrail_metric,
                        'min_delta': float(args.selection_guardrail_min_delta),
                        'pass': bool(passed),
                        'threshold': float(threshold),
                        'value': float(value),
                    }
                selection_candidate_metric = (
                    float(metric) if guardrail_pass else -1.0e30
                )
                event = {
                    'elapsed_seconds': time.perf_counter() - started,
                    'event': 'eval',
                    'loss': float(loss.detach().cpu()),
                    'loss_complement': float(loss_complement.detach().cpu()),
                    'loss_final_hard_pairwise': float(
                        loss_final_hard.detach().cpu(),
                    ),
                    'loss_k_budget': float(loss_k.detach().cpu()),
                    'loss_multi_ce': float(loss_multi.detach().cpu()),
                    'loss_recall': float(loss_recall.detach().cpu()),
                    'loss_reconstruction': float(loss_reconstruction.detach().cpu()),
                    'loss_scale_regularization': float(loss_scale.detach().cpu()),
                    'loss_sae_hard_pairwise': float(
                        loss_sae_hard.detach().cpu(),
                    ),
                    'loss_single_ce': float(loss_single.detach().cpu()),
                    'loss_teacher_kl': float(loss_teacher.detach().cpu()),
                    'mode': mode,
                    'scale_bm25': float(F.softplus(bm25_scale).detach().cpu()),
                    'scale_sae': float(F.softplus(sae_scale).detach().cpu()),
                    'selection_candidate_metric': selection_candidate_metric,
                    'selection_group': str(args.selection_group),
                    'selection_guardrail_pass': bool(guardrail_pass),
                    'selection_guardrails': guardrails,
                    'selection_metric': float(metric),
                    'step': step,
                    'tau': tau,
                    'eval': eval_groups,
                    'train': {'all': train_groups['all']},
                }
                event_handle.write(json.dumps(event, sort_keys=True) + '\n')
                event_handle.flush()
                print(json.dumps(event, sort_keys=True), flush=True)
                track_aim_metrics(
                    tracking_run,
                    flatten_numeric_metrics(event),
                    step=step,
                    context={'stage': 'stage_b'},
                )
                if step in checkpoint_steps:
                    step_path = args.output_dir / f'bm25sae_stageb_step{step}.pt'
                    torch.save(
                        checkpoint_payload(
                            args=args,
                            retriever=retriever,
                            event=event,
                            sae_scale=sae_scale,
                            bm25_scale=bm25_scale,
                            train=train,
                            eval_bank=eval_bank,
                            sanity=sanity,
                        ),
                        step_path,
                    )
                    saved_step_checkpoints[str(step)] = str(step_path)
                if selection_candidate_metric > best_metric:
                    best_metric = float(selection_candidate_metric)
                    best_event = event
                    torch.save(
                        checkpoint_payload(
                            args=args,
                            retriever=retriever,
                            event=event,
                            sae_scale=sae_scale,
                            bm25_scale=bm25_scale,
                            train=train,
                            eval_bank=eval_bank,
                            sanity=sanity,
                        ),
                        best_path,
                    )
    finally:
        close_aim_run(tracking_run)

    summary = {
        'best_event': best_event,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'elapsed_seconds': time.perf_counter() - started,
        'run_name': args.run_name,
        'saved_step_checkpoints': saved_step_checkpoints,
    }
    write_json(args.output_dir / 'bm25sae_stageb_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
