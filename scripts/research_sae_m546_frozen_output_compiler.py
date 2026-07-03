#!/usr/bin/env python3
"""M546 frozen dense-root output compiler.

M544/M545 showed that weak support pressure around a row-faithful checkpoint is
not enough.  M546 restates the first-stage goal more narrowly:

    document text -> frozen PPLX dense root -> trainable output compiler
                  -> deterministic dense-derived posting

The dense root and dense head are frozen by default.  Queries, qrels, BM25,
route positives, candidate ranking, and ranking losses are intentionally
excluded.  This script answers one question: can a small output compiler turn
the existing dense model output into the posting surface we already know how to
derive from dense coordinates?
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m526_corpus_posting_teacher_fit as m526
import research_sae_m534_tied_dense_product_distill as m534
import research_sae_m536_overcomplete_corpus_product_distill as m536
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import parse_csv


DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m546-frozen-output-compiler')
DEFAULT_TASKS = 'FiQA2018,ArguAna,SCIDOCS,TRECCOVID'
TARGET_MODES = ('dense_signed', 'doc_pca_signed', 'm549_tail768_signed')


class FrozenOutputCompiler(nn.Module):
    """Freeze dense semantics and train only the posting output compiler."""

    def __init__(
        self,
        *,
        base_model: Any,
        compiler_hidden_dims: int,
        compiler_mode: str,
        delta_scale: float,
        dense_dims: int,
        dropout: float,
        train_dense_head: bool,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.compiler_mode = compiler_mode
        self.delta_scale = float(delta_scale)
        hidden_dims = int(base_model.config.hidden_size)
        self.dense_head = nn.Linear(hidden_dims, dense_dims, bias=False)
        if hidden_dims == dense_dims:
            with torch.no_grad():
                self.dense_head.weight.copy_(torch.eye(dense_dims))
        elif not train_dense_head:
            raise ValueError(
                'hidden dims differ from dense dims; enable --train-dense-head '
                'or use a dense root whose output dimension matches target',
            )
        if compiler_hidden_dims > 0:
            self.compiler = nn.Sequential(
                nn.LayerNorm(dense_dims),
                nn.Dropout(dropout),
                nn.Linear(dense_dims, compiler_hidden_dims),
                nn.GELU(),
                nn.LayerNorm(compiler_hidden_dims),
                nn.Dropout(dropout),
                nn.Linear(compiler_hidden_dims, dense_dims, bias=False),
            )
            if compiler_mode == 'delta':
                with torch.no_grad():
                    self.compiler[-1].weight.zero_()
        else:
            self.compiler = nn.Linear(dense_dims, dense_dims, bias=False)
            with torch.no_grad():
                if compiler_mode == 'delta':
                    self.compiler.weight.zero_()
                else:
                    self.compiler.weight.copy_(torch.eye(dense_dims))
        self.log_gamma = nn.Parameter(torch.zeros(()))
        if compiler_mode != 'monotonic_power':
            self.log_gamma.requires_grad = False
        else:
            for parameter in self.compiler.parameters():
                parameter.requires_grad = False

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = m509.mean_pool(outputs.last_hidden_state, attention_mask)
        hidden = F.normalize(hidden.float(), dim=1, eps=1.0e-12)
        dense = self.dense_head(hidden)
        dense = F.normalize(dense, dim=1, eps=1.0e-12)
        if self.compiler_mode == 'monotonic_power':
            gamma = torch.exp(self.log_gamma).clamp(0.01, 100.0)
            magnitude = dense.abs().clamp_min(1.0e-12).pow(gamma)
            support = dense.sign() * magnitude
        elif self.compiler_mode == 'delta':
            support = dense + self.delta_scale * self.compiler(dense)
        else:
            support = self.compiler(dense)
        return dense, support


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M546 frozen dense-root output compiler.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--target-mode', choices=TARGET_MODES,
                        default='dense_signed')
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument('--model-revision', default=None)
    parser.add_argument('--fix-mistral-regex', action='store_true')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--compiler-hidden-dims', type=int, default=0)
    parser.add_argument(
        '--compiler-mode',
        choices=('linear', 'delta', 'monotonic_power'),
        default='linear',
    )
    parser.add_argument('--delta-scale', type=float, default=0.1)
    parser.add_argument('--dropout', type=float, default=0.02)
    parser.add_argument('--train-dense-head', action='store_true')
    parser.add_argument('--max-doc-rows-per-task', type=int, default=20000)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--train-batch-size', type=int, default=8)
    parser.add_argument('--project-batch-size', type=int, default=16)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--log-every-steps', type=int, default=1000)
    parser.add_argument('--max-train-steps', type=int, default=0)
    parser.add_argument('--eval-every-steps', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--eval-every-epochs', type=int, default=1)
    parser.add_argument('--eval-prefixes', default='128,160,192,224,256,384,512')
    parser.add_argument('--selection-prefix', type=int, default=256)
    parser.add_argument('--selection-mode',
                        choices=('support_first', 'kl_first'),
                        default='support_first')
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--dense-head-learning-rate', type=float, default=1.0e-5)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--support-cosine-weight', type=float, default=2.0)
    parser.add_argument('--support-mse-weight', type=float, default=0.5)
    parser.add_argument('--soft-support-kl-weight', type=float, default=0.75)
    parser.add_argument('--active-magnitude-weight', type=float, default=1.0)
    parser.add_argument('--active-rank-weight', type=float, default=0.0)
    parser.add_argument('--active-rank-margin', type=float, default=0.01)
    parser.add_argument('--active-rank-temperature', type=float, default=0.05)
    parser.add_argument('--active-rank-negatives', type=int, default=128)
    parser.add_argument('--active-rank-negative-pool',
                        choices=('support', 'global'), default='support')
    parser.add_argument('--active-boundary-weight', type=float, default=0.0)
    parser.add_argument('--active-boundary-margin', type=float, default=0.005)
    parser.add_argument('--active-boundary-temperature', type=float,
                        default=0.05)
    parser.add_argument('--active-boundary-negatives', type=int, default=32)
    parser.add_argument('--inactive-weight', type=float, default=0.02)
    parser.add_argument('--sign-weight', type=float, default=0.25)
    parser.add_argument('--dense-cosine-weight', type=float, default=0.0)
    parser.add_argument('--dense-mse-weight', type=float, default=0.0)
    parser.add_argument('--identity-anchor-weight', type=float, default=0.0)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--sign-temperature', type=float, default=0.05)
    parser.add_argument('--stop-on-initial-regression', action='store_true')
    parser.add_argument('--active-floor-selection', action='store_true')
    parser.add_argument('--active-floor-tolerance', type=float, default=0.0)
    parser.add_argument('--support-floor-selection', action='store_true')
    parser.add_argument('--support-floor-tolerance', type=float, default=0.0)
    parser.add_argument('--kl-improvement-selection', action='store_true')
    parser.add_argument('--kl-improvement-tolerance', type=float, default=0.0)
    parser.add_argument('--regression-support-cosine-drop', type=float,
                        default=0.002)
    parser.add_argument('--regression-active-recall-drop', type=float,
                        default=0.02)
    parser.add_argument('--regression-soft-kl-rise', type=float,
                        default=0.05)
    parser.add_argument('--seed', type=int, default=5460)
    parser.add_argument('--json-name',
                        default='m546_frozen_output_compiler.json')
    parser.add_argument('--report-name',
                        default='m546_frozen_output_compiler.md')
    parser.add_argument(
        '--checkpoint-name',
        default='',
        help='Optional compiler checkpoint filename for the selected epoch.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m546] {message}', flush=True)


def build_model(
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[FrozenOutputCompiler, Any, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        **m509.tokenizer_load_kwargs(args),
    )
    load_kwargs = m509.model_load_kwargs(args)
    try:
        base_model = AutoModel.from_pretrained(
            args.model_name,
            attn_implementation='eager',
            **load_kwargs,
        )
    except TypeError:
        base_model = AutoModel.from_pretrained(args.model_name, **load_kwargs)

    m509.configure_trainable_layers(base_model, 0)
    model = FrozenOutputCompiler(
        base_model=base_model,
        compiler_hidden_dims=args.compiler_hidden_dims,
        compiler_mode=args.compiler_mode,
        delta_scale=args.delta_scale,
        dense_dims=dense_dims,
        dropout=args.dropout,
        train_dense_head=args.train_dense_head,
    )
    for parameter in model.base_model.parameters():
        parameter.requires_grad = False
    for parameter in model.dense_head.parameters():
        parameter.requires_grad = args.train_dense_head
    metadata = {
        'compiler_hidden_dims': args.compiler_hidden_dims,
        'compiler_mode': args.compiler_mode,
        'dense_root': 'frozen',
        'delta_scale': args.delta_scale,
        'dropout': args.dropout,
        'output_compiler': (
            'monotonic_power'
            if args.compiler_mode == 'monotonic_power'
            else
            'delta_residual'
            if args.compiler_mode == 'delta'
            else 'linear_identity_init'
            if args.compiler_hidden_dims <= 0
            else 'mlp'
        ),
        'train_dense_head': bool(args.train_dense_head),
        'training_stage': 'frozen_dense_root_output_compiler',
    }
    return model, tokenizer, metadata


def optimizer_groups(
    model: FrozenOutputCompiler,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    compiler_params = [
        parameter
        for parameter in model.compiler.parameters()
        if parameter.requires_grad
    ]
    groups = []
    if compiler_params:
        groups.append({
            'lr': args.learning_rate,
            'params': compiler_params,
        })
    if model.log_gamma.requires_grad:
        groups.append({
            'lr': args.learning_rate,
            'params': [model.log_gamma],
        })
    dense_params = [
        parameter
        for parameter in model.dense_head.parameters()
        if parameter.requires_grad
    ]
    if dense_params:
        groups.append({
            'lr': args.dense_head_learning_rate,
            'params': dense_params,
        })
    return groups


def collate_rows(
    rows: Sequence[m526.CorpusRow],
    *,
    args: argparse.Namespace,
    tokenizer: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    texts = [row.text[:args.max_chars] for row in rows]
    encoded = tokenizer(
        texts,
        max_length=args.max_seq_length,
        padding=True,
        truncation=True,
        return_tensors='pt',
    )
    dense_targets = torch.tensor(
        m526.l2_normalize(
            np.asarray([row.dense_target for row in rows], dtype=np.float32),
        ),
        dtype=torch.float32,
    )
    support_targets = torch.tensor(
        np.asarray([row.support_target for row in rows], dtype=np.float32),
        dtype=torch.float32,
    )
    return (
        encoded['input_ids'],
        encoded['attention_mask'],
        dense_targets,
        support_targets,
    )


def compiler_losses(
    *,
    args: argparse.Namespace,
    dense_pred: torch.Tensor,
    dense_target: torch.Tensor,
    support_pred: torch.Tensor,
    support_target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    dense_target = F.normalize(dense_target, dim=1, eps=1.0e-12)
    support_target = F.normalize(support_target, dim=1, eps=1.0e-12)
    support_norm = F.normalize(support_pred, dim=1, eps=1.0e-12)
    dense_cosine = 1.0 - torch.sum(dense_pred * dense_target, dim=1).mean()
    dense_mse = F.mse_loss(dense_pred, dense_target)
    identity_anchor = F.mse_loss(support_pred, dense_pred.detach())
    support_cosine = 1.0 - torch.sum(
        support_norm * support_target,
        dim=1,
    ).mean()
    support_mse = F.mse_loss(support_pred, support_target)
    support_mask = m526.active_mask(support_target, args.support_prefix)
    active_mask = m526.active_mask(support_target, args.active_dims)
    active_bool = active_mask.bool()
    if args.active_rank_negative_pool == 'global':
        negative_bool = ~active_bool
    else:
        negative_bool = support_mask.bool() & ~active_bool
    target_probs = m536.soft_support_target(
        support_target,
        support_mask=support_mask,
        temperature=args.support_temperature,
    )
    pred_log_probs = F.log_softmax(
        support_pred.abs() / max(args.support_temperature, 1.0e-6),
        dim=1,
    )
    soft_support_kl = F.kl_div(
        pred_log_probs,
        target_probs,
        reduction='batchmean',
    )
    active_magnitude = F.mse_loss(
        support_pred * active_mask,
        support_target * active_mask,
    )
    active_boundary = support_pred.new_tensor(0.0)
    active_rank = support_pred.new_tensor(0.0)
    if args.active_rank_weight > 0.0 or args.active_boundary_weight > 0.0:
        pred_abs = support_pred.abs()
        max_negatives = int(negative_bool.sum(dim=1).min().detach().cpu())
        negative_scores = pred_abs.masked_fill(~negative_bool, -1.0e9)
        if args.active_rank_weight > 0.0:
            active_scores = pred_abs.masked_select(active_bool)
            active_scores = active_scores.view(pred_abs.shape[0], -1)
            rank_neg_count = max(
                1,
                min(args.active_rank_negatives, max_negatives),
            )
            top_negative_scores = negative_scores.topk(
                k=rank_neg_count,
                dim=1,
            ).values
            rank_gap = (
                top_negative_scores.unsqueeze(2)
                - active_scores.unsqueeze(1)
                + args.active_rank_margin
            )
            rank_gap = rank_gap / max(args.active_rank_temperature, 1.0e-6)
            active_rank = F.softplus(rank_gap).mean()
            active_rank = active_rank * args.active_rank_temperature
        if args.active_boundary_weight > 0.0:
            boundary_neg_count = max(
                1,
                min(args.active_boundary_negatives, max_negatives),
            )
            weakest_active = pred_abs.masked_fill(~active_bool, 1.0e9)
            weakest_active = weakest_active.min(dim=1).values
            top_boundary_negatives = negative_scores.topk(
                k=boundary_neg_count,
                dim=1,
            ).values
            boundary_gap = (
                top_boundary_negatives
                - weakest_active.unsqueeze(1)
                + args.active_boundary_margin
            )
            boundary_gap = (
                boundary_gap
                / max(args.active_boundary_temperature, 1.0e-6)
            )
            active_boundary = F.softplus(boundary_gap).mean()
            active_boundary = (
                active_boundary * args.active_boundary_temperature
            )
    inactive = torch.mean((support_pred * (1.0 - support_mask)) ** 2)
    sign_margin = support_pred * support_target.sign()
    sign_margin = sign_margin / max(args.sign_temperature, 1.0e-6)
    sign = (F.softplus(-sign_margin) * active_mask).sum()
    sign = sign / active_mask.sum().clamp_min(1.0)
    loss = (
        args.support_cosine_weight * support_cosine
        + args.support_mse_weight * support_mse
        + args.soft_support_kl_weight * soft_support_kl
        + args.active_magnitude_weight * active_magnitude
        + args.active_rank_weight * active_rank
        + args.active_boundary_weight * active_boundary
        + args.inactive_weight * inactive
        + args.sign_weight * sign
        + args.dense_cosine_weight * dense_cosine
        + args.dense_mse_weight * dense_mse
        + args.identity_anchor_weight * identity_anchor
    )
    return {
        'active_boundary': active_boundary,
        'active_magnitude': active_magnitude,
        'active_rank': active_rank,
        'dense_cosine': dense_cosine,
        'dense_mse': dense_mse,
        'identity_anchor': identity_anchor,
        'inactive': inactive,
        'loss': loss,
        'sign': sign,
        'soft_support_kl': soft_support_kl,
        'support_cosine': support_cosine,
        'support_mse': support_mse,
    }


@torch.no_grad()
def project_task(
    *,
    args: argparse.Namespace,
    model: FrozenOutputCompiler,
    task: m526.CorpusTask,
    tokenizer: Any,
) -> tuple[np.ndarray, np.ndarray]:
    texts = [task.texts[int(index)] for index in task.eval_indices.tolist()]
    return m509.project_texts(
        args=args,
        model=model,
        query=False,
        texts=texts,
        tokenizer=tokenizer,
    )


def evaluate_model(
    tasks: Sequence[m526.CorpusTask],
    *,
    args: argparse.Namespace,
    model: FrozenOutputCompiler,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    units = []
    prefixes = m534.parse_ints(args.eval_prefixes)
    for task in tasks:
        log(f'{task.task}: evaluate docs={len(task.eval_indices)}')
        pred_dense, pred_support = project_task(
            args=args,
            model=model,
            task=task,
            tokenizer=tokenizer,
        )
        target_dense = task.dense_target[task.eval_indices]
        target_support = task.support_target[task.eval_indices]
        prefix_metrics = {}
        for prefix in prefixes:
            prefix_metrics[
                f'top{prefix}_recall_teacher_top{args.active_dims}'
            ] = m536.prefix_recall(
                pred_support,
                target_support,
                prefix=prefix,
                teacher_count=args.active_dims,
            )
            prefix_metrics[
                f'top{prefix}_recall_teacher_top{args.support_prefix}'
            ] = m536.prefix_recall(
                pred_support,
                target_support,
                prefix=prefix,
                teacher_count=args.support_prefix,
            )
        units.append({
            'diagnostics': {
                'active_jaccard': m509.active_jaccard(
                    pred_support,
                    target_support,
                    args.active_dims,
                ),
                'active_magnitude_cosine': m526.active_magnitude_cosine(
                    pred_support,
                    target_support,
                    args.active_dims,
                ),
                'active_recall': m526.active_recall(
                    pred_support,
                    target_support,
                    args.active_dims,
                ),
                'dense_cosine': m509.row_cosine(pred_dense, target_dense),
                'dense_mse': m509.mse(pred_dense, target_dense),
                'sign_accuracy_on_target_active':
                    m526.sign_accuracy_on_target_active(
                        pred_support,
                        target_support,
                        args.active_dims,
                    ),
                'signed_active_recall': m526.signed_active_recall(
                    pred_support,
                    target_support,
                    args.active_dims,
                ),
                'soft_support_kl': m536.support_kl_numpy(
                    pred_support,
                    target_support,
                    support_prefix=args.support_prefix,
                    temperature=args.support_temperature,
                ),
                'support_cosine': m509.row_cosine(
                    pred_support,
                    target_support,
                ),
                'support_mse': m509.mse(pred_support, target_support),
                **prefix_metrics,
            },
            'eval_docs': int(len(task.eval_indices)),
            'target_metadata': task.target_metadata,
            'task': task.task,
            'train_docs': int(len(task.train_indices)),
        })
    return units


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not units:
        return {}
    keys = sorted(units[0]['diagnostics'])
    return {
        key: float(np.mean([
            float(unit['diagnostics'][key])
            for unit in units
        ]))
        for key in keys
    }


def selection_score(
    *,
    args: argparse.Namespace,
    summary: dict[str, float],
) -> tuple[float, float, float, float]:
    key = f'top{args.selection_prefix}_recall_teacher_top{args.active_dims}'
    if args.selection_mode == 'kl_first':
        return (
            -float(summary.get('soft_support_kl', 0.0)),
            float(summary.get('support_cosine', 0.0)),
            -float(summary.get('support_mse', 0.0)),
            float(summary.get(key, 0.0)),
        )
    return (
        float(summary.get('support_cosine', 0.0)),
        -float(summary.get('support_mse', 0.0)),
        -float(summary.get('soft_support_kl', 0.0)),
        float(summary.get(key, 0.0)),
    )


def passes_active_floor(
    *,
    args: argparse.Namespace,
    initial: dict[str, float],
    summary: dict[str, float],
) -> bool:
    if not args.active_floor_selection:
        return True
    floor = float(initial.get('active_recall', 0.0))
    floor = floor - max(0.0, args.active_floor_tolerance)
    return float(summary.get('active_recall', 0.0)) >= floor


def passes_support_floor(
    *,
    args: argparse.Namespace,
    initial: dict[str, float],
    summary: dict[str, float],
) -> bool:
    if not args.support_floor_selection:
        return True
    floor = float(initial.get('support_cosine', 0.0))
    floor = floor - max(0.0, args.support_floor_tolerance)
    return float(summary.get('support_cosine', 0.0)) >= floor


def passes_kl_improvement(
    *,
    args: argparse.Namespace,
    initial: dict[str, float],
    summary: dict[str, float],
) -> bool:
    if not args.kl_improvement_selection:
        return True
    ceiling = float(initial.get('soft_support_kl', 0.0))
    ceiling = ceiling - max(0.0, args.kl_improvement_tolerance)
    return float(summary.get('soft_support_kl', float('inf'))) <= ceiling


def passes_selection_constraints(
    *,
    args: argparse.Namespace,
    initial: dict[str, float],
    summary: dict[str, float],
) -> dict[str, bool]:
    active_floor_ok = passes_active_floor(
        args=args,
        initial=initial,
        summary=summary,
    )
    support_floor_ok = passes_support_floor(
        args=args,
        initial=initial,
        summary=summary,
    )
    kl_improvement_ok = passes_kl_improvement(
        args=args,
        initial=initial,
        summary=summary,
    )
    return {
        'active_floor_ok': active_floor_ok,
        'kl_improvement_ok': kl_improvement_ok,
        'selection_constraints_ok': (
            active_floor_ok
            and support_floor_ok
            and kl_improvement_ok
        ),
        'support_floor_ok': support_floor_ok,
    }


def regressed_from_initial(
    *,
    args: argparse.Namespace,
    initial: dict[str, float],
    summary: dict[str, float],
) -> bool:
    support_drop = (
        float(initial.get('support_cosine', 0.0))
        - float(summary.get('support_cosine', 0.0))
    )
    active_drop = (
        float(initial.get('active_recall', 0.0))
        - float(summary.get('active_recall', 0.0))
    )
    kl_rise = (
        float(summary.get('soft_support_kl', 0.0))
        - float(initial.get('soft_support_kl', 0.0))
    )
    return (
        support_drop > args.regression_support_cosine_drop
        and active_drop > args.regression_active_recall_drop
        and kl_rise > args.regression_soft_kl_rise
    )


def train_model(
    rows: Sequence[m526.CorpusRow],
    tasks: Sequence[m526.CorpusTask],
    *,
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[FrozenOutputCompiler, Any, dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(args.seed)
    device = m509.resolve_device(args.device)
    model, tokenizer, metadata = build_model(args, dense_dims)
    model.to(device)
    loader = DataLoader(
        m526.CorpusDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_rows(
            batch,
            args=args,
            tokenizer=tokenizer,
        ),
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )
    initial_units = evaluate_model(
        tasks,
        args=args,
        model=model,
        tokenizer=tokenizer,
    )
    model.to(device)
    initial_summary = summarize(initial_units)
    best_epoch = 0
    best_score = selection_score(args=args, summary=initial_summary)
    best_state = copy.deepcopy(model.state_dict())
    best_summary = dict(initial_summary)
    best_checkpoint = 'epoch0'
    trace = [{
        'epoch': 0,
        'checkpoint': best_checkpoint,
        **{
            f'eval_{key}': round(float(value), 8)
            for key, value in initial_summary.items()
        },
    }]
    log(
        'epoch 0: '
        f"support_cos={initial_summary.get('support_cosine', 0.0):.6f} "
        f"active={initial_summary.get('active_recall', 0.0):.5f} "
        f"kl={initial_summary.get('soft_support_kl', 0.0):.5f}",
    )
    loss_keys = [
        'active_boundary',
        'active_magnitude',
        'active_rank',
        'dense_cosine',
        'dense_mse',
        'identity_anchor',
        'inactive',
        'loss',
        'sign',
        'soft_support_kl',
        'support_cosine',
        'support_mse',
    ]
    global_step = 0

    def evaluate_checkpoint(
        *,
        checkpoint: str,
        checkpoint_epoch: int,
        row: dict[str, Any],
    ) -> bool:
        nonlocal best_checkpoint
        nonlocal best_epoch
        nonlocal best_score
        nonlocal best_state
        nonlocal best_summary
        row['monotonic_gamma'] = round(
            float(torch.exp(model.log_gamma.detach()).cpu()),
            8,
        )
        units = evaluate_model(
            tasks,
            args=args,
            model=model,
            tokenizer=tokenizer,
        )
        summary = summarize(units)
        row.update({
            f'eval_{key}': round(float(value), 8)
            for key, value in summary.items()
        })
        score = selection_score(args=args, summary=summary)
        constraints = passes_selection_constraints(
            args=args,
            initial=initial_summary,
            summary=summary,
        )
        row.update(constraints)
        if score > best_score and constraints['selection_constraints_ok']:
            best_epoch = checkpoint_epoch
            best_checkpoint = checkpoint
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_summary = dict(summary)
        model.to(device)
        loss_text = ''
        if 'loss' in row:
            loss_text = f" loss={row['loss']:.6f}"
        log(
            f'{checkpoint}:{loss_text} '
            f"support_cos={summary.get('support_cosine', 0.0):.6f} "
            f"active={summary.get('active_recall', 0.0):.5f} "
            f"kl={summary.get('soft_support_kl', 0.0):.5f}",
        )
        active_floor_breached = (
            args.active_floor_selection
            and not constraints['active_floor_ok']
        )
        initial_regressed = (
            best_epoch == 0
            and regressed_from_initial(
                args=args,
                initial=initial_summary,
                summary=summary,
            )
        )
        if (
            args.stop_on_initial_regression
            and (active_floor_breached or initial_regressed)
        ):
            log(
                f'early stop: {checkpoint} regressed below '
                'epoch0 identity floor',
            )
            return True
        return False

    stop_training = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_values: dict[str, list[float]] = {
            key: []
            for key in loss_keys
        }
        step_count = len(loader)
        for step, raw_batch in enumerate(loader, 1):
            global_step += 1
            input_ids, attention_mask, dense_target, support_target = [
                value.to(device)
                for value in raw_batch
            ]
            dense_pred, support_pred = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            losses = compiler_losses(
                args=args,
                dense_pred=dense_pred,
                dense_target=dense_target,
                support_pred=support_pred,
                support_target=support_target,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key in loss_keys:
                epoch_values[key].append(float(losses[key].detach().cpu()))
            if (
                args.log_every_steps > 0
                and step % args.log_every_steps == 0
            ):
                log(
                    f'epoch {epoch}/{args.epochs} step {step}/{step_count}: '
                    f"global_step={global_step} "
                    f"loss={float(losses['loss'].detach().cpu()):.6f}",
                )
            should_step_eval = (
                args.eval_every_steps > 0
                and global_step % args.eval_every_steps == 0
            )
            reached_max_steps = (
                args.max_train_steps > 0
                and global_step >= args.max_train_steps
            )
            if should_step_eval or reached_max_steps:
                row = {
                    key: round(float(np.mean(values)), 8)
                    for key, values in sorted(epoch_values.items())
                }
                row['checkpoint'] = f'step{global_step}'
                row['epoch'] = epoch
                row['global_step'] = global_step
                row['step'] = step
                stop_training = evaluate_checkpoint(
                    checkpoint=f'step {global_step}',
                    checkpoint_epoch=epoch,
                    row=row,
                )
                trace.append(row)
                if reached_max_steps and not stop_training:
                    log(f'stop: max train steps reached at {global_step}')
                    stop_training = True
                if stop_training:
                    break
        if stop_training:
            break
        row = {
            key: round(float(np.mean(values)), 8)
            for key, values in sorted(epoch_values.items())
        }
        row['checkpoint'] = f'epoch{epoch}'
        row['epoch'] = epoch
        if epoch % max(1, args.eval_every_epochs) == 0:
            stop_training = evaluate_checkpoint(
                checkpoint=f'epoch {epoch}/{args.epochs}',
                checkpoint_epoch=epoch,
                row=row,
            )
            if stop_training:
                trace.append(row)
                break
        else:
            log(f"epoch {epoch}/{args.epochs}: loss={row['loss']:.6f}")
        trace.append(row)
    model.load_state_dict(best_state)
    total, trainable = m509.count_parameters(model)
    selection_key = f'top{args.selection_prefix}_recall_teacher_top'
    selection_key = f'{selection_key}{args.active_dims}'
    training = {
        **metadata,
        'best_active_recall': round(
            float(best_summary.get('active_recall', 0.0)),
            8,
        ),
        'best_epoch': best_epoch,
        'best_checkpoint': best_checkpoint,
        'best_selection_prefix_recall': round(
            float(best_summary.get(selection_key, 0.0)),
            8,
        ),
        'best_soft_support_kl': round(
            float(best_summary.get('soft_support_kl', 0.0)),
            8,
        ),
        'best_support_cosine': round(
            float(best_summary.get('support_cosine', 0.0)),
            8,
        ),
        'device': str(device),
        'eval_every_steps': args.eval_every_steps,
        'epochs': args.epochs,
        'global_steps': global_step,
        'initial_active_recall': round(
            float(initial_summary.get('active_recall', 0.0)),
            8,
        ),
        'initial_selection_prefix_recall': round(
            float(initial_summary.get(selection_key, 0.0)),
            8,
        ),
        'initial_soft_support_kl': round(
            float(initial_summary.get('soft_support_kl', 0.0)),
            8,
        ),
        'initial_support_cosine': round(
            float(initial_summary.get('support_cosine', 0.0)),
            8,
        ),
        'rows': int(len(rows)),
        'max_train_steps': args.max_train_steps,
        'monotonic_gamma': round(
            float(torch.exp(model.log_gamma.detach()).cpu()),
            8,
        ),
        'selection_metric': args.selection_mode,
        'total_parameters': int(total),
        'trace': trace,
        'trainable_parameters': int(trainable),
    }
    return model, tokenizer, training, initial_units


def save_compiler_checkpoint(
    *,
    args: argparse.Namespace,
    model: FrozenOutputCompiler,
    path: Path,
    training: dict[str, Any],
) -> None:
    state = {}
    for name, parameter in model.named_parameters():
        if name.startswith('compiler.'):
            state[name] = parameter.detach().cpu()
        elif name == 'log_gamma':
            state[name] = parameter.detach().cpu()
        elif args.train_dense_head and name.startswith('dense_head.'):
            state[name] = parameter.detach().cpu()
    torch.save({
        'config': {
            'compiler_hidden_dims': args.compiler_hidden_dims,
            'compiler_mode': args.compiler_mode,
            'active_rank_margin': args.active_rank_margin,
            'active_rank_negative_pool': args.active_rank_negative_pool,
            'active_rank_negatives': args.active_rank_negatives,
            'active_rank_temperature': args.active_rank_temperature,
            'active_rank_weight': args.active_rank_weight,
            'dense_root': 'frozen',
            'delta_scale': args.delta_scale,
            'identity_anchor_weight': args.identity_anchor_weight,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'target_mode': args.target_mode,
            'train_dense_head': bool(args.train_dense_head),
        },
        'state_dict': state,
        'training': training,
    }, path)


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    initial = payload['initial_summary']
    training = payload['training']
    prefix_key = f"top{payload['config']['selection_prefix']}"
    prefix_key = f"{prefix_key}_recall_teacher_top"
    prefix_key = f"{prefix_key}{payload['config']['active_dims']}"
    lines = [
        '# M546 Frozen Dense-Root Output Compiler',
        '',
        'M546 freezes the dense root and trains only the output compiler.',
        'It uses document text and deterministic dense-derived posting targets.',
        'Queries, qrels, BM25, route positives, and ranking losses are excluded.',
        '',
        '## Macro Teacher-Fit Gate',
        '',
        '| Source | Support Cos | Support MSE | Active Recall | Soft KL | '
        'Selection Prefix |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        f"| `epoch0_raw` | {initial['support_cosine']:.6f} | "
        f"{initial['support_mse']:.8f} | {initial['active_recall']:.5f} | "
        f"{initial['soft_support_kl']:.5f} | "
        f"{initial.get(prefix_key, 0.0):.5f} |",
        f"| `best` | {summary['support_cosine']:.6f} | "
        f"{summary['support_mse']:.8f} | {summary['active_recall']:.5f} | "
        f"{summary['soft_support_kl']:.5f} | "
        f"{summary.get(prefix_key, 0.0):.5f} |",
        '',
        '## Dense Root Diagnostics',
        '',
        '| Source | Dense Cos | Dense MSE |',
        '| --- | ---: | ---: |',
        f"| `epoch0_raw` | {initial['dense_cosine']:.6f} | "
        f"{initial['dense_mse']:.8f} |",
        f"| `best` | {summary['dense_cosine']:.6f} | "
        f"{summary['dense_mse']:.8f} |",
        '',
        '## Prefix Retention',
        '',
        '| Metric | Initial | Best |',
        '| --- | ---: | ---: |',
    ]
    for key in sorted(summary):
        if key.startswith('top'):
            lines.append(
                f'| `{key}` | {initial.get(key, 0.0):.6f} | '
                f'{summary[key]:.6f} |',
            )
    lines.extend([
        '',
        '## Training',
        '',
        f"`{training}`",
        '',
        '## Task Diagnostics',
        '',
        '| Task | Train Docs | Eval Docs | Support Cos | Active | KL | '
        'Selection |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | {unit['train_docs']} | "
            f"{unit['eval_docs']} | {row['support_cosine']:.6f} | "
            f"{row['active_recall']:.5f} | {row['soft_support_kl']:.5f} | "
            f"{row.get(prefix_key, 0.0):.5f} |",
        )
    lines.extend(['', '## Config', '', f"`{payload['config']}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task_args = copy.copy(args)
    task_args.target_modes = args.target_mode
    tasks = m526.build_corpus_tasks(args=task_args, mode=args.target_mode)
    rows = m526.build_rows(tasks)
    if not rows:
        raise ValueError('no corpus rows collected')
    dense_dims = int(tasks[0].dense_target.shape[1])
    log(f'{args.target_mode}: train rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, training, initial_units = train_model(
        rows,
        tasks,
        args=args,
        dense_dims=dense_dims,
    )
    checkpoint_path = None
    if args.checkpoint_name:
        checkpoint_path = args.output_root / args.checkpoint_name
        save_compiler_checkpoint(
            args=args,
            model=model,
            path=checkpoint_path,
            training=training,
        )
        training = {**training, 'model_checkpoint': str(checkpoint_path)}
    units = evaluate_model(
        tasks,
        args=args,
        model=model,
        tokenizer=tokenizer,
    )
    return {
        'config': {
            'active_boundary_margin': args.active_boundary_margin,
            'active_boundary_negatives': args.active_boundary_negatives,
            'active_boundary_temperature': args.active_boundary_temperature,
            'active_boundary_weight': args.active_boundary_weight,
            'active_dims': args.active_dims,
            'active_floor_selection': bool(args.active_floor_selection),
            'active_floor_tolerance': args.active_floor_tolerance,
            'active_rank_margin': args.active_rank_margin,
            'active_rank_negative_pool': args.active_rank_negative_pool,
            'active_rank_negatives': args.active_rank_negatives,
            'active_rank_temperature': args.active_rank_temperature,
            'active_rank_weight': args.active_rank_weight,
            'compiler_hidden_dims': args.compiler_hidden_dims,
            'compiler_mode': args.compiler_mode,
            'delta_scale': args.delta_scale,
            'eval_every_steps': args.eval_every_steps,
            'eval_doc_rows': args.eval_doc_rows,
            'identity_anchor_weight': args.identity_anchor_weight,
            'kl_improvement_selection':
                bool(args.kl_improvement_selection),
            'kl_improvement_tolerance': args.kl_improvement_tolerance,
            'max_train_steps': args.max_train_steps,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'regression_active_recall_drop':
                args.regression_active_recall_drop,
            'regression_soft_kl_rise': args.regression_soft_kl_rise,
            'regression_support_cosine_drop':
                args.regression_support_cosine_drop,
            'selection_prefix': args.selection_prefix,
            'selection_mode': args.selection_mode,
            'shared_root': str(args.shared_root),
            'stop_on_initial_regression':
                bool(args.stop_on_initial_regression),
            'support_prefix': args.support_prefix,
            'support_floor_selection': bool(args.support_floor_selection),
            'support_floor_tolerance': args.support_floor_tolerance,
            'target_mode': args.target_mode,
            'tasks': [task.task for task in tasks],
            'teacher_surface': args.teacher_surface,
            'train_dense_head': bool(args.train_dense_head),
            'training_objective': (
                'frozen_dense_root_output_compiler_teacher_fit'
            ),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'initial_summary': summarize(initial_units),
        'model_checkpoint': str(checkpoint_path) if checkpoint_path else None,
        'summary': summarize(units),
        'training': training,
        'units': units,
    }


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
