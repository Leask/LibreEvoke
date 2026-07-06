#!/usr/bin/env python3
"""M551/M552 DREAM-lite posting encoder canary.

This is a BM25-free first-stage experiment inspired by DREAM-style
candidate-set supervision.  The model starts as an identity output layer over
the frozen dense rows, then learns only a small residual output transform.

Training does not use qrels.  For each training query it builds a candidate set
from a frozen dense-derived teacher, converts teacher or frozen-judge utility
scores into a softmax distribution, and trains sparse posting scores to match
that distribution. Qrels are used only for held-out retrieval evaluation.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_coordinate_heads,
    load_matrix_rows,
    load_qrels,
    score_source,
    select_budget,
    top_indices,
    topk_sparse,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    dense_top_indices_for_queries,
    evaluate_exact_dense,
    evaluate_posting_source as evaluate_posting_source_with_rankings,
    parse_csv,
    split_queries,
)

DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m551-dream-lite-posting')
DEFAULT_TASKS = 'FiQA2018,SCIDOCS,TRECCOVID'
DEFAULT_VARIANTS = 'shared_locked_support_residual'
DEFAULT_BASELINE_TRANSFORMS = (
    'm549_tail128_1p04=tail:128:1.04,'
    'm549_band128_512=band:128:1.0:512:1.02562527:1.06'
)


@dataclass(frozen=True)
class GroupBatch:
    query_indices: np.ndarray
    doc_indices: np.ndarray
    targets: np.ndarray
    support_weights: np.ndarray | None = None


@dataclass(frozen=True)
class TransformSpec:
    kind: str
    name: str
    params: tuple[float, ...]


class FrozenLmQueryJudge:
    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: Path | None,
        max_doc_chars: int,
        max_query_tokens: int,
        max_target_tokens: int,
        batch_size: int,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.max_doc_chars = int(max_doc_chars)
        self.max_query_tokens = int(max_query_tokens)
        self.max_target_tokens = int(max_target_tokens)
        self.batch_size = max(1, int(batch_size))
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        kwargs: dict[str, Any] = {}
        if cache_dir is not None:
            kwargs['cache_dir'] = str(cache_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **kwargs,
        ).to(self.device)
        model_limit = getattr(self.model.config, 'max_position_embeddings', 0)
        tokenizer_limit = getattr(self.tokenizer, 'model_max_length', 0)
        limits = [
            int(limit)
            for limit in (model_limit, tokenizer_limit)
            if 0 < int(limit) < 100000
        ]
        self.max_sequence_tokens = min(limits) if limits else 1024
        self.model.eval()

    def score(self, *, query_text: str, doc_texts: Sequence[str]) -> np.ndarray:
        losses: list[float] = []
        query_text = truncate_query_text(
            self.tokenizer,
            query_text,
            self.max_query_tokens,
        )
        for start in range(0, len(doc_texts), self.batch_size):
            batch_docs = doc_texts[start:start + self.batch_size]
            prefixes = [
                (
                    'Document: '
                    + self.truncate_doc_for_budget(
                        text=text,
                        reserve_tokens=query_token_count(query_text, self.tokenizer)
                        + 16,
                    )
                    + '\nQuery: '
                )
                for text in batch_docs
            ]
            full_texts = [prefix + query_text for prefix in prefixes]
            prefix_tokens = [
                self.tokenizer(prefix, return_tensors='pt')['input_ids'].shape[1]
                for prefix in prefixes
            ]
            encoded = self.tokenizer(
                full_texts,
                padding=True,
                truncation=True,
                max_length=self.max_sequence_tokens,
                return_tensors='pt',
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encoded).logits[:, :-1]
            labels = encoded.input_ids[:, 1:]
            attention = encoded.attention_mask[:, 1:].bool()
            for row_index, prefix_len in enumerate(prefix_tokens):
                mask = attention[row_index].clone()
                mask[:max(prefix_len - 1, 0)] = False
                row_logits = logits[row_index][mask]
                row_labels = labels[row_index][mask]
                if len(row_labels) == 0:
                    losses.append(0.0)
                    continue
                loss = F.cross_entropy(row_logits, row_labels, reduction='mean')
                losses.append(float(loss.detach().cpu()))
        return -np.asarray(losses, dtype=np.float32)

    def score_target(
        self,
        *,
        query_text: str,
        target_text: str,
        doc_texts: Sequence[str],
    ) -> np.ndarray:
        losses: list[float] = []
        query_text = truncate_query_text(
            self.tokenizer,
            query_text,
            self.max_query_tokens,
        )
        target_text = truncate_query_text(
            self.tokenizer,
            target_text,
            self.max_target_tokens,
        )
        query_tokens = query_token_count(query_text, self.tokenizer)
        target_tokens = query_token_count(target_text, self.tokenizer)
        for start in range(0, len(doc_texts), self.batch_size):
            batch_docs = doc_texts[start:start + self.batch_size]
            prefixes = [
                (
                    'Document: '
                    + self.truncate_doc_for_budget(
                        text=text,
                        reserve_tokens=query_tokens + target_tokens + 24,
                    )
                    + '\nQuery: '
                    + query_text.replace('\n', ' ')
                    + '\nTarget: '
                )
                for text in batch_docs
            ]
            full_texts = [prefix + target_text for prefix in prefixes]
            prefix_tokens = [
                self.tokenizer(prefix, return_tensors='pt')['input_ids'].shape[1]
                for prefix in prefixes
            ]
            encoded = self.tokenizer(
                full_texts,
                padding=True,
                truncation=True,
                max_length=self.max_sequence_tokens,
                return_tensors='pt',
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encoded).logits[:, :-1]
            labels = encoded.input_ids[:, 1:]
            attention = encoded.attention_mask[:, 1:].bool()
            for row_index, prefix_len in enumerate(prefix_tokens):
                mask = attention[row_index].clone()
                mask[:max(prefix_len - 1, 0)] = False
                row_logits = logits[row_index][mask]
                row_labels = labels[row_index][mask]
                if len(row_labels) == 0:
                    losses.append(0.0)
                    continue
                loss = F.cross_entropy(row_logits, row_labels, reduction='mean')
                losses.append(float(loss.detach().cpu()))
        return -np.asarray(losses, dtype=np.float32)

    def truncate_doc_for_budget(self, *, text: str, reserve_tokens: int) -> str:
        raw_text = str(text)[:self.max_doc_chars].replace('\n', ' ')
        doc_budget = self.max_sequence_tokens - int(reserve_tokens)
        doc_budget = max(1, doc_budget)
        return truncate_query_text(self.tokenizer, raw_text, doc_budget)


def query_token_count(text: str, tokenizer: Any) -> int:
    encoded = tokenizer(str(text), add_special_tokens=False)
    return int(len(encoded['input_ids']))


def truncate_query_text(tokenizer: Any, text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return str(text)
    encoded = tokenizer(
        str(text),
        add_special_tokens=False,
        truncation=True,
        max_length=max_tokens,
    )
    token_ids = encoded['input_ids']
    return tokenizer.decode(token_ids)


def standardize_array(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    std = float(np.std(values))
    if std < 1.0e-6:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - float(np.mean(values))) / std).astype(np.float32)


def target_uses_lm_judge(args: argparse.Namespace) -> bool:
    return str(args.teacher_target_mode).startswith('lm_')


def make_lm_judge(args: argparse.Namespace) -> FrozenLmQueryJudge | None:
    if not target_uses_lm_judge(args):
        return None
    cache_dir = args.lm_judge_cache_dir
    log(
        f'load LM judge model={args.lm_judge_model} '
        f'cache={cache_dir or "default"}',
    )
    return FrozenLmQueryJudge(
        model_name=args.lm_judge_model,
        cache_dir=cache_dir,
        max_doc_chars=args.lm_judge_max_doc_chars,
        max_query_tokens=args.lm_judge_max_query_tokens,
        max_target_tokens=args.lm_judge_max_target_tokens,
        batch_size=args.lm_judge_batch_size,
    )


class IdentityResidualLayer(nn.Module):
    def __init__(self, input_dims: int, hidden_dims: int, residual_scale: float):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.norm = nn.LayerNorm(input_dims)
        if hidden_dims <= 0:
            self.residual = nn.Linear(input_dims, input_dims, bias=False)
            nn.init.zeros_(self.residual.weight)
        else:
            self.residual = nn.Sequential(
                nn.Linear(input_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, input_dims, bias=False),
            )
            last = self.residual[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.normalize(values + self.residual_scale * self.delta(values), dim=-1)

    def delta(self, values: torch.Tensor) -> torch.Tensor:
        return self.residual(self.norm(values))

    def forward_locked(
        self,
        values: torch.Tensor,
        active_dims: int,
        support_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rank_values = values.abs()
        if support_weights is not None:
            rank_values = rank_values * support_weights.to(
                device=values.device,
                dtype=values.dtype,
            )
        top = torch.topk(rank_values, active_dims, dim=-1).indices
        mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
        base = F.normalize(values * mask, dim=-1)
        residual = self.delta(values) * mask
        return F.normalize(base + self.residual_scale * residual, dim=-1)


class CoordinateGainLayer(nn.Module):
    def __init__(self, input_dims: int, gain_clip: float):
        super().__init__()
        self.gain_clip = float(gain_clip)
        self.log_gain = nn.Parameter(torch.zeros(input_dims))

    def forward_locked(
        self,
        values: torch.Tensor,
        active_dims: int,
        support_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rank_values = values.abs()
        if support_weights is not None:
            rank_values = rank_values * support_weights.to(
                device=values.device,
                dtype=values.dtype,
            )
        top = torch.topk(rank_values, active_dims, dim=-1).indices
        mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
        clipped = torch.clamp(
            self.log_gain,
            min=-self.gain_clip,
            max=self.gain_clip,
        )
        gains = torch.exp(clipped).to(device=values.device, dtype=values.dtype)
        return F.normalize(values * gains * mask, dim=-1)


class LockedIdentityLayer(nn.Module):
    def forward_locked(
        self,
        values: torch.Tensor,
        active_dims: int,
        support_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rank_values = values.abs()
        if support_weights is not None:
            rank_values = rank_values * support_weights.to(
                device=values.device,
                dtype=values.dtype,
            )
        top = torch.topk(rank_values, active_dims, dim=-1).indices
        mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
        return F.normalize(values * mask, dim=-1)


class AdaptiveCoordinateGainLayer(nn.Module):
    def __init__(self, input_dims: int, hidden_dims: int, gain_clip: float):
        super().__init__()
        self.gain_clip = float(gain_clip)
        self.norm = nn.LayerNorm(input_dims)
        if hidden_dims <= 0:
            self.adapter = nn.Linear(input_dims, input_dims, bias=False)
            nn.init.zeros_(self.adapter.weight)
        else:
            self.adapter = nn.Sequential(
                nn.Linear(input_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, input_dims, bias=False),
            )
            last = self.adapter[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)

    def forward_locked(
        self,
        values: torch.Tensor,
        active_dims: int,
        support_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rank_values = values.abs()
        if support_weights is not None:
            rank_values = rank_values * support_weights.to(
                device=values.device,
                dtype=values.dtype,
            )
        top = torch.topk(rank_values, active_dims, dim=-1).indices
        mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
        log_gain = self.gain_clip * torch.tanh(self.adapter(self.norm(values)))
        gains = torch.exp(log_gain)
        return F.normalize(values * gains * mask, dim=-1)


class LocalSoftPackingLayer(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        gain_clip: float,
        temperature: float,
    ):
        super().__init__()
        self.gain_clip = float(gain_clip)
        self.temperature = max(float(temperature), 1.0e-4)
        self.norm = nn.LayerNorm(input_dims)
        if hidden_dims <= 0:
            self.adapter = nn.Linear(input_dims, input_dims, bias=False)
            nn.init.zeros_(self.adapter.weight)
        else:
            self.adapter = nn.Sequential(
                nn.Linear(input_dims, hidden_dims),
                nn.GELU(),
                nn.LayerNorm(hidden_dims),
                nn.Linear(hidden_dims, input_dims, bias=False),
            )
            last = self.adapter[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)

    def local_log_gain(self, values: torch.Tensor) -> torch.Tensor:
        return self.gain_clip * torch.tanh(self.adapter(self.norm(values)))

    def forward_locked(
        self,
        values: torch.Tensor,
        active_dims: int,
        support_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        active_dims = min(max(1, int(active_dims)), values.shape[-1])
        log_rank = torch.log(torch.clamp(values.abs(), min=1.0e-12))
        if support_weights is not None:
            log_rank = log_rank + torch.log(
                torch.clamp(
                    support_weights.to(
                        device=values.device,
                        dtype=values.dtype,
                    ),
                    min=1.0e-12,
                ),
            )
        log_rank = log_rank + self.local_log_gain(values)
        if not self.training:
            top = torch.topk(log_rank, active_dims, dim=-1).indices
            mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
            return F.normalize(values * mask, dim=-1)
        mask = F.softmax(log_rank / self.temperature, dim=-1)
        mask = mask * float(active_dims)
        mask = torch.clamp(mask, max=1.0)
        return F.normalize(values * mask, dim=-1)


class DreamLitePostingEncoder(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        residual_scale: float,
        variant: str,
        active_dims: int,
        coordinate_gain_clip: float,
        support_weights: np.ndarray | None = None,
        packing_temperature: float = 0.08,
    ):
        super().__init__()
        self.variant = variant
        self.active_dims = int(active_dims)
        self.coordinate_gain = variant in {
            'shared_locked_coordinate_gain',
            'dual_locked_coordinate_gain',
            'query_adaptive_locked_coordinate_gain',
            'dual_adaptive_locked_coordinate_gain',
        }
        self.locked_support = variant in {
            'shared_locked_support_residual',
            'dual_locked_support_residual',
            'shared_locked_coordinate_gain',
            'dual_locked_coordinate_gain',
            'query_adaptive_locked_coordinate_gain',
            'dual_adaptive_locked_coordinate_gain',
            'shared_local_soft_packing',
            'dual_local_soft_packing',
        }
        if variant in {'shared_identity_residual', 'shared_locked_support_residual'}:
            self.doc_layer = IdentityResidualLayer(
                input_dims,
                hidden_dims,
                residual_scale,
            )
            self.query_layer = self.doc_layer
        elif variant in {'dual_identity_residual', 'dual_locked_support_residual'}:
            self.doc_layer = IdentityResidualLayer(
                input_dims,
                hidden_dims,
                residual_scale,
            )
            self.query_layer = IdentityResidualLayer(
                input_dims,
                hidden_dims,
                residual_scale,
            )
        elif variant == 'shared_locked_coordinate_gain':
            self.doc_layer = CoordinateGainLayer(
                input_dims,
                coordinate_gain_clip,
            )
            self.query_layer = self.doc_layer
        elif variant == 'dual_locked_coordinate_gain':
            self.doc_layer = CoordinateGainLayer(
                input_dims,
                coordinate_gain_clip,
            )
            self.query_layer = CoordinateGainLayer(
                input_dims,
                coordinate_gain_clip,
            )
        elif variant == 'query_adaptive_locked_coordinate_gain':
            self.doc_layer = LockedIdentityLayer()
            self.query_layer = AdaptiveCoordinateGainLayer(
                input_dims,
                hidden_dims,
                coordinate_gain_clip,
            )
        elif variant == 'dual_adaptive_locked_coordinate_gain':
            self.doc_layer = AdaptiveCoordinateGainLayer(
                input_dims,
                hidden_dims,
                coordinate_gain_clip,
            )
            self.query_layer = AdaptiveCoordinateGainLayer(
                input_dims,
                hidden_dims,
                coordinate_gain_clip,
            )
        elif variant == 'shared_local_soft_packing':
            self.doc_layer = LocalSoftPackingLayer(
                input_dims,
                hidden_dims,
                coordinate_gain_clip,
                packing_temperature,
            )
            self.query_layer = self.doc_layer
        elif variant == 'dual_local_soft_packing':
            self.doc_layer = LocalSoftPackingLayer(
                input_dims,
                hidden_dims,
                coordinate_gain_clip,
                packing_temperature,
            )
            self.query_layer = LocalSoftPackingLayer(
                input_dims,
                hidden_dims,
                coordinate_gain_clip,
                packing_temperature,
            )
        else:
            raise ValueError(f'unknown variant: {variant}')
        if support_weights is None:
            self.register_buffer('support_weights', None)
        else:
            weights = torch.tensor(support_weights, dtype=torch.float32)
            self.register_buffer('support_weights', weights)

    def project_docs(self, docs: torch.Tensor) -> torch.Tensor:
        if self.locked_support:
            return self.doc_layer.forward_locked(
                docs,
                self.active_dims,
                support_weights=self.support_weights,
            )
        return self.doc_layer(docs)

    def project_queries(self, queries: torch.Tensor) -> torch.Tensor:
        if self.locked_support:
            return self.query_layer.forward_locked(
                queries,
                self.active_dims,
                support_weights=self.support_weights,
            )
        return self.query_layer(queries)

    def score_groups(
        self,
        queries: torch.Tensor,
        docs: torch.Tensor,
        *,
        active_dims: int,
    ) -> torch.Tensor:
        query_postings = hard_topk_normalize(
            self.project_queries(queries),
            active_dims,
        )
        doc_shape = docs.shape
        flat_docs = docs.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
        doc_postings = self.project_docs(flat_docs)
        doc_postings = doc_postings.reshape(
            doc_shape[0],
            doc_shape[1],
            doc_postings.shape[-1],
        )
        doc_postings = hard_topk_normalize(doc_postings, active_dims)
        return (query_postings[:, None, :] * doc_postings).sum(dim=-1)


def hard_topk_normalize(values: torch.Tensor, active_dims: int) -> torch.Tensor:
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return F.normalize(values, dim=-1)
    top = torch.topk(values.abs(), active_dims, dim=-1).indices
    mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
    return F.normalize(values * mask, dim=-1)


def weighted_hard_topk_normalize(
    values: torch.Tensor,
    active_dims: int,
    support_weights: torch.Tensor | None,
) -> torch.Tensor:
    if support_weights is None:
        return hard_topk_normalize(values, active_dims)
    if active_dims <= 0 or active_dims >= values.shape[-1]:
        return F.normalize(values, dim=-1)
    rank_values = values.abs() * support_weights.to(
        device=values.device,
        dtype=values.dtype,
    )
    top = torch.topk(rank_values, active_dims, dim=-1).indices
    mask = torch.zeros_like(values).scatter_(-1, top, 1.0)
    return F.normalize(values * mask, dim=-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M551 DREAM-lite posting encoder canary.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--variants', default=DEFAULT_VARIANTS)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--teacher-source', default='exact_dense')
    parser.add_argument('--teacher-target-mode', default='query_dense')
    parser.add_argument('--teacher-pool-k', type=int, default=128)
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.070)
    parser.add_argument('--judge-weight', type=float, default=0.0)
    parser.add_argument('--target-doc-rank', type=int, default=0)
    parser.add_argument('--negative-mode', default='random')
    parser.add_argument('--hard-negative-pool-k', type=int, default=512)
    parser.add_argument('--hard-negative-ratio', type=float, default=0.5)
    parser.add_argument('--lm-judge-model', default='distilgpt2')
    parser.add_argument('--lm-judge-cache-dir', type=Path, default=None)
    parser.add_argument('--lm-judge-max-doc-chars', type=int, default=384)
    parser.add_argument('--lm-judge-max-query-tokens', type=int, default=48)
    parser.add_argument('--lm-judge-max-target-tokens', type=int, default=96)
    parser.add_argument('--lm-judge-batch-size', type=int, default=8)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.6)
    parser.add_argument('--selector-query-fraction', type=float, default=0.0)
    parser.add_argument('--max-train-groups', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--validation-fraction', type=float, default=0.20)
    parser.add_argument('--hidden-dims', type=int, default=384)
    parser.add_argument('--residual-scale', type=float, default=0.05)
    parser.add_argument('--coordinate-gain-clip', type=float, default=0.25)
    parser.add_argument('--packing-temperature', type=float, default=0.08)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--listwise-weight', type=float, default=1.0)
    parser.add_argument('--score-weight', type=float, default=0.05)
    parser.add_argument('--baseline-score-weight', type=float, default=0.0)
    parser.add_argument(
        '--support-score-mode',
        choices=[
            'row_abs',
            'teacher_interaction',
            'teacher_topk_uniform',
        ],
        default='row_abs',
    )
    parser.add_argument(
        '--support-importance-power',
        type=float,
        default=1.0,
    )
    parser.add_argument(
        '--support-importance-clip-min',
        type=float,
        default=0.05,
    )
    parser.add_argument(
        '--support-importance-clip-max',
        type=float,
        default=20.0,
    )
    parser.add_argument('--utility-weight', type=float, default=0.0)
    parser.add_argument('--top1-weight', type=float, default=0.0)
    parser.add_argument('--topk-mass-weight', type=float, default=0.0)
    parser.add_argument('--topk-mass-k', type=int, default=16)
    parser.add_argument('--topk-recall-weight', type=float, default=0.0)
    parser.add_argument('--topk-recall-k', type=int, default=100)
    parser.add_argument('--topk-recall-scale', type=float, default=10.0)
    parser.add_argument('--pairwise-weight', type=float, default=0.0)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=10.0)
    parser.add_argument('--selection-utility-weight', type=float, default=0.0)
    parser.add_argument('--selection-top1-weight', type=float, default=0.0)
    parser.add_argument('--selection-topk-mass-weight', type=float, default=0.0)
    parser.add_argument('--selection-topk-recall-weight', type=float, default=0.0)
    parser.add_argument('--selection-pairwise-weight', type=float, default=0.0)
    parser.add_argument('--selection-baseline-score-weight', type=float, default=0.0)
    parser.add_argument('--support-weight', type=float, default=0.50)
    parser.add_argument('--max-support-loss', type=float, default=0.006)
    parser.add_argument('--min-active-recall', type=float, default=0.995)
    parser.add_argument('--rank-guard-k', type=int, default=10)
    parser.add_argument('--min-teacher-topk-recall', type=float, default=0.0)
    parser.add_argument('--min-teacher-top1-agreement', type=float, default=0.0)
    parser.add_argument('--max-teacher-topk-recall-drop', type=float, default=1.0)
    parser.add_argument('--max-teacher-top1-agreement-drop', type=float, default=1.0)
    parser.add_argument('--baseline-transforms', default=DEFAULT_BASELINE_TRANSFORMS)
    parser.add_argument('--transform-block-size', type=int, default=4096)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--experiment-label', default='m551')
    parser.add_argument('--emit-overlap-guarded-source', action='store_true')
    parser.add_argument(
        '--guarded-source-name',
        default='m570_selector_overlap_guarded_m551',
    )
    parser.add_argument('--overlap-gate-min-delta', type=float, default=0.0)
    parser.add_argument('--selector-overlap-gate-k', type=int, default=100)
    parser.add_argument('--selector-extra-overlap-gates', default='')
    parser.add_argument(
        '--selector-gate-mode',
        choices=('all', 'any'),
        default='all',
    )
    parser.add_argument('--require-selector-coverage', action='store_true')
    parser.add_argument('--selector-coverage-gate-k', type=int, default=100)
    parser.add_argument('--selector-coverage-min-delta', type=float, default=0.0)
    parser.add_argument('--require-selector-utility', action='store_true')
    parser.add_argument('--selector-utility-gate-k', type=int, default=100)
    parser.add_argument('--selector-utility-pool-k', type=int, default=200)
    parser.add_argument('--selector-utility-min-delta', type=float, default=0.0)
    parser.add_argument('--selector-utility-temperature', type=float, default=0.035)
    parser.add_argument('--min-selector-queries', type=int, default=0)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=551)
    parser.add_argument('--json-name', default='m551_dream_lite_posting.json')
    parser.add_argument('--report-name', default='m551_dream_lite_posting.md')
    parser.add_argument('--checkpoint-root', type=Path, default=None)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m551] {message}', flush=True)


def selector_overlap_gate_specs(
    args: argparse.Namespace,
) -> list[tuple[int, float]]:
    specs = [
        (
            int(args.selector_overlap_gate_k),
            float(args.overlap_gate_min_delta),
        ),
    ]
    raw_specs = str(args.selector_extra_overlap_gates or '').strip()
    if not raw_specs:
        return specs
    for raw_spec in raw_specs.split(','):
        raw_spec = raw_spec.strip()
        if not raw_spec:
            continue
        try:
            raw_k, raw_min_delta = raw_spec.split(':', maxsplit=1)
            gate_k = int(raw_k)
            min_delta = float(raw_min_delta)
        except ValueError as exc:
            raise ValueError(
                'selector extra overlap gates must use K:MIN_DELTA, '
                f'got {raw_spec!r}',
            ) from exc
        if gate_k <= 0:
            raise ValueError(f'selector overlap gate K must be > 0: {gate_k}')
        specs.append((gate_k, min_delta))
    return specs


def parse_transform_specs(raw: str) -> list[TransformSpec]:
    specs = []
    for item in parse_csv(raw):
        if '=' not in item:
            raise ValueError(f'invalid transform spec: {item}')
        name, body = item.split('=', 1)
        fields = [field.strip() for field in body.split(':')]
        if len(fields) < 2:
            raise ValueError(f'invalid transform spec: {item}')
        kind = fields[0]
        params = tuple(float(field) for field in fields[1:])
        specs.append(TransformSpec(kind=kind, name=name.strip(), params=params))
    return specs


def sample_rows(
    rows: Any,
    *,
    limit: int,
    rng: np.random.Generator,
) -> Any:
    if limit <= 0 or len(rows.ids) <= limit:
        return rows
    indices = np.asarray(
        sorted(rng.choice(len(rows.ids), size=limit, replace=False).tolist()),
        dtype=np.int64,
    )
    return type(rows)(
        ids=[rows.ids[int(index)] for index in indices],
        matrix=rows.matrix[indices].copy(),
        texts=[rows.texts[int(index)] for index in indices],
    )


def safe_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1.0e-12)


def source_matrix(
    matrix: np.ndarray,
    *,
    args: argparse.Namespace,
    source: str,
) -> np.ndarray:
    if source == 'exact_dense':
        return safe_normalize(matrix.copy())
    for spec in parse_transform_specs(args.baseline_transforms):
        if source == spec.name:
            return piecewise_monotonic_power(
                matrix,
                block_size=args.transform_block_size,
                spec=spec,
            )
    raise ValueError(f'unknown teacher source: {source}')


def overwrite_topk_power(
    *,
    block: np.ndarray,
    output: np.ndarray,
    gamma: float,
    top_k: int,
) -> None:
    if top_k <= 0:
        return
    dims = block.shape[1]
    top_k = min(int(top_k), dims)
    if top_k >= dims:
        indices = np.tile(np.arange(dims, dtype=np.int64), (block.shape[0], 1))
    else:
        indices = np.argpartition(np.abs(block), -top_k, axis=1)[:, -top_k:]
    row_indices = np.arange(block.shape[0])[:, None]
    values = np.sign(block[row_indices, indices]) * np.power(
        np.maximum(np.abs(block[row_indices, indices]), 1.0e-12),
        float(gamma),
    )
    output[row_indices, indices] = values.astype(np.float32, copy=False)


def piecewise_monotonic_power(
    matrix: np.ndarray,
    *,
    block_size: int,
    spec: TransformSpec,
) -> np.ndarray:
    matrix = matrix.astype(np.float32, copy=False)
    output = np.empty_like(matrix, dtype=np.float32)
    block_size = max(1, int(block_size))
    for start in range(0, matrix.shape[0], block_size):
        stop = min(start + block_size, matrix.shape[0])
        block = matrix[start:stop]
        if spec.kind == 'global':
            gamma = float(spec.params[0])
            transformed = np.sign(block) * np.power(
                np.maximum(np.abs(block), 1.0e-12),
                gamma,
            )
            output[start:stop] = safe_normalize(transformed)
            continue
        if spec.kind == 'tail':
            top_k, tail_gamma = spec.params
            transformed = np.sign(block) * np.power(
                np.maximum(np.abs(block), 1.0e-12),
                float(tail_gamma),
            )
            overwrite_topk_power(
                block=block,
                output=transformed,
                gamma=1.0,
                top_k=int(top_k),
            )
            output[start:stop] = safe_normalize(transformed)
            continue
        if spec.kind == 'head':
            top_k, head_gamma = spec.params
            transformed = block.copy()
            overwrite_topk_power(
                block=block,
                output=transformed,
                gamma=float(head_gamma),
                top_k=int(top_k),
            )
            output[start:stop] = safe_normalize(transformed)
            continue
        top_k, top_gamma, mid_k, mid_gamma, tail_gamma = spec.params
        transformed = np.sign(block) * np.power(
            np.maximum(np.abs(block), 1.0e-12),
            float(tail_gamma),
        )
        overwrite_topk_power(
            block=block,
            output=transformed,
            gamma=float(mid_gamma),
            top_k=int(mid_k),
        )
        overwrite_topk_power(
            block=block,
            output=transformed,
            gamma=float(top_gamma),
            top_k=int(top_k),
        )
        output[start:stop] = safe_normalize(transformed)
    return safe_normalize(output)


def sample_random_negatives(
    *,
    doc_count: int,
    excluded: set[int],
    count: int,
    rng: np.random.Generator,
) -> list[int]:
    negatives: list[int] = []
    while len(negatives) < count:
        batch = rng.integers(0, doc_count, size=max(count * 2, 64))
        for index in batch.tolist():
            value = int(index)
            if value not in excluded:
                negatives.append(value)
                excluded.add(value)
                if len(negatives) >= count:
                    break
    return negatives


def sample_dense_tail_negatives(
    *,
    scores: np.ndarray,
    excluded: set[int],
    count: int,
    pool_k: int,
) -> list[int]:
    if count <= 0:
        return []
    ranked = top_indices(scores, top_k=max(int(pool_k), count))
    negatives: list[int] = []
    for index in ranked.tolist():
        value = int(index)
        if value in excluded:
            continue
        negatives.append(value)
        excluded.add(value)
        if len(negatives) >= count:
            break
    return negatives


def sample_candidate_negatives(
    *,
    scores: np.ndarray,
    doc_count: int,
    excluded: set[int],
    count: int,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> list[int]:
    mode = str(args.negative_mode)
    if mode == 'random':
        return sample_random_negatives(
            doc_count=doc_count,
            excluded=excluded,
            count=count,
            rng=rng,
        )
    if mode == 'dense_tail':
        negatives = sample_dense_tail_negatives(
            scores=scores,
            excluded=excluded,
            count=count,
            pool_k=args.hard_negative_pool_k,
        )
    elif mode == 'mixed':
        hard_ratio = min(max(float(args.hard_negative_ratio), 0.0), 1.0)
        hard_count = int(round(count * hard_ratio))
        negatives = sample_dense_tail_negatives(
            scores=scores,
            excluded=excluded,
            count=hard_count,
            pool_k=args.hard_negative_pool_k,
        )
    else:
        raise ValueError(f'unknown negative mode: {mode}')
    remaining = count - len(negatives)
    if remaining > 0:
        negatives.extend(
            sample_random_negatives(
                doc_count=doc_count,
                excluded=excluded,
                count=remaining,
                rng=rng,
            ),
        )
    return negatives


def build_teacher_targets(
    *,
    query_scores: np.ndarray,
    selected: np.ndarray,
    teacher_doc_matrix: np.ndarray,
    teacher_docs: np.ndarray,
    args: argparse.Namespace,
    doc_texts: Sequence[str] | None = None,
    query_text: str | None = None,
    lm_judge: FrozenLmQueryJudge | None = None,
) -> np.ndarray:
    base = query_scores[selected].astype(np.float32, copy=False)
    if args.teacher_target_mode == 'query_dense':
        return base
    if args.teacher_target_mode in {
        'lm_query_likelihood',
        'lm_query_likelihood_blend',
        'lm_target_likelihood',
        'lm_target_likelihood_blend',
    }:
        if lm_judge is None or doc_texts is None or query_text is None:
            raise ValueError('LM target mode requires lm_judge and texts')
        if len(teacher_docs) == 0:
            return base
        selected_texts = [doc_texts[int(index)] for index in selected.tolist()]
        if args.teacher_target_mode.startswith('lm_target_likelihood'):
            rank = min(max(0, int(args.target_doc_rank)), len(teacher_docs) - 1)
            target_doc_index = int(teacher_docs[rank])
            lm_scores = lm_judge.score_target(
                query_text=query_text,
                target_text=doc_texts[target_doc_index],
                doc_texts=selected_texts,
            )
        else:
            lm_scores = lm_judge.score(
                query_text=query_text,
                doc_texts=selected_texts,
            )
        if args.teacher_target_mode in {
            'lm_query_likelihood',
            'lm_target_likelihood',
        }:
            return lm_scores.astype(np.float32, copy=False)
        weight = min(max(float(args.judge_weight), 0.0), 1.0)
        return (
            (1.0 - weight) * standardize_array(base)
            + weight * standardize_array(lm_scores)
        ).astype(np.float32, copy=False)
    if len(teacher_docs) == 0:
        return base
    rank = min(max(0, int(args.target_doc_rank)), len(teacher_docs) - 1)
    target_doc_index = int(teacher_docs[rank])
    target_scores = (
        teacher_doc_matrix @ teacher_doc_matrix[target_doc_index]
    )[selected].astype(np.float32, copy=False)
    if args.teacher_target_mode == 'target_doc_dense':
        return target_scores
    if args.teacher_target_mode == 'target_doc_dense_blend':
        weight = min(max(float(args.judge_weight), 0.0), 1.0)
        return (
            (1.0 - weight) * base
            + weight * target_scores
        ).astype(np.float32, copy=False)
    raise ValueError(f'unknown teacher target mode: {args.teacher_target_mode}')


def collect_training_groups(
    *,
    teacher_doc_matrix: np.ndarray,
    teacher_query_matrix: np.ndarray,
    train_queries: np.ndarray,
    args: argparse.Namespace,
    seed: int,
    doc_texts: Sequence[str] | None = None,
    query_texts: Sequence[str] | None = None,
    lm_judge: FrozenLmQueryJudge | None = None,
) -> GroupBatch:
    rng = np.random.default_rng(seed)
    query_rows = []
    doc_rows = []
    target_rows = []
    support_importance = np.zeros(
        teacher_doc_matrix.shape[1],
        dtype=np.float64,
    )
    train_query_list = train_queries.tolist()
    if args.max_train_groups > 0 and len(train_query_list) > args.max_train_groups:
        train_query_list = sorted(
            rng.choice(
                np.asarray(train_query_list, dtype=np.int64),
                size=args.max_train_groups,
                replace=False,
            ).tolist(),
        )
    for query_index in train_query_list:
        scores = teacher_doc_matrix @ teacher_query_matrix[int(query_index)]
        teacher_docs = top_indices(scores, top_k=args.teacher_pool_k)
        teacher_set = {int(index) for index in teacher_docs.tolist()}
        negatives = sample_candidate_negatives(
            scores=scores,
            doc_count=teacher_doc_matrix.shape[0],
            excluded=teacher_set,
            count=args.random_negatives,
            args=args,
            rng=rng,
        )
        selected = np.asarray(
            teacher_docs.tolist() + negatives,
            dtype=np.int64,
        )
        targets = build_teacher_targets(
            query_scores=scores,
            selected=selected,
            teacher_doc_matrix=teacher_doc_matrix,
            teacher_docs=teacher_docs,
            args=args,
            doc_texts=doc_texts,
            query_text=(
                None
                if query_texts is None
                else query_texts[int(query_index)]
            ),
            lm_judge=lm_judge,
        )
        if args.support_score_mode == 'teacher_interaction':
            support_importance += support_interaction_importance(
                query=teacher_query_matrix[int(query_index)],
                docs=teacher_doc_matrix[selected],
                targets=targets,
                temperature=args.teacher_temperature,
            )
        elif args.support_score_mode == 'teacher_topk_uniform':
            support_importance += support_topk_uniform_importance(
                query=teacher_query_matrix[int(query_index)],
                docs=teacher_doc_matrix[teacher_docs],
            )
        query_rows.append(int(query_index))
        doc_rows.append(selected)
        target_rows.append(targets)
    if not doc_rows:
        raise ValueError('no training groups collected')
    support_weights = None
    if args.support_score_mode != 'row_abs':
        support_weights = normalize_support_importance(
            support_importance,
            power=args.support_importance_power,
            clip_min=args.support_importance_clip_min,
            clip_max=args.support_importance_clip_max,
        )
    return GroupBatch(
        query_indices=np.asarray(query_rows, dtype=np.int64),
        doc_indices=np.asarray(doc_rows, dtype=np.int64),
        targets=np.asarray(target_rows, dtype=np.float32),
        support_weights=support_weights,
    )


def support_interaction_importance(
    *,
    query: np.ndarray,
    docs: np.ndarray,
    targets: np.ndarray,
    temperature: float,
) -> np.ndarray:
    logits = targets.astype(np.float64, copy=False)
    temperature = max(float(temperature), 1.0e-6)
    logits = logits / temperature
    logits = logits - float(np.max(logits))
    weights = np.exp(logits)
    denom = float(np.sum(weights))
    if denom <= 0.0 or not np.isfinite(denom):
        weights = np.full_like(weights, 1.0 / max(1, len(weights)))
    else:
        weights = weights / denom
    interactions = np.abs(docs * query[None, :]).astype(np.float64, copy=False)
    return (weights[:, None] * interactions).sum(axis=0)


def support_topk_uniform_importance(
    *,
    query: np.ndarray,
    docs: np.ndarray,
) -> np.ndarray:
    interactions = np.abs(docs * query[None, :]).astype(np.float64, copy=False)
    return interactions.mean(axis=0)


def normalize_support_importance(
    values: np.ndarray,
    *,
    power: float,
    clip_min: float,
    clip_max: float,
) -> np.ndarray:
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all() or float(np.max(values)) <= 0.0:
        return np.ones_like(values, dtype=np.float32)
    if power <= 0.0:
        raise ValueError(f'support importance power must be > 0: {power}')
    if clip_min <= 0.0:
        raise ValueError(f'support importance clip min must be > 0: {clip_min}')
    if clip_max < clip_min:
        raise ValueError(
            'support importance clip max must be >= clip min: '
            f'{clip_max} < {clip_min}',
        )
    floor = float(np.percentile(values, 5))
    values = np.maximum(values, floor)
    mean_value = float(np.mean(values))
    if mean_value <= 0.0:
        return np.ones_like(values, dtype=np.float32)
    values = values / mean_value
    if power != 1.0:
        values = np.power(values, power)
        powered_mean = float(np.mean(values))
        if powered_mean <= 0.0 or not np.isfinite(powered_mean):
            return np.ones_like(values, dtype=np.float32)
        values = values / powered_mean
    values = np.clip(values, clip_min, clip_max)
    return values.astype(np.float32)


def support_weight_summary(values: np.ndarray | None) -> dict[str, float] | None:
    if values is None:
        return None
    return {
        'max': round(float(np.max(values)), 6),
        'mean': round(float(np.mean(values)), 6),
        'min': round(float(np.min(values)), 6),
        'p50': round(float(np.percentile(values, 50)), 6),
        'p95': round(float(np.percentile(values, 95)), 6),
    }


def coordinate_gain_summary(
    model: DreamLitePostingEncoder,
) -> dict[str, float] | None:
    if not model.coordinate_gain:
        return None
    layer = model.doc_layer
    if not isinstance(layer, CoordinateGainLayer):
        return None
    with torch.no_grad():
        clipped = torch.clamp(
            layer.log_gain.detach(),
            min=-layer.gain_clip,
            max=layer.gain_clip,
        )
        gains = torch.exp(clipped).cpu().numpy()
    return {
        'max': round(float(np.max(gains)), 6),
        'mean': round(float(np.mean(gains)), 6),
        'min': round(float(np.min(gains)), 6),
        'p05': round(float(np.percentile(gains, 5)), 6),
        'p50': round(float(np.percentile(gains, 50)), 6),
        'p95': round(float(np.percentile(gains, 95)), 6),
    }


def save_encoder_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    model: DreamLitePostingEncoder,
    task: str,
    train_payload: dict[str, Any],
    variant: str,
) -> None:
    state_dict = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }
    checkpoint = {
        'config': {
            'active_dims': int(args.active_dims),
            'coordinate_gain_clip': float(args.coordinate_gain_clip),
            'hidden_dims': int(args.hidden_dims),
            'packing_temperature': float(args.packing_temperature),
            'residual_scale': float(args.residual_scale),
            'support_importance_clip_max': float(
                args.support_importance_clip_max,
            ),
            'support_importance_clip_min': float(
                args.support_importance_clip_min,
            ),
            'support_importance_power': float(args.support_importance_power),
            'support_score_mode': str(args.support_score_mode),
            'task': task,
            'variant': variant,
        },
        'state_dict': state_dict,
        'training': train_payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def train_encoder(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    groups: GroupBatch,
    variant: str,
    args: argparse.Namespace,
) -> tuple[DreamLitePostingEncoder, dict[str, Any]]:
    torch.manual_seed(args.seed + sum(ord(ch) for ch in variant))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DreamLitePostingEncoder(
        input_dims=doc_matrix.shape[1],
        hidden_dims=args.hidden_dims,
        residual_scale=args.residual_scale,
        variant=variant,
        active_dims=args.active_dims,
        coordinate_gain_clip=args.coordinate_gain_clip,
        support_weights=groups.support_weights,
        packing_temperature=args.packing_temperature,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(groups.query_indices, dtype=torch.long),
        torch.tensor(groups.doc_indices, dtype=torch.long),
        torch.tensor(groups.targets, dtype=torch.float32),
    )
    train_dataset, validation_dataset = split_group_dataset(
        dataset,
        fraction=args.validation_fraction,
        seed=args.seed + sum(ord(ch) for ch in variant),
    )
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )
    doc_tensor = torch.tensor(doc_matrix, dtype=torch.float32, device=device)
    query_tensor = torch.tensor(query_matrix, dtype=torch.float32, device=device)
    losses: list[float] = []
    listwise_losses: list[float] = []
    score_losses: list[float] = []
    baseline_score_losses: list[float] = []
    utility_losses: list[float] = []
    top1_losses: list[float] = []
    topk_mass_losses: list[float] = []
    topk_recall_losses: list[float] = []
    pairwise_losses: list[float] = []
    support_losses: list[float] = []
    validation_listwise_losses: list[float] = []
    validation_baseline_score_losses: list[float] = []
    validation_utility_losses: list[float] = []
    validation_top1_losses: list[float] = []
    validation_topk_mass_losses: list[float] = []
    validation_topk_recall_losses: list[float] = []
    validation_pairwise_losses: list[float] = []
    validation_support_losses: list[float] = []
    validation_active_recalls: list[float] = []
    validation_teacher_topk_recalls: list[float] = []
    validation_teacher_top1_agreements: list[float] = []
    best_epoch = 0
    best_key = (float('inf'), float('inf'))
    best_state = copy.deepcopy(model.state_dict())
    initial = evaluate_objective(
        model=model,
        loader=validation_loader,
        doc_tensor=doc_tensor,
        query_tensor=query_tensor,
        args=args,
    )
    if passes_validation_gate(initial, args):
        best_key = objective_selection_key(initial, args)
    model.train()
    for epoch_index in range(args.epochs):
        epoch_loss = []
        epoch_listwise = []
        epoch_score = []
        epoch_baseline_score = []
        epoch_utility = []
        epoch_top1 = []
        epoch_topk_mass = []
        epoch_topk_recall = []
        epoch_pairwise = []
        epoch_support = []
        for query_indices, doc_indices, targets in loader:
            query_indices = query_indices.to(device)
            doc_indices = doc_indices.to(device)
            targets = targets.to(device)
            query_rows = query_tensor[query_indices]
            doc_rows = doc_tensor[doc_indices]
            scores = model.score_groups(
                query_rows,
                doc_rows,
                active_dims=args.active_dims,
            )
            listwise_loss = dense_kl_loss(
                scores=scores,
                targets=targets,
                args=args,
            )
            score_loss = standardized_score_loss(scores=scores, targets=targets)
            baseline_score_loss = baseline_sparse_score_loss(
                scores=scores,
                query_rows=query_rows,
                doc_rows=doc_rows,
                active_dims=args.active_dims,
            )
            utility_loss = dense_utility_attention_loss(
                scores=scores,
                targets=targets,
                args=args,
            )
            top1_loss = dense_top1_competition_loss(
                scores=scores,
                targets=targets,
                args=args,
            )
            topk_mass_loss = dense_topk_mass_loss(
                scores=scores,
                targets=targets,
                args=args,
            )
            topk_recall_loss = dense_topk_recall_surrogate_loss(
                scores=scores,
                targets=targets,
                args=args,
            )
            pairwise_loss = dense_pairwise_order_loss(
                scores=scores,
                targets=targets,
                args=args,
            )
            support_loss = dense_support_loss(
                model=model,
                query_rows=query_rows,
                doc_rows=doc_rows,
                active_dims=args.active_dims,
            )
            loss = (
                args.listwise_weight * listwise_loss
                + args.score_weight * score_loss
                + args.baseline_score_weight * baseline_score_loss
                + args.utility_weight * utility_loss
                + args.top1_weight * top1_loss
                + args.topk_mass_weight * topk_mass_loss
                + args.topk_recall_weight * topk_recall_loss
                + args.pairwise_weight * pairwise_loss
                + args.support_weight * support_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss.append(float(loss.detach().cpu()))
            epoch_listwise.append(float(listwise_loss.detach().cpu()))
            epoch_score.append(float(score_loss.detach().cpu()))
            epoch_baseline_score.append(
                float(baseline_score_loss.detach().cpu()),
            )
            epoch_utility.append(float(utility_loss.detach().cpu()))
            epoch_top1.append(float(top1_loss.detach().cpu()))
            epoch_topk_mass.append(float(topk_mass_loss.detach().cpu()))
            epoch_topk_recall.append(float(topk_recall_loss.detach().cpu()))
            epoch_pairwise.append(float(pairwise_loss.detach().cpu()))
            epoch_support.append(float(support_loss.detach().cpu()))
        losses.append(mean(epoch_loss))
        listwise_losses.append(mean(epoch_listwise))
        score_losses.append(mean(epoch_score))
        baseline_score_losses.append(mean(epoch_baseline_score))
        utility_losses.append(mean(epoch_utility))
        top1_losses.append(mean(epoch_top1))
        topk_mass_losses.append(mean(epoch_topk_mass))
        topk_recall_losses.append(mean(epoch_topk_recall))
        pairwise_losses.append(mean(epoch_pairwise))
        support_losses.append(mean(epoch_support))
        validation = evaluate_objective(
            model=model,
            loader=validation_loader,
            doc_tensor=doc_tensor,
            query_tensor=query_tensor,
            args=args,
        )
        validation_listwise_losses.append(validation['listwise_loss'])
        validation_baseline_score_losses.append(
            validation['baseline_score_loss'],
        )
        validation_utility_losses.append(validation['utility_loss'])
        validation_top1_losses.append(validation['top1_loss'])
        validation_topk_mass_losses.append(validation['topk_mass_loss'])
        validation_topk_recall_losses.append(validation['topk_recall_loss'])
        validation_pairwise_losses.append(validation['pairwise_loss'])
        validation_support_losses.append(validation['support_loss'])
        validation_active_recalls.append(validation['active_recall'])
        validation_teacher_topk_recalls.append(
            validation['teacher_topk_recall'],
        )
        validation_teacher_top1_agreements.append(
            validation['teacher_top1_agreement'],
        )
        if passes_validation_gate(validation, args, baseline=initial):
            candidate_key = objective_selection_key(validation, args)
            if candidate_key < best_key:
                best_key = candidate_key
                best_epoch = epoch_index + 1
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.cpu(), {
        'device': str(device),
        'docs_per_group': int(groups.doc_indices.shape[1]),
        'groups': int(len(groups.query_indices)),
        'coordinate_gain_summary': coordinate_gain_summary(model),
        'initial_validation_listwise_loss': round(
            initial['listwise_loss'],
            6,
        ),
        'initial_validation_baseline_score_loss': round(
            initial['baseline_score_loss'],
            6,
        ),
        'initial_validation_utility_loss': round(
            initial['utility_loss'],
            6,
        ),
        'initial_validation_top1_loss': round(
            initial['top1_loss'],
            6,
        ),
        'initial_validation_pairwise_loss': round(
            initial['pairwise_loss'],
            6,
        ),
        'initial_validation_support_loss': round(
            initial['support_loss'],
            6,
        ),
        'initial_validation_active_recall': round(
            initial['active_recall'],
            6,
        ),
        'initial_validation_teacher_topk_recall': round(
            initial['teacher_topk_recall'],
            6,
        ),
        'initial_validation_teacher_top1_agreement': round(
            initial['teacher_top1_agreement'],
            6,
        ),
        'listwise_losses': round_list(listwise_losses),
        'losses': round_list(losses),
        'baseline_score_losses': round_list(baseline_score_losses),
        'pairwise_losses': round_list(pairwise_losses),
        'selected_epoch': int(best_epoch),
        'score_losses': round_list(score_losses),
        'support_importance_clip_max': float(args.support_importance_clip_max),
        'support_importance_clip_min': float(args.support_importance_clip_min),
        'support_importance_power': float(args.support_importance_power),
        'support_score_mode': args.support_score_mode,
        'support_losses': round_list(support_losses),
        'support_weight_summary': support_weight_summary(groups.support_weights),
        'top1_losses': round_list(top1_losses),
        'topk_mass_losses': round_list(topk_mass_losses),
        'topk_recall_losses': round_list(topk_recall_losses),
        'utility_losses': round_list(utility_losses),
        'train_groups': int(len(train_dataset)),
        'validation_groups': int(len(validation_dataset)),
        'validation_listwise_losses': round_list(validation_listwise_losses),
        'validation_baseline_score_losses': round_list(
            validation_baseline_score_losses,
        ),
        'validation_utility_losses': round_list(validation_utility_losses),
        'validation_top1_losses': round_list(validation_top1_losses),
        'validation_topk_mass_losses': round_list(
            validation_topk_mass_losses,
        ),
        'validation_topk_recall_losses': round_list(
            validation_topk_recall_losses,
        ),
        'validation_pairwise_losses': round_list(validation_pairwise_losses),
        'validation_support_losses': round_list(validation_support_losses),
        'validation_active_recalls': round_list(validation_active_recalls),
        'validation_teacher_topk_recalls': round_list(
            validation_teacher_topk_recalls,
        ),
        'validation_teacher_top1_agreements': round_list(
            validation_teacher_top1_agreements,
        ),
    }


def split_group_dataset(
    dataset: TensorDataset,
    *,
    fraction: float,
    seed: int,
) -> tuple[TensorDataset, TensorDataset]:
    if len(dataset) < 2:
        return dataset, dataset
    fraction = min(max(float(fraction), 0.0), 0.8)
    validation_count = max(1, int(round(len(dataset) * fraction)))
    rng = np.random.default_rng(seed)
    indices = np.arange(len(dataset), dtype=np.int64)
    rng.shuffle(indices)
    validation_indices = np.asarray(
        sorted(indices[:validation_count].tolist()),
        dtype=np.int64,
    )
    train_indices = np.asarray(
        sorted(indices[validation_count:].tolist()),
        dtype=np.int64,
    )
    if len(train_indices) == 0:
        train_indices = validation_indices
    tensors = dataset.tensors
    train_tensors = tuple(tensor[train_indices] for tensor in tensors)
    validation_tensors = tuple(tensor[validation_indices] for tensor in tensors)
    return TensorDataset(*train_tensors), TensorDataset(*validation_tensors)


def evaluate_objective(
    *,
    model: DreamLitePostingEncoder,
    loader: DataLoader,
    doc_tensor: torch.Tensor,
    query_tensor: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    listwise_values = []
    baseline_score_values = []
    utility_values = []
    top1_values = []
    topk_mass_values = []
    topk_recall_values = []
    pairwise_values = []
    support_values = []
    active_values = []
    teacher_topk_values = []
    teacher_top1_values = []
    with torch.no_grad():
        for query_indices, doc_indices, targets in loader:
            query_indices = query_indices.to(query_tensor.device)
            doc_indices = doc_indices.to(doc_tensor.device)
            targets = targets.to(doc_tensor.device)
            query_rows = query_tensor[query_indices]
            doc_rows = doc_tensor[doc_indices]
            scores = model.score_groups(
                query_rows,
                doc_rows,
                active_dims=args.active_dims,
            )
            listwise_values.append(
                float(
                    dense_kl_loss(
                        scores=scores,
                        targets=targets,
                        args=args,
                    ).detach().cpu(),
                ),
            )
            pairwise_values.append(
                float(
                    dense_pairwise_order_loss(
                        scores=scores,
                        targets=targets,
                        args=args,
                    ).detach().cpu(),
                ),
            )
            baseline_score_values.append(
                float(
                    baseline_sparse_score_loss(
                        scores=scores,
                        query_rows=query_rows,
                        doc_rows=doc_rows,
                        active_dims=args.active_dims,
                    ).detach().cpu(),
                ),
            )
            utility_values.append(
                float(
                    dense_utility_attention_loss(
                        scores=scores,
                        targets=targets,
                        args=args,
                    ).detach().cpu(),
                ),
            )
            top1_values.append(
                float(
                    dense_top1_competition_loss(
                        scores=scores,
                        targets=targets,
                        args=args,
                    ).detach().cpu(),
                ),
            )
            topk_mass_values.append(
                float(
                    dense_topk_mass_loss(
                        scores=scores,
                        targets=targets,
                        args=args,
                    ).detach().cpu(),
                ),
            )
            topk_recall_values.append(
                float(
                    dense_topk_recall_surrogate_loss(
                        scores=scores,
                        targets=targets,
                        args=args,
                    ).detach().cpu(),
                ),
            )
            support_values.append(
                float(
                    dense_support_loss(
                        model=model,
                        query_rows=query_rows,
                        doc_rows=doc_rows,
                        active_dims=args.active_dims,
                    ).detach().cpu(),
                ),
            )
            active_values.append(
                float(
                    dense_active_recall(
                        model=model,
                        query_rows=query_rows,
                        doc_rows=doc_rows,
                        active_dims=args.active_dims,
                    ).detach().cpu(),
                ),
            )
            teacher_topk_values.append(
                float(
                    candidate_teacher_topk_recall(
                        scores=scores,
                        targets=targets,
                        k=args.rank_guard_k,
                    ).detach().cpu(),
                ),
            )
            teacher_top1_values.append(
                float(
                    candidate_teacher_top1_agreement(
                        scores=scores,
                        targets=targets,
                    ).detach().cpu(),
                ),
            )
    if was_training:
        model.train()
    return {
        'active_recall': mean(active_values),
        'baseline_score_loss': mean(baseline_score_values),
        'listwise_loss': mean(listwise_values),
        'pairwise_loss': mean(pairwise_values),
        'support_loss': mean(support_values),
        'teacher_top1_agreement': mean(teacher_top1_values),
        'teacher_topk_recall': mean(teacher_topk_values),
        'top1_loss': mean(top1_values),
        'topk_mass_loss': mean(topk_mass_values),
        'topk_recall_loss': mean(topk_recall_values),
        'utility_loss': mean(utility_values),
    }


def objective_selection_key(
    validation: dict[str, float],
    args: argparse.Namespace,
) -> tuple[float, float]:
    primary = (
        validation['listwise_loss']
        + args.selection_utility_weight * validation['utility_loss']
        + args.selection_top1_weight * validation['top1_loss']
        + args.selection_topk_mass_weight * validation['topk_mass_loss']
        + args.selection_topk_recall_weight * validation['topk_recall_loss']
        + args.selection_pairwise_weight * validation['pairwise_loss']
        + args.selection_baseline_score_weight * validation['baseline_score_loss']
    )
    return primary, validation['support_loss']


def passes_validation_gate(
    validation: dict[str, float],
    args: argparse.Namespace,
    baseline: dict[str, float] | None = None,
) -> bool:
    absolute_ok = (
        validation['support_loss'] <= args.max_support_loss
        and validation['active_recall'] >= args.min_active_recall
        and (
            validation['teacher_topk_recall']
            >= args.min_teacher_topk_recall
        )
        and (
            validation['teacher_top1_agreement']
            >= args.min_teacher_top1_agreement
        )
    )
    if not absolute_ok:
        return False
    if baseline is None:
        return True
    return (
        validation['teacher_topk_recall']
        + args.max_teacher_topk_recall_drop
        >= baseline['teacher_topk_recall']
        and validation['teacher_top1_agreement']
        + args.max_teacher_top1_agreement_drop
        >= baseline['teacher_top1_agreement']
    )


def dense_kl_loss(
    *,
    scores: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    teacher_log = F.log_softmax(targets / args.teacher_temperature, dim=1)
    teacher = teacher_log.exp()
    student_log = F.log_softmax(scores / args.student_temperature, dim=1)
    return (teacher * (teacher_log - student_log)).sum(dim=1).mean()


def dense_utility_attention_loss(
    *,
    scores: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    utility = targets - targets.mean(dim=1, keepdim=True)
    utility_scale = torch.clamp(
        utility.std(dim=1, keepdim=True),
        min=1.0e-4,
    )
    utility = utility / utility_scale
    student = F.softmax(scores / args.student_temperature, dim=1)
    return -(student * utility).sum(dim=1).mean()


def dense_top1_competition_loss(
    *,
    scores: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    labels = targets.argmax(dim=1)
    return F.cross_entropy(scores / args.student_temperature, labels)


def dense_topk_mass_loss(
    *,
    scores: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    top_k = min(max(1, int(args.topk_mass_k)), scores.shape[1])
    target_top = torch.topk(targets, top_k, dim=1).indices
    target_mask = torch.zeros_like(targets, dtype=torch.bool)
    target_mask.scatter_(1, target_top, True)
    student = F.softmax(scores / args.student_temperature, dim=1)
    mass = student.masked_fill(~target_mask, 0.0).sum(dim=1)
    return -torch.log(torch.clamp(mass, min=1.0e-8)).mean()


def dense_topk_recall_surrogate_loss(
    *,
    scores: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    """Protect dense teacher top-k membership with a soft pairwise margin."""
    top_k = min(max(1, int(args.topk_recall_k)), scores.shape[1] - 1)
    if args.topk_recall_weight <= 0.0 or top_k <= 0:
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    target_top = torch.topk(targets, top_k, dim=1).indices
    top_mask = torch.zeros_like(targets, dtype=torch.bool)
    top_mask.scatter_(1, target_top, True)

    top_scores = scores.gather(1, target_top)
    top_targets = targets.gather(1, target_top)
    tail_scores = scores.masked_fill(top_mask, float('-inf'))
    tail_targets = targets.masked_fill(top_mask, float('-inf'))
    tail_count = min(max(1, top_k), scores.shape[1] - top_k)
    tail_indices = torch.topk(tail_targets, tail_count, dim=1).indices
    tail_scores = tail_scores.gather(1, tail_indices)
    tail_targets = tail_targets.gather(1, tail_indices)

    score_delta = top_scores[:, :, None] - tail_scores[:, None, :]
    target_delta = torch.clamp(
        top_targets[:, :, None] - tail_targets[:, None, :],
        min=0.0,
    )
    target_scale = torch.clamp(
        target_delta.detach().mean(dim=(1, 2), keepdim=True),
        min=1.0e-4,
    )
    pair_weights = torch.clamp(target_delta / target_scale, max=4.0)
    raw_loss = F.softplus(-args.topk_recall_scale * score_delta)
    return (raw_loss * pair_weights).sum() / torch.clamp(
        pair_weights.sum(),
        min=1.0,
    )


def dense_pairwise_order_loss(
    *,
    scores: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    winner_count = min(args.pairwise_winners, scores.shape[1] - 1)
    if args.pairwise_weight <= 0.0 or winner_count <= 0:
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    loser_scores = scores[:, winner_count:]
    if loser_scores.shape[1] == 0:
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    winner_scores = scores[:, :winner_count]
    winner_targets = targets[:, :winner_count]
    loser_targets = targets[:, winner_count:]
    score_delta = winner_scores[:, :, None] - loser_scores[:, None, :]
    target_delta = torch.clamp(
        winner_targets[:, :, None] - loser_targets[:, None, :],
        min=0.0,
    )
    target_scale = torch.clamp(
        target_delta.detach().mean(dim=(1, 2), keepdim=True),
        min=1.0e-4,
    )
    pair_weights = torch.clamp(target_delta / target_scale, max=4.0)
    raw_loss = F.softplus(-args.pairwise_scale * score_delta)
    return (raw_loss * pair_weights).sum() / torch.clamp(
        pair_weights.sum(),
        min=1.0,
    )


def candidate_teacher_topk_recall(
    *,
    scores: torch.Tensor,
    targets: torch.Tensor,
    k: int,
) -> torch.Tensor:
    candidate_count = scores.shape[1]
    top_k = min(max(1, int(k)), candidate_count)
    score_top = torch.topk(scores, top_k, dim=1).indices
    target_top = torch.topk(targets, top_k, dim=1).indices
    score_mask = torch.zeros_like(scores, dtype=torch.bool)
    target_mask = torch.zeros_like(targets, dtype=torch.bool)
    score_mask.scatter_(1, score_top, True)
    target_mask.scatter_(1, target_top, True)
    return (score_mask & target_mask).sum(dim=1).float().mean() / float(top_k)


def candidate_teacher_top1_agreement(
    *,
    scores: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    return (scores.argmax(dim=1) == targets.argmax(dim=1)).float().mean()


def standardized_score_loss(
    *,
    scores: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    centered_scores = scores - scores.mean(dim=1, keepdim=True)
    centered_targets = targets - targets.mean(dim=1, keepdim=True)
    score_scale = torch.clamp(centered_scores.std(dim=1, keepdim=True), min=1.0e-4)
    target_scale = torch.clamp(
        centered_targets.std(dim=1, keepdim=True),
        min=1.0e-4,
    )
    norm_scores = centered_scores / score_scale
    norm_targets = centered_targets / target_scale
    return ((norm_scores - norm_targets) ** 2).mean()


def baseline_sparse_score_loss(
    *,
    scores: torch.Tensor,
    query_rows: torch.Tensor,
    doc_rows: torch.Tensor,
    active_dims: int,
) -> torch.Tensor:
    """Anchor learned scores to the current dense-topk sparse surface."""
    query_sparse = hard_topk_normalize(query_rows, active_dims)
    doc_shape = doc_rows.shape
    flat_docs = doc_rows.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
    doc_sparse = hard_topk_normalize(flat_docs, active_dims)
    doc_sparse = doc_sparse.reshape(
        doc_shape[0],
        doc_shape[1],
        doc_shape[2],
    )
    baseline_scores = (query_sparse[:, None, :] * doc_sparse).sum(dim=-1)
    return standardized_score_loss(
        scores=scores,
        targets=baseline_scores.detach(),
    )


def dense_support_loss(
    *,
    model: DreamLitePostingEncoder,
    query_rows: torch.Tensor,
    doc_rows: torch.Tensor,
    active_dims: int,
) -> torch.Tensor:
    query_projected = model.project_queries(query_rows)
    query_target = support_target(
        rows=query_rows,
        model=model,
        active_dims=active_dims,
    )
    doc_shape = doc_rows.shape
    flat_docs = doc_rows.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
    doc_projected = model.project_docs(flat_docs)
    doc_target = support_target(
        rows=flat_docs,
        model=model,
        active_dims=active_dims,
    )
    query_loss = 1.0 - (query_projected * query_target).sum(dim=-1).mean()
    doc_loss = 1.0 - (doc_projected * doc_target).sum(dim=-1).mean()
    return 0.5 * (query_loss + doc_loss)


def support_target(
    *,
    rows: torch.Tensor,
    model: DreamLitePostingEncoder,
    active_dims: int,
) -> torch.Tensor:
    if model.locked_support:
        return weighted_hard_topk_normalize(
            rows,
            active_dims,
            support_weights=model.support_weights,
        )
    return F.normalize(rows, dim=-1)


def dense_active_recall(
    *,
    model: DreamLitePostingEncoder,
    query_rows: torch.Tensor,
    doc_rows: torch.Tensor,
    active_dims: int,
) -> torch.Tensor:
    query_projected = model.project_queries(query_rows)
    query_recall = topk_membership_recall(
        predicted=query_projected,
        target=query_rows,
        active_dims=active_dims,
        support_weights=model.support_weights,
    )
    doc_shape = doc_rows.shape
    flat_docs = doc_rows.reshape(doc_shape[0] * doc_shape[1], doc_shape[2])
    doc_projected = model.project_docs(flat_docs)
    doc_recall = topk_membership_recall(
        predicted=doc_projected,
        target=flat_docs,
        active_dims=active_dims,
        support_weights=model.support_weights,
    )
    return 0.5 * (query_recall + doc_recall)


def topk_membership_recall(
    *,
    predicted: torch.Tensor,
    target: torch.Tensor,
    active_dims: int,
    support_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    dims = predicted.shape[-1]
    active_dims = min(max(1, int(active_dims)), dims)
    pred_rank = predicted.abs()
    target_rank = target.abs()
    if support_weights is not None:
        weights = support_weights.to(device=predicted.device, dtype=predicted.dtype)
        pred_rank = pred_rank * weights
        target_rank = target_rank * weights
    pred_top = torch.topk(pred_rank, active_dims, dim=-1).indices
    target_top = torch.topk(target_rank, active_dims, dim=-1).indices
    pred_mask = torch.zeros_like(predicted, dtype=torch.bool)
    target_mask = torch.zeros_like(target, dtype=torch.bool)
    pred_mask.scatter_(-1, pred_top, True)
    target_mask.scatter_(-1, target_top, True)
    recall = (pred_mask & target_mask).sum(dim=-1).float() / float(active_dims)
    return recall.mean()


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(values))


def round_list(values: Sequence[float]) -> list[float]:
    return [round(float(value), 6) for value in values]


def split_train_selector_eval(
    query_count: int,
    *,
    train_fraction: float,
    selector_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError('train-query-fraction must be between 0 and 1')
    if not 0.0 < selector_fraction < 1.0:
        raise ValueError('selector-query-fraction must be between 0 and 1')
    if train_fraction + selector_fraction >= 1.0:
        raise ValueError(
            'train-query-fraction + selector-query-fraction must be < 1',
        )
    rng = np.random.default_rng(seed)
    indices = np.arange(query_count, dtype=np.int64)
    rng.shuffle(indices)
    train_count = max(1, int(round(query_count * train_fraction)))
    selector_count = max(1, int(round(query_count * selector_fraction)))
    if train_count + selector_count >= query_count:
        selector_count = max(1, query_count - train_count - 1)
    train = np.asarray(sorted(indices[:train_count].tolist()), dtype=np.int64)
    selector_stop = train_count + selector_count
    selector = np.asarray(
        sorted(indices[train_count:selector_stop].tolist()),
        dtype=np.int64,
    )
    eval_indices = np.asarray(
        sorted(indices[selector_stop:].tolist()),
        dtype=np.int64,
    )
    if len(eval_indices) == 0:
        eval_indices = selector
    return train, selector, eval_indices


def sparse_dense_overlap_at_100(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    doc_postings: np.ndarray,
    query_postings: np.ndarray,
    selector_queries: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    cutoff_values = {
        20,
        100,
        200,
        int(args.selector_overlap_gate_k),
        int(args.selector_coverage_gate_k),
        int(args.selector_utility_gate_k),
    }
    for gate_k, _ in selector_overlap_gate_specs(args):
        cutoff_values.add(gate_k)
    cutoffs = tuple(sorted(cutoff for cutoff in cutoff_values if cutoff > 0))
    if len(selector_queries) == 0:
        empty = {
            'mean_touched_docs': 0.0,
            'mean_touched_ratio': 0.0,
            'queries': 0,
            'teacher_mass_pool_k': 0,
        }
        for cutoff in cutoffs:
            empty[f'candidate_coverage_at_{cutoff}'] = 0.0
            empty[f'overlap_at_{cutoff}'] = 0.0
            empty[f'rank_teacher_mass_at_{cutoff}'] = 0.0
        return empty
    doc_sparse = topk_sparse(
        doc_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    query_sparse = topk_sparse(
        query_postings,
        active_dims=args.active_dims,
        normalize=True,
    )
    heads = build_coordinate_heads(doc_sparse, prefix=args.prefix)
    doc_count = len(doc_matrix)
    budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.budget)),
    )
    overlaps: dict[int, list[float]] = {cutoff: [] for cutoff in cutoffs}
    candidate_coverages: dict[int, list[float]] = {
        cutoff: [] for cutoff in cutoffs
    }
    rank_teacher_masses: dict[int, list[float]] = {
        cutoff: [] for cutoff in cutoffs
    }
    touched = []
    max_cutoff = max(cutoffs)
    utility_pool_k = min(
        max(1, int(args.selector_utility_pool_k)),
        doc_count,
    )
    dense_top_k = max(max_cutoff, utility_pool_k)
    dense_rankings = dense_top_indices_for_queries(
        doc_matrix=doc_matrix,
        query_matrix=query_matrix,
        query_indices=selector_queries,
        top_k=dense_top_k,
        batch_size=args.query_batch_size,
    )
    utility_temperature = max(float(args.selector_utility_temperature), 1.0e-6)
    for query_index in selector_queries.tolist():
        dense_ranked = dense_rankings[int(query_index)]
        utility_docs = dense_ranked[:utility_pool_k]
        utility_scores = doc_matrix[utility_docs] @ query_matrix[int(query_index)]
        utility_logits = utility_scores / utility_temperature
        utility_logits = utility_logits - float(np.max(utility_logits))
        utility_weights = np.exp(utility_logits)
        utility_weights = utility_weights / max(float(np.sum(utility_weights)), 1.0e-12)
        utility_by_doc = {
            int(doc_index): float(weight)
            for doc_index, weight in zip(utility_docs.tolist(), utility_weights)
        }
        dense_by_cutoff = {
            cutoff: set(
                int(index)
                for index in dense_ranked[:min(cutoff, len(dense_ranked))].tolist()
            )
            for cutoff in cutoffs
        }
        candidates = heads.candidates(query_sparse[int(query_index)])
        sparse_scores = doc_sparse[candidates] @ query_sparse[int(query_index)]
        selected = select_budget(candidates, sparse_scores, budget_docs)
        selected_scores = doc_sparse[selected] @ query_sparse[int(query_index)]
        source_ranked = selected[
            np.argsort(-selected_scores, kind='mergesort')[:max_cutoff]
        ]
        source_by_cutoff = {
            cutoff: set(
                int(index)
                for index in source_ranked[:min(cutoff, len(source_ranked))].tolist()
            )
            for cutoff in cutoffs
        }
        selected_set = set(int(index) for index in selected.tolist())
        for cutoff in cutoffs:
            dense_top = dense_by_cutoff[cutoff]
            denom = float(max(1, len(dense_top)))
            overlaps[cutoff].append(
                len(dense_top & source_by_cutoff[cutoff]) / denom,
            )
            candidate_coverages[cutoff].append(
                len(dense_top & selected_set) / denom,
            )
            rank_teacher_masses[cutoff].append(
                sum(
                    utility_by_doc.get(int(index), 0.0)
                    for index in source_by_cutoff[cutoff]
                ),
            )
        touched.append(float(len(selected)))
    payload = {
        'mean_touched_docs': round(float(np.mean(touched)), 6),
        'mean_touched_ratio': round(
            float(np.mean(touched)) / float(max(doc_count, 1)),
            6,
        ),
        'queries': int(len(selector_queries)),
        'teacher_mass_pool_k': int(utility_pool_k),
        'teacher_mass_temperature': round(float(utility_temperature), 6),
    }
    for cutoff in cutoffs:
        payload[f'candidate_coverage_at_{cutoff}'] = round(
            float(np.mean(candidate_coverages[cutoff])),
            6,
        )
        payload[f'overlap_at_{cutoff}'] = round(
            float(np.mean(overlaps[cutoff])),
            6,
        )
        payload[f'rank_teacher_mass_at_{cutoff}'] = round(
            float(np.mean(rank_teacher_masses[cutoff])),
            6,
        )
    return payload


def project_matrix(
    model: DreamLitePostingEncoder,
    matrix: np.ndarray,
    *,
    kind: str,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            batch = torch.tensor(
                matrix[start:start + batch_size],
                dtype=torch.float32,
            )
            if kind == 'doc':
                projected = model.project_docs(batch)
            elif kind == 'query':
                projected = model.project_queries(batch)
            else:
                raise ValueError(f'unknown projection kind: {kind}')
            chunks.append(projected.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def evaluate_sparse_posting_source(**kwargs: Any) -> dict[str, Any]:
    sources, _rankings = evaluate_posting_source_with_rankings(**kwargs)
    return sources


def run_task(
    task_root: Path,
    *,
    args: argparse.Namespace,
    lm_judge: FrozenLmQueryJudge | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    task = task_root.name
    log(f'{task}: load rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    documents = sample_rows(documents, limit=args.doc_limit, rng=rng)
    queries = sample_rows(queries, limit=args.query_limit, rng=rng)
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    split_seed = args.seed + sum(ord(ch) for ch in task)
    if args.selector_query_fraction > 0.0:
        train_queries, selector_queries, eval_queries = split_train_selector_eval(
            len(queries.ids),
            train_fraction=args.train_query_fraction,
            selector_fraction=args.selector_query_fraction,
            seed=split_seed,
        )
    else:
        train_queries, eval_queries = split_queries(
            len(queries.ids),
            fraction=args.train_query_fraction,
            seed=split_seed,
        )
        selector_queries = np.asarray([], dtype=np.int64)
    eval_query_ids = {queries.ids[int(index)] for index in eval_queries.tolist()}
    eval_qrels = {
        query_id: rels
        for query_id, rels in qrels.items()
        if query_id in eval_query_ids
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train={len(train_queries)} selector={len(selector_queries)} '
        f'eval={len(eval_queries)}',
    )
    exact_doc = safe_normalize(documents.matrix.copy())
    exact_query = safe_normalize(queries.matrix.copy())
    teacher_doc = source_matrix(exact_doc, args=args, source=args.teacher_source)
    teacher_query = source_matrix(exact_query, args=args, source=args.teacher_source)
    groups = collect_training_groups(
        teacher_doc_matrix=teacher_doc,
        teacher_query_matrix=teacher_query,
        train_queries=train_queries,
        args=args,
        seed=args.seed + len(task),
        doc_texts=documents.texts,
        query_texts=queries.texts,
        lm_judge=lm_judge,
    )
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=exact_doc,
            query_matrix=exact_query,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    selector_overlaps: dict[str, dict[str, Any]] = {}
    log(f'{task}: evaluate dense_topk{args.active_dims}_sparse')
    baseline_source = f'dense_topk{args.active_dims}_sparse'
    sources.update(
        evaluate_sparse_posting_source(
            source=baseline_source,
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=exact_doc,
            query_matrix=exact_query,
            doc_postings=exact_doc,
            query_postings=exact_query,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            args=args,
            bm25=None,
            query_texts=queries.texts,
        ),
    )
    if len(selector_queries) > 0:
        selector_overlaps[baseline_source] = sparse_dense_overlap_at_100(
            doc_matrix=exact_doc,
            query_matrix=exact_query,
            doc_postings=exact_doc,
            query_postings=exact_query,
            selector_queries=selector_queries,
            args=args,
        )
    for spec in parse_transform_specs(args.baseline_transforms):
        log(f'{task}: evaluate {spec.name}_sparse')
        transformed_doc = piecewise_monotonic_power(
            exact_doc,
            block_size=args.transform_block_size,
            spec=spec,
        )
        transformed_query = piecewise_monotonic_power(
            exact_query,
            block_size=args.transform_block_size,
            spec=spec,
        )
        sources.update(
            evaluate_sparse_posting_source(
                source=f'{spec.name}_sparse',
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_matrix=exact_doc,
                query_matrix=exact_query,
                doc_postings=transformed_doc,
                query_postings=transformed_query,
                eval_queries=eval_queries,
                qrels=eval_qrels,
                args=args,
                bm25=None,
                query_texts=queries.texts,
            ),
        )
        if len(selector_queries) > 0:
            selector_overlaps[f'{spec.name}_sparse'] = sparse_dense_overlap_at_100(
                doc_matrix=exact_doc,
                query_matrix=exact_query,
                doc_postings=transformed_doc,
                query_postings=transformed_query,
                selector_queries=selector_queries,
                args=args,
            )
    training = {}
    variant_names = parse_csv(args.variants)
    for variant in variant_names:
        log(f'{task}: train {variant}')
        model, train_payload = train_encoder(
            doc_matrix=exact_doc,
            query_matrix=exact_query,
            groups=groups,
            variant=variant,
            args=args,
        )
        if args.checkpoint_root is not None:
            checkpoint_path = (
                args.checkpoint_root
                / task
                / f'{args.experiment_label}_{variant}.pt'
            )
            save_encoder_checkpoint(
                checkpoint_path,
                args=args,
                model=model,
                task=task,
                train_payload=train_payload,
                variant=variant,
            )
            train_payload['checkpoint'] = str(checkpoint_path)
        training[variant] = train_payload
        log(f'{task}: evaluate {variant}')
        batch_size = max(128, args.batch_size * 16)
        doc_postings = project_matrix(
            model,
            exact_doc,
            kind='doc',
            batch_size=batch_size,
        )
        query_postings = project_matrix(
            model,
            exact_query,
            kind='query',
            batch_size=batch_size,
        )
        model_source = f'{args.experiment_label}_{variant}_dream_lite'
        sources.update(
            evaluate_sparse_posting_source(
                source=model_source,
                doc_ids=documents.ids,
                query_ids=queries.ids,
                doc_matrix=exact_doc,
                query_matrix=exact_query,
                doc_postings=doc_postings,
                query_postings=query_postings,
                eval_queries=eval_queries,
                qrels=eval_qrels,
                args=args,
                bm25=None,
                query_texts=queries.texts,
            ),
        )
        if len(selector_queries) > 0:
            selector_overlaps[model_source] = sparse_dense_overlap_at_100(
                doc_matrix=exact_doc,
                query_matrix=exact_query,
                doc_postings=doc_postings,
                query_postings=query_postings,
                selector_queries=selector_queries,
                args=args,
            )
        if args.emit_overlap_guarded_source:
            if len(selector_queries) == 0:
                raise ValueError(
                    'overlap-guarded source requires selector-query-fraction > 0',
                )
            overlap_gate_checks = []
            for gate_k, min_delta in selector_overlap_gate_specs(args):
                overlap_key = f'overlap_at_{gate_k}'
                model_overlap = selector_overlaps[model_source][overlap_key]
                baseline_overlap = selector_overlaps[baseline_source][
                    overlap_key
                ]
                overlap_delta = float(model_overlap) - float(baseline_overlap)
                overlap_gate_checks.append(
                    {
                        'baseline_overlap': baseline_overlap,
                        'gate_k': int(gate_k),
                        'min_delta': float(min_delta),
                        'model_overlap': model_overlap,
                        'ok': bool(overlap_delta >= min_delta),
                        'overlap_delta': overlap_delta,
                        'overlap_key': overlap_key,
                    },
                )
            primary_overlap_check = overlap_gate_checks[0]
            overlap_key = primary_overlap_check['overlap_key']
            model_overlap = primary_overlap_check['model_overlap']
            baseline_overlap = primary_overlap_check['baseline_overlap']
            overlap_delta = primary_overlap_check['overlap_delta']
            overlap_ok = all(check['ok'] for check in overlap_gate_checks)
            coverage_key = (
                f'candidate_coverage_at_{args.selector_coverage_gate_k}'
            )
            utility_key = (
                f'rank_teacher_mass_at_{args.selector_utility_gate_k}'
            )
            model_coverage = selector_overlaps[model_source].get(coverage_key)
            baseline_coverage = selector_overlaps[baseline_source].get(coverage_key)
            coverage_delta = None
            coverage_ok = True
            if args.require_selector_coverage:
                if model_coverage is None or baseline_coverage is None:
                    raise KeyError(f'missing selector coverage key: {coverage_key}')
                coverage_delta = float(model_coverage) - float(baseline_coverage)
                coverage_ok = coverage_delta >= args.selector_coverage_min_delta
            model_utility = selector_overlaps[model_source].get(utility_key)
            baseline_utility = selector_overlaps[baseline_source].get(utility_key)
            utility_delta = None
            utility_ok = True
            if args.require_selector_utility:
                if model_utility is None or baseline_utility is None:
                    raise KeyError(f'missing selector utility key: {utility_key}')
                utility_delta = float(model_utility) - float(baseline_utility)
                utility_ok = utility_delta >= args.selector_utility_min_delta
            query_count_ok = len(selector_queries) >= int(args.min_selector_queries)
            gate_checks = [overlap_ok]
            if args.require_selector_coverage:
                gate_checks.append(coverage_ok)
            if args.require_selector_utility:
                gate_checks.append(utility_ok)
            if args.selector_gate_mode == 'all':
                selector_gate_ok = all(gate_checks)
            else:
                selector_gate_ok = any(gate_checks)
            accepted = selector_gate_ok and query_count_ok
            selected_source = model_source if accepted else baseline_source
            fallback_reasons = []
            if not overlap_ok:
                fallback_reasons.append('selector_overlap_regression')
            if not coverage_ok:
                fallback_reasons.append('selector_coverage_regression')
            if not utility_ok:
                fallback_reasons.append('selector_utility_regression')
            if not query_count_ok:
                fallback_reasons.append('insufficient_selector_queries')
            guarded_source = args.guarded_source_name
            if len(variant_names) > 1:
                guarded_source = f'{guarded_source}_{variant}'
            guarded_payload = copy.deepcopy(sources[selected_source])
            guarded_payload['m570_selector_gate'] = {
                'accepted_model': accepted,
                'baseline_coverage': baseline_coverage,
                'baseline_overlap': baseline_overlap,
                'baseline_source': baseline_source,
                'baseline_utility': baseline_utility,
                'coverage_delta': coverage_delta,
                'coverage_key': coverage_key if args.require_selector_coverage else None,
                'decision_signal': 'selector_dense_overlap_coverage_utility',
                'fallback_reason': None if accepted else ','.join(fallback_reasons),
                'guarded_source': guarded_source,
                'min_overlap_delta': args.overlap_gate_min_delta,
                'min_selector_queries': int(args.min_selector_queries),
                'model_coverage': model_coverage,
                'model_overlap': model_overlap,
                'model_source': model_source,
                'model_utility': model_utility,
                'overlap_delta': overlap_delta,
                'overlap_gate_checks': overlap_gate_checks,
                'overlap_key': overlap_key,
                'qrels_free_decision': True,
                'require_selector_coverage': bool(args.require_selector_coverage),
                'require_selector_utility': bool(args.require_selector_utility),
                'selected_source': selected_source,
                'selector_gate_mode': args.selector_gate_mode,
                'selector_gate_ok': selector_gate_ok,
                'selector_coverage_min_delta': args.selector_coverage_min_delta,
                'selector_utility_min_delta': args.selector_utility_min_delta,
                'selector_queries': int(len(selector_queries)),
                'utility_delta': utility_delta,
                'utility_key': utility_key if args.require_selector_utility else None,
            }
            guarded_payload['m572_selector_gate'] = guarded_payload[
                'm570_selector_gate'
            ]
            guarded_payload['m574_selector_gate'] = guarded_payload[
                'm570_selector_gate'
            ]
            sources[guarded_source] = guarded_payload
    return {
        'doc_count': len(documents.ids),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'query_count': len(queries.ids),
        'selector_overlaps': selector_overlaps,
        'selector_query_count': int(len(selector_queries)),
        'sources': sources,
        'split': (
            'train_selector_eval_canary'
            if len(selector_queries) > 0
            else 'heldout_query_canary'
        ),
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
        'training': training,
    }


def metric_mean(rows: Sequence[dict[str, Any]], name: str) -> float:
    return round(
        float(np.mean([float(row['metrics'].get(name, 0.0)) for row in rows])),
        5,
    )


def scalar_mean(rows: Sequence[dict[str, Any]], name: str) -> float:
    return round(float(np.mean([float(row.get(name, 0.0)) for row in rows])), 5)


def nested_mean(
    rows: Sequence[dict[str, Any]],
    section: str,
    name: str,
) -> float:
    return round(
        float(np.mean([float(row.get(section, {}).get(name, 0.0)) for row in rows])),
        5,
    )


def summarize_sources(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        for source, source_payload in unit['sources'].items():
            grouped.setdefault(str(source), []).append(source_payload)
    macro = {}
    exact_rows = grouped.get('exact_dense_teacher', [])
    exact_ndcg = metric_mean(exact_rows, 'ndcg_at_10') if exact_rows else 0.0
    exact_recall = metric_mean(exact_rows, 'recall_at_100') if exact_rows else 0.0
    for source, rows in sorted(grouped.items()):
        macro[source] = {
            'dense_overlap_at_100': nested_mean(
                rows,
                'teacher_overlap',
                'overlap_at_100',
            ),
            'fanout_touched_ratio': nested_mean(
                rows,
                'fanout',
                'mean_touched_ratio',
            ),
            'map_at_100': metric_mean(rows, 'map_at_100'),
            'mrr_at_20': metric_mean(rows, 'mrr_at_20'),
            'ndcg_at_10': metric_mean(rows, 'ndcg_at_10'),
            'recall_at_100': metric_mean(rows, 'recall_at_100'),
            'tasks': len(rows),
        }
        macro[source]['delta_ndcg_vs_exact'] = round(
            macro[source]['ndcg_at_10'] - exact_ndcg,
            5,
        )
        macro[source]['delta_recall_vs_exact'] = round(
            macro[source]['recall_at_100'] - exact_recall,
            5,
        )
    return macro


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    label = str(payload['config'].get('experiment_label', 'm551')).upper()
    lines = [
        f'# {label} DREAM-lite Posting Encoder',
        '',
        f'{label} is a BM25-free first-stage canary. It trains only a small',
        'identity-initialized residual output layer over frozen dense rows.',
        'The training signal is candidate-set KL against a frozen teacher or',
        'judge-utility distribution; qrels are used only for held-out',
        'evaluation.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Variants: `{', '.join(payload['config']['variants'])}`",
        f"- Teacher source: `{payload['config']['teacher_source']}`",
        f"- Teacher target mode: `{payload['config']['teacher_target_mode']}`",
        f"- Judge weight: `{payload['config']['judge_weight']}`",
        f"- Negative mode: `{payload['config']['negative_mode']}`",
        f"- Hard negative pool k: `{payload['config']['hard_negative_pool_k']}`",
        f"- Hard negative ratio: `{payload['config']['hard_negative_ratio']}`",
        f"- LM judge model: `{payload['config']['lm_judge_model']}`",
        f"- LM judge cache: `{payload['config']['lm_judge_cache_dir']}`",
        (
            f"- LM judge max target tokens: "
            f"`{payload['config']['lm_judge_max_target_tokens']}`"
        ),
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Coordinate gain clip: `{payload['config']['coordinate_gain_clip']}`",
        f"- Packing temperature: `{payload['config']['packing_temperature']}`",
        f"- Support score mode: `{payload['config']['support_score_mode']}`",
        f"- Budget: `{payload['config']['budget']}`",
        f"- Teacher pool k: `{payload['config']['teacher_pool_k']}`",
        f"- Random negatives: `{payload['config']['random_negatives']}`",
        f"- Baseline score weight: `{payload['config']['baseline_score_weight']}`",
        f"- Utility weight: `{payload['config']['utility_weight']}`",
        f"- Top1 weight: `{payload['config']['top1_weight']}`",
        f"- Top-k mass weight: `{payload['config']['topk_mass_weight']}`",
        f"- Top-k mass k: `{payload['config']['topk_mass_k']}`",
        f"- Top-k recall weight: `{payload['config']['topk_recall_weight']}`",
        f"- Top-k recall k: `{payload['config']['topk_recall_k']}`",
        f"- Top-k recall scale: `{payload['config']['topk_recall_scale']}`",
        f"- Pairwise weight: `{payload['config']['pairwise_weight']}`",
        (
            f"- Selection utility weight: "
            f"`{payload['config']['selection_utility_weight']}`"
        ),
        (
            f"- Selection top1 weight: "
            f"`{payload['config']['selection_top1_weight']}`"
        ),
        (
            f"- Selection top-k mass weight: "
            f"`{payload['config']['selection_topk_mass_weight']}`"
        ),
        (
            f"- Selection top-k recall weight: "
            f"`{payload['config']['selection_topk_recall_weight']}`"
        ),
        (
            f"- Selection pairwise weight: "
            f"`{payload['config']['selection_pairwise_weight']}`"
        ),
        (
            f"- Selection baseline score weight: "
            f"`{payload['config']['selection_baseline_score_weight']}`"
        ),
        f"- Epochs: `{payload['config']['epochs']}`",
        '',
        '## Macro',
        '',
        (
            '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | '
            'O@100 | Touch | dNDCG | dR@100 | Tasks |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['ndcg_at_10']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {row['ndcg_at_10']:.5f} | "
            f"{row['map_at_100']:.5f} | {row['recall_at_100']:.5f} | "
            f"{row['mrr_at_20']:.5f} | {row['dense_overlap_at_100']:.5f} | "
            f"{row['fanout_touched_ratio']:.5f} | "
            f"{row['delta_ndcg_vs_exact']:.5f} | "
            f"{row['delta_recall_vs_exact']:.5f} | {row['tasks']} |",
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        '| Task | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | Touch |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for source, row in sorted(unit['sources'].items()):
            metrics = row.get('metrics', {})
            lines.append(
                f"| `{unit['task']}` | `{source}` | "
                f"{float(metrics.get('ndcg_at_10', 0.0)):.5f} | "
                f"{float(metrics.get('map_at_100', 0.0)):.5f} | "
                f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
                f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
                f"{float(row.get('teacher_overlap', {}).get('overlap_at_100', 0.0)):.5f} | "
                f"{float(row.get('fanout', {}).get('mean_touched_ratio', 0.0)):.5f} |",
            )
    lines.extend(['', '## Training', ''])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        lines.append('')
        for variant, row in unit['training'].items():
            lines.append(
                f"- `{variant}` device `{row['device']}`, "
                f"groups `{row['groups']}`, docs/group `{row['docs_per_group']}`",
            )
            lines.append(f"- selected epoch: `{row['selected_epoch']}`")
            lines.append(f"- support score mode: `{row['support_score_mode']}`")
            if row.get('support_weight_summary') is not None:
                lines.append(
                    f"- support weight summary: "
                    f"`{row['support_weight_summary']}`",
                )
            if row.get('coordinate_gain_summary') is not None:
                lines.append(
                    f"- coordinate gain summary: "
                    f"`{row['coordinate_gain_summary']}`",
                )
            lines.append(f"- losses: `{row['losses']}`")
            lines.append(f"- listwise: `{row['listwise_losses']}`")
            lines.append(f"- baseline score: `{row['baseline_score_losses']}`")
            lines.append(f"- utility: `{row['utility_losses']}`")
            lines.append(f"- top1: `{row['top1_losses']}`")
            lines.append(f"- top-k mass: `{row['topk_mass_losses']}`")
            lines.append(f"- top-k recall: `{row['topk_recall_losses']}`")
            lines.append(f"- pairwise: `{row['pairwise_losses']}`")
            lines.append(f"- support: `{row['support_losses']}`")
            lines.append(
                f"- validation listwise: `{row['validation_listwise_losses']}`",
            )
            lines.append(
                f"- validation baseline score: "
                f"`{row['validation_baseline_score_losses']}`",
            )
            lines.append(
                f"- validation utility: "
                f"`{row['validation_utility_losses']}`",
            )
            lines.append(
                f"- validation top1: "
                f"`{row['validation_top1_losses']}`",
            )
            lines.append(
                f"- validation top-k mass: "
                f"`{row['validation_topk_mass_losses']}`",
            )
            lines.append(
                f"- validation top-k recall: "
                f"`{row['validation_topk_recall_losses']}`",
            )
            lines.append(
                f"- validation pairwise: "
                f"`{row['validation_pairwise_losses']}`",
            )
            lines.append(
                f"- validation support: `{row['validation_support_losses']}`",
            )
            lines.append(
                f"- validation active recall: "
                f"`{row['validation_active_recalls']}`",
            )
            lines.append(
                f"- validation teacher topk recall: "
                f"`{row['validation_teacher_topk_recalls']}`",
            )
            lines.append(
                f"- validation teacher top1 agreement: "
                f"`{row['validation_teacher_top1_agreements']}`",
            )
            if row.get('checkpoint') is not None:
                lines.append(f"- checkpoint: `{row['checkpoint']}`")
            lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    tasks = parse_csv(args.tasks)
    lm_judge = make_lm_judge(args)
    units = [
        run_task(args.shared_root / task, args=args, lm_judge=lm_judge)
        for task in tasks
    ]
    payload = {
        'config': {
            'active_dims': int(args.active_dims),
            'baseline_score_weight': float(args.baseline_score_weight),
            'baseline_transforms': args.baseline_transforms,
            'bm25_alphas_unused': args.bm25_alphas,
            'bm25_budget_unused': float(args.bm25_budget),
            'budget': float(args.budget),
            'checkpoint_root': (
                None
                if args.checkpoint_root is None
                else str(args.checkpoint_root)
            ),
            'coordinate_gain_clip': float(args.coordinate_gain_clip),
            'doc_limit': int(args.doc_limit),
            'epochs': int(args.epochs),
            'emit_overlap_guarded_source': bool(args.emit_overlap_guarded_source),
            'experiment_label': args.experiment_label,
            'guarded_source_name': args.guarded_source_name,
            'hidden_dims': int(args.hidden_dims),
            'hard_negative_pool_k': int(args.hard_negative_pool_k),
            'hard_negative_ratio': float(args.hard_negative_ratio),
            'judge_weight': float(args.judge_weight),
            'listwise_weight': float(args.listwise_weight),
            'lm_judge_batch_size': int(args.lm_judge_batch_size),
            'lm_judge_cache_dir': (
                None
                if args.lm_judge_cache_dir is None
                else str(args.lm_judge_cache_dir)
            ),
            'lm_judge_max_doc_chars': int(args.lm_judge_max_doc_chars),
            'lm_judge_max_target_tokens': int(
                args.lm_judge_max_target_tokens,
            ),
            'lm_judge_max_query_tokens': int(args.lm_judge_max_query_tokens),
            'lm_judge_model': args.lm_judge_model,
            'max_train_groups': int(args.max_train_groups),
            'max_support_loss': float(args.max_support_loss),
            'min_selector_queries': int(args.min_selector_queries),
            'max_teacher_top1_agreement_drop': float(
                args.max_teacher_top1_agreement_drop,
            ),
            'max_teacher_topk_recall_drop': float(
                args.max_teacher_topk_recall_drop,
            ),
            'min_active_recall': float(args.min_active_recall),
            'min_teacher_top1_agreement': float(
                args.min_teacher_top1_agreement,
            ),
            'min_teacher_topk_recall': float(args.min_teacher_topk_recall),
            'negative_mode': args.negative_mode,
            'overlap_gate_min_delta': float(args.overlap_gate_min_delta),
            'packing_temperature': float(args.packing_temperature),
            'pairwise_scale': float(args.pairwise_scale),
            'pairwise_weight': float(args.pairwise_weight),
            'pairwise_winners': int(args.pairwise_winners),
            'query_limit': int(args.query_limit),
            'rank_guard_k': int(args.rank_guard_k),
            'random_negatives': int(args.random_negatives),
            'residual_scale': float(args.residual_scale),
            'score_weight': float(args.score_weight),
            'selection_utility_weight': float(args.selection_utility_weight),
            'selection_top1_weight': float(args.selection_top1_weight),
            'selection_topk_mass_weight': float(
                args.selection_topk_mass_weight,
            ),
            'selection_topk_recall_weight': float(
                args.selection_topk_recall_weight,
            ),
            'selection_pairwise_weight': float(args.selection_pairwise_weight),
            'selection_baseline_score_weight': float(
                args.selection_baseline_score_weight,
            ),
            'selector_query_fraction': float(args.selector_query_fraction),
            'selector_coverage_gate_k': int(args.selector_coverage_gate_k),
            'selector_coverage_min_delta': float(
                args.selector_coverage_min_delta,
            ),
            'selector_overlap_gate_k': int(args.selector_overlap_gate_k),
            'selector_extra_overlap_gates': str(
                args.selector_extra_overlap_gates or '',
            ),
            'selector_gate_mode': args.selector_gate_mode,
            'require_selector_coverage': bool(args.require_selector_coverage),
            'require_selector_utility': bool(args.require_selector_utility),
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'selector_utility_gate_k': int(args.selector_utility_gate_k),
            'selector_utility_min_delta': float(
                args.selector_utility_min_delta,
            ),
            'selector_utility_pool_k': int(args.selector_utility_pool_k),
            'selector_utility_temperature': float(
                args.selector_utility_temperature,
            ),
            'support_weight': float(args.support_weight),
            'support_importance_clip_max': float(
                args.support_importance_clip_max,
            ),
            'support_importance_clip_min': float(
                args.support_importance_clip_min,
            ),
            'support_importance_power': float(args.support_importance_power),
            'support_score_mode': args.support_score_mode,
            'tasks': tasks,
            'target_doc_rank': int(args.target_doc_rank),
            'teacher_pool_k': int(args.teacher_pool_k),
            'teacher_source': args.teacher_source,
            'teacher_target_mode': args.teacher_target_mode,
            'teacher_temperature': float(args.teacher_temperature),
            'top1_weight': float(args.top1_weight),
            'topk_mass_k': int(args.topk_mass_k),
            'topk_mass_weight': float(args.topk_mass_weight),
            'topk_recall_k': int(args.topk_recall_k),
            'topk_recall_scale': float(args.topk_recall_scale),
            'topk_recall_weight': float(args.topk_recall_weight),
            'train_query_fraction': float(args.train_query_fraction),
            'utility_weight': float(args.utility_weight),
            'validation_fraction': float(args.validation_fraction),
            'variants': parse_csv(args.variants),
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {
            'source_macro': summarize_sources(units),
        },
        'units': units,
    }
    output_root = args.output_root
    write_json(output_root / args.json_name, payload)
    render_markdown(output_root / args.report_name, payload)
    log(f'wrote {output_root / args.json_name}')
    log(f'wrote {output_root / args.report_name}')


if __name__ == '__main__':
    main()
