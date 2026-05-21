#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from benchmark_sae_quality_matrix import quality_metrics
from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    bm25_rankings,
    dense_rankings,
    ensure_dir,
    evaluate_rankings,
    latent_density_report,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    tokenize,
    write_json,
    write_latent_records,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


STABLE_TMP_ROOT = Path('/Volumes/Betty/Tmp')
DEFAULT_DATA_ROOT = STABLE_TMP_ROOT / 'psql_bm25s_sae_beir15_shared'
DEFAULT_DATASETS = ['scifact', 'scidocs', 'nfcorpus', 'arguana', 'fiqa']


@dataclass(frozen=True)
class TextAtomExample:
    record_id: str
    text: str
    kind: int
    dimensions: list[int]
    weights: list[float]


@dataclass(frozen=True)
class RetrievalPair:
    query_id: str
    positive_id: str
    negative_id: str
    query_text: str
    positive_text: str
    negative_text: str


@dataclass(frozen=True)
class ListwiseTeacherExample:
    query_id: str
    query_text: str
    doc_ids: list[str]
    doc_texts: list[str]
    target_scores: list[float]


@dataclass(frozen=True)
class CoverageTeacherExample:
    query_id: str
    query_text: str
    doc_ids: list[str]
    doc_texts: list[str]
    positive_mask: list[bool]
    exposure_penalty_mask: list[bool]


def text_features(text: str, mode: str) -> list[str]:
    tokens = tokenize(text)
    if mode == 'token':
        return tokens
    if mode != 'token_char':
        raise ValueError(f'Unsupported feature mode: {mode}')

    features = list(tokens)
    for token in tokens:
        padded = f'^{token}$'
        for size in (3, 4, 5):
            if len(padded) < size:
                continue
            for start in range(0, len(padded) - size + 1):
                features.append(f'c:{padded[start:start + size]}')
    return features


class TextAtomDataset(Dataset[TextAtomExample]):
    def __init__(
        self,
        examples: Sequence[TextAtomExample],
        *,
        vocab: dict[str, int],
        max_tokens: int,
        feature_mode: str,
    ):
        self.examples = list(examples)
        self.vocab = vocab
        self.max_tokens = max_tokens
        self.feature_mode = feature_mode

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> TextAtomExample:
        return self.examples[index]

    def token_ids(self, text: str) -> list[int]:
        ids = [
            self.vocab.get(token, 1)
            for token in text_features(text, self.feature_mode)
        ][: self.max_tokens]
        return ids or [1]


class TextAtomCollator:
    def __init__(self, dataset: TextAtomDataset):
        self.dataset = dataset

    def __call__(self, rows: Sequence[TextAtomExample]) -> dict[str, Any]:
        encoded_rows: list[list[int]] = []
        kinds: list[int] = []
        dims: list[list[int]] = []
        weights: list[list[float]] = []
        record_ids: list[str] = []

        for row in rows:
            encoded = self.dataset.token_ids(row.text)
            encoded_rows.append(encoded)
            kinds.append(row.kind)
            dims.append(row.dimensions)
            weights.append(row.weights)
            record_ids.append(row.record_id)

        max_len = max(len(row) for row in encoded_rows)
        token_ids = [
            row + [0] * (max_len - len(row))
            for row in encoded_rows
        ]
        max_dims = max(1, max(len(row) for row in dims))
        target_dims = [
            row + [0] * (max_dims - len(row))
            for row in dims
        ]
        target_weights = [
            row + [0.0] * (max_dims - len(row))
            for row in weights
        ]
        target_mask = [
            [True] * len(row) + [False] * (max_dims - len(row))
            for row in dims
        ]
        return {
            'token_ids': torch.tensor(token_ids, dtype=torch.long),
            'kinds': torch.tensor(kinds, dtype=torch.long),
            'dims': dims,
            'weights': weights,
            'target_dims': torch.tensor(target_dims, dtype=torch.long),
            'target_weights': torch.tensor(
                target_weights,
                dtype=torch.float32,
            ),
            'target_mask': torch.tensor(target_mask, dtype=torch.bool),
            'record_ids': record_ids,
        }


class RetrievalPairDataset(Dataset[RetrievalPair]):
    def __init__(
        self,
        pairs: Sequence[RetrievalPair],
        *,
        vocab: dict[str, int],
        max_tokens: int,
        feature_mode: str,
    ):
        self.pairs = list(pairs)
        self.encoder = TextAtomDataset(
            [],
            vocab=vocab,
            max_tokens=max_tokens,
            feature_mode=feature_mode,
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> RetrievalPair:
        return self.pairs[index]

    def token_ids(self, text: str) -> list[int]:
        return self.encoder.token_ids(text)


def padded_tokens(rows: Sequence[list[int]]) -> torch.Tensor:
    max_len = max(len(row) for row in rows)
    return torch.tensor(
        [
            row + [0] * (max_len - len(row))
            for row in rows
        ],
        dtype=torch.long,
    )


class RetrievalPairCollator:
    def __init__(self, dataset: RetrievalPairDataset):
        self.dataset = dataset

    def __call__(self, rows: Sequence[RetrievalPair]) -> dict[str, Any]:
        return {
            'query_ids': [row.query_id for row in rows],
            'positive_ids': [row.positive_id for row in rows],
            'negative_ids': [row.negative_id for row in rows],
            'query_tokens': padded_tokens(
                [self.dataset.token_ids(row.query_text) for row in rows]
            ),
            'positive_tokens': padded_tokens(
                [self.dataset.token_ids(row.positive_text) for row in rows]
            ),
            'negative_tokens': padded_tokens(
                [self.dataset.token_ids(row.negative_text) for row in rows]
            ),
        }


class ListwiseTeacherDataset(Dataset[ListwiseTeacherExample]):
    def __init__(
        self,
        examples: Sequence[ListwiseTeacherExample],
        *,
        vocab: dict[str, int],
        max_tokens: int,
        feature_mode: str,
    ):
        self.examples = list(examples)
        self.encoder = TextAtomDataset(
            [],
            vocab=vocab,
            max_tokens=max_tokens,
            feature_mode=feature_mode,
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> ListwiseTeacherExample:
        return self.examples[index]

    def token_ids(self, text: str) -> list[int]:
        return self.encoder.token_ids(text)


class ListwiseTeacherCollator:
    def __init__(self, dataset: ListwiseTeacherDataset):
        self.dataset = dataset

    def __call__(
        self,
        rows: Sequence[ListwiseTeacherExample],
    ) -> dict[str, Any]:
        query_tokens = padded_tokens(
            [self.dataset.token_ids(row.query_text) for row in rows]
        )
        doc_token_rows: list[list[int]] = []
        candidate_mask_rows: list[list[bool]] = []
        target_rows: list[list[float]] = []
        doc_id_rows: list[list[str]] = []
        max_candidates = max(len(row.doc_texts) for row in rows)

        for row in rows:
            doc_id_rows.append(row.doc_ids)
            for text in row.doc_texts:
                doc_token_rows.append(self.dataset.token_ids(text))
            pad_count = max_candidates - len(row.doc_texts)
            for _index in range(pad_count):
                doc_token_rows.append([0])
            candidate_mask_rows.append(
                [True] * len(row.doc_texts) + [False] * pad_count
            )
            target_rows.append(
                row.target_scores + [float('-inf')] * pad_count
            )

        return {
            'query_ids': [row.query_id for row in rows],
            'doc_ids': doc_id_rows,
            'query_tokens': query_tokens,
            'doc_tokens': padded_tokens(doc_token_rows),
            'candidate_mask': torch.tensor(
                candidate_mask_rows,
                dtype=torch.bool,
            ),
            'target_scores': torch.tensor(target_rows, dtype=torch.float32),
            'candidate_count': max_candidates,
        }


class CoverageTeacherDataset(Dataset[CoverageTeacherExample]):
    def __init__(
        self,
        examples: Sequence[CoverageTeacherExample],
        *,
        vocab: dict[str, int],
        max_tokens: int,
        feature_mode: str,
    ):
        self.examples = list(examples)
        self.encoder = TextAtomDataset(
            [],
            vocab=vocab,
            max_tokens=max_tokens,
            feature_mode=feature_mode,
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> CoverageTeacherExample:
        return self.examples[index]

    def token_ids(self, text: str) -> list[int]:
        return self.encoder.token_ids(text)


class CoverageTeacherCollator:
    def __init__(self, dataset: CoverageTeacherDataset):
        self.dataset = dataset

    def __call__(
        self,
        rows: Sequence[CoverageTeacherExample],
    ) -> dict[str, Any]:
        query_tokens = padded_tokens(
            [self.dataset.token_ids(row.query_text) for row in rows]
        )
        doc_token_rows: list[list[int]] = []
        candidate_mask_rows: list[list[bool]] = []
        positive_mask_rows: list[list[bool]] = []
        exposure_penalty_rows: list[list[bool]] = []
        max_candidates = max(len(row.doc_texts) for row in rows)

        for row in rows:
            for text in row.doc_texts:
                doc_token_rows.append(self.dataset.token_ids(text))
            pad_count = max_candidates - len(row.doc_texts)
            for _index in range(pad_count):
                doc_token_rows.append([0])
            candidate_mask_rows.append(
                [True] * len(row.doc_texts) + [False] * pad_count
            )
            positive_mask_rows.append(row.positive_mask + [False] * pad_count)
            exposure_penalty_rows.append(
                row.exposure_penalty_mask + [False] * pad_count
            )

        return {
            'query_ids': [row.query_id for row in rows],
            'query_tokens': query_tokens,
            'doc_tokens': padded_tokens(doc_token_rows),
            'candidate_mask': torch.tensor(
                candidate_mask_rows,
                dtype=torch.bool,
            ),
            'positive_mask': torch.tensor(
                positive_mask_rows,
                dtype=torch.bool,
            ),
            'exposure_penalty_mask': torch.tensor(
                exposure_penalty_rows,
                dtype=torch.bool,
            ),
            'candidate_count': max_candidates,
        }


class TextAtomEncoder(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_dim: int,
        latent_dims: int,
        value_scale: float,
        encoder_mode: str,
        transformer_layers: int,
        transformer_heads: int,
        dropout: float,
        max_tokens: int,
    ):
        super().__init__()
        self.latent_dims = latent_dims
        self.value_scale = value_scale
        self.encoder_mode = encoder_mode
        self.token_max_pool = encoder_mode in (
            'token_max',
            'transformer_token_max',
        )
        self.token_lse_pool = encoder_mode in (
            'token_lse',
            'transformer_token_lse',
        )
        self.token_level_pool = self.token_max_pool or self.token_lse_pool
        self.use_transformer = encoder_mode in (
            'transformer',
            'transformer_token_max',
            'transformer_token_lse',
        )
        self.embeddings = nn.Embedding(
            vocab_size,
            hidden_dim,
            padding_idx=0,
        )
        self.position_embeddings = nn.Embedding(max_tokens, hidden_dim)
        self.transformer = None
        if self.use_transformer:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=transformer_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                layer,
                num_layers=transformer_layers,
            )
        elif encoder_mode not in ('mean', 'token_max', 'token_lse'):
            raise ValueError(f'Unsupported encoder mode: {encoder_mode}')
        self.trunk = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.doc_support = nn.Linear(hidden_dim, latent_dims)
        self.doc_value = nn.Linear(hidden_dim, latent_dims)
        self.query_support = nn.Linear(hidden_dim, latent_dims)
        self.query_value = nn.Linear(hidden_dim, latent_dims)

    def embed_tokens(
        self,
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        token_mask = token_ids.ne(0)
        embedded = self.embeddings(token_ids)
        if self.transformer is not None:
            positions = torch.arange(
                token_ids.shape[1],
                device=token_ids.device,
            ).unsqueeze(0)
            embedded = embedded + self.position_embeddings(positions)
            embedded = self.transformer(
                embedded,
                src_key_padding_mask=~token_mask,
            )
        return embedded, token_mask

    def token_logits(
        self,
        embedded: torch.Tensor,
        kinds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        token_hidden = self.trunk(embedded)
        doc_support = self.doc_support(token_hidden)
        query_support = self.query_support(token_hidden)
        doc_value = self.doc_value(token_hidden)
        query_value = self.query_value(token_hidden)
        is_query = kinds.bool().view(-1, 1, 1)
        support_logits = torch.where(is_query, query_support, doc_support)
        value_raw = torch.where(is_query, query_value, doc_value)
        return support_logits, value_raw

    def aggregate_token_outputs(
        self,
        support_logits: torch.Tensor,
        value_raw: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = token_mask.unsqueeze(-1)
        values = torch.sigmoid(value_raw) * self.value_scale
        if self.token_max_pool:
            support_logits = support_logits.masked_fill(~mask, -1.0e4)
            values = values.masked_fill(~mask, 0.0)
            return support_logits.max(dim=1).values, values.max(dim=1).values

        # Smooth token-level concept aggregation. Plain max pooling produced
        # an extreme-value effect over long rows and suppressed useful atom
        # activations under BCE distillation. Length-normalized logsumexp keeps
        # the SAE-SPLADE token-level idea while spreading gradients over
        # multiple explanatory tokens.
        masked_logits = support_logits.masked_fill(~mask, -1.0e4)
        token_count = token_mask.sum(dim=1).clamp_min(1).float()
        support_row = torch.logsumexp(masked_logits, dim=1)
        support_row = support_row - torch.log(token_count).unsqueeze(1)
        token_weights = torch.softmax(masked_logits, dim=1)
        value_row = torch.sum(values * token_weights, dim=1)
        return support_row, value_row

    def forward(
        self,
        token_ids: torch.Tensor,
        kinds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded, token_mask = self.embed_tokens(token_ids)
        mask = token_mask.unsqueeze(-1)
        if self.token_level_pool:
            # M22 SAE-SPLADE-inspired path: predict atom activations at token
            # granularity, then aggregate to one sparse row. This keeps the
            # existing teacher target while testing whether token-level concept
            # evidence is stronger than a single pooled text vector.
            support_logits, value_raw = self.token_logits(embedded, kinds)
            return self.aggregate_token_outputs(
                support_logits,
                value_raw,
                token_mask,
            )

        counts = mask.sum(dim=1).clamp_min(1)
        pooled = (embedded * mask).sum(dim=1) / counts
        hidden = self.trunk(pooled)
        doc_support = self.doc_support(hidden)
        query_support = self.query_support(hidden)
        doc_value = self.doc_value(hidden)
        query_value = self.query_value(hidden)
        is_query = kinds.bool().unsqueeze(1)
        support_logits = torch.where(is_query, query_support, doc_support)
        value_raw = torch.where(is_query, query_value, doc_value)
        values = torch.sigmoid(value_raw) * self.value_scale
        return support_logits, values

    def soft_atoms(
        self,
        token_ids: torch.Tensor,
        kinds: torch.Tensor,
    ) -> torch.Tensor:
        support_logits, values = self(token_ids, kinds)
        return torch.sigmoid(support_logits) * values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a text-to-sparse-atoms student encoder.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument(
        '--train-datasets',
        nargs='+',
        default=None,
        help='Datasets used for training. Defaults to --datasets.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('results') / 'sae' / 'text-atoms' / 't2-baseline',
    )
    parser.add_argument('--teacher-run', default='sae_8192_64')
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--student-active-dims', type=int, default=64)
    parser.add_argument(
        '--student-doc-active-dims',
        type=int,
        default=None,
        help=(
            'Optional doc-side active atom budget. Defaults to '
            '--student-active-dims.'
        ),
    )
    parser.add_argument(
        '--student-query-active-dims',
        type=int,
        default=None,
        help=(
            'Optional query-side active atom budget. Defaults to '
            '--student-active-dims.'
        ),
    )
    parser.add_argument('--max-vocab', type=int, default=50000)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument(
        '--feature-mode',
        choices=('token', 'token_char'),
        default='token',
    )
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument(
        '--encoder-mode',
        choices=(
            'mean',
            'transformer',
            'token_max',
            'transformer_token_max',
            'token_lse',
            'transformer_token_lse',
        ),
        default='mean',
    )
    parser.add_argument('--transformer-layers', type=int, default=1)
    parser.add_argument('--transformer-heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=96)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--support-loss-weight', type=float, default=1.0)
    parser.add_argument(
        '--support-loss-mode',
        choices=('dense', 'sampled'),
        default='dense',
    )
    parser.add_argument('--negative-dims', type=int, default=512)
    parser.add_argument('--support-ranking-loss-weight', type=float, default=0.0)
    parser.add_argument('--support-ranking-negative-dims', type=int, default=64)
    parser.add_argument('--support-ranking-margin', type=float, default=0.25)
    parser.add_argument('--value-loss-weight', type=float, default=8.0)
    parser.add_argument('--pos-weight', type=float, default=32.0)
    parser.add_argument('--retrieval-loss-weight', type=float, default=0.0)
    parser.add_argument('--retrieval-margin', type=float, default=0.25)
    parser.add_argument('--retrieval-batch-size', type=int, default=64)
    parser.add_argument('--max-retrieval-pairs', type=int, default=0)
    parser.add_argument('--hard-negative-k', type=int, default=100)
    parser.add_argument('--dense-teacher-pairs-per-query', type=int, default=0)
    parser.add_argument('--dense-teacher-positive-k', type=int, default=10)
    parser.add_argument('--dense-teacher-negative-k', type=int, default=100)
    parser.add_argument('--listwise-teacher-loss-weight', type=float, default=0.0)
    parser.add_argument('--listwise-teacher-positive-k', type=int, default=10)
    parser.add_argument('--listwise-teacher-negative-k', type=int, default=20)
    parser.add_argument('--listwise-teacher-sae-negative-k', type=int, default=0)
    parser.add_argument('--listwise-teacher-batch-size', type=int, default=16)
    parser.add_argument('--listwise-teacher-temperature', type=float, default=0.1)
    parser.add_argument('--listwise-teacher-negative-margin', type=float, default=1.0)
    parser.add_argument(
        '--listwise-candidate-budget-loss-weight',
        type=float,
        default=0.0,
    )
    parser.add_argument('--listwise-candidate-budget-top-dims', type=int, default=8)
    parser.add_argument('--coverage-teacher-loss-weight', type=float, default=0.0)
    parser.add_argument('--coverage-teacher-positive-k', type=int, default=10)
    parser.add_argument('--coverage-teacher-bm25-negative-k', type=int, default=20)
    parser.add_argument('--coverage-teacher-dense-negative-k', type=int, default=20)
    parser.add_argument('--coverage-teacher-sae-negative-k', type=int, default=0)
    parser.add_argument('--coverage-teacher-batch-size', type=int, default=16)
    parser.add_argument('--coverage-teacher-margin', type=float, default=0.25)
    parser.add_argument('--soft-topk-recall-loss-weight', type=float, default=0.0)
    parser.add_argument('--soft-topk-recall-docs', type=int, default=10)
    parser.add_argument('--soft-topk-recall-temperature', type=float, default=0.25)
    parser.add_argument('--candidate-budget-loss-weight', type=float, default=0.0)
    parser.add_argument('--candidate-budget-top-dims', type=int, default=32)
    parser.add_argument('--candidate-budget-margin', type=float, default=0.25)
    parser.add_argument('--asymmetric-active-loss-weight', type=float, default=0.0)
    parser.add_argument('--asymmetric-query-active-dims', type=int, default=96)
    parser.add_argument('--asymmetric-doc-active-dims', type=int, default=128)
    parser.add_argument('--asymmetric-active-margin', type=float, default=0.25)
    parser.add_argument('--query-active-df-loss-weight', type=float, default=0.0)
    parser.add_argument('--query-active-df-top-dims', type=int, default=8)
    parser.add_argument('--candidate-exposure-loss-weight', type=float, default=0.0)
    parser.add_argument('--candidate-exposure-safe-dense-k', type=int, default=10)
    parser.add_argument('--candidate-exposure-query-dims', type=int, default=8)
    parser.add_argument('--candidate-exposure-doc-dims', type=int, default=96)
    parser.add_argument('--fanout-loss-weight', type=float, default=0.0)
    parser.add_argument(
        '--focus-taxonomy-json',
        type=Path,
        help=(
            'Optional miss taxonomy JSON. Matching query IDs are repeated in '
            'retrieval/listwise/coverage auxiliary examples.'
        ),
    )
    parser.add_argument(
        '--focus-categories',
        nargs='+',
        default=['student_encoder_loss'],
        help='Miss taxonomy categories to upweight when focus JSON is set.',
    )
    parser.add_argument(
        '--focus-example-repeat',
        type=int,
        default=1,
        help=(
            'Total copies for focused auxiliary examples. 1 keeps baseline '
            'weighting; 3 means one original plus two extra copies.'
        ),
    )
    parser.add_argument('--value-scale', type=float, default=1.0)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument(
        '--student-sae-weight',
        type=float,
        default=None,
        help=(
            'Optional student atom weight. Teacher SAE keeps --sae-weight; '
            'student atoms often need separate calibration.'
        ),
    )
    parser.add_argument(
        '--student-sae-weight-grid',
        nargs='+',
        type=float,
        default=None,
        help=(
            'Optional qrels-aware evaluation grid for the trained student. '
            'This reruns final ranking with different student atom weights '
            'without retraining the text encoder.'
        ),
    )
    parser.add_argument(
        '--extra-distill-embeddings-jsonl',
        nargs='+',
        type=Path,
        default=[],
        help=(
            'Optional unlabeled document text rows for teacher-atom '
            'distillation. Each path must align with the corresponding '
            '--extra-distill-latents-jsonl path.'
        ),
    )
    parser.add_argument(
        '--extra-distill-latents-jsonl',
        nargs='+',
        type=Path,
        default=[],
        help=(
            'Teacher atom labels for --extra-distill-embeddings-jsonl. '
            'These examples train doc-side atom prediction only and are not '
            'used for qrels-backed quality claims.'
        ),
    )
    parser.add_argument(
        '--skip-eval',
        action='store_true',
        help='Train and write the checkpoint without relevance evaluation.',
    )
    parser.add_argument(
        '--init-checkpoint',
        type=Path,
        default=None,
        help=(
            'Optional text_atom_student.pt used to initialize model weights '
            'and reuse its vocabulary. This is intended for controlled '
            'continuation experiments; optimizer state is not resumed.'
        ),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--seed', type=int, default=37)
    add_aim_args(parser)
    return parser.parse_args()


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


def records_by_id(records: Sequence[LatentRecord]) -> dict[str, LatentRecord]:
    return {record.record_id: record for record in records}


def load_init_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location='cpu', weights_only=False)


def validate_init_checkpoint_config(
    *,
    checkpoint: dict[str, Any],
    args: argparse.Namespace,
    vocab: dict[str, int],
) -> None:
    config = checkpoint['config']
    expected = {
        'latent_dims': args.latent_dims,
        'hidden_dim': args.hidden_dim,
        'encoder_mode': args.encoder_mode,
        'transformer_layers': args.transformer_layers,
        'transformer_heads': args.transformer_heads,
        'max_tokens': args.max_tokens,
        'feature_mode': args.feature_mode,
        'vocab_size': len(vocab),
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f'--init-checkpoint config mismatch for {key}: '
                f'checkpoint={config.get(key)!r} current={value!r}'
            )
    value_scale = float(config.get('value_scale', 1.0))
    if value_scale != float(args.value_scale):
        raise ValueError(
            '--init-checkpoint config mismatch for value_scale: '
            f'checkpoint={value_scale!r} current={float(args.value_scale)!r}'
        )


def make_examples(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    doc_latents: Sequence[LatentRecord],
    query_latents: Sequence[LatentRecord],
) -> list[TextAtomExample]:
    doc_by_id = records_by_id(doc_latents)
    query_by_id = records_by_id(query_latents)
    examples: list[TextAtomExample] = []
    for record in documents:
        latent = doc_by_id.get(record.record_id)
        if latent is None:
            continue
        examples.append(
            TextAtomExample(
                record_id=record.record_id,
                text=record.text,
                kind=0,
                dimensions=latent.dimensions,
                weights=latent.weights,
            )
        )
    for record in queries:
        latent = query_by_id.get(record.record_id)
        if latent is None:
            continue
        examples.append(
            TextAtomExample(
                record_id=record.record_id,
                text=record.text,
                kind=1,
                dimensions=latent.dimensions,
                weights=latent.weights,
            )
        )
    return examples


def build_vocab(
    examples: Sequence[TextAtomExample],
    *,
    max_vocab: int,
    feature_mode: str,
) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for example in examples:
        counter.update(text_features(example.text, feature_mode))
    vocab = {'<pad>': 0, '<unk>': 1}
    for token, _count in counter.most_common(max(0, max_vocab - 2)):
        vocab[token] = len(vocab)
    return vocab


def load_focus_query_ids(
    *,
    path: Path | None,
    categories: Sequence[str],
) -> dict[str, set[str]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding='utf-8'))
    wanted = set(categories)
    focus: dict[str, set[str]] = {}

    for dataset, result in payload.get('datasets', {}).items():
        for row in result.get('query_rows', []):
            if row.get('category') in wanted:
                focus.setdefault(dataset, set()).add(str(row['query_id']))

    # Older taxonomy files only stored sampled examples. Keep this fallback so
    # targeted training still degrades safely, but full runs should use the
    # complete `query_rows` form generated by the current taxonomy script.
    if not focus:
        for category, rows in payload.get('examples', {}).items():
            if category not in wanted:
                continue
            for row in rows:
                focus.setdefault(str(row['dataset']), set()).add(
                    str(row['query_id'])
                )
    return focus


def repeat_focused_examples(
    rows: Sequence[Any],
    *,
    focus_query_ids: set[str],
    repeat: int,
) -> list[Any]:
    output = list(rows)
    extra_copies = max(0, repeat - 1)
    if not focus_query_ids or extra_copies <= 0:
        return output
    focused = [
        row
        for row in rows
        if getattr(row, 'query_id', None) in focus_query_ids
    ]
    for _index in range(extra_copies):
        output.extend(focused)
    return output


def make_targets(
    *,
    dims: Sequence[Sequence[int]],
    weights: Sequence[Sequence[float]],
    latent_dims: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = len(dims)
    support = torch.zeros(
        (batch_size, latent_dims),
        dtype=torch.float32,
        device=device,
    )
    values = torch.zeros_like(support)
    active_mask = torch.zeros_like(support, dtype=torch.bool)
    for row_index, (row_dims, row_weights) in enumerate(zip(dims, weights)):
        if not row_dims:
            continue
        index = torch.tensor(row_dims, dtype=torch.long, device=device)
        value = torch.tensor(row_weights, dtype=torch.float32, device=device)
        support[row_index, index] = 1.0
        values[row_index, index] = value
        active_mask[row_index, index] = True
    return support, values, active_mask


def make_df_penalty(
    *,
    examples: Sequence[TextAtomExample],
    latent_dims: int,
    device: torch.device,
) -> torch.Tensor:
    counts = torch.zeros(latent_dims, dtype=torch.float32, device=device)
    doc_count = 0
    for example in examples:
        if example.kind != 0:
            continue
        doc_count += 1
        for dim in set(example.dimensions):
            counts[int(dim)] += 1.0
    if doc_count <= 0:
        return counts
    return counts / float(doc_count)


def keep_topk_atoms(
    atoms: torch.Tensor,
    *,
    k: int,
) -> torch.Tensor:
    if k >= int(atoms.shape[1]):
        return atoms
    k = max(1, k)
    values, indices = torch.topk(atoms, k=k, dim=1)
    output = torch.zeros_like(atoms)
    output.scatter_(1, indices, values)
    return output


def query_active_df_loss(
    *,
    support_logits: torch.Tensor,
    kinds: torch.Tensor,
    df_penalty: torch.Tensor,
    top_dims: int,
) -> torch.Tensor:
    query_rows = kinds.bool()
    if not torch.any(query_rows):
        return torch.zeros((), dtype=torch.float32, device=support_logits.device)
    query_probs = torch.sigmoid(support_logits[query_rows])
    k = min(max(1, top_dims), int(query_probs.shape[1]))
    active_values, active_indices = torch.topk(query_probs, k=k, dim=1)
    active_df = torch.gather(
        df_penalty.unsqueeze(0).expand(query_probs.shape[0], -1),
        dim=1,
        index=active_indices,
    )
    return torch.mean(active_values * active_df)


def candidate_exposure_loss(
    *,
    query_logits: torch.Tensor,
    doc_logits: torch.Tensor,
    exposure_penalty_mask: torch.Tensor,
    batch_size: int,
    candidate_count: int,
    query_dims: int,
    doc_dims: int,
) -> torch.Tensor:
    query_probs = torch.sigmoid(query_logits)
    qk = min(max(1, query_dims), int(query_probs.shape[1]))
    query_values, query_indices = torch.topk(query_probs, k=qk, dim=1)
    active_query = torch.zeros_like(query_probs)
    active_query.scatter_(1, query_indices, query_values)

    doc_probs = torch.sigmoid(doc_logits)
    dk = min(max(1, doc_dims), int(doc_probs.shape[1]))
    doc_values, doc_indices = torch.topk(doc_probs, k=dk, dim=1)
    active_doc = torch.zeros_like(doc_probs)
    active_doc.scatter_(1, doc_indices, doc_values)
    active_doc = active_doc.reshape(
        batch_size,
        candidate_count,
        int(doc_probs.shape[1]),
    )

    exposure = torch.sum(active_query.unsqueeze(1) * active_doc, dim=2)
    penalty_exposure = exposure.masked_fill(~exposure_penalty_mask, 0.0)
    return penalty_exposure.sum() / exposure_penalty_mask.sum().clamp_min(1)


def positive_negative_softplus_loss(
    *,
    scores: torch.Tensor,
    positive_mask: torch.Tensor,
    negative_mask: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    positive_scores = scores.masked_fill(~positive_mask, -1.0e9)
    negative_scores = scores.masked_fill(~negative_mask, -1.0e9)
    negative_bound = torch.logsumexp(negative_scores, dim=1)
    per_positive = torch.nn.functional.softplus(
        margin + negative_bound.unsqueeze(1) - positive_scores
    )
    return (
        per_positive.masked_fill(~positive_mask, 0.0).sum(dim=1)
        / positive_mask.sum(dim=1).clamp_min(1)
    ).mean()


@torch.no_grad()
def soft_topk_threshold(
    scores: torch.Tensor,
    *,
    k: int,
    temperature: float,
    iterations: int = 24,
) -> torch.Tensor:
    low = scores.min(dim=1, keepdim=True).values - 10.0 * temperature - 1.0
    high = scores.max(dim=1, keepdim=True).values + 10.0 * temperature + 1.0
    for _index in range(iterations):
        midpoint = 0.5 * (low + high)
        mass = torch.sigmoid((scores - midpoint) / temperature).sum(
            dim=1,
            keepdim=True,
        )
        too_many = mass > float(k)
        low = torch.where(too_many, midpoint, low)
        high = torch.where(too_many, high, midpoint)
    return 0.5 * (low + high)


def soft_topk_multi_positive_loss(
    *,
    scores: torch.Tensor,
    candidate_mask: torch.Tensor,
    positive_mask: torch.Tensor,
    k: int,
    temperature: float,
) -> torch.Tensor:
    valid_counts = candidate_mask.sum(dim=1)
    if int(valid_counts.min().detach().cpu()) <= 0:
        return torch.zeros((), dtype=torch.float32, device=scores.device)
    effective_k = min(max(1, k), int(valid_counts.min().detach().cpu()))
    masked_scores = scores.masked_fill(~candidate_mask, -1.0e4)
    threshold = soft_topk_threshold(
        masked_scores.detach(),
        k=effective_k,
        temperature=max(temperature, 1.0e-6),
    )
    topk_mask = torch.sigmoid(
        (masked_scores - threshold) / max(temperature, 1.0e-6)
    )
    positive_mass = torch.sum(topk_mask * positive_mask.float(), dim=1)
    positive_count = positive_mask.sum(dim=1).float().clamp_min(1.0)
    target_mass = torch.minimum(
        positive_count,
        torch.full_like(positive_count, float(effective_k)),
    )
    recall_proxy = (positive_mass / target_mass).clamp(min=1.0e-6, max=1.0)
    return -torch.log(recall_proxy).mean()


def sampled_support_loss(
    *,
    logits: torch.Tensor,
    target_dims: torch.Tensor,
    target_mask: torch.Tensor,
    latent_dims: int,
    negative_dims: int,
    pos_weight: float,
    device: torch.device,
) -> torch.Tensor:
    if not torch.any(target_mask):
        return torch.zeros((), dtype=torch.float32, device=device)

    positive_logits = torch.gather(logits, dim=1, index=target_dims)
    positive_loss = torch.nn.functional.softplus(-positive_logits)
    positive_loss = positive_loss.masked_fill(~target_mask, 0.0)
    positive_loss = (
        positive_loss.sum()
        / target_mask.sum().clamp_min(1)
        * pos_weight
    )

    if negative_dims <= 0:
        return positive_loss

    negative_index = torch.randint(
        latent_dims,
        (int(logits.shape[0]), negative_dims),
        device=device,
    )
    negative_logits = torch.gather(logits, dim=1, index=negative_index)
    negative_collision = (
        negative_index.unsqueeze(2) == target_dims.unsqueeze(1)
    )
    negative_collision = torch.any(
        negative_collision & target_mask.unsqueeze(1),
        dim=2,
    )
    negative_mask = ~negative_collision
    negative_loss = torch.nn.functional.softplus(negative_logits)
    negative_loss = negative_loss.masked_fill(~negative_mask, 0.0)
    negative_loss = negative_loss.sum() / negative_mask.sum().clamp_min(1)
    return 0.5 * (positive_loss + negative_loss)


def support_ranking_loss(
    *,
    logits: torch.Tensor,
    target_dims: torch.Tensor,
    target_mask: torch.Tensor,
    negative_dims: int,
    margin: float,
    device: torch.device,
) -> torch.Tensor:
    latent_dims = int(logits.shape[1])
    if not torch.any(target_mask):
        return torch.zeros((), dtype=torch.float32, device=device)

    positive_mask = torch.zeros_like(logits, dtype=torch.bool)
    positive_mask.scatter_(1, target_dims, True)
    dim_zero_is_positive = torch.any(
        (target_dims == 0) & target_mask,
        dim=1,
    )
    positive_mask[:, 0] = dim_zero_is_positive

    negative_k = min(max(1, negative_dims), latent_dims - 1)
    candidate_logits = logits.masked_fill(positive_mask, -1.0e4)
    negative_logits = torch.topk(candidate_logits, k=negative_k, dim=1).values
    negative_bound = torch.logsumexp(negative_logits, dim=1)
    negative_bound = negative_bound - math.log(float(negative_k))
    row_ids = torch.arange(
        int(logits.shape[0]),
        device=device,
    ).unsqueeze(1)
    row_ids = row_ids.expand_as(target_dims)
    positive_row_ids = row_ids[target_mask]
    positive_logits = torch.gather(logits, dim=1, index=target_dims)
    positive_logits = positive_logits[target_mask]

    # The sampled BCE learns "active vs random inactive". M52B needs a
    # stricter support objective: teacher atoms must outrank the atoms the
    # current student is actually tempted to export. This vectorized form keeps
    # the loss usable on MPS for large Stage-A shards.
    return torch.nn.functional.softplus(
        margin + negative_bound[positive_row_ids] - positive_logits
    ).mean()


def sampled_value_loss(
    *,
    values: torch.Tensor,
    target_dims: torch.Tensor,
    target_weights: torch.Tensor,
    target_mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if not torch.any(target_mask):
        return torch.zeros((), dtype=torch.float32, device=device)

    predicted = torch.gather(values, dim=1, index=target_dims)
    loss = (predicted - target_weights) ** 2
    loss = loss.masked_fill(~target_mask, 0.0)
    return loss.sum() / target_mask.sum().clamp_min(1)


def build_retrieval_pairs(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
    limit: int,
    seed: int,
    hard_negative_k: int = 100,
) -> list[RetrievalPair]:
    rng = random.Random(seed)
    doc_by_id = {record.record_id: record for record in documents}
    query_by_id = {record.record_id: record for record in queries}
    doc_ids = [record.record_id for record in documents]
    bm25 = bm25_rankings(documents, queries, top_k=hard_negative_k)
    pairs: list[RetrievalPair] = []

    for query_id, qrel in quality_qrels.items():
        query = query_by_id.get(query_id)
        if query is None:
            continue
        relevant = {
            doc_id
            for doc_id, score in qrel.items()
            if score > 0.0 and doc_id in doc_by_id
        }
        if not relevant:
            continue
        hard_negatives = [
            doc_id
            for doc_id, _score in bm25.get(query_id, [])
            if doc_id not in relevant and doc_id in doc_by_id
        ]
        if not hard_negatives:
            hard_negatives = [
                doc_id
                for doc_id in doc_ids
                if doc_id not in relevant
            ]
        if not hard_negatives:
            continue
        for positive_id in sorted(relevant):
            negative_id = hard_negatives[len(pairs) % len(hard_negatives)]
            pairs.append(
                RetrievalPair(
                    query_id=query_id,
                    positive_id=positive_id,
                    negative_id=negative_id,
                    query_text=query.text,
                    positive_text=doc_by_id[positive_id].text,
                    negative_text=doc_by_id[negative_id].text,
                )
            )

    rng.shuffle(pairs)
    if limit > 0:
        pairs = pairs[:limit]
    return pairs


def build_dense_teacher_pairs(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
    pairs_per_query: int,
    positive_k: int,
    negative_k: int,
    seed: int,
) -> list[RetrievalPair]:
    if pairs_per_query <= 0:
        return []

    rng = random.Random(seed)
    doc_by_id = {record.record_id: record for record in documents}
    query_by_id = {record.record_id: record for record in queries}
    doc_ids = [record.record_id for record in documents]
    dense = dense_rankings(
        documents,
        queries,
        top_k=max(positive_k, 1),
    )
    bm25 = bm25_rankings(
        documents,
        queries,
        top_k=max(negative_k, 1),
    )
    pairs: list[RetrievalPair] = []

    for query in queries:
        query_id = query.record_id
        relevant = {
            doc_id
            for doc_id, score in quality_qrels.get(query_id, {}).items()
            if score > 0.0 and doc_id in doc_by_id
        }
        positives = [
            doc_id
            for doc_id, _score in dense.get(query_id, [])[:positive_k]
            if doc_id in doc_by_id
        ]
        if not positives:
            continue
        positive_set = set(positives) | relevant
        negatives = [
            doc_id
            for doc_id, _score in bm25.get(query_id, [])[:negative_k]
            if doc_id not in positive_set and doc_id in doc_by_id
        ]
        if not negatives:
            negatives = [
                doc_id
                for doc_id in doc_ids
                if doc_id not in positive_set
            ]
        if not negatives:
            continue

        for index in range(pairs_per_query):
            positive_id = positives[index % len(positives)]
            negative_id = negatives[index % len(negatives)]
            pairs.append(
                RetrievalPair(
                    query_id=query_id,
                    positive_id=positive_id,
                    negative_id=negative_id,
                    query_text=query_by_id[query_id].text,
                    positive_text=doc_by_id[positive_id].text,
                    negative_text=doc_by_id[negative_id].text,
                )
            )

    rng.shuffle(pairs)
    return pairs


def build_listwise_teacher_examples(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
    doc_latents: Sequence[LatentRecord] | None,
    query_latents: Sequence[LatentRecord] | None,
    positive_k: int,
    negative_k: int,
    sae_negative_k: int,
    negative_margin: float,
    score_mode: str,
) -> list[ListwiseTeacherExample]:
    if positive_k <= 0:
        return []

    doc_by_id = {record.record_id: record for record in documents}
    dense = dense_rankings(
        documents,
        queries,
        top_k=max(positive_k, 1),
    )
    bm25 = bm25_rankings(
        documents,
        queries,
        top_k=max(negative_k, 1),
    )
    sae_rankings: dict[str, list[tuple[str, float]]] = {}
    if sae_negative_k > 0 and doc_latents is not None and query_latents is not None:
        sae_postings, _stats = build_sae_postings(
            doc_latents,
            score_mode=score_mode,
        )
        sae_rankings = run_unified_sparse(
            documents=documents,
            queries=queries,
            query_latents=query_latents,
            postings=sae_postings,
            combos=(('sae',),),
            weights={'sae': 1.0},
            final_k=sae_negative_k,
        )['sae']
    examples: list[ListwiseTeacherExample] = []

    for query in queries:
        query_id = query.record_id
        dense_rows = [
            (doc_id, float(score))
            for doc_id, score in dense.get(query_id, [])[:positive_k]
            if doc_id in doc_by_id
        ]
        if not dense_rows:
            continue

        relevant = {
            doc_id
            for doc_id, score in quality_qrels.get(query_id, {}).items()
            if score > 0.0 and doc_id in doc_by_id
        }
        positive_ids = {doc_id for doc_id, _score in dense_rows}
        negative_score = (
            min(score for _doc_id, score in dense_rows)
            - negative_margin
        )
        negative_rows: list[tuple[str, float]] = []
        seen_negatives: set[str] = set()

        def add_negative_rows(rows: Sequence[tuple[str, float]]) -> None:
            for doc_id, _score in rows:
                if doc_id in positive_ids or doc_id in relevant:
                    continue
                if doc_id not in doc_by_id or doc_id in seen_negatives:
                    continue
                seen_negatives.add(doc_id)
                negative_rows.append((doc_id, negative_score))

        add_negative_rows(bm25.get(query_id, [])[:negative_k])
        add_negative_rows(sae_rankings.get(query_id, [])[:sae_negative_k])
        candidate_rows = dense_rows + negative_rows
        if len(candidate_rows) < 2:
            continue

        examples.append(
            ListwiseTeacherExample(
                query_id=query_id,
                query_text=query.text,
                doc_ids=[doc_id for doc_id, _score in candidate_rows],
                doc_texts=[
                    doc_by_id[doc_id].text
                    for doc_id, _score in candidate_rows
                ],
                target_scores=[
                    float(score)
                    for _doc_id, score in candidate_rows
                ],
            )
        )

    return examples


def build_coverage_teacher_examples(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
    doc_latents: Sequence[LatentRecord] | None,
    query_latents: Sequence[LatentRecord] | None,
    positive_k: int,
    bm25_negative_k: int,
    dense_negative_k: int,
    sae_negative_k: int,
    exposure_safe_dense_k: int,
    score_mode: str,
) -> list[CoverageTeacherExample]:
    if positive_k <= 0:
        return []

    doc_by_id = {record.record_id: record for record in documents}
    dense = dense_rankings(
        documents,
        queries,
        top_k=max(
            positive_k + dense_negative_k,
            positive_k,
            exposure_safe_dense_k,
        ),
    )
    bm25 = bm25_rankings(
        documents,
        queries,
        top_k=max(bm25_negative_k, 1),
    )
    sae_rankings: dict[str, list[tuple[str, float]]] = {}
    if sae_negative_k > 0 and doc_latents is not None and query_latents is not None:
        sae_postings, _stats = build_sae_postings(
            doc_latents,
            score_mode=score_mode,
        )
        sae_rankings = run_unified_sparse(
            documents=documents,
            queries=queries,
            query_latents=query_latents,
            postings=sae_postings,
            combos=(('sae',),),
            weights={'sae': 1.0},
            final_k=sae_negative_k,
        )['sae']
    examples: list[CoverageTeacherExample] = []

    for query in queries:
        query_id = query.record_id
        dense_rows = [
            doc_id
            for doc_id, _score in dense.get(query_id, [])
            if doc_id in doc_by_id
        ]
        positives = dense_rows[:positive_k]
        if not positives:
            continue
        safe_dense_count = max(positive_k, exposure_safe_dense_k)
        safe_dense_ids = set(dense_rows[:safe_dense_count])

        relevant = {
            doc_id
            for doc_id, score in quality_qrels.get(query_id, {}).items()
            if score > 0.0 and doc_id in doc_by_id
        }
        positive_set = set(positives) | relevant
        exposure_safe_set = safe_dense_ids | relevant
        negatives: list[str] = []

        def add_negatives(rows: Sequence[tuple[str, float] | str]) -> None:
            for row in rows:
                doc_id = row[0] if isinstance(row, tuple) else row
                if doc_id not in doc_by_id:
                    continue
                if doc_id not in positive_set and doc_id not in negatives:
                    negatives.append(doc_id)

        for doc_id in dense_rows[positive_k:positive_k + dense_negative_k]:
            add_negatives([doc_id])
        add_negatives(bm25.get(query_id, [])[:bm25_negative_k])
        add_negatives(sae_rankings.get(query_id, [])[:sae_negative_k])
        if not negatives:
            continue

        doc_ids = positives + negatives
        examples.append(
            CoverageTeacherExample(
                query_id=query_id,
                query_text=query.text,
                doc_ids=doc_ids,
                doc_texts=[doc_by_id[doc_id].text for doc_id in doc_ids],
                positive_mask=(
                    [True] * len(positives)
                    + [False] * len(negatives)
                ),
                exposure_penalty_mask=[
                    doc_id not in exposure_safe_set
                    for doc_id in doc_ids
                ],
            )
        )

    return examples


def train_model(
    *,
    examples: Sequence[TextAtomExample],
    retrieval_pairs: Sequence[RetrievalPair],
    listwise_examples: Sequence[ListwiseTeacherExample],
    coverage_examples: Sequence[CoverageTeacherExample],
    vocab: dict[str, int],
    args: argparse.Namespace,
    output_dir: Path,
    aim_run: Any | None = None,
) -> tuple[TextAtomEncoder, dict[str, Any]]:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dataset = TextAtomDataset(
        examples,
        vocab=vocab,
        max_tokens=args.max_tokens,
        feature_mode=args.feature_mode,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=TextAtomCollator(dataset),
    )
    retrieval_loader = None
    if retrieval_pairs and args.retrieval_loss_weight > 0.0:
        retrieval_dataset = RetrievalPairDataset(
            retrieval_pairs,
            vocab=vocab,
            max_tokens=args.max_tokens,
            feature_mode=args.feature_mode,
        )
        retrieval_loader = DataLoader(
            retrieval_dataset,
            batch_size=args.retrieval_batch_size,
            shuffle=True,
            collate_fn=RetrievalPairCollator(retrieval_dataset),
        )
    model = TextAtomEncoder(
        vocab_size=len(vocab),
        hidden_dim=args.hidden_dim,
        latent_dims=args.latent_dims,
        value_scale=args.value_scale,
        encoder_mode=args.encoder_mode,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        dropout=args.dropout,
        max_tokens=args.max_tokens,
    ).to(device)
    init_checkpoint = None
    if args.init_checkpoint is not None:
        init_checkpoint = load_init_checkpoint(args.init_checkpoint)
        validate_init_checkpoint_config(
            checkpoint=init_checkpoint,
            args=args,
            vocab=vocab,
        )
        model.load_state_dict(init_checkpoint['state_dict'])
    listwise_loader = None
    use_listwise_loader = (
        args.listwise_teacher_loss_weight > 0.0
        or args.listwise_candidate_budget_loss_weight > 0.0
    )
    if listwise_examples and use_listwise_loader:
        listwise_dataset = ListwiseTeacherDataset(
            listwise_examples,
            vocab=vocab,
            max_tokens=args.max_tokens,
            feature_mode=args.feature_mode,
        )
        listwise_loader = DataLoader(
            listwise_dataset,
            batch_size=args.listwise_teacher_batch_size,
            shuffle=True,
            collate_fn=ListwiseTeacherCollator(listwise_dataset),
        )
    coverage_loader = None
    use_coverage_loader = (
        args.coverage_teacher_loss_weight > 0.0
        or args.soft_topk_recall_loss_weight > 0.0
        or args.candidate_budget_loss_weight > 0.0
        or args.asymmetric_active_loss_weight > 0.0
        or args.candidate_exposure_loss_weight > 0.0
    )
    if coverage_examples and use_coverage_loader:
        coverage_dataset = CoverageTeacherDataset(
            coverage_examples,
            vocab=vocab,
            max_tokens=args.max_tokens,
            feature_mode=args.feature_mode,
        )
        coverage_loader = DataLoader(
            coverage_dataset,
            batch_size=args.coverage_teacher_batch_size,
            shuffle=True,
            collate_fn=CoverageTeacherCollator(coverage_dataset),
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1.0e-5,
    )
    pos_weight = torch.full(
        (args.latent_dims,),
        float(args.pos_weight),
        device=device,
    )
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    df_penalty = make_df_penalty(
        examples=examples,
        latent_dims=args.latent_dims,
        device=device,
    )
    epoch_rows: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(args.epochs):
        metric_sums: dict[str, torch.Tensor] = {}
        metric_counts: dict[str, int] = {}

        def record_metric(name: str, value: torch.Tensor) -> None:
            # Do not call `.cpu()` / `.item()` per batch on MPS. That forces a
            # Metal synchronization and makes the GPU path behave like a
            # CPU-bound loop. Keep detached scalar sums on-device and sync once
            # per metric at epoch end.
            scalar = value.detach().float()
            if name not in metric_sums:
                metric_sums[name] = torch.zeros((), device=scalar.device)
                metric_counts[name] = 0
            metric_sums[name] = metric_sums[name] + scalar
            metric_counts[name] += 1

        def metric_mean(name: str) -> float:
            count = metric_counts.get(name, 0)
            if count <= 0:
                return 0.0
            mean_value = metric_sums[name] / float(count)
            return float(mean_value.cpu())

        model.train()
        for batch in loader:
            token_ids = batch['token_ids'].to(device)
            kinds = batch['kinds'].to(device)
            target_dims = batch['target_dims'].to(device)
            target_weights = batch['target_weights'].to(device)
            target_mask = batch['target_mask'].to(device)
            optimizer.zero_grad(set_to_none=True)
            support_logits, value_pred = model(token_ids, kinds)
            if args.support_loss_mode == 'dense':
                support, values, active_mask = make_targets(
                    dims=batch['dims'],
                    weights=batch['weights'],
                    latent_dims=args.latent_dims,
                    device=device,
                )
                support_loss = bce(support_logits, support)
                if torch.any(active_mask):
                    value_loss = torch.mean(
                        (value_pred[active_mask] - values[active_mask]) ** 2
                    )
                else:
                    value_loss = torch.zeros((), device=device)
            else:
                support_loss = sampled_support_loss(
                    logits=support_logits,
                    target_dims=target_dims,
                    target_mask=target_mask,
                    latent_dims=args.latent_dims,
                    negative_dims=args.negative_dims,
                    pos_weight=args.pos_weight,
                    device=device,
                )
                value_loss = sampled_value_loss(
                    values=value_pred,
                    target_dims=target_dims,
                    target_weights=target_weights,
                    target_mask=target_mask,
                    device=device,
                )
            ranking_loss = torch.zeros((), device=device)
            if args.support_ranking_loss_weight > 0.0:
                ranking_loss = support_ranking_loss(
                    logits=support_logits,
                    target_dims=target_dims,
                    target_mask=target_mask,
                    negative_dims=args.support_ranking_negative_dims,
                    margin=args.support_ranking_margin,
                    device=device,
                )
            fanout_loss = torch.mean(
                torch.sigmoid(support_logits) * df_penalty.unsqueeze(0)
            )
            active_df_loss = torch.zeros((), device=device)
            if args.query_active_df_loss_weight > 0.0:
                # Posting fanout is opened by the online query row, not by the
                # full document row. This concentrates the top query atoms away
                # from high-DF dimensions without changing the inference path.
                active_df_loss = query_active_df_loss(
                    support_logits=support_logits,
                    kinds=kinds,
                    df_penalty=df_penalty,
                    top_dims=args.query_active_df_top_dims,
                )
            loss = (
                args.support_loss_weight * support_loss
                + args.support_ranking_loss_weight * ranking_loss
                + args.value_loss_weight * value_loss
                + args.fanout_loss_weight * fanout_loss
                + args.query_active_df_loss_weight * active_df_loss
            )
            loss.backward()
            optimizer.step()
            record_metric('loss', loss)
            record_metric('support_loss', support_loss)
            record_metric('support_ranking_loss', ranking_loss)
            record_metric('value_loss', value_loss)
            record_metric('fanout_loss', fanout_loss)
            record_metric('query_active_df_loss', active_df_loss)

        if retrieval_loader is not None:
            query_kind = None
            doc_kind = None
            for batch in retrieval_loader:
                query_tokens = batch['query_tokens'].to(device)
                positive_tokens = batch['positive_tokens'].to(device)
                negative_tokens = batch['negative_tokens'].to(device)
                batch_size = int(query_tokens.shape[0])
                if query_kind is None or len(query_kind) != batch_size:
                    query_kind = torch.ones(
                        batch_size,
                        dtype=torch.long,
                        device=device,
                    )
                    doc_kind = torch.zeros(
                        batch_size,
                        dtype=torch.long,
                        device=device,
                    )
                optimizer.zero_grad(set_to_none=True)
                query_atoms = model.soft_atoms(query_tokens, query_kind)
                positive_atoms = model.soft_atoms(positive_tokens, doc_kind)
                negative_atoms = model.soft_atoms(negative_tokens, doc_kind)
                positive_scores = torch.sum(query_atoms * positive_atoms, dim=1)
                negative_scores = torch.sum(query_atoms * negative_atoms, dim=1)
                retrieval_loss = torch.nn.functional.softplus(
                    args.retrieval_margin
                    - positive_scores
                    + negative_scores
                ).mean()
                loss = args.retrieval_loss_weight * retrieval_loss
                loss.backward()
                optimizer.step()
                record_metric('retrieval_loss', retrieval_loss)

        if listwise_loader is not None:
            for batch in listwise_loader:
                query_tokens = batch['query_tokens'].to(device)
                doc_tokens = batch['doc_tokens'].to(device)
                candidate_mask = batch['candidate_mask'].to(device)
                target_scores = batch['target_scores'].to(device)
                batch_size = int(query_tokens.shape[0])
                candidate_count = int(batch['candidate_count'])
                query_kind = torch.ones(
                    batch_size,
                    dtype=torch.long,
                    device=device,
                )
                doc_kind = torch.zeros(
                    int(doc_tokens.shape[0]),
                    dtype=torch.long,
                    device=device,
                )

                optimizer.zero_grad(set_to_none=True)
                query_logits, query_values = model(query_tokens, query_kind)
                doc_logits, doc_values = model(doc_tokens, doc_kind)
                query_atoms = torch.sigmoid(query_logits) * query_values
                flat_doc_atoms = torch.sigmoid(doc_logits) * doc_values
                doc_atoms = flat_doc_atoms.reshape(
                    batch_size,
                    candidate_count,
                    args.latent_dims,
                )
                predicted = torch.sum(
                    query_atoms.unsqueeze(1) * doc_atoms,
                    dim=2,
                )
                predicted = predicted.masked_fill(~candidate_mask, -1.0e9)
                target_logits = (
                    target_scores
                    / max(args.listwise_teacher_temperature, 1.0e-6)
                )
                target_logits = target_logits.masked_fill(
                    ~candidate_mask,
                    -1.0e9,
                )
                target_probs = torch.softmax(target_logits, dim=1)
                log_probs = torch.nn.functional.log_softmax(
                    predicted,
                    dim=1,
                )
                listwise_loss = -torch.sum(
                    target_probs * log_probs,
                    dim=1,
                ).mean()

                listwise_budget_loss = torch.zeros((), device=device)
                if args.listwise_candidate_budget_loss_weight > 0.0:
                    # Product retrieval first opens postings from a small
                    # query-atom prefix, then reranks candidates. This
                    # listwise variant distills the dense-teacher distribution
                    # under that same online query budget instead of only
                    # optimizing the full soft atom row.
                    budget = min(
                        max(1, args.listwise_candidate_budget_top_dims),
                        args.latent_dims,
                    )
                    budget_values, budget_indices = torch.topk(
                        query_atoms,
                        k=budget,
                        dim=1,
                    )
                    budget_query_atoms = torch.zeros_like(query_atoms)
                    budget_query_atoms.scatter_(
                        1,
                        budget_indices,
                        budget_values,
                    )
                    budget_predicted = torch.sum(
                        budget_query_atoms.unsqueeze(1) * doc_atoms,
                        dim=2,
                    )
                    budget_predicted = budget_predicted.masked_fill(
                        ~candidate_mask,
                        -1.0e9,
                    )
                    budget_log_probs = torch.nn.functional.log_softmax(
                        budget_predicted,
                        dim=1,
                    )
                    listwise_budget_loss = -torch.sum(
                        target_probs * budget_log_probs,
                        dim=1,
                    ).mean()

                loss = (
                    args.listwise_teacher_loss_weight * listwise_loss
                    + args.listwise_candidate_budget_loss_weight
                    * listwise_budget_loss
                )
                loss.backward()
                optimizer.step()
                record_metric('listwise_loss', listwise_loss)
                record_metric(
                    'listwise_candidate_budget_loss',
                    listwise_budget_loss,
                )

        if coverage_loader is not None:
            for batch in coverage_loader:
                query_tokens = batch['query_tokens'].to(device)
                doc_tokens = batch['doc_tokens'].to(device)
                candidate_mask = batch['candidate_mask'].to(device)
                positive_mask = batch['positive_mask'].to(device)
                exposure_penalty_mask = (
                    batch['exposure_penalty_mask'].to(device)
                )
                batch_size = int(query_tokens.shape[0])
                candidate_count = int(batch['candidate_count'])
                query_kind = torch.ones(
                    batch_size,
                    dtype=torch.long,
                    device=device,
                )
                doc_kind = torch.zeros(
                    int(doc_tokens.shape[0]),
                    dtype=torch.long,
                    device=device,
                )

                optimizer.zero_grad(set_to_none=True)
                query_logits, query_values = model(query_tokens, query_kind)
                doc_logits, doc_values = model(doc_tokens, doc_kind)
                query_atoms = torch.sigmoid(query_logits) * query_values
                flat_doc_atoms = torch.sigmoid(doc_logits) * doc_values
                doc_atoms = flat_doc_atoms.reshape(
                    batch_size,
                    candidate_count,
                    args.latent_dims,
                )
                scores = torch.sum(
                    query_atoms.unsqueeze(1) * doc_atoms,
                    dim=2,
                )
                negative_mask = candidate_mask & ~positive_mask
                coverage_loss = torch.zeros((), device=device)
                if args.coverage_teacher_loss_weight > 0.0:
                    coverage_loss = positive_negative_softplus_loss(
                        scores=scores,
                        positive_mask=positive_mask,
                        negative_mask=negative_mask,
                        margin=args.coverage_teacher_margin,
                    )

                soft_topk_recall_loss = torch.zeros((), device=device)
                if args.soft_topk_recall_loss_weight > 0.0:
                    # DiffSAE's useful training idea is not the specific
                    # same-doc task; it is making the deployed top-k selection
                    # differentiable while keeping the shipped path hard. This
                    # multi-positive variant trains qrels/dense-teacher
                    # positives as a set, so unselected relevant documents are
                    # not accidentally treated as negatives.
                    soft_topk_recall_loss = soft_topk_multi_positive_loss(
                        scores=scores,
                        candidate_mask=candidate_mask,
                        positive_mask=positive_mask,
                        k=args.soft_topk_recall_docs,
                        temperature=args.soft_topk_recall_temperature,
                    )

                candidate_budget_loss = torch.zeros((), device=device)
                if args.candidate_budget_loss_weight > 0.0:
                    # Approximate the inverted-index query budget: only the
                    # strongest query atoms can open postings. Gradients still
                    # flow through selected atom values, but the objective is
                    # evaluated under a fixed top-dim traversal budget.
                    budget = min(
                        max(1, args.candidate_budget_top_dims),
                        args.latent_dims,
                    )
                    budget_values, budget_indices = torch.topk(
                        query_atoms,
                        k=budget,
                        dim=1,
                    )
                    budget_query_atoms = torch.zeros_like(query_atoms)
                    budget_query_atoms.scatter_(
                        1,
                        budget_indices,
                        budget_values,
                    )
                    budget_scores = torch.sum(
                        budget_query_atoms.unsqueeze(1) * doc_atoms,
                        dim=2,
                    )
                    candidate_budget_loss = positive_negative_softplus_loss(
                        scores=budget_scores,
                        positive_mask=positive_mask,
                        negative_mask=negative_mask,
                        margin=args.candidate_budget_margin,
                    )

                asymmetric_active_loss = torch.zeros((), device=device)
                if args.asymmetric_active_loss_weight > 0.0:
                    # Directly train the product-shaped sparse row budget:
                    # query atoms are the online posting fanout driver, while
                    # larger doc rows mostly affect resident payload/rerank
                    # cost. This loss tests that asymmetric clipping still
                    # ranks dense-teacher positives above BM25/dense negatives.
                    active_query_atoms = keep_topk_atoms(
                        query_atoms,
                        k=args.asymmetric_query_active_dims,
                    )
                    active_doc_atoms = keep_topk_atoms(
                        flat_doc_atoms,
                        k=args.asymmetric_doc_active_dims,
                    )
                    active_doc_atoms = active_doc_atoms.reshape(
                        batch_size,
                        candidate_count,
                        args.latent_dims,
                    )
                    active_scores = torch.sum(
                        active_query_atoms.unsqueeze(1) * active_doc_atoms,
                        dim=2,
                    )
                    asymmetric_active_loss = positive_negative_softplus_loss(
                        scores=active_scores,
                        positive_mask=positive_mask,
                        negative_mask=negative_mask,
                        margin=args.asymmetric_active_margin,
                    )

                exposure_loss = torch.zeros((), device=device)
                if args.candidate_exposure_loss_weight > 0.0:
                    # Candidate generation pays for documents sharing selected
                    # query atoms. Penalize only candidates outside qrels and
                    # dense-teacher safe neighborhoods; raw negative exposure
                    # was too destructive for ranking quality.
                    exposure_loss = candidate_exposure_loss(
                        query_logits=query_logits,
                        doc_logits=doc_logits,
                        exposure_penalty_mask=exposure_penalty_mask,
                        batch_size=batch_size,
                        candidate_count=candidate_count,
                        query_dims=args.candidate_exposure_query_dims,
                        doc_dims=args.candidate_exposure_doc_dims,
                    )

                loss = (
                    args.coverage_teacher_loss_weight * coverage_loss
                    + args.soft_topk_recall_loss_weight
                    * soft_topk_recall_loss
                    + args.candidate_budget_loss_weight
                    * candidate_budget_loss
                    + args.asymmetric_active_loss_weight
                    * asymmetric_active_loss
                    + args.candidate_exposure_loss_weight * exposure_loss
                )
                loss.backward()
                optimizer.step()
                record_metric('coverage_loss', coverage_loss)
                record_metric('soft_topk_recall_loss', soft_topk_recall_loss)
                record_metric('candidate_budget_loss', candidate_budget_loss)
                record_metric('asymmetric_active_loss', asymmetric_active_loss)
                record_metric('candidate_exposure_loss', exposure_loss)

        epoch_rows.append(
            {
                'epoch': float(epoch + 1),
                'loss': metric_mean('loss'),
                'support_loss': metric_mean('support_loss'),
                'support_ranking_loss': metric_mean('support_ranking_loss'),
                'value_loss': metric_mean('value_loss'),
                'fanout_loss': metric_mean('fanout_loss'),
                'query_active_df_loss': metric_mean('query_active_df_loss'),
                'retrieval_loss': metric_mean('retrieval_loss'),
                'listwise_loss': metric_mean('listwise_loss'),
                'listwise_candidate_budget_loss': metric_mean(
                    'listwise_candidate_budget_loss'
                ),
                'coverage_loss': metric_mean('coverage_loss'),
                'soft_topk_recall_loss': metric_mean(
                    'soft_topk_recall_loss'
                ),
                'candidate_budget_loss': metric_mean('candidate_budget_loss'),
                'asymmetric_active_loss': metric_mean(
                    'asymmetric_active_loss'
                ),
                'candidate_exposure_loss': metric_mean(
                    'candidate_exposure_loss'
                ),
            }
        )
        print(
            'epoch '
            f'{epoch + 1}/{args.epochs} '
            f'loss={epoch_rows[-1]["loss"]:.6f} '
            f'support={epoch_rows[-1]["support_loss"]:.6f} '
            f'support_rank='
            f'{epoch_rows[-1]["support_ranking_loss"]:.6f} '
            f'value={epoch_rows[-1]["value_loss"]:.6f} '
            f'fanout={epoch_rows[-1]["fanout_loss"]:.6f} '
            f'qdf={epoch_rows[-1]["query_active_df_loss"]:.6f} '
            f'retrieval={epoch_rows[-1]["retrieval_loss"]:.6f} '
            f'listwise={epoch_rows[-1]["listwise_loss"]:.6f} '
            f'listwise_budget='
            f'{epoch_rows[-1]["listwise_candidate_budget_loss"]:.6f} '
            f'coverage={epoch_rows[-1]["coverage_loss"]:.6f} '
            f'soft_topk={epoch_rows[-1]["soft_topk_recall_loss"]:.6f} '
            f'budget={epoch_rows[-1]["candidate_budget_loss"]:.6f} '
            f'asym={epoch_rows[-1]["asymmetric_active_loss"]:.6f} '
            f'exposure={epoch_rows[-1]["candidate_exposure_loss"]:.6f}',
            flush=True,
        )
        track_aim_metrics(
            aim_run,
            epoch_rows[-1],
            step=epoch + 1,
            context={'phase': 'train', 'unit': 'epoch'},
        )

    metrics = {
        'elapsed_seconds': time.perf_counter() - started,
        'init_checkpoint': (
            str(args.init_checkpoint) if args.init_checkpoint is not None else None
        ),
        'retrieval_pairs': len(retrieval_pairs),
        'listwise_examples': len(listwise_examples),
        'coverage_examples': len(coverage_examples),
        'epochs': epoch_rows,
        'final_loss': epoch_rows[-1]['loss'] if epoch_rows else None,
    }
    ensure_dir(output_dir)
    torch.save(
        {
            'config': {
                'latent_dims': args.latent_dims,
                'student_active_dims': args.student_active_dims,
                'hidden_dim': args.hidden_dim,
                'encoder_mode': args.encoder_mode,
                'transformer_layers': args.transformer_layers,
                'transformer_heads': args.transformer_heads,
                'dropout': args.dropout,
                'value_scale': args.value_scale,
                'max_tokens': args.max_tokens,
                'feature_mode': args.feature_mode,
                'vocab_size': len(vocab),
            },
            'vocab': vocab,
            'state_dict': model.state_dict(),
        },
        output_dir / 'text_atom_student.pt',
    )
    write_json(output_dir / 'training_metrics.json', metrics)
    return model, metrics


def encode_records(
    *,
    model: TextAtomEncoder,
    records: Sequence[EmbeddingRecord],
    kind: int,
    vocab: dict[str, int],
    args: argparse.Namespace,
) -> list[LatentRecord]:
    device = torch.device(args.device)
    examples = [
        TextAtomExample(
            record_id=record.record_id,
            text=record.text,
            kind=kind,
            dimensions=[],
            weights=[],
        )
        for record in records
    ]
    dataset = TextAtomDataset(
        examples,
        vocab=vocab,
        max_tokens=args.max_tokens,
        feature_mode=args.feature_mode,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=TextAtomCollator(dataset),
    )
    output: list[LatentRecord] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            token_ids = batch['token_ids'].to(device)
            kinds = batch['kinds'].to(device)
            support_logits, value_pred = model(token_ids, kinds)
            active_dims = args.student_active_dims
            if kind == 0 and args.student_doc_active_dims is not None:
                active_dims = args.student_doc_active_dims
            if kind == 1 and args.student_query_active_dims is not None:
                active_dims = args.student_query_active_dims
            k = min(active_dims, args.latent_dims)
            _scores, indices = torch.topk(support_logits, k=k, dim=1)
            values = torch.gather(value_pred, dim=1, index=indices)
            for row_id, row_dims, row_values in zip(
                batch['record_ids'],
                indices.cpu().tolist(),
                values.cpu().tolist(),
            ):
                pairs = sorted(
                    (
                        (int(dim), float(weight))
                        for dim, weight in zip(row_dims, row_values)
                        if weight > 0.0
                    ),
                    key=lambda item: item[0],
                )
                weights = [weight for _dim, weight in pairs]
                output.append(
                    LatentRecord(
                        record_id=row_id,
                        dimensions=[dim for dim, _weight in pairs],
                        weights=weights,
                        norm=math.sqrt(sum(weight * weight for weight in weights)),
                        metadata={'source': 'text_atom_student'},
                    )
                )
    return output


def mean_support_overlap(
    left: Sequence[LatentRecord],
    right: Sequence[LatentRecord],
) -> dict[str, float]:
    right_by_id = records_by_id(right)
    overlaps: list[float] = []
    recalls: list[float] = []
    for row in left:
        other = right_by_id.get(row.record_id)
        if other is None:
            continue
        left_dims = set(row.dimensions)
        right_dims = set(other.dimensions)
        if not right_dims:
            continue
        overlaps.append(
            len(left_dims & right_dims) / max(1, len(left_dims | right_dims))
        )
        recalls.append(len(left_dims & right_dims) / len(right_dims))
    return {
        'records': float(len(overlaps)),
        'mean_jaccard': statistics.fmean(overlaps) if overlaps else 0.0,
        'mean_teacher_recall': statistics.fmean(recalls) if recalls else 0.0,
    }


def format_weight(value: float) -> str:
    text = f'{value:.4f}'.rstrip('0').rstrip('.')
    return text.replace('-', 'm').replace('.', 'p')


def evaluate_dataset(
    *,
    dataset: str,
    model: TextAtomEncoder,
    vocab: dict[str, int],
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    dataset_dir = args.data_root / dataset
    teacher_dir = dataset_dir / args.teacher_run
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    teacher_doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
    teacher_query_latents = load_latent_records(
        teacher_dir / 'query_latents.jsonl',
    )
    quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    query_ids = [query.record_id for query in queries]
    set_qrels = qrels_from_queries(queries)

    student_doc_latents = encode_records(
        model=model,
        records=documents,
        kind=0,
        vocab=vocab,
        args=args,
    )
    student_query_latents = encode_records(
        model=model,
        records=queries,
        kind=1,
        vocab=vocab,
        args=args,
    )
    write_latent_records(
        output_dir / dataset / 'student_doc_latents.jsonl',
        student_doc_latents,
    )
    write_latent_records(
        output_dir / dataset / 'student_query_latents.jsonl',
        student_query_latents,
    )

    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    teacher_sae_postings, teacher_sae_stats = build_sae_postings(
        teacher_doc_latents,
        score_mode=args.score_mode,
    )
    student_sae_postings, student_sae_stats = build_sae_postings(
        student_doc_latents,
        score_mode=args.score_mode,
    )
    teacher_weights = {
        'bm25': args.bm25_weight,
        'sae': args.sae_weight,
    }
    student_weights = {
        'bm25': args.bm25_weight,
        'sae': (
            args.student_sae_weight
            if args.student_sae_weight is not None
            else args.sae_weight
        ),
    }

    bm25 = bm25_rankings(documents, queries, top_k=args.top_k)
    teacher_postings = {}
    teacher_postings.update(bm25_postings)
    teacher_postings.update(teacher_sae_postings)
    student_postings = {}
    student_postings.update(bm25_postings)
    student_postings.update(student_sae_postings)
    teacher_bm25_sae = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=teacher_query_latents,
        postings=teacher_postings,
        combos=(('bm25', 'sae'),),
        weights=teacher_weights,
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']
    rankings = {
        'bm25': bm25,
        'bm25_teacher_sae': teacher_bm25_sae,
    }
    ranking_sources = ['bm25', 'bm25_teacher_sae']
    default_student_weight = float(student_weights['sae'])
    weight_grid = args.student_sae_weight_grid or [default_student_weight]
    canonical_used = False
    for weight in weight_grid:
        weight = float(weight)
        source = f'bm25_student_atoms_w{format_weight(weight)}'
        if not canonical_used and weight == default_student_weight:
            source = 'bm25_student_atoms'
            canonical_used = True
        rankings[source] = run_unified_sparse(
            documents=documents,
            queries=queries,
            query_latents=student_query_latents,
            postings=student_postings,
            combos=(('bm25', 'sae'),),
            weights={'bm25': args.bm25_weight, 'sae': weight},
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
        )['bm25+sae']
        ranking_sources.append(source)

    metrics = {}
    for name, rows in rankings.items():
        quality = quality_metrics(rows, query_ids, quality_qrels)
        quality['research_metrics'] = evaluate_rankings(
            rows,
            set_qrels,
            ks=(20, args.top_k),
        )
        metrics[name] = quality

    return {
        'dataset': dataset,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(qrel) for qrel in quality_qrels.values()),
        },
        'index': {
            'bm25': bm25_stats,
            'teacher_sae': teacher_sae_stats,
            'student_sae': student_sae_stats,
        },
        'density': {
            'teacher_docs': latent_density_report(teacher_doc_latents),
            'teacher_queries': latent_density_report(teacher_query_latents),
            'student_docs': latent_density_report(student_doc_latents),
            'student_queries': latent_density_report(student_query_latents),
        },
        'support_overlap': {
            'docs': mean_support_overlap(
                student_doc_latents,
                teacher_doc_latents,
            ),
            'queries': mean_support_overlap(
                student_query_latents,
                teacher_query_latents,
            ),
        },
        'rankings': metrics,
        'ranking_sources': ranking_sources,
    }


def metric_value(row: dict[str, Any], key: str) -> float:
    if key == 'mrr@20':
        return float(row['research_metrics']['mrr_at_20'])
    return float(row['metrics'][key])


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    sources = payload.get('sources') or [
        'bm25',
        'bm25_teacher_sae',
        'bm25_student_atoms',
    ]
    if not payload.get('results'):
        lines = [
            '# Text-To-Sparse-Atoms Training Run',
            '',
            f"- `created_at`: `{payload['created_at']}`",
            f"- `teacher_run`: `{payload['config']['teacher_run']}`",
            f"- `datasets`: `{', '.join(payload['datasets'])}`",
            f"- `train_datasets`: `{', '.join(payload['train_datasets'])}`",
            f"- `epochs`: `{payload['config']['epochs']}`",
            f"- `student_active_dims`: `{payload['config']['student_active_dims']}`",
            f"- `teacher_sae_weight`: `{payload['config']['sae_weight']}`",
            f"- `student_sae_weight`: `{payload['config']['student_sae_weight']}`",
            '',
            '## Evaluation',
            '',
            'Skipped. This run is teacher-imitation pretraining over an '
            'unlabeled corpus shard.',
        ]
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return
    lines = [
        '# Text-To-Sparse-Atoms Training Run',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `teacher_run`: `{payload['config']['teacher_run']}`",
        f"- `datasets`: `{', '.join(payload['datasets'])}`",
        f"- `train_datasets`: `{', '.join(payload['train_datasets'])}`",
        f"- `epochs`: `{payload['config']['epochs']}`",
        f"- `student_active_dims`: `{payload['config']['student_active_dims']}`",
        f"- `teacher_sae_weight`: `{payload['config']['sae_weight']}`",
        f"- `student_sae_weight`: `{payload['config']['student_sae_weight']}`",
        '',
        '## Quality Matrix',
        '',
        '| Dataset | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        for source in sources:
            row = result['rankings'][source]
            lines.append(
                f'| `{dataset}` | `{source}` | '
                f'{metric_value(row, "recall@100"):.4f} | '
                f'{metric_value(row, "mrr@20"):.4f} | '
                f'{metric_value(row, "ndcg@10"):.4f} | '
                f'{metric_value(row, "map@100"):.4f} |'
            )

    lines.extend(
        [
            '',
            '## Teacher Support Overlap',
            '',
            '| Dataset | Split | Mean Jaccard | Mean Teacher Recall |',
            '| --- | --- | ---: | ---: |',
        ]
    )
    for dataset, result in payload['results'].items():
        for split in ['docs', 'queries']:
            row = result['support_overlap'][split]
            lines.append(
                f'| `{dataset}` | `{split}` | '
                f'{row["mean_jaccard"]:.4f} | '
                f'{row["mean_teacher_recall"]:.4f} |'
            )

    means = payload['means']
    lines.extend(
        [
            '',
            '## Mean Metrics',
            '',
            '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
            '| --- | ---: | ---: | ---: | ---: |',
        ]
    )
    for source in sources:
        row = means[source]
        lines.append(
            f'| `{source}` | {row["recall@100"]:.4f} | '
            f'{row["mrr@20"]:.4f} | {row["ndcg@10"]:.4f} | '
            f'{row["map@100"]:.4f} |'
        )

    student_sources = [
        source
        for source in sources
        if source.startswith('bm25_student_atoms')
    ]
    if len(student_sources) > 1:
        lines.extend(
            [
                '',
                '## Best Student Weight By Dataset',
                '',
                '| Dataset | Metric | Source | Value |',
                '| --- | --- | --- | ---: |',
            ]
        )
        for dataset, result in payload['results'].items():
            for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']:
                best_source = max(
                    student_sources,
                    key=lambda source: metric_value(
                        result['rankings'][source],
                        metric,
                    ),
                )
                best_value = metric_value(
                    result['rankings'][best_source],
                    metric,
                )
                lines.append(
                    f'| `{dataset}` | `{metric}` | `{best_source}` | '
                    f'{best_value:.4f} |'
                )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def compute_means(
    results: dict[str, Any],
    sources: Sequence[str],
) -> dict[str, dict[str, float]]:
    means: dict[str, dict[str, float]] = {}
    for source in sources:
        means[source] = {}
        for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']:
            values = [
                metric_value(result['rankings'][source], metric)
                for result in results.values()
            ]
            means[source][metric] = statistics.fmean(values)
    return means


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    if len(args.extra_distill_embeddings_jsonl) != len(
        args.extra_distill_latents_jsonl
    ):
        raise ValueError(
            '--extra-distill-embeddings-jsonl and '
            '--extra-distill-latents-jsonl must have the same length.'
        )
    train_datasets = args.train_datasets or args.datasets
    all_examples: list[TextAtomExample] = []
    all_retrieval_pairs: list[RetrievalPair] = []
    all_listwise_examples: list[ListwiseTeacherExample] = []
    all_coverage_examples: list[CoverageTeacherExample] = []
    focus_query_ids_by_dataset = load_focus_query_ids(
        path=args.focus_taxonomy_json,
        categories=args.focus_categories,
    )
    focus_query_count = sum(
        len(query_ids)
        for query_ids in focus_query_ids_by_dataset.values()
    )
    for dataset in train_datasets:
        dataset_dir = args.data_root / dataset
        teacher_dir = dataset_dir / args.teacher_run
        documents = load_embedding_records(dataset_dir / 'documents.jsonl')
        queries = load_embedding_records(dataset_dir / 'queries.jsonl')
        quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
        doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
        query_latents = load_latent_records(teacher_dir / 'query_latents.jsonl')
        focus_query_ids = focus_query_ids_by_dataset.get(dataset, set())
        all_examples.extend(
            make_examples(
                documents=documents,
                queries=queries,
                doc_latents=doc_latents,
                query_latents=query_latents,
            )
        )
        if args.retrieval_loss_weight > 0.0:
            retrieval_pairs = (
                build_retrieval_pairs(
                    documents=documents,
                    queries=queries,
                    quality_qrels=quality_qrels,
                    limit=args.max_retrieval_pairs,
                    seed=args.seed,
                    hard_negative_k=args.hard_negative_k,
                )
            )
            retrieval_pairs.extend(
                build_dense_teacher_pairs(
                    documents=documents,
                    queries=queries,
                    quality_qrels=quality_qrels,
                    pairs_per_query=args.dense_teacher_pairs_per_query,
                    positive_k=args.dense_teacher_positive_k,
                    negative_k=args.dense_teacher_negative_k,
                    seed=args.seed,
                )
            )
            all_retrieval_pairs.extend(
                repeat_focused_examples(
                    retrieval_pairs,
                    focus_query_ids=focus_query_ids,
                    repeat=args.focus_example_repeat,
                )
            )
        if (
            args.listwise_teacher_loss_weight > 0.0
            or args.listwise_candidate_budget_loss_weight > 0.0
        ):
            listwise_examples = build_listwise_teacher_examples(
                documents=documents,
                queries=queries,
                quality_qrels=quality_qrels,
                doc_latents=doc_latents,
                query_latents=query_latents,
                positive_k=args.listwise_teacher_positive_k,
                negative_k=args.listwise_teacher_negative_k,
                sae_negative_k=args.listwise_teacher_sae_negative_k,
                negative_margin=args.listwise_teacher_negative_margin,
                score_mode=args.score_mode,
            )
            all_listwise_examples.extend(
                repeat_focused_examples(
                    listwise_examples,
                    focus_query_ids=focus_query_ids,
                    repeat=args.focus_example_repeat,
                )
            )
        if (
            args.coverage_teacher_loss_weight > 0.0
            or args.candidate_budget_loss_weight > 0.0
            or args.asymmetric_active_loss_weight > 0.0
            or args.candidate_exposure_loss_weight > 0.0
        ):
            coverage_examples = build_coverage_teacher_examples(
                documents=documents,
                queries=queries,
                quality_qrels=quality_qrels,
                doc_latents=doc_latents,
                query_latents=query_latents,
                positive_k=args.coverage_teacher_positive_k,
                bm25_negative_k=args.coverage_teacher_bm25_negative_k,
                dense_negative_k=args.coverage_teacher_dense_negative_k,
                sae_negative_k=args.coverage_teacher_sae_negative_k,
                exposure_safe_dense_k=(
                    args.candidate_exposure_safe_dense_k
                ),
                score_mode=args.score_mode,
            )
            all_coverage_examples.extend(
                repeat_focused_examples(
                    coverage_examples,
                    focus_query_ids=focus_query_ids,
                    repeat=args.focus_example_repeat,
                )
            )

    for embeddings_path, latents_path in zip(
        args.extra_distill_embeddings_jsonl,
        args.extra_distill_latents_jsonl,
    ):
        # These rows are unlabeled product-domain documents. They can improve
        # doc-side text-to-atom mimicry, but must not enter qrels-backed
        # evaluation or retrieval-pair construction.
        extra_documents = load_embedding_records(embeddings_path)
        extra_doc_latents = load_latent_records(latents_path)
        all_examples.extend(
            make_examples(
                documents=extra_documents,
                queries=[],
                doc_latents=extra_doc_latents,
                query_latents=[],
            )
        )

    init_checkpoint = (
        load_init_checkpoint(args.init_checkpoint)
        if args.init_checkpoint is not None
        else None
    )
    if init_checkpoint is not None:
        vocab = init_checkpoint['vocab']
        validate_init_checkpoint_config(
            checkpoint=init_checkpoint,
            args=args,
            vocab=vocab,
        )
    else:
        vocab = build_vocab(
            all_examples,
            max_vocab=args.max_vocab,
            feature_mode=args.feature_mode,
        )
    write_json(args.output_dir / 'vocab.json', vocab)
    aim_run = make_aim_run(
        args=args,
        run_kind='text_atom_train',
        hparams={
            **vars(args),
            'example_count': len(all_examples),
            'retrieval_pair_count': len(all_retrieval_pairs),
            'listwise_example_count': len(all_listwise_examples),
            'coverage_example_count': len(all_coverage_examples),
            'vocab_size': len(vocab),
        },
    )
    model, training_metrics = train_model(
        examples=all_examples,
        retrieval_pairs=all_retrieval_pairs,
        listwise_examples=all_listwise_examples,
        coverage_examples=all_coverage_examples,
        vocab=vocab,
        args=args,
        output_dir=args.output_dir,
        aim_run=aim_run,
    )

    if args.skip_eval:
        results = {}
        sources: list[str] = []
    else:
        results = {
            dataset: evaluate_dataset(
                dataset=dataset,
                model=model,
                vocab=vocab,
                args=args,
                output_dir=args.output_dir,
            )
            for dataset in args.datasets
        }
        sources = next(iter(results.values()))['ranking_sources']
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'datasets': args.datasets,
        'train_datasets': train_datasets,
        'sources': sources,
        'data_root': str(args.data_root),
        'config': {
            'teacher_run': args.teacher_run,
            'latent_dims': args.latent_dims,
            'student_active_dims': args.student_active_dims,
            'student_doc_active_dims': args.student_doc_active_dims,
            'student_query_active_dims': args.student_query_active_dims,
            'max_vocab': args.max_vocab,
            'max_tokens': args.max_tokens,
            'feature_mode': args.feature_mode,
            'hidden_dim': args.hidden_dim,
            'encoder_mode': args.encoder_mode,
            'transformer_layers': args.transformer_layers,
            'transformer_heads': args.transformer_heads,
            'dropout': args.dropout,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'support_loss_weight': args.support_loss_weight,
            'support_loss_mode': args.support_loss_mode,
            'negative_dims': args.negative_dims,
            'support_ranking_loss_weight': args.support_ranking_loss_weight,
            'support_ranking_negative_dims': (
                args.support_ranking_negative_dims
            ),
            'support_ranking_margin': args.support_ranking_margin,
            'value_loss_weight': args.value_loss_weight,
            'pos_weight': args.pos_weight,
            'retrieval_loss_weight': args.retrieval_loss_weight,
            'retrieval_margin': args.retrieval_margin,
            'retrieval_batch_size': args.retrieval_batch_size,
            'max_retrieval_pairs': args.max_retrieval_pairs,
            'hard_negative_k': args.hard_negative_k,
            'dense_teacher_pairs_per_query': args.dense_teacher_pairs_per_query,
            'dense_teacher_positive_k': args.dense_teacher_positive_k,
            'dense_teacher_negative_k': args.dense_teacher_negative_k,
            'listwise_teacher_loss_weight': args.listwise_teacher_loss_weight,
            'listwise_teacher_positive_k': args.listwise_teacher_positive_k,
            'listwise_teacher_negative_k': args.listwise_teacher_negative_k,
            'listwise_teacher_sae_negative_k': (
                args.listwise_teacher_sae_negative_k
            ),
            'listwise_teacher_batch_size': args.listwise_teacher_batch_size,
            'listwise_teacher_temperature': args.listwise_teacher_temperature,
            'listwise_teacher_negative_margin': (
                args.listwise_teacher_negative_margin
            ),
            'listwise_candidate_budget_loss_weight': (
                args.listwise_candidate_budget_loss_weight
            ),
            'listwise_candidate_budget_top_dims': (
                args.listwise_candidate_budget_top_dims
            ),
            'coverage_teacher_loss_weight': args.coverage_teacher_loss_weight,
            'coverage_teacher_positive_k': args.coverage_teacher_positive_k,
            'coverage_teacher_bm25_negative_k': (
                args.coverage_teacher_bm25_negative_k
            ),
            'coverage_teacher_dense_negative_k': (
                args.coverage_teacher_dense_negative_k
            ),
            'coverage_teacher_sae_negative_k': (
                args.coverage_teacher_sae_negative_k
            ),
            'coverage_teacher_batch_size': args.coverage_teacher_batch_size,
            'coverage_teacher_margin': args.coverage_teacher_margin,
            'soft_topk_recall_loss_weight': (
                args.soft_topk_recall_loss_weight
            ),
            'soft_topk_recall_docs': args.soft_topk_recall_docs,
            'soft_topk_recall_temperature': (
                args.soft_topk_recall_temperature
            ),
            'candidate_budget_loss_weight': (
                args.candidate_budget_loss_weight
            ),
            'candidate_budget_top_dims': args.candidate_budget_top_dims,
            'candidate_budget_margin': args.candidate_budget_margin,
            'asymmetric_active_loss_weight': (
                args.asymmetric_active_loss_weight
            ),
            'asymmetric_query_active_dims': (
                args.asymmetric_query_active_dims
            ),
            'asymmetric_doc_active_dims': args.asymmetric_doc_active_dims,
            'asymmetric_active_margin': args.asymmetric_active_margin,
            'query_active_df_loss_weight': (
                args.query_active_df_loss_weight
            ),
            'query_active_df_top_dims': args.query_active_df_top_dims,
            'candidate_exposure_loss_weight': (
                args.candidate_exposure_loss_weight
            ),
            'candidate_exposure_safe_dense_k': (
                args.candidate_exposure_safe_dense_k
            ),
            'candidate_exposure_query_dims': (
                args.candidate_exposure_query_dims
            ),
            'candidate_exposure_doc_dims': args.candidate_exposure_doc_dims,
            'fanout_loss_weight': args.fanout_loss_weight,
            'focus_taxonomy_json': (
                str(args.focus_taxonomy_json)
                if args.focus_taxonomy_json is not None
                else None
            ),
            'focus_categories': args.focus_categories,
            'focus_example_repeat': args.focus_example_repeat,
            'focus_query_count': focus_query_count,
            'value_scale': args.value_scale,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'bm25_weight': args.bm25_weight,
            'sae_weight': args.sae_weight,
            'student_sae_weight': args.student_sae_weight,
            'student_sae_weight_grid': args.student_sae_weight_grid,
            'extra_distill_embeddings_jsonl': [
                str(path)
                for path in args.extra_distill_embeddings_jsonl
            ],
            'extra_distill_latents_jsonl': [
                str(path)
                for path in args.extra_distill_latents_jsonl
            ],
            'skip_eval': args.skip_eval,
            'top_k': args.top_k,
            'device': args.device,
            'seed': args.seed,
        },
        'training': training_metrics,
        'results': results,
        'means': compute_means(results, sources) if results else {},
    }
    write_json(args.output_dir / 'text_atom_training_matrix.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    if aim_run is not None:
        aim_run['output_dir'] = str(args.output_dir)
        aim_run['final_loss'] = training_metrics.get('final_loss')
        for source, metrics in payload.get('means', {}).items():
            track_aim_metrics(
                aim_run,
                metrics,
                step=args.epochs,
                context={'phase': 'eval', 'source': source},
            )
    close_aim_run(aim_run)
    print(f'wrote text-to-atoms training run -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
