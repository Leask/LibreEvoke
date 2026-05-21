#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from research_sae_common import ensure_dir, parse_vector, read_jsonl, tokenize, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared')
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m70/e2e-deep-smoke'
DEFAULT_DATASETS = ['scifact', 'nfcorpus']


@dataclass(frozen=True)
class DocumentRow:
    dataset: str
    doc_id: str
    text: str
    tokens: tuple[str, ...]
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True)
class QueryRow:
    dataset: str
    query_id: str
    text: str
    tokens: tuple[str, ...]
    qrels: dict[str, float]
    split: str
    embedding: tuple[float, ...] | None = None


@dataclass(frozen=True)
class CandidateExample:
    query_index: int
    doc_indices: tuple[int, ...]
    bm25_scores: tuple[float, ...]
    labels: tuple[float, ...]
    semantic_targets: tuple[float, ...]
    utility_weights: tuple[float, ...]
    row_weight: float
    features: tuple[float, ...]


@dataclass(frozen=True)
class BuildExamplesResult:
    examples: list[CandidateExample]
    diagnostics: dict[str, Any]


class BM25Index:
    def __init__(
        self,
        *,
        documents: Sequence[DocumentRow],
        global_indices: Sequence[int],
        k1: float,
        b: float,
    ) -> None:
        self.documents = list(documents)
        self.global_indices = list(global_indices)
        self.k1 = k1
        self.b = b
        self.doc_lens = np.asarray(
            [max(1, len(row.tokens)) for row in self.documents],
            dtype=np.float32,
        )
        self.avg_doc_len = float(np.mean(self.doc_lens)) if len(self.doc_lens) else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}
        self._build()

    def _build(self) -> None:
        doc_freq: Counter[str] = Counter()
        for local_index, row in enumerate(self.documents):
            counts = Counter(row.tokens)
            for token, count in counts.items():
                self.postings[token].append((local_index, int(count)))
                doc_freq[token] += 1
        total_docs = max(1, len(self.documents))
        for token, freq in doc_freq.items():
            self.idf[token] = math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))

    def score(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(len(self.documents), dtype=np.float32)
        seen = set(query_tokens)
        for token in seen:
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = self.idf.get(token, 0.0)
            for local_index, term_freq in postings:
                doc_len = float(self.doc_lens[local_index])
                denom = term_freq + self.k1 * (
                    1.0 - self.b + self.b * doc_len / self.avg_doc_len
                )
                scores[local_index] += idf * term_freq * (self.k1 + 1.0) / denom
        return scores

    def top_global_indices(
        self,
        query_tokens: Sequence[str],
        *,
        top_k: int,
    ) -> list[tuple[int, float]]:
        scores = self.score(query_tokens)
        if len(scores) == 0:
            return []
        top_k = min(top_k, len(scores))
        if top_k <= 0:
            return []
        local = np.argpartition(-scores, top_k - 1)[:top_k]
        ordered = local[np.argsort(-scores[local])]
        return [
            (self.global_indices[int(index)], float(scores[int(index)]))
            for index in ordered
        ]


class DenseTeacherIndex:
    def __init__(
        self,
        *,
        documents: Sequence[DocumentRow],
        global_indices: Sequence[int],
    ) -> None:
        rows = [
            (index, row.embedding)
            for index, row in zip(global_indices, documents, strict=True)
            if row.embedding
        ]
        self.global_indices = [index for index, _ in rows]
        if rows:
            matrix = np.asarray([embedding for _, embedding in rows], dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            self.matrix = matrix / norms
        else:
            self.matrix = np.zeros((0, 0), dtype=np.float32)

    def top_global_indices(
        self,
        query: QueryRow,
        *,
        top_k: int,
    ) -> list[tuple[int, float]]:
        if top_k <= 0 or self.matrix.size == 0 or not query.embedding:
            return []
        vector = np.asarray(query.embedding, dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm <= 0.0 or vector.shape[0] != self.matrix.shape[1]:
            return []
        scores = self.matrix @ (vector / norm)
        top_k = min(top_k, len(scores))
        local = np.argpartition(-scores, top_k - 1)[:top_k]
        ordered = local[np.argsort(-scores[local])]
        return [
            (self.global_indices[int(index)], float(scores[int(index)]))
            for index in ordered
        ]


class SparseTeacherIndex:
    def __init__(
        self,
        *,
        dataset_root: Path,
        teacher_run: str,
        global_index_by_doc_id: dict[str, int],
    ) -> None:
        teacher_root = dataset_root / teacher_run
        self.doc_postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
        self.query_latents = load_sparse_latents(teacher_root / 'query_latents.jsonl')
        doc_latents = load_sparse_latents(teacher_root / 'doc_latents.jsonl')
        for doc_id, latent in doc_latents.items():
            global_index = global_index_by_doc_id.get(doc_id)
            if global_index is None:
                continue
            for dim, weight in latent.items():
                self.doc_postings[dim].append((global_index, weight))

    def top_global_indices(
        self,
        query: QueryRow,
        *,
        top_k: int,
    ) -> list[tuple[int, float]]:
        if top_k <= 0:
            return []
        query_latent = self.query_latents.get(query.query_id)
        if not query_latent:
            return []
        scores: Counter[int] = Counter()
        for dim, query_weight in query_latent.items():
            for global_index, doc_weight in self.doc_postings.get(dim, []):
                scores[global_index] += query_weight * doc_weight
        if not scores:
            return []
        return sorted(scores.items(), key=lambda row: row[1], reverse=True)[:top_k]


class M70Dataset(
    Dataset[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ],
):
    def __init__(
        self,
        *,
        examples: Sequence[CandidateExample],
        query_token_ids: torch.Tensor,
        doc_token_ids: torch.Tensor,
    ) -> None:
        self.examples = list(examples)
        self.query_token_ids = query_token_ids
        self.doc_token_ids = doc_token_ids

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        row = self.examples[index]
        return (
            self.query_token_ids[row.query_index],
            self.doc_token_ids[list(row.doc_indices)],
            torch.tensor(row.bm25_scores, dtype=torch.float32),
            torch.tensor(row.labels, dtype=torch.float32),
            torch.tensor(row.semantic_targets, dtype=torch.float32),
            torch.tensor(row.utility_weights, dtype=torch.float32),
            torch.tensor(row.row_weight, dtype=torch.float32),
            torch.tensor(row.features, dtype=torch.float32),
        )


def m70_collate(
    rows: Sequence[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    query_ids = torch.stack([row[0] for row in rows])
    max_candidates = max(row[1].shape[0] for row in rows)
    utility_weights = torch.zeros((len(rows), max_candidates), dtype=torch.float32)
    row_weights = torch.stack([row[6] for row in rows])
    features = torch.stack([row[7] for row in rows])
    token_count = rows[0][1].shape[1]
    doc_ids = torch.zeros(
        (len(rows), max_candidates, token_count),
        dtype=torch.long,
    )
    bm25_scores = torch.zeros((len(rows), max_candidates), dtype=torch.float32)
    labels = torch.zeros((len(rows), max_candidates), dtype=torch.float32)
    semantic_targets = torch.zeros((len(rows), max_candidates), dtype=torch.float32)
    mask = torch.zeros((len(rows), max_candidates), dtype=torch.bool)
    for index, row in enumerate(rows):
        _, doc_row, bm25_row, label_row, semantic_row, weight_row, _, _ = row
        count = doc_row.shape[0]
        doc_ids[index, :count] = doc_row
        bm25_scores[index, :count] = bm25_row
        labels[index, :count] = label_row
        semantic_targets[index, :count] = semantic_row
        utility_weights[index, :count] = weight_row
        mask[index, :count] = True
    return (
        query_ids,
        doc_ids,
        bm25_scores,
        labels,
        semantic_targets,
        utility_weights,
        row_weights,
        features,
        mask,
    )


class DeepTextAtomEncoder(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        token_dim: int,
        hidden_dim: int,
        latent_dims: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, token_dim, padding_idx=0)
        pooled_dim = token_dim * 2 + 1
        self.query_net = self._make_tower(
            input_dim=pooled_dim,
            hidden_dim=hidden_dim,
            latent_dims=latent_dims,
            dropout=dropout,
        )
        self.doc_net = self._make_tower(
            input_dim=pooled_dim,
            hidden_dim=hidden_dim,
            latent_dims=latent_dims,
            dropout=dropout,
        )
        self.gate_net = nn.Sequential(
            nn.Linear(pooled_dim + 4, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    @staticmethod
    def _make_tower(
        *,
        input_dim: int,
        hidden_dim: int,
        latent_dims: int,
        dropout: float,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dims),
        )

    def pooled_features(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = token_ids.ne(0)
        embedded = self.embedding(token_ids)
        raw_lengths = mask.sum(dim=1)
        lengths = raw_lengths.clamp(min=1).to(embedded.dtype)
        mean = (embedded * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
        masked = embedded.masked_fill(~mask.unsqueeze(-1), -1.0e4)
        max_values = masked.max(dim=1).values
        max_values = torch.where(
            raw_lengths.unsqueeze(-1) > 0,
            max_values,
            torch.zeros_like(max_values),
        )
        log_len = torch.log1p(lengths).unsqueeze(-1) / 6.0
        return torch.cat([mean, max_values, log_len], dim=1)

    @staticmethod
    def sparse_topk(
        logits: torch.Tensor,
        *,
        active_dims: int,
        temperature: float,
        hard: bool,
    ) -> torch.Tensor:
        active_dims = min(active_dims, logits.shape[-1])
        if active_dims <= 0:
            raise ValueError('active_dims must be positive.')
        values = F.softplus(logits)
        if hard:
            indices = logits.topk(active_dims, dim=-1).indices
            mask = torch.zeros_like(logits)
            mask.scatter_(dim=-1, index=indices, value=1.0)
        else:
            soft = torch.softmax(logits / max(temperature, 1.0e-6), dim=-1)
            soft = torch.clamp(soft * active_dims, min=0.0, max=1.0)
            indices = logits.topk(active_dims, dim=-1).indices
            hard_mask = torch.zeros_like(logits)
            hard_mask.scatter_(dim=-1, index=indices, value=1.0)
            mask = hard_mask + soft - soft.detach()
        sparse = values * mask
        norm = torch.linalg.vector_norm(sparse, ord=2, dim=-1, keepdim=True)
        return sparse / norm.clamp(min=1.0e-6)

    def encode_query(
        self,
        token_ids: torch.Tensor,
        *,
        active_dims: int,
        temperature: float,
        hard: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.pooled_features(token_ids)
        logits = self.query_net(features)
        return (
            self.sparse_topk(
                logits,
                active_dims=active_dims,
                temperature=temperature,
                hard=hard,
            ),
            features,
        )

    def encode_doc(
        self,
        token_ids: torch.Tensor,
        *,
        active_dims: int,
        temperature: float,
        hard: bool,
    ) -> torch.Tensor:
        features = self.pooled_features(token_ids)
        logits = self.doc_net(features)
        return self.sparse_topk(
            logits,
            active_dims=active_dims,
            temperature=temperature,
            hard=hard,
        )

    def query_scales(
        self,
        query_features: torch.Tensor,
        runtime_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.gate_net(torch.cat([query_features, runtime_features], dim=1))
        bm25_scale = 0.50 + 1.50 * torch.sigmoid(raw[:, 0])
        sae_scale = 0.05 + 1.75 * torch.sigmoid(raw[:, 1])
        return bm25_scale, sae_scale


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M70 end-to-end BM25+SAE text-to-atoms trainer.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--seed', type=int, default=70)
    parser.add_argument('--max-docs-per-dataset', type=int, default=3000)
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=120)
    parser.add_argument('--max-eval-queries-per-dataset', type=int, default=80)
    parser.add_argument('--train-fraction', type=float, default=0.70)
    parser.add_argument('--max-vocab', type=int, default=60000)
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--latent-dims', type=int, default=512)
    parser.add_argument('--query-active-dims', type=int, default=16)
    parser.add_argument('--doc-active-dims', type=int, default=32)
    parser.add_argument('--token-dim', type=int, default=128)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--semantic-pretrain-epochs', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--dense-candidate-k', type=int, default=40)
    parser.add_argument('--teacher-candidate-k', type=int, default=40)
    parser.add_argument('--max-candidates', type=int, default=96)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--eval-top-k', type=int, default=100)
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--temperature', type=float, default=0.20)
    parser.add_argument('--listwise-temperature', type=float, default=0.20)
    parser.add_argument('--pairwise-weight', type=float, default=0.50)
    parser.add_argument('--semantic-coverage-weight', type=float, default=0.75)
    parser.add_argument('--semantic-coverage-margin', type=float, default=0.15)
    parser.add_argument('--semantic-teacher-weight', type=float, default=0.35)
    parser.add_argument('--semantic-neighborhood-weight', type=float, default=0.0)
    parser.add_argument(
        '--semantic-neighborhood-gate',
        choices=['none', 'low_bm25'],
        default='none',
    )
    parser.add_argument('--semantic-negative-threshold', type=float, default=0.05)
    parser.add_argument('--semantic-positive-threshold', type=float, default=0.15)
    parser.add_argument('--semantic-pretrain-pairwise-weight', type=float)
    parser.add_argument('--semantic-pretrain-coverage-weight', type=float)
    parser.add_argument('--semantic-pretrain-teacher-weight', type=float)
    parser.add_argument('--semantic-pretrain-neighborhood-weight', type=float)
    parser.add_argument('--semantic-pretrain-cost-weight', type=float)
    parser.add_argument('--teacher-residual-weight', type=float, default=0.0)
    parser.add_argument(
        '--teacher-residual-gate',
        choices=['none', 'low_bm25', 'low_bm25_or_broad', 'semantic_or_broad'],
        default='low_bm25',
    )
    parser.add_argument('--teacher-residual-min-target', type=float, default=0.10)
    parser.add_argument('--dense-soft-label-weight', type=float, default=0.35)
    parser.add_argument('--sae-soft-label-weight', type=float, default=0.45)
    parser.add_argument('--source-utility-weight', type=float, default=0.0)
    parser.add_argument('--source-utility-max-weight', type=float, default=3.0)
    parser.add_argument(
        '--source-utility-loss-mode',
        choices=['coverage_only', 'ranking_and_coverage'],
        default='coverage_only',
    )
    parser.add_argument('--source-utility-row-weight', type=float, default=0.0)
    parser.add_argument('--source-utility-row-max-weight', type=float, default=4.0)
    parser.add_argument(
        '--source-utility-row-mode',
        choices=[
            'none',
            'extra_positive_any',
            'extra_positive_log_count',
            'extra_positive_fraction',
        ],
        default='none',
    )
    parser.add_argument(
        '--candidate-curriculum',
        choices=['none', 'teacher_extra_positive'],
        default='none',
    )
    parser.add_argument(
        '--candidate-curriculum-min-extra-positives',
        type=int,
        default=1,
    )
    parser.add_argument('--complementarity-weight', type=float, default=0.30)
    parser.add_argument('--cost-weight', type=float, default=0.005)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--diagnostics-only', action='store_true')
    return parser.parse_args()


def stable_fraction(*, seed: int, value: str) -> float:
    digest = hashlib.sha1(f'{seed}:{value}'.encode('utf-8')).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def git_commit() -> str:
    env_value = os.environ.get('M70_GIT_COMMIT', '').strip()
    if env_value:
        return env_value
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def choose_device(value: str) -> torch.device:
    if value != 'auto':
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows: dict[str, dict[str, float]] = {}
    for query_id, values in payload.items():
        if isinstance(values, dict):
            rows[str(query_id)] = {
                str(doc_id): float(score)
                for doc_id, score in values.items()
                if float(score) > 0.0
            }
        else:
            rows[str(query_id)] = {str(doc_id): 1.0 for doc_id in values}
    return rows


def read_text_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for row in read_jsonl(path):
        row_id = row.get('id', row.get('record_id'))
        if row_id is None:
            continue
        rows.append(
            {
                'id': str(row_id),
                'text': str(row.get('text') or ''),
                'embedding': parse_vector(row.get('embedding')),
            }
        )
    return rows


def load_sparse_latents(path: Path) -> dict[str, dict[int, float]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[int, float]] = {}
    for row in read_jsonl(path):
        record_id = row.get('id', row.get('record_id'))
        if record_id is None:
            continue
        dims = [int(value) for value in row.get('dimensions') or []]
        weights = [float(value) for value in row.get('weights') or []]
        rows[str(record_id)] = {
            dim: weight
            for dim, weight in zip(dims, weights, strict=False)
            if weight != 0.0
        }
    return rows


def load_dataset_rows(
    *,
    root: Path,
    dataset: str,
    args: argparse.Namespace,
) -> tuple[list[DocumentRow], list[QueryRow]]:
    dataset_root = root / dataset
    doc_rows = read_text_rows(dataset_root / 'documents.jsonl')
    query_rows = read_text_rows(dataset_root / 'queries.jsonl')
    qrels = load_qrels(dataset_root / 'quality_qrels.json')
    rng = random.Random(args.seed + stable_int(dataset))
    rng.shuffle(doc_rows)
    if args.max_docs_per_dataset > 0:
        doc_rows = doc_rows[: args.max_docs_per_dataset]
    allowed_docs = {row['id'] for row in doc_rows}
    documents = [
        DocumentRow(
            dataset=dataset,
            doc_id=row['id'],
            text=row['text'],
            tokens=tuple(tokenize(row['text'])),
            embedding=tuple(row['embedding']) if row['embedding'] else None,
        )
        for row in doc_rows
    ]
    queries: list[QueryRow] = []
    for row in query_rows:
        relevant = {
            doc_id: score
            for doc_id, score in qrels.get(row['id'], {}).items()
            if doc_id in allowed_docs and score > 0.0
        }
        if not relevant:
            continue
        split = (
            'train'
            if stable_fraction(seed=args.seed, value=f'{dataset}:{row["id"]}')
            < args.train_fraction
            else 'eval'
        )
        queries.append(
            QueryRow(
                dataset=dataset,
                query_id=row['id'],
                text=row['text'],
                tokens=tuple(tokenize(row['text'])),
                qrels=relevant,
                split=split,
                embedding=tuple(row['embedding']) if row['embedding'] else None,
            )
        )
    queries = cap_queries_by_split(
        queries,
        train_cap=args.max_train_queries_per_dataset,
        eval_cap=args.max_eval_queries_per_dataset,
        seed=args.seed + stable_int(dataset) * 17,
    )
    return documents, queries


def stable_int(value: str) -> int:
    digest = hashlib.sha1(value.encode('utf-8')).hexdigest()
    return int(digest[:8], 16)


def cap_queries_by_split(
    queries: Sequence[QueryRow],
    *,
    train_cap: int,
    eval_cap: int,
    seed: int,
) -> list[QueryRow]:
    rng = random.Random(seed)
    train_rows = [row for row in queries if row.split == 'train']
    eval_rows = [row for row in queries if row.split == 'eval']
    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)
    if train_cap > 0:
        train_rows = train_rows[:train_cap]
    if eval_cap > 0:
        eval_rows = eval_rows[:eval_cap]
    return sorted(train_rows + eval_rows, key=lambda row: (row.dataset, row.split, row.query_id))


def build_vocab(
    *,
    documents: Sequence[DocumentRow],
    queries: Sequence[QueryRow],
    max_vocab: int,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in documents:
        counts.update(row.tokens)
    for row in queries:
        counts.update(row.tokens)
    vocab = {'<pad>': 0, '<unk>': 1}
    for token, _ in counts.most_common(max(0, max_vocab - len(vocab))):
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_tokens(
    tokens: Sequence[str],
    *,
    vocab: dict[str, int],
    max_tokens: int,
) -> list[int]:
    ids = [vocab.get(token, 1) for token in tokens[:max_tokens]]
    if len(ids) < max_tokens:
        ids.extend([0] * (max_tokens - len(ids)))
    return ids


def normalize_scores(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    max_value = max(values)
    if max_value <= 0.0:
        return [0.0 for _ in values]
    return [float(value) / max_value for value in values]


def bm25_concentration(scores: Sequence[float]) -> float:
    positives = sorted((score for score in scores if score > 0.0), reverse=True)
    if not positives:
        return 0.0
    return positives[0] / max(1.0e-6, sum(positives[:10]))


def accumulate_source_utility(
    bucket: Counter[str],
    *,
    qrel_set: set[int],
    bm25_set: set[int],
    dense_set: set[int],
    sae_set: set[int],
) -> None:
    teacher_union = dense_set | sae_set
    union = bm25_set | teacher_union
    sources = {
        'bm25': bm25_set,
        'dense_teacher': dense_set,
        'sae_teacher': sae_set,
        'teacher_union': teacher_union,
        'candidate_union': union,
    }
    bucket['queries'] += 1
    bucket['qrel_total'] += len(qrel_set)
    for source, doc_set in sources.items():
        hits = doc_set & qrel_set
        extra_hits = hits - bm25_set
        bucket[f'{source}_candidates'] += len(doc_set)
        bucket[f'{source}_qrel_hits'] += len(hits)
        bucket[f'{source}_extra_hits_over_bm25'] += len(extra_hits)
        if hits:
            bucket[f'{source}_queries_with_qrel_hit'] += 1
        if extra_hits:
            bucket[f'{source}_queries_with_extra_hit'] += 1


def source_utility_summary(bucket: Counter[str]) -> dict[str, Any]:
    queries = int(bucket.get('queries', 0))
    qrel_total = int(bucket.get('qrel_total', 0))
    summary: dict[str, Any] = {
        'queries': queries,
        'qrel_total': qrel_total,
        'sources': {},
    }
    for source in [
        'bm25',
        'dense_teacher',
        'sae_teacher',
        'teacher_union',
        'candidate_union',
    ]:
        qrel_hits = int(bucket.get(f'{source}_qrel_hits', 0))
        extra_hits = int(bucket.get(f'{source}_extra_hits_over_bm25', 0))
        summary['sources'][source] = {
            'candidate_mean': (
                float(bucket.get(f'{source}_candidates', 0)) / queries
                if queries
                else 0.0
            ),
            'qrel_hits': qrel_hits,
            'qrel_recall': qrel_hits / qrel_total if qrel_total else 0.0,
            'extra_hits_over_bm25': extra_hits,
            'extra_recall_over_bm25': (
                extra_hits / qrel_total if qrel_total else 0.0
            ),
            'queries_with_qrel_hit': int(
                bucket.get(f'{source}_queries_with_qrel_hit', 0),
            ),
            'queries_with_extra_hit': int(
                bucket.get(f'{source}_queries_with_extra_hit', 0),
            ),
        }
    return summary


def source_utility_payload(
    *,
    global_bucket: Counter[str],
    family_buckets: dict[str, Counter[str]],
) -> dict[str, Any]:
    return {
        'global': source_utility_summary(global_bucket),
        'families': {
            family: source_utility_summary(bucket)
            for family, bucket in sorted(family_buckets.items())
        },
    }


def source_utility_row_weight(
    *,
    teacher_extra_hits: int,
    qrel_count: int,
    args: argparse.Namespace,
) -> float:
    if args.source_utility_row_weight <= 0.0:
        return 1.0
    if args.source_utility_row_mode == 'none' or teacher_extra_hits <= 0:
        return 1.0
    if args.source_utility_row_mode == 'extra_positive_any':
        signal = 1.0
    elif args.source_utility_row_mode == 'extra_positive_log_count':
        signal = math.log1p(float(teacher_extra_hits))
    elif args.source_utility_row_mode == 'extra_positive_fraction':
        signal = teacher_extra_hits / max(1.0, float(qrel_count))
    else:
        raise ValueError(
            f'Unsupported source utility row mode: {args.source_utility_row_mode}',
        )
    weight = 1.0 + args.source_utility_row_weight * signal
    return min(float(weight), float(args.source_utility_row_max_weight))


def build_examples(
    *,
    queries: Sequence[QueryRow],
    doc_global_by_id: dict[tuple[str, str], int],
    doc_id_by_index: Sequence[str],
    bm25_by_dataset: dict[str, BM25Index],
    dense_by_dataset: dict[str, DenseTeacherIndex],
    teacher_by_dataset: dict[str, SparseTeacherIndex],
    doc_dataset: Sequence[str],
    args: argparse.Namespace,
) -> BuildExamplesResult:
    examples: list[CandidateExample] = []
    source_counter: Counter[str] = Counter()
    positive_counter: Counter[str] = Counter()
    curriculum_counter: Counter[str] = Counter()
    source_utility: Counter[str] = Counter()
    family_source_utility: dict[str, Counter[str]] = defaultdict(Counter)
    candidate_counts = []
    all_docs_by_dataset: dict[str, list[int]] = defaultdict(list)
    for index, dataset in enumerate(doc_dataset):
        all_docs_by_dataset[dataset].append(index)
    rng = random.Random(args.seed * 1009)
    query_index_by_key = {
        (row.dataset, row.query_id): index
        for index, row in enumerate(queries)
    }
    for query in queries:
        bm25_index = bm25_by_dataset[query.dataset]
        bm25_top = bm25_index.top_global_indices(
            query.tokens,
            top_k=args.candidate_k,
        )
        selected: list[int] = []
        bm25_scores: dict[int, float] = {}
        dense_scores: dict[int, float] = {}
        teacher_scores: dict[int, float] = {}
        bm25_set: set[int] = {doc_index for doc_index, _ in bm25_top}
        dense_set: set[int] = set()
        sae_set: set[int] = set()
        qrel_doc_indices = []
        for doc_id in query.qrels:
            doc_index = doc_global_by_id.get((query.dataset, doc_id))
            if doc_index is not None:
                qrel_doc_indices.append(doc_index)
        qrel_set = set(qrel_doc_indices)
        for doc_index in qrel_doc_indices:
            selected.append(doc_index)
            source_counter['qrel_positive'] += 1
        for doc_index, score in bm25_top:
            selected.append(doc_index)
            bm25_scores[doc_index] = score
            source_counter['bm25'] += 1
        for doc_index, score in dense_by_dataset[query.dataset].top_global_indices(
            query,
            top_k=args.dense_candidate_k,
        ):
            selected.append(doc_index)
            dense_set.add(doc_index)
            dense_scores[doc_index] = max(dense_scores.get(doc_index, 0.0), score)
            source_counter['dense_teacher'] += 1
        for doc_index, score in teacher_by_dataset[query.dataset].top_global_indices(
            query,
            top_k=args.teacher_candidate_k,
        ):
            selected.append(doc_index)
            sae_set.add(doc_index)
            teacher_scores[doc_index] = max(teacher_scores.get(doc_index, 0.0), score)
            source_counter['sae_teacher'] += 1
        raw_bm25_top_scores = [score for _, score in bm25_top]
        accumulate_source_utility(
            source_utility,
            qrel_set=qrel_set,
            bm25_set=bm25_set,
            dense_set=dense_set,
            sae_set=sae_set,
        )
        for family in query_families(
            query=query,
            bm25_scores=raw_bm25_top_scores,
        ):
            accumulate_source_utility(
                family_source_utility[family],
                qrel_set=qrel_set,
                bm25_set=bm25_set,
                dense_set=dense_set,
                sae_set=sae_set,
            )
        teacher_extra_hits = len(((dense_set | sae_set) - bm25_set) & qrel_set)
        row_weight = source_utility_row_weight(
            teacher_extra_hits=teacher_extra_hits,
            qrel_count=len(qrel_set),
            args=args,
        )
        curriculum_counter['queries_considered'] += 1
        if args.candidate_curriculum == 'teacher_extra_positive':
            if teacher_extra_hits < args.candidate_curriculum_min_extra_positives:
                curriculum_counter['queries_skipped'] += 1
                continue
            curriculum_counter['queries_kept_teacher_extra_positive'] += 1
        selected = stable_unique(selected)
        filler_pool = all_docs_by_dataset[query.dataset]
        candidate_limit = max(args.max_candidates, len(qrel_doc_indices))
        while len(selected) < candidate_limit and filler_pool:
            selected.append(rng.choice(filler_pool))
            source_counter['random_fill'] += 1
            selected = stable_unique(selected)
        selected = selected[:candidate_limit]
        if not selected:
            continue
        raw_bm25 = [bm25_scores.get(index, 0.0) for index in selected]
        norm_bm25 = normalize_scores(raw_bm25)
        norm_dense = normalize_scores([
            max(0.0, dense_scores.get(index, 0.0))
            for index in selected
        ])
        norm_teacher = normalize_scores([
            max(0.0, teacher_scores.get(index, 0.0))
            for index in selected
        ])
        labels = [
            float(query.qrels.get(doc_id_by_index[index], 0.0))
            for index in selected
        ]
        teacher_union_set = dense_set | sae_set
        utility_weights = []
        for doc_index, label in zip(selected, labels, strict=True):
            weight = 1.0
            if (
                args.source_utility_weight > 0.0
                and label > 0.0
                and doc_index in teacher_union_set
                and doc_index not in bm25_set
            ):
                weight += args.source_utility_weight
            utility_weights.append(min(weight, args.source_utility_max_weight))
        semantic_targets = [
            max(
                1.0 if label > 0.0 else 0.0,
                args.dense_soft_label_weight * dense_score,
                args.sae_soft_label_weight * teacher_score,
            )
            for label, dense_score, teacher_score in zip(
                labels,
                norm_dense,
                norm_teacher,
                strict=True,
            )
        ]
        if max(labels, default=0.0) <= 0.0:
            curriculum_counter['queries_skipped_without_positive_label'] += 1
            continue
        curriculum_counter['queries_kept'] += 1
        positive_counter['qrel_total'] += len(qrel_doc_indices)
        positive_counter['qrel_in_pool'] += sum(1 for value in labels if value > 0.0)
        positive_counter['source_utility_weighted_positives'] += sum(
            1 for label, weight in zip(labels, utility_weights, strict=True)
            if label > 0.0 and weight > 1.0
        )
        positive_counter['source_utility_weight_sum_x1000'] += int(
            round(sum(utility_weights) * 1000.0),
        )
        positive_counter['source_utility_weight_count'] += len(utility_weights)
        positive_counter['source_utility_row_weight_sum_x1000'] += int(
            round(row_weight * 1000.0),
        )
        positive_counter['source_utility_row_weight_count'] += 1
        if row_weight > 1.0:
            positive_counter['source_utility_row_weighted_queries'] += 1
        candidate_counts.append(len(selected))
        concentration = bm25_concentration(raw_bm25)
        features = (
            min(1.0, len(query.tokens) / 32.0),
            concentration,
            float(sum(1 for value in norm_bm25 if value > 0.0)) / max(1, len(norm_bm25)),
            float(len(query.qrels)) / 32.0,
        )
        query_index = query_index_by_key[(query.dataset, query.query_id)]
        examples.append(
            CandidateExample(
                query_index=query_index,
                doc_indices=tuple(selected),
                bm25_scores=tuple(norm_bm25),
                labels=tuple(labels),
                semantic_targets=tuple(semantic_targets),
                utility_weights=tuple(utility_weights),
                row_weight=row_weight,
                features=features,
            )
        )
    diagnostics = {
        'examples': len(examples),
        'candidate_count_mean': (
            sum(candidate_counts) / len(candidate_counts)
            if candidate_counts
            else 0.0
        ),
        'candidate_source_additions': dict(source_counter),
        'candidate_source_utility': source_utility_payload(
            global_bucket=source_utility,
            family_buckets=family_source_utility,
        ),
        'candidate_curriculum': dict(curriculum_counter),
        'source_utility_weighted_positives': int(
            positive_counter['source_utility_weighted_positives'],
        ),
        'source_utility_weight_mean': (
            positive_counter['source_utility_weight_sum_x1000']
            / max(1, positive_counter['source_utility_weight_count'])
            / 1000.0
        ),
        'source_utility_row_weighted_queries': int(
            positive_counter['source_utility_row_weighted_queries'],
        ),
        'source_utility_row_weight_mean': (
            positive_counter['source_utility_row_weight_sum_x1000']
            / max(1, positive_counter['source_utility_row_weight_count'])
            / 1000.0
        ),
        'qrel_positive_total': int(positive_counter['qrel_total']),
        'qrel_positive_in_pool': int(positive_counter['qrel_in_pool']),
    }
    return BuildExamplesResult(examples=examples, diagnostics=diagnostics)

def stable_unique(values: Iterable[int]) -> list[int]:
    seen: set[int] = set()
    rows: list[int] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        rows.append(value)
    return rows


def weighted_tensor_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_tensor(0.0)
    return (values * weights).sum() / weights.sum().clamp(min=1.0e-6)


def listwise_target(
    labels: torch.Tensor,
    bm25_scores: torch.Tensor,
    semantic_targets: torch.Tensor,
    utility_weights: torch.Tensor,
    features: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    complement = 1.0 + torch.clamp(1.0 - bm25_scores, min=0.0, max=1.0)
    qrel_target = labels * complement * utility_weights * mask.to(labels.dtype)
    return qrel_target, labels.new_tensor(0.0)


def teacher_residual_gate(
    *,
    features: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode == 'none':
        return torch.ones(features.shape[0], dtype=features.dtype, device=features.device)
    if mode == 'low_bm25':
        concentration = features[:, 1]
        return (1.0 - concentration).clamp(min=0.0, max=1.0)
    if mode == 'low_bm25_or_broad':
        concentration = features[:, 1]
        broadness = features[:, 3].clamp(min=0.0, max=1.0)
        return torch.maximum((1.0 - concentration).clamp(min=0.0), broadness)
    if mode == 'semantic_or_broad':
        concentration = features[:, 1]
        broadness = features[:, 3].clamp(min=0.0, max=1.0)
        semantic = (concentration <= 0.15).to(features.dtype)
        return torch.maximum(semantic, broadness)
    raise ValueError(f'Unsupported teacher residual gate: {mode}')


def listwise_target_with_residual(
    *,
    labels: torch.Tensor,
    bm25_scores: torch.Tensor,
    semantic_targets: torch.Tensor,
    utility_weights: torch.Tensor,
    features: torch.Tensor,
    mask: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    target, residual_mass = listwise_target(
        labels,
        bm25_scores,
        semantic_targets,
        utility_weights,
        features,
        mask,
    )
    if args.teacher_residual_weight <= 0.0:
        denom = target.sum(dim=1, keepdim=True).clamp(min=1.0e-6)
        return target / denom, residual_mass
    teacher_only = (semantic_targets - labels.clamp(min=0.0, max=1.0)).clamp(min=0.0)
    teacher_only = torch.where(
        teacher_only >= args.teacher_residual_min_target,
        teacher_only,
        torch.zeros_like(teacher_only),
    )
    teacher_only = teacher_only * (1.0 - bm25_scores).clamp(min=0.0, max=1.0)
    row_gate = teacher_residual_gate(
        features=features,
        mode=args.teacher_residual_gate,
    )
    residual = (
        args.teacher_residual_weight
        * row_gate[:, None]
        * teacher_only
        * mask.to(teacher_only.dtype)
    )
    target = target + residual
    residual_mass = residual.sum(dim=1).mean()
    denom = target.sum(dim=1, keepdim=True).clamp(min=1.0e-6)
    return target / denom, residual_mass


def pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    utility_weights: torch.Tensor,
    example_weights: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    losses = []
    loss_weights = []
    for row_scores, row_labels, row_weights, row_example_weight, row_mask in zip(
        scores,
        labels,
        utility_weights,
        example_weights,
        mask,
        strict=True,
    ):
        row_scores = row_scores[row_mask]
        row_labels = row_labels[row_mask]
        row_weights = row_weights[row_mask]
        pos = row_scores[row_labels > 0.0]
        pos_weights = row_weights[row_labels > 0.0]
        neg = row_scores[row_labels <= 0.0]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        top_neg = neg.topk(min(16, neg.numel())).values
        row_loss = F.softplus(0.25 - pos[:, None] + top_neg[None, :])
        losses.append((row_loss.mean(dim=1) * pos_weights).mean())
        loss_weights.append(row_example_weight)
    if not losses:
        return scores.new_tensor(0.0)
    return weighted_tensor_mean(torch.stack(losses), torch.stack(loss_weights))


def semantic_coverage_loss(
    *,
    sae_scores: torch.Tensor,
    labels: torch.Tensor,
    semantic_targets: torch.Tensor,
    bm25_scores: torch.Tensor,
    utility_weights: torch.Tensor,
    example_weights: torch.Tensor,
    mask: torch.Tensor,
    margin: float,
    negative_threshold: float,
) -> torch.Tensor:
    losses = []
    loss_weights = []
    for (
        row_scores,
        row_labels,
        row_semantic,
        row_bm25,
        row_weights,
        row_example_weight,
        row_mask,
    ) in zip(
        sae_scores,
        labels,
        semantic_targets,
        bm25_scores,
        utility_weights,
        example_weights,
        mask,
        strict=True,
    ):
        row_scores = row_scores[row_mask]
        row_labels = row_labels[row_mask]
        row_semantic = row_semantic[row_mask]
        row_bm25 = row_bm25[row_mask]
        row_weights = row_weights[row_mask]
        pos_mask = row_labels > 0.0
        neg_mask = (~pos_mask) & (row_semantic <= negative_threshold)
        pos = row_scores[pos_mask]
        neg = row_scores[neg_mask]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        pos_bm25 = row_bm25[pos_mask]
        # Force SAE to cover positives that BM25 does not already explain.
        # This is the anti-collapse term missing from the first M70 run.
        semantic_weight = 1.0 + torch.clamp(1.0 - pos_bm25, min=0.0, max=1.0)
        semantic_weight = semantic_weight * row_weights[pos_mask]
        hard_neg = neg.topk(min(24, neg.numel())).values
        row_loss = F.softplus(margin - pos[:, None] + hard_neg[None, :])
        losses.append((row_loss.mean(dim=1) * semantic_weight).mean())
        loss_weights.append(row_example_weight)
    if not losses:
        return sae_scores.new_tensor(0.0)
    return weighted_tensor_mean(torch.stack(losses), torch.stack(loss_weights))


def semantic_teacher_loss(
    *,
    sae_scores: torch.Tensor,
    semantic_targets: torch.Tensor,
    example_weights: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    target = semantic_targets * mask.to(semantic_targets.dtype)
    valid = target.sum(dim=1) > 0.0
    if not bool(valid.any()):
        return sae_scores.new_tensor(0.0)
    target = target[valid]
    row_mask = mask[valid]
    scores = sae_scores[valid].masked_fill(~row_mask, -1.0e4)
    distribution = target / target.sum(dim=1, keepdim=True).clamp(min=1.0e-6)
    log_probs = F.log_softmax(scores / temperature, dim=1)
    row_losses = -(distribution * log_probs).sum(dim=1)
    return weighted_tensor_mean(row_losses, example_weights[valid])


def semantic_neighborhood_loss(
    *,
    sae_scores: torch.Tensor,
    semantic_targets: torch.Tensor,
    mask: torch.Tensor,
    row_weights: torch.Tensor,
    example_weights: torch.Tensor,
    positive_threshold: float,
    negative_threshold: float,
    margin: float,
) -> torch.Tensor:
    losses = []
    loss_weights = []
    for row_scores, row_targets, row_mask, row_weight, row_example_weight in zip(
        sae_scores,
        semantic_targets,
        mask,
        row_weights,
        example_weights,
        strict=True,
    ):
        row_scores = row_scores[row_mask]
        row_targets = row_targets[row_mask]
        pos_mask = row_targets >= positive_threshold
        neg_mask = row_targets <= negative_threshold
        pos = row_scores[pos_mask]
        neg = row_scores[neg_mask]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        positive_weights = row_targets[pos_mask].clamp(min=positive_threshold)
        hard_neg = neg.topk(min(24, neg.numel())).values
        row_loss = F.softplus(margin - pos[:, None] + hard_neg[None, :])
        losses.append((row_loss.mean(dim=1) * positive_weights).mean() * row_weight)
        loss_weights.append(row_example_weight)
    if not losses:
        return sae_scores.new_tensor(0.0)
    return weighted_tensor_mean(torch.stack(losses), torch.stack(loss_weights))


def semantic_neighborhood_row_weights(
    *,
    features: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode == 'none':
        return torch.ones(features.shape[0], dtype=features.dtype, device=features.device)
    if mode == 'low_bm25':
        concentration = features[:, 1]
        return (0.1 + 0.9 * (1.0 - concentration)).clamp(min=0.1, max=1.0)
    raise ValueError(f'Unsupported semantic neighborhood gate: {mode}')


def optional_stage_weight(
    args: argparse.Namespace,
    *,
    name: str,
    fallback: float,
) -> float:
    value = getattr(args, name)
    return fallback if value is None else value


def train_epoch(
    *,
    model: DeepTextAtomEncoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
    stage: str,
) -> dict[str, float]:
    model.train()
    totals: Counter[str] = Counter()
    batches = 0
    for (
        query_ids,
        doc_ids,
        bm25_scores,
        labels,
        semantic_targets,
        utility_weights,
        row_weights,
        features,
        mask,
    ) in loader:
        query_ids = query_ids.to(device)
        doc_ids = doc_ids.to(device)
        bm25_scores = bm25_scores.to(device)
        labels = labels.to(device)
        semantic_targets = semantic_targets.to(device)
        utility_weights = utility_weights.to(device)
        row_weights = row_weights.to(device)
        features = features.to(device)
        mask = mask.to(device)
        ranking_utility_weights = utility_weights
        if args.source_utility_loss_mode == 'coverage_only':
            ranking_utility_weights = torch.ones_like(utility_weights)
        batch, candidates, tokens = doc_ids.shape
        query_atoms, query_features = model.encode_query(
            query_ids,
            active_dims=args.query_active_dims,
            temperature=args.temperature,
            hard=False,
        )
        doc_atoms = model.encode_doc(
            doc_ids.reshape(batch * candidates, tokens),
            active_dims=args.doc_active_dims,
            temperature=args.temperature,
            hard=False,
        ).reshape(batch, candidates, -1)
        sae_scores = torch.einsum('bd,bcd->bc', query_atoms, doc_atoms)
        coverage_loss = semantic_coverage_loss(
            sae_scores=sae_scores,
            labels=labels,
            semantic_targets=semantic_targets,
            bm25_scores=bm25_scores,
            utility_weights=utility_weights,
            example_weights=row_weights,
            mask=mask,
            margin=args.semantic_coverage_margin,
            negative_threshold=args.semantic_negative_threshold,
        )
        teacher_loss = semantic_teacher_loss(
            sae_scores=sae_scores,
            semantic_targets=semantic_targets,
            example_weights=row_weights,
            mask=mask,
            temperature=args.listwise_temperature,
        )
        neighborhood_loss = semantic_neighborhood_loss(
            sae_scores=sae_scores,
            semantic_targets=semantic_targets,
            mask=mask,
            row_weights=semantic_neighborhood_row_weights(
                features=features,
                mode=args.semantic_neighborhood_gate,
            ),
            example_weights=row_weights,
            positive_threshold=args.semantic_positive_threshold,
            negative_threshold=args.semantic_negative_threshold,
            margin=args.semantic_coverage_margin,
        )
        cost_loss = query_atoms.abs().mean() + doc_atoms.abs().mean()
        if stage == 'semantic_pretrain':
            pairwise_weight = optional_stage_weight(
                args,
                name='semantic_pretrain_pairwise_weight',
                fallback=args.pairwise_weight,
            )
            coverage_weight = optional_stage_weight(
                args,
                name='semantic_pretrain_coverage_weight',
                fallback=args.semantic_coverage_weight,
            )
            teacher_weight = optional_stage_weight(
                args,
                name='semantic_pretrain_teacher_weight',
                fallback=args.semantic_teacher_weight,
            )
            neighborhood_weight = optional_stage_weight(
                args,
                name='semantic_pretrain_neighborhood_weight',
                fallback=args.semantic_neighborhood_weight,
            )
            cost_weight = optional_stage_weight(
                args,
                name='semantic_pretrain_cost_weight',
                fallback=args.cost_weight,
            )
            bm25_scale = query_atoms.new_zeros(query_atoms.shape[0])
            sae_scale = query_atoms.new_zeros(query_atoms.shape[0])
            list_loss = query_atoms.new_tensor(0.0)
            ranking_loss = pairwise_loss(
                sae_scores,
                labels,
                ranking_utility_weights,
                row_weights,
                mask,
            )
            complement_loss = query_atoms.new_tensor(0.0)
            loss = (
                pairwise_weight * ranking_loss
                + coverage_weight * coverage_loss
                + teacher_weight * teacher_loss
                + neighborhood_weight * neighborhood_loss
                + cost_weight * cost_loss
            )
        else:
            bm25_scale, sae_scale = model.query_scales(query_features, features)
            scores = bm25_scale[:, None] * bm25_scores + sae_scale[:, None] * sae_scores
            masked_scores = scores.masked_fill(~mask, -1.0e4)
            target, residual_mass = listwise_target_with_residual(
                labels=labels,
                bm25_scores=bm25_scores,
                semantic_targets=semantic_targets,
                utility_weights=ranking_utility_weights,
                features=features,
                mask=mask,
                args=args,
            )
            row_list_loss = -(
                target
                * F.log_softmax(masked_scores / args.listwise_temperature, dim=1)
            ).sum(dim=1)
            list_loss = weighted_tensor_mean(row_list_loss, row_weights)
            ranking_loss = pairwise_loss(
                scores,
                labels,
                ranking_utility_weights,
                row_weights,
                mask,
            )
            # BM25 complementarity: high BM25 concentration means exact lexical
            # evidence is already strong, so semantic atoms must justify their cost.
            concentration = features[:, 1]
            complement_loss = (sae_scale * concentration).mean()
            loss = (
                list_loss
                + args.pairwise_weight * ranking_loss
                + args.semantic_coverage_weight * coverage_loss
                + args.semantic_teacher_weight * teacher_loss
                + args.semantic_neighborhood_weight * neighborhood_loss
                + args.complementarity_weight * complement_loss
                + args.cost_weight * cost_loss
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        totals['loss'] += float(loss.detach().cpu())
        totals['list_loss'] += float(list_loss.detach().cpu())
        totals['pairwise_loss'] += float(ranking_loss.detach().cpu())
        totals['coverage_loss'] += float(coverage_loss.detach().cpu())
        totals['teacher_loss'] += float(teacher_loss.detach().cpu())
        totals['neighborhood_loss'] += float(neighborhood_loss.detach().cpu())
        totals['complement_loss'] += float(complement_loss.detach().cpu())
        totals['cost_loss'] += float(cost_loss.detach().cpu())
        totals['bm25_scale'] += float(bm25_scale.detach().mean().cpu())
        totals['sae_scale'] += float(sae_scale.detach().mean().cpu())
        totals['utility_weight_mean'] += float(
            utility_weights[mask].detach().mean().cpu(),
        )
        totals['row_weight_mean'] += float(row_weights.detach().mean().cpu())
        if stage == 'ranking':
            totals['residual_mass'] += float(residual_mass.detach().cpu())
        batches += 1
    return {key: value / max(1, batches) for key, value in totals.items()}


@torch.no_grad()
def encode_all_docs(
    *,
    model: DeepTextAtomEncoder,
    doc_token_ids: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> torch.Tensor:
    model.eval()
    rows = []
    for start in range(0, len(doc_token_ids), 256):
        batch = doc_token_ids[start : start + 256].to(device)
        rows.append(
            model.encode_doc(
                batch,
                active_dims=args.doc_active_dims,
                temperature=args.temperature,
                hard=True,
            ).cpu()
        )
    return torch.cat(rows, dim=0)


@torch.no_grad()
def evaluate(
    *,
    model: DeepTextAtomEncoder,
    queries: Sequence[QueryRow],
    documents: Sequence[DocumentRow],
    query_token_ids: torch.Tensor,
    doc_token_ids: torch.Tensor,
    bm25_by_dataset: dict[str, BM25Index],
    dataset_doc_indices: dict[str, list[int]],
    doc_id_by_index: Sequence[str],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    model.eval()
    doc_atoms = encode_all_docs(
        model=model,
        doc_token_ids=doc_token_ids,
        device=device,
        args=args,
    ).to(device)
    rows = []
    bm25_rows = []
    family_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    family_bm25_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    eval_queries = [row for row in queries if row.split == 'eval']
    query_index = {id(row): index for index, row in enumerate(queries)}
    for query in eval_queries:
        q_index = query_index[id(query)]
        q_tokens = query_token_ids[q_index : q_index + 1].to(device)
        q_atoms, q_features = model.encode_query(
            q_tokens,
            active_dims=args.query_active_dims,
            temperature=args.temperature,
            hard=True,
        )
        bm25_index = bm25_by_dataset[query.dataset]
        local_scores = bm25_index.score(query.tokens)
        global_indices = dataset_doc_indices[query.dataset]
        bm25_scores = torch.tensor(
            normalize_scores([float(value) for value in local_scores]),
            dtype=torch.float32,
            device=device,
        )
        if bm25_scores.numel() == 0:
            continue
        features = torch.tensor(
            [[
                min(1.0, len(query.tokens) / 32.0),
                bm25_concentration([float(value) for value in local_scores]),
                float(np.count_nonzero(local_scores > 0.0)) / max(1, len(local_scores)),
                float(len(query.qrels)) / 32.0,
            ]],
            dtype=torch.float32,
            device=device,
        )
        bm25_scale, sae_scale = model.query_scales(q_features, features)
        selected_doc_atoms = doc_atoms[global_indices]
        sae_scores = torch.mv(selected_doc_atoms, q_atoms.squeeze(0))
        final_scores = bm25_scale.item() * bm25_scores + sae_scale.item() * sae_scores
        final_order = torch.argsort(final_scores, descending=True).detach().cpu().tolist()
        bm25_order = np.argsort(-local_scores).tolist()
        student_row = metric_row(
            order=[doc_id_by_index[global_indices[index]] for index in final_order],
            qrels=query.qrels,
            top_k=args.eval_top_k,
        )
        bm25_row = metric_row(
            order=[doc_id_by_index[global_indices[index]] for index in bm25_order],
            qrels=query.qrels,
            top_k=args.eval_top_k,
        )
        rows.append(student_row)
        bm25_rows.append(bm25_row)
        for family in query_families(
            query=query,
            bm25_scores=[float(value) for value in local_scores],
        ):
            family_rows[family].append(student_row)
            family_bm25_rows[family].append(bm25_row)
    return {
        'student': aggregate_metrics(rows),
        'bm25': aggregate_metrics(bm25_rows),
        'query_count': len(rows),
        'families': {
            family: {
                'student': aggregate_metrics(family_rows[family]),
                'bm25': aggregate_metrics(family_bm25_rows[family]),
                'query_count': len(family_rows[family]),
            }
            for family in sorted(family_rows)
        },
    }


def query_families(
    *,
    query: QueryRow,
    bm25_scores: Sequence[float],
) -> list[str]:
    token_count = len(query.tokens)
    relevant_count = sum(1 for value in query.qrels.values() if value > 0.0)
    concentration = bm25_concentration(bm25_scores)
    positive_rate = (
        sum(1 for value in bm25_scores if value > 0.0)
        / max(1, len(bm25_scores))
    )
    families = ['all']
    if token_count <= 4:
        families.append('short_keyword')
    if token_count >= 12:
        families.append('long_query')
    if relevant_count >= 32:
        families.append('broad_many_positive')
    if concentration >= 0.35 and positive_rate >= 0.01:
        families.append('lexical_heavy')
    if concentration <= 0.15 or positive_rate <= 0.01:
        families.append('semantic_heavy')
    return families


def metric_row(
    *,
    order: Sequence[str],
    qrels: dict[str, float],
    top_k: int,
) -> dict[str, float]:
    relevant = {doc_id for doc_id, grade in qrels.items() if grade > 0.0}
    top = list(order[:top_k])
    hits = [doc_id for doc_id in top if doc_id in relevant]
    recall100 = len(hits) / max(1, len(relevant))
    mrr20 = 0.0
    for rank, doc_id in enumerate(order[:20], start=1):
        if doc_id in relevant:
            mrr20 = 1.0 / rank
            break
    dcg = 0.0
    for rank, doc_id in enumerate(order[:10], start=1):
        gain = qrels.get(doc_id, 0.0)
        dcg += (2.0**gain - 1.0) / math.log2(rank + 1)
    ideal_gains = sorted(qrels.values(), reverse=True)[:10]
    idcg = sum(
        (2.0**gain - 1.0) / math.log2(rank + 1)
        for rank, gain in enumerate(ideal_gains, start=1)
    )
    ndcg10 = dcg / idcg if idcg > 0.0 else 0.0
    precision_sum = 0.0
    found = 0
    for rank, doc_id in enumerate(order[:100], start=1):
        if doc_id in relevant:
            found += 1
            precision_sum += found / rank
    map100 = precision_sum / max(1, len(relevant))
    return {
        'recall@100': recall100,
        'mrr@20': mrr20,
        'ndcg@10': ndcg10,
        'map@100': map100,
    }


def aggregate_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {
            'recall@100': 0.0,
            'mrr@20': 0.0,
            'ndcg@10': 0.0,
            'map@100': 0.0,
        }
    keys = rows[0].keys()
    return {
        key: sum(row[key] for row in rows) / len(rows)
        for key in keys
    }


def build_runtime_tensors(
    *,
    documents: Sequence[DocumentRow],
    queries: Sequence[QueryRow],
    vocab: dict[str, int],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    doc_token_ids = torch.tensor(
        [
            encode_tokens(row.tokens, vocab=vocab, max_tokens=args.max_tokens)
            for row in documents
        ],
        dtype=torch.long,
    )
    query_token_ids = torch.tensor(
        [
            encode_tokens(row.tokens, vocab=vocab, max_tokens=args.max_tokens)
            for row in queries
        ],
        dtype=torch.long,
    )
    return doc_token_ids, query_token_ids


def write_markdown_report(path: Path, payload: dict[str, Any]) -> None:
    metrics = payload['metrics']
    lines = [
        '# SAE M70 End-To-End Deep Training Smoke Result',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `git_commit`: `{payload['git_commit']}`",
        f"- `seed`: `{payload['config']['seed']}`",
        f"- `device`: `{payload['device']}`",
        '',
        '## Scope',
        '',
        '| Item | Value |',
        '| --- | ---: |',
        f"| Datasets | {len(payload['datasets'])} |",
        f"| Documents | {payload['counts']['documents']} |",
        f"| Train queries | {payload['counts']['train_queries']} |",
        f"| Eval queries | {payload['counts']['eval_queries']} |",
        f"| Vocab | {payload['counts']['vocab']} |",
        f"| Train examples | {payload['counts']['train_examples']} |",
        f"| Candidate count mean | {payload['candidate_diagnostics']['candidate_count_mean']:.2f} |",
        f"| Qrel positives in pool | "
        f"{payload['candidate_diagnostics']['qrel_positive_in_pool']} / "
        f"{payload['candidate_diagnostics']['qrel_positive_total']} |",
        f"| Source-utility weighted positives | "
        f"{payload['candidate_diagnostics'].get('source_utility_weighted_positives', 0)} |",
        f"| Source-utility weight mean | "
        f"{payload['candidate_diagnostics'].get('source_utility_weight_mean', 1.0):.4f} |",
        f"| Source-utility row weighted queries | "
        f"{payload['candidate_diagnostics'].get('source_utility_row_weighted_queries', 0)} |",
        f"| Source-utility row weight mean | "
        f"{payload['candidate_diagnostics'].get('source_utility_row_weight_mean', 1.0):.4f} |",
        '',
        '## Eval Metrics',
        '',
        '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for source in ['bm25', 'student']:
        row = metrics[source]
        lines.append(
            f"| `{source}` | {row['recall@100']:.4f} | {row['mrr@20']:.4f} | "
            f"{row['ndcg@10']:.4f} | {row['map@100']:.4f} |"
        )
    if metrics.get('families'):
        lines.extend(
            [
                '',
                '## Query Family Metrics',
                '',
                '| Family | Queries | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
                '| --- | ---: | --- | ---: | ---: | ---: | ---: |',
            ]
        )
        for family, family_payload in sorted(metrics['families'].items()):
            for source in ['bm25', 'student']:
                row = family_payload[source]
                lines.append(
                    f"| `{family}` | {family_payload['query_count']} | "
                    f"`{source}` | {row['recall@100']:.4f} | "
                    f"{row['mrr@20']:.4f} | {row['ndcg@10']:.4f} | "
                    f"{row['map@100']:.4f} |"
                )
    lines.extend(
        [
            '',
            '## Candidate Source Additions',
            '',
            '| Source | Count |',
            '| --- | ---: |',
        ]
    )
    for source, count in sorted(
        payload['candidate_diagnostics']['candidate_source_additions'].items(),
    ):
        lines.append(f'| `{source}` | {count} |')
    curriculum = payload['candidate_diagnostics'].get('candidate_curriculum', {})
    if curriculum:
        lines.extend(
            [
                '',
                '## Candidate Curriculum',
                '',
                '| Item | Count |',
                '| --- | ---: |',
            ]
        )
        for key, value in sorted(curriculum.items()):
            lines.append(f'| `{key}` | {value} |')
    utility = payload['candidate_diagnostics'].get('candidate_source_utility')
    if utility:
        lines.extend(
            [
                '',
                '## Candidate Source Utility',
                '',
                '| Source | Candidate mean | Qrel hits | Qrel recall | '
                'Extra hits over BM25 | Extra recall | Queries with extra hit |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
            ]
        )
        for source, row in sorted(utility['global']['sources'].items()):
            lines.append(
                f"| `{source}` | {row['candidate_mean']:.2f} | "
                f"{row['qrel_hits']} | {row['qrel_recall']:.4f} | "
                f"{row['extra_hits_over_bm25']} | "
                f"{row['extra_recall_over_bm25']:.4f} | "
                f"{row['queries_with_extra_hit']} |"
            )
        if utility.get('families'):
            lines.extend(
                [
                    '',
                    '## Teacher Utility By Query Family',
                    '',
                    '| Family | Queries | Qrel total | Teacher qrel recall | '
                    'Teacher extra recall | Queries with teacher extra hit |',
                    '| --- | ---: | ---: | ---: | ---: | ---: |',
                ]
            )
            for family, family_payload in sorted(utility['families'].items()):
                teacher_row = family_payload['sources']['teacher_union']
                lines.append(
                    f"| `{family}` | {family_payload['queries']} | "
                    f"{family_payload['qrel_total']} | "
                    f"{teacher_row['qrel_recall']:.4f} | "
                    f"{teacher_row['extra_recall_over_bm25']:.4f} | "
                    f"{teacher_row['queries_with_extra_hit']} |"
                )
    lines.extend(
        [
            '',
            '## Training Loss',
            '',
            '| Epoch | Stage | Loss | Listwise | Pairwise | Coverage | Teacher | '
            'Neighborhood | Residual | BM25 complement | Cost | BM25 scale | '
            'SAE scale | Utility weight | Row weight |',
            '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
            '---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in payload['epoch_metrics']:
        lines.append(
            f"| {row['epoch']} | `{row.get('stage', 'ranking')}` | "
            f"{row['loss']:.4f} | {row['list_loss']:.4f} | "
            f"{row['pairwise_loss']:.4f} | "
            f"{row.get('coverage_loss', 0.0):.4f} | "
            f"{row.get('teacher_loss', 0.0):.4f} | "
            f"{row.get('neighborhood_loss', 0.0):.4f} | "
            f"{row.get('residual_mass', 0.0):.4f} | "
            f"{row['complement_loss']:.4f} | "
            f"{row['cost_loss']:.4f} | {row['bm25_scale']:.4f} | "
            f"{row['sae_scale']:.4f} | "
            f"{row.get('utility_weight_mean', 1.0):.4f} | "
            f"{row.get('row_weight_mean', 1.0):.4f} |"
        )
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            'This is a reproducibility smoke for the M70 objective, not a product',
            'quality claim. It proves the new path can train from scratch using',
            'text inputs, hard sparse atoms, dynamic BM25/SAE scales, and final',
            'ranking supervision. The next step is to scale the same objective to',
            'the full M70 source registry on Spark.',
            '',
        ]
    )
    path.write_text('\n'.join(lines), encoding='utf-8')


def write_candidate_diagnostics_report(path: Path, payload: dict[str, Any]) -> None:
    diagnostics = payload['candidate_diagnostics']
    lines = [
        '# SAE M74 Candidate Source Diagnostics',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `git_commit`: `{payload['git_commit']}`",
        f"- `seed`: `{payload['config']['seed']}`",
        '',
        '## Scope',
        '',
        '| Item | Value |',
        '| --- | ---: |',
        f"| Datasets | {len(payload['datasets'])} |",
        f"| Documents | {payload['counts']['documents']} |",
        f"| Train queries | {payload['counts']['train_queries']} |",
        f"| Train examples | {payload['counts']['train_examples']} |",
        f"| Candidate count mean | {diagnostics['candidate_count_mean']:.2f} |",
        f"| Qrel positives in pool | {diagnostics['qrel_positive_in_pool']} / "
        f"{diagnostics['qrel_positive_total']} |",
        f"| Source-utility weighted positives | "
        f"{diagnostics.get('source_utility_weighted_positives', 0)} |",
        f"| Source-utility weight mean | "
        f"{diagnostics.get('source_utility_weight_mean', 1.0):.4f} |",
        f"| Source-utility row weighted queries | "
        f"{diagnostics.get('source_utility_row_weighted_queries', 0)} |",
        f"| Source-utility row weight mean | "
        f"{diagnostics.get('source_utility_row_weight_mean', 1.0):.4f} |",
        '',
        '## Candidate Curriculum',
        '',
        '| Item | Count |',
        '| --- | ---: |',
    ]
    for key, value in sorted(diagnostics.get('candidate_curriculum', {}).items()):
        lines.append(f'| `{key}` | {value} |')
    lines.extend(
        [
            '',
            '## Candidate Source Utility',
            '',
            '| Source | Candidate mean | Qrel hits | Qrel recall | '
            'Extra hits over BM25 | Extra recall | Queries with extra hit |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    utility = diagnostics['candidate_source_utility']
    for source, row in sorted(utility['global']['sources'].items()):
        lines.append(
            f"| `{source}` | {row['candidate_mean']:.2f} | "
            f"{row['qrel_hits']} | {row['qrel_recall']:.4f} | "
            f"{row['extra_hits_over_bm25']} | "
            f"{row['extra_recall_over_bm25']:.4f} | "
            f"{row['queries_with_extra_hit']} |"
        )
    lines.extend(
        [
            '',
            '## Teacher Utility By Query Family',
            '',
            '| Family | Queries | Qrel total | Teacher qrel recall | '
            'Teacher extra recall | Queries with teacher extra hit |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for family, family_payload in sorted(utility.get('families', {}).items()):
        teacher_row = family_payload['sources']['teacher_union']
        lines.append(
            f"| `{family}` | {family_payload['queries']} | "
            f"{family_payload['qrel_total']} | "
            f"{teacher_row['qrel_recall']:.4f} | "
            f"{teacher_row['extra_recall_over_bm25']:.4f} | "
            f"{teacher_row['queries_with_extra_hit']} |"
        )
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ensure_dir(args.output_dir)
    documents: list[DocumentRow] = []
    queries: list[QueryRow] = []
    for dataset in args.datasets:
        dataset_docs, dataset_queries = load_dataset_rows(
            root=args.data_root,
            dataset=dataset,
            args=args,
        )
        documents.extend(dataset_docs)
        queries.extend(dataset_queries)
    if not documents or not queries:
        raise ValueError('No documents or labeled queries were loaded.')
    doc_global_by_id = {
        (row.dataset, row.doc_id): index
        for index, row in enumerate(documents)
    }
    doc_id_by_index = [row.doc_id for row in documents]
    doc_dataset = [row.dataset for row in documents]
    dataset_doc_indices: dict[str, list[int]] = defaultdict(list)
    dataset_docs: dict[str, list[DocumentRow]] = defaultdict(list)
    dataset_global_indices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(documents):
        dataset_doc_indices[row.dataset].append(index)
        dataset_docs[row.dataset].append(row)
        dataset_global_indices[row.dataset].append(index)
    bm25_by_dataset = {
        dataset: BM25Index(
            documents=dataset_docs[dataset],
            global_indices=dataset_global_indices[dataset],
            k1=args.bm25_k1,
            b=args.bm25_b,
        )
        for dataset in dataset_docs
    }
    dense_by_dataset = {
        dataset: DenseTeacherIndex(
            documents=dataset_docs[dataset],
            global_indices=dataset_global_indices[dataset],
        )
        for dataset in dataset_docs
    }
    teacher_by_dataset = {
        dataset: SparseTeacherIndex(
            dataset_root=args.data_root / dataset,
            teacher_run=args.teacher_run,
            global_index_by_doc_id={
                documents[index].doc_id: index
                for index in dataset_global_indices[dataset]
            },
        )
        for dataset in dataset_docs
    }
    vocab = build_vocab(
        documents=documents,
        queries=queries,
        max_vocab=args.max_vocab,
    )
    doc_token_ids, query_token_ids = build_runtime_tensors(
        documents=documents,
        queries=queries,
        vocab=vocab,
        args=args,
    )
    train_queries = [row for row in queries if row.split == 'train']
    build_result = build_examples(
        queries=train_queries,
        doc_global_by_id=doc_global_by_id,
        doc_id_by_index=doc_id_by_index,
        bm25_by_dataset=bm25_by_dataset,
        dense_by_dataset=dense_by_dataset,
        teacher_by_dataset=teacher_by_dataset,
        doc_dataset=doc_dataset,
        args=args,
    )
    examples = build_result.examples
    if not examples:
        raise ValueError('No training examples were built.')
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    if args.diagnostics_only:
        payload = {
            'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'elapsed_seconds': time.perf_counter() - started,
            'git_commit': git_commit(),
            'datasets': args.datasets,
            'config': config,
            'counts': {
                'documents': len(documents),
                'queries': len(queries),
                'train_queries': sum(1 for row in queries if row.split == 'train'),
                'eval_queries': sum(1 for row in queries if row.split == 'eval'),
                'train_examples': len(examples),
                'vocab': len(vocab),
            },
            'candidate_diagnostics': build_result.diagnostics,
        }
        write_json(args.output_dir / 'm74_candidate_source_diagnostics.json', payload)
        write_candidate_diagnostics_report(
            args.output_dir / 'm74_candidate_source_diagnostics.md',
            payload,
        )
        print(
            json.dumps(payload['candidate_diagnostics'], indent=2, sort_keys=True),
            flush=True,
        )
        return 0
    device = choose_device(args.device)
    model = DeepTextAtomEncoder(
        vocab_size=len(vocab),
        token_dim=args.token_dim,
        hidden_dim=args.hidden_dim,
        latent_dims=args.latent_dims,
        dropout=args.dropout,
    ).to(device)
    train_dataset = M70Dataset(
        examples=examples,
        query_token_ids=query_token_ids,
        doc_token_ids=doc_token_ids,
    )
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=m70_collate,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    epoch_metrics = []
    for epoch in range(1, args.semantic_pretrain_epochs + 1):
        row = train_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            device=device,
            args=args,
            stage='semantic_pretrain',
        )
        row['epoch'] = epoch
        row['stage'] = 'semantic_pretrain'
        epoch_metrics.append(row)
        print(
            f"stage=semantic_pretrain epoch={epoch} loss={row['loss']:.4f}",
            flush=True,
        )
    for epoch in range(1, args.epochs + 1):
        row = train_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            device=device,
            args=args,
            stage='ranking',
        )
        row['epoch'] = args.semantic_pretrain_epochs + epoch
        row['stage'] = 'ranking'
        epoch_metrics.append(row)
        print(
            f"stage=ranking epoch={epoch} loss={row['loss']:.4f} "
            f"bm25_scale={row['bm25_scale']:.4f} "
            f"sae_scale={row['sae_scale']:.4f}",
            flush=True,
        )
    metrics = evaluate(
        model=model,
        queries=queries,
        documents=documents,
        query_token_ids=query_token_ids,
        doc_token_ids=doc_token_ids,
        bm25_by_dataset=bm25_by_dataset,
        dataset_doc_indices=dataset_doc_indices,
        doc_id_by_index=doc_id_by_index,
        device=device,
        args=args,
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.perf_counter() - started,
        'git_commit': git_commit(),
        'device': str(device),
        'datasets': args.datasets,
        'config': config,
        'counts': {
            'documents': len(documents),
            'queries': len(queries),
            'train_queries': sum(1 for row in queries if row.split == 'train'),
            'eval_queries': sum(1 for row in queries if row.split == 'eval'),
            'train_examples': len(examples),
            'vocab': len(vocab),
        },
        'candidate_diagnostics': build_result.diagnostics,
        'metrics': metrics,
        'epoch_metrics': epoch_metrics,
    }
    write_json(args.output_dir / 'm70_e2e_deep_train.json', payload)
    write_json(args.output_dir / 'vocab.json', vocab)
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'config': config,
            'vocab_size': len(vocab),
        },
        args.output_dir / 'm70_e2e_deep_student.pt',
    )
    write_markdown_report(args.output_dir / 'm70_e2e_deep_train.md', payload)
    print(json.dumps(payload['metrics'], indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
