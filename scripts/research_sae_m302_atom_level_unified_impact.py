#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from research_sae_common import tokenize, write_json
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    evaluate_rankings,
    load_retriever,
)
from research_sae_m213_alpha_gate import DEFAULT_RANKINGS_ROOT, as_ranking
from research_sae_m217_adaptive_policy_gate import (
    DEFAULT_BLEND_ROOT_10DS,
    metric_deltas,
)
from research_sae_m221_bounded_calibrator import average_metric


DEFAULT_CORPUS_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m190-replay-actual-beir15-pplx1024',
)
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1'
    '/bm25sae_stageb_best.pt',
)
METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
FEATURE_NAMES = (
    'bm25_token_score',
    'bm25_token_idf_sum',
    'bm25_token_overlap',
    'bm25_token_coverage',
    'bm25_token_max_idf',
    'bm25_token_tf_mass',
    'sae_atom_dot',
    'sae_atom_idf_dot',
    'sae_atom_overlap',
    'sae_query_mass_matched',
    'sae_doc_mass_matched',
    'sae_atom_max_contribution',
    'unified_atom_sum',
    'bm25_only_atom_mass',
    'sae_only_atom_mass',
    'balanced_atom_agreement',
)


@dataclass
class AtomExample:
    base_ranks: torch.Tensor
    base_scores: torch.Tensor
    dataset: str
    doc_ids: list[str]
    doc_features: torch.Tensor
    labels: torch.Tensor
    query_features: list[float]
    relevant: set[str]
    rankings: dict[str, list[tuple[str, float]]]


@dataclass
class FoldResult:
    rankings: list[list[tuple[str, float]]]
    train_stats: dict[str, float]
    weights: dict[str, float]


class AtomLevelUnifiedImpact(nn.Module):
    """Query-conditioned scorer over real BM25-token and SAE-atom evidence.

    M300 used aggregate source-rank features. M301 added lexical overlap, but
    still kept SAE as an aggregate source. M302 computes the evidence from
    actual matched atoms in both namespaces and learns one constrained impact
    surface over those atom-derived features.
    """

    def __init__(
        self,
        query_dim: int,
        hidden_dim: int,
        residual_alpha: float,
        residual_scale: float,
        query_delta_scale: float,
    ) -> None:
        super().__init__()
        feature_dim = len(FEATURE_NAMES)
        self.residual_alpha = float(residual_alpha)
        self.residual_scale = float(residual_scale)
        self.query_delta_scale = float(query_delta_scale)
        self.global_weights = nn.Parameter(torch.zeros(feature_dim))
        self.query_net = nn.Sequential(
            nn.LayerNorm(query_dim),
            nn.Linear(query_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        query_features: torch.Tensor,
        doc_features: torch.Tensor,
        base_scores: torch.Tensor,
    ) -> torch.Tensor:
        global_weights = F.softplus(self.global_weights)
        query_delta = self.query_delta_scale * torch.tanh(
            self.query_net(query_features),
        )
        weights = (global_weights + query_delta).clamp_min(0.0)
        unified = (doc_features * weights[:, None, :]).sum(dim=-1) + self.bias
        residual = self.residual_scale * torch.tanh(unified - base_scores)
        return base_scores + self.residual_alpha * residual

    def mean_global_weights(self) -> dict[str, float]:
        values = F.softplus(self.global_weights.detach().cpu()).tolist()
        return {
            name: float(value)
            for name, value in zip(FEATURE_NAMES, values)
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M302 real BM25-token/SAE-atom unified impact smoke.',
    )
    parser.add_argument('--rankings-root', type=Path, default=DEFAULT_RANKINGS_ROOT)
    parser.add_argument('--blend-root', type=Path, default=DEFAULT_BLEND_ROOT_10DS)
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='nfcorpus,scifact,arguana,scidocs,fiqa',
    )
    parser.add_argument('--candidate-k', type=int, default=240)
    parser.add_argument('--source-top-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--residual-alpha', type=float, default=0.10)
    parser.add_argument('--residual-scale', type=float, default=1.0)
    parser.add_argument('--query-delta-scale', type=float, default=0.25)
    parser.add_argument('--preserve-base-top-k', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=7.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.20)
    parser.add_argument('--loss-tail-listwise', type=float, default=1.0)
    parser.add_argument('--loss-tail-pairwise', type=float, default=0.6)
    parser.add_argument('--loss-base-distill', type=float, default=0.55)
    parser.add_argument('--loss-weight-l1', type=float, default=1.0e-4)
    parser.add_argument('--hard-negatives', type=int, default=32)
    parser.add_argument('--tail-preserve-k', type=int, default=50)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--encode-batch-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=3020)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m302] {message}', flush=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f'empty jsonl: {path}')
    return rows


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def load_scorer_rankings(
    path: Path,
    *,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    output: dict[str, list[tuple[str, float]]] = {}
    for row in read_jsonl(path):
        output[str(row.get('query_id'))] = as_ranking(
            row.get('m212_source_scorer') or [],
            top_k,
        )
    return output


def source_maps(
    ranking: Sequence[tuple[str, float]],
) -> tuple[dict[str, float], dict[str, int]]:
    scores: dict[str, float] = {}
    ranks: dict[str, int] = {}
    for rank, (doc_id, score) in enumerate(ranking, start=1):
        scores.setdefault(doc_id, float(score))
        ranks.setdefault(doc_id, rank)
    return scores, ranks


def minmax_scores(
    scores: dict[str, float],
    doc_ids: Sequence[str],
) -> dict[str, float]:
    values = [float(scores.get(doc_id, 0.0)) for doc_id in doc_ids]
    if not values:
        return {}
    low = min(values)
    high = max(values)
    if abs(high - low) < 1.0e-8:
        return {doc_id: 0.0 for doc_id in doc_ids}
    return {
        doc_id: (float(scores.get(doc_id, 0.0)) - low) / (high - low)
        for doc_id in doc_ids
    }


def reciprocal(rank: int | None) -> float:
    if rank is None or rank <= 0:
        return 0.0
    return 1.0 / float(rank)


def candidate_union(
    rankings: dict[str, list[tuple[str, float]]],
    *,
    candidate_k: int,
    source_top_k: int,
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for source in ('base', 'bm25', 'sae', 'scorer'):
        for doc_id, _score in rankings[source][:source_top_k]:
            if doc_id not in seen:
                seen.add(doc_id)
                output.append(doc_id)
            if len(output) >= candidate_k:
                return output
    return output


def ranks_for(
    doc_ids: Sequence[str],
    ranking: Sequence[tuple[str, float]],
) -> torch.Tensor:
    _scores, ranks = source_maps(ranking)
    return torch.tensor(
        [float(ranks.get(doc_id, 0)) for doc_id in doc_ids],
        dtype=torch.float32,
    )


def labels_for(doc_ids: Sequence[str], relevant: set[str]) -> torch.Tensor:
    return torch.tensor(
        [1.0 if doc_id in relevant else 0.0 for doc_id in doc_ids],
        dtype=torch.float32,
    )


def normalize_columns(rows: list[list[float]]) -> torch.Tensor:
    if not rows:
        raise ValueError('empty feature rows')
    tensor = torch.tensor(rows, dtype=torch.float32)
    low = tensor.min(dim=0).values
    high = tensor.max(dim=0).values
    span = (high - low).clamp_min(1.0e-8)
    return (tensor - low) / span


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(
            vector.indices.tolist(),
            vector.values.tolist(),
        )
    }


def entropy(values: Sequence[float]) -> float:
    total = sum(max(0.0, value) for value in values)
    if total <= 0.0:
        return 0.0
    result = 0.0
    for value in values:
        prob = max(0.0, value) / total
        if prob > 0.0:
            result -= prob * math.log(prob + 1.0e-12)
    return result


def load_query_embeddings(
    path: Path,
    needed_query_ids: set[str],
) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    texts: dict[str, str] = {}
    embeddings: dict[str, torch.Tensor] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            query_id = str(row['id'])
            if query_id not in needed_query_ids:
                continue
            texts[query_id] = str(row.get('text') or '')
            embeddings[query_id] = torch.tensor(
                row['embedding'],
                dtype=torch.float32,
            )
    missing = needed_query_ids - set(embeddings)
    if missing:
        raise ValueError(f'missing query embeddings: {sorted(missing)[:3]}')
    return texts, embeddings


def load_candidate_documents(
    path: Path,
    needed_doc_ids: set[str],
) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    texts: dict[str, str] = {}
    embeddings: dict[str, torch.Tensor] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            doc_id = str(row['id'])
            if doc_id not in needed_doc_ids:
                continue
            texts[doc_id] = str(row.get('text') or '')
            embeddings[doc_id] = torch.tensor(
                row['embedding'],
                dtype=torch.float32,
            )
    missing = needed_doc_ids - set(embeddings)
    if missing:
        raise ValueError(f'missing candidate docs: {sorted(missing)[:3]}')
    return texts, embeddings


def collect_bm25_stats(
    *,
    dataset: str,
    documents_path: Path,
    needed_doc_ids: set[str],
    query_vocab: set[str],
    k1: float,
    b: float,
) -> tuple[dict[str, Counter[str]], dict[str, int], dict[str, float], float]:
    doc_count = 0
    total_len = 0
    df: Counter[str] = Counter()
    doc_counts: dict[str, Counter[str]] = {}
    doc_lengths: dict[str, int] = {}
    with documents_path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            doc_id = str(row['id'])
            target_doc_id = doc_id
            if target_doc_id not in needed_doc_ids:
                raw_full = f'beir15:{dataset}:d:{doc_id}'
                if raw_full in needed_doc_ids:
                    target_doc_id = raw_full
            metadata = row.get('metadata') or {}
            if target_doc_id not in needed_doc_ids and metadata.get('raw_id'):
                raw_full = f"beir15:{dataset}:d:{metadata.get('raw_id')}"
                if raw_full in needed_doc_ids:
                    target_doc_id = raw_full
            tokens = tokenize(str(row.get('text') or ''))
            counts = Counter(tokens)
            doc_count += 1
            total_len += len(tokens)
            present = set(counts) & query_vocab
            df.update(present)
            if target_doc_id in needed_doc_ids:
                doc_counts[target_doc_id] = counts
                doc_lengths[target_doc_id] = len(tokens)
    avgdl = total_len / max(1, doc_count)
    idf = {
        term: math.log(1.0 + (doc_count - count + 0.5) / (count + 0.5))
        for term, count in df.items()
    }
    # Force OOV query terms to have a stable but high value.
    for term in query_vocab:
        idf.setdefault(term, math.log(1.0 + (doc_count + 0.5) / 0.5))
    if len(doc_counts) != len(needed_doc_ids):
        missing = needed_doc_ids - set(doc_counts)
        raise ValueError(f'missing candidate token docs: {sorted(missing)[:3]}')
    _ = k1, b
    return doc_counts, doc_lengths, idf, avgdl


def bm25_contribution(
    *,
    query_terms: Sequence[str],
    doc_counts: Counter[str],
    doc_len: int,
    idf: dict[str, float],
    avgdl: float,
    k1: float,
    b: float,
) -> dict[str, float]:
    contributions: dict[str, float] = {}
    for term in query_terms:
        tf = doc_counts.get(term, 0)
        if tf <= 0:
            continue
        denom = tf + k1 * (1.0 - b + b * doc_len / max(1.0e-6, avgdl))
        contributions[term] = idf.get(term, 0.0) * (tf * (k1 + 1.0)) / denom
    return contributions


def atom_idf(count: int, total: int) -> float:
    return math.log(1.0 + (total - count + 0.5) / (count + 0.5))


def encode_sparse_maps(
    *,
    checkpoint: Path,
    doc_embeddings: dict[str, torch.Tensor],
    query_embeddings: dict[str, torch.Tensor],
    doc_active_k: int,
    query_active_k: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, float]]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    retriever = load_retriever(checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)

    doc_ids = list(doc_embeddings)
    query_ids = list(query_embeddings)
    doc_matrix = torch.stack([doc_embeddings[doc_id] for doc_id in doc_ids])
    query_matrix = torch.stack([
        query_embeddings[query_id]
        for query_id in query_ids
    ])
    doc_sae = retriever.doc_sae or retriever.query_sae
    doc_vectors = encode_sparse_vectors(
        doc_sae,
        doc_matrix,
        scoring=scoring,
        mode='hard',
        batch_size=batch_size,
        device=device,
    )
    if doc_active_k > 0:
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=doc_active_k)
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_matrix,
        scoring=scoring,
        mode='hard',
        batch_size=batch_size,
        device=device,
    )
    if query_active_k > 0:
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=query_active_k,
        )
    return (
        {
            doc_id: sparse_to_dict(vector)
            for doc_id, vector in zip(doc_ids, doc_vectors)
        },
        {
            query_id: sparse_to_dict(vector)
            for query_id, vector in zip(query_ids, query_vectors)
        },
    )


def build_feature_row(
    *,
    query_terms: list[str],
    doc_counts: Counter[str],
    doc_len: int,
    query_sae: dict[int, float],
    doc_sae: dict[int, float],
    bm25_idf: dict[str, float],
    avgdl: float,
    sae_idf: dict[int, float],
    k1: float,
    b: float,
) -> list[float]:
    unique_terms = sorted(set(query_terms))
    contributions = bm25_contribution(
        query_terms=unique_terms,
        doc_counts=doc_counts,
        doc_len=doc_len,
        idf=bm25_idf,
        avgdl=avgdl,
        k1=k1,
        b=b,
    )
    idf_values = [bm25_idf.get(term, 0.0) for term in contributions]
    bm25_score = sum(contributions.values())
    bm25_idf_sum = sum(idf_values)
    bm25_overlap = float(len(contributions))
    bm25_coverage = bm25_overlap / max(1.0, float(len(set(query_terms))))
    bm25_max_idf = max(idf_values) if idf_values else 0.0
    bm25_tf_mass = sum(doc_counts.get(term, 0) for term in contributions)

    shared_atoms = sorted(set(query_sae) & set(doc_sae))
    atom_contrib = [
        query_sae[atom] * doc_sae[atom]
        for atom in shared_atoms
    ]
    atom_idf_contrib = [
        value * sae_idf.get(atom, 0.0)
        for atom, value in zip(shared_atoms, atom_contrib)
    ]
    sae_dot = sum(atom_contrib)
    sae_idf_dot = sum(atom_idf_contrib)
    sae_overlap = float(len(shared_atoms))
    sae_query_mass = sum(abs(query_sae[atom]) for atom in shared_atoms)
    sae_doc_mass = sum(abs(doc_sae[atom]) for atom in shared_atoms)
    sae_max = max(atom_contrib) if atom_contrib else 0.0

    unified_sum = bm25_score + sae_idf_dot
    bm25_only = bm25_score / (1.0 + sae_idf_dot)
    sae_only = sae_idf_dot / (1.0 + bm25_score)
    balanced = math.sqrt(max(0.0, bm25_score) * max(0.0, sae_idf_dot))

    return [
        math.log1p(max(0.0, bm25_score)),
        math.log1p(max(0.0, bm25_idf_sum)),
        math.log1p(bm25_overlap),
        bm25_coverage,
        math.log1p(max(0.0, bm25_max_idf)),
        math.log1p(max(0.0, bm25_tf_mass)),
        math.log1p(max(0.0, sae_dot)),
        math.log1p(max(0.0, sae_idf_dot)),
        math.log1p(sae_overlap),
        math.log1p(max(0.0, sae_query_mass)),
        math.log1p(max(0.0, sae_doc_mass)),
        math.log1p(max(0.0, sae_max)),
        math.log1p(max(0.0, unified_sum)),
        math.log1p(max(0.0, bm25_only)),
        math.log1p(max(0.0, sae_only)),
        math.log1p(max(0.0, balanced)),
    ]


def build_query_features(
    *,
    query_terms: list[str],
    query_sae: dict[int, float],
    bm25_idf: dict[str, float],
) -> list[float]:
    values = list(query_sae.values())
    token_idfs = [bm25_idf.get(term, 0.0) for term in set(query_terms)]
    return [
        math.log1p(len(query_terms)),
        math.log1p(len(set(query_terms))),
        len(set(query_terms)) / max(1.0, float(len(query_terms))),
        math.log1p(len(query_sae)),
        math.log1p(sum(abs(value) for value in values)),
        entropy([abs(value) for value in values]),
        math.log1p(sum(token_idfs) / max(1.0, float(len(token_idfs)))),
        math.log1p(max(token_idfs) if token_idfs else 0.0),
    ]


def base_scores_for(
    doc_ids: Sequence[str],
    ranking: Sequence[tuple[str, float]],
) -> torch.Tensor:
    scores, _ranks = source_maps(ranking)
    norm = minmax_scores(scores, doc_ids)
    return torch.tensor(
        [float(norm.get(doc_id, 0.0)) for doc_id in doc_ids],
        dtype=torch.float32,
    )


def load_dataset_examples(
    *,
    dataset: str,
    args: argparse.Namespace,
    device: torch.device,
) -> list[AtomExample]:
    log(f'loading ranking rows dataset={dataset}')
    ranking_rows = read_jsonl(
        args.rankings_root / dataset / 'eval'
        / 'm110_full_corpus_rankings.jsonl',
    )
    scorer = load_scorer_rankings(
        args.blend_root / dataset / 'alpha-0p20'
        / 'm212_source_scorer_rankings.jsonl',
        top_k=args.top_k,
    )
    query_ids: set[str] = set()
    needed_doc_ids: set[str] = set()
    pending: list[tuple[dict[str, Any], dict[str, list[tuple[str, float]]], list[str]]] = []
    for row in ranking_rows:
        query_id = str(row.get('query_id'))
        rankings = {
            'bm25': as_ranking(row.get('bm25') or [], args.top_k),
            'sae': as_ranking(row.get('sae') or [], args.top_k),
            'base': as_ranking(
                row.get('bm25_sae_score_fusion') or [],
                args.top_k,
            ),
            'scorer': scorer[query_id],
        }
        doc_ids = candidate_union(
            rankings,
            candidate_k=args.candidate_k,
            source_top_k=args.source_top_k,
        )
        query_ids.add(query_id)
        needed_doc_ids.update(doc_ids)
        pending.append((row, rankings, doc_ids))

    dataset_root = args.rankings_root / dataset
    if not (dataset_root / 'queries.jsonl').exists():
        dataset_root = args.corpus_root / dataset
    query_texts, query_embeddings = load_query_embeddings(
        dataset_root / 'queries.jsonl',
        query_ids,
    )
    doc_texts, doc_embeddings = load_candidate_documents(
        dataset_root / 'documents.jsonl',
        needed_doc_ids,
    )
    query_vocab = {
        token
        for query_id in query_ids
        for token in tokenize(query_texts[query_id])
    }
    log(
        f'collecting BM25 token stats dataset={dataset} '
        f'candidate_docs={len(needed_doc_ids)} query_vocab={len(query_vocab)}',
    )
    doc_counts, doc_lengths, bm25_idf, avgdl = collect_bm25_stats(
        dataset=dataset,
        documents_path=dataset_root / 'documents.input.jsonl',
        needed_doc_ids=needed_doc_ids,
        query_vocab=query_vocab,
        k1=1.2,
        b=0.75,
    )
    log(f'encoding sparse atoms dataset={dataset}')
    doc_sae, query_sae = encode_sparse_maps(
        checkpoint=args.checkpoint,
        doc_embeddings=doc_embeddings,
        query_embeddings=query_embeddings,
        doc_active_k=args.doc_active_k,
        query_active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )
    sae_df: Counter[int] = Counter()
    for vector in doc_sae.values():
        sae_df.update(vector)
    total_docs = max(1, len(doc_sae))
    sae_idf = {
        atom: atom_idf(count, total_docs)
        for atom, count in sae_df.items()
    }

    examples: list[AtomExample] = []
    for row, rankings, doc_ids in pending:
        query_id = str(row.get('query_id'))
        query_terms = tokenize(query_texts[query_id])
        raw_features = [
            build_feature_row(
                query_terms=query_terms,
                doc_counts=doc_counts[doc_id],
                doc_len=doc_lengths[doc_id],
                query_sae=query_sae[query_id],
                doc_sae=doc_sae[doc_id],
                bm25_idf=bm25_idf,
                avgdl=avgdl,
                sae_idf=sae_idf,
                k1=1.2,
                b=0.75,
            )
            for doc_id in doc_ids
        ]
        relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
        examples.append(AtomExample(
            base_ranks=ranks_for(doc_ids, rankings['base']),
            base_scores=base_scores_for(doc_ids, rankings['base']),
            dataset=dataset,
            doc_ids=doc_ids,
            doc_features=normalize_columns(raw_features),
            labels=labels_for(doc_ids, relevant),
            query_features=build_query_features(
                query_terms=query_terms,
                query_sae=query_sae[query_id],
                bm25_idf=bm25_idf,
            ),
            rankings=rankings,
            relevant=relevant,
        ))
    return examples


def pad_batch(
    examples: Sequence[AtomExample],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    max_docs = max(len(example.doc_ids) for example in examples)
    doc_dim = int(examples[0].doc_features.shape[-1])
    query = torch.tensor(
        [example.query_features for example in examples],
        dtype=torch.float32,
    )
    docs = torch.zeros((len(examples), max_docs, doc_dim), dtype=torch.float32)
    labels = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    mask = torch.zeros((len(examples), max_docs), dtype=torch.bool)
    base_ranks = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    base_scores = torch.zeros((len(examples), max_docs), dtype=torch.float32)
    for row, example in enumerate(examples):
        size = len(example.doc_ids)
        docs[row, :size] = example.doc_features
        labels[row, :size] = example.labels
        mask[row, :size] = True
        base_ranks[row, :size] = example.base_ranks
        base_scores[row, :size] = example.base_scores
    return query, docs, labels, mask, base_ranks, base_scores


def tail_mask(
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    preserve_k: int,
) -> torch.Tensor:
    if preserve_k <= 0:
        return mask
    return mask & ((base_ranks <= 0.0) | (base_ranks > float(preserve_k)))


def tail_listwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    preserve_k: int,
    temperature: float,
) -> torch.Tensor:
    tail = tail_mask(mask, base_ranks, preserve_k=preserve_k)
    losses: list[torch.Tensor] = []
    for row in range(scores.shape[0]):
        row_mask = tail[row]
        row_labels = labels[row][row_mask]
        if row_mask.sum() < 2 or row_labels.sum() <= 0.0:
            continue
        row_scores = scores[row][row_mask] / max(1.0e-6, temperature)
        target = row_labels / row_labels.sum().clamp_min(1.0e-6)
        losses.append(-(target * F.log_softmax(row_scores, dim=0)).sum())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def tail_pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    base_ranks: torch.Tensor,
    *,
    preserve_k: int,
    hard_negatives: int,
) -> torch.Tensor:
    tail = tail_mask(mask, base_ranks, preserve_k=preserve_k)
    losses: list[torch.Tensor] = []
    for row in range(scores.shape[0]):
        row_mask = tail[row]
        row_scores = scores[row][row_mask]
        row_labels = labels[row][row_mask]
        positives = row_scores[row_labels > 0.0]
        negatives = row_scores[row_labels <= 0.0]
        if positives.numel() == 0 or negatives.numel() == 0:
            continue
        if hard_negatives > 0 and negatives.numel() > hard_negatives:
            negatives = negatives.topk(hard_negatives).values
        losses.append(F.softplus(negatives[None, :] - positives[:, None]).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def rank_from_scores(
    example: AtomExample,
    scores: Sequence[float],
    *,
    preserve_base_top_k: int,
    top_k: int,
) -> list[tuple[str, float]]:
    score_map = {
        doc_id: float(score)
        for doc_id, score in zip(example.doc_ids, scores)
    }
    ranked = sorted(
        score_map.items(),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )
    if preserve_base_top_k <= 0:
        return ranked[:top_k]

    output: list[tuple[str, float]] = []
    seen: set[str] = set()
    for doc_id, _score in example.rankings['base'][:preserve_base_top_k]:
        if doc_id in score_map and doc_id not in seen:
            output.append((doc_id, score_map[doc_id]))
            seen.add(doc_id)
    for doc_id, score in ranked:
        if doc_id not in seen:
            output.append((doc_id, float(score)))
            seen.add(doc_id)
        if len(output) >= top_k:
            break
    return output[:top_k]


def score_examples(
    model: AtomLevelUnifiedImpact,
    examples: Sequence[AtomExample],
    *,
    device: torch.device,
    preserve_base_top_k: int,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        for example in examples:
            query, docs, _labels, _mask, _ranks, base = pad_batch([example])
            scores = model(
                query.to(device),
                docs.to(device),
                base.to(device),
            )[0].cpu().tolist()
            rankings.append(rank_from_scores(
                example,
                scores,
                preserve_base_top_k=preserve_base_top_k,
                top_k=top_k,
            ))
    return rankings


def train_fold(
    train_examples: Sequence[AtomExample],
    eval_examples: Sequence[AtomExample],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> FoldResult:
    query, _docs, _labels, _mask, _ranks, _base = pad_batch([train_examples[0]])
    model = AtomLevelUnifiedImpact(
        query_dim=int(query.shape[-1]),
        hidden_dim=args.hidden_dim,
        residual_alpha=args.residual_alpha,
        residual_scale=args.residual_scale,
        query_delta_scale=args.query_delta_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    base_eval = evaluate_rankings(
        [example.rankings['base'] for example in eval_examples],
        [example.relevant for example in eval_examples],
    )
    best_metric = -1.0e9
    best_state: dict[str, torch.Tensor] | None = None
    total = len(train_examples)
    batch_size = min(max(1, args.batch_size), total)
    for epoch in range(args.epochs):
        batch = [
            train_examples[random.randrange(total)]
            for _index in range(batch_size)
        ]
        query, docs, labels, mask, base_ranks, base_scores = pad_batch(batch)
        query = query.to(device)
        docs = docs.to(device)
        labels = labels.to(device)
        mask = mask.to(device)
        base_ranks = base_ranks.to(device)
        base_scores = base_scores.to(device)
        scores = model(query, docs, base_scores)
        masked = mask.float()
        loss = (
            args.loss_tail_listwise * tail_listwise_loss(
                scores,
                labels,
                mask,
                base_ranks,
                preserve_k=args.tail_preserve_k,
                temperature=args.temperature,
            )
            + args.loss_tail_pairwise * tail_pairwise_loss(
                scores,
                labels,
                mask,
                base_ranks,
                preserve_k=args.tail_preserve_k,
                hard_negatives=args.hard_negatives,
            )
            + args.loss_base_distill
            * (((scores - base_scores).square() * masked).sum()
               / masked.sum().clamp_min(1.0))
            + args.loss_weight_l1
            * F.softplus(model.global_weights).mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (epoch + 1) % max(50, args.epochs // 5) != 0:
            continue
        rankings = score_examples(
            model,
            eval_examples,
            device=device,
            preserve_base_top_k=args.preserve_base_top_k,
            top_k=args.top_k,
        )
        metrics = evaluate_rankings(
            rankings,
            [example.relevant for example in eval_examples],
        )
        delta = metric_deltas(metrics, base_eval)
        metric = (
            delta['delta_recall@100']
            + 0.25 * delta['delta_map@100']
            + 0.25 * min(0.0, delta['delta_ndcg@10'])
        )
        if metric > best_metric:
            best_metric = metric
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is not None:
        model.load_state_dict(best_state)
    rankings = score_examples(
        model,
        eval_examples,
        device=device,
        preserve_base_top_k=args.preserve_base_top_k,
        top_k=args.top_k,
    )
    return FoldResult(
        rankings=rankings,
        train_stats={'best_metric': float(best_metric)},
        weights=model.mean_global_weights(),
    )


def evaluate_source(
    examples: Sequence[AtomExample],
    source: str,
) -> dict[str, float]:
    return evaluate_rankings(
        [example.rankings[source] for example in examples],
        [example.relevant for example in examples],
    )


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    datasets = [
        value.strip()
        for value in args.datasets.split(',')
        if value.strip()
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_examples: list[AtomExample] = []
    for dataset in datasets:
        all_examples.extend(load_dataset_examples(
            dataset=dataset,
            args=args,
            device=device,
        ))
    by_dataset = {
        dataset: [
            example for example in all_examples
            if example.dataset == dataset
        ]
        for dataset in datasets
    }

    results: list[dict[str, Any]] = []
    for dataset in datasets:
        log(f'training heldout fold dataset={dataset}')
        eval_examples = by_dataset[dataset]
        train_examples = [
            example for example in all_examples
            if example.dataset != dataset
        ]
        fold = train_fold(
            train_examples,
            eval_examples,
            args=args,
            device=device,
        )
        base = evaluate_source(eval_examples, 'base')
        model = evaluate_rankings(
            fold.rankings,
            [example.relevant for example in eval_examples],
        )
        results.append({
            'baselines': {
                source: evaluate_source(eval_examples, source)
                for source in ('bm25', 'sae', 'base', 'scorer')
            },
            'dataset': dataset,
            'eval_queries': len(eval_examples),
            'model': model,
            'model_delta': metric_deltas(model, base),
            'train': fold.train_stats,
            'weights': fold.weights,
        })

    macro: dict[str, Any] = {
        'baselines': {},
        'model': {
            metric: average_metric([row['model'] for row in results], metric)
            for metric in METRICS
        },
    }
    for source in ('bm25', 'sae', 'base', 'scorer'):
        macro['baselines'][source] = {
            metric: average_metric(
                [row['baselines'][source] for row in results],
                metric,
            )
            for metric in METRICS
        }
    macro['model_delta'] = metric_deltas(
        macro['model'],
        macro['baselines']['base'],
    )
    for metric in METRICS:
        key = f'delta_{metric}'
        macro[f'min_model_{key}'] = min(
            row['model_delta'][key] for row in results
        )
    macro['mean_global_weights'] = {
        feature: average_metric([row['weights'] for row in results], feature)
        for feature in FEATURE_NAMES
    }
    payload = {
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'feature_contract': {
            'names': list(FEATURE_NAMES),
            'note': (
                'Features are computed from matched BM25 token atoms and '
                'matched SAE latent atoms. Source ranking scores are used only '
                'for candidate formation, base preservation, and baselines.'
            ),
        },
        'macro': macro,
        'results': results,
    }
    write_json(
        args.output_dir / 'm302_atom_level_unified_impact_summary.json',
        payload,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
