#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import dataclass
import gc
import heapq
import math
import multiprocessing as mp
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from research_sae_common import write_json
from research_sae_m1020_token_hidden_posting_sae import (
    TopKTokenSAE,
    atom_bm25_rankings,
    average,
    bm25_impact,
    bm25_idf,
    build_atom_index,
    build_lexical_index,
    df_diagnostics,
    evaluate,
    jsonable_config,
    lexical_rankings,
    load_hf_model,
    normalize_scores,
    pool_text_atoms,
    resolve_device,
    tokenize_text,
    text_of,
    unified_rankings,
)
from research_sae_m1030_direct_posting_objective import subset_metrics
from research_sae_m1050_broad_atom_posting_terms import (
    aggregate_rows,
    prepare_dataset,
)
from research_sae_m321_atom_pruning_diagnostic import (
    atom_df_counts,
    load_sae,
    prune_vectors,
)


METRICS = ('recall_at_100', 'mrr_at_20', 'ndcg_at_10', 'map_at_100')
CANDIDATE_FEATURE_SCHEMA_VERSION = 2
QUERY_SUMMARY_FEATURE_INDICES = (
    0,   # BM25 normalized score.
    1,   # Atom normalized score.
    3,   # BM25 + atom score.
    4,   # BM25 * atom score.
    8,   # BM25 reciprocal rank.
    9,   # Atom reciprocal rank.
    10,  # BM25 rank proximity.
    11,  # Atom rank proximity.
    14,  # Atom overlap count.
    15,  # Atom overlap mass.
    16,  # IDF-weighted atom overlap mass.
    17,  # Mean atom DF ratio.
    18,  # Max atom DF ratio.
    19,  # High-DF atom overlap ratio.
    20,  # Mid-DF atom overlap ratio.
    21,  # Rare atom overlap ratio.
)
QUERY_SUMMARY_FEATURE_DIM = 4 + 2 * len(QUERY_SUMMARY_FEATURE_INDICES)


def qualified_query_id(dataset: str, query_id: str) -> str:
    return f'{dataset}::{query_id}'


def qualified_example_query_id(example: 'QueryExample') -> str:
    return qualified_query_id(example.dataset, example.query_id)


def query_summary_features(
    features: torch.Tensor,
    sources: torch.Tensor,
) -> torch.Tensor:
    source_ratios = [
        (sources == 0).float().mean(),
        ((sources & 1) != 0).float().mean(),
        ((sources & 2) != 0).float().mean(),
        ((sources & 4) != 0).float().mean(),
    ]
    selected = features[:, QUERY_SUMMARY_FEATURE_INDICES]
    return torch.cat([
        torch.stack(source_ratios),
        selected.mean(dim=0),
        selected.amax(dim=0),
    ])


@dataclass
class QueryExample:
    dataset: str
    query_id: str
    doc_ids: list[str]
    features: torch.Tensor
    anchor: torch.Tensor
    labels: torch.Tensor
    sources: torch.Tensor
    teacher_scores: torch.Tensor
    core_mask: torch.Tensor | None = None


class CandidatePoolScorer(nn.Module):
    def __init__(
        self,
        *,
        feature_dim: int,
        hidden_dim: int,
        residual_alpha: float,
        adaptive_preservation: bool = False,
        preservation_hidden_dim: int = 16,
    ) -> None:
        super().__init__()
        self.residual_alpha = float(residual_alpha)
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.04),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Start as the fixed BM25+atom anchor. The learner must prove useful
        # residuals rather than replacing a stable baseline immediately.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.preservation_gate: nn.Module | None = None
        if adaptive_preservation:
            self.preservation_gate = nn.Sequential(
                nn.LayerNorm(QUERY_SUMMARY_FEATURE_DIM),
                nn.Linear(
                    QUERY_SUMMARY_FEATURE_DIM,
                    preservation_hidden_dim,
                ),
                nn.GELU(),
                nn.Linear(preservation_hidden_dim, 1),
            )
            # A zero logit means sigmoid(logit)=0.5. With max_weight=0.20 and
            # base_weight=0, this starts at the M330 fixed 0.10 canary while
            # still allowing the model to reduce or increase preservation by
            # query shape.
            nn.init.zeros_(self.preservation_gate[-1].weight)
            nn.init.zeros_(self.preservation_gate[-1].bias)

    def forward(self, features: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        delta = torch.tanh(self.net(features).squeeze(-1))
        return anchor + self.residual_alpha * delta

    def adaptive_preservation_weight(
        self,
        features: torch.Tensor,
        sources: torch.Tensor,
        *,
        base_weight: float,
        max_weight: float,
    ) -> torch.Tensor | None:
        if self.preservation_gate is None or max_weight <= 0.0:
            return None
        summary = query_summary_features(features, sources)
        logit = self.preservation_gate(summary).squeeze()
        return (
            torch.as_tensor(base_weight, device=features.device)
            + float(max_weight) * torch.sigmoid(logit)
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M322: train a small candidate-pool scorer over frozen M320 '
            'BM25 and atom candidate surfaces.'
        ),
    )
    parser.add_argument('--datasets-root', type=Path, required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--checkpoint-path', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument(
        '--model-id',
        default='perplexity-ai/pplx-embed-v1-0.6B',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1050)
    parser.add_argument(
        '--split-seed',
        type=int,
        help=(
            'Optional seed used only for query train/heldout splitting and '
            'dataset row sampling. When omitted, --seed preserves the legacy '
            'behavior.'
        ),
    )
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--hidden-batch-size', type=int, default=16)
    parser.add_argument('--doc-post-active-k', type=int, default=96)
    parser.add_argument('--query-post-active-k', type=int, default=80)
    parser.add_argument('--train-query-fraction', type=float, default=0.7)
    parser.add_argument('--max-train-queries-per-dataset', type=int, default=64)
    parser.add_argument('--max-pairs-per-dataset', type=int, default=512)
    parser.add_argument('--positives-per-query', type=int, default=2)
    parser.add_argument('--hard-negatives-per-query', type=int, default=4)
    parser.add_argument('--background-docs-per-dataset', type=int, default=0)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--sae-scale', type=float, action='append', default=[])
    parser.add_argument('--max-atom-df-ratio', type=float, action='append')
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument(
        '--feature-rank-reference-k',
        type=int,
        default=0,
        help=(
            'Optional rank-proximity denominator for candidate features. '
            'When unset, rank-proximity uses --candidate-k and preserves '
            'legacy behavior. Use this to test deeper candidate pools while '
            'keeping the old top-k boundary semantics.'
        ),
    )
    parser.add_argument(
        '--feature-core-k',
        type=int,
        default=0,
        help=(
            'Optional old-core candidate boundary exposed as extra features. '
            'This lets K1000 experiments distinguish the original K160-style '
            'core candidates from deeper rescue candidates.'
        ),
    )
    parser.add_argument(
        '--ranking-policy',
        choices=['score', 'core_quota'],
        default='score',
        help=(
            'Final ranking policy. score preserves legacy behavior. '
            'core_quota reserves top-k slots for old-core candidates before '
            'filling remaining slots from the full candidate pool.'
        ),
    )
    parser.add_argument(
        '--ranking-core-quota',
        type=int,
        default=0,
        help='Top-k slots reserved for core candidates when using core_quota.',
    )
    parser.add_argument('--hidden-dim', type=int, default=48)
    parser.add_argument('--epochs', type=int, default=240)
    parser.add_argument('--eval-every', type=int, default=40)
    parser.add_argument('--learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-3)
    parser.add_argument('--temperature', type=float, default=0.22)
    parser.add_argument('--pairwise-weight', type=float, default=1.0)
    parser.add_argument('--listwise-weight', type=float, default=0.35)
    parser.add_argument('--base-distill-weight', type=float, default=0.08)
    parser.add_argument('--teacher-rankings-json', type=Path)
    parser.add_argument(
        '--teacher-candidate-k',
        type=int,
        default=0,
        help=(
            'Optional dense-teacher top-k documents to add to the candidate '
            'union. Keep this training-only unless intentionally measuring '
            'a dense-assisted oracle surface.'
        ),
    )
    parser.add_argument(
        '--teacher-candidate-split',
        choices=['none', 'train', 'all'],
        default='none',
    )
    parser.add_argument(
        '--unified-candidate-scale',
        action='append',
        type=float,
        default=[],
        help=(
            'Add top-k candidates from normalized BM25 + scale * atom scores. '
            'This keeps the candidate union aligned with the final fusion '
            'surface instead of using only independent BM25/atom top-k lists.'
        ),
    )
    parser.add_argument('--teacher-weight', type=float, default=0.0)
    parser.add_argument('--teacher-temperature', type=float, default=0.12)
    parser.add_argument('--teacher-false-positive-weight', type=float,
                        default=0.0)
    parser.add_argument('--teacher-false-positive-margin', type=float,
                        default=0.03)
    parser.add_argument('--bm25-positive-rescue-weight', type=float,
                        default=0.0)
    parser.add_argument('--bm25-positive-rescue-margin', type=float,
                        default=0.03)
    parser.add_argument('--bm25-positive-rescue-hard-negatives', type=int,
                        default=24)
    parser.add_argument('--explicit-admission-weight', type=float, default=0.0)
    parser.add_argument('--explicit-admission-margin', type=float,
                        default=0.03)
    parser.add_argument('--explicit-admission-positive-cutoff', type=int,
                        default=20)
    parser.add_argument('--explicit-admission-hard-negatives-per-family',
                        type=int, default=12)
    parser.add_argument('--adaptive-bm25-preservation-max-weight', type=float,
                        default=0.0)
    parser.add_argument('--adaptive-bm25-preservation-base-weight', type=float,
                        default=0.0)
    parser.add_argument('--adaptive-bm25-preservation-hidden-dim', type=int,
                        default=16)
    parser.add_argument('--boundary-weight', type=float, default=0.0)
    parser.add_argument('--boundary-cutoff', type=int, action='append',
                        default=[])
    parser.add_argument('--boundary-margin', type=float, default=0.03)
    parser.add_argument('--boundary-negatives-per-cutoff', type=int, default=0)
    parser.add_argument('--rank-discount-admission-weight', type=float,
                        default=0.0)
    parser.add_argument('--rank-discount-admission-cutoff', type=int,
                        default=100)
    parser.add_argument('--rank-discount-admission-margin', type=float,
                        default=0.03)
    parser.add_argument('--rank-discount-admission-negatives', type=int,
                        default=32)
    parser.add_argument('--lambda-rank-weight', type=float, default=0.0)
    parser.add_argument('--lambda-rank-cutoff', type=int, default=100)
    parser.add_argument('--lambda-rank-negatives', type=int, default=64)
    parser.add_argument('--lambda-rank-margin', type=float, default=0.03)
    parser.add_argument(
        '--posthoc-anchor-alpha',
        type=float,
        action='append',
        default=[],
        help=(
            'Evaluate extra post-hoc rows ranked by scorer score plus '
            'alpha times the BM25+0.5*atom anchor. Training and early stop '
            'still use the normal scorer row.'
        ),
    )
    parser.add_argument(
        '--posthoc-anchor-policy',
        choices=[
            'bm25_heavy',
            'atom_heavy',
            'overlap_heavy',
            'anchor_spread',
            'bm25_or_overlap',
            'teacher_overlap',
        ],
        action='append',
        default=[],
        help=(
            'Evaluate extra post-hoc rows with a query-shape adaptive anchor '
            'alpha. The policy picks either --posthoc-anchor-policy-low-alpha '
            'or --posthoc-anchor-policy-high-alpha for each query.'
        ),
    )
    parser.add_argument('--posthoc-anchor-policy-low-alpha', type=float,
                        default=0.03)
    parser.add_argument('--posthoc-anchor-policy-high-alpha', type=float,
                        default=0.18)
    parser.add_argument(
        '--posthoc-learned-anchor-policy',
        choices=['ndcg_map', 'ndcg', 'map', 'mrr', 'recall'],
        action='append',
        default=[],
        help=(
            'Train a small query-level post-hoc gate on train queries to pick '
            'between low/high anchor alpha. The scorer training objective is '
            'unchanged; this only adds extra evaluation rows.'
        ),
    )
    parser.add_argument('--posthoc-learned-anchor-low-alpha', type=float,
                        default=0.03)
    parser.add_argument('--posthoc-learned-anchor-high-alpha', type=float,
                        default=0.18)
    parser.add_argument('--posthoc-learned-anchor-min-delta', type=float,
                        default=0.0)
    parser.add_argument('--posthoc-learned-anchor-threshold', type=float,
                        action='append', default=[])
    parser.add_argument('--posthoc-learned-anchor-epochs', type=int,
                        default=250)
    parser.add_argument('--posthoc-learned-anchor-lr', type=float,
                        default=0.05)
    parser.add_argument('--posthoc-learned-anchor-l2', type=float,
                        default=1.0e-3)
    parser.add_argument('--margin', type=float, default=0.05)
    parser.add_argument('--hard-negatives', type=int, default=48)
    parser.add_argument('--hard-negatives-per-source', type=int, default=0)
    parser.add_argument('--residual-alpha', type=float, default=0.30)
    parser.add_argument('--early-stop-patience', type=int, default=0)
    parser.add_argument('--early-stop-min-delta', type=float, default=0.0)
    parser.add_argument(
        '--scorer-batch-size',
        type=int,
        default=1,
        help=(
            'Number of query candidate pools optimized per scorer step. '
            'The default preserves the pre-M330 one-query step behavior.'
        ),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--surface-cache-dir',
        type=Path,
        default=None,
        help=(
            'Optional directory for frozen doc/query atom surface caches. '
            'This avoids re-pooling transformer hidden states across scorer '
            'sweeps with the same checkpoint and active-k settings.'
        ),
    )
    parser.add_argument(
        '--candidate-cache-dir',
        type=Path,
        default=None,
        help=(
            'Optional directory for frozen lexical/atom candidate surfaces. '
            'This cache sits above --surface-cache-dir and avoids rebuilding '
            'BM25 rankings, atom postings, and candidate feature inputs '
            'across scorer-loss sweeps.'
        ),
    )
    parser.add_argument(
        '--compact-candidate-score-maps',
        action='store_true',
        help=(
            'When materializing a candidate cache, keep only scores needed '
            'for BM25, atom, and configured unified top-k candidate unions. '
            'This preserves the configured candidate surface while avoiding '
            'all-query full touched-doc score maps on large corpora.'
        ),
    )
    parser.add_argument(
        '--cache-active-query-rows-only',
        action='store_true',
        help=(
            'Materialize candidate cache rows only for sampled train queries '
            'and heldout queries. This avoids ranking unused train queries '
            'on large broad-corpus datasets.'
        ),
    )
    parser.add_argument(
        '--compact-score-workers',
        type=int,
        default=1,
        help=(
            'Worker processes used by compact candidate score materialization. '
            'Values above 1 use forked workers that share read-only indexes.'
        ),
    )
    parser.add_argument(
        '--prepare-cache-only',
        action='store_true',
        help=(
            'Build or validate surface/candidate caches and exit before '
            'training. This is intended for distributed cache materialization.'
        ),
    )
    parser.add_argument(
        '--include-query-diagnostics',
        action='store_true',
        help='Include heldout query-level ranking failure diagnostics.',
    )
    parser.add_argument(
        '--max-query-diagnostic-examples',
        type=int,
        default=30,
        help='Maximum examples retained per diagnostic category.',
    )
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m322] {message}', flush=True)


def rank_maps(
    rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    doc_index_by_id: Mapping[str, int],
) -> list[dict[int, int]]:
    maps: list[dict[int, int]] = []
    for ranking in rankings:
        ranks: dict[int, int] = {}
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            doc_index = doc_index_by_id.get(doc_id)
            if doc_index is not None:
                ranks[int(doc_index)] = rank
        maps.append(ranks)
    return maps


def add_top_doc_indices(
    candidates: set[int],
    scores: Mapping[int, float],
    *,
    top_k: int,
) -> None:
    ranked = heapq.nlargest(
        top_k,
        scores.items(),
        key=lambda item: (float(item[1]), -int(item[0])),
    )
    for doc_index, _score in ranked:
        candidates.add(int(doc_index))


def add_unified_candidates(
    candidates: set[int],
    *,
    lex_norm: Mapping[int, float],
    atom_norm: Mapping[int, float],
    scales: Sequence[float],
    top_k: int,
) -> None:
    if not scales:
        return
    doc_indexes = set(lex_norm) | set(atom_norm)
    for scale in scales:
        ranked = heapq.nlargest(
            top_k,
            (
                (
                    doc_index,
                    (
                        float(lex_norm.get(doc_index, 0.0))
                        + float(scale) * float(atom_norm.get(doc_index, 0.0))
                    ),
                )
                for doc_index in doc_indexes
            ),
            key=lambda item: (float(item[1]), -int(item[0])),
        )
        for doc_index, _score in ranked:
            candidates.add(int(doc_index))


def ranking_from_score_map(
    scores: Mapping[int, float],
    *,
    doc_ids: Sequence[str],
    top_k: int,
) -> list[tuple[str, float]]:
    heap: list[tuple[float, str]] = []
    for doc_index, score in scores.items():
        item = (float(score), doc_ids[int(doc_index)])
        if len(heap) < top_k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return [
        (doc_id, score)
        for score, doc_id in sorted(heap, reverse=True)
    ]


def add_ranking_doc_indices(
    candidates: set[int],
    ranking: Sequence[tuple[str, float]],
    *,
    doc_index_by_id: Mapping[str, int],
) -> None:
    for doc_id, _score in ranking:
        doc_index = doc_index_by_id.get(doc_id)
        if doc_index is not None:
            candidates.add(int(doc_index))


def lexical_score_map_for_query(
    row: Mapping[str, Any],
    index: Mapping[str, Any],
    *,
    k1: float,
    b: float,
) -> tuple[dict[int, float], int]:
    postings = index['postings']
    doc_lens = index['doc_lens']
    avgdl = float(index['avgdl'])
    df = index['df']
    doc_count = len(index['doc_ids'])
    scores: dict[int, float] = defaultdict(float)
    postings_seen = 0
    for term in sorted(set(tokenize_text(text_of(row)))):
        idf = bm25_idf(int(df.get(term, 0)), doc_count)
        for doc_index, tf in postings.get(term, []):
            postings_seen += 1
            scores[int(doc_index)] += bm25_impact(
                tf=float(tf),
                doc_len=float(doc_lens[int(doc_index)]),
                avgdl=avgdl,
                idf=idf,
                k1=k1,
                b=b,
            )
    return dict(scores), postings_seen


def atom_score_map_for_query(
    query_vector: Sequence[tuple[int, float]],
    index: Mapping[str, Any],
    *,
    k1: float,
    b: float,
) -> tuple[dict[int, float], int]:
    postings = index['postings']
    doc_lens = index['doc_lens']
    avgdl = float(index['avgdl'])
    df = index['df']
    doc_count = len(index['doc_ids'])
    scores: dict[int, float] = defaultdict(float)
    postings_seen = 0
    max_q = max((abs(weight) for _atom, weight in query_vector), default=1.0)
    for atom, query_weight in query_vector:
        idf = bm25_idf(int(df.get(int(atom), 0)), doc_count)
        q_weight = abs(float(query_weight)) / max(1.0e-8, max_q)
        for doc_index, tf in postings.get(int(atom), []):
            postings_seen += 1
            scores[int(doc_index)] += q_weight * bm25_impact(
                tf=max(0.0, float(tf)),
                doc_len=max(0.0, float(doc_lens[int(doc_index)])),
                avgdl=avgdl,
                idf=idf,
                k1=k1,
                b=b,
            )
    return dict(scores), postings_seen


_COMPACT_WORKER_STATE: dict[str, Any] = {}


def compact_candidate_query_result(
    query_index: int,
    state: Mapping[str, Any],
) -> tuple[
    list[tuple[str, float]],
    dict[int, float],
    int,
    int,
    list[tuple[str, float]],
    dict[int, float],
    int,
    int,
    int,
]:
    row = state['query_rows'][query_index]
    query_vector = state['query_vectors'][query_index]
    doc_ids = state['doc_ids']
    doc_index_by_id = state['doc_index_by_id']
    top_k = int(state['top_k'])
    k1 = float(state['k1'])
    b = float(state['b'])
    lex_scores, lex_postings = lexical_score_map_for_query(
        row,
        state['lexical_index'],
        k1=k1,
        b=b,
    )
    atom_scores, atom_postings = atom_score_map_for_query(
        query_vector,
        state['atom_index'],
        k1=k1,
        b=b,
    )
    lex_ranking = ranking_from_score_map(
        lex_scores,
        doc_ids=doc_ids,
        top_k=top_k,
    )
    atom_ranking = ranking_from_score_map(
        atom_scores,
        doc_ids=doc_ids,
        top_k=top_k,
    )
    keep: set[int] = set()
    add_ranking_doc_indices(
        keep,
        lex_ranking,
        doc_index_by_id=doc_index_by_id,
    )
    add_ranking_doc_indices(
        keep,
        atom_ranking,
        doc_index_by_id=doc_index_by_id,
    )
    add_unified_candidates(
        keep,
        lex_norm=normalize_scores(lex_scores),
        atom_norm=normalize_scores(atom_scores),
        scales=state['unified_scales'],
        top_k=top_k,
    )
    compact_lex_scores = {
        doc_index: float(lex_scores[doc_index])
        for doc_index in keep
        if doc_index in lex_scores
    }
    compact_atom_scores = {
        doc_index: float(atom_scores[doc_index])
        for doc_index in keep
        if doc_index in atom_scores
    }
    return (
        lex_ranking,
        compact_lex_scores,
        len(lex_scores),
        lex_postings,
        atom_ranking,
        compact_atom_scores,
        len(atom_scores),
        atom_postings,
        len(keep),
    )


def compact_candidate_query_worker(
    query_index: int,
) -> tuple[
    list[tuple[str, float]],
    dict[int, float],
    int,
    int,
    list[tuple[str, float]],
    dict[int, float],
    int,
    int,
    int,
]:
    return compact_candidate_query_result(
        query_index,
        _COMPACT_WORKER_STATE,
    )


def compact_candidate_rankings(
    *,
    query_rows: Sequence[Mapping[str, Any]],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    lexical_index: Mapping[str, Any],
    atom_index: Mapping[str, Any],
    top_k: int,
    k1: float,
    b: float,
    unified_scales: Sequence[float],
    workers: int = 1,
) -> tuple[
    list[list[tuple[str, float]]],
    list[dict[int, float]],
    dict[str, float],
    list[list[tuple[str, float]]],
    list[dict[int, float]],
    dict[str, float],
]:
    doc_ids = [str(value) for value in lexical_index['doc_ids']]
    doc_index_by_id = {
        doc_id: index
        for index, doc_id in enumerate(doc_ids)
    }
    state = {
        'query_rows': query_rows,
        'query_vectors': query_vectors,
        'lexical_index': lexical_index,
        'atom_index': atom_index,
        'doc_ids': doc_ids,
        'doc_index_by_id': doc_index_by_id,
        'top_k': int(top_k),
        'k1': float(k1),
        'b': float(b),
        'unified_scales': list(unified_scales),
    }
    lex_rankings: list[list[tuple[str, float]]] = []
    atom_rankings: list[list[tuple[str, float]]] = []
    lex_score_maps: list[dict[int, float]] = []
    atom_score_maps: list[dict[int, float]] = []
    lex_touched_docs: list[int] = []
    lex_touched_postings: list[int] = []
    atom_touched_docs: list[int] = []
    atom_touched_postings: list[int] = []
    compact_sizes: list[int] = []
    total = len(query_rows)
    worker_count = max(1, int(workers))
    if worker_count > 1:
        log(f'compact candidate score workers={worker_count}')
        global _COMPACT_WORKER_STATE
        _COMPACT_WORKER_STATE = dict(state)
        context = mp.get_context('fork')
        pool: Any = context.Pool(processes=worker_count)
        result_iter = pool.imap(
            compact_candidate_query_worker,
            range(total),
            chunksize=1,
        )
    else:
        pool = None
        result_iter = (
            compact_candidate_query_result(index, state)
            for index in range(total)
        )
    try:
        for query_index, result in enumerate(result_iter, start=1):
            (
                lex_ranking,
                compact_lex_scores,
                lex_touched,
                lex_postings,
                atom_ranking,
                compact_atom_scores,
                atom_touched,
                atom_postings,
                compact_size,
            ) = result
            lex_rankings.append(lex_ranking)
            atom_rankings.append(atom_ranking)
            lex_score_maps.append(compact_lex_scores)
            atom_score_maps.append(compact_atom_scores)
            lex_touched_docs.append(lex_touched)
            lex_touched_postings.append(lex_postings)
            atom_touched_docs.append(atom_touched)
            atom_touched_postings.append(atom_postings)
            compact_sizes.append(compact_size)
            if query_index % 100 == 0 or query_index == total:
                log(
                    'compact candidate scores '
                    f'query={query_index}/{total} '
                    f'avg_keep={average(compact_sizes):.1f}',
                )
    finally:
        if pool is not None:
            pool.close()
            pool.join()
            _COMPACT_WORKER_STATE = {}
    lex_cost = {
        'avg_touched_docs': average(lex_touched_docs),
        'avg_postings_touched': average(lex_touched_postings),
        'avg_compact_docs': average(compact_sizes),
    }
    atom_cost = {
        'avg_touched_docs': average(atom_touched_docs),
        'avg_postings_touched': average(atom_touched_postings),
        'avg_compact_docs': average(compact_sizes),
    }
    return (
        lex_rankings,
        lex_score_maps,
        lex_cost,
        atom_rankings,
        atom_score_maps,
        atom_cost,
    )


def vector_map(vector: Sequence[tuple[int, float]]) -> dict[int, float]:
    return {int(atom): float(weight) for atom, weight in vector}


def signed_log1p(value: float) -> float:
    if value < 0.0:
        return -math.log1p(abs(float(value)))
    return math.log1p(float(value))


def load_teacher_rankings(path: Path | None) -> dict[str, dict[str, dict[str, float]]]:
    if path is None:
        return {}
    payload = torch.load(path, map_location='cpu') if path.suffix == '.pt' else None
    if payload is None:
        import json
        payload = json.loads(path.read_text(encoding='utf-8'))
    output: dict[str, dict[str, dict[str, float]]] = {}
    datasets = payload.get('datasets', {}) if isinstance(payload, Mapping) else {}
    if not isinstance(datasets, Mapping):
        return output
    for dataset, dataset_payload in datasets.items():
        if not isinstance(dataset, str):
            continue
        if not isinstance(dataset_payload, Mapping):
            continue
        rankings = dataset_payload.get('rankings', {})
        if not isinstance(rankings, Mapping):
            continue
        dataset_rows: dict[str, dict[str, float]] = {}
        for query_id, rows in rankings.items():
            if not isinstance(query_id, str) or not isinstance(rows, Sequence):
                continue
            values: dict[str, float] = {}
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                doc_id = row.get('doc_id')
                score = row.get('score')
                if doc_id is None or score is None:
                    continue
                values[str(doc_id)] = float(score)
            dataset_rows[query_id] = values
        output[dataset] = dataset_rows
    return output


def overlap_features(
    query_vector: Sequence[tuple[int, float]],
    doc_vector: Sequence[tuple[int, float]],
    *,
    df: Mapping[int, int],
    doc_count: int,
) -> list[float]:
    query = vector_map(query_vector)
    doc = vector_map(doc_vector)
    overlap = sorted(set(query) & set(doc))
    masses: list[float] = []
    idf_masses: list[float] = []
    ratios: list[float] = []
    dot = 0.0
    abs_dot = 0.0
    idf_dot = 0.0
    idf_abs_dot = 0.0
    for atom in overlap:
        query_weight = float(query[atom])
        doc_weight = float(doc[atom])
        mass = min(abs(query_weight), abs(doc_weight))
        ratio = float(df.get(atom, 0)) / max(1.0, float(doc_count))
        idf = bm25_idf(int(df.get(atom, 0)), doc_count)
        masses.append(float(mass))
        idf_masses.append(float(mass) * idf)
        ratios.append(ratio)
        dot += query_weight * doc_weight
        abs_dot += abs(query_weight) * abs(doc_weight)
        idf_dot += query_weight * doc_weight * idf
        idf_abs_dot += abs(query_weight) * abs(doc_weight) * idf
    total_mass = sum(masses)
    total_idf = sum(idf_masses)
    query_mass = sum(abs(float(value)) for value in query.values())
    doc_mass = sum(abs(float(value)) for value in doc.values())
    query_idf_mass = sum(
        abs(float(value)) * bm25_idf(int(df.get(atom, 0)), doc_count)
        for atom, value in query.items()
    )
    doc_idf_mass = sum(
        abs(float(value)) * bm25_idf(int(df.get(atom, 0)), doc_count)
        for atom, value in doc.items()
    )
    max_ratio = max(ratios, default=0.0)
    mean_ratio = average(ratios)
    high_ratio = average([1.0 if value >= 0.25 else 0.0 for value in ratios])
    mid_ratio = average([1.0 if 0.02 <= value < 0.25 else 0.0 for value in ratios])
    rare_ratio = average([1.0 if value < 0.02 else 0.0 for value in ratios])
    return [
        torch.log1p(torch.tensor(float(len(overlap)))).item(),
        torch.log1p(torch.tensor(total_mass)).item(),
        torch.log1p(torch.tensor(total_idf)).item(),
        mean_ratio,
        max_ratio,
        high_ratio,
        mid_ratio,
        rare_ratio,
        signed_log1p(dot),
        torch.log1p(torch.tensor(float(abs_dot))).item(),
        signed_log1p(idf_dot),
        torch.log1p(torch.tensor(float(idf_abs_dot))).item(),
        total_mass / max(1.0e-6, query_mass),
        total_mass / max(1.0e-6, doc_mass),
        total_idf / max(1.0e-6, query_idf_mass),
        total_idf / max(1.0e-6, doc_idf_mass),
    ]


def candidate_features(
    *,
    doc_index: int,
    query_vector: Sequence[tuple[int, float]],
    doc_vector: Sequence[tuple[int, float]],
    lex_norm: Mapping[int, float],
    atom_norm: Mapping[int, float],
    lex_ranks: Mapping[int, int],
    atom_ranks: Mapping[int, int],
    df: Mapping[int, int],
    doc_count: int,
    candidate_k: int,
    feature_rank_reference_k: int = 0,
    feature_core_k: int = 0,
) -> list[float]:
    lex_score = float(lex_norm.get(doc_index, 0.0))
    atom_score = float(atom_norm.get(doc_index, 0.0))
    lex_rank = float(lex_ranks.get(doc_index, candidate_k + 1))
    atom_rank = float(atom_ranks.get(doc_index, candidate_k + 1))
    rank_reference_k = (
        int(feature_rank_reference_k)
        if feature_rank_reference_k > 0
        else int(candidate_k)
    )
    rank_floor = float(rank_reference_k + 1)
    overlap = overlap_features(
        query_vector,
        doc_vector,
        df=df,
        doc_count=doc_count,
    )
    query_count = float(len(query_vector))
    doc_count_atoms = float(len(doc_vector))
    row = [
        lex_score,
        atom_score,
        max(lex_score, atom_score),
        lex_score + atom_score,
        lex_score * atom_score,
        1.0 if doc_index in lex_norm else 0.0,
        1.0 if doc_index in atom_norm else 0.0,
        1.0 if doc_index in lex_norm and doc_index in atom_norm else 0.0,
        1.0 / lex_rank,
        1.0 / atom_rank,
        1.0 - min(1.0, lex_rank / rank_floor),
        1.0 - min(1.0, atom_rank / rank_floor),
        torch.log1p(torch.tensor(query_count)).item(),
        torch.log1p(torch.tensor(doc_count_atoms)).item(),
        *overlap,
    ]
    if feature_core_k > 0:
        core_k = int(feature_core_k)
        lex_core = 1.0 if lex_rank <= core_k else 0.0
        atom_core = 1.0 if atom_rank <= core_k else 0.0
        lex_rescue = 1.0 if core_k < lex_rank <= candidate_k else 0.0
        atom_rescue = 1.0 if core_k < atom_rank <= candidate_k else 0.0
        any_core = 1.0 if lex_core > 0.0 or atom_core > 0.0 else 0.0
        both_core = 1.0 if lex_core > 0.0 and atom_core > 0.0 else 0.0
        rescue_only = 1.0 if any_core == 0.0 else 0.0
        row.extend([
            lex_core,
            atom_core,
            any_core,
            both_core,
            lex_rescue,
            atom_rescue,
            rescue_only,
        ])
    return row


def build_examples(
    *,
    dataset: str,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_vectors: Sequence[Sequence[tuple[int, float]]],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    lexical_rankings_rows: Sequence[Sequence[tuple[str, float]]],
    lexical_scores: Sequence[Mapping[int, float]],
    atom_rankings_rows: Sequence[Sequence[tuple[str, float]]],
    atom_scores: Sequence[Mapping[int, float]],
    qrels: Mapping[str, set[str]],
    train_ids: set[str],
    heldout_ids: set[str],
    df: Mapping[int, int],
    candidate_k: int,
    feature_rank_reference_k: int = 0,
    feature_core_k: int = 0,
    teacher_rankings: Mapping[str, Mapping[str, float]] | None = None,
    teacher_candidate_k: int = 0,
    teacher_candidate_split: str = 'none',
    unified_candidate_scales: Sequence[float] = (),
) -> tuple[list[QueryExample], list[QueryExample]]:
    doc_index_by_id = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    lexical_ranks = rank_maps(
        lexical_rankings_rows,
        doc_index_by_id=doc_index_by_id,
    )
    atom_ranks = rank_maps(atom_rankings_rows, doc_index_by_id=doc_index_by_id)
    train_examples: list[QueryExample] = []
    heldout_examples: list[QueryExample] = []
    for query_index, query_id in enumerate(query_ids):
        relevant = qrels.get(query_id, set())
        if not relevant:
            continue
        lex_norm = normalize_scores(lexical_scores[query_index])
        atom_norm = normalize_scores(atom_scores[query_index])
        teacher_for_query = (
            teacher_rankings.get(query_id, {})
            if teacher_rankings is not None
            else {}
        )
        candidates: set[int] = set()
        candidates.update(
            doc_index_by_id[doc_id]
            for doc_id, _score in lexical_rankings_rows[query_index][:candidate_k]
            if doc_id in doc_index_by_id
        )
        candidates.update(
            doc_index_by_id[doc_id]
            for doc_id, _score in atom_rankings_rows[query_index][:candidate_k]
            if doc_id in doc_index_by_id
        )
        add_unified_candidates(
            candidates,
            lex_norm=lex_norm,
            atom_norm=atom_norm,
            scales=unified_candidate_scales,
            top_k=candidate_k,
        )
        add_teacher_candidates = (
            teacher_candidate_k > 0
            and teacher_for_query
            and (
                teacher_candidate_split == 'all'
                or (
                    teacher_candidate_split == 'train'
                    and query_id in train_ids
                )
            )
        )
        if add_teacher_candidates:
            added = 0
            for doc_id in teacher_for_query:
                doc_index = doc_index_by_id.get(doc_id)
                if doc_index is not None:
                    candidates.add(doc_index)
                    added += 1
                if added >= teacher_candidate_k:
                    break
        # Training can force positives into the candidate pool to provide a
        # ranking signal. Heldout evaluation must not do this, otherwise it
        # measures a qrel oracle instead of real BM25/atom admission.
        if query_id in train_ids:
            candidates.update(
                doc_index_by_id[doc_id]
                for doc_id in relevant
                if doc_id in doc_index_by_id
            )
        if not candidates:
            continue
        ordered = sorted(candidates)
        rows = [
            candidate_features(
                doc_index=doc_index,
                query_vector=query_vectors[query_index],
                doc_vector=doc_vectors[doc_index],
                lex_norm=lex_norm,
                atom_norm=atom_norm,
                lex_ranks=lexical_ranks[query_index],
                atom_ranks=atom_ranks[query_index],
                df=df,
                doc_count=len(doc_ids),
                candidate_k=candidate_k,
                feature_rank_reference_k=feature_rank_reference_k,
                feature_core_k=feature_core_k,
            )
            for doc_index in ordered
        ]
        labels = [
            1.0 if doc_ids[doc_index] in relevant else 0.0
            for doc_index in ordered
        ]
        if sum(labels) <= 0.0:
            continue
        teacher_scores = [
            max(0.0, float(teacher_for_query.get(doc_ids[doc_index], 0.0)))
            for doc_index in ordered
        ]
        if sum(teacher_scores) > 0.0:
            min_score = min(score for score in teacher_scores if score > 0.0)
            teacher_scores = [
                score - min_score + 1.0e-4 if score > 0.0 else 0.0
                for score in teacher_scores
            ]
        anchor = [
            float(lex_norm.get(doc_index, 0.0))
            + 0.5 * float(atom_norm.get(doc_index, 0.0))
            for doc_index in ordered
        ]
        core_values: list[float] | None = None
        if feature_core_k > 0:
            core_values = []
            for doc_index in ordered:
                lex_rank = lexical_ranks[query_index].get(
                    doc_index,
                    candidate_k + 1,
                )
                atom_rank = atom_ranks[query_index].get(
                    doc_index,
                    candidate_k + 1,
                )
                core_values.append(
                    1.0
                    if min(float(lex_rank), float(atom_rank)) <= feature_core_k
                    else 0.0
                )
        sources = []
        for doc_index in ordered:
            has_lex = doc_index in lex_norm
            has_atom = doc_index in atom_norm
            has_teacher = doc_ids[doc_index] in teacher_for_query
            source = 0
            if has_lex:
                source |= 1
            if has_atom:
                source |= 2
            if has_teacher:
                source |= 4
            sources.append(source)
        example = QueryExample(
            dataset=dataset,
            query_id=query_id,
            doc_ids=[doc_ids[doc_index] for doc_index in ordered],
            features=torch.tensor(rows, dtype=torch.float32),
            anchor=torch.tensor(anchor, dtype=torch.float32),
            labels=torch.tensor(labels, dtype=torch.float32),
            sources=torch.tensor(sources, dtype=torch.long),
            teacher_scores=torch.tensor(teacher_scores, dtype=torch.float32),
            core_mask=(
                torch.tensor(core_values, dtype=torch.bool)
                if core_values is not None
                else None
            ),
        )
        if query_id in train_ids:
            train_examples.append(example)
        elif query_id in heldout_ids:
            heldout_examples.append(example)
    return train_examples, heldout_examples


def feature_norm(
    examples: Sequence[QueryExample],
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.cat([example.features for example in examples], dim=0)
    mean = rows.mean(dim=0)
    std = rows.std(dim=0)
    std = torch.where(std < 1.0e-6, torch.ones_like(std), std)
    return mean, std


def normalize_examples(
    examples: Sequence[QueryExample],
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> list[QueryExample]:
    output: list[QueryExample] = []
    mean = mean.to(device)
    std = std.to(device)
    for example in examples:
        output.append(QueryExample(
            dataset=example.dataset,
            query_id=example.query_id,
            doc_ids=list(example.doc_ids),
            features=(example.features.to(device) - mean) / std,
            anchor=example.anchor.to(device),
            labels=example.labels.to(device),
            sources=example.sources.to(device),
            teacher_scores=example.teacher_scores.to(device),
            core_mask=(
                example.core_mask.to(device)
                if example.core_mask is not None
                else None
            ),
        ))
    return output


def source_balanced_negatives(
    neg_scores: torch.Tensor,
    neg_sources: torch.Tensor,
    *,
    hard_negatives: int,
    hard_negatives_per_source: int,
) -> torch.Tensor:
    if hard_negatives_per_source <= 0:
        if neg_scores.numel() <= hard_negatives:
            return neg_scores
        with torch.no_grad():
            hard = torch.topk(neg_scores, k=hard_negatives).indices
        return neg_scores[hard]
    selected: list[torch.Tensor] = []
    # Source is a bitmask: 1 BM25, 2 atom, 4 teacher. 0 means forced
    # training-only source. Balance by exact source family to avoid pushing
    # the loss into whichever family dominates top negative scores.
    source_values = torch.unique(neg_sources).detach().cpu().tolist()
    for source in sorted(int(value) for value in source_values):
        group = neg_scores[neg_sources == source]
        if group.numel() == 0:
            continue
        k = min(int(hard_negatives_per_source), int(group.numel()))
        with torch.no_grad():
            hard = torch.topk(group, k=k).indices
        selected.append(group[hard])
    if not selected:
        return neg_scores[:0]
    output = torch.cat(selected)
    if output.numel() <= hard_negatives:
        return output
    with torch.no_grad():
        hard = torch.topk(output, k=hard_negatives).indices
    return output[hard]


def scorer_batch_scores(
    examples: Sequence[QueryExample],
    *,
    model: CandidatePoolScorer,
) -> list[torch.Tensor]:
    if not examples:
        return []
    lengths = [int(example.features.shape[0]) for example in examples]
    features = torch.cat([example.features for example in examples], dim=0)
    anchors = torch.cat([example.anchor for example in examples], dim=0)
    scores = model(features, anchors)
    return list(scores.split(lengths))


def query_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    anchor: torch.Tensor,
    sources: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    temperature: float,
    pairwise_weight: float,
    listwise_weight: float,
    base_distill_weight: float,
    teacher_weight: float,
    teacher_temperature: float,
    teacher_false_positive_weight: float,
    teacher_false_positive_margin: float,
    bm25_positive_rescue_weight: float,
    adaptive_bm25_positive_rescue_weight: torch.Tensor | None,
    bm25_positive_rescue_margin: float,
    bm25_positive_rescue_hard_negatives: int,
    explicit_admission_weight: float,
    explicit_admission_margin: float,
    explicit_admission_positive_cutoff: int,
    explicit_admission_hard_negatives_per_family: int,
    boundary_weight: float,
    boundary_cutoffs: Sequence[int],
    boundary_margin: float,
    boundary_negatives_per_cutoff: int,
    rank_discount_admission_weight: float,
    rank_discount_admission_cutoff: int,
    rank_discount_admission_margin: float,
    rank_discount_admission_negatives: int,
    lambda_rank_weight: float,
    lambda_rank_cutoff: int,
    lambda_rank_negatives: int,
    lambda_rank_margin: float,
    margin: float,
    hard_negatives: int,
    hard_negatives_per_source: int,
) -> torch.Tensor:
    positives = labels > 0.5
    negatives = ~positives
    if positives.sum() == 0 or negatives.sum() == 0:
        return scores.sum() * 0.0
    target = labels / labels.sum().clamp_min(1.0)
    log_probs = torch.log_softmax(scores / max(temperature, 1.0e-4), dim=0)
    listwise = -(target * log_probs).sum()
    teacher_loss = scores.sum() * 0.0
    if teacher_weight > 0.0 and float(teacher_scores.sum().item()) > 0.0:
        teacher_target = teacher_scores / teacher_scores.sum().clamp_min(1.0e-6)
        teacher_log_probs = torch.log_softmax(
            scores / max(teacher_temperature, 1.0e-4),
            dim=0,
        )
        teacher_loss = -(teacher_target * teacher_log_probs).sum()
    pos_scores = scores[positives]
    neg_scores = scores[negatives]
    teacher_false_positive_loss = scores.sum() * 0.0
    teacher_false_positives = (teacher_scores > 0.0) & negatives
    if (
        teacher_false_positive_weight > 0.0
        and teacher_false_positives.sum() > 0
    ):
        # Dense-teacher labels help admission, but dense-near non-qrels must
        # not be allowed to displace known qrel positives at the top. This
        # explicit constraint keeps the teacher path as a recall signal while
        # preserving the human relevance objective used by M323-style gates.
        teacher_neg_scores = scores[teacher_false_positives]
        teacher_false_positive_loss = F.softplus(
            teacher_neg_scores[:, None]
            - pos_scores[None, :]
            + teacher_false_positive_margin,
        ).mean()
    bm25_positive_rescue_loss = scores.sum() * 0.0
    bm25_rescue_weight = torch.as_tensor(
        float(bm25_positive_rescue_weight),
        device=scores.device,
    )
    if adaptive_bm25_positive_rescue_weight is not None:
        bm25_rescue_weight = (
            bm25_rescue_weight
            + adaptive_bm25_positive_rescue_weight
        )
    bm25_supported_positives = positives & ((sources & 1) != 0)
    semantic_only_negatives = negatives & (
        ((sources & 2) != 0) & ((sources & 1) == 0)
    )
    if (
        (
            bm25_positive_rescue_weight > 0.0
            or adaptive_bm25_positive_rescue_weight is not None
        )
        and bm25_supported_positives.sum() > 0
        and semantic_only_negatives.sum() > 0
    ):
        # M327 diagnostics showed many qrel positives that BM25 already found
        # being pushed below atom-only non-qrels.  This rescue term is scoped
        # to that exact failure mode: it protects BM25-supported positives
        # without globally suppressing semantic atoms or changing admission.
        rescue_pos_scores = scores[bm25_supported_positives]
        rescue_neg_scores = scores[semantic_only_negatives]
        if rescue_neg_scores.numel() > bm25_positive_rescue_hard_negatives:
            with torch.no_grad():
                rescue_hard = torch.topk(
                    rescue_neg_scores,
                    k=bm25_positive_rescue_hard_negatives,
                ).indices
            rescue_neg_scores = rescue_neg_scores[rescue_hard]
        bm25_positive_rescue_loss = F.softplus(
            rescue_neg_scores[:, None]
            - rescue_pos_scores[None, :]
            + bm25_positive_rescue_margin,
        ).mean()
    explicit_admission_loss = scores.sum() * 0.0
    if explicit_admission_weight > 0.0:
        # M333 tests a stricter admission objective than generic pairwise
        # ranking: pull currently missed qrel positives above the exact false
        # positive families that hurt the final top-k. This keeps dense-teacher
        # rows as evidence, but does not treat non-qrel dense neighbors as
        # positives.
        positive_indices = torch.nonzero(positives, as_tuple=False).flatten()
        selected_positive_indices = positive_indices
        if explicit_admission_positive_cutoff > 0:
            order = torch.argsort(scores.detach(), descending=True)
            ranks = torch.empty_like(order)
            ranks[order] = torch.arange(
                1,
                int(order.numel()) + 1,
                device=scores.device,
            )
            missed = positive_indices[
                ranks[positive_indices] > explicit_admission_positive_cutoff
            ]
            if missed.numel() > 0:
                selected_positive_indices = missed
        selected_pos_scores = scores[selected_positive_indices]
        family_masks = [
            negatives & ((sources & 1) != 0),
            negatives & (((sources & 2) != 0) & ((sources & 1) == 0)),
            negatives & (teacher_scores > 0.0),
        ]
        family_losses: list[torch.Tensor] = []
        for mask in family_masks:
            family_indices = torch.nonzero(mask, as_tuple=False).flatten()
            if family_indices.numel() == 0:
                continue
            family_scores = scores[family_indices]
            if (
                explicit_admission_hard_negatives_per_family > 0
                and family_scores.numel()
                > explicit_admission_hard_negatives_per_family
            ):
                with torch.no_grad():
                    hard = torch.topk(
                        family_scores.detach(),
                        k=explicit_admission_hard_negatives_per_family,
                    ).indices
                family_scores = family_scores[hard]
            family_losses.append(F.softplus(
                family_scores[:, None]
                - selected_pos_scores[None, :]
                + explicit_admission_margin,
            ).mean())
        if family_losses:
            explicit_admission_loss = torch.stack(family_losses).mean()
    boundary_loss = scores.sum() * 0.0
    wanted_cutoffs = sorted({
        int(cutoff)
        for cutoff in boundary_cutoffs
        if int(cutoff) > 0
    })
    if boundary_weight > 0.0 and wanted_cutoffs:
        boundary_losses: list[torch.Tensor] = []
        # Boundary training should follow the current scorer's mistake surface:
        # use detached top-k non-qrels as negatives, then make qrel positives
        # beat those exact documents.  This directly targets final admission
        # rather than adding another static global hard-negative pool.
        order = torch.argsort(scores.detach(), descending=True)
        for cutoff in wanted_cutoffs:
            k = min(int(cutoff), int(order.numel()))
            if k <= 0:
                continue
            top_indices = order[:k]
            boundary_neg_indices = top_indices[negatives[top_indices]]
            if boundary_neg_indices.numel() == 0:
                continue
            if (
                boundary_negatives_per_cutoff > 0
                and boundary_neg_indices.numel() > boundary_negatives_per_cutoff
            ):
                # The boundary docs are already in current-score order. Keep
                # only the closest failing docs to preserve the objective while
                # reducing the per-query loss matrix.
                boundary_neg_indices = boundary_neg_indices[
                    :boundary_negatives_per_cutoff
                ]
            boundary_neg_scores = scores[boundary_neg_indices]
            boundary_losses.append(F.softplus(
                boundary_neg_scores[:, None]
                - pos_scores[None, :]
                + boundary_margin,
            ).mean())
        if boundary_losses:
            boundary_loss = torch.stack(boundary_losses).mean()
    rank_discount_admission_loss = scores.sum() * 0.0
    if rank_discount_admission_weight > 0.0:
        # Boundary loss treats each selected top-k false positive equally.
        # This term weights current high-rank non-qrels by DCG discount, making
        # mistakes near rank 1 more expensive than mistakes near rank 100.
        order = torch.argsort(scores.detach(), descending=True)
        cutoff = min(
            max(1, int(rank_discount_admission_cutoff)),
            int(order.numel()),
        )
        top_indices = order[:cutoff]
        neg_mask = negatives[top_indices]
        rank_neg_indices = top_indices[neg_mask]
        if rank_neg_indices.numel() > 0:
            if (
                rank_discount_admission_negatives > 0
                and rank_neg_indices.numel() > rank_discount_admission_negatives
            ):
                rank_neg_indices = rank_neg_indices[
                    :rank_discount_admission_negatives
                ]
            selected_positions = torch.nonzero(
                neg_mask,
                as_tuple=False,
            ).flatten()
            selected_positions = selected_positions[:rank_neg_indices.numel()]
            ranks = selected_positions.to(scores.dtype) + 1.0
            discounts = 1.0 / torch.log2(ranks + 1.0)
            discounts = discounts / discounts.mean().clamp_min(1.0e-6)
            rank_neg_scores = scores[rank_neg_indices]
            rank_losses = F.softplus(
                rank_neg_scores[:, None]
                - pos_scores[None, :]
                + rank_discount_admission_margin,
            )
            rank_discount_admission_loss = (
                rank_losses * discounts[:, None]
            ).mean()
    lambda_rank_loss = scores.sum() * 0.0
    if lambda_rank_weight > 0.0:
        # Binary LambdaRank approximation for the final top-k surface.  It
        # weights each positive-vs-current-top-negative pair by the NDCG@k
        # change that would result from swapping their current ranks.
        cutoff = min(max(1, int(lambda_rank_cutoff)), int(scores.numel()))
        order = torch.argsort(scores.detach(), descending=True)
        ranks = torch.empty_like(order)
        ranks[order] = torch.arange(
            1,
            int(order.numel()) + 1,
            device=scores.device,
        )
        top_indices = order[:cutoff]
        lambda_neg_indices = top_indices[negatives[top_indices]]
        if (
            lambda_rank_negatives > 0
            and lambda_neg_indices.numel() > lambda_rank_negatives
        ):
            lambda_neg_indices = lambda_neg_indices[:lambda_rank_negatives]
        pos_indices = torch.nonzero(positives, as_tuple=False).flatten()
        if lambda_neg_indices.numel() > 0 and pos_indices.numel() > 0:
            rank_values = ranks.to(scores.dtype)
            in_cutoff = rank_values <= float(cutoff)
            discounts = torch.where(
                in_cutoff,
                1.0 / torch.log2(rank_values + 1.0),
                torch.zeros_like(rank_values),
            )
            ideal_count = min(int(pos_indices.numel()), int(cutoff))
            ideal_positions = torch.arange(
                1,
                ideal_count + 1,
                device=scores.device,
                dtype=scores.dtype,
            )
            ideal_dcg = (
                1.0 / torch.log2(ideal_positions + 1.0)
            ).sum().clamp_min(1.0e-6)
            pos_discounts = discounts[pos_indices]
            neg_discounts = discounts[lambda_neg_indices]
            lambda_weights = (
                neg_discounts[:, None]
                - pos_discounts[None, :]
            ).abs() / ideal_dcg
            lambda_pair_losses = F.softplus(
                scores[lambda_neg_indices][:, None]
                - scores[pos_indices][None, :]
                + lambda_rank_margin,
            )
            lambda_rank_loss = (
                lambda_pair_losses * lambda_weights
            ).sum() / lambda_weights.sum().clamp_min(1.0e-6)
    neg_scores = source_balanced_negatives(
        neg_scores,
        sources[negatives],
        hard_negatives=hard_negatives,
        hard_negatives_per_source=hard_negatives_per_source,
    )
    if neg_scores.numel() == 0:
        return scores.sum() * 0.0
    pairwise = F.softplus(neg_scores[:, None] - pos_scores[None, :] + margin)
    base_distill = F.mse_loss(scores, anchor)
    return (
        listwise_weight * listwise
        + pairwise_weight * pairwise.mean()
        + base_distill_weight * base_distill
        + teacher_weight * teacher_loss
        + teacher_false_positive_weight * teacher_false_positive_loss
        + bm25_rescue_weight * bm25_positive_rescue_loss
        + explicit_admission_weight * explicit_admission_loss
        + boundary_weight * boundary_loss
        + rank_discount_admission_weight * rank_discount_admission_loss
        + lambda_rank_weight * lambda_rank_loss
    )


def query_loss_for_example(
    scores: torch.Tensor,
    example: QueryExample,
    *,
    args: argparse.Namespace,
    model: CandidatePoolScorer | None = None,
) -> torch.Tensor:
    adaptive_weight = None
    if args.adaptive_bm25_preservation_max_weight > 0.0:
        if model is None:
            raise ValueError('adaptive preservation requires a scorer model')
        adaptive_weight = model.adaptive_preservation_weight(
            example.features,
            example.sources,
            base_weight=args.adaptive_bm25_preservation_base_weight,
            max_weight=args.adaptive_bm25_preservation_max_weight,
        )
    return query_loss(
        scores,
        example.labels,
        example.anchor,
        example.sources,
        example.teacher_scores,
        temperature=args.temperature,
        pairwise_weight=args.pairwise_weight,
        listwise_weight=args.listwise_weight,
        base_distill_weight=args.base_distill_weight,
        teacher_weight=args.teacher_weight,
        teacher_temperature=args.teacher_temperature,
        teacher_false_positive_weight=args.teacher_false_positive_weight,
        teacher_false_positive_margin=args.teacher_false_positive_margin,
        bm25_positive_rescue_weight=args.bm25_positive_rescue_weight,
        adaptive_bm25_positive_rescue_weight=adaptive_weight,
        bm25_positive_rescue_margin=args.bm25_positive_rescue_margin,
        bm25_positive_rescue_hard_negatives=(
            args.bm25_positive_rescue_hard_negatives
        ),
        explicit_admission_weight=args.explicit_admission_weight,
        explicit_admission_margin=args.explicit_admission_margin,
        explicit_admission_positive_cutoff=(
            args.explicit_admission_positive_cutoff
        ),
        explicit_admission_hard_negatives_per_family=(
            args.explicit_admission_hard_negatives_per_family
        ),
        boundary_weight=args.boundary_weight,
        boundary_cutoffs=args.boundary_cutoff,
        boundary_margin=args.boundary_margin,
        boundary_negatives_per_cutoff=args.boundary_negatives_per_cutoff,
        rank_discount_admission_weight=args.rank_discount_admission_weight,
        rank_discount_admission_cutoff=args.rank_discount_admission_cutoff,
        rank_discount_admission_margin=args.rank_discount_admission_margin,
        rank_discount_admission_negatives=(
            args.rank_discount_admission_negatives
        ),
        lambda_rank_weight=args.lambda_rank_weight,
        lambda_rank_cutoff=args.lambda_rank_cutoff,
        lambda_rank_negatives=args.lambda_rank_negatives,
        lambda_rank_margin=args.lambda_rank_margin,
        margin=args.margin,
        hard_negatives=args.hard_negatives,
        hard_negatives_per_source=args.hard_negatives_per_source,
    )


def adaptive_preservation_stats(
    examples: Sequence[QueryExample],
    *,
    model: CandidatePoolScorer,
    args: argparse.Namespace,
) -> dict[str, float]:
    if args.adaptive_bm25_preservation_max_weight <= 0.0:
        return {}
    model.eval()
    values: list[float] = []
    bm25_heavy_values: list[float] = []
    atom_heavy_values: list[float] = []
    with torch.no_grad():
        for example in examples:
            weight = model.adaptive_preservation_weight(
                example.features,
                example.sources,
                base_weight=args.adaptive_bm25_preservation_base_weight,
                max_weight=args.adaptive_bm25_preservation_max_weight,
            )
            if weight is None:
                continue
            value = float(weight.item())
            values.append(value)
            bm25_ratio = float(
                ((example.sources == 1) | (example.sources == 3))
                .float()
                .mean()
                .item()
            )
            atom_ratio = float(
                ((example.sources == 2) | (example.sources == 3))
                .float()
                .mean()
                .item()
            )
            if bm25_ratio >= atom_ratio:
                bm25_heavy_values.append(value)
            else:
                atom_heavy_values.append(value)
    if not values:
        return {}
    return {
        'mean': average(values),
        'min': min(values),
        'max': max(values),
        'bm25_heavy_mean': average(bm25_heavy_values),
        'atom_heavy_mean': average(atom_heavy_values),
    }


def rankings_from_examples(
    examples: Sequence[QueryExample],
    *,
    model: CandidatePoolScorer,
    top_k: int,
    ranking_policy: str = 'score',
    ranking_core_quota: int = 0,
    ranking_anchor_alpha: float = 0.0,
    ranking_anchor_policy: str = '',
    ranking_anchor_low_alpha: float = 0.03,
    ranking_anchor_high_alpha: float = 0.18,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        batch_size = 128
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            score_rows = scorer_batch_scores(batch, model=model)
            for example, scores in zip(batch, score_rows):
                order = ranked_indices_for_policy(
                    example,
                    scores,
                    top_k=top_k,
                    ranking_policy=ranking_policy,
                    ranking_core_quota=ranking_core_quota,
                    ranking_anchor_alpha=ranking_anchor_alpha,
                    ranking_anchor_policy=ranking_anchor_policy,
                    ranking_anchor_low_alpha=ranking_anchor_low_alpha,
                    ranking_anchor_high_alpha=ranking_anchor_high_alpha,
                )
                rankings.append([
                    (example.doc_ids[index], float(scores[index].item()))
                    for index in order
                ])
    return rankings


def ranked_indices_for_policy(
    example: QueryExample,
    scores: torch.Tensor,
    *,
    top_k: int,
    ranking_policy: str,
    ranking_core_quota: int,
    ranking_anchor_alpha: float = 0.0,
    ranking_anchor_policy: str = '',
    ranking_anchor_low_alpha: float = 0.03,
    ranking_anchor_high_alpha: float = 0.18,
) -> list[int]:
    if ranking_anchor_policy:
        alpha = adaptive_anchor_alpha(
            example,
            policy=ranking_anchor_policy,
            low_alpha=ranking_anchor_low_alpha,
            high_alpha=ranking_anchor_high_alpha,
        )
        effective_scores = scores + alpha * example.anchor.to(scores.device)
    elif ranking_anchor_alpha != 0.0:
        effective_scores = (
            scores
            + float(ranking_anchor_alpha) * example.anchor.to(scores.device)
        )
    else:
        effective_scores = scores
    score_order = torch.argsort(
        effective_scores,
        descending=True,
    ).cpu().tolist()
    if ranking_policy == 'score':
        return score_order[:top_k]
    if ranking_policy != 'core_quota':
        raise ValueError(f'unknown ranking_policy={ranking_policy}')
    if example.core_mask is None or ranking_core_quota <= 0:
        return score_order[:top_k]
    core_mask = example.core_mask.detach().cpu()
    core_quota = min(int(ranking_core_quota), int(top_k))
    selected: list[int] = []
    selected_set: set[int] = set()
    for index in score_order:
        if bool(core_mask[index]):
            selected.append(index)
            selected_set.add(index)
            if len(selected) >= core_quota:
                break
    for index in score_order:
        if index not in selected_set:
            selected.append(index)
            if len(selected) >= top_k:
                break
    return selected[:top_k]


def adaptive_anchor_alpha(
    example: QueryExample,
    *,
    policy: str,
    low_alpha: float,
    high_alpha: float,
) -> float:
    stats = query_anchor_policy_features(example)
    use_high = False
    if policy == 'bm25_heavy':
        use_high = stats['bm25_ratio'] >= stats['atom_ratio']
    elif policy == 'atom_heavy':
        use_high = stats['atom_ratio'] > stats['bm25_ratio']
    elif policy == 'overlap_heavy':
        use_high = stats['overlap_ratio'] >= 0.10
    elif policy == 'anchor_spread':
        use_high = stats['anchor_spread'] >= 0.10
    elif policy == 'bm25_or_overlap':
        use_high = (
            stats['bm25_ratio'] >= stats['atom_ratio']
            or stats['overlap_ratio'] >= 0.10
        )
    elif policy == 'teacher_overlap':
        use_high = stats['teacher_ratio'] >= 0.05
    else:
        raise ValueError(f'unknown anchor policy={policy}')
    return float(high_alpha if use_high else low_alpha)


def query_anchor_policy_features(example: QueryExample) -> dict[str, float]:
    sources = example.sources.detach().cpu()
    count = max(1, int(sources.numel()))
    bm25_mask = (sources & 1) != 0
    atom_mask = (sources & 2) != 0
    teacher_mask = (sources & 4) != 0
    anchor = example.anchor.detach().cpu()
    if anchor.numel() == 0:
        anchor_spread = 0.0
    else:
        k = min(20, int(anchor.numel()))
        top_values = torch.topk(anchor, k=k).values
        anchor_spread = float(top_values[0].item() - top_values.mean().item())
    return {
        'bm25_ratio': float(bm25_mask.float().mean().item()),
        'atom_ratio': float(atom_mask.float().mean().item()),
        'overlap_ratio': float((bm25_mask & atom_mask).float().mean().item()),
        'teacher_ratio': float(teacher_mask.float().mean().item()),
        'anchor_spread': anchor_spread,
        'candidate_count': float(count),
    }


def adaptive_anchor_policy_stats(
    examples: Sequence[QueryExample],
    *,
    policy: str,
    low_alpha: float,
    high_alpha: float,
) -> dict[str, float]:
    if not examples:
        return {}
    values: list[float] = []
    features: dict[str, list[float]] = defaultdict(list)
    for example in examples:
        value = adaptive_anchor_alpha(
            example,
            policy=policy,
            low_alpha=low_alpha,
            high_alpha=high_alpha,
        )
        values.append(value)
        for key, feature_value in query_anchor_policy_features(example).items():
            features[key].append(float(feature_value))
    high_count = sum(1 for value in values if value == float(high_alpha))
    output = {
        'queries': float(len(examples)),
        'high_alpha_query_rate': high_count / max(1, len(examples)),
        'mean_alpha': average(values),
        'low_alpha': float(low_alpha),
        'high_alpha': float(high_alpha),
    }
    for key, vals in features.items():
        output[f'mean_{key}'] = average(vals)
    return output


LEARNED_ANCHOR_FEATURE_NAMES = (
    'bm25_ratio',
    'atom_ratio',
    'overlap_ratio',
    'teacher_ratio',
    'anchor_spread',
    'log_candidate_count',
    'anchor_mean',
    'anchor_std',
    'anchor_top20_mean',
    'score_std',
    'score_top20_spread',
    'score_anchor_corr',
    'score_anchor_top10_overlap',
    'score_anchor_top20_overlap',
    'low_high_top20_overlap',
    'low_high_top100_overlap',
)


def ranking_metrics_for_order(
    example: QueryExample,
    order: Sequence[int],
    *,
    qrels_by_query: Mapping[str, set[str]],
    top_k: int,
) -> dict[str, float]:
    relevant = qrels_by_query.get(qualified_example_query_id(example), set())
    if not relevant:
        return {metric: 0.0 for metric in METRICS}
    hits = 0
    average_precision_sum = 0.0
    reciprocal_rank = 0.0
    dcg = 0.0
    max_rank = min(int(top_k), len(order))
    for rank, index in enumerate(order[:max_rank], start=1):
        doc_id = example.doc_ids[index]
        if doc_id not in relevant:
            continue
        hits += 1
        average_precision_sum += hits / rank
        if reciprocal_rank == 0.0 and rank <= 20:
            reciprocal_rank = 1.0 / rank
        if rank <= 10:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), 10)
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    return {
        'recall_at_100': hits / max(1, len(relevant)),
        'mrr_at_20': reciprocal_rank,
        'ndcg_at_10': dcg / max(1.0e-8, ideal_dcg),
        'map_at_100': average_precision_sum / max(1, len(relevant)),
    }


def learned_anchor_objective_score(
    metrics: Mapping[str, float],
    *,
    objective: str,
) -> float:
    if objective == 'ndcg_map':
        return float(metrics['ndcg_at_10'] + metrics['map_at_100'])
    if objective == 'ndcg':
        return float(metrics['ndcg_at_10'])
    if objective == 'map':
        return float(metrics['map_at_100'])
    if objective == 'mrr':
        return float(metrics['mrr_at_20'])
    if objective == 'recall':
        return float(metrics['recall_at_100'])
    raise ValueError(f'unknown learned anchor objective={objective}')


def index_overlap(
    left: Sequence[int],
    right: Sequence[int],
    *,
    k: int,
) -> float:
    left_set = set(left[:k])
    right_set = set(right[:k])
    if not left_set and not right_set:
        return 1.0
    return len(left_set & right_set) / max(1, len(left_set | right_set))


def topk_mean(values: torch.Tensor, *, k: int) -> float:
    if values.numel() == 0:
        return 0.0
    top_values = torch.topk(values.detach().cpu(), k=min(k, values.numel())).values
    return float(top_values.mean().item())


def vector_std(values: torch.Tensor) -> float:
    if values.numel() <= 1:
        return 0.0
    return float(values.detach().float().cpu().std(unbiased=False).item())


def score_anchor_correlation(scores: torch.Tensor, anchor: torch.Tensor) -> float:
    if scores.numel() <= 1 or anchor.numel() <= 1:
        return 0.0
    score_values = scores.detach().float().cpu()
    anchor_values = anchor.detach().float().cpu()
    score_centered = score_values - score_values.mean()
    anchor_centered = anchor_values - anchor_values.mean()
    denom = torch.linalg.vector_norm(score_centered)
    denom *= torch.linalg.vector_norm(anchor_centered)
    if float(denom.item()) <= 1.0e-8:
        return 0.0
    return float(torch.dot(score_centered, anchor_centered).item() / denom.item())


def query_learned_anchor_features(
    example: QueryExample,
    scores: torch.Tensor,
    *,
    low_order: Sequence[int],
    high_order: Sequence[int],
) -> torch.Tensor:
    stats = query_anchor_policy_features(example)
    score_values = scores.detach().float().cpu()
    anchor_values = example.anchor.detach().float().cpu()
    score_order = torch.argsort(score_values, descending=True).cpu().tolist()
    anchor_order = torch.argsort(anchor_values, descending=True).cpu().tolist()
    score_top = torch.topk(
        score_values,
        k=min(20, max(1, score_values.numel())),
    ).values
    score_spread = 0.0
    if score_top.numel() > 0:
        score_spread = float(score_top[0].item() - score_top.mean().item())
    values = [
        float(stats['bm25_ratio']),
        float(stats['atom_ratio']),
        float(stats['overlap_ratio']),
        float(stats['teacher_ratio']),
        float(stats['anchor_spread']),
        math.log1p(float(stats['candidate_count'])),
        float(anchor_values.mean().item()) if anchor_values.numel() else 0.0,
        vector_std(anchor_values),
        topk_mean(anchor_values, k=20),
        vector_std(score_values),
        score_spread,
        score_anchor_correlation(score_values, anchor_values),
        index_overlap(score_order, anchor_order, k=10),
        index_overlap(score_order, anchor_order, k=20),
        index_overlap(low_order, high_order, k=20),
        index_overlap(low_order, high_order, k=100),
    ]
    return torch.tensor(values, dtype=torch.float32)


def learned_anchor_label_row(
    example: QueryExample,
    scores: torch.Tensor,
    *,
    qrels_by_query: Mapping[str, set[str]],
    objective: str,
    low_alpha: float,
    high_alpha: float,
    min_delta: float,
    top_k: int,
    ranking_policy: str,
    ranking_core_quota: int,
) -> tuple[torch.Tensor, int, float]:
    low_order = ranked_indices_for_policy(
        example,
        scores,
        top_k=top_k,
        ranking_policy=ranking_policy,
        ranking_core_quota=ranking_core_quota,
        ranking_anchor_alpha=low_alpha,
    )
    high_order = ranked_indices_for_policy(
        example,
        scores,
        top_k=top_k,
        ranking_policy=ranking_policy,
        ranking_core_quota=ranking_core_quota,
        ranking_anchor_alpha=high_alpha,
    )
    low_metrics = ranking_metrics_for_order(
        example,
        low_order,
        qrels_by_query=qrels_by_query,
        top_k=top_k,
    )
    high_metrics = ranking_metrics_for_order(
        example,
        high_order,
        qrels_by_query=qrels_by_query,
        top_k=top_k,
    )
    delta = (
        learned_anchor_objective_score(high_metrics, objective=objective)
        - learned_anchor_objective_score(low_metrics, objective=objective)
    )
    label = 1 if delta > float(min_delta) else 0
    features = query_learned_anchor_features(
        example,
        scores,
        low_order=low_order,
        high_order=high_order,
    )
    return features, label, float(delta)


def train_learned_anchor_policy(
    examples: Sequence[QueryExample],
    *,
    model: CandidatePoolScorer,
    qrels_by_query: Mapping[str, set[str]],
    objective: str,
    low_alpha: float,
    high_alpha: float,
    min_delta: float,
    top_k: int,
    ranking_policy: str,
    ranking_core_quota: int,
    epochs: int,
    learning_rate: float,
    l2: float,
) -> dict[str, Any]:
    rows: list[torch.Tensor] = []
    labels: list[int] = []
    deltas: list[float] = []
    model.eval()
    with torch.no_grad():
        batch_size = 128
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            score_rows = scorer_batch_scores(batch, model=model)
            for example, scores in zip(batch, score_rows):
                features, label, delta = learned_anchor_label_row(
                    example,
                    scores,
                    qrels_by_query=qrels_by_query,
                    objective=objective,
                    low_alpha=low_alpha,
                    high_alpha=high_alpha,
                    min_delta=min_delta,
                    top_k=top_k,
                    ranking_policy=ranking_policy,
                    ranking_core_quota=ranking_core_quota,
                )
                rows.append(features)
                labels.append(label)
                deltas.append(delta)
    if not rows:
        return {
            'objective': objective,
            'feature_names': list(LEARNED_ANCHOR_FEATURE_NAMES),
            'constant_alpha': float(low_alpha),
            'low_alpha': float(low_alpha),
            'high_alpha': float(high_alpha),
            'train_queries': 0.0,
            'label_positive_rate': 0.0,
        }
    positive_rate = sum(labels) / max(1, len(labels))
    if positive_rate == 0.0 or positive_rate == 1.0:
        constant_alpha = high_alpha if positive_rate == 1.0 else low_alpha
        return {
            'objective': objective,
            'feature_names': list(LEARNED_ANCHOR_FEATURE_NAMES),
            'constant_alpha': float(constant_alpha),
            'low_alpha': float(low_alpha),
            'high_alpha': float(high_alpha),
            'train_queries': float(len(labels)),
            'label_positive_rate': float(positive_rate),
            'mean_train_delta': average(deltas),
        }
    features = torch.stack(rows)
    mean = features.mean(dim=0)
    std = features.std(dim=0)
    std = torch.where(std < 1.0e-6, torch.ones_like(std), std)
    normalized = (features - mean) / std
    targets = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
    gate = nn.Linear(normalized.shape[1], 1)
    pos = float(sum(labels))
    neg = float(len(labels) - sum(labels))
    pos_weight = torch.tensor([neg / max(1.0, pos)], dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        gate.parameters(),
        lr=float(learning_rate),
        weight_decay=float(l2),
    )
    for _epoch in range(max(1, int(epochs))):
        optimizer.zero_grad(set_to_none=True)
        logits = gate(normalized)
        loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=pos_weight,
        )
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = gate(normalized)
        probs = torch.sigmoid(logits).squeeze(1)
        predictions = (probs >= 0.5).long()
        label_tensor = torch.tensor(labels, dtype=torch.long)
        accuracy = float((predictions == label_tensor).float().mean().item())
        predicted_high_rate = float(predictions.float().mean().item())
    weight = gate.weight.detach().cpu().squeeze(0)
    bias = float(gate.bias.detach().cpu().item())
    return {
        'objective': objective,
        'feature_names': list(LEARNED_ANCHOR_FEATURE_NAMES),
        'weights': [float(value) for value in weight.tolist()],
        'bias': bias,
        'mean': [float(value) for value in mean.tolist()],
        'std': [float(value) for value in std.tolist()],
        'low_alpha': float(low_alpha),
        'high_alpha': float(high_alpha),
        'min_delta': float(min_delta),
        'train_queries': float(len(labels)),
        'label_positive_rate': float(positive_rate),
        'predicted_high_rate': predicted_high_rate,
        'train_accuracy': accuracy,
        'mean_train_delta': average(deltas),
        'mean_positive_delta': average([
            delta for delta, label in zip(deltas, labels) if label == 1
        ]),
        'mean_negative_delta': average([
            delta for delta, label in zip(deltas, labels) if label == 0
        ]),
    }


def learned_anchor_probability(
    example: QueryExample,
    scores: torch.Tensor,
    *,
    policy: Mapping[str, Any],
    top_k: int,
    ranking_policy: str,
    ranking_core_quota: int,
) -> float | None:
    constant_alpha = policy.get('constant_alpha')
    if constant_alpha is not None:
        return None
    low_alpha = float(policy['low_alpha'])
    high_alpha = float(policy['high_alpha'])
    low_order = ranked_indices_for_policy(
        example,
        scores,
        top_k=top_k,
        ranking_policy=ranking_policy,
        ranking_core_quota=ranking_core_quota,
        ranking_anchor_alpha=low_alpha,
    )
    high_order = ranked_indices_for_policy(
        example,
        scores,
        top_k=top_k,
        ranking_policy=ranking_policy,
        ranking_core_quota=ranking_core_quota,
        ranking_anchor_alpha=high_alpha,
    )
    features = query_learned_anchor_features(
        example,
        scores,
        low_order=low_order,
        high_order=high_order,
    )
    mean = torch.tensor(policy['mean'], dtype=torch.float32)
    std = torch.tensor(policy['std'], dtype=torch.float32)
    weights = torch.tensor(policy['weights'], dtype=torch.float32)
    bias = float(policy['bias'])
    logit = float(torch.dot((features - mean) / std, weights).item() + bias)
    return float(torch.sigmoid(torch.tensor(logit)).item())


def learned_anchor_alpha(
    example: QueryExample,
    scores: torch.Tensor,
    *,
    policy: Mapping[str, Any],
    threshold: float,
    top_k: int,
    ranking_policy: str,
    ranking_core_quota: int,
) -> float:
    constant_alpha = policy.get('constant_alpha')
    if constant_alpha is not None:
        return float(constant_alpha)
    low_alpha = float(policy['low_alpha'])
    high_alpha = float(policy['high_alpha'])
    probability = learned_anchor_probability(
        example,
        scores,
        policy=policy,
        top_k=top_k,
        ranking_policy=ranking_policy,
        ranking_core_quota=ranking_core_quota,
    )
    if probability is None:
        return low_alpha
    return high_alpha if probability >= float(threshold) else low_alpha


def learned_anchor_rankings_from_examples(
    examples: Sequence[QueryExample],
    *,
    model: CandidatePoolScorer,
    policy: Mapping[str, Any],
    threshold: float,
    top_k: int,
    ranking_policy: str,
    ranking_core_quota: int,
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        batch_size = 128
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            score_rows = scorer_batch_scores(batch, model=model)
            for example, scores in zip(batch, score_rows):
                alpha = learned_anchor_alpha(
                    example,
                    scores,
                    policy=policy,
                    threshold=threshold,
                    top_k=top_k,
                    ranking_policy=ranking_policy,
                    ranking_core_quota=ranking_core_quota,
                )
                effective_scores = (
                    scores + alpha * example.anchor.to(scores.device)
                )
                score_order = torch.argsort(
                    effective_scores,
                    descending=True,
                ).cpu().tolist()
                if ranking_policy == 'score':
                    order = score_order[:top_k]
                elif ranking_policy == 'core_quota':
                    order = ranked_indices_for_policy(
                        example,
                        scores,
                        top_k=top_k,
                        ranking_policy=ranking_policy,
                        ranking_core_quota=ranking_core_quota,
                        ranking_anchor_alpha=alpha,
                    )
                else:
                    raise ValueError(f'unknown ranking_policy={ranking_policy}')
                rankings.append([
                    (example.doc_ids[index], float(scores[index].item()))
                    for index in order
                ])
    return rankings


def evaluate_learned_anchor_examples(
    examples: Sequence[QueryExample],
    *,
    model: CandidatePoolScorer,
    policy: Mapping[str, Any],
    threshold: float,
    qrels_by_query: Mapping[str, set[str]],
    top_k: int,
    ranking_policy: str,
    ranking_core_quota: int,
) -> dict[str, float]:
    query_ids = [qualified_example_query_id(example) for example in examples]
    rankings = learned_anchor_rankings_from_examples(
        examples,
        model=model,
        policy=policy,
        threshold=threshold,
        top_k=top_k,
        ranking_policy=ranking_policy,
        ranking_core_quota=ranking_core_quota,
    )
    return evaluate(query_ids, rankings, qrels_by_query, top_k=top_k)


def learned_anchor_policy_stats(
    examples: Sequence[QueryExample],
    *,
    model: CandidatePoolScorer,
    policy: Mapping[str, Any],
    threshold: float,
    top_k: int,
    ranking_policy: str,
    ranking_core_quota: int,
) -> dict[str, float]:
    if not examples:
        return {}
    values: list[float] = []
    probabilities: list[float] = []
    model.eval()
    with torch.no_grad():
        batch_size = 128
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            score_rows = scorer_batch_scores(batch, model=model)
            for example, scores in zip(batch, score_rows):
                probability = learned_anchor_probability(
                    example,
                    scores,
                    policy=policy,
                    top_k=top_k,
                    ranking_policy=ranking_policy,
                    ranking_core_quota=ranking_core_quota,
                )
                if probability is not None:
                    probabilities.append(probability)
                values.append(learned_anchor_alpha(
                    example,
                    scores,
                    policy=policy,
                    threshold=threshold,
                    top_k=top_k,
                    ranking_policy=ranking_policy,
                    ranking_core_quota=ranking_core_quota,
                ))
    high_alpha = float(policy['high_alpha'])
    high_count = sum(1 for value in values if value == high_alpha)
    return {
        'queries': float(len(values)),
        'high_alpha_query_rate': high_count / max(1, len(values)),
        'mean_alpha': average(values),
        'threshold': float(threshold),
        'mean_high_probability': average(probabilities),
        'low_alpha': float(policy['low_alpha']),
        'high_alpha': high_alpha,
    }


def oracle_rankings_from_examples(
    examples: Sequence[QueryExample],
    *,
    top_k: int,
) -> list[list[tuple[str, float]]]:
    rankings: list[list[tuple[str, float]]] = []
    for example in examples:
        order = sorted(
            range(len(example.doc_ids)),
            key=lambda index: (
                float(example.labels[index].item()),
                float(example.anchor[index].item()),
                example.doc_ids[index],
            ),
            reverse=True,
        )[:top_k]
        rankings.append([
            (
                example.doc_ids[index],
                float(example.labels[index].item())
                + 1.0e-6 * float(example.anchor[index].item()),
            )
            for index in order
        ])
    return rankings


def evaluate_examples(
    examples: Sequence[QueryExample],
    *,
    model: CandidatePoolScorer,
    qrels_by_query: Mapping[str, set[str]],
    top_k: int,
    ranking_policy: str = 'score',
    ranking_core_quota: int = 0,
    ranking_anchor_alpha: float = 0.0,
    ranking_anchor_policy: str = '',
    ranking_anchor_low_alpha: float = 0.03,
    ranking_anchor_high_alpha: float = 0.18,
) -> dict[str, float]:
    query_ids = [qualified_example_query_id(example) for example in examples]
    rankings = rankings_from_examples(
        examples,
        model=model,
        top_k=top_k,
        ranking_policy=ranking_policy,
        ranking_core_quota=ranking_core_quota,
        ranking_anchor_alpha=ranking_anchor_alpha,
        ranking_anchor_policy=ranking_anchor_policy,
        ranking_anchor_low_alpha=ranking_anchor_low_alpha,
        ranking_anchor_high_alpha=ranking_anchor_high_alpha,
    )
    return evaluate(query_ids, rankings, qrels_by_query, top_k=top_k)


def evaluate_oracle_examples(
    examples: Sequence[QueryExample],
    *,
    qrels_by_query: Mapping[str, set[str]],
    top_k: int,
) -> dict[str, float]:
    query_ids = [qualified_example_query_id(example) for example in examples]
    rankings = oracle_rankings_from_examples(examples, top_k=top_k)
    return evaluate(query_ids, rankings, qrels_by_query, top_k=top_k)


def rank_by_doc(ranking: Sequence[tuple[str, float]]) -> dict[str, int]:
    return {
        doc_id: rank
        for rank, (doc_id, _score) in enumerate(ranking, start=1)
    }


def sorted_teacher_docs(
    teacher_scores: Mapping[str, float] | None,
) -> list[str]:
    if not teacher_scores:
        return []
    return [
        doc_id
        for doc_id, _score in sorted(
            teacher_scores.items(),
            key=lambda item: (-float(item[1]), item[0]),
        )
    ]


def add_diagnostic_example(
    output: dict[str, Any],
    category: str,
    example: QueryExample,
    *,
    best_relevant_rank: int | None,
    learned_top_docs: Sequence[str],
    teacher_top_docs: Sequence[str],
    max_examples: int,
) -> None:
    entry = output.setdefault(category, {'count': 0, 'examples': []})
    entry['count'] += 1
    if len(entry['examples']) >= max_examples:
        return
    entry['examples'].append({
        'dataset': example.dataset,
        'query_id': example.query_id,
        'best_relevant_rank': best_relevant_rank,
        'learned_top5': list(learned_top_docs[:5]),
        'teacher_top5': list(teacher_top_docs[:5]),
    })


def query_diagnostics(
    examples: Sequence[QueryExample],
    *,
    model: CandidatePoolScorer,
    qrels_by_query: Mapping[str, set[str]],
    teacher_rankings: Mapping[str, Mapping[str, float]] | None,
    top_k: int,
    max_examples: int,
) -> dict[str, Any]:
    rankings = rankings_from_examples(
        examples,
        model=model,
        top_k=top_k,
    )
    categories: dict[str, Any] = {}
    summary = {
        'queries': 0,
        'queries_with_relevant_in_top10': 0,
        'queries_with_relevant_in_top20': 0,
        'queries_with_teacher_relevant_in_top10': 0,
        'avg_best_relevant_rank': 0.0,
    }
    best_ranks: list[float] = []
    for example, ranking in zip(examples, rankings):
        summary['queries'] += 1
        relevant = qrels_by_query.get(qualified_example_query_id(example), set())
        learned_docs = [doc_id for doc_id, _score in ranking]
        learned_rank = rank_by_doc(ranking)
        teacher_scores = (
            teacher_rankings.get(example.query_id, {})
            if teacher_rankings is not None
            else {}
        )
        teacher_docs = sorted_teacher_docs(teacher_scores)
        relevant_ranks = [
            learned_rank[doc_id]
            for doc_id in relevant
            if doc_id in learned_rank
        ]
        best_relevant_rank = min(relevant_ranks) if relevant_ranks else None
        if best_relevant_rank is not None:
            best_ranks.append(float(best_relevant_rank))
        if best_relevant_rank is not None and best_relevant_rank <= 10:
            summary['queries_with_relevant_in_top10'] += 1
        if best_relevant_rank is not None and best_relevant_rank <= 20:
            summary['queries_with_relevant_in_top20'] += 1
        teacher_top10 = set(teacher_docs[:10])
        if teacher_top10 & relevant:
            summary['queries_with_teacher_relevant_in_top10'] += 1
        if best_relevant_rank is None or best_relevant_rank > 20:
            add_diagnostic_example(
                categories,
                'qrel_admitted_but_ranked_low',
                example,
                best_relevant_rank=best_relevant_rank,
                learned_top_docs=learned_docs,
                teacher_top_docs=teacher_docs,
                max_examples=max_examples,
            )
        if teacher_top10 & relevant and (
            best_relevant_rank is None or best_relevant_rank > 10
        ):
            add_diagnostic_example(
                categories,
                'teacher_qrel_top10_lost',
                example,
                best_relevant_rank=best_relevant_rank,
                learned_top_docs=learned_docs,
                teacher_top_docs=teacher_docs,
                max_examples=max_examples,
            )
        source_by_doc = {
            doc_id: int(source)
            for doc_id, source in zip(
                example.doc_ids,
                example.sources.detach().cpu().tolist(),
            )
        }
        suppressed_bm25 = [
            doc_id
            for doc_id in relevant
            if (source_by_doc.get(doc_id, 0) & 1) != 0
            and learned_rank.get(doc_id, top_k + 1) > 20
        ]
        if suppressed_bm25:
            add_diagnostic_example(
                categories,
                'bm25_supported_relevant_suppressed',
                example,
                best_relevant_rank=best_relevant_rank,
                learned_top_docs=learned_docs,
                teacher_top_docs=teacher_docs,
                max_examples=max_examples,
            )
        semantic_false_positive = [
            doc_id
            for doc_id in learned_docs[:10]
            if doc_id not in relevant
            and float(teacher_scores.get(doc_id, 0.0)) > 0.0
        ]
        if semantic_false_positive and (
            best_relevant_rank is None or best_relevant_rank > 10
        ):
            add_diagnostic_example(
                categories,
                'semantic_false_positive_over_ranked',
                example,
                best_relevant_rank=best_relevant_rank,
                learned_top_docs=learned_docs,
                teacher_top_docs=teacher_docs,
                max_examples=max_examples,
            )
    if best_ranks:
        summary['avg_best_relevant_rank'] = average(best_ranks)
    return {
        'summary': summary,
        'categories': categories,
    }


def candidate_pool_cost(examples: Sequence[QueryExample]) -> dict[str, float]:
    if not examples:
        return {
            'avg_candidate_docs': 0.0,
            'positive_query_rate': 0.0,
        }
    source_counts: Counter[int] = Counter()
    source_total = 0
    bm25_present = 0
    atom_present = 0
    teacher_present = 0
    teacher_hits = 0
    teacher_queries = 0
    teacher_mass = 0.0
    for example in examples:
        values = example.sources.detach().cpu().tolist()
        source_counts.update(int(value) for value in values)
        source_total += len(values)
        bm25_present += sum(1 for value in values if (int(value) & 1) != 0)
        atom_present += sum(1 for value in values if (int(value) & 2) != 0)
        teacher_present += sum(1 for value in values if (int(value) & 4) != 0)
        teacher_sum = float(example.teacher_scores.sum().item())
        if teacher_sum > 0.0:
            teacher_queries += 1
            teacher_hits += int((example.teacher_scores > 0.0).sum().item())
            teacher_mass += teacher_sum
    source_total = max(1, source_total)
    return {
        'avg_candidate_docs': average([
            len(example.doc_ids)
            for example in examples
        ]),
        'positive_query_rate': average([
            1.0 if float(example.labels.sum().item()) > 0.0 else 0.0
            for example in examples
        ]),
        'forced_only_ratio': float(source_counts.get(0, 0)) / source_total,
        'bm25_only_ratio': float(source_counts.get(1, 0)) / source_total,
        'atom_only_ratio': float(source_counts.get(2, 0)) / source_total,
        'bm25_atom_ratio': float(source_counts.get(3, 0)) / source_total,
        'teacher_only_ratio': float(source_counts.get(4, 0)) / source_total,
        'bm25_present_ratio': float(bm25_present) / source_total,
        'atom_present_ratio': float(atom_present) / source_total,
        'teacher_present_ratio': float(teacher_present) / source_total,
        'teacher_query_rate': float(teacher_queries) / max(1, len(examples)),
        'avg_teacher_docs_in_pool': float(teacher_hits) / max(1, len(examples)),
        'avg_teacher_mass_in_pool': float(teacher_mass) / max(1, len(examples)),
    }


def surface_cache_config(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    checkpoint = args.checkpoint_path
    stat = checkpoint.stat()
    return {
        'dataset': dataset,
        'checkpoint_path': str(checkpoint),
        'checkpoint_size': int(stat.st_size),
        'checkpoint_mtime_ns': int(stat.st_mtime_ns),
        'model_id': str(args.model_id),
        'max_length': int(args.max_length),
        'doc_post_active_k': int(args.doc_post_active_k),
        'query_post_active_k': int(args.query_post_active_k),
    }


def surface_cache_path(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> Path | None:
    if args.surface_cache_dir is None:
        return None
    checkpoint_name = args.checkpoint_path.stem.replace('/', '_')
    return (
        args.surface_cache_dir
        / f'{dataset}_{checkpoint_name}_'
        f'd{args.doc_post_active_k}_q{args.query_post_active_k}_'
        f'ml{args.max_length}.pt'
    )


def load_surface_cache(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> tuple[
    list[list[tuple[int, float]]],
    list[list[tuple[int, float]]],
] | None:
    path = surface_cache_path(dataset=dataset, args=args)
    if path is None or not path.exists():
        return None
    payload = torch.load(path, map_location='cpu', weights_only=False)
    expected = surface_cache_config(dataset=dataset, args=args)
    if payload.get('config') != expected:
        log(f'ignore stale surface cache dataset={dataset} path={path}')
        return None
    log(f'load surface cache dataset={dataset} path={path}')
    return payload['doc_vectors'], payload['query_vectors']


def write_surface_cache(
    *,
    dataset: str,
    args: argparse.Namespace,
    doc_vectors: Sequence[Sequence[tuple[int, float]]],
    query_vectors: Sequence[Sequence[tuple[int, float]]],
) -> None:
    path = surface_cache_path(dataset=dataset, args=args)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    torch.save(
        {
            'config': surface_cache_config(dataset=dataset, args=args),
            'doc_vectors': [list(vector) for vector in doc_vectors],
            'query_vectors': [list(vector) for vector in query_vectors],
        },
        tmp_path,
    )
    tmp_path.replace(path)
    log(f'wrote surface cache dataset={dataset} path={path}')


def input_file_stat(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path),
        'size': int(stat.st_size),
        'mtime_ns': int(stat.st_mtime_ns),
    }


def candidate_cache_config(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    root = args.datasets_root / dataset
    config = {
        **surface_cache_config(dataset=dataset, args=args),
        'candidate_k': int(args.candidate_k),
        'bm25_k1': float(args.bm25_k1),
        'bm25_b': float(args.bm25_b),
        'teacher_candidate_k': int(args.teacher_candidate_k),
        'teacher_candidate_split': str(args.teacher_candidate_split),
        'unified_candidate_scale': [
            float(value)
            for value in args.unified_candidate_scale
        ],
        'max_atom_df_ratio': [
            float(value)
            for value in (args.max_atom_df_ratio or [1.0, 0.75, 0.5, 0.25])
        ],
        'candidate_feature_schema_version': CANDIDATE_FEATURE_SCHEMA_VERSION,
        'documents': input_file_stat(root / 'documents.input.jsonl'),
        'queries': input_file_stat(root / 'queries.input.jsonl'),
    }
    if int(args.feature_rank_reference_k) > 0:
        config['feature_rank_reference_k'] = int(args.feature_rank_reference_k)
    if int(args.feature_core_k) > 0:
        config['feature_core_k'] = int(args.feature_core_k)
    if args.ranking_policy != 'score':
        config['ranking_policy'] = str(args.ranking_policy)
        config['ranking_core_quota'] = int(args.ranking_core_quota)
    return config


def candidate_cache_path(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> Path | None:
    if args.candidate_cache_dir is None:
        return None
    checkpoint_name = args.checkpoint_path.stem.replace('/', '_')
    ratios = '_'.join(
        str(value).replace('.', 'p')
        for value in (args.max_atom_df_ratio or [1.0, 0.75, 0.5, 0.25])
    )
    unified = '_'.join(
        str(value).replace('.', 'p')
        for value in args.unified_candidate_scale
    ) or 'none'
    teacher = (
        f'teacher_{args.teacher_candidate_split}_'
        f'{int(args.teacher_candidate_k)}'
    )
    rank_ref = ''
    if int(args.feature_rank_reference_k) > 0:
        rank_ref = f'_fr{int(args.feature_rank_reference_k)}'
    core_ref = ''
    if int(args.feature_core_k) > 0:
        core_ref = f'_fc{int(args.feature_core_k)}'
    ranking_ref = ''
    if args.ranking_policy != 'score':
        ranking_ref = (
            f'_rp{args.ranking_policy}_rq{int(args.ranking_core_quota)}'
        )
    return (
        args.candidate_cache_dir
        / f'{dataset}_{checkpoint_name}_'
        f'd{args.doc_post_active_k}_q{args.query_post_active_k}_'
        f'ml{args.max_length}_ck{args.candidate_k}_'
        f'bm25_{args.bm25_k1:g}_{args.bm25_b:g}_'
        f'unified_{unified}_{teacher}{rank_ref}{core_ref}'
        f'{ranking_ref}_df_{ratios}.pt'
    )


def load_candidate_cache(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    path = candidate_cache_path(dataset=dataset, args=args)
    if path is None or not path.exists():
        return None
    payload = torch.load(path, map_location='cpu', weights_only=False)
    expected = candidate_cache_config(dataset=dataset, args=args)
    if payload.get('config') != expected:
        log(f'ignore stale candidate cache dataset={dataset} path={path}')
        return None
    log(f'load candidate cache dataset={dataset} path={path}')
    return payload['surface']


def write_candidate_cache(
    *,
    dataset: str,
    args: argparse.Namespace,
    surface: Mapping[str, Any],
) -> None:
    path = candidate_cache_path(dataset=dataset, args=args)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    torch.save(
        {
            'config': candidate_cache_config(dataset=dataset, args=args),
            'surface': dict(surface),
        },
        tmp_path,
    )
    tmp_path.replace(path)
    log(f'wrote candidate cache dataset={dataset} path={path}')


def candidate_cache_files_present(
    *,
    datasets: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
) -> bool:
    if args.candidate_cache_dir is None:
        return False
    for dataset_info in datasets:
        path = candidate_cache_path(
            dataset=str(dataset_info['dataset']),
            args=args,
        )
        if path is None or not path.exists():
            return False
    return True


def surface_cache_files_present(
    *,
    datasets: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
) -> bool:
    if args.surface_cache_dir is None:
        return False
    for dataset_info in datasets:
        path = surface_cache_path(
            dataset=str(dataset_info['dataset']),
            args=args,
        )
        if path is None or not path.exists():
            return False
    return True


def train_scorer(
    train_examples: Sequence[QueryExample],
    heldout_examples: Sequence[QueryExample],
    *,
    qrels_by_query: Mapping[str, set[str]],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[CandidatePoolScorer, dict[str, Any]]:
    mean, std = feature_norm(train_examples)
    train_rows = normalize_examples(
        train_examples,
        mean=mean,
        std=std,
        device=device,
    )
    heldout_rows = normalize_examples(
        heldout_examples,
        mean=mean,
        std=std,
        device=device,
    )
    feature_dim = int(train_rows[0].features.shape[-1])
    model = CandidatePoolScorer(
        feature_dim=feature_dim,
        hidden_dim=args.hidden_dim,
        residual_alpha=args.residual_alpha,
        adaptive_preservation=(
            args.adaptive_bm25_preservation_max_weight > 0.0
        ),
        preservation_hidden_dim=(
            args.adaptive_bm25_preservation_hidden_dim
        ),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    rng = random.Random(args.seed + 322)
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    best_metrics = evaluate_examples(
        heldout_rows,
        model=model,
        qrels_by_query=qrels_by_query,
        top_k=args.top_k,
        ranking_policy=args.ranking_policy,
        ranking_core_quota=args.ranking_core_quota,
    )
    best_score = float(best_metrics['ndcg_at_10'] + best_metrics['map_at_100'])
    events: list[dict[str, float | int]] = []
    stale_eval_count = 0
    scorer_batch_size = max(1, int(args.scorer_batch_size))
    for epoch in range(1, args.epochs + 1):
        model.train()
        rows = list(train_rows)
        rng.shuffle(rows)
        losses: list[float] = []
        for start in range(0, len(rows), scorer_batch_size):
            batch = rows[start:start + scorer_batch_size]
            optimizer.zero_grad(set_to_none=True)
            score_rows = scorer_batch_scores(batch, model=model)
            loss_rows = [
                query_loss_for_example(
                    scores,
                    example,
                    args=args,
                    model=model,
                )
                for example, scores in zip(batch, score_rows)
            ]
            loss = torch.stack(loss_rows).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate_examples(
                heldout_rows,
                model=model,
                qrels_by_query=qrels_by_query,
                top_k=args.top_k,
                ranking_policy=args.ranking_policy,
                ranking_core_quota=args.ranking_core_quota,
            )
            score = float(metrics['ndcg_at_10'] + metrics['map_at_100'])
            event = {
                'epoch': epoch,
                'loss': average(losses),
                **metrics,
            }
            events.append(event)
            log(
                'epoch={} loss={:.4f} R@100={:.4f} MRR@20={:.4f} '
                'NDCG@10={:.4f} MAP@100={:.4f}'.format(
                    epoch,
                    float(event['loss']),
                    metrics['recall_at_100'],
                    metrics['mrr_at_20'],
                    metrics['ndcg_at_10'],
                    metrics['map_at_100'],
                ),
            )
            if score >= best_score:
                best_score = score
                best_metrics = metrics
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                stale_eval_count = 0
            elif score <= best_score + float(args.early_stop_min_delta):
                stale_eval_count += 1
            if (
                args.early_stop_patience > 0
                and stale_eval_count >= args.early_stop_patience
            ):
                log(
                    'early_stop epoch={} stale_evals={} best_score={:.4f}'
                    .format(epoch, stale_eval_count, best_score),
                )
                break
    model.load_state_dict(best_state)
    preservation_stats = {
        'train': adaptive_preservation_stats(
            train_rows,
            model=model,
            args=args,
        ),
        'heldout': adaptive_preservation_stats(
            heldout_rows,
            model=model,
            args=args,
        ),
    }
    return model, {
        'best_metrics': best_metrics,
        'events': events,
        'feature_mean': mean.tolist(),
        'feature_std': std.tolist(),
        'adaptive_preservation_stats': preservation_stats,
    }


def evaluate_baselines(
    *,
    dataset_info: Mapping[str, Any],
    query_ids: Sequence[str],
    lex_rankings: Sequence[Sequence[tuple[str, float]]],
    lex_scores: Sequence[Mapping[int, float]],
    atom_rankings: Sequence[Sequence[tuple[str, float]]],
    atom_scores: Sequence[Mapping[int, float]],
    doc_ids: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    rows: dict[str, Any] = {
        'lexical_bm25': {
            'all': evaluate(query_ids, lex_rankings, dataset_info['qrels'],
                            top_k=args.top_k),
            'train': subset_metrics(
                query_ids=query_ids,
                rankings=lex_rankings,
                qrels=dataset_info['qrels'],
                wanted=set(dataset_info['train_ids']),
                top_k=args.top_k,
            ),
            'heldout': subset_metrics(
                query_ids=query_ids,
                rankings=lex_rankings,
                qrels=dataset_info['qrels'],
                wanted=set(dataset_info['heldout_ids']),
                top_k=args.top_k,
            ),
        },
        'atom_bm25': {
            'all': evaluate(query_ids, atom_rankings, dataset_info['qrels'],
                            top_k=args.top_k),
            'train': subset_metrics(
                query_ids=query_ids,
                rankings=atom_rankings,
                qrels=dataset_info['qrels'],
                wanted=set(dataset_info['train_ids']),
                top_k=args.top_k,
            ),
            'heldout': subset_metrics(
                query_ids=query_ids,
                rankings=atom_rankings,
                qrels=dataset_info['qrels'],
                wanted=set(dataset_info['heldout_ids']),
                top_k=args.top_k,
            ),
        },
    }
    for scale in args.sae_scale or [0.5, 1.0, 2.0]:
        rankings, cost = unified_rankings(
            doc_ids=doc_ids,
            lexical_scores=lex_scores,
            atom_scores=atom_scores,
            scale=scale,
            top_k=args.top_k,
        )
        rows[f'unified_scale_{scale:g}'] = {
            'all': evaluate(query_ids, rankings, dataset_info['qrels'],
                            top_k=args.top_k),
            'train': subset_metrics(
                query_ids=query_ids,
                rankings=rankings,
                qrels=dataset_info['qrels'],
                wanted=set(dataset_info['train_ids']),
                top_k=args.top_k,
            ),
            'heldout': subset_metrics(
                query_ids=query_ids,
                rankings=rankings,
                qrels=dataset_info['qrels'],
                wanted=set(dataset_info['heldout_ids']),
                top_k=args.top_k,
            ),
            'cost': cost,
        }
    return rows


def evaluate_variant(
    *,
    variant_name: str,
    datasets: Sequence[Mapping[str, Any]],
    prepared: Mapping[str, Mapping[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
    teacher_rankings: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, Any]:
    train_examples: list[QueryExample] = []
    heldout_examples: list[QueryExample] = []
    qrels_by_query: dict[str, set[str]] = {}
    dataset_contexts: dict[str, Any] = {}
    for dataset_info in datasets:
        name = str(dataset_info['dataset'])
        context = prepared[name]
        query_ids = context['query_ids']
        for query_id, qrels in dataset_info['qrels'].items():
            qrels_by_query[qualified_query_id(name, str(query_id))] = set(qrels)
        rows = evaluate_baselines(
            dataset_info=dataset_info,
            query_ids=query_ids,
            lex_rankings=context['lex_rankings'],
            lex_scores=context['lex_scores'],
            atom_rankings=context[variant_name]['atom_rankings'],
            atom_scores=context[variant_name]['atom_scores'],
            doc_ids=context['doc_ids'],
            args=args,
        )
        train_rows, heldout_rows = build_examples(
            dataset=name,
            doc_ids=context['doc_ids'],
            query_ids=query_ids,
            doc_vectors=context[variant_name]['doc_vectors'],
            query_vectors=context[variant_name]['query_vectors'],
            lexical_rankings_rows=context['lex_rankings'],
            lexical_scores=context['lex_scores'],
            atom_rankings_rows=context[variant_name]['atom_rankings'],
            atom_scores=context[variant_name]['atom_scores'],
            qrels=dataset_info['qrels'],
            train_ids=set(dataset_info['train_ids']),
            heldout_ids=set(dataset_info['heldout_ids']),
            df=context[variant_name]['df'],
            candidate_k=args.candidate_k,
            feature_rank_reference_k=args.feature_rank_reference_k,
            feature_core_k=args.feature_core_k,
            teacher_rankings=teacher_rankings.get(name),
            teacher_candidate_k=args.teacher_candidate_k,
            teacher_candidate_split=args.teacher_candidate_split,
            unified_candidate_scales=args.unified_candidate_scale,
        )
        train_examples.extend(train_rows)
        heldout_examples.extend(heldout_rows)
        dataset_contexts[name] = {
            'rows': rows,
            'query_ids': query_ids,
            'train_examples': train_rows,
            'heldout_examples': heldout_rows,
            'atom_cost': context[variant_name]['atom_cost'],
            'atom_df': context[variant_name]['atom_df'],
        }
    model, train_summary = train_scorer(
        train_examples,
        heldout_examples,
        qrels_by_query=qrels_by_query,
        args=args,
        device=device,
    )
    train_mean = torch.tensor(train_summary['feature_mean'], dtype=torch.float32)
    train_std = torch.tensor(train_summary['feature_std'], dtype=torch.float32)
    global_train_norm = normalize_examples(
        train_examples,
        mean=train_mean,
        std=train_std,
        device=device,
    )
    learned_anchor_policies: dict[str, dict[str, Any]] = {}
    for objective in args.posthoc_learned_anchor_policy:
        learned_anchor_policies[objective] = train_learned_anchor_policy(
            global_train_norm,
            model=model,
            qrels_by_query=qrels_by_query,
            objective=objective,
            low_alpha=float(args.posthoc_learned_anchor_low_alpha),
            high_alpha=float(args.posthoc_learned_anchor_high_alpha),
            min_delta=float(args.posthoc_learned_anchor_min_delta),
            top_k=args.top_k,
            ranking_policy=args.ranking_policy,
            ranking_core_quota=args.ranking_core_quota,
            epochs=args.posthoc_learned_anchor_epochs,
            learning_rate=args.posthoc_learned_anchor_lr,
            l2=args.posthoc_learned_anchor_l2,
        )
    result_datasets: dict[str, Any] = {}
    for name, context in dataset_contexts.items():
        heldout_norm = normalize_examples(
            context['heldout_examples'],
            mean=train_mean,
            std=train_std,
            device=device,
        )
        train_norm = normalize_examples(
            context['train_examples'],
            mean=train_mean,
            std=train_std,
            device=device,
        )
        learned_all = [*train_norm, *heldout_norm]
        oracle_all = [
            *context['train_examples'],
            *context['heldout_examples'],
        ]
        learned_rows = {
            'all': evaluate_examples(
                learned_all,
                model=model,
                qrels_by_query=qrels_by_query,
                top_k=args.top_k,
                ranking_policy=args.ranking_policy,
                ranking_core_quota=args.ranking_core_quota,
            ),
            'train': evaluate_examples(
                train_norm,
                model=model,
                qrels_by_query=qrels_by_query,
                top_k=args.top_k,
                ranking_policy=args.ranking_policy,
                ranking_core_quota=args.ranking_core_quota,
            ),
            'heldout': evaluate_examples(
                heldout_norm,
                model=model,
                qrels_by_query=qrels_by_query,
                top_k=args.top_k,
                ranking_policy=args.ranking_policy,
                ranking_core_quota=args.ranking_core_quota,
            ),
            'cost': candidate_pool_cost(context['heldout_examples']),
        }
        posthoc_rows: dict[str, Any] = {}
        for alpha in args.posthoc_anchor_alpha:
            alpha_value = float(alpha)
            alpha_name = f'{alpha_value:g}'.replace('.', 'p')
            row_name = f'{variant_name}_m322_anchor_blend_{alpha_name}'
            posthoc_rows[row_name] = {
                'all': evaluate_examples(
                    learned_all,
                    model=model,
                    qrels_by_query=qrels_by_query,
                    top_k=args.top_k,
                    ranking_policy=args.ranking_policy,
                    ranking_core_quota=args.ranking_core_quota,
                    ranking_anchor_alpha=alpha_value,
                ),
                'train': evaluate_examples(
                    train_norm,
                    model=model,
                    qrels_by_query=qrels_by_query,
                    top_k=args.top_k,
                    ranking_policy=args.ranking_policy,
                    ranking_core_quota=args.ranking_core_quota,
                    ranking_anchor_alpha=alpha_value,
                ),
                'heldout': evaluate_examples(
                    heldout_norm,
                    model=model,
                    qrels_by_query=qrels_by_query,
                    top_k=args.top_k,
                    ranking_policy=args.ranking_policy,
                    ranking_core_quota=args.ranking_core_quota,
                    ranking_anchor_alpha=alpha_value,
                ),
                'cost': candidate_pool_cost(context['heldout_examples']),
            }
        for policy in args.posthoc_anchor_policy:
            low_alpha = float(args.posthoc_anchor_policy_low_alpha)
            high_alpha = float(args.posthoc_anchor_policy_high_alpha)
            low_name = f'{low_alpha:g}'.replace('.', 'p')
            high_name = f'{high_alpha:g}'.replace('.', 'p')
            row_name = (
                f'{variant_name}_m322_anchor_policy_{policy}'
                f'_lo{low_name}_hi{high_name}'
            )
            posthoc_rows[row_name] = {
                'all': evaluate_examples(
                    learned_all,
                    model=model,
                    qrels_by_query=qrels_by_query,
                    top_k=args.top_k,
                    ranking_policy=args.ranking_policy,
                    ranking_core_quota=args.ranking_core_quota,
                    ranking_anchor_policy=policy,
                    ranking_anchor_low_alpha=low_alpha,
                    ranking_anchor_high_alpha=high_alpha,
                ),
                'train': evaluate_examples(
                    train_norm,
                    model=model,
                    qrels_by_query=qrels_by_query,
                    top_k=args.top_k,
                    ranking_policy=args.ranking_policy,
                    ranking_core_quota=args.ranking_core_quota,
                    ranking_anchor_policy=policy,
                    ranking_anchor_low_alpha=low_alpha,
                    ranking_anchor_high_alpha=high_alpha,
                ),
                'heldout': evaluate_examples(
                    heldout_norm,
                    model=model,
                    qrels_by_query=qrels_by_query,
                    top_k=args.top_k,
                    ranking_policy=args.ranking_policy,
                    ranking_core_quota=args.ranking_core_quota,
                    ranking_anchor_policy=policy,
                    ranking_anchor_low_alpha=low_alpha,
                    ranking_anchor_high_alpha=high_alpha,
                ),
                'cost': candidate_pool_cost(context['heldout_examples']),
                'policy': {
                    'all': adaptive_anchor_policy_stats(
                        learned_all,
                        policy=policy,
                        low_alpha=low_alpha,
                        high_alpha=high_alpha,
                    ),
                    'train': adaptive_anchor_policy_stats(
                        train_norm,
                        policy=policy,
                        low_alpha=low_alpha,
                        high_alpha=high_alpha,
                    ),
                    'heldout': adaptive_anchor_policy_stats(
                        heldout_norm,
                        policy=policy,
                        low_alpha=low_alpha,
                        high_alpha=high_alpha,
                    ),
                },
            }
        for objective, policy in learned_anchor_policies.items():
            low_alpha = float(policy['low_alpha'])
            high_alpha = float(policy['high_alpha'])
            low_name = f'{low_alpha:g}'.replace('.', 'p')
            high_name = f'{high_alpha:g}'.replace('.', 'p')
            thresholds = args.posthoc_learned_anchor_threshold or [0.5]
            for threshold in thresholds:
                threshold_value = float(threshold)
                row_suffix = ''
                if abs(threshold_value - 0.5) > 1.0e-9:
                    threshold_name = f'{threshold_value:g}'.replace('.', 'p')
                    row_suffix = f'_thr{threshold_name}'
                row_name = (
                    f'{variant_name}_m322_anchor_learned_{objective}'
                    f'_lo{low_name}_hi{high_name}{row_suffix}'
                )
                posthoc_rows[row_name] = {
                    'all': evaluate_learned_anchor_examples(
                        learned_all,
                        model=model,
                        policy=policy,
                        threshold=threshold_value,
                        qrels_by_query=qrels_by_query,
                        top_k=args.top_k,
                        ranking_policy=args.ranking_policy,
                        ranking_core_quota=args.ranking_core_quota,
                    ),
                    'train': evaluate_learned_anchor_examples(
                        train_norm,
                        model=model,
                        policy=policy,
                        threshold=threshold_value,
                        qrels_by_query=qrels_by_query,
                        top_k=args.top_k,
                        ranking_policy=args.ranking_policy,
                        ranking_core_quota=args.ranking_core_quota,
                    ),
                    'heldout': evaluate_learned_anchor_examples(
                        heldout_norm,
                        model=model,
                        policy=policy,
                        threshold=threshold_value,
                        qrels_by_query=qrels_by_query,
                        top_k=args.top_k,
                        ranking_policy=args.ranking_policy,
                        ranking_core_quota=args.ranking_core_quota,
                    ),
                    'cost': candidate_pool_cost(context['heldout_examples']),
                    'policy': {
                        'model': policy,
                        'all': learned_anchor_policy_stats(
                            learned_all,
                            model=model,
                            policy=policy,
                            threshold=threshold_value,
                            top_k=args.top_k,
                            ranking_policy=args.ranking_policy,
                            ranking_core_quota=args.ranking_core_quota,
                        ),
                        'train': learned_anchor_policy_stats(
                            train_norm,
                            model=model,
                            policy=policy,
                            threshold=threshold_value,
                            top_k=args.top_k,
                            ranking_policy=args.ranking_policy,
                            ranking_core_quota=args.ranking_core_quota,
                        ),
                        'heldout': learned_anchor_policy_stats(
                            heldout_norm,
                            model=model,
                            policy=policy,
                            threshold=threshold_value,
                            top_k=args.top_k,
                            ranking_policy=args.ranking_policy,
                            ranking_core_quota=args.ranking_core_quota,
                        ),
                    },
                }
        oracle_rows = {
            'all': evaluate_oracle_examples(
                oracle_all,
                qrels_by_query=qrels_by_query,
                top_k=args.top_k,
            ),
            'train': evaluate_oracle_examples(
                context['train_examples'],
                qrels_by_query=qrels_by_query,
                top_k=args.top_k,
            ),
            'heldout': evaluate_oracle_examples(
                context['heldout_examples'],
                qrels_by_query=qrels_by_query,
                top_k=args.top_k,
            ),
            'cost': candidate_pool_cost(context['heldout_examples']),
        }
        context['rows'][f'{variant_name}_candidate_upper_bound'] = oracle_rows
        context['rows'][f'{variant_name}_m322_scorer'] = learned_rows
        context['rows'].update(posthoc_rows)
        diagnostics = None
        if args.include_query_diagnostics:
            diagnostics = query_diagnostics(
                heldout_norm,
                model=model,
                qrels_by_query=qrels_by_query,
                teacher_rankings=teacher_rankings.get(name),
                top_k=args.top_k,
                max_examples=args.max_query_diagnostic_examples,
            )
        result_datasets[name] = {
            'rows': context['rows'],
            'queries': len(context['query_ids']),
            'train_queries': len(context['train_examples']),
            'heldout_queries': len(context['heldout_examples']),
            'atom_cost': context['atom_cost'],
            'atom_df': context['atom_df'],
            'query_diagnostics': diagnostics,
        }
    return {
        'dataset_results': result_datasets,
        'train_summary': train_summary,
    }


def compact_dataset_rows(
    result: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for dataset, dataset_result in result['dataset_results'].items():
        output[dataset] = {
            'rows': dataset_result['rows'],
            'queries': dataset_result['queries'],
            'train_queries': dataset_result['train_queries'],
            'heldout_queries': dataset_result['heldout_queries'],
        }
    return output


def prepare_surfaces(
    *,
    datasets: Sequence[Mapping[str, Any]],
    sae: TopKTokenSAE | None,
    tokenizer: Any | None,
    hf_model: Any | None,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for dataset_info in datasets:
        name = str(dataset_info['dataset'])
        doc_rows = dataset_info['doc_rows']
        all_query_rows = dataset_info['query_rows']
        query_rows = all_query_rows
        query_scope = 'all'
        if args.cache_active_query_rows_only:
            active_query_ids = {
                str(row.get('id'))
                for row in dataset_info['train_query_rows']
            } | set(dataset_info['heldout_ids'])
            query_rows = [
                row for row in all_query_rows
                if str(row.get('id')) in active_query_ids
            ]
            query_scope = 'active_train_heldout'
            log(
                f'active query cache dataset={name} '
                f'queries={len(query_rows)}/{len(all_query_rows)}',
            )
        doc_ids = [str(row.get('id')) for row in doc_rows]
        query_ids = [str(row.get('id')) for row in query_rows]
        candidate_cached = load_candidate_cache(dataset=name, args=args)
        if candidate_cached is not None:
            output[name] = candidate_cached
            continue
        cached = load_surface_cache(dataset=name, args=args)
        if sae is None or tokenizer is None or hf_model is None:
            if cached is None:
                raise RuntimeError(
                    f'{name}: candidate and surface caches are missing or '
                    'stale, but model loading was skipped. Run with a valid '
                    'surface cache, or allow model loading to rebuild it.'
                )
        if cached is None:
            log(f'pool docs dataset={name}')
            doc_vectors = pool_text_atoms(
                [text_of(row) for row in doc_rows],
                tokenizer=tokenizer,
                hf_model=hf_model,
                sae=sae,
                device=device,
                hidden_batch_size=args.hidden_batch_size,
                max_length=args.max_length,
                post_active_k=args.doc_post_active_k,
            )
            log(f'pool queries dataset={name}')
            query_vectors_all = pool_text_atoms(
                [text_of(row) for row in all_query_rows],
                tokenizer=tokenizer,
                hf_model=hf_model,
                sae=sae,
                device=device,
                hidden_batch_size=args.hidden_batch_size,
                max_length=args.max_length,
                post_active_k=args.query_post_active_k,
            )
            write_surface_cache(
                dataset=name,
                args=args,
                doc_vectors=doc_vectors,
                query_vectors=query_vectors_all,
            )
        else:
            doc_vectors, query_vectors_all = cached
        if (
            args.cache_active_query_rows_only
            and len(query_rows) != len(all_query_rows)
        ):
            all_query_index_by_id = {
                str(row.get('id')): index
                for index, row in enumerate(all_query_rows)
            }
            if len(query_vectors_all) == len(all_query_rows):
                query_vectors = [
                    query_vectors_all[all_query_index_by_id[str(row.get('id'))]]
                    for row in query_rows
                ]
            elif len(query_vectors_all) == len(query_rows):
                query_vectors = query_vectors_all
            else:
                raise RuntimeError(
                    f'{name}: surface query vector count '
                    f'{len(query_vectors_all)} does not match all '
                    f'queries={len(all_query_rows)} or active '
                    f'queries={len(query_rows)}',
                )
        else:
            query_vectors = query_vectors_all
        ratios = args.max_atom_df_ratio or [1.0, 0.75, 0.5, 0.25]
        compact_scores = bool(args.compact_candidate_score_maps)
        if compact_scores and len(ratios) != 1:
            log(
                f'disable compact score maps dataset={name}: '
                'multiple atom df ratios need shared lexical score maps',
            )
            compact_scores = False
        if compact_scores and int(args.teacher_candidate_k) > 0:
            log(
                f'disable compact score maps dataset={name}: '
                'teacher candidates need their raw BM25/atom feature scores',
            )
            compact_scores = False
        log(f'build lexical index dataset={name}')
        lexical_index = build_lexical_index(doc_rows)
        lex_rankings: list[list[tuple[str, float]]] = []
        lex_scores: list[dict[int, float]] = []
        lex_cost: dict[str, float] = {}
        if not compact_scores:
            log(f'build lexical rankings dataset={name}')
            lex_rankings, lex_scores, lex_cost = lexical_rankings(
                query_rows,
                lexical_index,
                top_k=args.candidate_k,
                k1=args.bm25_k1,
                b=args.bm25_b,
            )
        base_df = atom_df_counts(doc_vectors)
        variants: dict[str, Any] = {}
        for ratio in ratios:
            variant_name = f'df_le_{ratio:g}'.replace('.', 'p')
            log(f'prune atom vectors dataset={name} variant={variant_name}')
            pruned_docs = prune_vectors(
                doc_vectors,
                df=base_df,
                doc_count=len(doc_vectors),
                max_df_ratio=ratio,
            )
            pruned_queries = prune_vectors(
                query_vectors,
                df=base_df,
                doc_count=len(doc_vectors),
                max_df_ratio=ratio,
            )
            if len(ratios) == 1:
                del doc_vectors
                del query_vectors
                gc.collect()
            log(f'build atom index dataset={name} variant={variant_name}')
            atom_index = build_atom_index(doc_ids, pruned_docs)
            if compact_scores:
                log(
                    f'build compact rankings dataset={name} '
                    f'variant={variant_name}',
                )
                (
                    lex_rankings,
                    lex_scores,
                    lex_cost,
                    atom_rankings,
                    atom_scores,
                    atom_cost,
                ) = compact_candidate_rankings(
                    query_rows=query_rows,
                    query_vectors=pruned_queries,
                    lexical_index=lexical_index,
                    atom_index=atom_index,
                    top_k=args.candidate_k,
                    k1=args.bm25_k1,
                    b=args.bm25_b,
                    unified_scales=args.unified_candidate_scale,
                    workers=args.compact_score_workers,
                )
            else:
                log(
                    f'build atom rankings dataset={name} '
                    f'variant={variant_name}',
                )
                atom_rankings, atom_scores, atom_cost = atom_bm25_rankings(
                    pruned_queries,
                    atom_index,
                    top_k=args.candidate_k,
                    k1=args.bm25_k1,
                    b=args.bm25_b,
                )
            atom_df = df_diagnostics(atom_index)
            variants[variant_name] = {
                'doc_vectors': pruned_docs,
                'query_vectors': pruned_queries,
                'df': atom_index['df'],
                'atom_rankings': atom_rankings,
                'atom_scores': atom_scores,
                'atom_cost': atom_cost,
                'atom_df': atom_df,
            }
            del atom_index
            gc.collect()
        del lexical_index
        gc.collect()
        surface = {
            'doc_ids': doc_ids,
            'query_ids': query_ids,
            'query_scope': query_scope,
            'source_query_count': len(all_query_rows),
            'lex_rankings': lex_rankings,
            'lex_scores': lex_scores,
            'lex_cost': lex_cost,
            **variants,
        }
        write_candidate_cache(dataset=name, args=args, surface=surface)
        output[name] = surface
    return output


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dataset_args = copy.copy(args)
    if args.split_seed is not None:
        dataset_args.seed = int(args.split_seed)
    datasets = [
        prepare_dataset(dataset, args=dataset_args)
        for dataset in args.dataset
    ]
    tokenizer = None
    hf_model = None
    sae = None
    if (
        not candidate_cache_files_present(datasets=datasets, args=args)
        and not surface_cache_files_present(datasets=datasets, args=args)
    ):
        tokenizer, hf_model = load_hf_model(args, device)
        sae = load_sae(args.checkpoint_path, device=device)
    teacher_rankings = load_teacher_rankings(args.teacher_rankings_json)
    prepared = prepare_surfaces(
        datasets=datasets,
        sae=sae,
        tokenizer=tokenizer,
        hf_model=hf_model,
        device=device,
        args=args,
    )
    if args.prepare_cache_only:
        payload = {
            'config': jsonable_config(args),
            'datasets': list(args.dataset),
            'cache_only': True,
            'prepared': sorted(prepared.keys()),
        }
        write_json(args.output_json, payload)
        log(f'wrote cache-only summary {args.output_json}')
        return 0
    variant_results: dict[str, Any] = {}
    for ratio in args.max_atom_df_ratio or [1.0, 0.75, 0.5, 0.25]:
        variant_name = f'df_le_{ratio:g}'.replace('.', 'p')
        log(f'train scorer variant={variant_name}')
        variant_results[variant_name] = evaluate_variant(
            variant_name=variant_name,
            datasets=datasets,
            prepared=prepared,
            args=args,
            device=device,
            teacher_rankings=teacher_rankings,
        )
    payload = {
        'config': jsonable_config(args),
        'datasets': list(args.dataset),
        'variants': variant_results,
        'aggregate_rows': {
            variant: aggregate_rows(result['dataset_results'])
            for variant, result in variant_results.items()
        },
        'dataset_rows': {
            variant: compact_dataset_rows(result)
            for variant, result in variant_results.items()
        },
    }
    write_json(args.output_json, payload)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
