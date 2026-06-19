#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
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
    ranked = sorted(
        scores.items(),
        key=lambda item: (float(item[1]), -int(item[0])),
        reverse=True,
    )
    for doc_index, _score in ranked[:top_k]:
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
        scores = {
            doc_index: (
                float(lex_norm.get(doc_index, 0.0))
                + float(scale) * float(atom_norm.get(doc_index, 0.0))
            )
            for doc_index in doc_indexes
        }
        add_top_doc_indices(candidates, scores, top_k=top_k)


def vector_map(vector: Sequence[tuple[int, float]]) -> dict[int, float]:
    return {int(atom): float(weight) for atom, weight in vector}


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
    for atom in overlap:
        mass = min(abs(query[atom]), abs(doc[atom]))
        ratio = float(df.get(atom, 0)) / max(1.0, float(doc_count))
        masses.append(float(mass))
        idf_masses.append(float(mass) * bm25_idf(int(df.get(atom, 0)), doc_count))
        ratios.append(ratio)
    total_mass = sum(masses)
    total_idf = sum(idf_masses)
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
) -> list[float]:
    lex_score = float(lex_norm.get(doc_index, 0.0))
    atom_score = float(atom_norm.get(doc_index, 0.0))
    lex_rank = float(lex_ranks.get(doc_index, candidate_k + 1))
    atom_rank = float(atom_ranks.get(doc_index, candidate_k + 1))
    rank_floor = float(candidate_k + 1)
    overlap = overlap_features(
        query_vector,
        doc_vector,
        df=df,
        doc_count=doc_count,
    )
    query_count = float(len(query_vector))
    doc_count_atoms = float(len(doc_vector))
    return [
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
    boundary_weight: float,
    boundary_cutoffs: Sequence[int],
    boundary_margin: float,
    boundary_negatives_per_cutoff: int,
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
        + boundary_weight * boundary_loss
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
        boundary_weight=args.boundary_weight,
        boundary_cutoffs=args.boundary_cutoff,
        boundary_margin=args.boundary_margin,
        boundary_negatives_per_cutoff=args.boundary_negatives_per_cutoff,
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
) -> list[list[tuple[str, float]]]:
    model.eval()
    rankings: list[list[tuple[str, float]]] = []
    with torch.no_grad():
        batch_size = 128
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            score_rows = scorer_batch_scores(batch, model=model)
            for example, scores in zip(batch, score_rows):
                order = torch.argsort(
                    scores,
                    descending=True,
                )[:top_k].cpu().tolist()
                rankings.append([
                    (example.doc_ids[index], float(scores[index].item()))
                    for index in order
                ])
    return rankings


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
) -> dict[str, float]:
    query_ids = [example.query_id for example in examples]
    rankings = rankings_from_examples(examples, model=model, top_k=top_k)
    return evaluate(query_ids, rankings, qrels_by_query, top_k=top_k)


def evaluate_oracle_examples(
    examples: Sequence[QueryExample],
    *,
    qrels_by_query: Mapping[str, set[str]],
    top_k: int,
) -> dict[str, float]:
    query_ids = [example.query_id for example in examples]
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
    rankings = rankings_from_examples(examples, model=model, top_k=top_k)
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
        relevant = qrels_by_query.get(example.query_id, set())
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
    return {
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
        'documents': input_file_stat(root / 'documents.input.jsonl'),
        'queries': input_file_stat(root / 'queries.input.jsonl'),
    }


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
    return (
        args.candidate_cache_dir
        / f'{dataset}_{checkpoint_name}_'
        f'd{args.doc_post_active_k}_q{args.query_post_active_k}_'
        f'ml{args.max_length}_ck{args.candidate_k}_'
        f'bm25_{args.bm25_k1:g}_{args.bm25_b:g}_'
        f'unified_{unified}_{teacher}_df_{ratios}.pt'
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
        qrels_by_query.update(dataset_info['qrels'])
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
    result_datasets: dict[str, Any] = {}
    for name, context in dataset_contexts.items():
        heldout_norm = normalize_examples(
            context['heldout_examples'],
            mean=torch.tensor(train_summary['feature_mean'], dtype=torch.float32),
            std=torch.tensor(train_summary['feature_std'], dtype=torch.float32),
            device=device,
        )
        train_norm = normalize_examples(
            context['train_examples'],
            mean=torch.tensor(train_summary['feature_mean'], dtype=torch.float32),
            std=torch.tensor(train_summary['feature_std'], dtype=torch.float32),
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
            ),
            'train': evaluate_examples(
                train_norm,
                model=model,
                qrels_by_query=qrels_by_query,
                top_k=args.top_k,
            ),
            'heldout': evaluate_examples(
                heldout_norm,
                model=model,
                qrels_by_query=qrels_by_query,
                top_k=args.top_k,
            ),
            'cost': candidate_pool_cost(context['heldout_examples']),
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
        query_rows = dataset_info['query_rows']
        doc_ids = [str(row.get('id')) for row in doc_rows]
        query_ids = [str(row.get('id')) for row in query_rows]
        candidate_cached = load_candidate_cache(dataset=name, args=args)
        if candidate_cached is not None:
            output[name] = candidate_cached
            continue
        if sae is None or tokenizer is None or hf_model is None:
            raise RuntimeError(
                f'{name}: candidate cache is missing or stale, but model '
                'loading was skipped because --candidate-cache-dir was set. '
                'Run without --candidate-cache-dir to rebuild surfaces, or '
                'provide a valid candidate cache.'
            )
        cached = load_surface_cache(dataset=name, args=args)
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
            query_vectors = pool_text_atoms(
                [text_of(row) for row in query_rows],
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
                query_vectors=query_vectors,
            )
        else:
            doc_vectors, query_vectors = cached
        lexical_index = build_lexical_index(doc_rows)
        lex_rankings, lex_scores, lex_cost = lexical_rankings(
            query_rows,
            lexical_index,
            top_k=args.candidate_k,
            k1=args.bm25_k1,
            b=args.bm25_b,
        )
        base_df = atom_df_counts(doc_vectors)
        variants: dict[str, Any] = {}
        for ratio in args.max_atom_df_ratio or [1.0, 0.75, 0.5, 0.25]:
            variant_name = f'df_le_{ratio:g}'.replace('.', 'p')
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
            atom_index = build_atom_index(doc_ids, pruned_docs)
            atom_rankings, atom_scores, atom_cost = atom_bm25_rankings(
                pruned_queries,
                atom_index,
                top_k=args.candidate_k,
                k1=args.bm25_k1,
                b=args.bm25_b,
            )
            variants[variant_name] = {
                'doc_vectors': pruned_docs,
                'query_vectors': pruned_queries,
                'df': atom_index['df'],
                'atom_rankings': atom_rankings,
                'atom_scores': atom_scores,
                'atom_cost': atom_cost,
                'atom_df': df_diagnostics(atom_index),
            }
        surface = {
            'doc_ids': doc_ids,
            'query_ids': query_ids,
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
    datasets = [
        prepare_dataset(dataset, args=args)
        for dataset in args.dataset
    ]
    tokenizer = None
    hf_model = None
    sae = None
    if not candidate_cache_files_present(datasets=datasets, args=args):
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
    }
    write_json(args.output_json, payload)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
