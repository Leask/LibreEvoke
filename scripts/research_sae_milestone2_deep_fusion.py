#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from research_sae_bm25_sae_matrix_report import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
)
from research_sae_common import (
    EmbeddingRecord,
    tokenize,
    write_json,
)
from research_sae_phase5_gap_exploration import (
    DatasetBundle,
    evaluate_rankings_bundle,
    load_bundle,
    metrics_row,
    truncate_latent,
)
from research_sae_pre_sql_unified_exploration import (
    fixed_rankings,
    postings_to_impacts,
    estimate_taus,
)


DEFAULT_OUTPUT_DIR = (
    Path('results') / 'sae' / 'milestone2' / 'deep-fusion'
)
TOKEN_PREFIX = 't:'
SAE_PREFIX = 's:'
MIXED_PREFIX = 'm:'

AtomRows = list[dict[str, float]]
AtomPostings = dict[str, list[tuple[int, float]]]
QueryAtoms = dict[str, float]
Ranking = list[tuple[str, float]]
Rankings = dict[str, Ranking]


@dataclass(frozen=True)
class RunResult:
    metrics: dict[str, Any]
    performance: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run milestone-2 deep-fusion experiments for BM25 and SAE atoms.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--graph-top-edges', type=int, default=8)
    parser.add_argument('--graph-expansion-weight', type=float, default=0.35)
    parser.add_argument('--mixed-top-doc-atoms', type=int, default=32)
    parser.add_argument('--mixed-top-query-atoms', type=int, default=32)
    parser.add_argument('--doc-token-budget', type=int, default=24)
    parser.add_argument('--doc-latent-budget', type=int, default=32)
    parser.add_argument('--learned-query-budgets', default='32,64')
    parser.add_argument('--folds', type=int, default=2)
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one integer')
    return rows


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[min(len(ordered) - 1, max(0, index))]


def metric_projection(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        'recall_at_20': float(metrics['recall_at_20']),
        'recall_at_100': float(metrics['recall_at_100']),
        'mrr_at_20': float(metrics['mrr_at_20']),
        'ndcg_at_10': float(metrics['ndcg_at_10']),
        'map_at_100': float(metrics['map_at_100']),
    }


def atom_source(atom: str) -> str:
    if atom.startswith(TOKEN_PREFIX):
        return 'token'
    if atom.startswith(SAE_PREFIX):
        return 'sae'
    if atom.startswith(MIXED_PREFIX):
        return 'mixed'
    return 'unknown'


def token_atom(token: str) -> str:
    return f'{TOKEN_PREFIX}{token}'


def sae_atom(dim: int | str) -> str:
    return f'{SAE_PREFIX}{int(dim)}'


def mixed_atom(token: str, dim: int | str) -> str:
    return f'{MIXED_PREFIX}{token}|{int(dim)}'


def build_base_atom_rows(
    *,
    bm25_impacts: list[dict[Any, float]],
    sae_impacts: list[dict[Any, float]],
    bm25_scale: float,
    sae_scale: float,
) -> AtomRows:
    rows: AtomRows = []
    for bm25_row, sae_row in zip(bm25_impacts, sae_impacts):
        atom_row: dict[str, float] = {}
        for token, impact in bm25_row.items():
            value = float(impact) * bm25_scale
            if value > 0.0:
                atom_row[token_atom(str(token))] = value
        for dim, impact in sae_row.items():
            value = float(impact) * sae_scale
            if value > 0.0:
                atom_row[sae_atom(dim)] = value
        rows.append(atom_row)
    return rows


def build_postings(rows: AtomRows) -> tuple[AtomPostings, dict[str, Any]]:
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    active_counts: list[int] = []
    for doc_index, row in enumerate(rows):
        active_counts.append(len(row))
        for atom, impact in row.items():
            if impact > 0.0:
                postings[atom].append((doc_index, impact))
    df_values = [len(posting_rows) for posting_rows in postings.values()]
    return dict(postings), {
        'dimensions': len(postings),
        'postings': sum(df_values),
        'active_dims_mean': mean(active_counts),
        'active_dims_p95': percentile(active_counts, 95.0),
        'posting_df_mean': mean(df_values),
        'posting_df_p95': percentile(df_values, 95.0),
    }


def bm25_query_atoms(query: EmbeddingRecord) -> QueryAtoms:
    return {
        token_atom(token): 1.0
        for token in set(tokenize(query.text))
    }


def sae_query_atoms(
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    *,
    active_dims: int = 0,
) -> QueryAtoms:
    latent = bundle.query_latents_by_id[query.record_id]
    if active_dims > 0:
        latent = truncate_latent(latent, active_dims)
    return {
        sae_atom(dim): float(weight)
        for dim, weight in zip(latent.dimensions, latent.weights)
        if weight > 0.0
    }


def base_query_atoms(
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    *,
    active_dims: int = 0,
) -> QueryAtoms:
    atoms = bm25_query_atoms(query)
    atoms.update(sae_query_atoms(bundle, query, active_dims=active_dims))
    return atoms


def select_top_atoms(atoms: QueryAtoms, budget: int) -> QueryAtoms:
    if budget <= 0 or len(atoms) <= budget:
        return dict(atoms)
    rows = sorted(atoms.items(), key=lambda item: (-abs(item[1]), item[0]))
    return dict(rows[:budget])


def score_query_atoms(
    *,
    query_atoms: QueryAtoms,
    postings: AtomPostings,
    doc_ids: Sequence[str],
    top_k: int,
) -> tuple[Ranking, dict[str, float]]:
    scores: dict[int, float] = {}
    touched = 0
    touched_by_source: dict[str, int] = defaultdict(int)
    for atom, query_weight in query_atoms.items():
        posting_rows = postings.get(atom, [])
        source = atom_source(atom)
        touched += len(posting_rows)
        touched_by_source[source] += len(posting_rows)
        for doc_index, impact in posting_rows:
            scores[doc_index] = scores.get(doc_index, 0.0) + (
                query_weight * impact
            )
    ranking = [
        (doc_ids[doc_index], score)
        for doc_index, score in scores.items()
        if score > 0.0
    ]
    ranking.sort(key=lambda item: (-item[1], item[0]))
    counters = {
        'query_atoms': float(len(query_atoms)),
        'postings_touched': float(touched),
        'candidate_docs': float(len(scores)),
    }
    for source, count in touched_by_source.items():
        counters[f'{source}_postings_touched'] = float(count)
    return ranking[:top_k], counters


def run_atom_rankings(
    *,
    bundle: DatasetBundle,
    postings: AtomPostings,
    query_builder: Any,
    top_k: int,
) -> tuple[Rankings, dict[str, float]]:
    rankings: Rankings = {}
    timings: list[float] = []
    counters: dict[str, list[float]] = defaultdict(list)
    for query in bundle.queries:
        query_atoms = query_builder(query)
        started = time.perf_counter()
        ranking, query_counters = score_query_atoms(
            query_atoms=query_atoms,
            postings=postings,
            doc_ids=bundle.doc_ids,
            top_k=top_k,
        )
        timings.append((time.perf_counter() - started) * 1000.0)
        rankings[query.record_id] = ranking
        for key, value in query_counters.items():
            counters[key].append(value)
    performance = {
        'mean_ms': mean(timings),
        'median_ms': statistics.median(timings) if timings else 0.0,
    }
    for key, values in counters.items():
        performance[f'mean_{key}'] = mean(values)
        performance[f'p95_{key}'] = percentile(values, 95.0)
    return rankings, performance


def evaluate_run(
    *,
    bundle: DatasetBundle,
    rankings: Rankings,
    performance: dict[str, float],
    top_k: int,
) -> RunResult:
    return RunResult(
        metrics=metrics_row(bundle, rankings, top_k),
        performance=performance,
    )


def run_baseline(
    *,
    bundle: DatasetBundle,
    bm25_impacts: list[dict[Any, float]],
    sae_impacts: list[dict[Any, float]],
    taus: dict[str, float],
    args: argparse.Namespace,
) -> RunResult:
    started = time.perf_counter()
    rankings = fixed_rankings(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        taus=taus,
        bm25_weight=args.bm25_weight,
        sae_weight=args.sae_weight,
        query_active_dims=0,
        top_k=args.top_k,
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    performance = {'mean_ms': elapsed / max(1, len(bundle.queries))}
    return evaluate_run(
        bundle=bundle,
        rankings=rankings,
        performance=performance,
        top_k=args.top_k,
    )


def top_doc_tokens(
    row: dict[Any, float],
    *,
    budget: int,
) -> list[tuple[str, float]]:
    rows = [
        (str(token), float(impact))
        for token, impact in row.items()
        if impact > 0.0
    ]
    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows[:budget]


def top_doc_latents(
    bundle: DatasetBundle,
    doc_index: int,
    *,
    budget: int,
) -> list[tuple[int, float]]:
    latent = truncate_latent(bundle.doc_latents[doc_index], budget)
    rows = [
        (int(dim), float(weight))
        for dim, weight in zip(latent.dimensions, latent.weights)
        if weight > 0.0
    ]
    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows


def build_token_latent_graph(
    *,
    bundle: DatasetBundle,
    bm25_impacts: list[dict[Any, float]],
    doc_token_budget: int,
    doc_latent_budget: int,
    top_edges: int,
) -> dict[str, Any]:
    doc_count = len(bundle.documents)
    token_df: dict[str, int] = defaultdict(int)
    latent_df: dict[int, int] = defaultdict(int)
    pair_count: dict[tuple[str, int], int] = defaultdict(int)

    for doc_index in range(doc_count):
        tokens = [
            token
            for token, _impact in top_doc_tokens(
                bm25_impacts[doc_index],
                budget=doc_token_budget,
            )
        ]
        latents = [
            dim
            for dim, _weight in top_doc_latents(
                bundle,
                doc_index,
                budget=doc_latent_budget,
            )
        ]
        token_set = set(tokens)
        latent_set = set(latents)
        for token in token_set:
            token_df[token] += 1
        for dim in latent_set:
            latent_df[dim] += 1
        for token in token_set:
            for dim in latent_set:
                pair_count[(token, dim)] += 1

    token_to_latent: dict[str, list[tuple[int, float]]] = defaultdict(list)
    latent_to_token: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for (token, dim), count in pair_count.items():
        p_pair = count / max(1, doc_count)
        p_token = token_df[token] / max(1, doc_count)
        p_latent = latent_df[dim] / max(1, doc_count)
        if p_pair <= 0.0 or p_token <= 0.0 or p_latent <= 0.0:
            continue
        pmi = math.log(p_pair / (p_token * p_latent))
        if pmi <= 0.0:
            continue
        npmi = pmi / max(1e-9, -math.log(p_pair))
        if npmi <= 0.0:
            continue
        token_to_latent[token].append((dim, npmi))
        latent_to_token[dim].append((token, npmi))

    def trim_edges(rows: list[tuple[Any, float]]) -> list[tuple[Any, float]]:
        rows.sort(key=lambda item: (-item[1], str(item[0])))
        return rows[:top_edges]

    token_to_latent = {
        token: trim_edges(rows)
        for token, rows in token_to_latent.items()
    }
    latent_to_token = {
        dim: trim_edges(rows)
        for dim, rows in latent_to_token.items()
    }
    edge_scores = [
        score
        for rows in token_to_latent.values()
        for _dim, score in rows
    ]
    return {
        'token_to_latent': token_to_latent,
        'latent_to_token': latent_to_token,
        'stats': {
            'tokens': len(token_df),
            'latents': len(latent_df),
            'raw_pairs': len(pair_count),
            'token_edges': sum(len(rows) for rows in token_to_latent.values()),
            'latent_edges': sum(len(rows) for rows in latent_to_token.values()),
            'edge_score_mean': mean(edge_scores),
            'edge_score_p95': percentile(edge_scores, 95.0),
        },
    }


def expanded_query_atoms(
    *,
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    graph: dict[str, Any],
    expansion_weight: float,
) -> QueryAtoms:
    atoms = base_query_atoms(bundle, query)
    token_edges: dict[str, list[tuple[int, float]]] = graph['token_to_latent']
    latent_edges: dict[int, list[tuple[str, float]]] = graph['latent_to_token']
    for atom, value in list(atoms.items()):
        if atom.startswith(TOKEN_PREFIX):
            token = atom[len(TOKEN_PREFIX):]
            for dim, edge_score in token_edges.get(token, []):
                target = sae_atom(dim)
                atoms[target] = atoms.get(target, 0.0) + (
                    value * edge_score * expansion_weight
                )
        elif atom.startswith(SAE_PREFIX):
            dim = int(atom[len(SAE_PREFIX):])
            for token, edge_score in latent_edges.get(dim, []):
                target = token_atom(token)
                atoms[target] = atoms.get(target, 0.0) + (
                    value * edge_score * expansion_weight
                )
    return atoms


def build_mixed_atom_rows(
    *,
    base_rows: AtomRows,
    bundle: DatasetBundle,
    bm25_impacts: list[dict[Any, float]],
    graph: dict[str, Any],
    doc_token_budget: int,
    doc_latent_budget: int,
    top_doc_atoms: int,
) -> tuple[AtomRows, dict[str, Any]]:
    token_edges: dict[str, list[tuple[int, float]]] = graph['token_to_latent']
    edge_lookup = {
        (token, dim): edge_score
        for token, rows in token_edges.items()
        for dim, edge_score in rows
    }
    rows: AtomRows = [dict(row) for row in base_rows]
    mixed_counts: list[int] = []
    for doc_index, row in enumerate(rows):
        tokens = top_doc_tokens(
            bm25_impacts[doc_index],
            budget=doc_token_budget,
        )
        latents = top_doc_latents(
            bundle,
            doc_index,
            budget=doc_latent_budget,
        )
        mixed: list[tuple[str, float]] = []
        for token, token_impact in tokens:
            for dim, latent_weight in latents:
                edge_score = edge_lookup.get((token, dim))
                if edge_score is None:
                    continue
                impact = (
                    math.sqrt(max(0.0, token_impact * latent_weight))
                    * edge_score
                )
                if impact > 0.0:
                    mixed.append((mixed_atom(token, dim), impact))
        mixed.sort(key=lambda item: (-item[1], item[0]))
        for atom, impact in mixed[:top_doc_atoms]:
            row[atom] = impact
        mixed_counts.append(min(len(mixed), top_doc_atoms))
    return rows, {
        'mixed_active_dims_mean': mean(mixed_counts),
        'mixed_active_dims_p95': percentile(mixed_counts, 95.0),
    }


def query_mixed_atoms(
    *,
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    graph: dict[str, Any],
    top_query_atoms: int,
) -> QueryAtoms:
    atoms = base_query_atoms(bundle, query)
    token_edges: dict[str, list[tuple[int, float]]] = graph['token_to_latent']
    token_terms = {
        atom[len(TOKEN_PREFIX):]: weight
        for atom, weight in atoms.items()
        if atom.startswith(TOKEN_PREFIX)
    }
    latent_terms = {
        int(atom[len(SAE_PREFIX):]): weight
        for atom, weight in atoms.items()
        if atom.startswith(SAE_PREFIX)
    }
    mixed_rows: list[tuple[str, float]] = []
    for token, token_weight in token_terms.items():
        for dim, edge_score in token_edges.get(token, []):
            latent_weight = latent_terms.get(dim)
            if latent_weight is None:
                continue
            weight = (
                math.sqrt(max(0.0, token_weight * latent_weight))
                * edge_score
            )
            if weight > 0.0:
                mixed_rows.append((mixed_atom(token, dim), weight))
    mixed_rows.sort(key=lambda item: (-item[1], item[0]))
    for atom, weight in mixed_rows[:top_query_atoms]:
        atoms[atom] = weight
    return atoms


def split_fold(query_id: str, *, folds: int) -> int:
    return sum(ord(char) for char in query_id) % max(1, folds)


def train_atom_reliability(
    *,
    bundle: DatasetBundle,
    atom_rows: AtomRows,
    fold: int,
    folds: int,
) -> dict[str, float]:
    doc_id_to_index = {
        doc_id: index
        for index, doc_id in enumerate(bundle.doc_ids)
    }
    df: dict[str, int] = defaultdict(int)
    for row in atom_rows:
        for atom in row:
            df[atom] += 1

    relevant_counts: dict[str, float] = defaultdict(float)
    relevant_total = 0.0
    for query in bundle.queries:
        if split_fold(query.record_id, folds=folds) == fold:
            continue
        qrels = bundle.quality_qrels.get(query.record_id, {})
        for doc_id, weight in qrels.items():
            doc_index = doc_id_to_index.get(doc_id)
            if doc_index is None or weight <= 0.0:
                continue
            relevant_total += float(weight)
            for atom in atom_rows[doc_index]:
                relevant_counts[atom] += float(weight)

    doc_count = max(1, len(atom_rows))
    reliability: dict[str, float] = {}
    for atom, count in relevant_counts.items():
        background = df.get(atom, 0) / doc_count
        observed = count / max(1.0, relevant_total)
        lift = (observed + 1e-6) / max(1e-6, background)
        reliability[atom] = min(3.0, max(0.25, math.sqrt(lift)))
    return reliability


def learned_query_atoms(
    *,
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    reliability: dict[str, float],
    budget: int,
) -> QueryAtoms:
    atoms = base_query_atoms(bundle, query)
    weighted = {
        atom: value * reliability.get(atom, 1.0)
        for atom, value in atoms.items()
    }

    # Preserve exact lexical anchors, then spend the remaining budget on the
    # highest learned semantic atoms. This is the lightweight proxy for a mixed
    # sparse encoder's query-side active-dimension budget.
    lexical = {
        atom: value
        for atom, value in weighted.items()
        if atom.startswith(TOKEN_PREFIX)
    }
    semantic = {
        atom: value
        for atom, value in weighted.items()
        if not atom.startswith(TOKEN_PREFIX)
    }
    remaining = max(0, budget - len(lexical))
    selected = dict(lexical)
    selected.update(select_top_atoms(semantic, remaining))
    return selected


def run_learned_budget(
    *,
    bundle: DatasetBundle,
    postings: AtomPostings,
    atom_rows: AtomRows,
    budget: int,
    folds: int,
    top_k: int,
) -> tuple[Rankings, dict[str, float]]:
    rankings: Rankings = {}
    timings: list[float] = []
    counters: dict[str, list[float]] = defaultdict(list)
    reliabilities = {
        fold: train_atom_reliability(
            bundle=bundle,
            atom_rows=atom_rows,
            fold=fold,
            folds=folds,
        )
        for fold in range(max(1, folds))
    }
    for query in bundle.queries:
        fold = split_fold(query.record_id, folds=folds)
        query_atoms = learned_query_atoms(
            bundle=bundle,
            query=query,
            reliability=reliabilities[fold],
            budget=budget,
        )
        started = time.perf_counter()
        ranking, query_counters = score_query_atoms(
            query_atoms=query_atoms,
            postings=postings,
            doc_ids=bundle.doc_ids,
            top_k=top_k,
        )
        timings.append((time.perf_counter() - started) * 1000.0)
        rankings[query.record_id] = ranking
        for key, value in query_counters.items():
            counters[key].append(value)

    performance = {
        'mean_ms': mean(timings),
        'median_ms': statistics.median(timings) if timings else 0.0,
        'folds': float(folds),
        'budget': float(budget),
    }
    for key, values in counters.items():
        performance[f'mean_{key}'] = mean(values)
        performance[f'p95_{key}'] = percentile(values, 95.0)
    return rankings, performance


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    bundle = load_bundle(dataset, args)
    bm25_impacts = postings_to_impacts(
        bundle.bm25_postings,
        source='bm25',
        doc_count=len(bundle.documents),
    )
    sae_impacts = postings_to_impacts(
        bundle.sae_postings,
        source='sae',
        doc_count=len(bundle.documents),
    )
    taus = estimate_taus(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        top_k=args.top_k,
    )

    baseline = run_baseline(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        taus=taus,
        args=args,
    )

    raw_rows = build_base_atom_rows(
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        bm25_scale=1.0,
        sae_scale=1.0,
    )
    raw_postings, raw_stats = build_postings(raw_rows)
    raw_rankings, raw_perf = run_atom_rankings(
        bundle=bundle,
        postings=raw_postings,
        query_builder=lambda query: base_query_atoms(bundle, query),
        top_k=args.top_k,
    )

    scaled_rows = build_base_atom_rows(
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        bm25_scale=args.bm25_weight / max(1e-9, taus['bm25']),
        sae_scale=args.sae_weight / max(1e-9, taus['sae']),
    )
    scaled_postings, scaled_stats = build_postings(scaled_rows)
    scaled_rankings, scaled_perf = run_atom_rankings(
        bundle=bundle,
        postings=scaled_postings,
        query_builder=lambda query: base_query_atoms(bundle, query),
        top_k=args.top_k,
    )
    for key in [
        'mean_query_atoms',
        'p95_query_atoms',
        'mean_postings_touched',
        'p95_postings_touched',
        'mean_candidate_docs',
        'p95_candidate_docs',
    ]:
        baseline.performance[key] = scaled_perf.get(key, 0.0)

    graph = build_token_latent_graph(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        doc_token_budget=args.doc_token_budget,
        doc_latent_budget=args.doc_latent_budget,
        top_edges=args.graph_top_edges,
    )
    graph_rankings, graph_perf = run_atom_rankings(
        bundle=bundle,
        postings=scaled_postings,
        query_builder=lambda query: expanded_query_atoms(
            bundle=bundle,
            query=query,
            graph=graph,
            expansion_weight=args.graph_expansion_weight,
        ),
        top_k=args.top_k,
    )

    mixed_rows, mixed_stats = build_mixed_atom_rows(
        base_rows=scaled_rows,
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        graph=graph,
        doc_token_budget=args.doc_token_budget,
        doc_latent_budget=args.doc_latent_budget,
        top_doc_atoms=args.mixed_top_doc_atoms,
    )
    mixed_postings, mixed_index_stats = build_postings(mixed_rows)
    mixed_rankings, mixed_perf = run_atom_rankings(
        bundle=bundle,
        postings=mixed_postings,
        query_builder=lambda query: query_mixed_atoms(
            bundle=bundle,
            query=query,
            graph=graph,
            top_query_atoms=args.mixed_top_query_atoms,
        ),
        top_k=args.top_k,
    )

    runs: dict[str, RunResult] = {
        'milestone1_fixed_saturation': baseline,
        'route1_single_atom_raw': evaluate_run(
            bundle=bundle,
            rankings=raw_rankings,
            performance=raw_perf,
            top_k=args.top_k,
        ),
        'route1_single_atom_scaled': evaluate_run(
            bundle=bundle,
            rankings=scaled_rankings,
            performance=scaled_perf,
            top_k=args.top_k,
        ),
        'route2_graph_expansion': evaluate_run(
            bundle=bundle,
            rankings=graph_rankings,
            performance=graph_perf,
            top_k=args.top_k,
        ),
        'route2_mixed_atoms': evaluate_run(
            bundle=bundle,
            rankings=mixed_rankings,
            performance=mixed_perf,
            top_k=args.top_k,
        ),
    }

    for budget in parse_int_csv(args.learned_query_budgets):
        learned_rankings, learned_perf = run_learned_budget(
            bundle=bundle,
            postings=scaled_postings,
            atom_rows=scaled_rows,
            budget=budget,
            folds=args.folds,
            top_k=args.top_k,
        )
        runs[f'route3_learned_atom_budget_{budget}'] = evaluate_run(
            bundle=bundle,
            rankings=learned_rankings,
            performance=learned_perf,
            top_k=args.top_k,
        )

    return {
        'dataset': dataset,
        'config': {
            'documents': len(bundle.documents),
            'queries': len(bundle.queries),
            'taus': taus,
        },
        'index_stats': {
            'raw_atoms': raw_stats,
            'scaled_atoms': scaled_stats,
            'graph': graph['stats'],
            'mixed_atoms': mixed_stats | mixed_index_stats,
        },
        'runs': {
            name: {
                'metrics': result.metrics,
                'performance': result.performance,
            }
            for name, result in runs.items()
        },
    }


def summarize(results: dict[str, Any]) -> dict[str, Any]:
    run_names = sorted({
        run_name
        for dataset_result in results.values()
        for run_name in dataset_result['runs']
    })
    summary: dict[str, Any] = {}
    for run_name in run_names:
        metric_values: dict[str, list[float]] = defaultdict(list)
        perf_values: dict[str, list[float]] = defaultdict(list)
        for dataset_result in results.values():
            run = dataset_result['runs'].get(run_name)
            if run is None:
                continue
            for key, value in run['metrics'].items():
                metric_values[key].append(float(value))
            for key, value in run['performance'].items():
                perf_values[key].append(float(value))
        summary[run_name] = {
            'metrics': {
                key: mean(values)
                for key, values in sorted(metric_values.items())
            },
            'performance': {
                key: mean(values)
                for key, values in sorted(perf_values.items())
            },
        }
    return summary


def format_float(value: float) -> str:
    return f'{value:.4f}'


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    summary = payload['summary']
    lines = [
        '# SAE Milestone 2 Deep-Fusion Results',
        '',
        '## Configuration',
        '',
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `top_k`: `{payload['config']['top_k']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        f"- `score_mode`: `{payload['config']['score_mode']}`",
        '',
        '## Mean Quality Matrix',
        '',
        '| Run | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for run_name, row in summary.items():
        metrics = row['metrics']
        lines.append(
            f'| `{run_name}` | '
            f"{format_float(metrics.get('recall_at_20', 0.0))} | "
            f"{format_float(metrics.get('recall_at_100', 0.0))} | "
            f"{format_float(metrics.get('mrr_at_20', 0.0))} | "
            f"{format_float(metrics.get('ndcg_at_10', 0.0))} | "
            f"{format_float(metrics.get('map_at_100', 0.0))} |"
        )

    lines.extend([
        '',
        '## Mean Cost Proxies',
        '',
        '| Run | Mean ms | Query atoms | Postings touched | Candidate docs |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for run_name, row in summary.items():
        perf = row['performance']
        lines.append(
            f'| `{run_name}` | '
            f"{format_float(perf.get('mean_ms', 0.0))} | "
            f"{format_float(perf.get('mean_query_atoms', 0.0))} | "
            f"{format_float(perf.get('mean_postings_touched', 0.0))} | "
            f"{format_float(perf.get('mean_candidate_docs', 0.0))} |"
        )

    lines.extend([
        '',
        '## Dataset Details',
        '',
    ])
    for dataset, dataset_result in payload['results'].items():
        lines.extend([
            f'### `{dataset}`',
            '',
            '| Run | Recall@100 | MRR@20 | Postings touched | Candidates |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        for run_name, run in dataset_result['runs'].items():
            metrics = run['metrics']
            perf = run['performance']
            lines.append(
                f'| `{run_name}` | '
                f"{format_float(metrics.get('recall_at_100', 0.0))} | "
                f"{format_float(metrics.get('mrr_at_20', 0.0))} | "
                f"{format_float(perf.get('mean_postings_touched', 0.0))} | "
                f"{format_float(perf.get('mean_candidate_docs', 0.0))} |"
            )
        lines.append('')

    lines.extend([
        '## First-Pass Interpretation',
        '',
        '- Route 1 is successful only if source-blind atom calibration stays near '
        'the milestone-1 fixed-saturation quality while reducing fanout.',
        '- Route 2 is successful only if graph or mixed atoms improve the '
        'quality/cost frontier, not just quality through more expansion.',
        '- Route 3 is only a lightweight learned-query-budget proxy here. It '
        'is useful if it cuts fanout without a large Recall@100 loss.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for dataset in args.datasets:
        print(f'[{dataset}] milestone-2 deep fusion start', flush=True)
        results[dataset] = run_dataset(dataset, args)

    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': list(args.datasets),
            'run_name': args.run_name,
            'top_k': args.top_k,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'graph_top_edges': args.graph_top_edges,
            'graph_expansion_weight': args.graph_expansion_weight,
            'learned_query_budgets': parse_int_csv(
                args.learned_query_budgets
            ),
            'folds': args.folds,
        },
        'results': results,
        'summary': summarize(results),
    }
    write_json(args.output_dir / 'milestone2_deep_fusion.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote milestone-2 deep fusion -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
