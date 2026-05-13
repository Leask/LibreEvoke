#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from research_sae_bm25_sae_matrix_report import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
)
from research_sae_common import EmbeddingRecord, write_json
from research_sae_milestone2_deep_fusion import (
    MIXED_PREFIX,
    SAE_PREFIX,
    TOKEN_PREFIX,
    AtomPostings,
    AtomRows,
    QueryAtoms,
    Ranking,
    Rankings,
    atom_source,
    base_query_atoms,
    build_base_atom_rows,
    build_postings,
    build_token_latent_graph,
    evaluate_run,
    mean,
    metric_projection,
    mixed_atom,
    query_mixed_atoms,
    run_atom_rankings,
    sae_atom,
    score_query_atoms,
    select_top_atoms,
    split_fold,
    top_doc_latents,
    top_doc_tokens,
    train_atom_reliability,
)
from research_sae_phase5_gap_exploration import (
    DatasetBundle,
    load_bundle,
    metrics_row,
)
from research_sae_pre_sql_unified_exploration import (
    estimate_taus,
    postings_to_impacts,
)


DEFAULT_OUTPUT_DIR = (
    Path('results') / 'sae' / 'milestone2' / 'followup-experiments'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run milestone-2 follow-up experiments for evidence atoms.',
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
    parser.add_argument('--folds', type=int, default=2)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--doc-token-budget', type=int, default=24)
    parser.add_argument('--doc-latent-budget', type=int, default=32)
    parser.add_argument('--graph-top-edges', type=int, default=8)
    parser.add_argument('--mixed-top-doc-atoms', type=int, default=32)
    parser.add_argument('--mixed-top-query-atoms', type=int, default=32)
    parser.add_argument('--mixed-max-parent-df-ratio', type=float, default=0.85)
    parser.add_argument('--parent-suppression', default='0.5,0.25')
    parser.add_argument('--impact-head-sizes', default='8,16,32,64')
    parser.add_argument('--selector-budgets', default='32,64')
    parser.add_argument('--retrieval-budgets', default='32,64')
    parser.add_argument('--training-epochs', type=int, default=4)
    parser.add_argument('--training-learning-rate', type=float, default=0.08)
    parser.add_argument('--training-negatives', type=int, default=8)
    parser.add_argument('--training-l2', type=float, default=1.0e-3)
    parser.add_argument('--training-fanout-penalty', type=float, default=0.03)
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one integer')
    return rows


def parse_float_csv(value: str) -> list[float]:
    rows = [float(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one float')
    return rows


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[min(len(ordered) - 1, max(0, index))]


def format_float(value: float) -> str:
    return f'{value:.4f}'


def doc_id_to_index(bundle: DatasetBundle) -> dict[str, int]:
    return {
        doc_id: index
        for index, doc_id in enumerate(bundle.doc_ids)
    }


def atom_df(rows: AtomRows) -> dict[str, int]:
    df: dict[str, int] = defaultdict(int)
    for row in rows:
        for atom in row:
            df[atom] += 1
    return dict(df)


def run_rankings_with_builder(
    *,
    bundle: DatasetBundle,
    postings: AtomPostings,
    query_builder: Any,
    top_k: int,
) -> dict[str, Any]:
    rankings, perf = run_atom_rankings(
        bundle=bundle,
        postings=postings,
        query_builder=query_builder,
        top_k=top_k,
    )
    result = evaluate_run(
        bundle=bundle,
        rankings=rankings,
        performance=perf,
        top_k=top_k,
    )
    return {
        'metrics': result.metrics,
        'performance': result.performance,
    }


def build_selective_mixed_rows(
    *,
    base_rows: AtomRows,
    bundle: DatasetBundle,
    bm25_impacts: list[dict[Any, float]],
    graph: dict[str, Any],
    doc_token_budget: int,
    doc_latent_budget: int,
    top_doc_atoms: int,
    max_parent_df_ratio: float,
) -> tuple[AtomRows, dict[str, Any], set[str]]:
    base_df = atom_df(base_rows)
    token_edges: dict[str, list[tuple[int, float]]] = graph['token_to_latent']
    edge_lookup = {
        (token, dim): edge_score
        for token, rows in token_edges.items()
        for dim, edge_score in rows
    }
    raw_doc_mixed: list[list[tuple[str, str, str, float]]] = []
    mixed_docs: dict[str, set[int]] = defaultdict(set)

    for doc_index in range(len(bundle.documents)):
        doc_mixed: list[tuple[str, str, str, float]] = []
        tokens = top_doc_tokens(
            bm25_impacts[doc_index],
            budget=doc_token_budget,
        )
        latents = top_doc_latents(
            bundle,
            doc_index,
            budget=doc_latent_budget,
        )
        for token, token_impact in tokens:
            for dim, latent_weight in latents:
                edge_score = edge_lookup.get((token, dim))
                if edge_score is None:
                    continue
                atom = mixed_atom(token, dim)
                impact = (
                    math.sqrt(max(0.0, token_impact * latent_weight))
                    * edge_score
                )
                if impact <= 0.0:
                    continue
                token_parent = f'{TOKEN_PREFIX}{token}'
                sae_parent = f'{SAE_PREFIX}{int(dim)}'
                doc_mixed.append((atom, token_parent, sae_parent, impact))
                mixed_docs[atom].add(doc_index)
        raw_doc_mixed.append(doc_mixed)

    allowed: set[str] = set()
    for atom, docs in mixed_docs.items():
        payload = atom[len(MIXED_PREFIX):]
        token, dim_text = payload.rsplit('|', 1)
        token_parent = f'{TOKEN_PREFIX}{token}'
        sae_parent = f'{SAE_PREFIX}{int(dim_text)}'
        parent_df = min(
            base_df.get(token_parent, 0),
            base_df.get(sae_parent, 0),
        )
        if parent_df <= 0:
            continue
        if len(docs) < parent_df * max_parent_df_ratio:
            allowed.add(atom)

    rows: AtomRows = [dict(row) for row in base_rows]
    mixed_counts: list[int] = []
    for doc_index, candidates in enumerate(raw_doc_mixed):
        selected = [
            (atom, impact)
            for atom, _token_parent, _sae_parent, impact in candidates
            if atom in allowed
        ]
        selected.sort(key=lambda item: (-item[1], item[0]))
        for atom, impact in selected[:top_doc_atoms]:
            rows[doc_index][atom] = impact
        mixed_counts.append(min(len(selected), top_doc_atoms))

    postings, stats = build_postings(rows)
    stats.update({
        'allowed_mixed_atoms': len(allowed),
        'mixed_active_dims_mean': mean(mixed_counts),
        'mixed_active_dims_p95': percentile(mixed_counts, 95.0),
    })
    return rows, stats, allowed


def selective_mixed_query_atoms(
    *,
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    graph: dict[str, Any],
    allowed: set[str],
    top_query_atoms: int,
    suppression: float,
) -> QueryAtoms:
    atoms = query_mixed_atoms(
        bundle=bundle,
        query=query,
        graph=graph,
        top_query_atoms=top_query_atoms,
    )
    mixed_rows = [
        atom
        for atom in atoms
        if atom.startswith(MIXED_PREFIX) and atom in allowed
    ]
    atoms = {
        atom: value
        for atom, value in atoms.items()
        if not atom.startswith(MIXED_PREFIX) or atom in allowed
    }
    suppressed_dims: set[str] = set()
    for atom in mixed_rows:
        dim = atom.rsplit('|', 1)[1]
        suppressed_dims.add(f'{SAE_PREFIX}{int(dim)}')
    for atom in suppressed_dims:
        if atom in atoms:
            atoms[atom] *= suppression
    return atoms


def exact_score_candidates(
    *,
    candidates: set[int],
    query_atoms: QueryAtoms,
    rows: AtomRows,
    doc_ids: Sequence[str],
    top_k: int,
) -> Ranking:
    ranking: Ranking = []
    for doc_index in candidates:
        row = rows[doc_index]
        score = sum(
            query_weight * row.get(atom, 0.0)
            for atom, query_weight in query_atoms.items()
        )
        if score > 0.0:
            ranking.append((doc_ids[doc_index], score))
    ranking.sort(key=lambda item: (-item[1], item[0]))
    return ranking[:top_k]


def run_impact_head(
    *,
    bundle: DatasetBundle,
    rows: AtomRows,
    postings: AtomPostings,
    head_size: int,
    top_k: int,
) -> dict[str, Any]:
    heads = {
        atom: sorted(
            posting_rows,
            key=lambda item: (-item[1], bundle.doc_ids[item[0]]),
        )[:head_size]
        for atom, posting_rows in postings.items()
    }
    timings: list[float] = []
    candidates_counts: list[float] = []
    touched_counts: list[float] = []
    rankings: Rankings = {}
    for query in bundle.queries:
        query_atoms = base_query_atoms(bundle, query)
        started = time.perf_counter()
        candidates: set[int] = set()
        touched = 0
        for atom in query_atoms:
            head_rows = heads.get(atom, [])
            touched += len(head_rows)
            for doc_index, _impact in head_rows:
                candidates.add(doc_index)
        rankings[query.record_id] = exact_score_candidates(
            candidates=candidates,
            query_atoms=query_atoms,
            rows=rows,
            doc_ids=bundle.doc_ids,
            top_k=top_k,
        )
        timings.append((time.perf_counter() - started) * 1000.0)
        candidates_counts.append(float(len(candidates)))
        touched_counts.append(float(touched))
    result = evaluate_run(
        bundle=bundle,
        rankings=rankings,
        performance={
            'mean_ms': mean(timings),
            'mean_query_atoms': mean([
                float(len(base_query_atoms(bundle, query)))
                for query in bundle.queries
            ]),
            'mean_postings_touched': mean(touched_counts),
            'mean_candidate_docs': mean(candidates_counts),
            'head_size': float(head_size),
        },
        top_k=top_k,
    )
    return {
        'metrics': result.metrics,
        'performance': result.performance,
    }


def unsupervised_df_reliability(
    *,
    rows: AtomRows,
    alpha: float,
) -> dict[str, float]:
    df = atom_df(rows)
    doc_count = max(1, len(rows))
    values = {
        atom: math.log(1.0 + (doc_count + 0.5) / (count + 0.5))
        for atom, count in df.items()
    }
    median_idf = statistics.median(values.values()) if values else 1.0
    median_idf = median_idf or 1.0
    return {
        atom: max(0.15, min(3.0, (idf / median_idf) ** alpha))
        for atom, idf in values.items()
    }


def run_reliability_full(
    *,
    bundle: DatasetBundle,
    postings: AtomPostings,
    reliability_by_fold: dict[int, dict[str, float]],
    folds: int,
    top_k: int,
) -> dict[str, Any]:
    def builder(query: EmbeddingRecord) -> QueryAtoms:
        reliability = reliability_by_fold[split_fold(query.record_id, folds=folds)]
        return {
            atom: value * reliability.get(atom, 1.0)
            for atom, value in base_query_atoms(bundle, query).items()
        }

    return run_rankings_with_builder(
        bundle=bundle,
        postings=postings,
        query_builder=builder,
        top_k=top_k,
    )


def graph_conditioned_selector(
    *,
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    graph: dict[str, Any],
    reliability: dict[str, float],
    df_cost: dict[str, float],
    budget: int,
) -> QueryAtoms:
    atoms = base_query_atoms(bundle, query)
    token_terms = {
        atom[len(TOKEN_PREFIX):]
        for atom in atoms
        if atom.startswith(TOKEN_PREFIX)
    }
    connected_latents: set[str] = set()
    token_edges: dict[str, list[tuple[int, float]]] = graph['token_to_latent']
    for token in token_terms:
        for dim, _score in token_edges.get(token, []):
            connected_latents.add(sae_atom(dim))

    lexical = {
        atom: value
        for atom, value in atoms.items()
        if atom.startswith(TOKEN_PREFIX)
    }
    semantic_scores: list[tuple[str, float, float]] = []
    for atom, value in atoms.items():
        if atom.startswith(TOKEN_PREFIX):
            continue
        edge_bonus = 1.35 if atom in connected_latents else 1.0
        score = (
            abs(value)
            * reliability.get(atom, 1.0)
            * edge_bonus
            / max(0.1, df_cost.get(atom, 1.0))
        )
        semantic_scores.append((atom, value, score))
    semantic_scores.sort(key=lambda item: (-item[2], item[0]))
    remaining = max(0, budget - len(lexical))
    selected = dict(lexical)
    for atom, value, _score in semantic_scores[:remaining]:
        selected[atom] = value * reliability.get(atom, 1.0)
    return selected


def run_query_conditioned_selector(
    *,
    bundle: DatasetBundle,
    postings: AtomPostings,
    rows: AtomRows,
    graph: dict[str, Any],
    budget: int,
    top_k: int,
) -> dict[str, Any]:
    reliability = unsupervised_df_reliability(rows=rows, alpha=0.35)
    df = atom_df(rows)
    doc_count = max(1, len(rows))
    max_cost = math.log1p(doc_count)
    df_cost = {
        atom: 0.25 + math.log1p(count) / max_cost
        for atom, count in df.items()
    }
    return run_rankings_with_builder(
        bundle=bundle,
        postings=postings,
        query_builder=lambda query: graph_conditioned_selector(
            bundle=bundle,
            query=query,
            graph=graph,
            reliability=reliability,
            df_cost=df_cost,
            budget=budget,
        ),
        top_k=top_k,
    )


def sae_doc_row(row: dict[str, float]) -> dict[int, float]:
    output: dict[int, float] = {}
    for atom, impact in row.items():
        if atom.startswith(SAE_PREFIX):
            output[int(atom[len(SAE_PREFIX):])] = impact
    return output


def train_retrieval_aware_sae_weights(
    *,
    bundle: DatasetBundle,
    rows: AtomRows,
    train_fold: int,
    folds: int,
    top_rankings: Rankings,
    epochs: int,
    learning_rate: float,
    negatives: int,
    l2: float,
    fanout_penalty: float,
    seed: int,
) -> dict[int, float]:
    rng = random.Random(seed + train_fold)
    doc_lookup = doc_id_to_index(bundle)
    sae_rows = [sae_doc_row(row) for row in rows]
    dims = sorted({
        dim
        for row in sae_rows
        for dim in row
    })
    weights = {dim: 1.0 for dim in dims}
    df = defaultdict(int)
    for row in sae_rows:
        for dim in row:
            df[dim] += 1
    max_df_cost = math.log1p(max(df.values(), default=1))
    df_cost = {
        dim: math.log1p(count) / max(1.0, max_df_cost)
        for dim, count in df.items()
    }

    examples: list[tuple[QueryAtoms, int, list[int]]] = []
    for query in bundle.queries:
        if split_fold(query.record_id, folds=folds) == train_fold:
            continue
        qrels = bundle.quality_qrels.get(query.record_id, {})
        positive_docs = [
            doc_lookup[doc_id]
            for doc_id, score in qrels.items()
            if score > 0.0 and doc_id in doc_lookup
        ]
        if not positive_docs:
            continue
        relevant = set(qrels)
        ranked_negatives = [
            doc_lookup[doc_id]
            for doc_id, _score in top_rankings.get(query.record_id, [])
            if doc_id in doc_lookup and doc_id not in relevant
        ][:negatives]
        if not ranked_negatives:
            all_indices = list(range(len(bundle.documents)))
            ranked_negatives = rng.sample(
                all_indices,
                k=min(negatives, len(all_indices)),
            )
        query_atoms = {
            int(atom[len(SAE_PREFIX):]): value
            for atom, value in base_query_atoms(bundle, query).items()
            if atom.startswith(SAE_PREFIX)
        }
        for positive in positive_docs:
            examples.append((query_atoms, positive, ranked_negatives))

    if not examples:
        return weights

    for _epoch in range(max(1, epochs)):
        rng.shuffle(examples)
        for query_atoms, positive, negative_docs in examples:
            negative = rng.choice(negative_docs)
            delta: dict[int, float] = {}
            positive_row = sae_rows[positive]
            negative_row = sae_rows[negative]
            for dim, query_weight in query_atoms.items():
                diff = positive_row.get(dim, 0.0) - negative_row.get(dim, 0.0)
                if diff != 0.0:
                    delta[dim] = query_weight * diff
            if not delta:
                continue
            margin = sum(weights.get(dim, 1.0) * value for dim, value in delta.items())
            gradient_scale = -1.0 / (1.0 + math.exp(min(30.0, margin)))
            for dim, value in delta.items():
                regularizer = l2 * (weights.get(dim, 1.0) - 1.0)
                regularizer += fanout_penalty * df_cost.get(dim, 0.0)
                weights[dim] -= learning_rate * (
                    gradient_scale * value + regularizer
                )
                weights[dim] = max(0.05, min(4.0, weights[dim]))
    return weights


def retrieval_aware_query_atoms(
    *,
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    weights: dict[int, float],
    budget: int,
) -> QueryAtoms:
    atoms = base_query_atoms(bundle, query)
    lexical = {
        atom: value
        for atom, value in atoms.items()
        if atom.startswith(TOKEN_PREFIX)
    }
    sae_rows: list[tuple[str, float]] = []
    for atom, value in atoms.items():
        if not atom.startswith(SAE_PREFIX):
            continue
        dim = int(atom[len(SAE_PREFIX):])
        weighted = value * weights.get(dim, 1.0)
        sae_rows.append((atom, weighted))
    sae_rows.sort(key=lambda item: (-abs(item[1]), item[0]))
    selected = dict(lexical)
    remaining = max(0, budget - len(lexical))
    selected.update(dict(sae_rows[:remaining]))
    return selected


def run_retrieval_aware_sae_training(
    *,
    bundle: DatasetBundle,
    rows: AtomRows,
    postings: AtomPostings,
    top_rankings: Rankings,
    budget: int,
    folds: int,
    epochs: int,
    learning_rate: float,
    negatives: int,
    l2: float,
    fanout_penalty: float,
    seed: int,
    top_k: int,
) -> dict[str, Any]:
    weights_by_fold = {
        fold: train_retrieval_aware_sae_weights(
            bundle=bundle,
            rows=rows,
            train_fold=fold,
            folds=folds,
            top_rankings=top_rankings,
            epochs=epochs,
            learning_rate=learning_rate,
            negatives=negatives,
            l2=l2,
            fanout_penalty=fanout_penalty,
            seed=seed,
        )
        for fold in range(max(1, folds))
    }

    def builder(query: EmbeddingRecord) -> QueryAtoms:
        fold = split_fold(query.record_id, folds=folds)
        return retrieval_aware_query_atoms(
            bundle=bundle,
            query=query,
            weights=weights_by_fold[fold],
            budget=budget,
        )

    result = run_rankings_with_builder(
        bundle=bundle,
        postings=postings,
        query_builder=builder,
        top_k=top_k,
    )
    learned_values = [
        value
        for weights in weights_by_fold.values()
        for value in weights.values()
    ]
    result['training'] = {
        'weight_mean': mean(learned_values),
        'weight_p95': percentile(learned_values, 95.0),
        'folds': folds,
        'epochs': epochs,
        'budget': budget,
    }
    return result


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
    rows = build_base_atom_rows(
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        bm25_scale=args.bm25_weight / max(1e-9, taus['bm25']),
        sae_scale=args.sae_weight / max(1e-9, taus['sae']),
    )
    postings, index_stats = build_postings(rows)
    route1_rankings, route1_perf = run_atom_rankings(
        bundle=bundle,
        postings=postings,
        query_builder=lambda query: base_query_atoms(bundle, query),
        top_k=args.top_k,
    )
    runs: dict[str, Any] = {
        'route1_scaled_atom': {
            'metrics': metrics_row(bundle, route1_rankings, args.top_k),
            'performance': route1_perf,
        },
    }

    graph = build_token_latent_graph(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        doc_token_budget=args.doc_token_budget,
        doc_latent_budget=args.doc_latent_budget,
        top_edges=args.graph_top_edges,
    )
    selective_rows, selective_stats, allowed = build_selective_mixed_rows(
        base_rows=rows,
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        graph=graph,
        doc_token_budget=args.doc_token_budget,
        doc_latent_budget=args.doc_latent_budget,
        top_doc_atoms=args.mixed_top_doc_atoms,
        max_parent_df_ratio=args.mixed_max_parent_df_ratio,
    )
    selective_postings, _post_stats = build_postings(selective_rows)
    for suppression in parse_float_csv(args.parent_suppression):
        runs[f'selective_mixed_suppress_{suppression:g}'] = (
            run_rankings_with_builder(
                bundle=bundle,
                postings=selective_postings,
                query_builder=lambda query, suppression=suppression: (
                    selective_mixed_query_atoms(
                        bundle=bundle,
                        query=query,
                        graph=graph,
                        allowed=allowed,
                        top_query_atoms=args.mixed_top_query_atoms,
                        suppression=suppression,
                    )
                ),
                top_k=args.top_k,
            )
        )

    for head_size in parse_int_csv(args.impact_head_sizes):
        runs[f'impact_head_{head_size}'] = run_impact_head(
            bundle=bundle,
            rows=rows,
            postings=postings,
            head_size=head_size,
            top_k=args.top_k,
        )

    reliability_by_fold = {
        fold: train_atom_reliability(
            bundle=bundle,
            atom_rows=rows,
            fold=fold,
            folds=args.folds,
        )
        for fold in range(max(1, args.folds))
    }
    runs['atom_local_qrel_lift'] = run_reliability_full(
        bundle=bundle,
        postings=postings,
        reliability_by_fold=reliability_by_fold,
        folds=args.folds,
        top_k=args.top_k,
    )
    unsupervised = unsupervised_df_reliability(rows=rows, alpha=0.5)
    runs['atom_local_df_penalty'] = run_reliability_full(
        bundle=bundle,
        postings=postings,
        reliability_by_fold={
            fold: unsupervised
            for fold in range(max(1, args.folds))
        },
        folds=args.folds,
        top_k=args.top_k,
    )

    for budget in parse_int_csv(args.selector_budgets):
        runs[f'query_conditioned_selector_{budget}'] = (
            run_query_conditioned_selector(
                bundle=bundle,
                postings=postings,
                rows=rows,
                graph=graph,
                budget=budget,
                top_k=args.top_k,
            )
        )

    for budget in parse_int_csv(args.retrieval_budgets):
        runs[f'retrieval_aware_sae_train_{budget}'] = (
            run_retrieval_aware_sae_training(
                bundle=bundle,
                rows=rows,
                postings=postings,
                top_rankings=route1_rankings,
                budget=budget,
                folds=args.folds,
                epochs=args.training_epochs,
                learning_rate=args.training_learning_rate,
                negatives=args.training_negatives,
                l2=args.training_l2,
                fanout_penalty=args.training_fanout_penalty,
                seed=args.seed,
                top_k=args.top_k,
            )
        )

    return {
        'dataset': dataset,
        'config': {
            'documents': len(bundle.documents),
            'queries': len(bundle.queries),
            'taus': taus,
        },
        'index_stats': {
            'base_atoms': index_stats,
            'graph': graph['stats'],
            'selective_mixed': selective_stats,
        },
        'runs': runs,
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


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Milestone 2 Follow-Up Experiment Results',
        '',
        '## Configuration',
        '',
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `top_k`: `{payload['config']['top_k']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        '',
        '## Mean Quality Matrix',
        '',
        '| Run | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for run_name, row in payload['summary'].items():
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
        '| Run | Query atoms | Postings touched | Candidate docs | Mean ms |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for run_name, row in payload['summary'].items():
        perf = row['performance']
        lines.append(
            f'| `{run_name}` | '
            f"{format_float(perf.get('mean_query_atoms', 0.0))} | "
            f"{format_float(perf.get('mean_postings_touched', 0.0))} | "
            f"{format_float(perf.get('mean_candidate_docs', 0.0))} | "
            f"{format_float(perf.get('mean_ms', 0.0))} |"
        )
    lines.extend(['', '## Dataset Details', ''])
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
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for dataset in args.datasets:
        print(f'[{dataset}] milestone-2 follow-up start', flush=True)
        results[dataset] = run_dataset(dataset, args)
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': list(args.datasets),
            'run_name': args.run_name,
            'top_k': args.top_k,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'folds': args.folds,
        },
        'results': results,
        'summary': summarize(results),
    }
    write_json(args.output_dir / 'milestone2_followup_experiments.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote milestone-2 follow-up -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
