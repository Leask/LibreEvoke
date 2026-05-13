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
from research_sae_common import (
    EmbeddingRecord,
    load_embedding_records,
    tokenize,
    write_json,
)
from research_sae_milestone2_deep_fusion import (
    SAE_PREFIX,
    TOKEN_PREFIX,
    AtomPostings,
    AtomRows,
    QueryAtoms,
    Ranking,
    Rankings,
    base_query_atoms,
    build_base_atom_rows,
    build_postings,
    build_token_latent_graph,
    evaluate_run,
    mean,
    run_atom_rankings,
    sae_atom,
    split_fold,
)
from research_sae_milestone2_followup_experiments import (
    atom_df,
    exact_score_candidates,
    format_float,
    unsupervised_df_reliability,
)
from research_sae_phase5_gap_exploration import (
    DatasetBundle,
    load_bundle,
    metrics_row,
    truncate_latent,
)
from research_sae_pre_sql_unified_exploration import (
    estimate_taus,
    postings_to_impacts,
)


DEFAULT_OUTPUT_DIR = (
    Path('results') / 'sae' / 'milestone25' / 'consolidated'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run consolidated milestone-2.5 evidence-atom experiments.',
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
    parser.add_argument('--head-sizes', default='8,16,32')
    parser.add_argument('--selector-budgets', default='48,64,96')
    parser.add_argument('--selector-preserve-sae', type=int, default=32)
    parser.add_argument('--folds', type=int, default=2)
    parser.add_argument('--pseudo-train-limit', type=int, default=2000)
    parser.add_argument('--training-epochs', type=int, default=12)
    parser.add_argument('--training-learning-rate', type=float, default=0.035)
    parser.add_argument('--training-negatives', type=int, default=16)
    parser.add_argument('--training-l2', type=float, default=5.0e-4)
    parser.add_argument('--training-fanout-penalty', type=float, default=0.0)
    parser.add_argument('--selector-df-alpha', type=float, default=0.45)
    parser.add_argument('--graph-top-edges', type=int, default=8)
    parser.add_argument('--doc-token-budget', type=int, default=24)
    parser.add_argument('--doc-latent-budget', type=int, default=32)
    parser.add_argument('--seed', type=int, default=37)
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one integer')
    return rows


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[min(len(ordered) - 1, max(0, index))]


def doc_id_to_index(bundle: DatasetBundle) -> dict[str, int]:
    return {
        doc_id: index
        for index, doc_id in enumerate(bundle.doc_ids)
    }


def calibrate_rows(
    rows: AtomRows,
    reliability: dict[str, float],
) -> AtomRows:
    return [
        {
            atom: impact * reliability.get(atom, 1.0)
            for atom, impact in row.items()
        }
        for row in rows
    ]


def query_atom_sources(query_atoms: QueryAtoms) -> dict[str, int]:
    counts = {'token': 0, 'sae': 0}
    for atom in query_atoms:
        if atom.startswith(TOKEN_PREFIX):
            counts['token'] += 1
        elif atom.startswith(SAE_PREFIX):
            counts['sae'] += 1
    return counts


def run_candidate_head(
    *,
    bundle: DatasetBundle,
    candidate_rows: AtomRows,
    scoring_rows: AtomRows,
    query_builder: Any,
    head_size: int,
    top_k: int,
) -> dict[str, Any]:
    candidate_postings, _stats = build_postings(candidate_rows)
    heads = {
        atom: sorted(
            posting_rows,
            key=lambda item: (-item[1], bundle.doc_ids[item[0]]),
        )[:head_size]
        for atom, posting_rows in candidate_postings.items()
    }
    timings: list[float] = []
    candidate_counts: list[float] = []
    touched_counts: list[float] = []
    query_atom_counts: list[float] = []
    query_sae_counts: list[float] = []
    rankings: Rankings = {}
    for query in bundle.queries:
        query_atoms = query_builder(query)
        counts = query_atom_sources(query_atoms)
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
            rows=scoring_rows,
            doc_ids=bundle.doc_ids,
            top_k=top_k,
        )
        timings.append((time.perf_counter() - started) * 1000.0)
        candidate_counts.append(float(len(candidates)))
        touched_counts.append(float(touched))
        query_atom_counts.append(float(len(query_atoms)))
        query_sae_counts.append(float(counts['sae']))

    result = evaluate_run(
        bundle=bundle,
        rankings=rankings,
        performance={
            'mean_ms': mean(timings),
            'mean_query_atoms': mean(query_atom_counts),
            'mean_query_sae_atoms': mean(query_sae_counts),
            'mean_postings_touched': mean(touched_counts),
            'mean_candidate_docs': mean(candidate_counts),
            'head_size': float(head_size),
        },
        top_k=top_k,
    )
    return {
        'metrics': result.metrics,
        'performance': result.performance,
    }


def df_costs(rows: AtomRows) -> dict[str, float]:
    df = atom_df(rows)
    doc_count = max(1, len(rows))
    max_cost = math.log1p(doc_count)
    return {
        atom: 0.25 + math.log1p(count) / max(1.0, max_cost)
        for atom, count in df.items()
    }


def pseudo_query_atoms(
    *,
    pseudo_query: EmbeddingRecord,
    positive_doc_index: int,
    bundle: DatasetBundle,
) -> QueryAtoms:
    atoms: QueryAtoms = {
        f'{TOKEN_PREFIX}{token}': 1.0
        for token in set(tokenize(pseudo_query.text))
    }
    latent = truncate_latent(bundle.doc_latents[positive_doc_index], 64)
    for dim, weight in zip(latent.dimensions, latent.weights):
        if weight > 0.0:
            atoms[sae_atom(dim)] = float(weight)
    return atoms


def load_pseudo_examples(
    *,
    bundle: DatasetBundle,
    dataset_dir: Path,
    limit: int,
    seed: int,
) -> list[tuple[QueryAtoms, int]]:
    path = dataset_dir / 'pseudo_queries.jsonl'
    if limit <= 0 or not path.exists():
        return []
    doc_lookup = doc_id_to_index(bundle)
    records = load_embedding_records(path)
    rng = random.Random(seed)
    rng.shuffle(records)
    examples: list[tuple[QueryAtoms, int]] = []
    for record in records:
        if len(examples) >= limit:
            break
        positive_doc = None
        for doc_id in record.relevant_ids or []:
            if doc_id in doc_lookup:
                positive_doc = doc_lookup[doc_id]
                break
        if positive_doc is None:
            continue
        examples.append((
            pseudo_query_atoms(
                pseudo_query=record,
                positive_doc_index=positive_doc,
                bundle=bundle,
            ),
            positive_doc,
        ))
    return examples


def build_training_examples(
    *,
    bundle: DatasetBundle,
    dataset_dir: Path,
    route1_rankings: Rankings,
    fold: int,
    folds: int,
    pseudo_limit: int,
    seed: int,
) -> list[tuple[QueryAtoms, int, list[int]]]:
    rng = random.Random(seed + fold * 997)
    doc_lookup = doc_id_to_index(bundle)
    all_doc_indices = list(range(len(bundle.documents)))
    examples: list[tuple[QueryAtoms, int, list[int]]] = []

    for query in bundle.queries:
        if split_fold(query.record_id, folds=folds) == fold:
            continue
        qrels = bundle.quality_qrels.get(query.record_id, {})
        relevant = {
            doc_lookup[doc_id]
            for doc_id, score in qrels.items()
            if score > 0.0 and doc_id in doc_lookup
        }
        if not relevant:
            continue
        hard_negatives = [
            doc_lookup[doc_id]
            for doc_id, _score in route1_rankings.get(query.record_id, [])
            if doc_id in doc_lookup and doc_lookup[doc_id] not in relevant
        ]
        if len(hard_negatives) < 4:
            hard_negatives.extend(
                rng.sample(all_doc_indices, k=min(16, len(all_doc_indices)))
            )
        query_atoms = base_query_atoms(bundle, query)
        for positive in relevant:
            examples.append((query_atoms, positive, hard_negatives[:64]))

    for query_atoms, positive in load_pseudo_examples(
        bundle=bundle,
        dataset_dir=dataset_dir,
        limit=pseudo_limit,
        seed=seed + fold,
    ):
        negatives = rng.sample(
            all_doc_indices,
            k=min(64, len(all_doc_indices)),
        )
        negatives = [index for index in negatives if index != positive]
        examples.append((query_atoms, positive, negatives))
    return examples


def train_sae_atom_selector(
    *,
    bundle: DatasetBundle,
    rows: AtomRows,
    dataset_dir: Path,
    route1_rankings: Rankings,
    fold: int,
    folds: int,
    pseudo_limit: int,
    epochs: int,
    learning_rate: float,
    negatives: int,
    l2: float,
    fanout_penalty: float,
    seed: int,
) -> dict[int, float]:
    rng = random.Random(seed + fold * 1009)
    sae_dims = sorted({
        int(atom[len(SAE_PREFIX):])
        for row in rows
        for atom in row
        if atom.startswith(SAE_PREFIX)
    })
    weights = {dim: 1.0 for dim in sae_dims}
    df_cost = df_costs(rows)
    examples = build_training_examples(
        bundle=bundle,
        dataset_dir=dataset_dir,
        route1_rankings=route1_rankings,
        fold=fold,
        folds=folds,
        pseudo_limit=pseudo_limit,
        seed=seed,
    )
    if not examples:
        return weights

    for _epoch in range(max(1, epochs)):
        rng.shuffle(examples)
        for query_atoms, positive, negative_docs in examples:
            if not negative_docs:
                continue
            sampled_negatives = rng.sample(
                negative_docs,
                k=min(max(1, negatives), len(negative_docs)),
            )
            positive_row = rows[positive]
            for negative in sampled_negatives:
                negative_row = rows[negative]
                delta: dict[int, float] = {}
                for atom, query_weight in query_atoms.items():
                    if not atom.startswith(SAE_PREFIX):
                        continue
                    dim = int(atom[len(SAE_PREFIX):])
                    diff = (
                        positive_row.get(atom, 0.0)
                        - negative_row.get(atom, 0.0)
                    )
                    if diff:
                        delta[dim] = delta.get(dim, 0.0) + query_weight * diff
                if not delta:
                    continue
                margin = sum(
                    weights.get(dim, 1.0) * value
                    for dim, value in delta.items()
                )
                gradient_scale = -1.0 / (1.0 + math.exp(min(30.0, margin)))
                for dim, value in delta.items():
                    atom = sae_atom(dim)
                    regularizer = l2 * (weights.get(dim, 1.0) - 1.0)
                    regularizer += fanout_penalty * df_cost.get(atom, 1.0)
                    weights[dim] -= learning_rate * (
                        gradient_scale * value + regularizer
                    )
                    weights[dim] = max(0.05, min(4.0, weights[dim]))
    return weights


def connected_sae_atoms(
    *,
    query_atoms: QueryAtoms,
    graph: dict[str, Any],
) -> set[str]:
    token_edges: dict[str, list[tuple[int, float]]] = graph['token_to_latent']
    connected: set[str] = set()
    for atom in query_atoms:
        if not atom.startswith(TOKEN_PREFIX):
            continue
        token = atom[len(TOKEN_PREFIX):]
        for dim, _score in token_edges.get(token, []):
            connected.add(sae_atom(dim))
    return connected


def trained_selector_query_atoms(
    *,
    bundle: DatasetBundle,
    query: EmbeddingRecord,
    weights: dict[int, float],
    graph: dict[str, Any],
    cost: dict[str, float],
    budget: int,
    df_alpha: float,
    preserve_sae: int = 0,
) -> QueryAtoms:
    atoms = base_query_atoms(bundle, query)
    connected = connected_sae_atoms(query_atoms=atoms, graph=graph)
    lexical = {
        atom: value
        for atom, value in atoms.items()
        if atom.startswith(TOKEN_PREFIX)
    }
    base_candidates: list[tuple[str, float]] = []
    candidates: list[tuple[str, float, float]] = []
    for atom, value in atoms.items():
        if not atom.startswith(SAE_PREFIX):
            continue
        dim = int(atom[len(SAE_PREFIX):])
        graph_bonus = 1.25 if atom in connected else 1.0
        learned = weights.get(dim, 1.0)
        fanout_cost = max(0.1, cost.get(atom, 1.0)) ** df_alpha
        base_candidates.append((atom, abs(value) / fanout_cost))
        score = abs(value) * learned * graph_bonus / fanout_cost
        candidates.append((atom, value * learned, score))
    candidates.sort(key=lambda item: (-item[2], item[0]))
    base_candidates.sort(key=lambda item: (-item[1], item[0]))
    selected = dict(lexical)
    remaining = max(0, budget - len(lexical))
    for atom, _score in base_candidates[:min(preserve_sae, remaining)]:
        selected[atom] = atoms[atom]
    remaining = max(0, budget - len(selected))
    for atom, value, _score in candidates[:remaining]:
        if atom in selected:
            continue
        selected[atom] = value
        if len(selected) >= budget:
            break
    return selected


def train_selector_weights_by_fold(
    *,
    bundle: DatasetBundle,
    rows: AtomRows,
    dataset_dir: Path,
    route1_rankings: Rankings,
    args: argparse.Namespace,
) -> dict[int, dict[int, float]]:
    return {
        fold: train_sae_atom_selector(
            bundle=bundle,
            rows=rows,
            dataset_dir=dataset_dir,
            route1_rankings=route1_rankings,
            fold=fold,
            folds=args.folds,
            pseudo_limit=args.pseudo_train_limit,
            epochs=args.training_epochs,
            learning_rate=args.training_learning_rate,
            negatives=args.training_negatives,
            l2=args.training_l2,
            fanout_penalty=args.training_fanout_penalty,
            seed=args.seed,
        )
        for fold in range(max(1, args.folds))
    }


def run_trained_selector_with_weights(
    *,
    bundle: DatasetBundle,
    postings: AtomPostings,
    weights_by_fold: dict[int, dict[int, float]],
    graph: dict[str, Any],
    cost: dict[str, float],
    budget: int,
    preserve_sae: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    def builder(query: EmbeddingRecord) -> QueryAtoms:
        fold = split_fold(query.record_id, folds=args.folds)
        return trained_selector_query_atoms(
            bundle=bundle,
            query=query,
            weights=weights_by_fold[fold],
            graph=graph,
            cost=cost,
            budget=budget,
            df_alpha=args.selector_df_alpha,
            preserve_sae=preserve_sae,
        )

    rankings, perf = run_atom_rankings(
        bundle=bundle,
        postings=postings,
        query_builder=builder,
        top_k=args.top_k,
    )
    result = evaluate_run(
        bundle=bundle,
        rankings=rankings,
        performance=perf,
        top_k=args.top_k,
    )
    return {
        'metrics': result.metrics,
        'performance': result.performance,
    }


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.data_root / dataset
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
        bm25_scale=args.bm25_weight / max(1.0e-9, taus['bm25']),
        sae_scale=args.sae_weight / max(1.0e-9, taus['sae']),
    )
    postings, index_stats = build_postings(rows)
    route1_rankings, route1_perf = run_atom_rankings(
        bundle=bundle,
        postings=postings,
        query_builder=lambda query: base_query_atoms(bundle, query),
        top_k=args.top_k,
    )
    route1 = evaluate_run(
        bundle=bundle,
        rankings=route1_rankings,
        performance=route1_perf,
        top_k=args.top_k,
    )

    df_reliability = unsupervised_df_reliability(rows=rows, alpha=0.5)
    df_rows = calibrate_rows(rows, df_reliability)
    graph = build_token_latent_graph(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        doc_token_budget=args.doc_token_budget,
        doc_latent_budget=args.doc_latent_budget,
        top_edges=args.graph_top_edges,
    )

    runs: dict[str, Any] = {
        'route1_scaled_atom': {
            'metrics': route1.metrics,
            'performance': route1.performance,
        },
    }
    for head_size in parse_int_csv(args.head_sizes):
        runs[f'head{head_size}_route1'] = run_candidate_head(
            bundle=bundle,
            candidate_rows=rows,
            scoring_rows=rows,
            query_builder=lambda query: base_query_atoms(bundle, query),
            head_size=head_size,
            top_k=args.top_k,
        )
        runs[f'head{head_size}_df_candidate'] = run_candidate_head(
            bundle=bundle,
            candidate_rows=df_rows,
            scoring_rows=rows,
            query_builder=lambda query: base_query_atoms(bundle, query),
            head_size=head_size,
            top_k=args.top_k,
        )
        runs[f'head{head_size}_df_scored'] = run_candidate_head(
            bundle=bundle,
            candidate_rows=df_rows,
            scoring_rows=df_rows,
            query_builder=lambda query: base_query_atoms(bundle, query),
            head_size=head_size,
            top_k=args.top_k,
        )

    selector_cost = df_costs(rows)
    weights_by_fold = train_selector_weights_by_fold(
        bundle=bundle,
        rows=rows,
        dataset_dir=dataset_dir,
        route1_rankings=route1_rankings,
        args=args,
    )

    for budget in parse_int_csv(args.selector_budgets):
        runs[f'trained_selector_{budget}_full'] = (
            run_trained_selector_with_weights(
                bundle=bundle,
                postings=postings,
                weights_by_fold=weights_by_fold,
                graph=graph,
                cost=selector_cost,
                budget=budget,
                preserve_sae=0,
                args=args,
            )
        )
        runs[f'safe_selector_{budget}_full'] = (
            run_trained_selector_with_weights(
                bundle=bundle,
                postings=postings,
                weights_by_fold=weights_by_fold,
                graph=graph,
                cost=selector_cost,
                budget=budget,
                preserve_sae=args.selector_preserve_sae,
                args=args,
            )
        )

        def builder(
            query: EmbeddingRecord,
            budget: int = budget,
        ) -> QueryAtoms:
            fold = split_fold(query.record_id, folds=args.folds)
            return trained_selector_query_atoms(
                bundle=bundle,
                query=query,
                weights=weights_by_fold[fold],
                graph=graph,
                cost=selector_cost,
                budget=budget,
                df_alpha=args.selector_df_alpha,
                preserve_sae=0,
            )

        def safe_builder(
            query: EmbeddingRecord,
            budget: int = budget,
        ) -> QueryAtoms:
            fold = split_fold(query.record_id, folds=args.folds)
            return trained_selector_query_atoms(
                bundle=bundle,
                query=query,
                weights=weights_by_fold[fold],
                graph=graph,
                cost=selector_cost,
                budget=budget,
                df_alpha=args.selector_df_alpha,
                preserve_sae=args.selector_preserve_sae,
            )

        for head_size in parse_int_csv(args.head_sizes):
            if head_size != 16:
                continue
            runs[f'trained_selector_{budget}_head{head_size}'] = (
                run_candidate_head(
                    bundle=bundle,
                    candidate_rows=rows,
                    scoring_rows=rows,
                    query_builder=builder,
                    head_size=head_size,
                    top_k=args.top_k,
                )
            )
            runs[f'safe_selector_{budget}_head{head_size}'] = (
                run_candidate_head(
                    bundle=bundle,
                    candidate_rows=rows,
                    scoring_rows=rows,
                    query_builder=safe_builder,
                    head_size=head_size,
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
        '# SAE Milestone 2.5 Consolidated Results',
        '',
        '## Configuration',
        '',
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `top_k`: `{payload['config']['top_k']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        f"- `pseudo_train_limit`: `{payload['config']['pseudo_train_limit']}`",
        f"- `training_epochs`: `{payload['config']['training_epochs']}`",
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
        '| Run | Query atoms | SAE atoms | Postings touched | Candidate docs |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for run_name, row in payload['summary'].items():
        perf = row['performance']
        lines.append(
            f'| `{run_name}` | '
            f"{format_float(perf.get('mean_query_atoms', 0.0))} | "
            f"{format_float(perf.get('mean_query_sae_atoms', 0.0))} | "
            f"{format_float(perf.get('mean_postings_touched', 0.0))} | "
            f"{format_float(perf.get('mean_candidate_docs', 0.0))} |"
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
        print(f'[{dataset}] milestone-2.5 consolidated start', flush=True)
        results[dataset] = run_dataset(dataset, args)
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': list(args.datasets),
            'run_name': args.run_name,
            'top_k': args.top_k,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'pseudo_train_limit': args.pseudo_train_limit,
            'training_epochs': args.training_epochs,
            'training_negatives': args.training_negatives,
            'selector_preserve_sae': args.selector_preserve_sae,
        },
        'results': results,
        'summary': summarize(results),
    }
    write_json(args.output_dir / 'milestone25_consolidated.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote milestone-2.5 consolidated -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
