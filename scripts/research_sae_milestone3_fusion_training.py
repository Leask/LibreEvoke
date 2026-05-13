#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import random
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
    load_embedding_records,
    tokenize,
    write_json,
)
from research_sae_milestone2_deep_fusion import (
    MIXED_PREFIX,
    SAE_PREFIX,
    TOKEN_PREFIX,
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
    mixed_atom,
    sae_atom,
    split_fold,
    top_doc_latents,
    top_doc_tokens,
)
from research_sae_milestone2_followup_experiments import (
    exact_score_candidates,
    format_float,
)
from research_sae_phase5_gap_exploration import load_bundle, metrics_row
from research_sae_pre_sql_unified_exploration import (
    estimate_taus,
    postings_to_impacts,
)


DEFAULT_OUTPUT_DIR = Path('results') / 'sae' / 'milestone3' / 'fusion-training'


@dataclass(frozen=True)
class MixedCandidate:
    atom: str
    token: str
    dim: int
    token_parent: str
    sae_parent: str
    impact: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate milestone-3 evidence-atom fusion and mixed-atom '
            'training experiments.'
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
    parser.add_argument('--head-sizes', default='8,16,32')
    parser.add_argument('--graph-top-edges', type=int, default=8)
    parser.add_argument('--doc-token-budget', type=int, default=24)
    parser.add_argument('--doc-latent-budget', type=int, default=32)
    parser.add_argument('--mixed-doc-atoms', type=int, default=24)
    parser.add_argument('--mixed-query-atoms', type=int, default=24)
    parser.add_argument('--mixed-weight', type=float, default=1.0)
    parser.add_argument('--max-mixed-atoms', type=int, default=8192)
    parser.add_argument('--mixed-parent-df-ratio', type=float, default=0.80)
    parser.add_argument('--mixed-cost-alpha', type=float, default=0.75)
    parser.add_argument('--mixed-min-df', type=int, default=4)
    parser.add_argument('--mixed-target-df', type=int, default=16)
    parser.add_argument('--mixed-min-positive', type=int, default=2)
    parser.add_argument('--pseudo-train-limit', type=int, default=4000)
    parser.add_argument('--negative-samples', type=int, default=32)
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


def doc_id_to_index(bundle: Any) -> dict[str, int]:
    return {
        doc_id: index
        for index, doc_id in enumerate(bundle.doc_ids)
    }


def source_counts(rows: AtomRows) -> dict[str, float]:
    counts: dict[str, float] = defaultdict(float)
    for row in rows:
        for atom in row:
            counts[atom_source(atom)] += 1.0
    return dict(counts)


def atom_df(rows: AtomRows) -> dict[str, int]:
    values: dict[str, int] = defaultdict(int)
    for row in rows:
        for atom in row:
            values[atom] += 1
    return dict(values)


def payload_stats(
    *,
    rows: AtomRows,
    head_size: int,
) -> dict[str, Any]:
    postings, stats = build_postings(rows)
    head_pairs = sum(min(len(posting_rows), head_size) for posting_rows in postings.values())
    full_pairs = sum(len(row) for row in rows)
    counts = source_counts(rows)
    # This is a layout proxy, not a final on-disk contract. It keeps the
    # integration question concrete: a read-only payload needs atom directory,
    # impact-head candidate pairs, and doc-side exact-rerank sparse pairs.
    return {
        'atoms': stats['dimensions'],
        'full_pairs': full_pairs,
        'head_pairs': head_pairs,
        'head_size': head_size,
        'source_pairs': counts,
        'directory_bytes_est': stats['dimensions'] * 24,
        'head_bytes_est': head_pairs * 8,
        'doc_vector_bytes_est': full_pairs * 8,
        'total_bytes_est': stats['dimensions'] * 24
        + head_pairs * 8
        + full_pairs * 8,
    }


def generate_mixed_candidates(
    *,
    base_rows: AtomRows,
    bundle: Any,
    bm25_impacts: list[dict[Any, float]],
    graph: dict[str, Any],
    doc_token_budget: int,
    doc_latent_budget: int,
) -> tuple[list[list[MixedCandidate]], dict[str, set[int]], dict[str, int]]:
    token_edges: dict[str, list[tuple[int, float]]] = graph['token_to_latent']
    edge_lookup = {
        (token, int(dim)): float(edge_score)
        for token, rows in token_edges.items()
        for dim, edge_score in rows
    }
    raw_rows: list[list[MixedCandidate]] = []
    mixed_docs: dict[str, set[int]] = defaultdict(set)
    parent_df = atom_df(base_rows)

    for doc_index in range(len(bundle.documents)):
        candidates: list[MixedCandidate] = []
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
                dim = int(dim)
                edge_score = edge_lookup.get((token, dim))
                if edge_score is None:
                    continue
                impact = (
                    math.sqrt(max(0.0, token_impact * latent_weight))
                    * edge_score
                )
                if impact <= 0.0:
                    continue
                atom = mixed_atom(token, dim)
                token_parent = f'{TOKEN_PREFIX}{token}'
                sae_parent = sae_atom(dim)
                candidates.append(
                    MixedCandidate(
                        atom=atom,
                        token=token,
                        dim=dim,
                        token_parent=token_parent,
                        sae_parent=sae_parent,
                        impact=float(impact),
                    )
                )
                mixed_docs[atom].add(doc_index)
        raw_rows.append(candidates)
    return raw_rows, dict(mixed_docs), parent_df


def mixed_atom_tokens(raw_rows: Sequence[Sequence[MixedCandidate]]) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for row in raw_rows:
        for candidate in row:
            tokens[candidate.atom] = candidate.token
    return tokens


def train_mixed_reliability(
    *,
    bundle: Any,
    dataset_dir: Path,
    raw_rows: Sequence[Sequence[MixedCandidate]],
    mixed_docs: dict[str, set[int]],
    parent_df: dict[str, int],
    pseudo_limit: int,
    negative_samples: int,
    max_mixed_atoms: int,
    parent_df_ratio: float,
    cost_alpha: float,
    min_df: int,
    target_df: int,
    min_positive: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    path = dataset_dir / 'pseudo_queries.jsonl'
    if pseudo_limit <= 0 or not path.exists():
        return {}, {'pseudo_examples': 0, 'selected_mixed_atoms': 0}

    doc_lookup = doc_id_to_index(bundle)
    records = load_embedding_records(path)
    rng = random.Random(seed)
    rng.shuffle(records)
    all_doc_indices = list(range(len(bundle.documents)))
    doc_atom_sets = [
        {candidate.atom for candidate in row}
        for row in raw_rows
    ]
    token_by_atom = mixed_atom_tokens(raw_rows)
    positive: dict[str, float] = defaultdict(float)
    negative: dict[str, float] = defaultdict(float)
    examples = 0

    for record in records:
        if examples >= pseudo_limit:
            break
        positive_doc = None
        for doc_id in record.relevant_ids or []:
            if doc_id in doc_lookup:
                positive_doc = doc_lookup[doc_id]
                break
        if positive_doc is None:
            continue
        query_tokens = set(tokenize(record.text))
        if not query_tokens:
            continue
        pos_atoms = [
            atom
            for atom in doc_atom_sets[positive_doc]
            if token_by_atom.get(atom) in query_tokens
        ]
        if not pos_atoms:
            continue
        for atom in pos_atoms:
            positive[atom] += 1.0
        sampled = rng.sample(
            all_doc_indices,
            k=min(negative_samples, len(all_doc_indices)),
        )
        for doc_index in sampled:
            if doc_index == positive_doc:
                continue
            for atom in doc_atom_sets[doc_index]:
                if token_by_atom.get(atom) in query_tokens:
                    negative[atom] += 1.0
        examples += 1

    doc_count = max(1, len(bundle.documents))
    scored: list[tuple[str, float, float]] = []
    for atom, pos_count in positive.items():
        if pos_count < min_positive:
            continue
        docs = mixed_docs.get(atom)
        if not docs:
            continue
        df = len(docs)
        if df < min_df:
            continue
        token, dim_text = atom[len(MIXED_PREFIX):].rsplit('|', 1)
        token_parent = f'{TOKEN_PREFIX}{token}'
        sae_parent = sae_atom(int(dim_text))
        parent_min = min(
            parent_df.get(token_parent, 0),
            parent_df.get(sae_parent, 0),
        )
        if parent_min <= 0:
            continue
        if df >= parent_min * parent_df_ratio:
            continue
        neg_count = negative.get(atom, 0.0)
        precision = (pos_count + 1.0) / (pos_count + neg_count + 2.0)
        background = df / doc_count
        lift = precision / max(1.0e-6, background)
        if lift <= 1.0:
            continue
        fanout_cost = max(1.0 / doc_count, background) ** cost_alpha
        coverage = min(1.0, df / max(1.0, float(target_df)))
        score = math.log1p(pos_count) * math.log(lift) * coverage
        score /= fanout_cost
        reliability = max(0.25, min(4.0, math.sqrt(lift)))
        scored.append((atom, reliability, score))

    scored.sort(key=lambda item: (-item[2], item[0]))
    selected = {
        atom: reliability
        for atom, reliability, _score in scored[:max_mixed_atoms]
    }
    selected_dfs = [
        float(len(mixed_docs[atom]))
        for atom in selected
    ]
    return selected, {
        'pseudo_examples': examples,
        'positive_atoms': len(positive),
        'selected_mixed_atoms': len(selected),
        'selected_mixed_df_mean': mean(selected_dfs),
        'selected_mixed_df_p95': percentile(selected_dfs, 95.0),
    }


def build_trained_mixed_rows(
    *,
    base_rows: AtomRows,
    raw_rows: Sequence[Sequence[MixedCandidate]],
    reliability: dict[str, float],
    top_doc_atoms: int,
    mixed_weight: float,
) -> tuple[AtomRows, dict[str, Any]]:
    rows: AtomRows = [dict(row) for row in base_rows]
    active_counts: list[float] = []
    for doc_index, candidates in enumerate(raw_rows):
        selected = [
            (
                candidate.atom,
                candidate.impact
                * reliability.get(candidate.atom, 0.0)
                * mixed_weight,
            )
            for candidate in candidates
            if candidate.atom in reliability
        ]
        selected.sort(key=lambda item: (-item[1], item[0]))
        for atom, impact in selected[:top_doc_atoms]:
            if impact > 0.0:
                rows[doc_index][atom] = impact
        active_counts.append(float(min(len(selected), top_doc_atoms)))
    postings, stats = build_postings(rows)
    _ = postings
    stats.update({
        'mixed_doc_atoms_mean': mean(active_counts),
        'mixed_doc_atoms_p95': percentile(active_counts, 95.0),
    })
    return rows, stats


def trained_mixed_query_atoms(
    *,
    bundle: Any,
    query: EmbeddingRecord,
    graph: dict[str, Any],
    reliability: dict[str, float],
    top_query_atoms: int,
    suppression: float,
    mixed_weight: float,
    require_query_latent: bool = True,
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
    mixed_rows: list[tuple[str, float, int]] = []
    for token, token_weight in token_terms.items():
        for dim, edge_score in token_edges.get(token, []):
            dim = int(dim)
            latent_weight = latent_terms.get(dim)
            if require_query_latent and latent_weight is None:
                continue
            atom = mixed_atom(token, dim)
            learned = reliability.get(atom)
            if learned is None:
                continue
            if latent_weight is None:
                weight = token_weight * edge_score * learned * mixed_weight
            else:
                weight = (
                    math.sqrt(max(0.0, token_weight * latent_weight))
                    * edge_score
                    * learned
                    * mixed_weight
                )
            if weight > 0.0:
                mixed_rows.append((atom, weight, dim))
    mixed_rows.sort(key=lambda item: (-item[1], item[0]))
    suppressed: set[str] = set()
    for atom, weight, dim in mixed_rows[:top_query_atoms]:
        atoms[atom] = weight
        suppressed.add(sae_atom(dim))
    if suppression < 1.0:
        for atom in suppressed:
            if atom in atoms:
                atoms[atom] *= suppression
    return atoms


def run_head_rerank(
    *,
    bundle: Any,
    candidate_rows: AtomRows,
    scoring_rows: AtomRows,
    candidate_query_builder: Any,
    scoring_query_builder: Any,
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
    rankings: Rankings = {}

    for query in bundle.queries:
        candidate_atoms = candidate_query_builder(query)
        scoring_atoms = scoring_query_builder(query)
        started = time.perf_counter()
        candidates: set[int] = set()
        touched = 0
        for atom in candidate_atoms:
            head_rows = heads.get(atom, [])
            touched += len(head_rows)
            for doc_index, _impact in head_rows:
                candidates.add(doc_index)
        rankings[query.record_id] = exact_score_candidates(
            candidates=candidates,
            query_atoms=scoring_atoms,
            rows=scoring_rows,
            doc_ids=bundle.doc_ids,
            top_k=top_k,
        )
        timings.append((time.perf_counter() - started) * 1000.0)
        candidate_counts.append(float(len(candidates)))
        touched_counts.append(float(touched))
        query_atom_counts.append(float(len(candidate_atoms)))

    result = evaluate_run(
        bundle=bundle,
        rankings=rankings,
        performance={
            'mean_ms': mean(timings),
            'median_ms': statistics.median(timings) if timings else 0.0,
            'mean_query_atoms': mean(query_atom_counts),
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
    base_rows = build_base_atom_rows(
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        bm25_scale=args.bm25_weight / max(1.0e-9, taus['bm25']),
        sae_scale=args.sae_weight / max(1.0e-9, taus['sae']),
    )
    graph = build_token_latent_graph(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        doc_token_budget=args.doc_token_budget,
        doc_latent_budget=args.doc_latent_budget,
        top_edges=args.graph_top_edges,
    )
    raw_mixed, mixed_docs, parent_df = generate_mixed_candidates(
        base_rows=base_rows,
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        graph=graph,
        doc_token_budget=args.doc_token_budget,
        doc_latent_budget=args.doc_latent_budget,
    )
    reliability, train_stats = train_mixed_reliability(
        bundle=bundle,
        dataset_dir=dataset_dir,
        raw_rows=raw_mixed,
        mixed_docs=mixed_docs,
        parent_df=parent_df,
        pseudo_limit=args.pseudo_train_limit,
        negative_samples=args.negative_samples,
        max_mixed_atoms=args.max_mixed_atoms,
        parent_df_ratio=args.mixed_parent_df_ratio,
        cost_alpha=args.mixed_cost_alpha,
        min_df=args.mixed_min_df,
        target_df=args.mixed_target_df,
        min_positive=args.mixed_min_positive,
        seed=args.seed,
    )
    mixed_rows, mixed_stats = build_trained_mixed_rows(
        base_rows=base_rows,
        raw_rows=raw_mixed,
        reliability=reliability,
        top_doc_atoms=args.mixed_doc_atoms,
        mixed_weight=args.mixed_weight,
    )

    runs: dict[str, Any] = {}
    payloads: dict[str, Any] = {}
    for head_size in parse_int_csv(args.head_sizes):
        payloads[f'base_head{head_size}'] = payload_stats(
            rows=base_rows,
            head_size=head_size,
        )
        payloads[f'mixed_head{head_size}'] = payload_stats(
            rows=mixed_rows,
            head_size=head_size,
        )
        runs[f'base_head{head_size}'] = run_head_rerank(
            bundle=bundle,
            candidate_rows=base_rows,
            scoring_rows=base_rows,
            candidate_query_builder=lambda query: base_query_atoms(
                bundle,
                query,
            ),
            scoring_query_builder=lambda query: base_query_atoms(
                bundle,
                query,
            ),
            head_size=head_size,
            top_k=args.top_k,
        )

    def mixed_builder(query: EmbeddingRecord) -> QueryAtoms:
        return trained_mixed_query_atoms(
            bundle=bundle,
            query=query,
            graph=graph,
            reliability=reliability,
            top_query_atoms=args.mixed_query_atoms,
            suppression=1.0,
            mixed_weight=args.mixed_weight,
        )

    def mixed_expand_builder(query: EmbeddingRecord) -> QueryAtoms:
        return trained_mixed_query_atoms(
            bundle=bundle,
            query=query,
            graph=graph,
            reliability=reliability,
            top_query_atoms=args.mixed_query_atoms,
            suppression=1.0,
            mixed_weight=args.mixed_weight,
            require_query_latent=False,
        )

    def mixed_suppress_builder(query: EmbeddingRecord) -> QueryAtoms:
        return trained_mixed_query_atoms(
            bundle=bundle,
            query=query,
            graph=graph,
            reliability=reliability,
            top_query_atoms=args.mixed_query_atoms,
            suppression=0.5,
            mixed_weight=args.mixed_weight,
        )

    for head_size in parse_int_csv(args.head_sizes):
        runs[f'mixed_score_head{head_size}'] = run_head_rerank(
            bundle=bundle,
            candidate_rows=mixed_rows,
            scoring_rows=mixed_rows,
            candidate_query_builder=mixed_builder,
            scoring_query_builder=mixed_builder,
            head_size=head_size,
            top_k=args.top_k,
        )
        runs[f'mixed_candidate_base_score_head{head_size}'] = (
            run_head_rerank(
                bundle=bundle,
                candidate_rows=mixed_rows,
                scoring_rows=base_rows,
                candidate_query_builder=mixed_builder,
                scoring_query_builder=lambda query: base_query_atoms(
                    bundle,
                    query,
                ),
                head_size=head_size,
                top_k=args.top_k,
            )
        )
        runs[f'mixed_expand_candidate_base_score_head{head_size}'] = (
            run_head_rerank(
                bundle=bundle,
                candidate_rows=mixed_rows,
                scoring_rows=base_rows,
                candidate_query_builder=mixed_expand_builder,
                scoring_query_builder=lambda query: base_query_atoms(
                    bundle,
                    query,
                ),
                head_size=head_size,
                top_k=args.top_k,
            )
        )
        runs[f'mixed_expand_score_head{head_size}'] = run_head_rerank(
            bundle=bundle,
            candidate_rows=mixed_rows,
            scoring_rows=mixed_rows,
            candidate_query_builder=mixed_expand_builder,
            scoring_query_builder=mixed_expand_builder,
            head_size=head_size,
            top_k=args.top_k,
        )
        runs[f'mixed_suppress_score_head{head_size}'] = run_head_rerank(
            bundle=bundle,
            candidate_rows=mixed_rows,
            scoring_rows=mixed_rows,
            candidate_query_builder=mixed_suppress_builder,
            scoring_query_builder=mixed_suppress_builder,
            head_size=head_size,
            top_k=args.top_k,
        )

    return {
        'dataset': dataset,
        'config': {
            'documents': len(bundle.documents),
            'queries': len(bundle.queries),
            'taus': taus,
        },
        'training': train_stats,
        'index_stats': {
            'graph': graph['stats'],
            'base': payload_stats(rows=base_rows, head_size=16),
            'mixed': mixed_stats,
        },
        'payloads': payloads,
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


def summarize_payloads(results: dict[str, Any]) -> dict[str, Any]:
    names = sorted({
        name
        for dataset_result in results.values()
        for name in dataset_result['payloads']
    })
    output: dict[str, Any] = {}
    for name in names:
        values: dict[str, list[float]] = defaultdict(list)
        for dataset_result in results.values():
            payload = dataset_result['payloads'].get(name)
            if payload is None:
                continue
            for key, value in payload.items():
                if isinstance(value, (int, float)):
                    values[key].append(float(value))
        output[name] = {
            key: mean(rows)
            for key, rows in sorted(values.items())
        }
    return output


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE Milestone 3 Fusion Training Results',
        '',
        '## Configuration',
        '',
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        f"- `pseudo_train_limit`: `{payload['config']['pseudo_train_limit']}`",
        f"- `negative_samples`: `{payload['config']['negative_samples']}`",
        f"- `max_mixed_atoms`: `{payload['config']['max_mixed_atoms']}`",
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

    lines.extend([
        '',
        '## Mean Payload Proxies',
        '',
        '| Payload | Atoms | Head pairs | Full pairs | Bytes estimate |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['payload_summary'].items():
        lines.append(
            f'| `{name}` | '
            f"{format_float(row.get('atoms', 0.0))} | "
            f"{format_float(row.get('head_pairs', 0.0))} | "
            f"{format_float(row.get('full_pairs', 0.0))} | "
            f"{format_float(row.get('total_bytes_est', 0.0))} |"
        )

    lines.extend(['', '## Training Summary', ''])
    lines.append(
        '| Dataset | Pseudo examples | Positive atoms | Selected mixed atoms | '
        'Selected DF mean | Selected DF p95 |'
    )
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: |')
    for dataset, result in payload['results'].items():
        stats = result['training']
        lines.append(
            f'| `{dataset}` | '
            f"{format_float(stats.get('pseudo_examples', 0.0))} | "
            f"{format_float(stats.get('positive_atoms', 0.0))} | "
            f"{format_float(stats.get('selected_mixed_atoms', 0.0))} | "
            f"{format_float(stats.get('selected_mixed_df_mean', 0.0))} | "
            f"{format_float(stats.get('selected_mixed_df_p95', 0.0))} |"
        )

    lines.extend(['', '## Dataset Details', ''])
    for dataset, result in payload['results'].items():
        lines.extend([
            f'### `{dataset}`',
            '',
            '| Run | Recall@100 | MRR@20 | Postings touched | Candidates |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        for run_name, run in result['runs'].items():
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
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for dataset in args.datasets:
        print(f'[{dataset}] milestone-3 fusion training start', flush=True)
        results[dataset] = run_dataset(dataset, args)
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': list(args.datasets),
            'run_name': args.run_name,
            'top_k': args.top_k,
            'pseudo_train_limit': args.pseudo_train_limit,
            'negative_samples': args.negative_samples,
            'max_mixed_atoms': args.max_mixed_atoms,
            'mixed_parent_df_ratio': args.mixed_parent_df_ratio,
            'mixed_cost_alpha': args.mixed_cost_alpha,
            'mixed_min_df': args.mixed_min_df,
            'mixed_target_df': args.mixed_target_df,
        },
        'results': results,
        'summary': summarize(results),
        'payload_summary': summarize_payloads(results),
    }
    write_json(args.output_dir / 'milestone3_fusion_training.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote milestone-3 fusion training -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
