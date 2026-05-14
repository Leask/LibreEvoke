#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from research_sae_bm25_sae_matrix_report import DEFAULT_DATA_ROOT, DEFAULT_DATASETS
from research_sae_common import write_json
from research_sae_milestone2_deep_fusion import (
    TOKEN_PREFIX,
    AtomPostings,
    AtomRows,
    QueryAtoms,
    Ranking,
    Rankings,
    base_query_atoms,
    build_mixed_atom_rows,
    build_postings,
    build_token_latent_graph,
    expanded_query_atoms,
    query_mixed_atoms,
)
from research_sae_milestone2_followup_experiments import format_float
from research_sae_milestone4_evidence_payload import build_rows_for_dataset
from research_sae_m9_m13_exploration import (
    build_heads,
    mean_run_rows,
    parse_int_csv,
    prune_doc_rows,
    row_lengths,
    scan_real_workload_artifacts,
)
from research_sae_phase5_gap_exploration import DatasetBundle, metrics_row
from research_sae_pre_sql_unified_exploration import postings_to_impacts


DEFAULT_OUTPUT_DIR = Path('results') / 'sae' / 'm14-m17' / 'exploration'
QueryBuilder = Callable[[Any], QueryAtoms]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M14-M17 SAE evidence-atom convergence exploration.',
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
    parser.add_argument('--doc-budgets', default='96,128,160')
    parser.add_argument('--dense-teacher-k', type=int, default=20)
    parser.add_argument('--selector-budget', type=int, default=64)
    parser.add_argument('--graph-expansion-weight', type=float, default=0.35)
    parser.add_argument('--mixed-top-doc-atoms', type=int, default=16)
    parser.add_argument('--mixed-top-query-atoms', type=int, default=16)
    parser.add_argument('--max-artifact-files', type=int, default=5000)
    return parser.parse_args()


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[min(len(ordered) - 1, max(0, index))]


def atom_df(rows: AtomRows) -> dict[str, int]:
    output: dict[str, int] = defaultdict(int)
    for row in rows:
        for atom, impact in row.items():
            if impact > 0.0:
                output[atom] += 1
    return dict(output)


def normalize_reliability(raw: dict[str, float]) -> dict[str, float]:
    values = [value for value in raw.values() if value > 0.0]
    median = statistics.median(values) if values else 1.0
    median = median or 1.0
    return {
        atom: max(0.25, min(4.0, value / median))
        for atom, value in raw.items()
    }


def qrel_reliability(bundle: DatasetBundle, rows: AtomRows) -> dict[str, float]:
    df = atom_df(rows)
    doc_lookup = {
        doc_id: index
        for index, doc_id in enumerate(bundle.doc_ids)
    }
    positive_weight: dict[str, float] = defaultdict(float)
    for qrels in bundle.quality_qrels.values():
        for doc_id, weight in qrels.items():
            if weight <= 0.0 or doc_id not in doc_lookup:
                continue
            for atom, impact in rows[doc_lookup[doc_id]].items():
                if impact > 0.0:
                    positive_weight[atom] += float(weight)
    raw = {
        atom: math.log1p(positive_weight.get(atom, 0.0))
        * math.log1p((len(rows) + 0.5) / (count + 0.5))
        / math.sqrt(count)
        for atom, count in df.items()
    }
    return normalize_reliability(raw)


def dense_teacher_reliability(
    bundle: DatasetBundle,
    rows: AtomRows,
    *,
    teacher_k: int,
) -> dict[str, float]:
    df = atom_df(rows)
    positive_weight: dict[str, float] = defaultdict(float)
    doc_matrix = bundle.doc_matrix
    for query in bundle.queries:
        query_vector = bundle.query_vectors[query.record_id]
        scores = doc_matrix @ query_vector
        top_indices = np.argsort(-scores)[:teacher_k]
        for rank, doc_index in enumerate(top_indices):
            rank_weight = 1.0 / math.log2(rank + 2.0)
            for atom, impact in rows[int(doc_index)].items():
                if impact > 0.0:
                    positive_weight[atom] += rank_weight
    raw = {
        atom: math.log1p(positive_weight.get(atom, 0.0))
        * math.log1p((len(rows) + 0.5) / (count + 0.5))
        / math.sqrt(count)
        for atom, count in df.items()
    }
    return normalize_reliability(raw)


def reliability_query_builder(
    *,
    bundle: DatasetBundle,
    reliability: dict[str, float],
    budget: int,
) -> QueryBuilder:
    def build(query: Any) -> QueryAtoms:
        atoms = base_query_atoms(bundle, query)
        lexical = {
            atom: value
            for atom, value in atoms.items()
            if atom.startswith(TOKEN_PREFIX)
        }
        semantic = [
            (atom, value, abs(value) * reliability.get(atom, 1.0))
            for atom, value in atoms.items()
            if not atom.startswith(TOKEN_PREFIX)
        ]
        semantic.sort(key=lambda item: (-item[2], item[0]))
        remaining = max(0, budget - len(lexical))
        selected = dict(lexical)
        for atom, value, _score in semantic[:remaining]:
            selected[atom] = value * reliability.get(atom, 1.0)
        return selected

    return build


def run_candidate_strategy(
    *,
    bundle: DatasetBundle,
    candidate_rows: AtomRows,
    score_rows: AtomRows,
    candidate_query_builder: QueryBuilder,
    score_query_builder: QueryBuilder,
    head_size: int,
    top_k: int,
) -> dict[str, Any]:
    postings, _stats = build_postings(candidate_rows)
    heads = build_heads(
        postings=postings,
        doc_ids=bundle.doc_ids,
        head_size=head_size,
    )
    score_lengths = row_lengths(score_rows)
    timings: list[float] = []
    query_atom_counts: list[float] = []
    candidate_counts: list[float] = []
    candidate_postings: list[float] = []
    rerank_doc_terms: list[float] = []
    rankings: Rankings = {}
    for query in bundle.queries:
        candidate_atoms = candidate_query_builder(query)
        score_atoms = score_query_builder(query)
        started = time.perf_counter()
        candidates: set[int] = set()
        touched = 0
        for atom in candidate_atoms:
            head_rows = heads.get(atom, [])
            touched += len(head_rows)
            for doc_index, _impact in head_rows:
                candidates.add(doc_index)
        ranking: Ranking = []
        for doc_index in candidates:
            row = score_rows[doc_index]
            score = sum(
                query_weight * row.get(atom, 0.0)
                for atom, query_weight in score_atoms.items()
            )
            if score > 0.0:
                ranking.append((bundle.doc_ids[doc_index], score))
        ranking.sort(key=lambda item: (-item[1], item[0]))
        rankings[query.record_id] = ranking[:top_k]
        timings.append((time.perf_counter() - started) * 1000.0)
        query_atom_counts.append(float(len(candidate_atoms)))
        candidate_counts.append(float(len(candidates)))
        candidate_postings.append(float(touched))
        rerank_doc_terms.append(float(sum(score_lengths[index] for index in candidates)))
    return {
        'metrics': metrics_row(bundle, rankings, top_k),
        'performance': {
            'mean_ms': mean(timings),
            'p95_ms': percentile(timings, 95.0),
            'mean_query_atoms': mean(query_atom_counts),
            'mean_candidate_docs': mean(candidate_counts),
            'mean_candidate_postings': mean(candidate_postings),
            'mean_rerank_doc_terms': mean(rerank_doc_terms),
            'p95_candidate_docs': percentile(candidate_counts, 95.0),
            'p95_rerank_doc_terms': percentile(rerank_doc_terms, 95.0),
            'head_size': float(head_size),
        },
    }


def base_builder(bundle: DatasetBundle) -> QueryBuilder:
    return lambda query: base_query_atoms(bundle, query)


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    bundle, rows, _config = build_rows_for_dataset(dataset, args)
    bm25_impacts = postings_to_impacts(
        bundle.bm25_postings,
        source='bm25',
        doc_count=len(bundle.documents),
    )
    graph = build_token_latent_graph(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        doc_token_budget=24,
        doc_latent_budget=24,
        top_edges=8,
    )
    mixed_rows, mixed_stats = build_mixed_atom_rows(
        base_rows=rows,
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        graph=graph,
        doc_token_budget=24,
        doc_latent_budget=24,
        top_doc_atoms=args.mixed_top_doc_atoms,
    )
    qrel_rel = qrel_reliability(bundle, rows)
    dense_rel = dense_teacher_reliability(
        bundle,
        rows,
        teacher_k=args.dense_teacher_k,
    )
    base = base_builder(bundle)
    doc128 = prune_doc_rows(rows, 128)
    m14 = {
        'h16_base_full': run_candidate_strategy(
            bundle=bundle,
            candidate_rows=rows,
            score_rows=rows,
            candidate_query_builder=base,
            score_query_builder=base,
            head_size=16,
            top_k=args.top_k,
        ),
        'h8_base_full': run_candidate_strategy(
            bundle=bundle,
            candidate_rows=rows,
            score_rows=rows,
            candidate_query_builder=base,
            score_query_builder=base,
            head_size=8,
            top_k=args.top_k,
        ),
        'h16_qrel_rel_qb64': run_candidate_strategy(
            bundle=bundle,
            candidate_rows=rows,
            score_rows=rows,
            candidate_query_builder=reliability_query_builder(
                bundle=bundle,
                reliability=qrel_rel,
                budget=args.selector_budget,
            ),
            score_query_builder=reliability_query_builder(
                bundle=bundle,
                reliability=qrel_rel,
                budget=args.selector_budget,
            ),
            head_size=16,
            top_k=args.top_k,
        ),
        'h16_dense_rel_qb64': run_candidate_strategy(
            bundle=bundle,
            candidate_rows=rows,
            score_rows=rows,
            candidate_query_builder=reliability_query_builder(
                bundle=bundle,
                reliability=dense_rel,
                budget=args.selector_budget,
            ),
            score_query_builder=reliability_query_builder(
                bundle=bundle,
                reliability=dense_rel,
                budget=args.selector_budget,
            ),
            head_size=16,
            top_k=args.top_k,
        ),
        'h8_graph_candidate': run_candidate_strategy(
            bundle=bundle,
            candidate_rows=rows,
            score_rows=rows,
            candidate_query_builder=lambda query: expanded_query_atoms(
                bundle=bundle,
                query=query,
                graph=graph,
                expansion_weight=args.graph_expansion_weight,
            ),
            score_query_builder=base,
            head_size=8,
            top_k=args.top_k,
        ),
        'h8_mixed_candidate': run_candidate_strategy(
            bundle=bundle,
            candidate_rows=mixed_rows,
            score_rows=rows,
            candidate_query_builder=lambda query: query_mixed_atoms(
                bundle=bundle,
                query=query,
                graph=graph,
                top_query_atoms=args.mixed_top_query_atoms,
            ),
            score_query_builder=base,
            head_size=8,
            top_k=args.top_k,
        ),
        'h16_doc128': run_candidate_strategy(
            bundle=bundle,
            candidate_rows=rows,
            score_rows=doc128,
            candidate_query_builder=base,
            score_query_builder=base,
            head_size=16,
            top_k=args.top_k,
        ),
    }
    m15 = {}
    for budget in parse_int_csv(args.doc_budgets):
        m15[f'h16_doc{budget}'] = run_candidate_strategy(
            bundle=bundle,
            candidate_rows=rows,
            score_rows=prune_doc_rows(rows, budget),
            candidate_query_builder=base,
            score_query_builder=base,
            head_size=16,
            top_k=args.top_k,
        )
    return {
        'dataset': dataset,
        'docs': len(bundle.doc_ids),
        'queries': len(bundle.queries),
        'qrels': sum(len(row) for row in bundle.quality_qrels.values()),
        'graph_stats': graph['stats'],
        'mixed_stats': mixed_stats,
        'm14': m14,
        'm15': m15,
    }


def choose_frontier(means: dict[str, dict[str, float]]) -> dict[str, Any]:
    baseline = means.get('h16_base_full', {})
    target_recall = max(0.0, baseline.get('metric_recall_at_100', 0.0) - 0.0034)
    target_mrr = max(0.0, baseline.get('metric_mrr_at_20', 0.0) - 0.004)
    candidates = [
        (label, row)
        for label, row in means.items()
        if row.get('metric_recall_at_100', 0.0) >= target_recall
        and row.get('metric_mrr_at_20', 0.0) >= target_mrr
    ]
    candidates.sort(key=lambda item: item[1].get('perf_mean_candidate_docs', 1.0e9))
    best = candidates[0] if candidates else ('', {})
    return {
        'baseline_label': 'h16_base_full',
        'target_recall': target_recall,
        'target_mrr': target_mrr,
        'selected': {'label': best[0], **best[1]} if candidates else {},
        'passed': bool(candidates) and best[0] != 'h16_base_full',
    }


def compact_gate(
    *,
    m14_means: dict[str, dict[str, float]],
    m15_means: dict[str, dict[str, float]],
) -> dict[str, Any]:
    baseline = m14_means.get('h16_base_full', {})
    doc128 = m15_means.get('h16_doc128', {})
    recall_drop = (
        baseline.get('metric_recall_at_100', 0.0)
        - doc128.get('metric_recall_at_100', 0.0)
    )
    term_reduction = 1.0 - (
        doc128.get('perf_mean_rerank_doc_terms', 0.0)
        / max(1.0, baseline.get('perf_mean_rerank_doc_terms', 1.0))
    )
    mrr_delta = (
        doc128.get('metric_mrr_at_20', 0.0)
        - baseline.get('metric_mrr_at_20', 0.0)
    )
    passed = recall_drop <= 0.005 and term_reduction >= 0.20 and mrr_delta >= -0.001
    return {
        'passed': passed,
        'recall_drop': recall_drop,
        'mrr_delta': mrr_delta,
        'rerank_term_reduction': term_reduction,
        'candidate': {'label': 'h16_doc128', **doc128},
    }


def sql_model_gate(
    *,
    m14_frontier: dict[str, Any],
    m15_gate: dict[str, Any],
    m16: dict[str, Any],
) -> dict[str, Any]:
    ready = bool(m14_frontier.get('passed')) and bool(m15_gate.get('passed')) and bool(
        m16.get('canonical_ready', False)
    )
    return {
        'ready_for_sql_model_draft': ready,
        'selectivity_frontier_passed': bool(m14_frontier.get('passed')),
        'compact_rerank_passed': bool(m15_gate.get('passed')),
        'real_workload_ready': bool(m16.get('canonical_ready', False)),
        'draft_status': (
            'blocked; keep read-only experimental functions'
            if not ready
            else 'allowed; draft read-only SQL model without mutable maintenance'
        ),
    }


def render_run_table(title: str, rows: dict[str, dict[str, float]], limit: int = 12) -> list[str]:
    ordered = sorted(
        rows.items(),
        key=lambda item: (
            -item[1].get('metric_recall_at_100', 0.0),
            -item[1].get('metric_mrr_at_20', 0.0),
            item[1].get('perf_mean_candidate_docs', 0.0),
        ),
    )[:limit]
    lines = [
        f'## {title}',
        '',
        '| Run | Recall@100 | MRR@20 | NDCG@10 | Candidates | Rerank terms | Mean ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, row in ordered:
        lines.append(
            f"| `{label}` | "
            f"{format_float(row.get('metric_recall_at_100', 0.0))} | "
            f"{format_float(row.get('metric_mrr_at_20', 0.0))} | "
            f"{format_float(row.get('metric_ndcg_at_10', 0.0))} | "
            f"{format_float(row.get('perf_mean_candidate_docs', 0.0))} | "
            f"{format_float(row.get('perf_mean_rerank_doc_terms', 0.0))} | "
            f"{format_float(row.get('perf_mean_ms', 0.0))} |"
        )
    return lines


def render_report(summary: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M14-M17 Exploration Report',
        '',
        'Date: 2026-05-13',
        '',
        '## Scope',
        '',
        'This phase tests the converged route before SQL/API productization. '
        'It keeps mixed atoms candidate-only and treats compact doc-row rerank '
        'as the first engineering candidate.',
        '',
    ]
    lines.extend(render_run_table('M14 Selectivity Frontier 2', summary['m14_means']))
    lines.extend([
        '',
        '### M14 Frontier Gate',
        '',
        '```json',
        json.dumps(summary['m14_frontier'], indent=2, sort_keys=True),
        '```',
        '',
    ])
    lines.extend(render_run_table('M15 Compact Doc-Row Rerank', summary['m15_means']))
    lines.extend([
        '',
        '### M15 Compact Gate',
        '',
        '```json',
        json.dumps(summary['m15_gate'], indent=2, sort_keys=True),
        '```',
        '',
        '## M16 Real Workload Readiness',
        '',
        f"- `canonical_ready`: `{summary['m16_real_workload']['canonical_ready']}`",
        f"- `canonical_qrel_candidates`: "
        f"`{len(summary['m16_real_workload']['canonical_qrel_candidates'])}`",
        f"- `canonical_query_candidates`: "
        f"`{len(summary['m16_real_workload']['canonical_query_candidates'])}`",
        f"- `matched_artifact_count`: "
        f"`{summary['m16_real_workload']['matched_artifact_count']}`",
        '',
        '## M17 SQL Model Gate',
        '',
        '```json',
        json.dumps(summary['m17_sql_gate'], indent=2, sort_keys=True),
        '```',
        '',
        '## Interpretation',
        '',
        '- M14 is the stricter selectivity test. A route must beat the baseline '
        'cost while staying in the h16 quality band to pass.',
        '- M15 is the engineering candidate test. If doc128 passes, the next '
        'step should make it a concrete read-only payload path.',
        '- M16 remains mandatory. Without real arxiv/pubmed/commons qrels or '
        'proxy-qrels, M17 cannot become a product API design.',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    datasets = {
        dataset: run_dataset(dataset, args)
        for dataset in args.datasets
    }
    m14_means = mean_run_rows(datasets, 'm14')
    m15_means = mean_run_rows(datasets, 'm15')
    m14_frontier = choose_frontier(m14_means)
    m15_gate = compact_gate(m14_means=m14_means, m15_means=m15_means)
    m16 = scan_real_workload_artifacts(
        repo_root=repo_root,
        data_root=args.data_root,
        max_files=args.max_artifact_files,
    )
    summary = {
        'config': {
            'datasets': args.datasets,
            'top_k': args.top_k,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'doc_budgets': parse_int_csv(args.doc_budgets),
            'dense_teacher_k': args.dense_teacher_k,
            'selector_budget': args.selector_budget,
        },
        'datasets': datasets,
        'm14_means': m14_means,
        'm14_frontier': m14_frontier,
        'm15_means': m15_means,
        'm15_gate': m15_gate,
        'm16_real_workload': m16,
        'm17_sql_gate': sql_model_gate(
            m14_frontier=m14_frontier,
            m15_gate=m15_gate,
            m16=m16,
        ),
    }
    write_json(args.output_dir / 'm14_m17_exploration.json', summary)
    render_report(summary, args.output_dir / 'summary.md')
    print(f'wrote M14-M17 exploration -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
