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
from typing import Any, Sequence

from research_sae_bm25_sae_matrix_report import DEFAULT_DATA_ROOT, DEFAULT_DATASETS
from research_sae_common import write_json
from research_sae_milestone2_deep_fusion import (
    SAE_PREFIX,
    TOKEN_PREFIX,
    AtomPostings,
    AtomRows,
    QueryAtoms,
    Ranking,
    Rankings,
    base_query_atoms,
    build_postings,
)
from research_sae_milestone2_followup_experiments import format_float
from research_sae_milestone4_evidence_payload import build_rows_for_dataset
from research_sae_phase5_gap_exploration import (
    DatasetBundle,
    metrics_row,
)


DEFAULT_OUTPUT_DIR = Path('results') / 'sae' / 'm9-m13' / 'exploration'


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows or any(row < 1 for row in rows):
        raise ValueError(f'invalid positive integer list: {value}')
    return rows


def parse_non_negative_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows or any(row < 0 for row in rows):
        raise ValueError(f'invalid non-negative integer list: {value}')
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M9-M13 evidence-atom exploration matrix.',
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
    parser.add_argument('--query-budgets', default='0,32,64')
    parser.add_argument('--doc-budgets', default='32,64,128')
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


def atom_df(postings: AtomPostings) -> dict[str, int]:
    return {atom: len(rows) for atom, rows in postings.items()}


def row_lengths(rows: AtomRows) -> list[int]:
    return [sum(1 for _atom, impact in row.items() if impact > 0.0) for row in rows]


def prune_doc_rows(rows: AtomRows, budget: int) -> AtomRows:
    if budget <= 0:
        return rows
    pruned: AtomRows = []
    for row in rows:
        selected = sorted(
            (
                (atom, float(impact))
                for atom, impact in row.items()
                if impact > 0.0
            ),
            key=lambda item: (-item[1], item[0]),
        )[:budget]
        pruned.append(dict(selected))
    return pruned


def build_heads(
    *,
    postings: AtomPostings,
    doc_ids: Sequence[str],
    head_size: int,
) -> dict[str, list[tuple[int, float]]]:
    return {
        atom: sorted(
            posting_rows,
            key=lambda item: (-item[1], doc_ids[item[0]]),
        )[:head_size]
        for atom, posting_rows in postings.items()
    }


def select_query_atoms(
    *,
    atoms: QueryAtoms,
    df: dict[str, int],
    doc_count: int,
    budget: int,
    mode: str,
) -> QueryAtoms:
    if budget <= 0:
        return dict(atoms)
    lexical = {
        atom: value
        for atom, value in atoms.items()
        if atom.startswith(TOKEN_PREFIX)
    }
    semantic_rows: list[tuple[str, float, float]] = []
    for atom, value in atoms.items():
        if atom.startswith(TOKEN_PREFIX):
            continue
        atom_df_value = max(1, df.get(atom, 1))
        idf = math.log1p((doc_count + 0.5) / (atom_df_value + 0.5))
        if mode == 'weight':
            score = abs(value)
        elif mode == 'cost':
            score = abs(value) / math.sqrt(atom_df_value)
        elif mode == 'idf_cost':
            score = abs(value) * idf / math.sqrt(atom_df_value)
        else:
            raise ValueError(f'unknown query atom selector: {mode}')
        semantic_rows.append((atom, value, score))
    semantic_rows.sort(key=lambda item: (-item[2], item[0]))
    remaining = max(0, budget - len(lexical))
    selected = dict(lexical)
    for atom, value, _score in semantic_rows[:remaining]:
        selected[atom] = value
    return selected


def score_candidates(
    *,
    candidates: set[int],
    query_atoms: QueryAtoms,
    score_rows: AtomRows,
    doc_ids: Sequence[str],
    top_k: int,
) -> Ranking:
    ranking: Ranking = []
    for doc_index in candidates:
        row = score_rows[doc_index]
        score = sum(
            query_weight * row.get(atom, 0.0)
            for atom, query_weight in query_atoms.items()
        )
        if score > 0.0:
            ranking.append((doc_ids[doc_index], score))
    ranking.sort(key=lambda item: (-item[1], item[0]))
    return ranking[:top_k]


def run_head_query_matrix(
    *,
    bundle: DatasetBundle,
    rows: AtomRows,
    score_rows: AtomRows,
    postings: AtomPostings,
    head_size: int,
    query_budget: int,
    selector_mode: str,
    top_k: int,
) -> dict[str, Any]:
    df = atom_df(postings)
    heads = build_heads(
        postings=postings,
        doc_ids=bundle.doc_ids,
        head_size=head_size,
    )
    score_lengths = row_lengths(score_rows)
    timings: list[float] = []
    candidate_counts: list[float] = []
    touched_counts: list[float] = []
    rerank_doc_terms: list[float] = []
    query_atom_counts: list[float] = []
    rankings: Rankings = {}
    for query in bundle.queries:
        raw_atoms = base_query_atoms(bundle, query)
        query_atoms = select_query_atoms(
            atoms=raw_atoms,
            df=df,
            doc_count=len(bundle.doc_ids),
            budget=query_budget,
            mode=selector_mode,
        )
        started = time.perf_counter()
        candidates: set[int] = set()
        touched = 0
        for atom in query_atoms:
            head_rows = heads.get(atom, [])
            touched += len(head_rows)
            for doc_index, _impact in head_rows:
                candidates.add(doc_index)
        rankings[query.record_id] = score_candidates(
            candidates=candidates,
            query_atoms=query_atoms,
            score_rows=score_rows,
            doc_ids=bundle.doc_ids,
            top_k=top_k,
        )
        timings.append((time.perf_counter() - started) * 1000.0)
        candidate_counts.append(float(len(candidates)))
        touched_counts.append(float(touched))
        rerank_doc_terms.append(float(sum(score_lengths[index] for index in candidates)))
        query_atom_counts.append(float(len(query_atoms)))
    return {
        'metrics': metrics_row(bundle, rankings, top_k),
        'performance': {
            'mean_ms': mean(timings),
            'p95_ms': percentile(timings, 95.0),
            'mean_query_atoms': mean(query_atom_counts),
            'mean_candidate_docs': mean(candidate_counts),
            'p95_candidate_docs': percentile(candidate_counts, 95.0),
            'mean_candidate_postings': mean(touched_counts),
            'mean_rerank_doc_terms': mean(rerank_doc_terms),
            'p95_rerank_doc_terms': percentile(rerank_doc_terms, 95.0),
            'head_size': float(head_size),
            'query_budget': float(query_budget),
        },
    }


def run_dataset(
    dataset: str,
    args: argparse.Namespace,
    *,
    head_sizes: list[int],
    query_budgets: list[int],
    doc_budgets: list[int],
) -> dict[str, Any]:
    bundle, rows, _config = build_rows_for_dataset(dataset, args)
    postings, _stats = build_postings(rows)
    m9_runs: dict[str, Any] = {}
    for head_size in head_sizes:
        for query_budget in query_budgets:
            for mode in ['weight', 'cost', 'idf_cost']:
                if query_budget == 0 and mode != 'weight':
                    continue
                label = f'h{head_size}_qb{query_budget}_{mode}'
                m9_runs[label] = run_head_query_matrix(
                    bundle=bundle,
                    rows=rows,
                    score_rows=rows,
                    postings=postings,
                    head_size=head_size,
                    query_budget=query_budget,
                    selector_mode=mode,
                    top_k=args.top_k,
                )

    m11_runs: dict[str, Any] = {}
    for doc_budget in doc_budgets:
        score_rows = prune_doc_rows(rows, doc_budget)
        label = f'h16_qball_doc{doc_budget}'
        m11_runs[label] = run_head_query_matrix(
            bundle=bundle,
            rows=rows,
            score_rows=score_rows,
            postings=postings,
            head_size=16,
            query_budget=0,
            selector_mode='weight',
            top_k=args.top_k,
        )

    return {
        'dataset': dataset,
        'docs': len(bundle.doc_ids),
        'queries': len(bundle.queries),
        'qrels': sum(len(row) for row in bundle.quality_qrels.values()),
        'm9': m9_runs,
        'm11': m11_runs,
    }


def mean_run_rows(
    dataset_results: dict[str, Any],
    section: str,
) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for dataset_row in dataset_results.values():
        for label, run in dataset_row[section].items():
            row = grouped.setdefault(label, defaultdict(list))
            for key, value in run['metrics'].items():
                row[f'metric_{key}'].append(float(value))
            for key, value in run['performance'].items():
                row[f'perf_{key}'].append(float(value))
    return {
        label: {
            key: mean(values)
            for key, values in values_by_key.items()
        }
        for label, values_by_key in grouped.items()
    }


def best_m9_rows(m9_means: dict[str, dict[str, float]]) -> dict[str, Any]:
    rows = [
        (label, values)
        for label, values in m9_means.items()
    ]
    rows.sort(
        key=lambda item: (
            -item[1].get('metric_recall_at_100', 0.0),
            -item[1].get('metric_mrr_at_20', 0.0),
            item[1].get('perf_mean_candidate_docs', 0.0),
        )
    )
    recall_best = rows[0] if rows else ('', {})
    frontier = [
        (label, values)
        for label, values in rows
        if values.get('metric_recall_at_100', 0.0)
        >= recall_best[1].get('metric_recall_at_100', 0.0) - 0.005
    ]
    frontier.sort(key=lambda item: item[1].get('perf_mean_candidate_docs', 0.0))
    return {
        'best_recall': {
            'label': recall_best[0],
            **recall_best[1],
        },
        'best_cost_within_0_005_recall': {
            'label': frontier[0][0],
            **frontier[0][1],
        } if frontier else {},
    }


def scan_real_workload_artifacts(
    *,
    repo_root: Path,
    data_root: Path,
    max_files: int,
) -> dict[str, Any]:
    roots = [
        data_root,
        repo_root,
        Path('/Users/leask/Documents/II/commons-dev'),
    ]
    keywords = ('arxiv', 'pubmed', 'commons', 'qrel', 'query', 'queries')
    matched: list[str] = []
    canonical_qrels: list[str] = []
    canonical_queries: list[str] = []
    inspected = 0
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                dirname for dirname in dirnames
                if dirname not in {
                    '.git',
                    '__pycache__',
                    'node_modules',
                    '.venv',
                    'target',
                    'build',
                    'dist',
                }
            ]
            for filename in filenames:
                inspected += 1
                path = Path(dirpath) / filename
                haystack = str(path).lower()
                if any(keyword in haystack for keyword in keywords):
                    matched.append(str(path))
                is_real_scope = any(
                    keyword in haystack
                    for keyword in ('arxiv', 'pubmed', 'commons')
                )
                if is_real_scope and ('qrel' in haystack or 'judgment' in haystack):
                    canonical_qrels.append(str(path))
                if is_real_scope and ('query' in haystack or 'queries' in haystack):
                    canonical_queries.append(str(path))
                if inspected >= max_files:
                    return {
                        'inspected_files': inspected,
                        'matched_artifact_count': len(matched),
                        'matched_artifacts': matched[:50],
                        'canonical_qrel_candidates': canonical_qrels[:50],
                        'canonical_query_candidates': canonical_queries[:50],
                        'canonical_ready': bool(canonical_qrels and canonical_queries),
                        'truncated': True,
                    }
    return {
        'inspected_files': inspected,
        'matched_artifact_count': len(matched),
        'matched_artifacts': matched[:50],
        'canonical_qrel_candidates': canonical_qrels[:50],
        'canonical_query_candidates': canonical_queries[:50],
        'canonical_ready': bool(canonical_qrels and canonical_queries),
        'truncated': False,
    }


def load_m8_pg_summary(repo_root: Path) -> dict[str, Any] | None:
    path = repo_root / 'results' / 'sae' / 'milestone8' / 'pg-exploration' / (
        'milestone8_pg_exploration.json'
    )
    if not path.exists():
        return None
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def gate_decision(
    *,
    m9_summary: dict[str, Any],
    m11_means: dict[str, dict[str, float]],
    m12: dict[str, Any],
    m8_pg: dict[str, Any] | None,
) -> dict[str, Any]:
    best_cost = m9_summary.get('best_cost_within_0_005_recall', {})
    best_recall = m9_summary.get('best_recall', {})
    doc64 = m11_means.get('h16_qball_doc64', {})
    pg_rows = (m8_pg or {}).get('rows', [])
    pg_cached_ms = [
        float(row.get('cached_mean_ms', 0.0))
        for row in pg_rows
        if int(row.get('doc_expansion_factor', 0)) >= 5
    ]
    quality_ok = best_recall.get('metric_recall_at_100', 0.0) >= 0.79
    cost_path_ok = best_cost.get('perf_mean_candidate_docs', 1.0e9) <= 900.0
    rerank_open = doc64.get('metric_recall_at_100', 0.0) < (
        best_recall.get('metric_recall_at_100', 0.0) - 0.01
    )
    pg_ok = bool(pg_cached_ms) and max(pg_cached_ms) < 1.0
    real_ready = bool(m12.get('canonical_ready', False))
    product_ready = quality_ok and cost_path_ok and pg_ok and real_ready and not rerank_open
    return {
        'quality_ok': quality_ok,
        'candidate_cost_path_ok': cost_path_ok,
        'pg_synthetic_latency_ok': pg_ok,
        'real_workload_artifacts_present': real_ready,
        'doc64_rerank_compression_open': rerank_open,
        'productization_ready': product_ready,
        'recommendation': (
            'continue exploration; do not freeze SQL/API or mutable index yet'
            if not product_ready
            else 'ready to draft product SQL/API and mutable-index design'
        ),
    }


def fmt(value: float) -> str:
    return format_float(float(value))


def run_table_lines(
    title: str,
    rows: dict[str, dict[str, float]],
    *,
    limit: int = 10,
) -> list[str]:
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
        '| Run | Recall@100 | MRR@20 | NDCG@10 | Candidates | '
        'Rerank terms | Mean ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, values in ordered:
        lines.append(
            f"| `{label}` | "
            f"{fmt(values.get('metric_recall_at_100', 0.0))} | "
            f"{fmt(values.get('metric_mrr_at_20', 0.0))} | "
            f"{fmt(values.get('metric_ndcg_at_10', 0.0))} | "
            f"{fmt(values.get('perf_mean_candidate_docs', 0.0))} | "
            f"{fmt(values.get('perf_mean_rerank_doc_terms', 0.0))} | "
            f"{fmt(values.get('perf_mean_ms', 0.0))} |"
        )
    return lines


def render_report(summary: dict[str, Any], path: Path) -> None:
    m9_means = summary['m9_means']
    m11_means = summary['m11_means']
    gate = summary['m13_gate']
    m12 = summary['m12_real_workload']
    lines = [
        '# SAE M9-M13 Exploration Report',
        '',
        'Date: 2026-05-13',
        '',
        '## Scope',
        '',
        'This report keeps the current evidence-atom line in exploration mode. '
        'It does not freeze a product SQL API, mutable index layout, or final '
        'scoring policy.',
        '',
        'The tested abstraction remains:',
        '',
        '```text',
        'BM25 token atoms + SAE latent atoms -> impact-head candidates -> '
        'exact doc-row rerank',
        '```',
        '',
        '## M9 Quality/Cost Matrix',
        '',
        'M9 sweeps impact-head size, query atom budget, and query atom '
        'selection policy across the configured datasets.',
        '',
    ]
    lines.extend(run_table_lines('M9 Top Runs', m9_means, limit=12))
    lines.extend([
        '',
        '## M10 Selectivity Frontier',
        '',
        'M10 selects the lowest-candidate run within 0.005 Recall@100 of the '
        'best M9 recall run.',
        '',
        '```json',
        json.dumps(summary['m10_frontier'], indent=2, sort_keys=True),
        '```',
        '',
        '## M11 Rerank-Cost Compression Probe',
        '',
        'M11 keeps candidate generation fixed at head16/all query atoms and '
        'compresses doc-row vectors before exact rerank. This estimates how '
        'much rerank cost can be reduced before quality drops.',
        '',
    ])
    lines.extend(run_table_lines('M11 Doc-Row Compression Runs', m11_means, limit=10))
    lines.extend([
        '',
        '## M12 Real Workload Readiness',
        '',
        f"- `inspected_files`: `{m12['inspected_files']}`",
        f"- `matched_artifact_count`: `{m12['matched_artifact_count']}`",
        f"- `canonical_ready`: `{m12['canonical_ready']}`",
        f"- `canonical_qrel_candidates`: "
        f"`{len(m12['canonical_qrel_candidates'])}`",
        f"- `canonical_query_candidates`: "
        f"`{len(m12['canonical_query_candidates'])}`",
        f"- `truncated`: `{m12['truncated']}`",
        '',
        'Matched artifacts are only readiness hints. They are not automatically '
        'accepted as canonical arxiv/pubmed/commons qrels.',
        '',
        '## M13 Gate',
        '',
        '```json',
        json.dumps(gate, indent=2, sort_keys=True),
        '```',
        '',
        '## Interpretation',
        '',
        '- The route remains promising as a unified sparse-impact engine, but '
        'the product/API gate is not closed.',
        '- Candidate selectivity is the highest-leverage next target: it can '
        'improve latency and rerank cost without changing the final scorer.',
        '- Doc-row compression is useful only if it preserves Recall@100 and '
        'MRR; otherwise it should remain a storage optimization, not a '
        'scoring shortcut.',
        '- Real commons/arxiv/pubmed qrels or proxy-qrels are now the blocking '
        'validation artifact before productization.',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    head_sizes = parse_int_csv(args.head_sizes)
    query_budgets = parse_non_negative_int_csv(args.query_budgets)
    doc_budgets = parse_int_csv(args.doc_budgets)
    dataset_results = {
        dataset: run_dataset(
            dataset,
            args,
            head_sizes=head_sizes,
            query_budgets=query_budgets,
            doc_budgets=doc_budgets,
        )
        for dataset in args.datasets
    }
    m9_means = mean_run_rows(dataset_results, 'm9')
    m11_means = mean_run_rows(dataset_results, 'm11')
    m10_frontier = best_m9_rows(m9_means)
    m12 = scan_real_workload_artifacts(
        repo_root=repo_root,
        data_root=args.data_root,
        max_files=args.max_artifact_files,
    )
    m8_pg = load_m8_pg_summary(repo_root)
    summary = {
        'config': {
            'datasets': args.datasets,
            'head_sizes': head_sizes,
            'query_budgets': query_budgets,
            'doc_budgets': doc_budgets,
            'top_k': args.top_k,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
        },
        'datasets': dataset_results,
        'm9_means': m9_means,
        'm10_frontier': m10_frontier,
        'm11_means': m11_means,
        'm12_real_workload': m12,
        'm8_pg_summary_loaded': m8_pg is not None,
        'm13_gate': gate_decision(
            m9_summary=m10_frontier,
            m11_means=m11_means,
            m12=m12,
            m8_pg=m8_pg,
        ),
    }
    write_json(args.output_dir / 'm9_m13_exploration.json', summary)
    render_report(summary, args.output_dir / 'summary.md')
    print(f'wrote M9-M13 exploration -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
