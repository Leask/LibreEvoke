#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from research_sae_block_max_sim import (
    doc_impacts,
    exact_scores,
    latent_df,
    query_terms,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    write_json,
)
from research_sae_packed_microblock_benchmark import (
    DEFAULT_DATASETS,
    dataset_paths,
)


@dataclass(frozen=True)
class RunConfig:
    strategy: str
    active_dims: int
    postings_per_dim: int
    incremental_penalty: float


@dataclass(frozen=True)
class PreparedDataset:
    dataset: str
    documents: list[EmbeddingRecord]
    queries: list[EmbeddingRecord]
    query_latents: list[LatentRecord]
    impacts: list[dict[int, float]]
    df: dict[int, int]
    postings_by_dim: dict[int, list[tuple[float, int]]]
    full_rankings: dict[str, list[tuple[str, float]]]
    qrels: dict[str, set[str]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate SAE approximate high-impact candidate generation '
            'followed by full-query exact rerank.'
        ),
    )
    parser.add_argument(
        '--data-root',
        type=Path,
        default=Path('/Volumes/Betty/Tmp/psql_bm25s_sae_quality_matrix'),
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('results/sae/phase47/candidate-budget-rerank'),
    )
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--active-dims',
        default='8,16,32,64',
        help='Comma-separated selected query-dim budgets.',
    )
    parser.add_argument(
        '--postings-per-dim',
        default='32,64,128,0',
        help='Comma-separated per-dim impact postings. 0 scans all postings.',
    )
    parser.add_argument(
        '--strategies',
        nargs='+',
        default=['top_weight', 'df_penalty', 'incremental'],
        choices=['top_weight', 'df_penalty', 'incremental'],
    )
    parser.add_argument(
        '--incremental-penalties',
        default='0.25,0.5,1.0',
        help='Comma-separated penalties for the incremental strategy.',
    )
    parser.add_argument(
        '--sae-query-max-df-ratio',
        type=float,
        default=1.0,
        help='Drop query dims appearing in more than this document ratio.',
    )
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def parse_int_list(value: str) -> list[int]:
    values = [int(part) for part in value.split(',') if part.strip()]
    if not values:
        raise ValueError('expected at least one integer value')
    if any(item < 0 for item in values):
        raise ValueError('integer list values must be non-negative')
    return values


def parse_float_list(value: str) -> list[float]:
    values = [float(part) for part in value.split(',') if part.strip()]
    if not values:
        raise ValueError('expected at least one float value')
    if any(item < 0.0 for item in values):
        raise ValueError('float list values must be non-negative')
    return values


def build_postings_by_dim(
    *,
    impacts: Sequence[dict[int, float]],
    documents: Sequence[EmbeddingRecord],
) -> dict[int, list[tuple[float, int]]]:
    postings: dict[int, list[tuple[float, int]]] = {}
    for doc_index, row in enumerate(impacts):
        for dim, impact in row.items():
            if impact > 0.0:
                postings.setdefault(dim, []).append((impact, doc_index))
    for rows in postings.values():
        rows.sort(
            key=lambda item: (
                -item[0],
                documents[item[1]].record_id,
            )
        )
    return postings


def prepare_dataset(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> PreparedDataset:
    paths = dataset_paths(
        data_root=args.data_root,
        dataset=dataset,
        run_name=args.run_name,
    )
    documents = load_embedding_records(paths['documents'])
    queries = load_embedding_records(paths['queries'])
    query_latents = load_latent_records(paths['query_latents'])
    if args.max_queries > 0:
        queries = queries[:args.max_queries]
        allowed = {query.record_id for query in queries}
        query_latents = [
            record for record in query_latents if record.record_id in allowed
        ][:args.max_queries]

    doc_latents = load_latent_records(paths['doc_latents'])
    impacts = doc_impacts(doc_latents, score_mode=args.score_mode)
    df = latent_df(doc_latents)
    max_df = max(1, int(len(documents) * args.sae_query_max_df_ratio))
    full_rankings = build_full_rankings(
        documents=documents,
        query_latents=query_latents,
        impacts=impacts,
        df=df,
        max_df=max_df,
        top_k=args.top_k,
    )
    return PreparedDataset(
        dataset=dataset,
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        impacts=impacts,
        df=df,
        postings_by_dim=build_postings_by_dim(
            impacts=impacts,
            documents=documents,
        ),
        full_rankings=full_rankings,
        qrels=qrels_from_queries(queries),
    )


def build_full_rankings(
    *,
    documents: Sequence[EmbeddingRecord],
    query_latents: Sequence[LatentRecord],
    impacts: Sequence[dict[int, float]],
    df: dict[int, int],
    max_df: int,
    top_k: int,
) -> dict[str, list[tuple[str, float]]]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    for query in query_latents:
        terms = query_terms(
            query,
            df=df,
            max_df=max_df,
            active_dims=0,
        )
        scores = exact_scores(terms, impacts)
        rows = sorted(
            (
                (documents[doc_index].record_id, score)
                for doc_index, score in scores.items()
            ),
            key=lambda item: (-item[1], item[0]),
        )
        rankings[query.record_id] = rows[:top_k]
    return rankings


def bounded_doc_indices(
    postings: Sequence[tuple[float, int]],
    *,
    postings_per_dim: int,
) -> list[int]:
    rows = postings if postings_per_dim <= 0 else postings[:postings_per_dim]
    return [doc_index for _impact, doc_index in rows]


def build_doc_indices_by_dim(
    *,
    postings_by_dim: dict[int, list[tuple[float, int]]],
    postings_per_dim: int,
) -> dict[int, tuple[int, ...]]:
    return {
        dim: tuple(
            bounded_doc_indices(
                postings,
                postings_per_dim=postings_per_dim,
            )
        )
        for dim, postings in postings_by_dim.items()
    }


def select_terms(
    terms: Sequence[tuple[int, float]],
    *,
    strategy: str,
    active_dims: int,
    postings_per_dim: int,
    incremental_penalty: float,
    doc_indices_by_dim: dict[int, tuple[int, ...]],
    df: dict[int, int],
    doc_count: int,
) -> list[tuple[int, float]]:
    if active_dims <= 0 or active_dims >= len(terms):
        return list(terms)
    if strategy == 'top_weight':
        return sorted(terms, key=lambda item: (-abs(item[1]), item[0]))[
            :active_dims
        ]
    if strategy == 'df_penalty':
        return sorted(
            terms,
            key=lambda item: (
                -abs(item[1]) / math.log1p(df.get(item[0], 0) + 1.0),
                item[0],
            ),
        )[:active_dims]
    if strategy != 'incremental':
        raise ValueError(f'Unsupported strategy: {strategy}')

    selected: list[tuple[int, float]] = []
    covered: set[int] = set()
    remaining = list(terms)
    log_doc_count = math.log1p(max(doc_count, 1))
    for _slot in range(min(active_dims, len(remaining))):
        best_index = 0
        best_key = (-float('inf'), 0.0, 0)
        for index, (dim, weight) in enumerate(remaining):
            dim_docs = doc_indices_by_dim.get(dim, ())
            new_docs = sum(1 for doc_index in dim_docs if doc_index not in covered)
            cost = math.log1p(new_docs) / log_doc_count
            # This is deliberately an approximate generator score: keep query
            # activation strength, but charge dimensions that mostly add more
            # candidate documents rather than sharpening the existing pool.
            score = abs(weight) - incremental_penalty * cost
            key = (score, -float(new_docs), -dim)
            if key > best_key:
                best_key = key
                best_index = index
        dim, weight = remaining.pop(best_index)
        selected.append((dim, weight))
        for doc_index in doc_indices_by_dim.get(dim, ()):
            covered.add(doc_index)
    return sorted(selected, key=lambda item: item[0])


def generate_candidates(
    selected_terms: Sequence[tuple[int, float]],
    *,
    doc_indices_by_dim: dict[int, tuple[int, ...]],
) -> tuple[set[int], int]:
    candidates: set[int] = set()
    postings_touched = 0
    for dim, _weight in selected_terms:
        doc_indices = doc_indices_by_dim.get(dim, ())
        postings_touched += len(doc_indices)
        for doc_index in doc_indices:
            candidates.add(doc_index)
    return candidates, postings_touched


def rerank_candidates(
    candidates: set[int],
    *,
    documents: Sequence[EmbeddingRecord],
    impacts: Sequence[dict[int, float]],
    full_terms: Sequence[tuple[int, float]],
    top_k: int,
) -> tuple[list[tuple[str, float]], int]:
    scored: list[tuple[str, float]] = []
    matched_terms = 0
    for doc_index in candidates:
        row = impacts[doc_index]
        score = 0.0
        for dim, query_weight in full_terms:
            impact = row.get(dim)
            if impact is None:
                continue
            matched_terms += 1
            score += query_weight * impact
        if score > 0.0:
            scored.append((documents[doc_index].record_id, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k], matched_terms


def overlap_fraction(
    left: Sequence[tuple[str, float]],
    right: Sequence[tuple[str, float]],
    *,
    top_k: int,
) -> float:
    left_ids = {doc_id for doc_id, _score in left[:top_k]}
    right_ids = {doc_id for doc_id, _score in right[:top_k]}
    denom = max(1, min(top_k, len(left_ids)))
    return len(left_ids & right_ids) / denom


def evaluate_config(
    prepared: PreparedDataset,
    *,
    config: RunConfig,
    max_df: int,
    top_k: int,
) -> dict[str, Any]:
    rankings: dict[str, list[tuple[str, float]]] = {}
    traces: list[dict[str, Any]] = []
    doc_indices_by_dim = build_doc_indices_by_dim(
        postings_by_dim=prepared.postings_by_dim,
        postings_per_dim=config.postings_per_dim,
    )
    started = time.perf_counter()
    for query in prepared.query_latents:
        full_terms = query_terms(
            query,
            df=prepared.df,
            max_df=max_df,
            active_dims=0,
        )
        selected_terms = select_terms(
            full_terms,
            strategy=config.strategy,
            active_dims=config.active_dims,
            postings_per_dim=config.postings_per_dim,
            incremental_penalty=config.incremental_penalty,
            doc_indices_by_dim=doc_indices_by_dim,
            df=prepared.df,
            doc_count=len(prepared.documents),
        )
        candidates, postings_touched = generate_candidates(
            selected_terms,
            doc_indices_by_dim=doc_indices_by_dim,
        )
        rows, matched_terms = rerank_candidates(
            candidates,
            documents=prepared.documents,
            impacts=prepared.impacts,
            full_terms=full_terms,
            top_k=top_k,
        )
        rankings[query.record_id] = rows
        full_exact = prepared.full_rankings.get(query.record_id, [])
        traces.append(
            {
                'query_id': query.record_id,
                'full_terms': len(full_terms),
                'selected_terms': len(selected_terms),
                'postings_touched': postings_touched,
                'candidate_docs': len(candidates),
                'matched_score_terms': matched_terms,
                'exact_topk_overlap': overlap_fraction(
                    rows,
                    full_exact,
                    top_k=top_k,
                ),
                'exact_top20_overlap': overlap_fraction(
                    rows,
                    full_exact,
                    top_k=20,
                ),
            }
        )

    elapsed = time.perf_counter() - started

    def mean(key: str) -> float:
        values = [float(trace[key]) for trace in traces]
        return statistics.fmean(values) if values else 0.0

    metrics = evaluate_rankings(rankings, prepared.qrels, ks=(20, top_k))
    doc_count = max(1, len(prepared.documents))
    return {
        'config': {
            'strategy': config.strategy,
            'active_dims': config.active_dims,
            'postings_per_dim': config.postings_per_dim,
            'incremental_penalty': config.incremental_penalty,
        },
        'metrics': metrics,
        'elapsed_seconds': elapsed,
        'mean_query_ms': (elapsed / max(1, len(traces))) * 1000.0,
        'mean_full_terms': mean('full_terms'),
        'mean_selected_terms': mean('selected_terms'),
        'mean_postings_touched': mean('postings_touched'),
        'mean_candidate_docs': mean('candidate_docs'),
        'mean_candidate_doc_fraction': mean('candidate_docs') / doc_count,
        'mean_matched_score_terms': mean('matched_score_terms'),
        'mean_exact_top20_overlap': mean('exact_top20_overlap'),
        'mean_exact_topk_overlap': mean('exact_topk_overlap'),
    }


def expand_configs(
    *,
    strategies: Sequence[str],
    active_dims: Sequence[int],
    postings_per_dim: Sequence[int],
    incremental_penalties: Sequence[float],
) -> list[RunConfig]:
    configs: list[RunConfig] = []
    for strategy in strategies:
        penalties = incremental_penalties if strategy == 'incremental' else [0.0]
        for dims in active_dims:
            for postings in postings_per_dim:
                for penalty in penalties:
                    configs.append(
                        RunConfig(
                            strategy=strategy,
                            active_dims=dims,
                            postings_per_dim=postings,
                            incremental_penalty=penalty,
                        )
                    )
    return configs


def best_rows(rows: Sequence[dict[str, Any]], *, top_k: int) -> dict[str, Any]:
    recall_key = f'recall_at_{top_k}'
    with_metrics = [row for row in rows if row['metrics'].get('has_qrels')]
    if not with_metrics:
        return {}
    best_quality = max(
        with_metrics,
        key=lambda row: (
            row['metrics'].get(recall_key, 0.0),
            row['metrics'].get('mrr_at_20', 0.0),
            -row['mean_candidate_docs'],
        ),
    )
    efficient = sorted(
        with_metrics,
        key=lambda row: (
            -row['metrics'].get(recall_key, 0.0),
            row['mean_candidate_docs'],
            -row['metrics'].get('mrr_at_20', 0.0),
        ),
    )[:5]
    return {
        'best_quality': best_quality,
        'quality_then_cost_top5': efficient,
    }


def config_name(row: dict[str, Any]) -> str:
    config = row['config']
    suffix = ''
    if config['strategy'] == 'incremental':
        suffix = f", p={config['incremental_penalty']:.2f}"
    postings = config['postings_per_dim'] or 'all'
    return (
        f"{config['strategy']} d={config['active_dims']} "
        f"pdim={postings}{suffix}"
    )


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Candidate-Budget Exact Rerank Evaluation',
        '',
        '## Scope',
        '',
        (
            'This phase evaluates an approximate physical query path: select a '
            'small number of SAE query dimensions, collect only high-impact '
            'postings from those dimensions, then rerank the candidate '
            'documents with the full original query dimensions.'
        ),
        '',
        'The purpose is to test whether candidate generation can shrink the '
        'native traversal cost without giving up the quality of the full SAE '
        'ranking.',
        '',
        '## Dataset Best Rows',
        '',
        '| Dataset | Best config | R@100 | MRR@20 | Candidates | '
        'Postings touched | Exact@100 overlap | Query ms |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['datasets'].items():
        best = result['best'].get('best_quality')
        if not best:
            continue
        metrics = best['metrics']
        lines.append(
            f"| `{dataset}` | {config_name(best)} | "
            f"{metrics.get('recall_at_100', 0.0):.4f} | "
            f"{metrics.get('mrr_at_20', 0.0):.4f} | "
            f"{best['mean_candidate_docs']:.1f} | "
            f"{best['mean_postings_touched']:.1f} | "
            f"{best['mean_exact_topk_overlap']:.4f} | "
            f"{best['mean_query_ms']:.3f} |"
        )

    lines.extend([
        '',
        '## Cost-Sorted High-Quality Rows',
        '',
    ])
    for dataset, result in payload['datasets'].items():
        lines.extend([
            f'### {dataset}',
            '',
            '| Config | R@100 | MRR@20 | Candidates | Exact@100 overlap |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        for row in result['best'].get('quality_then_cost_top5', []):
            metrics = row['metrics']
            lines.append(
                f"| {config_name(row)} | "
                f"{metrics.get('recall_at_100', 0.0):.4f} | "
                f"{metrics.get('mrr_at_20', 0.0):.4f} | "
                f"{row['mean_candidate_docs']:.1f} | "
                f"{row['mean_exact_topk_overlap']:.4f} |"
            )
        lines.append('')

    lines.extend([
        '## Interpretation',
        '',
        'The important acceptance criterion is not exact parity with the full '
        'SAE ranking. This path is approximate by design. It is useful only '
        'if qrels quality stays close while candidate documents and postings '
        'touched fall enough to justify a native candidate-generator stage.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.sae_query_max_df_ratio <= 0.0:
        raise ValueError('--sae-query-max-df-ratio must be positive')

    active_dims = parse_int_list(args.active_dims)
    postings_per_dim = parse_int_list(args.postings_per_dim)
    incremental_penalties = parse_float_list(args.incremental_penalties)
    configs = expand_configs(
        strategies=args.strategies,
        active_dims=active_dims,
        postings_per_dim=postings_per_dim,
        incremental_penalties=incremental_penalties,
    )

    datasets: dict[str, Any] = {}
    for dataset in args.datasets:
        prepared = prepare_dataset(dataset=dataset, args=args)
        max_df = max(
            1,
            int(len(prepared.documents) * args.sae_query_max_df_ratio),
        )
        full_metrics = evaluate_rankings(
            prepared.full_rankings,
            prepared.qrels,
            ks=(20, args.top_k),
        )
        rows = [
            evaluate_config(
                prepared,
                config=config,
                max_df=max_df,
                top_k=args.top_k,
            )
            for config in configs
        ]
        datasets[dataset] = {
            'stats': {
                'documents': len(prepared.documents),
                'queries': len(prepared.query_latents),
                'qrels': sum(len(values) for values in prepared.qrels.values()),
                'dimensions': len(prepared.postings_by_dim),
            },
            'full_exact_metrics': full_metrics,
            'runs': rows,
            'best': best_rows(rows, top_k=args.top_k),
        }
        print(
            f'{dataset}: evaluated {len(rows)} configs over '
            f'{len(prepared.query_latents)} queries',
            flush=True,
        )

    payload = {
        'config': {
            'data_root': str(args.data_root),
            'run_name': args.run_name,
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'active_dims': active_dims,
            'postings_per_dim': postings_per_dim,
            'strategies': args.strategies,
            'incremental_penalties': incremental_penalties,
            'sae_query_max_df_ratio': args.sae_query_max_df_ratio,
            'max_queries': args.max_queries,
        },
        'datasets': datasets,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'candidate_budget_rerank.json', payload)
    render_markdown(
        payload,
        args.output_dir / 'candidate_budget_rerank_summary.md',
    )
    print(f'wrote {args.output_dir / "candidate_budget_rerank.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
