#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from benchmark_sae_quality_matrix import quality_metrics
from research_sae_candidate_budget_rerank import (
    build_doc_indices_by_dim,
    build_postings_by_dim,
    generate_candidates,
    select_terms,
)
from research_sae_block_max_sim import (
    doc_impacts,
    exact_scores,
    latent_df,
    query_terms,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    bm25_rankings,
    evaluate_rankings,
    load_embedding_records,
    load_latent_records,
    qrels_from_queries,
    write_json,
)
from research_sae_packed_microblock_benchmark import dataset_paths
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


DEFAULT_DATASETS = [
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
]


@dataclass(frozen=True)
class CandidateConfig:
    active_dims: int
    postings_per_dim: int
    bm25_candidate_k: int

    @property
    def name(self) -> str:
        return (
            f'd{self.active_dims}_p{self.postings_per_dim}'
            f'_bm25{self.bm25_candidate_k}'
        )


@dataclass(frozen=True)
class PreparedDataset:
    dataset: str
    documents: list[EmbeddingRecord]
    queries: list[EmbeddingRecord]
    doc_latents: list[LatentRecord]
    query_latents: list[LatentRecord]
    quality_qrels: dict[str, dict[str, float]]
    bm25_full: dict[str, list[tuple[str, float]]]
    exact_bm25_sae: dict[str, list[tuple[str, float]]]
    impacts: list[dict[int, float]]
    df: dict[int, int]
    postings_by_dim: dict[int, list[tuple[float, int]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate BM25 candidate rows unioned with SAE atom candidate rows '
            'and reranked by the same normalized BM25+SAE score surface.'
        ),
    )
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-mode', default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=0.75)
    parser.add_argument('--active-dims', default='16,32')
    parser.add_argument('--postings-per-dim', default='64,128')
    parser.add_argument('--bm25-candidate-k', default='0,50,100,200,300')
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part) for part in value.split(',') if part.strip()]
    if not rows or any(row < 0 for row in rows):
        raise ValueError('expected comma-separated integers >= 0')
    return rows


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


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
    doc_latents = load_latent_records(paths['doc_latents'])
    query_latents = load_latent_records(paths['query_latents'])
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
        allowed = {query.record_id for query in queries}
        query_latents = [
            row for row in query_latents if row.record_id in allowed
        ]

    quality_qrels = load_quality_qrels(
        args.data_root / dataset / 'quality_qrels.json',
    )
    bm25_full = bm25_rankings(
        documents,
        queries,
        top_k=len(documents),
    )
    bm25_postings, _bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, _sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)
    exact_bm25_sae = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights={'bm25': args.bm25_weight, 'sae': args.sae_weight},
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']

    impacts = doc_impacts(doc_latents, score_mode=args.score_mode)
    return PreparedDataset(
        dataset=dataset,
        documents=documents,
        queries=queries,
        doc_latents=doc_latents,
        query_latents=query_latents,
        quality_qrels=quality_qrels,
        bm25_full=bm25_full,
        exact_bm25_sae=exact_bm25_sae,
        impacts=impacts,
        df=latent_df(doc_latents),
        postings_by_dim=build_postings_by_dim(
            impacts=impacts,
            documents=documents,
        ),
    )


def id_to_index(documents: Sequence[EmbeddingRecord]) -> dict[str, int]:
    return {row.record_id: index for index, row in enumerate(documents)}


def score_candidates(
    *,
    prepared: PreparedDataset,
    query: EmbeddingRecord,
    query_latent: LatentRecord,
    candidates: set[int],
    weights: dict[str, float],
    top_k: int,
) -> list[tuple[str, float]]:
    bm25_scores = {
        doc_id: score
        for doc_id, score in prepared.bm25_full.get(query.record_id, [])
    }
    sae_scores = exact_scores(
        query_terms(
            query_latent,
            df=prepared.df,
            max_df=len(prepared.documents),
            active_dims=0,
        ),
        prepared.impacts,
    )
    max_bm25 = max(bm25_scores.values(), default=0.0)
    max_sae = max(sae_scores.values(), default=0.0)
    doc_ids = [row.record_id for row in prepared.documents]
    rows: list[tuple[str, float]] = []
    for doc_index in candidates:
        score = 0.0
        if max_bm25 > 0.0:
            score += (
                weights['bm25']
                * bm25_scores.get(doc_ids[doc_index], 0.0)
                / max_bm25
            )
        if max_sae > 0.0:
            score += (
                weights['sae']
                * sae_scores.get(doc_index, 0.0)
                / max_sae
            )
        if score > 0.0:
            rows.append((doc_ids[doc_index], score))
    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows[:top_k]


def evaluate_config(
    *,
    prepared: PreparedDataset,
    config: CandidateConfig,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_index_by_id = id_to_index(prepared.documents)
    query_latents = {row.record_id: row for row in prepared.query_latents}
    doc_indices_by_dim = build_doc_indices_by_dim(
        postings_by_dim=prepared.postings_by_dim,
        postings_per_dim=config.postings_per_dim,
    )
    max_df = max(
        1,
        int(len(prepared.documents) * args.sae_query_max_df_ratio),
    )
    rankings: dict[str, list[tuple[str, float]]] = {}
    traces: list[dict[str, float]] = []
    started = time.perf_counter()
    for query in prepared.queries:
        query_latent = query_latents.get(query.record_id)
        if query_latent is None:
            continue
        full_terms = query_terms(
            query_latent,
            df=prepared.df,
            max_df=max_df,
            active_dims=0,
        )
        selected_terms = select_terms(
            full_terms,
            strategy='top_weight',
            active_dims=config.active_dims,
            postings_per_dim=config.postings_per_dim,
            incremental_penalty=0.0,
            doc_indices_by_dim=doc_indices_by_dim,
            df=prepared.df,
            doc_count=len(prepared.documents),
        )
        sae_candidates, sae_postings = generate_candidates(
            selected_terms,
            doc_indices_by_dim=doc_indices_by_dim,
        )
        bm25_candidates = {
            doc_index_by_id[doc_id]
            for doc_id, _score in prepared.bm25_full.get(query.record_id, [])[
                : config.bm25_candidate_k
            ]
            if doc_id in doc_index_by_id
        }
        candidates = set(sae_candidates)
        candidates.update(bm25_candidates)
        rankings[query.record_id] = score_candidates(
            prepared=prepared,
            query=query,
            query_latent=query_latent,
            candidates=candidates,
            weights={'bm25': args.bm25_weight, 'sae': args.sae_weight},
            top_k=args.top_k,
        )
        traces.append(
            {
                'candidate_docs': float(len(candidates)),
                'sae_candidate_docs': float(len(sae_candidates)),
                'bm25_candidate_docs': float(len(bm25_candidates)),
                'sae_postings_touched': float(sae_postings),
            }
        )
    elapsed = time.perf_counter() - started
    query_ids = [query.record_id for query in prepared.queries]
    quality = quality_metrics(
        rankings,
        query_ids,
        prepared.quality_qrels,
    )['metrics']
    research = evaluate_rankings(
        rankings,
        qrels_from_queries(prepared.queries),
        ks=(20, args.top_k),
    )

    def mean(key: str) -> float:
        values = [row[key] for row in traces]
        return statistics.fmean(values) if values else 0.0

    return {
        'config': {
            'active_dims': config.active_dims,
            'postings_per_dim': config.postings_per_dim,
            'bm25_candidate_k': config.bm25_candidate_k,
        },
        'metrics': quality,
        'research_metrics': research,
        'elapsed_seconds': elapsed,
        'mean_query_ms': elapsed / max(1, len(traces)) * 1000.0,
        'mean_candidate_docs': mean('candidate_docs'),
        'mean_sae_candidate_docs': mean('sae_candidate_docs'),
        'mean_bm25_candidate_docs': mean('bm25_candidate_docs'),
        'mean_sae_postings_touched': mean('sae_postings_touched'),
    }


def exact_metrics(
    prepared: PreparedDataset,
    *,
    top_k: int,
) -> dict[str, Any]:
    query_ids = [query.record_id for query in prepared.queries]
    quality = quality_metrics(
        prepared.exact_bm25_sae,
        query_ids,
        prepared.quality_qrels,
    )['metrics']
    research = evaluate_rankings(
        prepared.exact_bm25_sae,
        qrels_from_queries(prepared.queries),
        ks=(20, top_k),
    )
    return {
        'metrics': quality,
        'research_metrics': research,
    }


def metric(row: dict[str, Any], key: str) -> float:
    if key == 'mrr@20':
        return float(row['research_metrics'].get('mrr_at_20') or 0.0)
    return float(row['metrics'].get(key) or 0.0)


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[float]]] = {}
    for result in payload['datasets'].values():
        for row in result['runs']:
            config = row['config']
            name = (
                f"d{config['active_dims']}_p{config['postings_per_dim']}"
                f"_bm25{config['bm25_candidate_k']}"
            )
            bucket = buckets.setdefault(
                name,
                {
                    'recall@100': [],
                    'mrr@20': [],
                    'ndcg@10': [],
                    'map@100': [],
                    'candidate_docs': [],
                    'sae_postings': [],
                    'query_ms': [],
                },
            )
            bucket['recall@100'].append(metric(row, 'recall@100'))
            bucket['mrr@20'].append(metric(row, 'mrr@20'))
            bucket['ndcg@10'].append(metric(row, 'ndcg@10'))
            bucket['map@100'].append(metric(row, 'map@100'))
            bucket['candidate_docs'].append(row['mean_candidate_docs'])
            bucket['sae_postings'].append(row['mean_sae_postings_touched'])
            bucket['query_ms'].append(row['mean_query_ms'])

    rows = []
    for name, bucket in buckets.items():
        rows.append(
            {
                'config': name,
                **{
                    key: statistics.fmean(values)
                    for key, values in bucket.items()
                },
            }
        )
    rows.sort(
        key=lambda row: (
            -row['recall@100'],
            -row['mrr@20'],
            row['candidate_docs'],
        )
    )
    return {'macro_runs': rows}


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    macro = payload['summary']['macro_runs']
    exact_rows = [result['exact'] for result in payload['datasets'].values()]
    exact = {
        key: statistics.fmean(metric(row, key) for row in exact_rows)
        for key in ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
    }
    lines = [
        '# BM25+SAE Candidate Union Evaluation',
        '',
        '## Scope',
        '',
        (
            'This experiment unions bounded BM25 lexical candidates with '
            'bounded SAE atom candidates, then reranks the union with the '
            'same normalized BM25+SAE score surface used by the text-to-atoms '
            'quality matrix.'
        ),
        '',
        'The goal is to test whether BM25 token evidence fills misses from '
        'the SAE-only candidate path without opening too many extra rows.',
        '',
        '## Exact BM25+SAE Reference',
        '',
        '| Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: |',
        (
            f"| {exact['recall@100']:.4f} | {exact['mrr@20']:.4f} | "
            f"{exact['ndcg@10']:.4f} | {exact['map@100']:.4f} |"
        ),
        '',
        '## Macro Candidate Rows',
        '',
        '| Config | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | '
        'Candidates | SAE postings | Query ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in macro:
        lines.append(
            f"| `{row['config']}` | {row['recall@100']:.4f} | "
            f"{row['mrr@20']:.4f} | {row['ndcg@10']:.4f} | "
            f"{row['map@100']:.4f} | {row['candidate_docs']:.1f} | "
            f"{row['sae_postings']:.1f} | {row['query_ms']:.3f} |"
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    configs = [
        CandidateConfig(
            active_dims=active_dims,
            postings_per_dim=postings_per_dim,
            bm25_candidate_k=bm25_candidate_k,
        )
        for active_dims in parse_int_csv(args.active_dims)
        for postings_per_dim in parse_int_csv(args.postings_per_dim)
        for bm25_candidate_k in parse_int_csv(args.bm25_candidate_k)
    ]
    datasets: dict[str, Any] = {}
    for dataset in args.datasets:
        prepared = prepare_dataset(dataset=dataset, args=args)
        rows = [
            evaluate_config(prepared=prepared, config=config, args=args)
            for config in configs
        ]
        datasets[dataset] = {
            'exact': exact_metrics(prepared, top_k=args.top_k),
            'runs': rows,
            'stats': {
                'documents': len(prepared.documents),
                'queries': len(prepared.queries),
            },
        }
        print(
            f'{dataset}: evaluated {len(rows)} configs over '
            f'{len(prepared.queries)} queries',
            flush=True,
        )

    payload = {
        'config': {
            'data_root': str(args.data_root),
            'run_name': args.run_name,
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'bm25_weight': args.bm25_weight,
            'sae_weight': args.sae_weight,
            'active_dims': parse_int_csv(args.active_dims),
            'postings_per_dim': parse_int_csv(args.postings_per_dim),
            'bm25_candidate_k': parse_int_csv(args.bm25_candidate_k),
        },
        'datasets': datasets,
    }
    payload['summary'] = summarize(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'bm25_sae_candidate_union.json', payload)
    render_markdown(
        payload,
        args.output_dir / 'bm25_sae_candidate_union_summary.md',
    )
    output_path = args.output_dir / 'bm25_sae_candidate_union.json'
    print(f'wrote {output_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
