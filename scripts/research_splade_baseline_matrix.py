#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from sentence_transformers import SparseEncoder

from research_sae_bm25_sae_matrix_report import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    load_quality_qrels,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    ensure_dir,
    load_embedding_records,
    load_latent_records,
    tokenize,
    write_json,
    write_latent_records,
)
from research_sae_phase5_gap_exploration import (
    ScoreMap,
    metrics_row,
    rank_from_sources,
    sae_score_map,
)
from research_sae_unified_sparse_eval import (
    Postings,
    build_bm25_postings_for_mode,
    build_sae_postings,
)


DEFAULT_OUTPUT_DIR = Path('results') / 'sae' / 'phase5' / 'splade-baseline'
DEFAULT_SPLADE_MODEL = 'naver/splade_v2_distil'
Ranking = list[tuple[str, float]]
Rankings = dict[str, Ranking]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run an offline SPLADE baseline matrix before SQL work.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--model-name', default=DEFAULT_SPLADE_MODEL)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-active-dims', type=int, default=128)
    parser.add_argument('--query-active-dims', type=int, default=64)
    parser.add_argument('--encode-batch-size', type=int, default=16)
    parser.add_argument('--device', default=None)
    parser.add_argument('--rebuild-encodings', action='store_true')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--splade-weight', type=float, default=1.0)
    parser.add_argument(
        '--score-mode',
        choices=('normalized', 'fixed_saturation'),
        default='normalized',
    )
    return parser.parse_args()


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[min(len(ordered) - 1, max(0, index))]


def sparse_tensor_to_latents(
    tensor: torch.Tensor,
    records: Sequence[EmbeddingRecord],
    *,
    offset: int,
) -> list[LatentRecord]:
    if not tensor.is_sparse:
        tensor = tensor.to_sparse()
    tensor = tensor.coalesce().cpu()
    indices = tensor.indices()
    values = tensor.values()
    rows: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for position in range(values.numel()):
        row_index = int(indices[0, position])
        dim = int(indices[1, position])
        weight = float(values[position])
        if weight > 0.0:
            rows[row_index].append((dim, weight))

    latents: list[LatentRecord] = []
    for local_index, record in enumerate(records):
        pairs = sorted(rows.get(local_index, []), key=lambda item: item[0])
        weights = [weight for _, weight in pairs]
        norm = sum(weight * weight for weight in weights) ** 0.5
        latents.append(
            LatentRecord(
                record_id=record.record_id,
                dimensions=[dim for dim, _ in pairs],
                weights=weights,
                norm=norm,
                metadata={
                    'source': 'splade',
                    'row_offset': offset + local_index,
                },
            )
        )
    return latents


def encode_records(
    *,
    model: SparseEncoder,
    records: Sequence[EmbeddingRecord],
    output_path: Path,
    is_query: bool,
    max_active_dims: int,
    batch_size: int,
    device: str | None,
    rebuild: bool,
) -> tuple[list[LatentRecord], dict[str, Any]]:
    if output_path.exists() and not rebuild:
        return load_latent_records(output_path), {
            'path': str(output_path),
            'cached': True,
            'elapsed_seconds': 0.0,
        }

    ensure_dir(output_path.parent)
    started = time.perf_counter()
    latents: list[LatentRecord] = []
    for offset in range(0, len(records), batch_size):
        batch = list(records[offset:offset + batch_size])
        texts = [record.text for record in batch]
        if is_query:
            tensor = model.encode_query(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                save_to_cpu=True,
                device=device,
                max_active_dims=max_active_dims,
            )
        else:
            tensor = model.encode_document(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                save_to_cpu=True,
                device=device,
                max_active_dims=max_active_dims,
            )
        latents.extend(
            sparse_tensor_to_latents(
                tensor,
                batch,
                offset=offset,
            )
        )
    write_latent_records(output_path, latents)
    return latents, {
        'path': str(output_path),
        'cached': False,
        'elapsed_seconds': time.perf_counter() - started,
    }


def build_sparse_postings(
    latents: Sequence[LatentRecord],
    *,
    source: str,
) -> tuple[Postings, dict[str, Any]]:
    postings: Postings = defaultdict(list)
    active_counts: list[int] = []
    for doc_index, latent in enumerate(latents):
        active_counts.append(len(latent.dimensions))
        for dim, weight in zip(latent.dimensions, latent.weights):
            if weight > 0.0:
                postings[(source, str(dim))].append((doc_index, weight))
    posting_count = sum(len(rows) for rows in postings.values())
    return dict(postings), {
        'source': source,
        'dimensions': len(postings),
        'postings': posting_count,
        'active_dims_mean': mean(active_counts),
        'active_dims_p95': percentile(active_counts, 95.0),
    }


def bm25_score_map(
    *,
    query: EmbeddingRecord,
    postings: Postings,
) -> ScoreMap:
    scores: ScoreMap = {}
    for term in set(tokenize(query.text)):
        for doc_index, impact in postings.get(('bm25', term), []):
            scores[doc_index] = scores.get(doc_index, 0.0) + impact
    return scores


def sparse_score_map(
    *,
    query_latent: LatentRecord,
    postings: Postings,
    source: str,
) -> ScoreMap:
    scores: ScoreMap = {}
    for dim, query_weight in zip(
        query_latent.dimensions,
        query_latent.weights,
    ):
        for doc_index, impact in postings.get((source, str(dim)), []):
            scores[doc_index] = (
                scores.get(doc_index, 0.0) + query_weight * impact
            )
    return scores


def estimate_taus(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    query_sae: dict[str, LatentRecord],
    query_splade: dict[str, LatentRecord],
    bm25_postings: Postings,
    sae_postings: Postings,
    splade_postings: Postings,
    top_k: int,
) -> dict[str, float]:
    samples: dict[str, list[float]] = defaultdict(list)
    for query in queries:
        maps = {
            'bm25': bm25_score_map(query=query, postings=bm25_postings),
            'sae': sae_score_map(
                query_latent=query_sae[query.record_id],
                postings=sae_postings,
            ),
            'splade': sparse_score_map(
                query_latent=query_splade[query.record_id],
                postings=splade_postings,
                source='splade',
            ),
        }
        for source, score_map in maps.items():
            values = sorted(score_map.values(), reverse=True)[:top_k]
            samples[source].extend(value for value in values if value > 0.0)
    return {
        source: percentile(values, 75.0) or 1.0
        for source, values in samples.items()
    }


def run_rankings(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    query_sae: dict[str, LatentRecord],
    query_splade: dict[str, LatentRecord],
    bm25_postings: Postings,
    sae_postings: Postings,
    splade_postings: Postings,
    source_names: Sequence[str],
    weights: dict[str, float],
    score_mode: str,
    taus: dict[str, float],
    top_k: int,
) -> tuple[Rankings, dict[str, Any]]:
    doc_ids = [record.record_id for record in documents]
    rankings: Rankings = {}
    timings: list[float] = []
    splade_touched: list[int] = []
    for query in queries:
        started = time.perf_counter()
        maps = {
            'bm25': bm25_score_map(query=query, postings=bm25_postings),
            'sae': sae_score_map(
                query_latent=query_sae[query.record_id],
                postings=sae_postings,
            ),
            'splade': sparse_score_map(
                query_latent=query_splade[query.record_id],
                postings=splade_postings,
                source='splade',
            ),
        }
        if 'splade' in source_names:
            splade_touched.append(
                sum(
                    len(splade_postings.get(('splade', str(dim)), []))
                    for dim in query_splade[query.record_id].dimensions
                )
            )
        selected = {source: maps[source] for source in source_names}
        rankings[query.record_id] = rank_from_sources(
            doc_ids=doc_ids,
            source_maps=selected,
            weights=weights,
            mode=score_mode,
            taus=taus,
            top_k=top_k,
        )
        timings.append((time.perf_counter() - started) * 1000.0)
    return rankings, {
        'mean_ms': mean(timings),
        'median_ms': statistics.median(timings) if timings else 0.0,
        'splade_postings_touched_mean': mean(splade_touched),
    }


def evaluate_run(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
    rankings: Rankings,
    top_k: int,
) -> dict[str, Any]:
    dummy_bundle = type(
        'Bundle',
        (),
        {
            'queries': queries,
            'quality_qrels': quality_qrels,
        },
    )
    return metrics_row(dummy_bundle, rankings, top_k)


def run_dataset(
    *,
    dataset: str,
    model: SparseEncoder,
    args: argparse.Namespace,
) -> dict[str, Any]:
    dataset_dir = args.data_root / dataset
    run_dir = dataset_dir / args.run_name
    encoded_dir = args.output_dir / 'encoded' / dataset
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_sae = load_latent_records(run_dir / 'doc_latents.jsonl')
    query_sae = load_latent_records(run_dir / 'query_latents.jsonl')
    quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    query_sae_by_id = {row.record_id: row for row in query_sae}

    doc_splade, doc_encode = encode_records(
        model=model,
        records=documents,
        output_path=encoded_dir / (
            f'doc_splade_top{args.doc_active_dims}.jsonl'
        ),
        is_query=False,
        max_active_dims=args.doc_active_dims,
        batch_size=args.encode_batch_size,
        device=args.device,
        rebuild=args.rebuild_encodings,
    )
    query_splade, query_encode = encode_records(
        model=model,
        records=queries,
        output_path=encoded_dir / (
            f'query_splade_top{args.query_active_dims}.jsonl'
        ),
        is_query=True,
        max_active_dims=args.query_active_dims,
        batch_size=args.encode_batch_size,
        device=args.device,
        rebuild=args.rebuild_encodings,
    )
    query_splade_by_id = {row.record_id: row for row in query_splade}

    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode='plain',
        k1=1.2,
        b=0.75,
    )
    sae_postings, sae_stats = build_sae_postings(
        doc_sae,
        score_mode='normalized_idf_dot',
    )
    splade_postings, splade_stats = build_sparse_postings(
        doc_splade,
        source='splade',
    )
    taus = estimate_taus(
        documents=documents,
        queries=queries,
        query_sae=query_sae_by_id,
        query_splade=query_splade_by_id,
        bm25_postings=bm25_postings,
        sae_postings=sae_postings,
        splade_postings=splade_postings,
        top_k=args.top_k,
    )

    configs = {
        'bm25': (
            ('bm25',),
            {'bm25': args.bm25_weight},
        ),
        'bm25_sae': (
            ('bm25', 'sae'),
            {'bm25': args.bm25_weight, 'sae': args.sae_weight},
        ),
        'splade': (
            ('splade',),
            {'splade': args.splade_weight},
        ),
        'bm25_splade': (
            ('bm25', 'splade'),
            {'bm25': args.bm25_weight, 'splade': args.splade_weight},
        ),
        'bm25_sae_splade': (
            ('bm25', 'sae', 'splade'),
            {
                'bm25': args.bm25_weight,
                'sae': args.sae_weight,
                'splade': args.splade_weight,
            },
        ),
    }
    runs: dict[str, Any] = {}
    for name, (sources, weights) in configs.items():
        rankings, perf = run_rankings(
            documents=documents,
            queries=queries,
            query_sae=query_sae_by_id,
            query_splade=query_splade_by_id,
            bm25_postings=bm25_postings,
            sae_postings=sae_postings,
            splade_postings=splade_postings,
            source_names=sources,
            weights=weights,
            score_mode=args.score_mode,
            taus=taus,
            top_k=args.top_k,
        )
        runs[name] = {
            'metrics': evaluate_run(
                documents=documents,
                queries=queries,
                quality_qrels=quality_qrels,
                rankings=rankings,
                top_k=args.top_k,
            ),
            'performance': perf,
        }

    return {
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(row) for row in quality_qrels.values()),
        },
        'encoding': {
            'documents': doc_encode,
            'queries': query_encode,
        },
        'index': {
            'bm25': bm25_stats,
            'sae': sae_stats,
            'splade': splade_stats,
        },
        'taus': taus,
        'runs': runs,
    }


def aggregate(results: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    sources = [
        'bm25',
        'bm25_sae',
        'splade',
        'bm25_splade',
        'bm25_sae_splade',
    ]
    metrics = [
        'recall_at_20',
        'recall_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'map_at_100',
    ]
    for source in sources:
        summary[source] = {}
        for metric in metrics:
            summary[source][metric] = mean([
                row['runs'][source]['metrics'][metric]
                for row in results.values()
            ])
        summary[source]['mean_ms'] = mean([
            row['runs'][source]['performance']['mean_ms']
            for row in results.values()
        ])
    return summary


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    sources = [
        'bm25',
        'bm25_sae',
        'splade',
        'bm25_splade',
        'bm25_sae_splade',
    ]
    lines = [
        '# SPLADE Baseline Matrix Report',
        '',
        '## Configuration',
        '',
        f"- `model_name`: `{payload['config']['model_name']}`",
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `score_mode`: `{payload['config']['score_mode']}`",
        f"- `doc_active_dims`: `{payload['config']['doc_active_dims']}`",
        f"- `query_active_dims`: `{payload['config']['query_active_dims']}`",
        '',
        '## Mean Quality And Query Cost',
        '',
        '| Source | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Mean ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in sources:
        row = payload['summary'][source]
        lines.append(
            f"| `{source}` | {row['recall_at_20']:.4f} | "
            f"{row['recall_at_100']:.4f} | {row['mrr_at_20']:.4f} | "
            f"{row['ndcg_at_10']:.4f} | {row['map_at_100']:.4f} | "
            f"{row['mean_ms']:.4f} |"
        )
    lines.extend([
        '',
        '## Per-Dataset SPLADE Index Stats',
        '',
        '| Dataset | SPLADE dims | SPLADE postings | Doc active mean | Query encode cached |',
        '| --- | ---: | ---: | ---: | --- |',
    ])
    for dataset, row in payload['results'].items():
        stats = row['index']['splade']
        query_cached = row['encoding']['queries']['cached']
        lines.append(
            f"| `{dataset}` | {stats['dimensions']} | "
            f"{stats['postings']} | {stats['active_dims_mean']:.2f} | "
            f"`{query_cached}` |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- This report is intentionally offline-only. SPLADE should enter SQL '
        'only if this matrix shows useful quality/cost behavior.',
        '- SPLADE dimensions are tokenizer vocabulary ids, so they fit the '
        'same generic sparse-impact representation as BM25 and SAE.',
        '- Query encoder cost is not included in `Mean ms`; encoding time is '
        'reported separately because production deployment can cache document '
        'encodings but must pay query encoding online.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = SparseEncoder(args.model_name)
    payload: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'run_name': args.run_name,
            'model_name': args.model_name,
            'top_k': args.top_k,
            'doc_active_dims': args.doc_active_dims,
            'query_active_dims': args.query_active_dims,
            'encode_batch_size': args.encode_batch_size,
            'device': args.device,
            'score_mode': args.score_mode,
            'bm25_weight': args.bm25_weight,
            'sae_weight': args.sae_weight,
            'splade_weight': args.splade_weight,
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] SPLADE baseline start', flush=True)
        payload['results'][dataset] = run_dataset(
            dataset=dataset,
            model=model,
            args=args,
        )
        payload['summary'] = aggregate(payload['results'])
        json_path = args.output_dir / (
            f'splade_baseline_matrix_{args.score_mode}.json'
        )
        summary_path = args.output_dir / f'summary_{args.score_mode}.md'
        write_json(json_path, payload)
        render_markdown(payload, summary_path)
        write_json(args.output_dir / 'splade_baseline_matrix.json', payload)
        render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote SPLADE baseline matrix -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
