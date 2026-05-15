#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from benchmark_pg18_matrix import DEFAULT_DATASETS_DIR
from benchmark_pg18_quality_matrix import (
    average_precision_at,
    ndcg_at,
    precision_at,
    recall_at,
)
from research_sae_common import (
    EmbeddingRecord,
    TrainConfig,
    bm25_rankings,
    dense_rankings,
    encode_latents,
    ensure_dir,
    evaluate_rankings,
    latent_density_report,
    load_embedding_records,
    load_latent_records,
    load_sae_model,
    qrels_from_queries,
    records_to_matrix,
    train_topk_sae,
    write_embedding_records,
    write_json,
    write_jsonl,
    write_latent_records,
)
from research_sae_export_embeddings import (
    DEFAULT_SNOWFLAKE_MODEL,
    embed_texts,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


DEFAULT_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]
DEFAULT_OUTPUT = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_quality_matrix'
    / 'sae_quality_matrix.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run a sampled BEIR quality matrix for BM25+SAE research.',
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--datasets-dir', type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_OUTPUT.parent)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--embedding-model', default=DEFAULT_SNOWFLAKE_MODEL)
    parser.add_argument('--embedding-dim', type=int, default=768)
    parser.add_argument('--max-docs', type=int, default=2000)
    parser.add_argument('--max-queries', type=int, default=100)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--embedding-batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--rebuild-data', action='store_true')
    parser.add_argument('--rebuild-sae', action='store_true')
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_qrels(path: Path) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with path.open('r', encoding='utf-8') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        for row in reader:
            query_id = str(row.get('query-id') or row.get('query_id'))
            corpus_id = str(row.get('corpus-id') or row.get('corpus_id'))
            score = float(row.get('score') or 0.0)
            if score <= 0.0:
                continue
            qrels.setdefault(query_id, {})
            current = qrels[query_id].get(corpus_id)
            if current is None or score > current:
                qrels[query_id][corpus_id] = score
    return qrels


def combine_doc(row: dict[str, Any]) -> str:
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or '').strip()
    if title and text:
        return f'{title}\n{text}'
    return title or text


def select_queries(
    queries: Sequence[dict[str, Any]],
    qrels: dict[str, dict[str, float]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    selected = [
        query
        for query in queries
        if str(query.get('_id')) in qrels
    ]
    return selected[:limit]


def reservoir_sample(
    rows: Iterable[dict[str, Any]],
    *,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    seen = 0
    for row in rows:
        seen += 1
        if len(sample) < limit:
            sample.append(row)
            continue
        index = rng.randrange(seen)
        if index < limit:
            sample[index] = row
    return sample


def select_docs(
    corpus: Sequence[dict[str, Any]],
    required_ids: set[str],
    *,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    required_rows: list[dict[str, Any]] = []
    optional_rows: list[dict[str, Any]] = []
    for row in corpus:
        row_id = str(row.get('_id'))
        if row_id in required_ids:
            required_rows.append(row)
        else:
            optional_rows.append(row)
    target = max(limit, len(required_rows))
    sampled_optional = reservoir_sample(
        optional_rows,
        limit=max(0, target - len(required_rows)),
        seed=seed,
    )
    return required_rows + sampled_optional


def quality_metrics(
    rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    metric_sums = {
        'ndcg@10': 0.0,
        'map@100': 0.0,
        'recall@100': 0.0,
        'precision@10': 0.0,
    }
    metric_counts = {key: 0 for key in metric_sums}
    for query_id in query_ids:
        ranked_ids = [
            doc_id
            for doc_id, _ in rankings.get(query_id, [])
        ]
        qrel = qrels[query_id]
        values = {
            'ndcg@10': ndcg_at(ranked_ids, qrel, 10),
            'map@100': average_precision_at(ranked_ids, qrel, 100),
            'recall@100': recall_at(ranked_ids, qrel, 100),
            'precision@10': precision_at(ranked_ids, qrel, 10),
        }
        for key, value in values.items():
            if value is None:
                continue
            metric_sums[key] += value
            metric_counts[key] += 1
    return {
        'metrics': {
            key: (
                metric_sums[key] / metric_counts[key]
                if metric_counts[key]
                else None
            )
            for key in metric_sums
        },
        'metric_query_counts': metric_counts,
        'evaluated_queries': len(query_ids),
    }


def write_quality_qrels(
    path: Path,
    qrels: dict[str, dict[str, float]],
) -> None:
    write_json(path, qrels)


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


def prepare_dataset(
    *,
    dataset: str,
    dataset_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[EmbeddingRecord], list[EmbeddingRecord], dict[str, dict[str, float]]]:
    docs_path = output_dir / 'documents.jsonl'
    queries_path = output_dir / 'queries.jsonl'
    qrels_path = output_dir / 'quality_qrels.json'
    if (
        not args.rebuild_data
        and docs_path.exists()
        and queries_path.exists()
        and qrels_path.exists()
    ):
        return (
            load_embedding_records(docs_path),
            load_embedding_records(queries_path),
            load_quality_qrels(qrels_path),
        )

    corpus_path = dataset_dir / 'corpus.jsonl'
    queries_path_raw = dataset_dir / 'queries.jsonl'
    qrels_path_raw = dataset_dir / 'qrels' / 'test.tsv'
    if not corpus_path.exists():
        raise FileNotFoundError(f'Missing corpus for {dataset}: {corpus_path}')
    if not queries_path_raw.exists():
        raise FileNotFoundError(f'Missing queries for {dataset}: {queries_path_raw}')
    if not qrels_path_raw.exists():
        raise FileNotFoundError(f'Missing qrels for {dataset}: {qrels_path_raw}')

    corpus = load_jsonl(corpus_path)
    queries = load_jsonl(queries_path_raw)
    qrels = read_qrels(qrels_path_raw)
    selected_queries = select_queries(
        queries,
        qrels,
        limit=args.max_queries,
    )
    required_ids = {
        doc_id
        for query in selected_queries
        for doc_id in qrels[str(query['_id'])]
    }
    selected_docs = select_docs(
        corpus,
        required_ids,
        limit=args.max_docs,
        seed=args.seed,
    )
    selected_doc_ids = {str(row['_id']) for row in selected_docs}
    query_rows = []
    quality_qrels: dict[str, dict[str, float]] = {}
    for query in selected_queries:
        query_id = str(query['_id'])
        filtered = {
            doc_id: score
            for doc_id, score in qrels[query_id].items()
            if doc_id in selected_doc_ids
        }
        if not filtered:
            continue
        query_rows.append(query)
        quality_qrels[query_id] = filtered

    doc_texts = [combine_doc(row) for row in selected_docs]
    query_texts = [str(row.get('text') or '') for row in query_rows]
    print(
        f'[{dataset}] embedding docs={len(doc_texts)} '
        f'queries={len(query_texts)} dim={args.embedding_dim}',
        flush=True,
    )
    doc_vectors = embed_texts(
        doc_texts,
        model_name=args.embedding_model,
        batch_size=args.embedding_batch_size,
        query=False,
        output_dim=args.embedding_dim,
    )
    query_vectors = embed_texts(
        query_texts,
        model_name=args.embedding_model,
        batch_size=args.embedding_batch_size,
        query=True,
        output_dim=args.embedding_dim,
    )
    documents = [
        EmbeddingRecord(
            record_id=str(row['_id']),
            text=text,
            embedding=vector,
            metadata={'dataset': dataset},
        )
        for row, text, vector in zip(selected_docs, doc_texts, doc_vectors)
    ]
    queries_out = [
        EmbeddingRecord(
            record_id=str(row['_id']),
            text=text,
            embedding=vector,
            relevant_ids=sorted(quality_qrels[str(row['_id'])]),
            metadata={'dataset': dataset},
        )
        for row, text, vector in zip(query_rows, query_texts, query_vectors)
    ]

    ensure_dir(output_dir)
    write_embedding_records(docs_path, documents)
    write_embedding_records(output_dir / 'queries.jsonl', queries_out)
    write_quality_qrels(qrels_path, quality_qrels)
    write_jsonl(
        output_dir / 'qrels.jsonl',
        (
            {
                'query_id': query.record_id,
                'relevant_ids': query.relevant_ids or [],
            }
            for query in queries_out
        ),
    )
    write_json(
        output_dir / 'data_inventory.json',
        {
            'source': 'beir_official_sample',
            'dataset': dataset,
            'embedding_model': args.embedding_model,
            'embedding_dimensions': args.embedding_dim,
            'documents': len(documents),
            'queries': len(queries_out),
            'qrels': sum(len(qrel) for qrel in quality_qrels.values()),
            'max_docs': args.max_docs,
            'max_queries': args.max_queries,
            'seed': args.seed,
        },
    )
    return documents, queries_out, quality_qrels


def ensure_sae_latents(
    *,
    dataset_dir: Path,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    args: argparse.Namespace,
) -> tuple[Any, Any, dict[str, Any]]:
    run_dir = dataset_dir / f'sae_{args.latent_dims}_{args.active_dims}'
    doc_latents_path = run_dir / 'doc_latents.jsonl'
    query_latents_path = run_dir / 'query_latents.jsonl'
    density_path = run_dir / 'density.json'
    if (
        not args.rebuild_sae
        and doc_latents_path.exists()
        and query_latents_path.exists()
        and density_path.exists()
    ):
        return (
            load_latent_records(doc_latents_path),
            load_latent_records(query_latents_path),
            json.loads(density_path.read_text(encoding='utf-8')),
        )

    matrix = records_to_matrix(documents)
    config = TrainConfig(
        input_dim=int(matrix.shape[1]),
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
        normalize='l2',
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(
        f'training SAE latent={args.latent_dims} '
        f'active={args.active_dims} docs={len(documents)}',
        flush=True,
    )
    train_topk_sae(
        matrix,
        config,
        output_dir=run_dir / 'model',
        device=args.device,
    )
    model = load_sae_model(run_dir / 'model', device=args.device)
    doc_latents = encode_latents(
        documents,
        model,
        batch_size=args.batch_size,
        normalize='l2',
        device=args.device,
    )
    query_latents = encode_latents(
        queries,
        model,
        batch_size=args.batch_size,
        normalize='l2',
        device=args.device,
    )
    density = {
        'documents': latent_density_report(doc_latents),
        'queries': latent_density_report(query_latents),
    }
    ensure_dir(run_dir)
    write_latent_records(doc_latents_path, doc_latents)
    write_latent_records(query_latents_path, query_latents)
    write_json(density_path, density)
    return doc_latents, query_latents, density


def summarize_source(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    quality_qrels: dict[str, dict[str, float]],
    set_qrels: dict[str, set[str]],
    top_k: int,
) -> dict[str, Any]:
    output = quality_metrics(rankings, query_ids, quality_qrels)
    output['research_metrics'] = evaluate_rankings(
        rankings,
        set_qrels,
        ks=(20, top_k),
    )
    return output


def run_dataset(
    dataset: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    dataset_dir = args.datasets_dir / dataset
    output_dir = args.work_dir / dataset
    documents, queries, quality_qrels = prepare_dataset(
        dataset=dataset,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        args=args,
    )
    doc_latents, query_latents, density = ensure_sae_latents(
        dataset_dir=output_dir,
        documents=documents,
        queries=queries,
        args=args,
    )

    query_ids = [query.record_id for query in queries]
    set_qrels = qrels_from_queries(queries)
    dense = dense_rankings(documents, queries, top_k=args.top_k)
    bm25 = bm25_rankings(documents, queries, top_k=args.top_k)
    sae_postings, sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    postings = {}
    postings.update(bm25_postings)
    postings.update(sae_postings)
    unified = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=query_latents,
        postings=postings,
        combos=(('bm25', 'sae'),),
        weights={'bm25': args.bm25_weight, 'sae': args.sae_weight},
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']

    sources = {
        'dense': dense,
        'bm25': bm25,
        'sae': run_unified_sparse(
            documents=documents,
            queries=queries,
            query_latents=query_latents,
            postings=sae_postings,
            combos=(('sae',),),
            weights={'bm25': 0.0, 'sae': 1.0},
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
        )['sae'],
        'bm25_sae': unified,
    }
    result: dict[str, Any] = {
        'dataset': dataset,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(qrel) for qrel in quality_qrels.values()),
        },
        'sae': {
            'latent_dims': args.latent_dims,
            'active_dims': args.active_dims,
            'embedding_dim': args.embedding_dim,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'bm25_weight': args.bm25_weight,
            'sae_weight': args.sae_weight,
            'density': density,
            'bm25_index': bm25_stats,
            'sae_index': sae_stats,
        },
    }
    for name, rankings in sources.items():
        result[name] = summarize_source(
            rankings=rankings,
            query_ids=query_ids,
            quality_qrels=quality_qrels,
            set_qrels=set_qrels,
            top_k=args.top_k,
        )
    result['wall_time_s'] = time.perf_counter() - started
    return result


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Quality Matrix',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `datasets_dir`: `{payload['datasets_dir']}`",
        f"- `top_k`: `{payload['top_k']}`",
        '',
        '| Dataset | Docs | Queries | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['results'].items():
        stats = result['stats']
        for source in ['dense', 'bm25', 'sae', 'bm25_sae']:
            metrics = result[source]['metrics']
            research = result[source]['research_metrics']
            lines.append(
                '| '
                f'`{dataset}` | {stats["documents"]} | {stats["queries"]} | '
                f'`{source}` | {metrics["recall@100"]:.4f} | '
                f'{research["mrr_at_20"]:.4f} | '
                f'{metrics["ndcg@10"]:.4f} | {metrics["map@100"]:.4f} |'
            )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def mean_by_source(results: dict[str, Any], source: str, metric: str) -> float:
    values = [
        result[source]['metrics'][metric]
        for result in results.values()
        if source in result and result[source]['metrics'][metric] is not None
    ]
    return statistics.fmean(values) if values else float('nan')


def main() -> int:
    args = parse_args()
    ensure_dir(args.work_dir)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'datasets_dir': str(args.datasets_dir),
        'work_dir': str(args.work_dir),
        'top_k': args.top_k,
        'metrics': [
            'ndcg@10',
            'map@100',
            'recall@100',
            'precision@10',
            'mrr@20',
            'recall@20',
        ],
        'config': {
            'embedding_model': args.embedding_model,
            'embedding_dim': args.embedding_dim,
            'latent_dims': args.latent_dims,
            'active_dims': args.active_dims,
            'score_mode': args.score_mode,
            'bm25_weight': args.bm25_weight,
            'sae_weight': args.sae_weight,
            'max_docs': args.max_docs,
            'max_queries': args.max_queries,
            'epochs': args.epochs,
            'seed': args.seed,
        },
        'results': {},
    }
    for dataset in args.datasets:
        print(f'[{dataset}] start', flush=True)
        payload['results'][dataset] = run_dataset(dataset, args)
        write_json(args.output, payload)
        render_markdown(payload, args.output.with_suffix('.md'))

    payload['summary'] = {
        source: {
            'mean_recall@100': mean_by_source(
                payload['results'],
                source,
                'recall@100',
            ),
            'mean_ndcg@10': mean_by_source(
                payload['results'],
                source,
                'ndcg@10',
            ),
        }
        for source in ['dense', 'bm25', 'sae', 'bm25_sae']
    }
    write_json(args.output, payload)
    render_markdown(payload, args.output.with_suffix('.md'))
    print(f'wrote SAE quality matrix -> {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
