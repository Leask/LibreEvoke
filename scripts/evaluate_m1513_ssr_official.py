#!/usr/bin/env python3
"""Evaluate M1513 SSR checkpoints on complete official BEIR corpora."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


QUALITY_METRICS = ('ndcg@10', 'map@100', 'recall@100', 'mrr@20')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ssr-root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--encode-batch-size', type=int, default=16)
    parser.add_argument('--coarse-k', type=int, default=4)
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def parse_checkpoints(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        label, separator, raw_path = value.partition('=')
        if not separator or not label or not raw_path:
            raise ValueError(f'checkpoint must be label=path: {value!r}')
        if label in result:
            raise ValueError(f'duplicate checkpoint label: {label}')
        result[label] = Path(raw_path)
    return result


def active_latents(sparse) -> set[int]:
    return {
        int(value)
        for value in sparse.indices.reshape(-1)
        if int(value) >= 0
    }


def posting_cost_metrics(
    queries,
    documents,
    n_latents: int,
    query_ids: list[str],
    relevant_docs: dict[str, set[str]],
    document_ids: list[str],
) -> dict[str, float | int]:
    posting_counts = np.zeros(n_latents, dtype=np.int64)
    document_frequency = np.zeros(n_latents, dtype=np.int64)
    feature_documents: dict[int, set[int]] = defaultdict(set)
    document_active_counts: list[int] = []
    total_postings = 0

    for document_index, sparse in enumerate(documents):
        flat = sparse.indices.reshape(-1)
        valid = flat[flat >= 0].astype(np.int64, copy=False)
        total_postings += int(valid.size)
        if valid.size:
            posting_counts += np.bincount(valid, minlength=n_latents)
        unique = set(int(value) for value in np.unique(valid))
        document_active_counts.append(len(unique))
        for feature in unique:
            document_frequency[feature] += 1
            feature_documents[feature].add(document_index)

    touched_postings: list[int] = []
    touched_documents: list[int] = []
    query_active_counts: list[int] = []
    candidate_recall: list[float] = []
    for query_id, query in zip(query_ids, queries):
        features = active_latents(query)
        query_active_counts.append(len(features))
        touched_postings.append(
            sum(int(posting_counts[feature]) for feature in features)
        )
        documents_seen: set[int] = set()
        for feature in features:
            documents_seen.update(feature_documents.get(feature, ()))
        touched_documents.append(len(documents_seen))
        touched_ids = {document_ids[index] for index in documents_seen}
        positives = relevant_docs.get(query_id, set())
        candidate_recall.append(
            len(touched_ids & positives) / len(positives)
            if positives
            else 0.0
        )

    active_features = int(np.count_nonzero(posting_counts))
    head_count = max(1, math.ceil(n_latents * 0.01))
    head_postings = int(np.sort(posting_counts)[-head_count:].sum())
    n_documents = len(documents)
    return {
        'documents': n_documents,
        'queries': len(queries),
        'n_latents': n_latents,
        'active_features': active_features,
        'unused_feature_ratio': 1.0 - active_features / n_latents,
        'total_postings': total_postings,
        'estimated_packed_posting_bytes': total_postings * 8,
        'mean_postings_per_document': total_postings / max(n_documents, 1),
        'mean_active_features_per_document': statistics.fmean(
            document_active_counts
        ),
        'mean_active_features_per_query': statistics.fmean(
            query_active_counts
        ),
        'max_df_ratio': float(document_frequency.max())
        / max(n_documents, 1),
        'head_1pct_posting_share': head_postings / max(total_postings, 1),
        'mean_touched_postings_per_query': statistics.fmean(
            touched_postings
        ),
        'mean_touched_documents_per_query': statistics.fmean(
            touched_documents
        ),
        'mean_touched_document_ratio': statistics.fmean(
            touched_documents
        )
        / max(n_documents, 1),
        'candidate_upper_bound': statistics.fmean(candidate_recall),
    }


def evaluate_dataset(
    model,
    data_root: Path,
    slug: str,
    device: str,
    encode_batch_size: int,
    coarse_k: int,
    top_k: int,
) -> dict:
    import torch

    from ssr.retrieval.exact_retriever import ExactSparseMaxSimRetriever
    from ssr.retrieval.metrics import (
        RetrievalMetrics,
        compute_retrieval_metrics,
    )
    from ssr.retrieval.mteb_io import load_mteb_split
    from ssr.retrieval.retriever import RetrieverConfig
    from ssr.retrieval.sparse_repr import prune_sparse_rows

    split = load_mteb_split(data_root, slug, 'test')
    n_latents = int(model.sae_module.n_latents)
    retriever = ExactSparseMaxSimRetriever(
        RetrieverConfig(
            mode='exact',
            final_topk=int(model.sae_module.topk),
            encode_batch_size=encode_batch_size,
            use_index_first=True,
            index_then_gpu=False,
            score_backend='index',
        )
    )
    query_sparse = retriever.encode_queries(
        model,
        split.query_texts,
        n_latents=n_latents,
        device=device,
        show_progress=True,
    )
    document_sparse = retriever.encode_corpus(
        model,
        split.corpus_texts,
        n_latents=n_latents,
        device=device,
        show_progress=True,
    )
    ranked = retriever.retrieve(
        queries=query_sparse,
        corpus=document_sparse,
        corpus_ids=split.corpus_ids,
        top_k=top_k,
        score_device='index',
        show_progress=True,
    )
    metrics = compute_retrieval_metrics(
        query_ids=split.query_ids,
        ranked_results=ranked,
        relevant_docs=split.relevant_docs,
        metrics=RetrievalMetrics(
            accuracy_at_k=(),
            precision_recall_at_k=(100,),
            mrr_at_k=(20,),
            ndcg_at_k=(10,),
            map_at_k=(100,),
        ),
    )
    timing = (
        retriever.last_retrieval_timing.as_dict()
        if retriever.last_retrieval_timing is not None
        else {}
    )
    exact_cost = posting_cost_metrics(
        query_sparse,
        document_sparse,
        n_latents,
        split.query_ids,
        split.relevant_docs,
        split.corpus_ids,
    )
    coarse_cost = posting_cost_metrics(
        [prune_sparse_rows(query, coarse_k) for query in query_sparse],
        [
            prune_sparse_rows(document, coarse_k)
            for document in document_sparse
        ],
        n_latents,
        split.query_ids,
        split.relevant_docs,
        split.corpus_ids,
    )
    del query_sparse, document_sparse, ranked
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        'dataset': slug,
        'is_full_corpus': True,
        'quality_exact_k32': metrics,
        'retrieval_timing': timing,
        'cost_exact_k32': exact_cost,
        f'cost_coarse_k{coarse_k}': coarse_cost,
    }


def evaluate_checkpoint(
    label: str,
    path: Path,
    data_root: Path,
    datasets: list[str],
    device: str,
    encode_batch_size: int,
    coarse_k: int,
    top_k: int,
) -> dict:
    import torch

    from ssr.model import SSR

    model = SSR(model_name_or_path=str(path), device=device)
    model.eval()
    n_latents = int(model.sae_module.n_latents)
    model_topk = int(model.sae_module.topk)
    if n_latents != 16_384 or model_topk != 32:
        raise RuntimeError(
            'checkpoint identity mismatch: '
            f'n_latents={n_latents}, topk={model_topk}'
        )
    rows = {
        slug: evaluate_dataset(
            model,
            data_root,
            slug,
            device,
            encode_batch_size,
            coarse_k,
            top_k,
        )
        for slug in datasets
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        'label': label,
        'path': str(path.resolve()),
        'n_latents': n_latents,
        'topk': model_topk,
        'datasets': rows,
    }


def decide(results: dict[str, dict], coarse_k: int) -> dict:
    if 'initial' not in results or 'trained' not in results:
        return {
            'passed': False,
            'reason': 'initial_and_trained_results_required',
        }
    rows: list[dict] = []
    for slug, initial_row in results['initial']['datasets'].items():
        trained_row = results['trained']['datasets'][slug]
        initial_metrics = initial_row['quality_exact_k32']
        trained_metrics = trained_row['quality_exact_k32']
        deltas = {
            metric: trained_metrics[metric] - initial_metrics[metric]
            for metric in QUALITY_METRICS
        }
        cost = trained_row[f'cost_coarse_k{coarse_k}']
        checks = {
            'all_quality_non_regressed': all(
                delta >= -1e-12 for delta in deltas.values()
            ),
            'some_quality_improved': any(
                delta > 1e-12 for delta in deltas.values()
            ),
            'coarse_not_full_touch': (
                cost['mean_touched_document_ratio'] < 0.99
            ),
            'coarse_has_no_full_df_atom': cost['max_df_ratio'] < 0.99,
        }
        rows.append(
            {
                'dataset': slug,
                'deltas': deltas,
                'checks': checks,
                'passed': all(checks.values()),
            }
        )
    return {
        'passed': any(row['passed'] for row in rows),
        'required_independent_dataset_passes': 1,
        'dataset_passes': sum(row['passed'] for row in rows),
        'datasets': rows,
    }


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.ssr_root.resolve()))
    checkpoints = parse_checkpoints(args.checkpoint)
    results = {
        label: evaluate_checkpoint(
            label,
            path,
            args.data_root,
            args.dataset,
            args.device,
            args.encode_batch_size,
            args.coarse_k,
            args.top_k,
        )
        for label, path in checkpoints.items()
    }
    payload = {
        'schema_version': 1,
        'experiment': 'M1513-S2-official-eval',
        'datasets': args.dataset,
        'coarse_k': args.coarse_k,
        'results': results,
        'decision': decide(results, args.coarse_k),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
