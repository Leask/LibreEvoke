#!/usr/bin/env python3
"""Compare seeded initial and trained M1513 SSR checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ssr-root', type=Path, required=True)
    parser.add_argument('--validation-path', type=Path, required=True)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--encode-batch-size', type=int, default=32)
    parser.add_argument('--limit', type=int, default=1000)
    return parser.parse_args()


def parse_checkpoints(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        label, separator, raw_path = value.partition('=')
        if not separator or not label or not raw_path:
            raise ValueError(f'checkpoint must be label=path: {value!r}')
        result[label] = Path(raw_path)
    return result


def load_records(path: Path, limit: int) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if len(records) >= limit:
                break
            row = json.loads(line)
            if not row.get('positives') or not row.get('negatives'):
                continue
            records.append(row)
    return records


def move_to_device(features: dict, device: str) -> dict:
    return {
        key: value.to(device) if hasattr(value, 'to') else value
        for key, value in features.items()
    }


def reconstruction_metrics(
    model,
    text_groups: list[tuple[list[str], bool]],
    device: str,
    batch_size: int,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as functional

    count = 0
    mse_k_sum = 0.0
    mse_4k_sum = 0.0
    cosine_k_sum = 0.0
    cosine_4k_sum = 0.0
    model.eval()
    with torch.no_grad():
        for texts, is_query in text_groups:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                features = move_to_device(
                    model.tokenize(
                        batch,
                        is_query=is_query,
                        pad=True,
                    ),
                    device,
                )
                output = model(features)
                auxiliary = output['sae_aux']
                if auxiliary is None:
                    continue
                original = auxiliary['input'].float()
                reconstructed_k = auxiliary['recons_k'].float()
                reconstructed_4k = auxiliary['recons_4k'].float()
                rows = int(original.shape[0])
                count += rows
                mse_k_sum += float(
                    (original - reconstructed_k)
                    .pow(2)
                    .mean(dim=1)
                    .sum()
                    .cpu()
                )
                mse_4k_sum += float(
                    (original - reconstructed_4k)
                    .pow(2)
                    .mean(dim=1)
                    .sum()
                    .cpu()
                )
                cosine_k_sum += float(
                    functional.cosine_similarity(
                        original,
                        reconstructed_k,
                        dim=1,
                    ).sum().cpu()
                )
                cosine_4k_sum += float(
                    functional.cosine_similarity(
                        original,
                        reconstructed_4k,
                        dim=1,
                    ).sum().cpu()
                )
    denominator = max(count, 1)
    return {
        'active_token_rows': count,
        'mse_k': mse_k_sum / denominator,
        'mse_4k': mse_4k_sum / denominator,
        'cosine_k': cosine_k_sum / denominator,
        'cosine_4k': cosine_4k_sum / denominator,
    }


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
) -> dict[str, float]:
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
    for query in queries:
        features = active_latents(query)
        query_active_counts.append(len(features))
        touched_postings.append(
            sum(int(posting_counts[feature]) for feature in features)
        )
        documents_seen: set[int] = set()
        for feature in features:
            documents_seen.update(feature_documents.get(feature, ()))
        touched_documents.append(len(documents_seen))

    active_features = int(np.count_nonzero(posting_counts))
    head_count = max(1, math.ceil(n_latents * 0.01))
    head_postings = int(np.sort(posting_counts)[-head_count:].sum())
    n_documents = len(documents)
    return {
        'documents': n_documents,
        'queries': len(queries),
        'n_latents': n_latents,
        'active_features': active_features,
        'sample_unused_feature_ratio': 1.0 - active_features / n_latents,
        'total_postings': total_postings,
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
    }


def evaluate_checkpoint(
    label: str,
    path: Path,
    records: list[dict],
    device: str,
    encode_batch_size: int,
) -> dict:
    import torch

    from ssr.model import SSR
    from ssr.retrieval.maxsim import maxsim_pair
    from ssr.retrieval.retriever import RetrieverConfig, SparseMaxSimRetriever
    from ssr.retrieval.sparse_repr import prune_sparse_rows

    model = SSR(model_name_or_path=str(path), device=device)
    model.eval()
    n_latents = int(model.sae_module.n_latents)
    if n_latents != 16_384 or int(model.sae_module.topk) != 32:
        raise RuntimeError(
            'checkpoint identity mismatch: '
            f'n_latents={n_latents}, topk={model.sae_module.topk}'
        )
    saved_dead_ratio = float(
        (
            model.sae_module.sae.stats_last_nonzero
            > model.sae_module.dead_threshold
        )
        .float()
        .mean()
        .cpu()
    )
    queries = [row['query'] for row in records]
    positives = [row['positives'][0]['text'] for row in records]
    negatives = [row['negatives'][0]['text'] for row in records]
    reconstruction = reconstruction_metrics(
        model,
        [
            (queries, True),
            (positives, False),
            (negatives, False),
        ],
        device,
        encode_batch_size,
    )
    retriever = SparseMaxSimRetriever(
        RetrieverConfig(
            mode='exact',
            final_topk=int(model.sae_module.topk),
            encode_batch_size=encode_batch_size,
        )
    )
    query_sparse = retriever.encode_queries(
        model,
        queries,
        n_latents=n_latents,
        device=device,
        show_progress=False,
    )
    document_sparse = retriever.encode_corpus(
        model,
        positives + negatives,
        n_latents=n_latents,
        device=device,
        show_progress=False,
    )
    positive_sparse = document_sparse[: len(records)]
    negative_sparse = document_sparse[len(records) :]
    positive_scores: list[float] = []
    negative_scores: list[float] = []
    with torch.no_grad():
        for query, positive, negative in zip(
            query_sparse,
            positive_sparse,
            negative_sparse,
        ):
            positive_scores.append(maxsim_pair(query, positive))
            negative_scores.append(maxsim_pair(query, negative))
    margins = [
        positive - negative
        for positive, negative in zip(positive_scores, negative_scores)
    ]
    ordering = {
        'pair_accuracy': sum(margin > 0.0 for margin in margins)
        / len(margins),
        'pair_tie_ratio': sum(margin == 0.0 for margin in margins)
        / len(margins),
        'mean_margin': statistics.fmean(margins),
        'median_margin': statistics.median(margins),
        'mean_positive_score': statistics.fmean(positive_scores),
        'mean_negative_score': statistics.fmean(negative_scores),
    }
    return {
        'label': label,
        'path': str(path.resolve()),
        'saved_dead_feature_ratio': saved_dead_ratio,
        'reconstruction': reconstruction,
        'ordering': ordering,
        'cost': posting_cost_metrics(
            query_sparse,
            document_sparse,
            n_latents,
        ),
        'cost_coarse_k4': posting_cost_metrics(
            [prune_sparse_rows(query, 4) for query in query_sparse],
            [
                prune_sparse_rows(document, 4)
                for document in document_sparse
            ],
            n_latents,
        ),
    }


def decide(results: dict[str, dict]) -> dict:
    if 'initial' not in results or 'trained' not in results:
        return {
            'passed': False,
            'reason': 'initial_and_trained_results_required',
        }
    initial = results['initial']
    trained = results['trained']
    checks = {
        'pair_accuracy_improved': (
            trained['ordering']['pair_accuracy']
            > initial['ordering']['pair_accuracy']
        ),
        'mean_margin_improved': (
            trained['ordering']['mean_margin']
            > initial['ordering']['mean_margin']
        ),
        'reconstruction_not_diverged': (
            trained['reconstruction']['mse_k']
            <= initial['reconstruction']['mse_k'] * 1.05
        ),
        'no_sample_full_df_atom': (
            trained['cost_coarse_k4']['max_df_ratio'] < 0.99
        ),
        'no_sample_full_touch': (
            trained['cost_coarse_k4']['mean_touched_document_ratio'] < 0.99
        ),
    }
    return {
        'passed': all(checks.values()),
        'checks': checks,
        'pair_accuracy_delta': (
            trained['ordering']['pair_accuracy']
            - initial['ordering']['pair_accuracy']
        ),
        'mean_margin_delta': (
            trained['ordering']['mean_margin']
            - initial['ordering']['mean_margin']
        ),
        'mse_k_delta': (
            trained['reconstruction']['mse_k']
            - initial['reconstruction']['mse_k']
        ),
    }


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.ssr_root.resolve()))
    checkpoints = parse_checkpoints(args.checkpoint)
    records = load_records(args.validation_path, args.limit)
    if not records:
        raise RuntimeError('no validation records')
    results = {
        label: evaluate_checkpoint(
            label,
            path,
            records,
            args.device,
            args.encode_batch_size,
        )
        for label, path in checkpoints.items()
    }
    payload = {
        'schema_version': 1,
        'experiment': 'M1513-S1',
        'validation_records': len(records),
        'results': results,
        'decision': decide(results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
