#!/usr/bin/env python3
"""Evaluate fixed CITADEL posting policies on complete small BEIR roots."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from audit_m1520_ursi_posting_surface import mean_fields, quality_metrics
from audit_m1800_token_routed_payload import (
    build_posting_index,
    candidate_upper_ranking,
    quantize_dequantize,
    rankings_from_scores,
    source_signature,
)
from audit_m1811_citadel_learned_routing import (
    CITADELEncoder,
    CITADELPool,
    exact_route_control,
    overlap_metrics,
    prepare_pool,
    prune_routes,
    routed_query_product,
)


SCHEMA = 'm1812_citadel_full_corpus_beir_v1'


@dataclass(frozen=True)
class TextRows:
    ids: tuple[str, ...]
    texts: tuple[str, ...]
    embeddings: np.ndarray


@dataclass(frozen=True)
class FixedPolicy:
    name: str
    query_topk: int
    document_topk: int
    threshold: float
    read_budget_ratio: float


POLICIES = (
    FixedPolicy('quality', 1, 5, 0.5, 1.0),
    FixedPolicy('compact', 1, 2, 0.5, 1.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='scifact,nfcorpus')
    parser.add_argument('--model-name', default='bert-base-uncased')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1812)
    parser.add_argument('--query-max-length', type=int, default=32)
    parser.add_argument('--document-max-length', type=int, default=128)
    parser.add_argument('--encode-batch-size', type=int, default=16)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1812] {message}', flush=True)


def load_rows(path: Path) -> TextRows:
    ids = []
    texts = []
    embeddings = []
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row.get('id') or '').strip()
            text = str(row.get('text') or '').strip()
            embedding = row.get('embedding')
            if not row_id or not text or not isinstance(embedding, list):
                raise ValueError(f'{path}:{line_number}: incomplete text row')
            ids.append(row_id)
            texts.append(text)
            embeddings.append(embedding)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f'{path}: empty or duplicate ids')
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f'{path}: invalid embedding matrix')
    return TextRows(tuple(ids), tuple(texts), matrix)


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: qrels must be an object')
    return {
        str(query_id): {
            str(document_id): float(relevance)
            for document_id, relevance in values.items()
        }
        for query_id, values in payload.items()
    }


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    values = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1.0e-12)


def dense_rankings(queries: TextRows, documents: TextRows) -> list[list[int]]:
    scores = normalize_rows(queries.embeddings) @ normalize_rows(
        documents.embeddings
    ).T
    return rankings_from_scores(scores)


def evaluate_rankings(
    rankings: Sequence[Sequence[int]],
    candidates: Sequence[set[int]],
    *,
    queries: TextRows,
    documents: TextRows,
    qrels: dict[str, dict[str, float]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    rows = []
    for query_index, query_id in enumerate(queries.ids):
        if query_id not in qrels:
            continue
        ranking_ids = [documents.ids[index] for index in rankings[query_index]]
        candidate_ids = {documents.ids[index] for index in candidates[query_index]}
        quality = quality_metrics(
            ranking_ids,
            candidate_ids,
            qrels[query_id],
        )
        rows.append({'query_id': query_id, **quality})
    if not rows:
        raise ValueError('no qrels queries were evaluated')
    metric_rows = [
        {key: value for key, value in row.items() if key != 'query_id'}
        for row in rows
    ]
    return mean_fields(metric_rows), rows


def evaluate_policy(
    policy: FixedPolicy,
    query_pool: CITADELPool,
    document_pool: CITADELPool,
    *,
    queries: TextRows,
    documents: TextRows,
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    query_routes = prune_routes(
        query_pool.routes,
        route_topk=policy.query_topk,
        threshold=0.0,
    )
    document_routes = prune_routes(
        document_pool.routes,
        route_topk=policy.document_topk,
        threshold=policy.threshold,
    )
    exact_index, exact_rankings, exact_scores, _exact_reads = (
        exact_route_control(
            query_pool,
            document_pool,
            query_routes,
            document_routes,
            query_topk=policy.query_topk,
            document_topk=policy.document_topk,
        )
    )
    exact_candidates = [set(ranking) for ranking in exact_rankings]
    exact_quality, exact_query_rows = evaluate_rankings(
        exact_rankings,
        exact_candidates,
        queries=queries,
        documents=documents,
        qrels=qrels,
    )

    query_payload, _ = quantize_dequantize(query_pool.token_states)
    document_payload, bytes_per_vector = quantize_dequantize(
        document_pool.token_states
    )
    index = build_posting_index(
        document_payload,
        document_routes,
        route_topk=policy.document_topk,
    )
    read_budget = max(
        1,
        int(policy.read_budget_ratio * len(document_pool.token_states)),
    )
    direct_rankings = []
    direct_candidates = []
    upper_rankings = []
    reads = []
    for query_index in range(len(query_pool.token_states)):
        ranking, candidates, read_count, _opened, _scores = (
            routed_query_product(
                query_payload,
                query_pool.token_mask,
                query_routes,
                query_index,
                index,
                query_route_topk=policy.query_topk,
                read_budget=read_budget,
            )
        )
        direct_rankings.append(ranking)
        direct_candidates.append(candidates)
        upper_rankings.append(
            candidate_upper_ranking(exact_scores, query_index, candidates)
        )
        reads.append(read_count)
    direct_quality, direct_query_rows = evaluate_rankings(
        direct_rankings,
        direct_candidates,
        queries=queries,
        documents=documents,
        qrels=qrels,
    )
    upper_quality, _upper_query_rows = evaluate_rankings(
        upper_rankings,
        direct_candidates,
        queries=queries,
        documents=documents,
        qrels=qrels,
    )
    bytes_per_posting = bytes_per_vector + 8
    return {
        'policy': policy.__dict__,
        'exact_quality': exact_quality,
        'direct_quality': direct_quality,
        'candidate_upper_quality': upper_quality,
        'direct_vs_exact': overlap_metrics(
            direct_rankings,
            exact_rankings,
        ),
        'candidate_upper_vs_exact': overlap_metrics(
            upper_rankings,
            exact_rankings,
        ),
        'cost': {
            'decoded_entries_mean': statistics.fmean(reads),
            'decoded_payload_bytes_mean': (
                statistics.fmean(reads) * bytes_per_posting
            ),
            'document_equivalent_reads': (
                statistics.fmean(reads) / len(document_pool.token_states)
            ),
            'index_entries': len(index.token_states),
            'index_bytes_per_document': (
                len(index.token_states)
                * bytes_per_posting
                / len(document_pool.token_states)
            ),
            'postings_per_document': (
                len(index.token_states) / len(document_pool.token_states)
            ),
            'max_posting_length': max(
                (len(value) for value in index.postings.values()),
                default=0,
            ),
        },
        'query_rows': {
            'exact': exact_query_rows,
            'direct': direct_query_rows,
        },
    }


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    model: CITADELEncoder,
    device: torch.device,
) -> dict[str, Any]:
    root = args.data_root / dataset
    document_path = root / 'documents.jsonl'
    query_path = root / 'queries.jsonl'
    qrels_path = root / 'quality_qrels.json'
    documents = load_rows(document_path)
    queries = load_rows(query_path)
    qrels = load_qrels(qrels_path)
    dataset_cache = args.cache_dir / dataset
    query_pool = prepare_pool(
        dataset_cache / 'queries.npz',
        queries.texts,
        source=query_path,
        checkpoint=args.checkpoint,
        tokenizer=tokenizer,
        model=model,
        device=device,
        kind='query',
        limit=len(queries.ids),
        documents_per_row=0,
        max_length=args.query_max_length,
        route_topk=5,
        batch_size=args.encode_batch_size,
    )
    document_pool = prepare_pool(
        dataset_cache / 'documents.npz',
        documents.texts,
        source=document_path,
        checkpoint=args.checkpoint,
        tokenizer=tokenizer,
        model=model,
        device=device,
        kind='document',
        limit=len(documents.ids),
        documents_per_row=0,
        max_length=args.document_max_length,
        route_topk=5,
        batch_size=args.encode_batch_size,
    )
    dense = dense_rankings(queries, documents)
    dense_quality, dense_query_rows = evaluate_rankings(
        dense,
        [set(ranking) for ranking in dense],
        queries=queries,
        documents=documents,
        qrels=qrels,
    )
    policies = {
        policy.name: evaluate_policy(
            policy,
            query_pool,
            document_pool,
            queries=queries,
            documents=documents,
            qrels=qrels,
        )
        for policy in POLICIES
    }
    log(f'completed dataset={dataset}')
    return {
        'dataset': dataset,
        'counts': {
            'documents': len(documents.ids),
            'queries': len(queries.ids),
            'qrel_queries': sum(query_id in qrels for query_id in queries.ids),
            'document_tokens': int(document_pool.token_mask.sum()),
            'query_tokens': int(query_pool.token_mask.sum()),
        },
        'sources': {
            'documents': source_signature(document_path),
            'queries': source_signature(query_path),
            'qrels': source_signature(qrels_path),
        },
        'dense_quality': dense_quality,
        'dense_query_rows': dense_query_rows,
        'policies': policies,
    }


def metric_macro(
    datasets: Sequence[dict[str, Any]],
    source: str,
) -> dict[str, float]:
    if source == 'dense':
        rows = [dataset['dense_quality'] for dataset in datasets]
    else:
        rows = [
            dataset['policies'][source]['direct_quality']
            for dataset in datasets
        ]
    return mean_fields(rows)


def evaluate_gates(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    mechanism_rows = []
    for dataset in datasets:
        quality = dataset['policies']['quality']
        direct = quality['direct_quality']
        exact = quality['exact_quality']
        cost = quality['cost']
        mechanism_rows.append(
            {
                'dataset': dataset['dataset'],
                'overlap': quality['direct_vs_exact']['overlap_at_100'] >= 0.90,
                'recall': direct['recall_at_100'] >= exact['recall_at_100'] - 0.02,
                'ndcg': direct['ndcg_at_10'] >= exact['ndcg_at_10'] - 0.02,
                'map': direct['map_at_100'] >= exact['map_at_100'] - 0.02,
                'mrr': direct['mrr_at_20'] >= exact['mrr_at_20'] - 0.02,
                'query_cost': cost['decoded_payload_bytes_mean'] <= 1024 * 1024,
                'index_cost': cost['index_bytes_per_document'] <= 10 * 1024,
            }
        )
    mechanism_pass = all(
        all(value for key, value in row.items() if key != 'dataset')
        for row in mechanism_rows
    )
    dense_macro = metric_macro(datasets, 'dense')
    quality_macro = metric_macro(datasets, 'quality')
    product_rows = [
        {
            'dataset': dataset['dataset'],
            'recall_floor': (
                dataset['policies']['quality']['direct_quality']['recall_at_100']
                >= dataset['dense_quality']['recall_at_100'] - 0.05
            ),
        }
        for dataset in datasets
    ]
    product_pass = (
        mechanism_pass
        and quality_macro['recall_at_100']
        >= 0.95 * dense_macro['recall_at_100']
        and all(row['recall_floor'] for row in product_rows)
    )
    return {
        'mechanism_pass': mechanism_pass,
        'mechanism_rows': mechanism_rows,
        'product_root_replacement_pass': product_pass,
        'product_rows': product_rows,
        'dense_macro': dense_macro,
        'quality_policy_macro': quality_macro,
    }


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1812 CITADEL Full-Corpus BEIR Report',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Dataset | Method | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | '
        'Candidate UB | KB/query | KB/doc | O@100 exact |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ]
    for dataset in summary['datasets']:
        dense = dataset['dense_quality']
        lines.append(
            f"| {dataset['dataset']} | PPLX dense | "
            f"{dense['ndcg_at_10']:.6f} | {dense['map_at_100']:.6f} | "
            f"{dense['recall_at_100']:.6f} | {dense['mrr_at_20']:.6f} | "
            f"{dense['candidate_upper_bound']:.6f} | - | - | - |"
        )
        for policy_name in ('quality', 'compact'):
            policy = dataset['policies'][policy_name]
            quality = policy['direct_quality']
            cost = policy['cost']
            lines.append(
                f"| {dataset['dataset']} | CITADEL {policy_name} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['touched_upper_bound']:.6f} | "
                f"{cost['decoded_payload_bytes_mean'] / 1024.0:.2f} | "
                f"{cost['index_bytes_per_document'] / 1024.0:.2f} | "
                f"{policy['direct_vs_exact']['overlap_at_100']:.6f} |"
            )
    gates = summary['gates']
    lines.extend(
        [
            '',
            '## Gates',
            '',
            f"- mechanism pass: `{gates['mechanism_pass']}`",
            '- product-root replacement pass: '
            f"`{gates['product_root_replacement_pass']}`",
            '',
            'No qrels were used for policy selection or candidate generation.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device != 'cuda' or torch.cuda.is_available()
        else 'cpu'
    )
    datasets = tuple(
        value.strip() for value in args.datasets.split(',') if value.strip()
    )
    if not datasets:
        raise ValueError('dataset list must not be empty')
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = CITADELEncoder(args.checkpoint, args.model_name).to(device).eval()
    results = [
        evaluate_dataset(
            dataset,
            args=args,
            tokenizer=tokenizer,
            model=model,
            device=device,
        )
        for dataset in datasets
    ]
    gates = evaluate_gates(results)
    if gates['product_root_replacement_pass']:
        decision = 'authorize_product_root_replacement_research'
    elif gates['mechanism_pass']:
        decision = 'authorize_p1_root_learned_router_training'
    else:
        decision = 'stop_vector_payload_posting_route'
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'seed': args.seed,
            'datasets': datasets,
            'query_max_length': args.query_max_length,
            'document_max_length': args.document_max_length,
            'policies': [policy.__dict__ for policy in POLICIES],
        },
        'checkpoint': source_signature(args.checkpoint),
        'datasets': results,
        'gates': gates,
        'elapsed_seconds': time.monotonic() - started,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    log(f'decision={decision} output={args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
