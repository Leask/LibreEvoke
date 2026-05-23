#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import torch

from diffsae.index import SparseInvertedIndex, encode_sparse_vectors
from diffsae import SparseDotConfig
from research_sae_common import write_json, write_jsonl
from research_sae_m110_full_corpus_index_eval import (
    BM25Index,
    dense_search,
    load_embeddings,
    load_queries,
    load_retriever,
    read_jsonl,
)


DEFAULT_SOURCE_ROOT = Path(
    '/home/huoju/leask/runs/m107-m81-fulltrain-m96-materialized'
    '/m21_payload_root/m107_m81_fulltrain',
)
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/m109-diffsae-aligned-8192k64-v1'
    '/m109_diffsae_aligned_best.pt',
)
DEFAULT_OUTPUT_ROOT = Path(
    '/home/huoju/leask/runs/m111-full-corpus-hard-negatives'
    '/m111_m107_train_refresh',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a refreshed candidate-row root from full-corpus dense, '
            'BM25, and SAE hard negatives.'
        ),
    )
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--source-top-k', type=int, default=80)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1110)
    parser.add_argument(
        '--split',
        default='train',
        help='Split label written into candidate rows, for train/eval hygiene.',
    )
    return parser.parse_args()


def symlink_or_replace(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def score_map(ranking: Sequence[tuple[str, float]]) -> dict[str, float]:
    return {str(doc_id): float(score) for doc_id, score in ranking}


def build_rows(
    *,
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    relevant_sets: Sequence[set[str]],
    dense_rankings: Sequence[Sequence[tuple[str, float]]],
    bm25_rankings: Sequence[Sequence[tuple[str, float]]],
    sae_rankings: Sequence[Sequence[tuple[str, float]]],
    source_top_k: int,
    candidate_k: int,
    seed: int,
    split: str,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for index, query_id in enumerate(query_ids):
        relevant = set(relevant_sets[index])
        dense_scores = score_map(dense_rankings[index])
        bm25_scores = score_map(bm25_rankings[index])
        sae_scores = score_map(sae_rankings[index])

        candidates: list[str] = []
        for doc_id in relevant:
            if doc_id not in candidates:
                candidates.append(doc_id)
        for ranking in (
            dense_rankings[index],
            bm25_rankings[index],
            sae_rankings[index],
        ):
            for doc_id, _score in ranking[:source_top_k]:
                doc_id = str(doc_id)
                if doc_id not in candidates:
                    candidates.append(doc_id)
                if len(candidates) >= candidate_k * 3:
                    break

        positives = [doc_id for doc_id in candidates if doc_id in relevant]
        negatives = [doc_id for doc_id in candidates if doc_id not in relevant]
        rng.shuffle(negatives)
        retained = (positives + negatives)[:candidate_k]
        rng.shuffle(retained)
        if not any(doc_id in relevant for doc_id in retained):
            continue
        labels = [1.0 if doc_id in relevant else 0.0 for doc_id in retained]
        rows.append(
            {
                'bm25_scores': [bm25_scores.get(doc_id, 0.0) for doc_id in retained],
                'candidate_doc_ids': retained,
                'dense_scores': [dense_scores.get(doc_id, 0.0) for doc_id in retained],
                'id': f'm111-full-corpus:{split}:{query_id}',
                'labels': labels,
                'query_id': query_id,
                'sae_scores': [sae_scores.get(doc_id, 0.0) for doc_id in retained],
                'source_family': 'm111_full_corpus_hard_negative_refresh',
                'split': split,
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_root.mkdir(parents=True, exist_ok=True)

    qrels = json.loads((args.source_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(args.source_root / 'documents.jsonl')
    query_rows = read_jsonl(args.source_root / 'queries.jsonl')
    doc_ids, doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    keep = [
        index for index, rel in enumerate(relevant)
        if rel & embed_doc_set
    ]
    query_ids = [query_ids[index] for index in keep]
    query_texts = [query_texts[index] for index in keep]
    query_embeddings = query_embeddings[keep]
    relevant = [relevant[index] & embed_doc_set for index in keep]

    dense_rankings = dense_search(
        query_embeddings,
        doc_embeddings,
        doc_ids,
        top_k=args.source_top_k,
        batch_size=args.query_batch_size,
        device=device,
    )
    bm25 = BM25Index(doc_ids=doc_ids, doc_texts=doc_texts, k1=1.2, b=0.75)
    bm25_rankings = [
        bm25.search(text, top_k=args.source_top_k)[0]
        for text in query_texts
    ]

    retriever = load_retriever(args.checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    doc_vectors = encode_sparse_vectors(
        retriever.query_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    sparse_index = SparseInvertedIndex.from_sparse_vectors(
        doc_vectors,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    sae_rankings = [
        [
            (str(result.doc_id), float(result.score))
            for result in sparse_index.search(vector, top_k=args.source_top_k)
        ]
        for vector in query_vectors
    ]

    rows = build_rows(
        query_ids=query_ids,
        query_texts=query_texts,
        relevant_sets=relevant,
        dense_rankings=dense_rankings,
        bm25_rankings=bm25_rankings,
        sae_rankings=sae_rankings,
        source_top_k=args.source_top_k,
        candidate_k=args.candidate_k,
        seed=args.seed,
        split=str(args.split),
    )
    write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)
    symlink_or_replace(args.source_root / 'documents.jsonl', args.output_root / 'documents.jsonl')
    symlink_or_replace(args.source_root / 'queries.jsonl', args.output_root / 'queries.jsonl')
    symlink_or_replace(args.source_root / 'quality_qrels.json', args.output_root / 'quality_qrels.json')
    write_json(
        args.output_root / 'm111_refresh_summary.json',
        {
            'candidate_k': args.candidate_k,
            'checkpoint': str(args.checkpoint),
            'queries': len(query_ids),
            'rows': len(rows),
            'split': str(args.split),
            'source_root': str(args.source_root),
            'source_top_k': args.source_top_k,
        },
    )
    print(json.dumps({'output_root': str(args.output_root), 'rows': len(rows)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
