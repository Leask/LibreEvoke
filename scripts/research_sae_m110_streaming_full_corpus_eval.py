#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from typing import Any, Sequence

import torch

from research_sae_build_streaming_bm25_dense_qrels_rows import (
    merge_dense_topk,
    stream_rankings,
    update_heap,
)
from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    average_metrics,
    calibrated_score_fusion,
    clip_sparse_vectors,
    evaluate_rankings,
    load_bm25_rankings_cache,
    load_checkpoint_fusion_mode,
    load_fusion_calibrator,
    load_queries,
    load_retriever,
    minmax_bm25_sae_fusion,
    minmax_score_fusion,
    read_jsonl,
    rrf_fusion,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Memory-safe full-corpus evaluator for large official BEIR '
            'datasets. It preserves the M110 output shape but streams '
            'documents instead of loading all document embeddings at once.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sae-doc-batch-size', type=int, default=4096)
    parser.add_argument('--doc-active-k', type=int, default=0)
    parser.add_argument('--query-active-k', type=int, default=0)
    parser.add_argument('--max-df-ratio', type=float, default=1.0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--bm25-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--score-fusion-sae-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-dense-weight', type=float, default=1.0)
    parser.add_argument(
        '--bm25-sae-fusion-mode',
        choices=['additive', 'residual', 'excess', 'checkpoint'],
        default='checkpoint',
    )
    parser.add_argument('--bm25-rankings-cache', type=Path, default=None)
    parser.add_argument('--write-rankings', action='store_true')
    parser.add_argument(
        '--skip-sae',
        action='store_true',
        help='Evaluate only BM25, dense, and BM25+dense controls.',
    )
    return parser.parse_args()


def log_progress(message: str) -> None:
    print(f'[m110_stream_eval] {message}', flush=True)


def resolve_torch_device(requested: str) -> torch.device:
    if requested == 'cuda':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if requested == 'mps':
        mps = getattr(torch.backends, 'mps', None)
        if mps is not None and mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(requested)


def iter_jsonl(path: Path) -> Sequence[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_query_feature_index(
    query_vectors: Sequence[Any],
) -> dict[int, list[tuple[int, float]]]:
    output: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for query_index, vector in enumerate(query_vectors):
        indices = vector.indices.detach().cpu().tolist()
        values = vector.values.detach().cpu().tolist()
        for feature, value in zip(indices, values):
            output[int(feature)].append((query_index, float(value)))
    return output


def stream_dense_rankings(
    *,
    documents_path: Path,
    query_embeddings: torch.Tensor,
    top_k: int,
    doc_batch_size: int,
    query_batch_size: int,
    device: torch.device,
) -> tuple[list[list[tuple[str, float]]], dict[str, Any]]:
    query = torch.nn.functional.normalize(query_embeddings, dim=-1).to(device)
    heaps: list[list[tuple[float, str]]] = [[] for _ in range(query.size(0))]
    doc_ids: list[str] = []
    vectors: list[torch.Tensor] = []
    docs_seen = 0

    def flush() -> None:
        nonlocal doc_ids, vectors
        if not vectors:
            return
        doc = torch.nn.functional.normalize(torch.stack(vectors), dim=-1).to(
            device,
        )
        for start in range(0, query.size(0), query_batch_size):
            scores = query[start: start + query_batch_size] @ doc.transpose(
                0,
                1,
            )
            merge_dense_topk(
                heaps[start: start + query_batch_size],
                scores,
                doc_ids,
                top_k=top_k,
            )
        doc_ids = []
        vectors = []

    for row in iter_jsonl(documents_path):
        embedding = row.get('embedding')
        if isinstance(embedding, list):
            doc_ids.append(str(row['id']))
            vectors.append(torch.tensor(embedding, dtype=torch.float32))
        docs_seen += 1
        if len(vectors) >= doc_batch_size:
            flush()
        if docs_seen % 500000 == 0:
            log_progress(f'dense docs={docs_seen}')
    flush()

    rankings = [
        [(doc_id, score) for score, doc_id in sorted(heap, reverse=True)]
        for heap in heaps
    ]
    return rankings, {
        'dense_documents_path': str(documents_path),
        'docs_seen': docs_seen,
    }


def sparse_df_counter_streaming(
    *,
    documents_path: Path,
    retriever: Any,
    scoring: Any,
    doc_batch_size: int,
    doc_active_k: int,
    device: torch.device,
) -> tuple[Counter[int], int]:
    from diffsae.index import encode_sparse_vectors

    doc_sae = retriever.doc_sae or retriever.query_sae
    doc_df: Counter[int] = Counter()
    doc_embeddings: list[torch.Tensor] = []
    docs_seen = 0

    def flush() -> None:
        nonlocal doc_embeddings
        if not doc_embeddings:
            return
        vectors = encode_sparse_vectors(
            doc_sae,
            torch.stack(doc_embeddings),
            scoring=scoring,
            mode='hard',
            batch_size=doc_batch_size,
            device=device,
        )
        if doc_active_k > 0:
            vectors = clip_sparse_vectors(vectors, active_k=doc_active_k)
        for vector in vectors:
            doc_df.update(
                int(index) for index in set(vector.indices.cpu().tolist())
            )
        doc_embeddings = []

    for row in iter_jsonl(documents_path):
        embedding = row.get('embedding')
        if isinstance(embedding, list):
            doc_embeddings.append(torch.tensor(embedding, dtype=torch.float32))
        docs_seen += 1
        if len(doc_embeddings) >= doc_batch_size:
            flush()
        if docs_seen % 500000 == 0:
            log_progress(f'sae df docs={docs_seen}')
    flush()
    return doc_df, docs_seen


def stream_sae_rankings(
    *,
    documents_path: Path,
    query_embeddings: torch.Tensor,
    checkpoint: Path,
    top_k: int,
    doc_batch_size: int,
    query_batch_size: int,
    doc_active_k: int,
    query_active_k: int,
    max_df_ratio: float,
    device: torch.device,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log_progress(f'loading SAE checkpoint {checkpoint}')
    retriever = load_retriever(checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    allowed_query_atoms: set[int] | None = None
    docs_seen = 0

    if max_df_ratio < 1.0:
        log_progress('building streaming SAE DF allow-list')
        doc_df, docs_seen = sparse_df_counter_streaming(
            documents_path=documents_path,
            retriever=retriever,
            scoring=scoring,
            doc_batch_size=doc_batch_size,
            doc_active_k=doc_active_k,
            device=device,
        )
        max_df = int(max_df_ratio * max(1, docs_seen))
        allowed_query_atoms = {
            atom for atom, count in doc_df.items() if count <= max_df
        }
        log_progress(
            'SAE DF allow-list built '
            f'max_df_ratio={max_df_ratio:g} max_df={max_df} '
            f'allowed={len(allowed_query_atoms)}',
        )

    log_progress('encoding query sparse vectors')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=query_batch_size,
        device=device,
    )
    if query_active_k > 0:
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=query_active_k,
            allowed=allowed_query_atoms,
        )
    elif allowed_query_atoms is not None:
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=0,
            allowed=allowed_query_atoms,
        )

    query_by_feature = build_query_feature_index(query_vectors)
    heaps: list[list[tuple[float, str]]] = [
        [] for _index in range(query_embeddings.size(0))
    ]
    doc_sae = retriever.doc_sae or retriever.query_sae
    doc_ids: list[str] = []
    doc_embeddings: list[torch.Tensor] = []
    postings_touched = 0
    accumulator_entries = 0
    docs_seen = 0

    def flush_docs() -> None:
        nonlocal doc_ids, doc_embeddings
        nonlocal postings_touched, accumulator_entries
        if not doc_embeddings:
            return
        vectors = encode_sparse_vectors(
            doc_sae,
            torch.stack(doc_embeddings),
            scoring=scoring,
            mode='hard',
            batch_size=doc_batch_size,
            device=device,
        )
        if doc_active_k > 0:
            vectors = clip_sparse_vectors(vectors, active_k=doc_active_k)
        for doc_id, vector in zip(doc_ids, vectors):
            scores: dict[int, float] = defaultdict(float)
            indices = vector.indices.detach().cpu().tolist()
            values = vector.values.detach().cpu().tolist()
            for feature, doc_value in zip(indices, values):
                query_postings = query_by_feature.get(int(feature), ())
                postings_touched += len(query_postings)
                for query_index, query_value in query_postings:
                    scores[query_index] += float(query_value) * float(doc_value)
            accumulator_entries += len(scores)
            for query_index, raw_score in scores.items():
                update_heap(
                    heaps[query_index],
                    score=float(scoring.score_scale) * float(raw_score),
                    doc_id=doc_id,
                    top_k=top_k,
                )
        doc_ids = []
        doc_embeddings = []

    log_progress('streaming SAE search')
    for row in iter_jsonl(documents_path):
        embedding = row.get('embedding')
        if isinstance(embedding, list):
            doc_ids.append(str(row['id']))
            doc_embeddings.append(torch.tensor(embedding, dtype=torch.float32))
        docs_seen += 1
        if len(doc_embeddings) >= doc_batch_size:
            flush_docs()
        if docs_seen % 500000 == 0:
            log_progress(f'sae search docs={docs_seen}')
    flush_docs()

    rankings = [
        [(doc_id, score) for score, doc_id in sorted(heap, reverse=True)]
        for heap in heaps
    ]
    return rankings, {
        'accumulator_entries': float(accumulator_entries),
        'doc_active_k': float(doc_active_k),
        'docs_seen': float(docs_seen),
        'postings_touched': float(postings_touched),
        'query_active_k': float(query_active_k),
    }


def build_fusion_rankings(
    *,
    bm25_rankings: Sequence[Sequence[tuple[str, float]]],
    dense_rankings: Sequence[Sequence[tuple[str, float]]],
    sae_rankings: Sequence[Sequence[tuple[str, float]]],
    args: argparse.Namespace,
    bm25_sae_fusion_mode: str,
    fusion_calibrator: dict[str, Any] | None,
) -> dict[str, list[list[tuple[str, float]]]]:
    output: dict[str, list[list[tuple[str, float]]]] = {}
    output['bm25_dense_rrf'] = [
        rrf_fusion(
            [bm25_ranking, dense_ranking],
            top_k=args.top_k,
            rrf_k=args.rrf_k,
        )
        for bm25_ranking, dense_ranking in zip(bm25_rankings, dense_rankings)
    ]
    output['bm25_dense_score_fusion'] = [
        minmax_score_fusion(
            dense_ranking,
            bm25_ranking,
            weight_a=args.score_fusion_dense_weight,
            weight_b=args.score_fusion_bm25_weight,
            top_k=args.top_k,
        )
        for bm25_ranking, dense_ranking in zip(bm25_rankings, dense_rankings)
    ]
    output['bm25_sae_rrf'] = [
        rrf_fusion(
            [bm25_ranking, sae_ranking],
            top_k=args.top_k,
            rrf_k=args.rrf_k,
        )
        for bm25_ranking, sae_ranking in zip(bm25_rankings, sae_rankings)
    ]
    output['bm25_sae_score_fusion'] = [
        minmax_bm25_sae_fusion(
            sae_ranking,
            bm25_ranking,
            weight_sae=args.score_fusion_sae_weight,
            weight_bm25=args.score_fusion_bm25_weight,
            mode=bm25_sae_fusion_mode,
            top_k=args.top_k,
        )
        for bm25_ranking, sae_ranking in zip(bm25_rankings, sae_rankings)
    ]
    if fusion_calibrator is not None:
        output['bm25_sae_calibrated_score_fusion'] = [
            calibrated_score_fusion(
                sae_ranking,
                bm25_ranking,
                calibrator=fusion_calibrator,
                top_k=args.top_k,
            )
            for bm25_ranking, sae_ranking in zip(
                bm25_rankings,
                sae_rankings,
            )
        ]
    else:
        output['bm25_sae_calibrated_score_fusion'] = [
            [] for _row in bm25_rankings
        ]
    return output


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    device = resolve_torch_device(args.device)
    documents_path = args.corpus_root / 'documents.jsonl'
    # Use embedded document rows for BM25 too. `documents.input.jsonl` can
    # preserve raw BEIR ids, while official qrels use the normalized prefixed
    # ids created by the preparation step.
    bm25_documents_path = documents_path
    queries_path = args.corpus_root / 'queries.jsonl'
    qrels_path = args.corpus_root / 'quality_qrels.json'
    qrels = json.loads(qrels_path.read_text(encoding='utf-8'))

    log_progress('loading queries')
    query_ids, query_texts, query_embeddings, relevant = load_queries(
        read_jsonl(queries_path),
        qrels,
    )
    log_progress(
        f'loaded queries={len(query_ids)} '
        f'qrels={sum(len(row) for row in relevant)}',
    )

    bm25_diagnostics: dict[str, Any] | None = None
    documents_seen = 0
    if args.bm25_rankings_cache is not None:
        log_progress(f'loading BM25 rankings {args.bm25_rankings_cache}')
        bm25_rankings, bm25_diagnostics = load_bm25_rankings_cache(
            args.bm25_rankings_cache,
            query_ids=query_ids,
        )
        log_progress('running streaming dense search')
        dense_rankings, dense_diag = stream_dense_rankings(
            documents_path=documents_path,
            query_embeddings=query_embeddings,
            top_k=args.top_k,
            doc_batch_size=args.doc_batch_size,
            query_batch_size=args.query_batch_size,
            device=device,
        )
        documents_seen = int(dense_diag.get('docs_seen', 0))
        if bm25_diagnostics is None:
            bm25_diagnostics = dense_diag
    else:
        dense_rankings, bm25_rankings, bm25_diagnostics = stream_rankings(
            documents_path=documents_path,
            bm25_documents_path=bm25_documents_path,
            query_embeddings=query_embeddings,
            query_texts=query_texts,
            dense_top_k=args.top_k,
            bm25_top_k=args.top_k,
            doc_batch_size=args.doc_batch_size,
            query_batch_size=args.query_batch_size,
            device=device,
            bm25_k1=args.bm25_k1,
            bm25_b=args.bm25_b,
            bm25_max_df_ratio=args.bm25_max_df_ratio,
        )
        documents_seen = int((bm25_diagnostics or {}).get('docs_seen', 0))

    if args.skip_sae:
        sae_rankings = [[] for _row in bm25_rankings]
        sae_diagnostics: dict[str, Any] = {}
        fusion_rankings = {
            'bm25_dense_rrf': [
                rrf_fusion(
                    [bm25_ranking, dense_ranking],
                    top_k=args.top_k,
                    rrf_k=args.rrf_k,
                )
                for bm25_ranking, dense_ranking in zip(
                    bm25_rankings,
                    dense_rankings,
                )
            ],
            'bm25_dense_score_fusion': [
                minmax_score_fusion(
                    dense_ranking,
                    bm25_ranking,
                    weight_a=args.score_fusion_dense_weight,
                    weight_b=args.score_fusion_bm25_weight,
                    top_k=args.top_k,
                )
                for bm25_ranking, dense_ranking in zip(
                    bm25_rankings,
                    dense_rankings,
                )
            ],
        }
    else:
        bm25_sae_fusion_mode = args.bm25_sae_fusion_mode
        if bm25_sae_fusion_mode == 'checkpoint':
            bm25_sae_fusion_mode = load_checkpoint_fusion_mode(args.checkpoint)
        fusion_calibrator = load_fusion_calibrator(args.checkpoint)

        sae_rankings, sae_diagnostics = stream_sae_rankings(
            documents_path=documents_path,
            query_embeddings=query_embeddings,
            checkpoint=args.checkpoint,
            top_k=args.top_k,
            doc_batch_size=args.sae_doc_batch_size,
            query_batch_size=args.query_batch_size,
            doc_active_k=args.doc_active_k,
            query_active_k=args.query_active_k,
            max_df_ratio=args.max_df_ratio,
            device=device,
        )
        fusion_rankings = build_fusion_rankings(
            bm25_rankings=bm25_rankings,
            dense_rankings=dense_rankings,
            sae_rankings=sae_rankings,
            args=args,
            bm25_sae_fusion_mode=bm25_sae_fusion_mode,
            fusion_calibrator=fusion_calibrator,
        )

    metrics = {
        'bm25': evaluate_rankings(bm25_rankings, relevant),
        'dense': evaluate_rankings(dense_rankings, relevant),
    }
    if not args.skip_sae:
        metrics['sae'] = evaluate_rankings(sae_rankings, relevant)
    for key, rankings in fusion_rankings.items():
        if rankings and rankings[0]:
            metrics[key] = evaluate_rankings(rankings, relevant)

    diagnostics = {
        'bm25': bm25_diagnostics or {},
        'sae': sae_diagnostics,
    }
    payload = {
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents_with_embeddings': int(
                sae_diagnostics.get('docs_seen', documents_seen),
            ),
            'queries_with_embedding_and_relevance': len(query_ids),
            'top_k': args.top_k,
        },
        'diagnostics': diagnostics,
        'elapsed_seconds': time.perf_counter() - started,
        'metrics': metrics,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm110_full_corpus_index_eval.json', payload)
    if args.write_rankings:
        rankings_path = args.output_dir / 'm110_full_corpus_rankings.jsonl'
        log_progress(f'writing rankings {rankings_path}')
        with rankings_path.open('w', encoding='utf-8') as handle:
            for index, query_id in enumerate(query_ids):
                row = {
                    'bm25': bm25_rankings[index],
                    'bm25_dense_rrf': fusion_rankings['bm25_dense_rrf'][index],
                    'bm25_dense_score_fusion': (
                        fusion_rankings['bm25_dense_score_fusion'][index]
                    ),
                    'dense': dense_rankings[index],
                    'query_id': query_id,
                    'query_text': query_texts[index],
                    'relevant': sorted(relevant[index]),
                    'sae': sae_rankings[index],
                }
                if not args.skip_sae:
                    row.update(
                        {
                            'bm25_sae_calibrated_score_fusion': (
                                fusion_rankings[
                                    'bm25_sae_calibrated_score_fusion'
                                ][index]
                            ),
                            'bm25_sae_rrf': (
                                fusion_rankings['bm25_sae_rrf'][index]
                            ),
                            'bm25_sae_score_fusion': (
                                fusion_rankings[
                                    'bm25_sae_score_fusion'
                                ][index]
                            ),
                        },
                    )
                handle.write(json.dumps(row, sort_keys=True) + '\n')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
