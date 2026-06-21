#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    average_metrics,
    dense_search,
    evaluate_rankings,
    load_bm25_rankings_cache,
    load_checkpoint_fusion_mode,
    load_embeddings,
    load_or_build_bm25,
    load_queries,
    load_retriever,
    minmax_bm25_sae_fusion,
    minmax_score_fusion,
    read_jsonl,
    resolve_torch_device,
    rrf_fusion,
    sparse_df_counter,
    stable_doc_score_topk,
    clip_sparse_vectors,
)


DEFAULT_CORPUS_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m310b-official-roots-v1/scifact',
)
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-v1-small-latentbm25-stageb-v1'
    '/bm25sae_stageb_best.pt',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-v1-small-latentbm25-stageb-v1'
    '-m311-full-corpus-latent-bm25-eval',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate a BM25-SAE checkpoint with a full-corpus latent-BM25 '
            'inverted index. Unlike m110 sparse-dot eval, this scorer uses '
            'latent activations as term frequencies with corpus DF/IDF.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument(
        '--doc-active-k',
        type=int,
        default=0,
        help='Optional post-hoc top-k clipping for document sparse atoms.',
    )
    parser.add_argument(
        '--query-active-k',
        type=int,
        default=0,
        help='Optional post-hoc top-k clipping for query sparse atoms.',
    )
    parser.add_argument(
        '--encode-doc-feature-k',
        type=int,
        default=0,
        help='Optional encode-time fixed_k override for document SAE atoms.',
    )
    parser.add_argument(
        '--encode-query-feature-k',
        type=int,
        default=0,
        help='Optional encode-time fixed_k override for query SAE atoms.',
    )
    parser.add_argument(
        '--max-df-ratio',
        type=float,
        default=1.0,
        help=(
            'Optional query-time latent atom DF cap after document clipping. '
            'Values below 1.0 remove query atoms whose corpus DF exceeds this '
            'ratio.'
        ),
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--latent-bm25-k1', type=float, default=1.2)
    parser.add_argument('--latent-bm25-b', type=float, default=0.75)
    parser.add_argument('--latent-bm25-idf-gamma', type=float, default=1.0)
    parser.add_argument(
        '--latent-bm25-tf-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='sqrt',
    )
    parser.add_argument(
        '--latent-bm25-query-transform',
        choices=['raw', 'sqrt', 'log1p', 'binary'],
        default='sqrt',
    )
    parser.add_argument(
        '--latent-bm25-length-mode',
        choices=['sum', 'l0'],
        default='sum',
    )
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--score-fusion-latent-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-dense-weight', type=float, default=1.0)
    parser.add_argument(
        '--bm25-latent-fusion-mode',
        choices=['additive', 'residual', 'excess', 'checkpoint'],
        default='checkpoint',
    )
    parser.add_argument('--write-rankings', action='store_true')
    parser.add_argument(
        '--bm25-cache',
        type=Path,
        default=None,
        help='Optional pickle cache for the lexical BM25 index.',
    )
    parser.add_argument(
        '--bm25-rankings-cache',
        type=Path,
        default=None,
        help='Optional m110/m311 rankings JSONL cache for lexical BM25.',
    )
    parser.add_argument(
        '--skip-dense',
        action='store_true',
        help='Skip dense baseline and dense fusion controls.',
    )
    return parser.parse_args()


def log_progress(message: str) -> None:
    print(f'[m311_latent_eval] {message}', flush=True)


def transform_value(value: float, *, transform: str) -> float:
    value = max(0.0, float(value))
    if transform == 'raw':
        return value
    if transform == 'sqrt':
        if value <= 0.0:
            return 0.0
        eps = 1.0e-6
        return max(0.0, (max(value, eps) ** 0.5) - eps**0.5)
    if transform == 'log1p':
        return float(torch.log1p(torch.tensor(value)).item())
    if transform == 'binary':
        return 1.0 if value > 0.0 else 0.0
    raise ValueError(f'unsupported latent transform: {transform}')


@dataclass
class LatentBM25Index:
    doc_ids: list[str]
    postings: dict[int, list[tuple[int, float]]]
    df: Counter[int]
    doc_len: list[float]
    avgdl: float
    doc_count: int
    k1: float
    b: float
    idf_gamma: float

    def idf(self, atom: int) -> float:
        df = float(self.df.get(int(atom), 0))
        raw = float(math.log1p(
            (self.doc_count - df + 0.5) / max(1.0e-9, df + 0.5),
        ))
        if self.idf_gamma != 1.0:
            raw = max(0.0, raw) ** self.idf_gamma
        return float(raw)

    def search(
        self,
        query_vector: Any,
        *,
        top_k: int,
        query_transform: str,
    ) -> tuple[list[tuple[str, float]], dict[str, float]]:
        started = time.perf_counter()
        scores: dict[int, float] = defaultdict(float)
        postings_touched = 0
        for atom_value, query_value in zip(
            query_vector.indices.tolist(),
            query_vector.values.tolist(),
        ):
            atom = int(atom_value)
            query_weight = transform_value(
                float(query_value),
                transform=query_transform,
            )
            if query_weight <= 0.0:
                continue
            postings = self.postings.get(atom)
            if not postings:
                continue
            idf = self.idf(atom)
            postings_touched += len(postings)
            for doc_index, tf in postings:
                norm = self.k1 * (
                    1.0 - self.b
                    + self.b * self.doc_len[doc_index] / max(1.0e-9, self.avgdl)
                )
                saturated = (tf * (self.k1 + 1.0)) / max(1.0e-9, tf + norm)
                scores[doc_index] += query_weight * idf * saturated
        doc_scores = {
            self.doc_ids[doc_index]: score
            for doc_index, score in scores.items()
        }
        return (
            stable_doc_score_topk(doc_scores, top_k=top_k),
            {
                'postings_touched': float(postings_touched),
                'accumulator_entries': float(len(scores)),
                'elapsed_sec': time.perf_counter() - started,
            },
        )


def build_latent_bm25_index(
    vectors: Sequence[Any],
    *,
    doc_ids: Sequence[str],
    tf_transform: str,
    length_mode: str,
    k1: float,
    b: float,
    idf_gamma: float,
) -> LatentBM25Index:
    if k1 <= 0.0:
        raise ValueError('--latent-bm25-k1 must be positive')
    if not 0.0 <= b <= 1.0:
        raise ValueError('--latent-bm25-b must be in [0, 1]')
    if idf_gamma < 0.0:
        raise ValueError('--latent-bm25-idf-gamma must be non-negative')

    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    df: Counter[int] = Counter()
    doc_len: list[float] = []
    for doc_index, vector in enumerate(vectors):
        active_atoms = set()
        transformed_values: list[tuple[int, float]] = []
        for atom_value, raw_value in zip(
            vector.indices.tolist(),
            vector.values.tolist(),
        ):
            tf = transform_value(float(raw_value), transform=tf_transform)
            if tf <= 0.0:
                continue
            atom = int(atom_value)
            transformed_values.append((atom, tf))
            active_atoms.add(atom)
        if length_mode == 'sum':
            doc_len.append(sum(tf for _atom, tf in transformed_values))
        elif length_mode == 'l0':
            doc_len.append(float(len(transformed_values)))
        else:
            raise ValueError(f'unsupported latent BM25 length mode: {length_mode}')
        for atom, tf in transformed_values:
            postings[atom].append((doc_index, tf))
        df.update(active_atoms)

    avgdl = sum(doc_len) / max(1, len(doc_len))
    if avgdl <= 0.0:
        avgdl = 1.0
    return LatentBM25Index(
        doc_ids=list(doc_ids),
        postings=dict(postings),
        df=df,
        doc_len=doc_len,
        avgdl=float(avgdl),
        doc_count=len(doc_ids),
        k1=float(k1),
        b=float(b),
        idf_gamma=float(idf_gamma),
    )


def search_latent_bm25(
    index: LatentBM25Index,
    query_vectors: Sequence[Any],
    *,
    top_k: int,
    query_transform: str,
) -> tuple[list[list[tuple[str, float]]], list[dict[str, float]]]:
    rankings: list[list[tuple[str, float]]] = []
    stats: list[dict[str, float]] = []
    for row_index, vector in enumerate(query_vectors, start=1):
        if row_index % 100 == 0:
            log_progress(f'latent queries={row_index}/{len(query_vectors)}')
        ranking, row_stats = index.search(
            vector,
            top_k=top_k,
            query_transform=query_transform,
        )
        rankings.append(ranking)
        stats.append(row_stats)
    return rankings, stats


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    device = resolve_torch_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    log_progress(f'loading qrels from {args.corpus_root}')
    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    log_progress('reading document rows')
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    log_progress('reading query rows')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    log_progress('loading document embeddings')
    doc_ids, doc_texts, doc_embeddings = load_embeddings(doc_rows)
    log_progress('loading query embeddings')
    query_ids, query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    full_relevant_queries = [
        index for index, rel in enumerate(relevant)
        if rel & embed_doc_set
    ]
    query_ids = [query_ids[index] for index in full_relevant_queries]
    query_texts = [query_texts[index] for index in full_relevant_queries]
    query_embeddings = query_embeddings[full_relevant_queries]
    relevant = [
        relevant[index] & embed_doc_set
        for index in full_relevant_queries
    ]

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    log_progress(f'loading SAE checkpoint {args.checkpoint}')
    retriever = load_retriever(
        args.checkpoint,
        device=device,
        query_feature_k_override=args.encode_query_feature_k or None,
        doc_feature_k_override=args.encode_doc_feature_k or None,
    )
    scoring = SparseDotConfig(normalize=False, score_scale=1.0)

    log_progress('encoding document latent vectors')
    doc_vectors = encode_sparse_vectors(
        retriever.doc_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    if args.doc_active_k > 0:
        log_progress(f'clipping document latent vectors k={args.doc_active_k}')
        doc_vectors = clip_sparse_vectors(
            doc_vectors,
            active_k=args.doc_active_k,
        )
    allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        max_df = int(args.max_df_ratio * max(1, len(doc_vectors)))
        log_progress(
            'building latent DF allow-list '
            f'max_df_ratio={args.max_df_ratio:g} max_df={max_df}',
        )
        doc_df = sparse_df_counter(doc_vectors)
        allowed_query_atoms = {
            atom for atom, count in doc_df.items()
            if count <= max_df
        }
    log_progress('building latent-BM25 index')
    latent_index = build_latent_bm25_index(
        doc_vectors,
        doc_ids=doc_ids,
        tf_transform=args.latent_bm25_tf_transform,
        length_mode=args.latent_bm25_length_mode,
        k1=args.latent_bm25_k1,
        b=args.latent_bm25_b,
        idf_gamma=args.latent_bm25_idf_gamma,
    )
    log_progress(
        'latent-BM25 index built '
        f'atoms={len(latent_index.postings)} avgdl={latent_index.avgdl:.4f}',
    )

    log_progress('encoding query latent vectors')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    if args.query_active_k > 0:
        log_progress(f'clipping query latent vectors k={args.query_active_k}')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=args.query_active_k,
            allowed=allowed_query_atoms,
        )
    elif allowed_query_atoms is not None:
        log_progress('filtering query latent vectors by DF allow-list')
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=0,
            allowed=allowed_query_atoms,
        )

    log_progress('searching latent-BM25 index')
    latent_rankings, latent_stats = search_latent_bm25(
        latent_index,
        query_vectors,
        top_k=args.top_k,
        query_transform=args.latent_bm25_query_transform,
    )
    log_progress('latent-BM25 search done')

    dense_rankings: list[list[tuple[str, float]]] = []
    if not args.skip_dense:
        log_progress('running dense search')
        dense_rankings = dense_search(
            query_embeddings,
            doc_embeddings,
            doc_ids,
            top_k=args.top_k,
            batch_size=args.query_batch_size,
            device=device,
        )
        log_progress('dense search done')

    bm25_rankings: list[list[tuple[str, float]]] = []
    bm25_stats: list[dict[str, int]] = []
    bm25_diagnostics: dict[str, Any] | None = None
    if args.bm25_rankings_cache is not None:
        log_progress(f'loading BM25 rankings {args.bm25_rankings_cache}')
        bm25_rankings, bm25_diagnostics = load_bm25_rankings_cache(
            args.bm25_rankings_cache,
            query_ids=query_ids,
        )
        log_progress('BM25 rankings loaded')
    else:
        bm25 = load_or_build_bm25(
            cache_path=args.bm25_cache,
            doc_ids=doc_ids,
            doc_texts=doc_texts,
            k1=args.bm25_k1,
            b=args.bm25_b,
        )
        log_progress('running BM25 search')
        for index, text in enumerate(query_texts, start=1):
            if index % 100 == 0:
                log_progress(f'bm25 queries={index}/{len(query_texts)}')
            ranking, stats = bm25.search(text, top_k=args.top_k)
            bm25_rankings.append(ranking)
            bm25_stats.append(stats)
        log_progress('BM25 search done')

    fusion_mode = args.bm25_latent_fusion_mode
    if fusion_mode == 'checkpoint':
        fusion_mode = load_checkpoint_fusion_mode(args.checkpoint)
    bm25_latent_rrf = [
        rrf_fusion(
            [bm25_ranking, latent_ranking],
            top_k=args.top_k,
            rrf_k=args.rrf_k,
        )
        for bm25_ranking, latent_ranking in zip(bm25_rankings, latent_rankings)
    ]
    bm25_latent_score = [
        minmax_bm25_sae_fusion(
            latent_ranking,
            bm25_ranking,
            weight_sae=args.score_fusion_latent_weight,
            weight_bm25=args.score_fusion_bm25_weight,
            mode=fusion_mode,
            top_k=args.top_k,
        )
        for bm25_ranking, latent_ranking in zip(bm25_rankings, latent_rankings)
    ]

    metrics = {
        'bm25': evaluate_rankings(bm25_rankings, relevant),
        'bm25_latent_bm25_rrf': evaluate_rankings(
            bm25_latent_rrf,
            relevant,
        ),
        'bm25_latent_bm25_score_fusion': evaluate_rankings(
            bm25_latent_score,
            relevant,
        ),
        'latent_bm25': evaluate_rankings(latent_rankings, relevant),
    }
    if dense_rankings:
        bm25_dense_rrf = [
            rrf_fusion(
                [bm25_ranking, dense_ranking],
                top_k=args.top_k,
                rrf_k=args.rrf_k,
            )
            for bm25_ranking, dense_ranking in zip(bm25_rankings, dense_rankings)
        ]
        bm25_dense_score = [
            minmax_score_fusion(
                dense_ranking,
                bm25_ranking,
                weight_a=args.score_fusion_dense_weight,
                weight_b=args.score_fusion_bm25_weight,
                top_k=args.top_k,
            )
            for bm25_ranking, dense_ranking in zip(bm25_rankings, dense_rankings)
        ]
        metrics.update(
            {
                'bm25_dense_rrf': evaluate_rankings(bm25_dense_rrf, relevant),
                'bm25_dense_score_fusion': evaluate_rankings(
                    bm25_dense_score,
                    relevant,
                ),
                'dense': evaluate_rankings(dense_rankings, relevant),
            },
        )
    else:
        bm25_dense_rrf = [[] for _row in bm25_rankings]
        bm25_dense_score = [[] for _row in bm25_rankings]

    diagnostics = {
        'bm25': bm25_diagnostics or average_metrics(bm25_stats),
        'latent_bm25': average_metrics(latent_stats),
        'latent_index': {
            'avgdl': latent_index.avgdl,
            'atoms': len(latent_index.postings),
            'documents': latent_index.doc_count,
            'max_df': max(latent_index.df.values()) if latent_index.df else 0,
            'mean_doc_len': sum(latent_index.doc_len) / max(1, len(latent_index.doc_len)),
            'postings': sum(len(rows) for rows in latent_index.postings.values()),
        },
    }
    payload = {
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents_with_embeddings': len(doc_ids),
            'queries_with_embedding_and_relevance': len(query_ids),
            'top_k': args.top_k,
        },
        'diagnostics': diagnostics,
        'elapsed_seconds': time.perf_counter() - started,
        'metrics': metrics,
    }
    write_json(args.output_dir / 'm311_full_corpus_latent_bm25_eval.json', payload)
    if args.write_rankings:
        rankings_path = args.output_dir / 'm311_full_corpus_latent_bm25_rankings.jsonl'
        log_progress(f'writing rankings {rankings_path}')
        with rankings_path.open('w', encoding='utf-8') as handle:
            for index, query_id in enumerate(query_ids):
                row = {
                    'query_id': query_id,
                    'query_text': query_texts[index],
                    'relevant': sorted(relevant[index]),
                    'bm25': bm25_rankings[index],
                    'latent_bm25': latent_rankings[index],
                    'bm25_latent_bm25_rrf': bm25_latent_rrf[index],
                    'bm25_latent_bm25_score_fusion': bm25_latent_score[index],
                }
                if dense_rankings:
                    row.update(
                        {
                            'dense': dense_rankings[index],
                            'bm25_dense_rrf': bm25_dense_rrf[index],
                            'bm25_dense_score_fusion': bm25_dense_score[index],
                        },
                    )
                handle.write(json.dumps(row, sort_keys=True) + '\n')
        log_progress('rankings written')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
