#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import torch

from research_sae_common import write_json
from research_sae_m1000_sae_bm25_atoms import (
    average,
    bm25_idf,
    bm25_impact,
    canonical_query_id,
    df_diagnostics,
    encode_queries,
    load_qrels,
    load_queries,
    resolve_device,
    threshold_label,
)
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    evaluate_rankings,
    load_retriever,
)
from research_sae_m307_build_posting_surface import (
    embedding_tensor,
    sparse_to_pairs,
    validate_checkpoint,
)


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_'-]*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1000.4 smoke: test lexical BM25 tokens and SAE atoms as one '
            'unified sparse posting surface.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--qrels-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--expected-features', type=int, default=16384)
    parser.add_argument('--doc-active-k', type=int, action='append', required=True)
    parser.add_argument(
        '--query-active-k',
        type=int,
        action='append',
        required=True,
    )
    parser.add_argument(
        '--sae-df-max-ratio',
        type=float,
        action='append',
        default=[],
    )
    parser.add_argument(
        '--sae-scale',
        type=float,
        action='append',
        default=[],
    )
    parser.add_argument(
        '--admission-cap',
        type=int,
        action='append',
        default=[],
        help=(
            'Optional per-source candidate cap for unified scoring. When set, '
            'each query keeps only the top N lexical docs and top N SAE docs '
            'before combining scores. This simulates a bounded two-source '
            'admission profile without changing source scorer quality.'
        ),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--encode-batch-size', type=int, default=512)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--min-token-df', type=int, default=1)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1000_unified_posting] {message}', flush=True)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def top_heap(
    scores: Mapping[int, float],
    *,
    doc_ids: Sequence[str],
    top_k: int,
) -> list[tuple[str, float]]:
    heap: list[tuple[float, str]] = []
    for doc_index, score in scores.items():
        item = (float(score), doc_ids[doc_index])
        if len(heap) < top_k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return [(doc_id, score) for score, doc_id in sorted(heap, reverse=True)]


def load_doc_rows(path: Path) -> list[dict[str, Any]]:
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError(f'no documents in {path}')
    return rows


def load_query_texts(
    path: Path,
    *,
    dataset: str,
    query_ids: Sequence[str],
) -> list[str]:
    by_id = {
        canonical_query_id(dataset, str(row.get('id'))): str(row.get('text', ''))
        for row in read_jsonl(path)
    }
    missing = [query_id for query_id in query_ids if query_id not in by_id]
    if missing:
        raise ValueError(f'missing query text: {missing[:10]}')
    return [by_id[query_id] for query_id in query_ids]


def build_lexical_index(
    doc_rows: Sequence[dict[str, Any]],
    *,
    min_df: int,
) -> dict[str, Any]:
    doc_ids: list[str] = []
    doc_lens: list[float] = []
    doc_tfs: list[Counter[str]] = []
    df: Counter[str] = Counter()

    for row in doc_rows:
        doc_ids.append(str(row.get('id')))
        counts = Counter(tokenize(str(row.get('text', ''))))
        doc_tfs.append(counts)
        doc_lens.append(float(sum(counts.values())))
        df.update(counts)

    allowed = {term for term, count in df.items() if count >= min_df}
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    filtered_df: Counter[str] = Counter()
    for doc_index, counts in enumerate(doc_tfs):
        for term, count in counts.items():
            if term not in allowed:
                continue
            postings[term].append((doc_index, float(count)))
            filtered_df[term] += 1

    avgdl = sum(doc_lens) / max(1, len(doc_lens))
    return {
        'doc_ids': doc_ids,
        'doc_lens': doc_lens,
        'avgdl': avgdl,
        'df': filtered_df,
        'postings': postings,
    }


def lexical_rankings(
    *,
    query_texts: Sequence[str],
    index: Mapping[str, Any],
    top_k: int,
    k1: float,
    b: float,
) -> tuple[list[list[tuple[str, float]]], dict[str, float], list[dict[int, float]]]:
    doc_ids = index['doc_ids']
    df = index['df']
    doc_lens = index['doc_lens']
    avgdl = float(index['avgdl'])
    postings = index['postings']
    doc_count = len(doc_ids)
    rankings: list[list[tuple[str, float]]] = []
    score_maps: list[dict[int, float]] = []
    touched_counts: list[int] = []
    posting_counts: list[int] = []
    query_token_counts: list[int] = []

    for query_text in query_texts:
        query_terms = sorted(set(tokenize(query_text)))
        query_token_counts.append(len(query_terms))
        scores: dict[int, float] = defaultdict(float)
        postings_touched = 0
        for term in query_terms:
            term_postings = postings.get(term, [])
            if not term_postings:
                continue
            idf = bm25_idf(int(df.get(term, 0)), doc_count)
            for doc_index, tf in term_postings:
                postings_touched += 1
                scores[doc_index] += bm25_impact(
                    tf=float(tf),
                    doc_len=float(doc_lens[doc_index]),
                    avgdl=avgdl,
                    idf=idf,
                    k1=k1,
                    b=b,
                )
        rankings.append(top_heap(scores, doc_ids=doc_ids, top_k=top_k))
        score_maps.append(dict(scores))
        touched_counts.append(len(scores))
        posting_counts.append(postings_touched)

    return rankings, {
        'avg_touched_docs': average(touched_counts),
        'avg_postings_touched': average(posting_counts),
        'avg_query_terms': average(query_token_counts),
    }, score_maps


def encode_doc_vectors(
    *,
    retriever: Any,
    doc_rows: Sequence[dict[str, Any]],
    expected_dim: int,
    active_k: int,
    batch_size: int,
    device: torch.device,
) -> list[list[tuple[int, float]]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    doc_sae = retriever.doc_sae or retriever.query_sae
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    vectors: list[list[tuple[int, float]]] = []
    batch: list[torch.Tensor] = []
    for row in doc_rows:
        batch.append(
            embedding_tensor(
                row,
                expected_dim=expected_dim,
                row_kind='document',
            ),
        )
        if len(batch) >= batch_size:
            sparse = encode_sparse_vectors(
                doc_sae,
                torch.stack(batch),
                scoring=scoring,
                mode='hard',
                batch_size=batch_size,
                device=device,
            )
            vectors.extend(
                sparse_to_pairs(vector)
                for vector in clip_sparse_vectors(sparse, active_k=active_k)
            )
            batch = []
    if batch:
        sparse = encode_sparse_vectors(
            doc_sae,
            torch.stack(batch),
            scoring=scoring,
            mode='hard',
            batch_size=batch_size,
            device=device,
        )
        vectors.extend(
            sparse_to_pairs(vector)
            for vector in clip_sparse_vectors(sparse, active_k=active_k)
        )
    return vectors


def build_sae_index(
    *,
    retriever: Any,
    doc_rows: Sequence[dict[str, Any]],
    expected_dim: int,
    active_k: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    doc_ids = [str(row.get('id')) for row in doc_rows]
    vectors = encode_doc_vectors(
        retriever=retriever,
        doc_rows=doc_rows,
        expected_dim=expected_dim,
        active_k=active_k,
        batch_size=batch_size,
        device=device,
    )
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    df: Counter[int] = Counter()
    doc_lens: list[float] = []
    for doc_index, vector in enumerate(vectors):
        doc_lens.append(sum(max(0.0, value) for _atom, value in vector))
        for atom, value in vector:
            if value <= 0.0:
                continue
            postings[int(atom)].append((doc_index, float(value)))
            df[int(atom)] += 1
    avgdl = sum(doc_lens) / max(1, len(doc_lens))
    return {
        'doc_ids': doc_ids,
        'df': df,
        'doc_lens': doc_lens,
        'avgdl': avgdl,
        'postings': postings,
    }


def allowed_atoms(
    df: Mapping[int, int],
    *,
    doc_count: int,
    df_max_ratio: float,
) -> set[int] | None:
    if df_max_ratio <= 0.0:
        return None
    return {
        int(atom)
        for atom, count in df.items()
        if float(count) / max(1.0, float(doc_count)) <= df_max_ratio
    }


def sae_bm25_scores(
    *,
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    index: Mapping[str, Any],
    allowed: set[int] | None,
    top_k: int,
    k1: float,
    b: float,
    binary_query: bool,
) -> tuple[list[list[tuple[str, float]]], dict[str, float], list[dict[int, float]]]:
    doc_ids = index['doc_ids']
    df = index['df']
    doc_lens = index['doc_lens']
    avgdl = float(index['avgdl'])
    postings = index['postings']
    doc_count = len(doc_ids)
    rankings: list[list[tuple[str, float]]] = []
    score_maps: list[dict[int, float]] = []
    touched_counts: list[int] = []
    posting_counts: list[int] = []

    for query_vector in query_vectors:
        max_q = max((abs(value) for _atom, value in query_vector), default=1.0)
        scores: dict[int, float] = defaultdict(float)
        postings_touched = 0
        for atom, query_value in query_vector:
            atom = int(atom)
            if allowed is not None and atom not in allowed:
                continue
            idf = bm25_idf(int(df.get(atom, 0)), doc_count)
            query_factor = 1.0
            if not binary_query:
                query_factor = abs(float(query_value)) / max(1.0e-8, max_q)
            for doc_index, tf in postings.get(atom, []):
                postings_touched += 1
                scores[doc_index] += query_factor * bm25_impact(
                    tf=max(0.0, float(tf)),
                    doc_len=max(0.0, float(doc_lens[doc_index])),
                    avgdl=avgdl,
                    idf=idf,
                    k1=k1,
                    b=b,
                )
        rankings.append(top_heap(scores, doc_ids=doc_ids, top_k=top_k))
        score_maps.append(dict(scores))
        touched_counts.append(len(scores))
        posting_counts.append(postings_touched)

    return rankings, {
        'avg_touched_docs': average(touched_counts),
        'avg_postings_touched': average(posting_counts),
    }, score_maps


def normalize_scores(scores: Mapping[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    max_score = max(scores.values())
    if max_score <= 0.0:
        return {doc_index: 0.0 for doc_index in scores}
    return {
        doc_index: float(score) / max_score
        for doc_index, score in scores.items()
    }


def cap_scores(
    scores: Mapping[int, float],
    *,
    cap: int | None,
) -> dict[int, float]:
    if cap is None or cap <= 0 or len(scores) <= cap:
        return dict(scores)
    heap = heapq.nlargest(cap, scores.items(), key=lambda item: item[1])
    return {int(doc_index): float(score) for doc_index, score in heap}


def combine_score_maps(
    *,
    lexical_maps: Sequence[Mapping[int, float]],
    sae_maps: Sequence[Mapping[int, float]],
    doc_ids: Sequence[str],
    scale: float,
    normalize: bool,
    top_k: int,
    source_cap: int | None,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    rankings: list[list[tuple[str, float]]] = []
    touched_counts: list[int] = []
    for lexical_scores, sae_scores in zip(lexical_maps, sae_maps):
        left = normalize_scores(lexical_scores) if normalize else dict(lexical_scores)
        right = normalize_scores(sae_scores) if normalize else dict(sae_scores)
        left = cap_scores(left, cap=source_cap)
        right = cap_scores(right, cap=source_cap)
        combined: dict[int, float] = defaultdict(float)
        for doc_index, score in left.items():
            combined[doc_index] += float(score)
        for doc_index, score in right.items():
            combined[doc_index] += scale * float(score)
        rankings.append(top_heap(combined, doc_ids=doc_ids, top_k=top_k))
        touched_counts.append(len(combined))
    return rankings, {'avg_touched_docs': average(touched_counts)}


def evaluate(
    *,
    rankings: Sequence[Sequence[tuple[str, float]]],
    query_ids: Sequence[str],
    qrels: Mapping[str, set[str]],
) -> dict[str, float]:
    return evaluate_rankings(
        rankings,
        [qrels[query_id] for query_id in query_ids],
    )


def ratio_label(value: float) -> str:
    if value <= 0.0:
        return 'dfall'
    return threshold_label(value)


def float_label(value: float) -> str:
    text = f'{value:.4f}'.rstrip('0').rstrip('.')
    return text.replace('.', 'p').replace('-', 'm')


def main() -> int:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    checkpoint = validate_checkpoint(
        args.checkpoint,
        expected_dim=args.expected_dim,
        expected_features=args.expected_features,
    )
    df_max_ratios = args.sae_df_max_ratio or [0.0]
    sae_scales = args.sae_scale or [0.25, 0.5, 1.0, 2.0]
    admission_caps = [None] + [cap for cap in args.admission_cap if cap > 0]

    qrels = load_qrels(args.qrels_path, dataset=args.dataset)
    query_ids, query_embeddings = load_queries(
        args.dataset_root / 'queries.jsonl',
        dataset=args.dataset,
        qrels=qrels,
        expected_dim=args.expected_dim,
    )
    query_texts = load_query_texts(
        args.dataset_root / 'queries.jsonl',
        dataset=args.dataset,
        query_ids=query_ids,
    )
    doc_rows = load_doc_rows(args.dataset_root / 'documents.jsonl')
    retriever = load_retriever(args.checkpoint, device=device)

    log(f'build lexical index docs={len(doc_rows)}')
    lexical_index = build_lexical_index(doc_rows, min_df=args.min_token_df)
    lexical_rank, lexical_cost, lexical_maps = lexical_rankings(
        query_texts=query_texts,
        index=lexical_index,
        top_k=args.top_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    results: dict[str, Any] = {
        'lexical_bm25': {
            'source': 'lexical_bm25',
            'metrics': evaluate(
                rankings=lexical_rank,
                query_ids=query_ids,
                qrels=qrels,
            ),
            'cost': lexical_cost,
        },
    }
    log(
        'lexical_bm25 '
        f"recall@100={results['lexical_bm25']['metrics']['recall@100']:.6f} "
        f"ndcg@10={results['lexical_bm25']['metrics']['ndcg@10']:.6f}",
    )

    for doc_active_k in args.doc_active_k:
        log(f'build SAE atom index doc_active_k={doc_active_k}')
        sae_index = build_sae_index(
            retriever=retriever,
            doc_rows=doc_rows,
            expected_dim=args.expected_dim,
            active_k=doc_active_k,
            batch_size=args.encode_batch_size,
            device=device,
        )
        doc_count = len(sae_index['doc_ids'])
        sae_df_diag = df_diagnostics(sae_index['df'], doc_count=doc_count)
        for query_active_k in args.query_active_k:
            query_vectors = encode_queries(
                retriever=retriever,
                query_embeddings=query_embeddings,
                active_k=query_active_k,
                batch_size=args.encode_batch_size,
                device=device,
            )
            for df_max_ratio in df_max_ratios:
                allowed = allowed_atoms(
                    sae_index['df'],
                    doc_count=doc_count,
                    df_max_ratio=df_max_ratio,
                )
                for binary_query in (True, False):
                    sae_label = 'binary' if binary_query else 'weighted'
                    sae_rank, sae_cost, sae_maps = sae_bm25_scores(
                        query_vectors=query_vectors,
                        index=sae_index,
                        allowed=allowed,
                        top_k=args.top_k,
                        k1=args.bm25_k1,
                        b=args.bm25_b,
                        binary_query=binary_query,
                    )
                    base_key = (
                        f'sae_d{doc_active_k}_q{query_active_k}_'
                        f'{ratio_label(df_max_ratio)}_{sae_label}'
                    )
                    results[base_key] = {
                        'source': 'sae_bm25',
                        'doc_active_k': doc_active_k,
                        'query_active_k': query_active_k,
                        'sae_df_max_ratio': df_max_ratio,
                        'binary_query': binary_query,
                        'metrics': evaluate(
                            rankings=sae_rank,
                            query_ids=query_ids,
                            qrels=qrels,
                        ),
                        'cost': sae_cost,
                        'df_diagnostics': sae_df_diag,
                    }
                    log(
                        f'{base_key} '
                        f"recall@100={results[base_key]['metrics']['recall@100']:.6f} "
                        f"ndcg@10={results[base_key]['metrics']['ndcg@10']:.6f} "
                        f"touched={sae_cost.get('avg_touched_docs', 0.0):.1f}",
                    )

                    for normalize in (False, True):
                        mode = 'norm' if normalize else 'raw'
                        for scale in sae_scales:
                            for source_cap in admission_caps:
                                cap_label = (
                                    'full'
                                    if source_cap is None
                                    else f'cap{source_cap}'
                                )
                                combo_rank, combo_cost = combine_score_maps(
                                    lexical_maps=lexical_maps,
                                    sae_maps=sae_maps,
                                    doc_ids=lexical_index['doc_ids'],
                                    scale=scale,
                                    normalize=normalize,
                                    top_k=args.top_k,
                                    source_cap=source_cap,
                                )
                                key = (
                                    f'unified_{mode}_lex_sae{float_label(scale)}_'
                                    f'd{doc_active_k}_q{query_active_k}_'
                                    f'{ratio_label(df_max_ratio)}_{sae_label}_'
                                    f'{cap_label}'
                                )
                                results[key] = {
                                    'source': 'unified_lexical_sae_bm25',
                                    'normalize_scores': normalize,
                                    'sae_scale': scale,
                                    'source_admission_cap': source_cap,
                                    'doc_active_k': doc_active_k,
                                    'query_active_k': query_active_k,
                                    'sae_df_max_ratio': df_max_ratio,
                                    'binary_query': binary_query,
                                    'metrics': evaluate(
                                        rankings=combo_rank,
                                        query_ids=query_ids,
                                        qrels=qrels,
                                    ),
                                    'cost': combo_cost,
                                }
                                metrics = results[key]['metrics']
                                log(
                                    f'{key} '
                                    f"recall@100={metrics['recall@100']:.6f} "
                                    f"mrr@20={metrics['mrr@20']:.6f} "
                                    f"ndcg@10={metrics['ndcg@10']:.6f} "
                                    f"map@100={metrics['map@100']:.6f} "
                                    f'cap={cap_label} '
                                    f"touched={combo_cost.get('avg_touched_docs', 0.0):.1f}",
                                )

    output = {
        'config': {
            'dataset': args.dataset,
            'dataset_root': str(args.dataset_root),
            'qrels_path': str(args.qrels_path),
            'checkpoint': str(args.checkpoint),
            'checkpoint_info': checkpoint,
            'doc_active_k': args.doc_active_k,
            'query_active_k': args.query_active_k,
            'sae_df_max_ratio': df_max_ratios,
            'sae_scale': sae_scales,
            'admission_cap': args.admission_cap,
            'top_k': args.top_k,
            'bm25_k1': args.bm25_k1,
            'bm25_b': args.bm25_b,
            'device': str(device),
        },
        'query_count': len(query_ids),
        'doc_count': len(doc_rows),
        'results': results,
    }
    write_json(args.output_json, output)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
