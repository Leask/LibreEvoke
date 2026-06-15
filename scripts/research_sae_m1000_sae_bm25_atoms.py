#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from research_sae_common import write_json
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1000 smoke: score SAE atoms as BM25 terms, following the '
            'BM25-V visual-word retrieval analogy.'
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
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--query-batch-size', type=int, default=512)
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--df-max-ratio',
        type=float,
        action='append',
        default=[],
        help=(
            'Optional high-DF atom filter. Values <= 0 disable filtering. '
            'Can be repeated to sweep thresholds.'
        ),
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1000_sae_bm25] {message}', flush=True)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def resolve_device(name: str) -> torch.device:
    if name == 'cuda':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'mps':
        mps = getattr(torch.backends, 'mps', None)
        if mps is not None and mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(name)


def canonical_query_id(dataset: str, query_id: str) -> str:
    prefix = f'beir15:{dataset}:q:'
    if query_id.startswith(prefix):
        return query_id
    return f'{prefix}{query_id}'


def canonical_doc_id(dataset: str, doc_id: str) -> str:
    prefix = f'beir15:{dataset}:d:'
    if doc_id.startswith(prefix):
        return doc_id
    return f'{prefix}{doc_id}'


def load_qrels(path: Path, *, dataset: str) -> dict[str, set[str]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {
        canonical_query_id(dataset, str(query_id)): {
            canonical_doc_id(dataset, str(doc_id))
            for doc_id, score in values.items()
            if float(score) > 0.0
        }
        for query_id, values in payload.items()
    }


def load_queries(
    path: Path,
    *,
    dataset: str,
    qrels: dict[str, set[str]],
    expected_dim: int,
) -> tuple[list[str], torch.Tensor]:
    query_ids: list[str] = []
    embeddings: list[torch.Tensor] = []
    wanted = set(qrels)
    for row in read_jsonl(path):
        query_id = canonical_query_id(dataset, str(row.get('id')))
        if query_id not in wanted:
            continue
        query_ids.append(query_id)
        embeddings.append(
            embedding_tensor(
                row,
                expected_dim=expected_dim,
                row_kind='query',
            ),
        )
    missing = wanted - set(query_ids)
    if missing:
        raise ValueError(f'missing query embeddings: {sorted(missing)[:10]}')
    order = {query_id: index for index, query_id in enumerate(query_ids)}
    query_ids = sorted(query_ids)
    embeddings = [embeddings[order[query_id]] for query_id in query_ids]
    return query_ids, torch.stack(embeddings)


def encode_vectors(
    sae: Any,
    matrix: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    active_k: int,
) -> list[list[tuple[int, float]]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    vectors = encode_sparse_vectors(
        sae,
        matrix,
        scoring=scoring,
        mode='hard',
        batch_size=batch_size,
        device=device,
    )
    vectors = clip_sparse_vectors(vectors, active_k=active_k)
    return [sparse_to_pairs(vector) for vector in vectors]


def encode_queries(
    *,
    retriever: Any,
    query_embeddings: torch.Tensor,
    active_k: int,
    batch_size: int,
    device: torch.device,
) -> list[list[tuple[int, float]]]:
    return encode_vectors(
        retriever.query_sae,
        query_embeddings,
        active_k=active_k,
        batch_size=batch_size,
        device=device,
    )


def iter_doc_batches(
    path: Path,
    *,
    expected_dim: int,
    batch_size: int,
) -> Iterable[tuple[list[str], torch.Tensor]]:
    doc_ids: list[str] = []
    embeddings: list[torch.Tensor] = []
    for row in read_jsonl(path):
        doc_ids.append(str(row.get('id')))
        embeddings.append(
            embedding_tensor(
                row,
                expected_dim=expected_dim,
                row_kind='document',
            ),
        )
        if len(doc_ids) >= batch_size:
            yield doc_ids, torch.stack(embeddings)
            doc_ids = []
            embeddings = []
    if doc_ids:
        yield doc_ids, torch.stack(embeddings)


def bm25_idf(df: int, doc_count: int) -> float:
    return math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))


def bm25_impact(
    *,
    tf: float,
    doc_len: float,
    avgdl: float,
    idf: float,
    k1: float,
    b: float,
) -> float:
    denom = tf + k1 * (1.0 - b + b * doc_len / max(1.0e-8, avgdl))
    return idf * (tf * (k1 + 1.0)) / max(1.0e-8, denom)


def update_heap(
    heap: list[tuple[float, str]],
    *,
    score: float,
    doc_id: str,
    top_k: int,
) -> None:
    item = (float(score), doc_id)
    if len(heap) < top_k:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def build_doc_atom_index(
    *,
    retriever: Any,
    documents_path: Path,
    expected_dim: int,
    doc_active_k: int,
    doc_batch_size: int,
    encode_batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    doc_sae = retriever.doc_sae or retriever.query_sae
    doc_ids: list[str] = []
    doc_vectors: list[list[tuple[int, float]]] = []
    df: Counter[int] = Counter()
    doc_lens: list[float] = []
    docs_seen = 0

    for batch_doc_ids, batch in iter_doc_batches(
        documents_path,
        expected_dim=expected_dim,
        batch_size=doc_batch_size,
    ):
        batch_vectors = encode_vectors(
            doc_sae,
            batch,
            active_k=doc_active_k,
            batch_size=encode_batch_size,
            device=device,
        )
        for doc_id, vector in zip(batch_doc_ids, batch_vectors):
            doc_ids.append(doc_id)
            doc_vectors.append(vector)
            df.update(atom for atom, _value in vector)
            doc_lens.append(sum(max(0.0, value) for _atom, value in vector))
        docs_seen += len(batch_doc_ids)
        if docs_seen % 500000 == 0:
            log(f'doc encode docs={docs_seen}')
    if not doc_ids:
        raise ValueError(f'no documents under {documents_path}')
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for doc_index, vector in enumerate(doc_vectors):
        for atom, value in vector:
            if value > 0.0:
                postings[int(atom)].append((doc_index, float(value)))
    return {
        'doc_ids': doc_ids,
        'doc_vectors': doc_vectors,
        'df': df,
        'doc_lens': doc_lens,
        'avgdl': sum(doc_lens) / max(1, len(doc_lens)),
        'postings': postings,
    }


def dot_rankings(
    *,
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    index: dict[str, Any],
    top_k: int,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    doc_ids = index['doc_ids']
    postings = index['postings']
    rankings: list[list[tuple[str, float]]] = []
    touched_counts: list[int] = []
    for query_vector in query_vectors:
        scores: dict[int, float] = defaultdict(float)
        for atom, query_value in query_vector:
            for doc_index, doc_value in postings.get(int(atom), []):
                scores[doc_index] += float(query_value) * float(doc_value)
        heap: list[tuple[float, str]] = []
        for doc_index, score in scores.items():
            update_heap(
                heap,
                score=score,
                doc_id=doc_ids[doc_index],
                top_k=top_k,
            )
        rankings.append([
            (doc_id, score)
            for score, doc_id in sorted(heap, reverse=True)
        ])
        touched_counts.append(len(scores))
    return rankings, {'avg_touched_docs': average(touched_counts)}


def bm25_rankings(
    *,
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    index: dict[str, Any],
    top_k: int,
    k1: float,
    b: float,
    query_weighted: bool,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    doc_ids = index['doc_ids']
    df = index['df']
    doc_lens = index['doc_lens']
    avgdl = index['avgdl']
    postings = index['postings']
    doc_count = len(doc_ids)
    rankings: list[list[tuple[str, float]]] = []
    touched_counts: list[int] = []
    posting_counts: list[int] = []
    for query_vector in query_vectors:
        if query_weighted:
            max_q = max((abs(value) for _atom, value in query_vector), default=1.0)
        else:
            max_q = 1.0
        scores: dict[int, float] = defaultdict(float)
        postings_touched = 0
        for atom, query_value in query_vector:
            atom = int(atom)
            idf = bm25_idf(int(df.get(atom, 0)), doc_count)
            query_factor = abs(float(query_value)) / max(1.0e-8, max_q)
            if not query_weighted:
                query_factor = 1.0
            for doc_index, doc_tf in postings.get(atom, []):
                postings_touched += 1
                scores[doc_index] += query_factor * bm25_impact(
                    tf=max(0.0, float(doc_tf)),
                    doc_len=max(0.0, float(doc_lens[doc_index])),
                    avgdl=avgdl,
                    idf=idf,
                    k1=k1,
                    b=b,
                )
        heap: list[tuple[float, str]] = []
        for doc_index, score in scores.items():
            update_heap(
                heap,
                score=score,
                doc_id=doc_ids[doc_index],
                top_k=top_k,
            )
        rankings.append([
            (doc_id, score)
            for score, doc_id in sorted(heap, reverse=True)
        ])
        touched_counts.append(len(scores))
        posting_counts.append(postings_touched)
    return rankings, {
        'avg_touched_docs': average(touched_counts),
        'avg_postings_touched': average(posting_counts),
    }


def average(values: Sequence[int | float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    q = min(1.0, max(0.0, q))
    index = int(round((len(values) - 1) * q))
    return float(values[index])


def entropy(values: Sequence[float]) -> float:
    total = float(sum(values))
    if total <= 0.0:
        return 0.0
    result = 0.0
    for value in values:
        prob = float(value) / total
        if prob > 0.0:
            result -= prob * math.log(prob)
    return result


def zipf_slope_proxy(values: Sequence[float]) -> float:
    if len(values) < 8:
        return 0.0
    pairs: list[tuple[float, float]] = []
    for rank, value in enumerate(values, start=1):
        if value <= 0.0:
            continue
        pairs.append((math.log(float(rank)), math.log(float(value))))
    if len(pairs) < 8:
        return 0.0
    mean_x = average([x for x, _y in pairs])
    mean_y = average([y for _x, y in pairs])
    denom = sum((x - mean_x) ** 2 for x, _y in pairs)
    if denom <= 0.0:
        return 0.0
    slope = sum((x - mean_x) * (y - mean_y) for x, y in pairs) / denom
    return float(slope)


def df_diagnostics(df: Counter[int], *, doc_count: int) -> dict[str, float]:
    values = sorted((count / doc_count for count in df.values()), reverse=True)
    if not values:
        return {}
    head_1pct = values[:max(1, len(values) // 100)]
    idfs = sorted(
        (bm25_idf(count, doc_count) for count in df.values()),
    )
    mid = values[len(values) // 2]
    return {
        'active_atoms': float(len(values)),
        'doc_count': float(doc_count),
        'max_df_ratio': float(values[0]),
        'median_df_ratio': float(mid),
        'p90_df_ratio': quantile(values, 0.10),
        'p99_df_ratio': quantile(values, 0.01),
        'head_1pct_mean_df_ratio': average(head_1pct),
        'df_ratio_ge_0p5': average([1.0 if value >= 0.5 else 0.0 for value in values]),
        'df_ratio_ge_0p1': average([1.0 if value >= 0.1 else 0.0 for value in values]),
        'df_ratio_lt_0p01': average([1.0 if value < 0.01 else 0.0 for value in values]),
        'idf_min': float(idfs[0]),
        'idf_median': quantile(idfs, 0.50),
        'idf_p90': quantile(idfs, 0.90),
        'idf_p99': quantile(idfs, 0.99),
        'df_entropy': entropy(values),
        'zipf_slope_proxy': zipf_slope_proxy(values),
    }


def allowed_atoms_for_df_max(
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


def filter_query_vectors(
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    *,
    allowed_atoms: set[int] | None,
) -> list[list[tuple[int, float]]]:
    if allowed_atoms is None:
        return [list(vector) for vector in query_vectors]
    return [
        [
            (atom, value)
            for atom, value in vector
            if int(atom) in allowed_atoms
        ]
        for vector in query_vectors
    ]


def filter_diagnostics(
    *,
    df: Mapping[int, int],
    doc_count: int,
    allowed_atoms: set[int] | None,
) -> dict[str, float]:
    if allowed_atoms is None:
        return {
            'df_max_ratio_filter': 0.0,
            'allowed_atom_count': float(len(df)),
            'removed_atom_count': 0.0,
            'removed_atom_fraction': 0.0,
        }
    removed = len(df) - len(allowed_atoms)
    kept_counter = Counter({
        int(atom): int(count)
        for atom, count in df.items()
        if int(atom) in allowed_atoms
    })
    diag = df_diagnostics(kept_counter, doc_count=doc_count)
    diag.update({
        'allowed_atom_count': float(len(allowed_atoms)),
        'removed_atom_count': float(removed),
        'removed_atom_fraction': float(removed / max(1, len(df))),
    })
    return diag


def threshold_label(value: float) -> str:
    if value <= 0.0:
        return 'dfall'
    text = f'{value:.4f}'.rstrip('0').rstrip('.')
    return 'dfmax' + text.replace('.', 'p')


def evaluate(
    *,
    rankings: Sequence[Sequence[tuple[str, float]]],
    query_ids: Sequence[str],
    qrels: dict[str, set[str]],
) -> dict[str, float]:
    return evaluate_rankings(
        rankings,
        [qrels[query_id] for query_id in query_ids],
    )


def main() -> int:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    checkpoint = validate_checkpoint(
        args.checkpoint,
        expected_dim=args.expected_dim,
        expected_features=args.expected_features,
    )
    df_max_ratios = args.df_max_ratio or [0.0]
    qrels = load_qrels(args.qrels_path, dataset=args.dataset)
    query_ids, query_embeddings = load_queries(
        args.dataset_root / 'queries.jsonl',
        dataset=args.dataset,
        qrels=qrels,
        expected_dim=args.expected_dim,
    )
    retriever = load_retriever(args.checkpoint, device=device)
    results: dict[str, Any] = {}

    for doc_active_k in args.doc_active_k:
        log(f'build doc atom index doc_active_k={doc_active_k}')
        index = build_doc_atom_index(
            retriever=retriever,
            documents_path=args.dataset_root / 'documents.jsonl',
            expected_dim=args.expected_dim,
            doc_active_k=doc_active_k,
            doc_batch_size=args.doc_batch_size,
            encode_batch_size=args.query_batch_size,
            device=device,
        )
        diag = df_diagnostics(index['df'], doc_count=len(index['doc_ids']))
        for query_active_k in args.query_active_k:
            query_vectors = encode_queries(
                retriever=retriever,
                query_embeddings=query_embeddings,
                active_k=query_active_k,
                batch_size=args.query_batch_size,
                device=device,
            )
            for df_max_ratio in df_max_ratios:
                allowed_atoms = allowed_atoms_for_df_max(
                    index['df'],
                    doc_count=len(index['doc_ids']),
                    df_max_ratio=df_max_ratio,
                )
                filtered_query_vectors = filter_query_vectors(
                    query_vectors,
                    allowed_atoms=allowed_atoms,
                )
                filter_diag = filter_diagnostics(
                    df=index['df'],
                    doc_count=len(index['doc_ids']),
                    allowed_atoms=allowed_atoms,
                )
                for source in ('dot', 'bm25_binary_query', 'bm25_query_weighted'):
                    if source == 'dot':
                        rankings, cost = dot_rankings(
                            query_vectors=filtered_query_vectors,
                            index=index,
                            top_k=args.top_k,
                        )
                    else:
                        rankings, cost = bm25_rankings(
                            query_vectors=filtered_query_vectors,
                            index=index,
                            top_k=args.top_k,
                            k1=args.bm25_k1,
                            b=args.bm25_b,
                            query_weighted=(source == 'bm25_query_weighted'),
                        )
                    metrics = evaluate(
                        rankings=rankings,
                        query_ids=query_ids,
                        qrels=qrels,
                    )
                    filter_label = threshold_label(df_max_ratio)
                    key = (
                        f'd{doc_active_k}_q{query_active_k}_'
                        f'{filter_label}_{source}'
                    )
                    results[key] = {
                        'doc_active_k': doc_active_k,
                        'query_active_k': query_active_k,
                        'df_max_ratio': df_max_ratio,
                        'source': source,
                        'metrics': metrics,
                        'cost': cost,
                        'df_diagnostics': diag,
                        'filter_diagnostics': filter_diag,
                    }
                    log(
                        f'{key} '
                        f"recall@100={metrics['recall@100']:.6f} "
                        f"mrr@20={metrics['mrr@20']:.6f} "
                        f"ndcg@10={metrics['ndcg@10']:.6f} "
                        f"map@100={metrics['map@100']:.6f} "
                        f"touched={cost.get('avg_touched_docs', 0.0):.1f}",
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
            'top_k': args.top_k,
            'bm25_k1': args.bm25_k1,
            'bm25_b': args.bm25_b,
            'df_max_ratio': df_max_ratios,
            'device': str(device),
        },
        'query_count': len(query_ids),
        'results': results,
    }
    write_json(args.output_json, output)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
