#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Iterable, Sequence

import torch

from research_sae_common import write_json


DEFAULT_CORPUS_ROOT = Path(
    '/home/huoju/leask/runs/m97-stage-a-validation-v2'
    '/m21_payload_root/m97_stage_a_eval',
)
DEFAULT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/m109-diffsae-aligned-8192k64-v1'
    '/m109_diffsae_aligned_best.pt',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m110-full-corpus-index-eval-v0',
)

TOKEN_RE = re.compile(r'[a-z0-9]+')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate an M109 DiffSAE checkpoint on full-corpus sparse-index '
            'retrieval, with dense, BM25, and BM25+SAE fusion controls.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--score-fusion-sae-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-dense-weight', type=float, default=1.0)
    parser.add_argument('--write-rankings', action='store_true')
    parser.add_argument(
        '--skip-sae',
        action='store_true',
        help='Evaluate only BM25, dense, and BM25+dense controls.',
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def load_embeddings(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[str], list[str], torch.Tensor]:
    ids: list[str] = []
    texts: list[str] = []
    vectors: list[torch.Tensor] = []
    for row in rows:
        embedding = row.get('embedding')
        if not embedding:
            continue
        ids.append(str(row['id']))
        texts.append(str(row.get('text') or ''))
        vectors.append(torch.tensor(embedding, dtype=torch.float32))
    if not vectors:
        raise ValueError('no embeddings loaded')
    return ids, texts, torch.stack(vectors)


def load_queries(
    rows: Sequence[dict[str, Any]],
    qrels: dict[str, dict[str, float]],
) -> tuple[list[str], list[str], torch.Tensor, list[set[str]]]:
    ids: list[str] = []
    texts: list[str] = []
    vectors: list[torch.Tensor] = []
    relevant: list[set[str]] = []
    for row in rows:
        query_id = str(row['id'])
        embedding = row.get('embedding')
        if not embedding or query_id not in qrels:
            continue
        rel = {
            str(doc_id)
            for doc_id, score in qrels[query_id].items()
            if float(score) > 0.0
        }
        if not rel:
            continue
        ids.append(query_id)
        texts.append(str(row.get('text') or ''))
        vectors.append(torch.tensor(embedding, dtype=torch.float32))
        relevant.append(rel)
    if not vectors:
        raise ValueError('no evaluable queries loaded')
    return ids, texts, torch.stack(vectors), relevant


class BM25Index:
    def __init__(
        self,
        *,
        doc_ids: Sequence[str],
        doc_texts: Sequence[str],
        k1: float,
        b: float,
    ) -> None:
        self.doc_ids = list(doc_ids)
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()
        for doc_index, text in enumerate(doc_texts):
            counts = Counter(tokenize(text))
            length = sum(counts.values())
            self.doc_len.append(length)
            for term, tf in counts.items():
                df[term] += 1
                self.postings[term].append((doc_index, int(tf)))
        self.doc_count = len(self.doc_ids)
        self.avgdl = sum(self.doc_len) / max(1, self.doc_count)
        self.idf = {
            term: math.log(1.0 + (self.doc_count - value + 0.5) / (value + 0.5))
            for term, value in df.items()
        }

    def search(self, query: str, *, top_k: int) -> tuple[list[tuple[str, float]], dict[str, int]]:
        scores: dict[int, float] = defaultdict(float)
        postings_touched = 0
        for term in tokenize(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            postings = self.postings.get(term, ())
            postings_touched += len(postings)
            for doc_index, tf in postings:
                dl = self.doc_len[doc_index]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_index] += idf * (tf * (self.k1 + 1.0)) / denom
        best = heapq.nlargest(top_k, scores.items(), key=lambda item: item[1])
        return (
            [(self.doc_ids[index], float(score)) for index, score in best],
            {
                'postings_touched': postings_touched,
                'accumulator_entries': len(scores),
            },
        )


def load_retriever(checkpoint: Path, *, device: torch.device) -> Any:
    from diffsae import AdaptiveTopKSAE, DifferentiableSparseRetriever
    from diffsae import SparseDotConfig

    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    sae = AdaptiveTopKSAE(
        d_model=int(config.get('d_model') or config.get('input_dim') or 768),
        n_features=int(config['n_features']),
        fixed_k=int(config['feature_k']),
        dynamic_k=False,
        k_max=max(int(config['feature_k']) + 1, int(config['n_features'])),
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        retrieval_k=int(config.get('retrieval_k') or 10),
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    )
    retriever.load_state_dict(payload['model'])
    retriever.to(device)
    retriever.eval()
    return retriever


def ranking_metrics(
    ranked_doc_ids: Sequence[str],
    relevant: set[str],
    *,
    ks: Sequence[int] = (10, 20, 100),
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    rel_count = max(1, len(relevant))
    for k in ks:
        top = list(ranked_doc_ids[:k])
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in top]
        metrics[f'recall@{k}'] = sum(hits) / rel_count
        if k in (10, 20):
            rr = 0.0
            for index, hit in enumerate(hits, start=1):
                if hit:
                    rr = 1.0 / index
                    break
            metrics[f'mrr@{k}'] = rr
    top10 = list(ranked_doc_ids[:10])
    dcg = 0.0
    for index, doc_id in enumerate(top10, start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(1.0 / math.log2(index + 1) for index in range(1, min(len(relevant), 10) + 1))
    metrics['ndcg@10'] = dcg / ideal if ideal > 0.0 else 0.0
    precision_sum = 0.0
    hits_so_far = 0.0
    for index, doc_id in enumerate(ranked_doc_ids[:100], start=1):
        if doc_id in relevant:
            hits_so_far += 1.0
            precision_sum += hits_so_far / index
    metrics['map@100'] = precision_sum / rel_count
    return metrics


def average_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted(rows[0])
    return {
        key: sum(float(row[key]) for row in rows) / len(rows)
        for key in keys
    }


def dense_search(
    query_embeddings: torch.Tensor,
    doc_embeddings: torch.Tensor,
    doc_ids: Sequence[str],
    *,
    top_k: int,
    batch_size: int,
    device: torch.device,
) -> list[list[tuple[str, float]]]:
    doc = torch.nn.functional.normalize(doc_embeddings, dim=-1).to(device)
    results: list[list[tuple[str, float]]] = []
    for start in range(0, query_embeddings.size(0), batch_size):
        query = torch.nn.functional.normalize(
            query_embeddings[start: start + batch_size],
            dim=-1,
        ).to(device)
        scores = query @ doc.transpose(0, 1)
        values, indices = scores.topk(top_k, dim=-1)
        for row_values, row_indices in zip(values.cpu(), indices.cpu()):
            results.append(
                [
                    (doc_ids[int(index)], float(value))
                    for value, index in zip(row_values.tolist(), row_indices.tolist())
                ]
            )
    return results


def rrf_fusion(
    rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    top_k: int,
    rrf_k: float,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (rrf_k + rank)
    return heapq.nlargest(top_k, scores.items(), key=lambda item: item[1])


def minmax_score_fusion(
    scored_a: Sequence[tuple[str, float]],
    scored_b: Sequence[tuple[str, float]],
    *,
    weight_a: float,
    weight_b: float,
    top_k: int,
) -> list[tuple[str, float]]:
    def normalized(values: Sequence[tuple[str, float]]) -> dict[str, float]:
        if not values:
            return {}
        raw = [score for _doc_id, score in values]
        lo = min(raw)
        hi = max(raw)
        if abs(hi - lo) < 1.0e-8:
            return {doc_id: 1.0 for doc_id, _score in values}
        return {doc_id: (score - lo) / (hi - lo) for doc_id, score in values}

    a = normalized(scored_a)
    b = normalized(scored_b)
    scores: dict[str, float] = defaultdict(float)
    for doc_id, score in a.items():
        scores[doc_id] += weight_a * score
    for doc_id, score in b.items():
        scores[doc_id] += weight_b * score
    return heapq.nlargest(top_k, scores.items(), key=lambda item: item[1])


def evaluate_rankings(
    rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
) -> dict[str, float]:
    rows = [
        ranking_metrics([doc_id for doc_id, _score in ranking], rel)
        for ranking, rel in zip(rankings, relevant)
    ]
    return average_metrics(rows)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    doc_ids, doc_texts, doc_embeddings = load_embeddings(doc_rows)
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

    sae_rankings: list[list[tuple[str, float]]] = []
    sae_stats: list[dict[str, float]] = []
    if not args.skip_sae:
        from diffsae import SparseDotConfig
        from diffsae.index import SparseInvertedIndex, encode_sparse_vectors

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
        for vector in query_vectors:
            result = sparse_index.search_with_stats(vector, top_k=args.top_k)
            sae_rankings.append(
                [(str(row.doc_id), float(row.score)) for row in result.results],
            )
            sae_stats.append(
                {
                    'postings_touched': float(result.stats.postings_touched),
                    'accumulator_entries': float(result.stats.accumulator_entries),
                    'elapsed_sec': float(result.stats.elapsed_sec),
                },
            )

    dense_rankings = dense_search(
        query_embeddings,
        doc_embeddings,
        doc_ids,
        top_k=args.top_k,
        batch_size=args.query_batch_size,
        device=device,
    )

    bm25 = BM25Index(
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    bm25_rankings: list[list[tuple[str, float]]] = []
    bm25_stats: list[dict[str, int]] = []
    for text in query_texts:
        ranking, stats = bm25.search(text, top_k=args.top_k)
        bm25_rankings.append(ranking)
        bm25_stats.append(stats)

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

    metrics = {
        'bm25': evaluate_rankings(bm25_rankings, relevant),
        'bm25_dense_rrf': evaluate_rankings(bm25_dense_rrf, relevant),
        'bm25_dense_score_fusion': evaluate_rankings(
            bm25_dense_score,
            relevant,
        ),
        'dense': evaluate_rankings(dense_rankings, relevant),
    }
    if sae_rankings:
        fusion_rrf = [
            rrf_fusion(
                [bm25_ranking, sae_ranking],
                top_k=args.top_k,
                rrf_k=args.rrf_k,
            )
            for bm25_ranking, sae_ranking in zip(bm25_rankings, sae_rankings)
        ]
        fusion_score = [
            minmax_score_fusion(
                sae_ranking,
                bm25_ranking,
                weight_a=args.score_fusion_sae_weight,
                weight_b=args.score_fusion_bm25_weight,
                top_k=args.top_k,
            )
            for bm25_ranking, sae_ranking in zip(bm25_rankings, sae_rankings)
        ]
        metrics.update(
            {
                'bm25_sae_rrf': evaluate_rankings(fusion_rrf, relevant),
                'bm25_sae_score_fusion': evaluate_rankings(
                    fusion_score,
                    relevant,
                ),
                'sae': evaluate_rankings(sae_rankings, relevant),
            },
        )
    else:
        fusion_rrf = [[] for _row in bm25_rankings]
        fusion_score = [[] for _row in bm25_rankings]
    diagnostics = {
        'bm25': average_metrics(bm25_stats),
    }
    if sae_stats:
        diagnostics['sae'] = average_metrics(sae_stats)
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
    write_json(args.output_dir / 'm110_full_corpus_index_eval.json', payload)
    if args.write_rankings:
        rankings_path = args.output_dir / 'm110_full_corpus_rankings.jsonl'
        with rankings_path.open('w', encoding='utf-8') as handle:
            for index, query_id in enumerate(query_ids):
                row = {
                    'query_id': query_id,
                    'query_text': query_texts[index],
                    'relevant': sorted(relevant[index]),
                    'bm25': bm25_rankings[index],
                    'dense': dense_rankings[index],
                    'sae': sae_rankings[index] if sae_rankings else [],
                    'bm25_dense_rrf': bm25_dense_rrf[index],
                    'bm25_dense_score_fusion': bm25_dense_score[index],
                    'bm25_sae_rrf': fusion_rrf[index],
                    'bm25_sae_score_fusion': fusion_score[index],
                }
                handle.write(json.dumps(row, sort_keys=True) + '\n')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
