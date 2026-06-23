#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
import pickle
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
    parser.add_argument(
        '--sparse-search-batch-size',
        type=int,
        default=256,
        help='Query batch size for C++/production sparse index search.',
    )
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
        help=(
            'Sparse search backend. auto prefers the production C++ batch '
            'backend when diffsae-codex exposes it, then falls back to the '
            'portable Python backend.'
        ),
    )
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
            'Optional query-time SAE atom DF cap. Values below 1.0 remove '
            'query atoms whose document frequency after doc clipping exceeds '
            'this corpus ratio.'
        ),
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--score-fusion-sae-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-dense-weight', type=float, default=1.0)
    parser.add_argument(
        '--sparse-dot-idf-mode',
        choices=['none', 'query', 'symmetric'],
        default='none',
        help=(
            'Optional detached IDF weighting for SAE sparse-dot evaluation. '
            'query applies idf^gamma to query sparse values only; symmetric '
            'applies idf^(gamma/2) to query and document values.'
        ),
    )
    parser.add_argument('--sparse-dot-idf-gamma', type=float, default=0.0)
    parser.add_argument(
        '--bm25-sae-fusion-mode',
        choices=['additive', 'residual', 'excess', 'checkpoint'],
        default='checkpoint',
        help=(
            'BM25+SAE score-fusion geometry. checkpoint reuses '
            'fusion_bm25_mode from the SAE checkpoint config when present.'
        ),
    )
    parser.add_argument(
        '--bm25-sae-fixed-policy',
        action='append',
        default=[],
        help=(
            'Named BM25+SAE policy to emit in addition to the checkpoint '
            'fusion. Format: name:mode:bm25_weight:bm25_candidate_limit. '
            'Supported modes: additive, residual, excess.'
        ),
    )
    parser.add_argument('--write-rankings', action='store_true')
    parser.add_argument(
        '--bm25-cache',
        type=Path,
        default=None,
        help='Optional pickle cache for the full-corpus BM25 index.',
    )
    parser.add_argument(
        '--bm25-rankings-cache',
        type=Path,
        default=None,
        help=(
            'Optional rankings JSONL produced by this evaluator. When set, '
            'BM25 rankings are reused instead of recomputed.'
        ),
    )
    parser.add_argument(
        '--skip-sae',
        action='store_true',
        help='Evaluate only BM25, dense, and BM25+dense controls.',
    )
    return parser.parse_args()


def log_progress(message: str) -> None:
    print(f'[m110_eval] {message}', flush=True)


def resolve_torch_device(requested: str) -> torch.device:
    if requested == 'cuda':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if requested == 'mps':
        mps = getattr(torch.backends, 'mps', None)
        if mps is not None and mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(requested)


def parse_fixed_policy(value: str) -> tuple[str, str, float, int]:
    parts = value.split(':')
    if len(parts) != 4:
        raise ValueError(
            'fixed policy must use '
            'name:mode:bm25_weight:bm25_candidate_limit',
        )
    name, mode, weight_text, limit_text = parts
    if not name:
        raise ValueError(f'fixed policy has empty name: {value}')
    if mode not in {'additive', 'residual', 'excess'}:
        raise ValueError(f'unsupported fixed policy mode: {mode}')
    weight = float(weight_text)
    limit = int(limit_text)
    if limit < 0:
        raise ValueError(f'negative fixed policy BM25 limit: {value}')
    return name, mode, weight, limit


def build_sparse_index(
    *,
    backend: str,
    vectors: Sequence[Any],
    scoring: Any,
    doc_ids: Sequence[str],
) -> tuple[Any, str]:
    from diffsae.index import SparseInvertedIndex

    if backend in {'auto', 'production'}:
        try:
            from diffsae.index import ProductionSparseInvertedIndex

            return (
                ProductionSparseInvertedIndex.from_sparse_vectors(
                    vectors,
                    scoring=scoring,
                    doc_ids=doc_ids,
                ),
                'production',
            )
        except Exception as exc:  # noqa: BLE001
            if backend == 'production':
                raise
            log_progress(f'production sparse backend unavailable: {exc}')

    return (
        SparseInvertedIndex.from_sparse_vectors(
            vectors,
            scoring=scoring,
            doc_ids=doc_ids,
        ),
        'python',
    )


def search_sparse_index(
    *,
    sparse_index: Any,
    backend_name: str,
    query_vectors: Sequence[Any],
    top_k: int,
    batch_size: int,
) -> tuple[list[list[tuple[str, float]]], list[dict[str, float]]]:
    rankings: list[list[tuple[str, float]]] = []
    stats: list[dict[str, float]] = []

    if backend_name == 'production' and hasattr(
        sparse_index,
        'search_many_with_stats',
    ):
        for start in range(0, len(query_vectors), batch_size):
            end = min(start + batch_size, len(query_vectors))
            log_progress(f'sparse queries={end}/{len(query_vectors)}')
            rows, row_stats = sparse_index.search_many_with_stats(
                query_vectors[start:end],
                top_k=top_k,
            )
            for result, stat in zip(rows, row_stats):
                rankings.append(
                    stable_ranked_pairs(
                        [
                            (str(row.doc_id), float(row.score))
                            for row in result
                        ],
                        top_k=top_k,
                    ),
                )
                stats.append(
                    {
                        'postings_touched': float(stat.postings_touched),
                        'accumulator_entries': float(stat.accumulator_entries),
                        'elapsed_sec': float(stat.elapsed_sec),
                    },
                )
        return rankings, stats

    for index, vector in enumerate(query_vectors, start=1):
        if index % 100 == 0:
            log_progress(f'sparse queries={index}/{len(query_vectors)}')
        result = sparse_index.search_with_stats(vector, top_k=top_k)
        rankings.append(
            stable_ranked_pairs(
                [
                    (str(row.doc_id), float(row.score))
                    for row in result.results
                ],
                top_k=top_k,
            ),
        )
        stats.append(
            {
                'postings_touched': float(result.stats.postings_touched),
                'accumulator_entries': float(
                    result.stats.accumulator_entries,
                ),
                'elapsed_sec': float(result.stats.elapsed_sec),
            },
        )
    return rankings, stats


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


def stable_doc_score_topk(
    scores: dict[str, float],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    return [
        (str(doc_id), float(score))
        for doc_id, score in heapq.nsmallest(
            top_k,
            scores.items(),
            key=lambda item: (-float(item[1]), str(item[0])),
        )
    ]


def stable_ranked_pairs(
    rows: Sequence[tuple[str, float]],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    return [
        (str(doc_id), float(score))
        for doc_id, score in heapq.nsmallest(
            min(top_k, len(rows)),
            rows,
            key=lambda item: (-float(item[1]), str(item[0])),
        )
    ]


class BM25Index:
    def __init__(
        self,
        *,
        doc_ids: Sequence[str],
        doc_texts: Sequence[str],
        k1: float,
        b: float,
        progress_every: int = 100000,
    ) -> None:
        self.doc_ids = list(doc_ids)
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()
        for doc_index, text in enumerate(doc_texts):
            if doc_index > 0 and doc_index % progress_every == 0:
                log_progress(f'bm25 index docs={doc_index}/{len(doc_texts)}')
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

    def to_payload(self) -> dict[str, Any]:
        return {
            'avgdl': self.avgdl,
            'b': self.b,
            'doc_count': self.doc_count,
            'doc_ids': self.doc_ids,
            'doc_len': self.doc_len,
            'idf': self.idf,
            'k1': self.k1,
            'postings': dict(self.postings),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> 'BM25Index':
        index = cls.__new__(cls)
        index.avgdl = float(payload['avgdl'])
        index.b = float(payload['b'])
        index.doc_count = int(payload['doc_count'])
        index.doc_ids = [str(value) for value in payload['doc_ids']]
        index.doc_len = [int(value) for value in payload['doc_len']]
        index.idf = {
            str(key): float(value)
            for key, value in payload['idf'].items()
        }
        index.k1 = float(payload['k1'])
        index.postings = defaultdict(list)
        index.postings.update(payload['postings'])
        return index

    def search(
        self,
        query: str,
        *,
        top_k: int,
    ) -> tuple[list[tuple[str, float]], dict[str, int]]:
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
        best = heapq.nsmallest(
            top_k,
            scores.items(),
            key=lambda item: (-float(item[1]), self.doc_ids[int(item[0])]),
        )
        return (
            [(self.doc_ids[index], float(score)) for index, score in best],
            {
                'postings_touched': postings_touched,
                'accumulator_entries': len(scores),
            },
        )


def load_retriever(
    checkpoint: Path,
    *,
    device: torch.device,
    query_feature_k_override: int | None = None,
    doc_feature_k_override: int | None = None,
) -> Any:
    from diffsae import AdaptiveTopKSAE, DifferentiableSparseRetriever
    from diffsae import SparseDotConfig

    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    model_state = payload['model']
    d_model = config.get('d_model') or config.get('input_dim')
    if d_model is None:
        # Older checkpoints did not persist input dimensionality in config.
        # Infer it from the SAE encoder so PPLX 1024-d checkpoints do not
        # silently fall back to the legacy Snowflake 768-d shape.
        d_model = model_state['query_sae.encoder.weight'].shape[1]
    query_feature_k = (
        int(query_feature_k_override)
        if query_feature_k_override is not None
        else int(config.get('query_feature_k') or config['feature_k'])
    )
    doc_feature_k = (
        int(doc_feature_k_override)
        if doc_feature_k_override is not None
        else int(config.get('doc_feature_k') or config['feature_k'])
    )

    def make_sae(*, fixed_k: int) -> AdaptiveTopKSAE:
        return AdaptiveTopKSAE(
            d_model=int(d_model),
            n_features=int(config['n_features']),
            fixed_k=fixed_k,
            dynamic_k=False,
            k_max=max(fixed_k + 1, int(config['n_features'])),
        )

    has_separate_doc_sae = any(
        str(key).startswith('doc_sae.')
        for key in model_state
    )
    sae = make_sae(fixed_k=query_feature_k)
    doc_sae = make_sae(fixed_k=doc_feature_k) if has_separate_doc_sae else None
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        doc_sae=doc_sae,
        retrieval_k=int(config.get('retrieval_k') or 10),
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    )
    retriever.load_state_dict(model_state)
    retriever.to(device)
    retriever.eval()
    return retriever


def load_fusion_calibrator(checkpoint: Path) -> dict[str, Any] | None:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    calibrator = payload.get('fusion_calibrator')
    if not isinstance(calibrator, dict):
        return None
    if calibrator.get('type') != 'query_linear_v1':
        raise ValueError(f'unsupported fusion calibrator: {calibrator.get("type")}')
    state = calibrator.get('state_dict') or {}
    weight = state.get('linear.weight')
    bias = state.get('linear.bias')
    if weight is None or bias is None:
        raise ValueError('fusion calibrator is missing linear weights')
    return {
        'bias': bias.detach().float().reshape(-1),
        'feature_names': list(calibrator.get('feature_names') or []),
        'weight': weight.detach().float().reshape(-1),
    }


def load_checkpoint_fusion_mode(checkpoint: Path) -> str:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    mode = str(config.get('fusion_bm25_mode') or 'additive')
    if mode not in {'additive', 'residual', 'excess'}:
        raise ValueError(f'unsupported checkpoint fusion mode: {mode}')
    return mode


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


def load_or_build_bm25(
    *,
    cache_path: Path | None,
    doc_ids: Sequence[str],
    doc_texts: Sequence[str],
    k1: float,
    b: float,
) -> BM25Index:
    if cache_path is not None and cache_path.exists():
        log_progress(f'loading BM25 cache {cache_path}')
        with cache_path.open('rb') as handle:
            payload = pickle.load(handle)
        if (
            int(payload.get('doc_count', -1)) == len(doc_ids)
            and abs(float(payload.get('k1', k1)) - k1) < 1.0e-8
            and abs(float(payload.get('b', b)) - b) < 1.0e-8
        ):
            log_progress('BM25 cache loaded')
            return BM25Index.from_payload(payload)
        log_progress('BM25 cache mismatch; rebuilding')
    log_progress('building BM25 index')
    started = time.perf_counter()
    index = BM25Index(doc_ids=doc_ids, doc_texts=doc_texts, k1=k1, b=b)
    log_progress(f'BM25 index built in {time.perf_counter() - started:.2f}s')
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + '.tmp')
        log_progress(f'writing BM25 cache {cache_path}')
        with tmp_path.open('wb') as handle:
            pickle.dump(index.to_payload(), handle, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(cache_path)
        log_progress('BM25 cache written')
    return index


def load_bm25_rankings_cache(
    cache_path: Path,
    *,
    query_ids: Sequence[str],
) -> tuple[list[list[tuple[str, float]]], dict[str, Any] | None]:
    by_query: dict[str, list[tuple[str, float]]] = {}
    with cache_path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            query_id = str(row.get('query_id'))
            ranking = [
                (str(doc_id), float(score))
                for doc_id, score in row.get('bm25', [])
            ]
            by_query[query_id] = ranking

    missing = [query_id for query_id in query_ids if query_id not in by_query]
    if missing:
        raise ValueError(
            f'BM25 rankings cache is missing {len(missing)} query ids; '
            f'first missing id: {missing[0]}',
        )

    diagnostics: dict[str, Any] | None = None
    eval_path = cache_path.with_name('m110_full_corpus_index_eval.json')
    if eval_path.exists():
        payload = json.loads(eval_path.read_text(encoding='utf-8'))
        diagnostics = (payload.get('diagnostics') or {}).get('bm25')

    return ([by_query[query_id] for query_id in query_ids], diagnostics)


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
    return stable_doc_score_topk(scores, top_k=top_k)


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
    return stable_doc_score_topk(scores, top_k=top_k)


def minmax_bm25_sae_fusion(
    scored_sae: Sequence[tuple[str, float]],
    scored_bm25: Sequence[tuple[str, float]],
    *,
    weight_sae: float,
    weight_bm25: float,
    mode: str,
    top_k: int,
    bm25_candidate_limit: int | None = None,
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

    sae = normalized(scored_sae)
    bm25_values = (
        scored_bm25
        if bm25_candidate_limit is None
        else scored_bm25[:bm25_candidate_limit]
    )
    bm25 = normalized(bm25_values)
    candidates = set(sae) | set(bm25)
    scores: dict[str, float] = {}
    for doc_id in candidates:
        sae_score = sae.get(doc_id, 0.0)
        bm25_score = bm25.get(doc_id, 0.0)
        if mode == 'additive':
            bm25_part = bm25_score
        elif mode == 'residual':
            bm25_part = bm25_score * max(0.0, 1.0 - sae_score)
        elif mode == 'excess':
            bm25_part = max(0.0, bm25_score - sae_score)
        else:
            raise ValueError(f'unsupported BM25+SAE fusion mode: {mode}')
        scores[doc_id] = weight_sae * sae_score + weight_bm25 * bm25_part
    return stable_doc_score_topk(scores, top_k=top_k)


def entropy_from_scores(values: Sequence[float]) -> float:
    if not values:
        return 1.0
    tensor = torch.tensor(values, dtype=torch.float32)
    probs = torch.softmax(minmax_values(values), dim=-1)
    entropy = -(probs * probs.clamp_min(1.0e-8).log()).sum()
    return float(entropy / math.log(max(2, tensor.numel())))


def minmax_values(values: Sequence[float]) -> torch.Tensor:
    if not values:
        return torch.zeros(1, dtype=torch.float32)
    tensor = torch.tensor(values, dtype=torch.float32)
    lo = tensor.amin()
    hi = tensor.amax()
    return (tensor - lo) / (hi - lo).clamp_min(1.0e-8)


def top_gap_from_scores(values: Sequence[float]) -> float:
    norm = minmax_values(values)
    if norm.numel() < 2:
        return 1.0
    top = norm.topk(k=2).values
    return float(top[0] - top[1])


def score_span(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(max(values) - min(values))


def ranking_overlap(
    scored_a: Sequence[tuple[str, float]],
    scored_b: Sequence[tuple[str, float]],
    *,
    top_k: int,
) -> float:
    a = {doc_id for doc_id, _score in scored_a[:top_k]}
    b = {doc_id for doc_id, _score in scored_b[:top_k]}
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, min(len(a), len(b)))


def score_corr_from_rankings(
    scored_a: Sequence[tuple[str, float]],
    scored_b: Sequence[tuple[str, float]],
) -> float:
    docs = sorted({doc_id for doc_id, _score in scored_a} | {doc_id for doc_id, _score in scored_b})
    if len(docs) < 2:
        return 0.0
    a_map = {doc_id: score for doc_id, score in scored_a}
    b_map = {doc_id: score for doc_id, score in scored_b}
    a = minmax_values([a_map.get(doc_id, 0.0) for doc_id in docs])
    b = minmax_values([b_map.get(doc_id, 0.0) for doc_id in docs])
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.square().sum().sqrt() * b.square().sum().sqrt()).clamp_min(1.0e-8)
    return float((a * b).sum() / denom)


def fusion_calibrator_features(
    sae_ranking: Sequence[tuple[str, float]],
    bm25_ranking: Sequence[tuple[str, float]],
) -> torch.Tensor:
    sae_scores = [score for _doc_id, score in sae_ranking]
    bm25_scores = [score for _doc_id, score in bm25_ranking]
    return torch.tensor(
        [
            entropy_from_scores(sae_scores),
            entropy_from_scores(bm25_scores),
            top_gap_from_scores(sae_scores),
            top_gap_from_scores(bm25_scores),
            score_corr_from_rankings(sae_ranking, bm25_ranking),
            ranking_overlap(sae_ranking, bm25_ranking, top_k=10),
            score_span(sae_scores),
            score_span(bm25_scores),
        ],
        dtype=torch.float32,
    )


def calibrated_score_fusion(
    scored_sae: Sequence[tuple[str, float]],
    scored_bm25: Sequence[tuple[str, float]],
    *,
    calibrator: dict[str, Any],
    top_k: int,
) -> list[tuple[str, float]]:
    features = fusion_calibrator_features(scored_sae, scored_bm25)
    weight = calibrator['weight']
    bias = calibrator['bias']
    sae_gate = float(torch.sigmoid((features * weight).sum() + bias[0]))
    return minmax_score_fusion(
        scored_sae,
        scored_bm25,
        weight_a=sae_gate,
        weight_b=1.0 - sae_gate,
        top_k=top_k,
    )


def evaluate_rankings(
    rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
) -> dict[str, float]:
    rows = [
        ranking_metrics([doc_id for doc_id, _score in ranking], rel)
        for ranking, rel in zip(rankings, relevant)
    ]
    return average_metrics(rows)


def clip_sparse_vector(
    vector: Any,
    *,
    active_k: int,
    allowed: set[int] | None = None,
) -> Any:
    from diffsae.index import SparseVector

    indices = vector.indices
    values = vector.values
    if allowed is not None:
        mask = torch.tensor(
            [int(index) in allowed for index in indices.tolist()],
            dtype=torch.bool,
        )
        indices = indices[mask]
        values = values[mask]
    if active_k > 0 and indices.numel() > active_k:
        order = values.abs().argsort(descending=True)[:active_k]
        indices = indices[order]
        values = values[order]
    return SparseVector(
        indices=indices.cpu(),
        values=values.cpu(),
    )


def clip_sparse_vectors(
    vectors: Sequence[Any],
    *,
    active_k: int,
    allowed: set[int] | None = None,
) -> list[Any]:
    return [
        clip_sparse_vector(vector, active_k=active_k, allowed=allowed)
        for vector in vectors
    ]


def sparse_df_counter(vectors: Sequence[Any]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for vector in vectors:
        counts.update(int(index) for index in vector.indices.tolist())
    return counts


def idf_weights_from_df(
    doc_df: Counter[int],
    *,
    doc_count: int,
    gamma: float,
) -> dict[int, float]:
    if float(gamma) < 0.0:
        raise ValueError('--sparse-dot-idf-gamma must be non-negative')
    weights: dict[int, float] = {}
    total = max(1.0, float(doc_count))
    for atom, count in doc_df.items():
        df = float(count)
        idf = math.log1p((total - df + 0.5) / max(df + 0.5, 1.0e-8))
        weights[int(atom)] = max(0.0, idf) ** float(gamma)
    return weights


def weight_sparse_vectors(
    vectors: Sequence[Any],
    atom_weights: dict[int, float],
) -> list[Any]:
    from diffsae.index import SparseVector

    weighted = []
    for vector in vectors:
        indices = vector.indices.cpu()
        values = vector.values.cpu().float()
        if indices.numel() > 0:
            weights = torch.tensor(
                [atom_weights.get(int(index), 0.0) for index in indices.tolist()],
                dtype=values.dtype,
            )
            values = values * weights
        weighted.append(SparseVector(indices=indices, values=values))
    return weighted


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    device = resolve_torch_device(args.device)
    fixed_policies = [
        parse_fixed_policy(value)
        for value in args.bm25_sae_fixed_policy
    ]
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

    sae_rankings: list[list[tuple[str, float]]] = []
    sae_stats: list[dict[str, float]] = []
    fusion_calibrator: dict[str, Any] | None = None
    bm25_sae_fusion_mode = args.bm25_sae_fusion_mode
    if not args.skip_sae:
        from diffsae import SparseDotConfig
        from diffsae.index import encode_sparse_vectors

        log_progress(f'loading SAE checkpoint {args.checkpoint}')
        retriever = load_retriever(
            args.checkpoint,
            device=device,
            query_feature_k_override=args.encode_query_feature_k or None,
            doc_feature_k_override=args.encode_doc_feature_k or None,
        )
        fusion_calibrator = load_fusion_calibrator(args.checkpoint)
        if bm25_sae_fusion_mode == 'checkpoint':
            bm25_sae_fusion_mode = load_checkpoint_fusion_mode(args.checkpoint)
        log_progress(f'using BM25+SAE fusion mode: {bm25_sae_fusion_mode}')
        scoring = SparseDotConfig(normalize=True, score_scale=20.0)

        log_progress('encoding document sparse vectors')
        doc_vectors = encode_sparse_vectors(
            retriever.doc_sae,
            doc_embeddings,
            scoring=scoring,
            mode='hard',
            batch_size=args.doc_batch_size,
            device=device,
        )
        if args.doc_active_k > 0:
            log_progress(f'clipping document sparse vectors k={args.doc_active_k}')
            doc_vectors = clip_sparse_vectors(
                doc_vectors,
                active_k=args.doc_active_k,
            )
        allowed_query_atoms = None
        needs_sparse_idf = (
            str(args.sparse_dot_idf_mode) != 'none'
            and float(args.sparse_dot_idf_gamma) != 0.0
        )
        doc_df = sparse_df_counter(doc_vectors) if (
            needs_sparse_idf or args.max_df_ratio < 1.0
        ) else Counter()
        if args.max_df_ratio < 1.0:
            max_df = int(args.max_df_ratio * max(1, len(doc_vectors)))
            log_progress(
                'building SAE DF allow-list '
                f'max_df_ratio={args.max_df_ratio:g} max_df={max_df}',
            )
            allowed_query_atoms = {
                atom for atom, count in doc_df.items()
                if count <= max_df
            }
        sparse_idf_weights: dict[int, float] = {}
        if needs_sparse_idf:
            gamma = float(args.sparse_dot_idf_gamma)
            if str(args.sparse_dot_idf_mode) == 'symmetric':
                gamma *= 0.5
            sparse_idf_weights = idf_weights_from_df(
                doc_df,
                doc_count=len(doc_vectors),
                gamma=gamma,
            )
            if str(args.sparse_dot_idf_mode) == 'symmetric':
                log_progress(
                    'applying symmetric sparse-dot IDF weights to documents '
                    f'gamma={args.sparse_dot_idf_gamma:g}',
                )
                doc_vectors = weight_sparse_vectors(doc_vectors, sparse_idf_weights)
        log_progress('building sparse inverted index')
        sparse_index, sparse_backend_name = build_sparse_index(
            backend=args.sparse_index_backend,
            vectors=doc_vectors,
            scoring=scoring,
            doc_ids=doc_ids,
        )
        log_progress(
            f'using sparse index backend: {sparse_backend_name}',
        )
        log_progress('encoding query sparse vectors')
        query_vectors = encode_sparse_vectors(
            retriever.query_sae,
            query_embeddings,
            scoring=scoring,
            mode='hard',
            batch_size=args.query_batch_size,
            device=device,
        )
        if args.query_active_k > 0:
            log_progress(
                f'clipping query sparse vectors k={args.query_active_k}',
            )
            query_vectors = clip_sparse_vectors(
                query_vectors,
                active_k=args.query_active_k,
                allowed=allowed_query_atoms,
            )
        elif allowed_query_atoms is not None:
            log_progress('filtering query sparse vectors by DF allow-list')
            query_vectors = clip_sparse_vectors(
                query_vectors,
                active_k=0,
                allowed=allowed_query_atoms,
            )
        if needs_sparse_idf:
            log_progress(
                'applying sparse-dot IDF weights to queries '
                f'mode={args.sparse_dot_idf_mode} '
                f'gamma={args.sparse_dot_idf_gamma:g}',
            )
            query_vectors = weight_sparse_vectors(query_vectors, sparse_idf_weights)
        log_progress('searching sparse index')
        sae_rankings, sae_stats = search_sparse_index(
            sparse_index=sparse_index,
            backend_name=sparse_backend_name,
            query_vectors=query_vectors,
            top_k=args.top_k,
            batch_size=args.sparse_search_batch_size,
        )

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
        calibrated_score = [[] for _row in bm25_rankings]
        fixed_policy_rankings: dict[str, list[list[tuple[str, float]]]] = {}
        fusion_rrf = [
            rrf_fusion(
                [bm25_ranking, sae_ranking],
                top_k=args.top_k,
                rrf_k=args.rrf_k,
            )
            for bm25_ranking, sae_ranking in zip(bm25_rankings, sae_rankings)
        ]
        fusion_score = [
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
        for name, mode, weight, limit in fixed_policies:
            key = f'bm25_sae_policy_{name}'
            fixed_policy_rankings[key] = [
                minmax_bm25_sae_fusion(
                    sae_ranking,
                    bm25_ranking,
                    weight_sae=1.0,
                    weight_bm25=weight,
                    mode=mode,
                    top_k=args.top_k,
                    bm25_candidate_limit=limit,
                )
                for bm25_ranking, sae_ranking in zip(
                    bm25_rankings,
                    sae_rankings,
                )
            ]
        if fusion_calibrator is not None:
            calibrated_score = [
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
        for key, rankings in fixed_policy_rankings.items():
            metrics[key] = evaluate_rankings(rankings, relevant)
        if fusion_calibrator is not None:
            metrics['bm25_sae_calibrated_score_fusion'] = evaluate_rankings(
                calibrated_score,
                relevant,
            )
    else:
        fusion_rrf = [[] for _row in bm25_rankings]
        fusion_score = [[] for _row in bm25_rankings]
        calibrated_score = [[] for _row in bm25_rankings]
        fixed_policy_rankings = {}
    diagnostics = {
        'bm25': bm25_diagnostics or average_metrics(bm25_stats),
    }
    if sae_stats:
        diagnostics['sae'] = average_metrics(sae_stats)
        diagnostics['sae_sparse_dot_idf'] = {
            'gamma': float(args.sparse_dot_idf_gamma),
            'mode': str(args.sparse_dot_idf_mode),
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
    write_json(args.output_dir / 'm110_full_corpus_index_eval.json', payload)
    if args.write_rankings:
        rankings_path = args.output_dir / 'm110_full_corpus_rankings.jsonl'
        log_progress(f'writing rankings {rankings_path}')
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
                    'bm25_sae_calibrated_score_fusion': calibrated_score[index],
                }
                for key, rankings in fixed_policy_rankings.items():
                    row[key] = rankings[index]
                handle.write(json.dumps(row, sort_keys=True) + '\n')
        log_progress('rankings written')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
