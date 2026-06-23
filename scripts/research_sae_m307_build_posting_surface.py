#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from research_sae_common import tokenize, write_json
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    load_retriever,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M307 posting-level BM25+SAE training surface.',
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--qrels-path', type=Path, default=None)
    parser.add_argument(
        '--doc-id-alias-mode',
        choices=('beir_prefix', 'materialized'),
        default='beir_prefix',
        help=(
            'How qrel doc ids are normalized. beir_prefix preserves the '
            'legacy BEIR canary behavior; materialized matches ids directly '
            'against documents.jsonl, for already-namespaced MTEB roots.'
        ),
    )
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--expected-features', type=int, default=16384)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--selected-query-ids', type=Path, default=None)
    parser.add_argument('--query-shard-index', type=int, default=0)
    parser.add_argument('--query-shard-count', type=int, default=1)
    parser.add_argument('--candidate-k', type=int, default=300)
    parser.add_argument(
        '--bm25-candidate-k',
        type=int,
        default=0,
        help=(
            'Optional BM25-only candidate quota. These candidates are unioned '
            'with the fused posting heap before no-forced gate evaluation.'
        ),
    )
    parser.add_argument(
        '--sae-candidate-k',
        type=int,
        default=0,
        help=(
            'Optional SAE-only candidate quota. These candidates are unioned '
            'with the fused posting heap before no-forced gate evaluation.'
        ),
    )
    parser.add_argument('--force-positive-limit', type=int, default=0)
    parser.add_argument(
        '--no-force-positives',
        action='store_true',
        help=(
            'Do not append qrel positives that are absent from the posting '
            'candidate heap. This is required for strict generalization gates.'
        ),
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=1.0)
    parser.add_argument('--latent-weight', type=float, default=1.0)
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--latent-query-k3', type=float, default=8.0)
    parser.add_argument(
        '--latent-candidate-k',
        type=int,
        default=0,
        help='Optional latent-term-only candidate quota for M310 canaries.',
    )
    parser.add_argument(
        '--latent-fused-candidate-k',
        type=int,
        default=0,
        help='Optional BM25+latent-term candidate quota for M310 canaries.',
    )
    parser.add_argument(
        '--sae-df-cache',
        type=Path,
        default=None,
        help=(
            'Optional JSON cache for M310 SAE atom document frequencies. '
            'The cache is validated against dataset/checkpoint dimensions '
            'and doc/query active-k before it is reused.'
        ),
    )
    parser.add_argument(
        '--bm25-posting-cache',
        type=Path,
        default=None,
        help=(
            'Optional query-vocabulary-scoped JSONL cache for BM25 document '
            'token counts. The cache stores full doc length plus counts only '
            'for terms used by the selected queries, and is validated with a '
            'query vocabulary hash before reuse.'
        ),
    )
    parser.add_argument(
        '--sae-posting-cache',
        type=Path,
        default=None,
        help=(
            'Optional JSONL cache for clipped document SAE postings. The '
            'cache is validated against dataset/root/checkpoint/dimensions '
            'and doc active-k. On cache miss, latent gates build it once and '
            'reuse it for both SAE DF and posting traversal.'
        ),
    )
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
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
    parser.add_argument('--doc-batch-size', type=int, default=4096)
    parser.add_argument('--encode-batch-size', type=int, default=4096)
    parser.add_argument('--max-token-evidence', type=int, default=32)
    parser.add_argument('--max-atom-evidence', type=int, default=96)
    parser.add_argument('--sae-score-scale', type=float, default=20.0)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m307_surface] {message}', flush=True)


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


def embedding_tensor(
    row: dict[str, Any],
    *,
    expected_dim: int,
    row_kind: str,
) -> torch.Tensor:
    embedding = row.get('embedding')
    if not isinstance(embedding, list):
        raise ValueError(f'{row_kind} has no embedding: {row.get("id")}')
    if len(embedding) != expected_dim:
        raise ValueError(
            f'{row_kind} embedding dim mismatch for {row.get("id")}: '
            f'{len(embedding)} != {expected_dim}',
        )
    return torch.tensor(embedding, dtype=torch.float32)


def validate_checkpoint(
    checkpoint: Path,
    *,
    expected_dim: int,
    expected_features: int,
) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = payload.get('model') if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        raise ValueError(f'checkpoint has no model state: {checkpoint}')
    weight = state.get('query_sae.encoder.weight')
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError(f'cannot infer query SAE shape: {checkpoint}')
    features, dim = int(weight.shape[0]), int(weight.shape[1])
    if dim != expected_dim:
        raise ValueError(f'checkpoint dim mismatch: {dim} != {expected_dim}')
    if features != expected_features:
        raise ValueError(
            f'checkpoint feature mismatch: {features} != {expected_features}',
        )
    config = payload.get('config') if isinstance(payload, dict) else None
    return {
        'checkpoint': str(checkpoint),
        'd_model': dim,
        'n_features': features,
        'config': config if isinstance(config, dict) else {},
    }


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {
        str(query_id): {
            str(doc_id): float(score)
            for doc_id, score in values.items()
            if float(score) > 0.0
        }
        for query_id, values in payload.items()
    }


def load_id_aliases(path: Path) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for row in read_jsonl(path):
        row_id = str(row.get('id'))
        aliases[row_id] = row_id
        metadata = row.get('metadata') or {}
        raw_id = metadata.get('raw_id')
        if raw_id:
            raw_id = str(raw_id)
            current = aliases.get(raw_id)
            if current is not None and current != row_id:
                raise ValueError(
                    f'raw id alias collision for {raw_id}: '
                    f'{current} != {row_id}',
                )
            aliases[raw_id] = row_id
    return aliases


def normalize_qrels(
    qrels: dict[str, dict[str, float]],
    *,
    query_aliases: dict[str, str],
    doc_aliases: dict[str, str],
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    missing_queries: set[str] = set()
    missing_docs: set[str] = set()
    for raw_query_id, values in qrels.items():
        query_id = query_aliases.get(raw_query_id)
        if query_id is None:
            missing_queries.add(raw_query_id)
            continue
        row = output.setdefault(query_id, {})
        for raw_doc_id, score in values.items():
            doc_id = doc_aliases.get(raw_doc_id)
            if doc_id is None:
                missing_docs.add(raw_doc_id)
                continue
            row[doc_id] = max(float(score), row.get(doc_id, 0.0))
    if missing_queries or missing_docs:
        raise ValueError(
            'qrels id namespace mismatch: '
            f'missing_queries={sorted(missing_queries)[:10]} '
            f'missing_docs={sorted(missing_docs)[:10]}',
        )
    return {
        query_id: values
        for query_id, values in output.items()
        if values
    }


def build_beir_doc_aliases_from_qrels(
    *,
    dataset: str,
    qrels: dict[str, dict[str, float]],
) -> dict[str, str]:
    aliases: dict[str, str] = {}
    prefix = f'beir15:{dataset}:d:'
    for values in qrels.values():
        for raw_doc_id in values:
            raw_doc_id = str(raw_doc_id)
            if raw_doc_id.startswith(prefix):
                doc_id = raw_doc_id
            else:
                doc_id = f'{prefix}{raw_doc_id}'
            aliases[raw_doc_id] = doc_id
            aliases[doc_id] = doc_id
    return aliases


def load_selected_query_ids(path: Path) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            query_id = line.strip()
            if not query_id:
                continue
            if query_id in seen:
                raise ValueError(f'duplicate selected query id: {query_id}')
            seen.add(query_id)
            output.append(query_id)
    if not output:
        raise ValueError(f'empty selected query list: {path}')
    return output


def select_query_ids(
    *,
    qrels: dict[str, dict[str, float]],
    selected_query_ids: Path | None,
    query_aliases: dict[str, str],
    max_queries: int,
    shard_index: int,
    shard_count: int,
) -> list[str]:
    if shard_count <= 0:
        raise ValueError('query_shard_count must be positive')
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError('query_shard_index out of range')
    if selected_query_ids is not None:
        query_ids = []
        for raw_query_id in load_selected_query_ids(selected_query_ids):
            query_id = query_aliases.get(raw_query_id, raw_query_id)
            if query_id in qrels and qrels[query_id]:
                query_ids.append(query_id)
    else:
        query_ids = [query_id for query_id in sorted(qrels) if qrels[query_id]]
    query_ids = [
        query_id
        for index, query_id in enumerate(query_ids)
        if index % shard_count == shard_index
    ]
    if max_queries > 0:
        query_ids = query_ids[:max_queries]
    if not query_ids:
        raise ValueError('selected query set is empty')
    return query_ids


def load_queries(
    queries_path: Path,
    *,
    query_ids: Sequence[str],
    expected_dim: int,
) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    wanted = set(query_ids)
    texts: dict[str, str] = {}
    embeddings: dict[str, torch.Tensor] = {}
    for row in read_jsonl(queries_path):
        query_id = str(row.get('id'))
        if query_id not in wanted:
            continue
        texts[query_id] = str(row.get('text') or '')
        embeddings[query_id] = embedding_tensor(
            row,
            expected_dim=expected_dim,
            row_kind='query',
        )
    missing = wanted - set(embeddings)
    if missing:
        raise ValueError(f'missing query embeddings: {sorted(missing)[:5]}')
    return texts, embeddings


def validate_positive_docs(
    documents_path: Path,
    *,
    qrels: dict[str, dict[str, float]],
    query_ids: Sequence[str],
) -> dict[str, Any]:
    required = {
        doc_id
        for query_id in query_ids
        for doc_id in qrels.get(query_id, {})
    }
    found: set[str] = set()
    docs_seen = 0
    for row in read_jsonl(documents_path):
        docs_seen += 1
        doc_id = str(row.get('id'))
        if doc_id in required:
            found.add(doc_id)
            if len(found) == len(required):
                break
    missing = required - found
    if missing:
        raise ValueError(
            'qrel positives missing from materialized documents: '
            f'{sorted(missing)[:10]}',
        )
    return {
        'materialized_positive_docs': len(found),
        'positive_docs_required': len(required),
        'positive_validation_docs_seen': docs_seen,
    }


def required_positive_doc_ids(
    *,
    qrels: dict[str, dict[str, float]],
    query_ids: Sequence[str],
) -> set[str]:
    return {
        doc_id
        for query_id in query_ids
        for doc_id in qrels.get(query_id, {})
    }


def sparse_to_pairs(vector: Any) -> list[tuple[int, float]]:
    return [
        (int(index), float(value))
        for index, value in zip(
            vector.indices.detach().cpu().tolist(),
            vector.values.detach().cpu().tolist(),
        )
    ]


def load_retriever_for_args(
    args: argparse.Namespace,
    *,
    device: torch.device,
) -> Any:
    return load_retriever(
        args.checkpoint,
        device=device,
        query_feature_k_override=args.encode_query_feature_k or None,
        doc_feature_k_override=args.encode_doc_feature_k or None,
    )


def encode_query_sae(
    *,
    args: argparse.Namespace,
    query_embeddings: dict[str, torch.Tensor],
    query_ids: Sequence[str],
    active_k: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, list[tuple[int, float]]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    retriever = load_retriever_for_args(args, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    matrix = torch.stack([query_embeddings[query_id] for query_id in query_ids])
    vectors = encode_sparse_vectors(
        retriever.query_sae,
        matrix,
        scoring=scoring,
        mode='hard',
        batch_size=batch_size,
        device=device,
    )
    vectors = clip_sparse_vectors(vectors, active_k=active_k)
    return {
        query_id: sparse_to_pairs(vector)
        for query_id, vector in zip(query_ids, vectors)
    }


def build_query_indexes(
    *,
    query_ids: Sequence[str],
    query_texts: dict[str, str],
    query_sae: dict[str, list[tuple[int, float]]],
) -> tuple[
    dict[str, list[tuple[int, str]]],
    dict[int, list[tuple[int, float]]],
    dict[str, list[str]],
]:
    term_to_queries: dict[str, list[tuple[int, str]]] = defaultdict(list)
    atom_to_queries: dict[int, list[tuple[int, float]]] = defaultdict(list)
    query_terms: dict[str, list[str]] = {}
    for query_index, query_id in enumerate(query_ids):
        terms = sorted(set(tokenize(query_texts[query_id])))
        query_terms[query_id] = terms
        for term in terms:
            term_to_queries[term].append((query_index, query_id))
        for atom, value in query_sae[query_id]:
            atom_to_queries[int(atom)].append((query_index, float(value)))
    return term_to_queries, atom_to_queries, query_terms


def query_vocab_hash(query_vocab: set[str]) -> str:
    digest = hashlib.sha256()
    for term in sorted(query_vocab):
        digest.update(term.encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def bm25_posting_cache_metadata(
    args: argparse.Namespace,
    *,
    query_vocab: set[str],
) -> dict[str, Any]:
    return {
        'dataset': str(args.dataset),
        'dataset_root': str(args.dataset_root),
        'format_version': 1,
        'query_vocab_hash': query_vocab_hash(query_vocab),
        'query_vocab_size': len(query_vocab),
        'tokenizer': 'research_sae_common.tokenize',
        'writer': 'research_sae_m307_build_posting_surface',
    }


def bm25_posting_cache_meta_path(path: Path) -> Path:
    return path.with_name(f'{path.name}.meta.json')


def validate_bm25_posting_cache(
    *,
    path: Path,
    args: argparse.Namespace,
    query_vocab: set[str],
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    metadata_path = bm25_posting_cache_meta_path(path)
    if not metadata_path.exists():
        raise ValueError(f'missing BM25 posting cache metadata: {metadata_path}')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if not isinstance(metadata, dict):
        raise ValueError(f'invalid BM25 posting cache metadata: {metadata_path}')
    expected = bm25_posting_cache_metadata(args, query_vocab=query_vocab)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(
                f'BM25 posting cache metadata mismatch for {key}: '
                f'{metadata.get(key)!r} != {value!r} at {metadata_path}',
            )
    return metadata


def decode_bm25_posting_row(row: dict[str, Any]) -> tuple[str, Counter[str], int]:
    doc_id = str(row.get('id'))
    doc_len = int(row.get('len', 0))
    terms = row.get('terms')
    if doc_len < 0 or not isinstance(terms, list):
        raise ValueError(f'invalid BM25 posting cache row: {doc_id}')
    counts: Counter[str] = Counter()
    for item in terms:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f'invalid BM25 term payload for {doc_id}')
        term = str(item[0])
        count = int(item[1])
        if count > 0:
            counts[term] = count
    return doc_id, counts, doc_len


def read_bm25_posting_cache(
    *,
    path: Path,
    args: argparse.Namespace,
    query_vocab: set[str],
) -> Iterable[tuple[str, Counter[str], int]]:
    validate_bm25_posting_cache(
        path=path,
        args=args,
        query_vocab=query_vocab,
    )
    for row in read_jsonl(path):
        yield decode_bm25_posting_row(row)


def bm25_cache_positive_info(
    *,
    path: Path,
    args: argparse.Namespace,
    query_vocab: set[str],
    required_doc_ids: set[str],
    expected_doc_count: int,
) -> dict[str, Any]:
    found_required: set[str] = set()
    docs_seen = 0
    for doc_id, _counts, _doc_len in read_bm25_posting_cache(
        path=path,
        args=args,
        query_vocab=query_vocab,
    ):
        if doc_id in required_doc_ids:
            found_required.add(doc_id)
        docs_seen += 1
        if docs_seen % 500000 == 0:
            log(f'bm25 posting cache validation docs={docs_seen}')
    if docs_seen != expected_doc_count:
        raise ValueError(
            f'BM25 posting cache doc_count mismatch: '
            f'{docs_seen} != {expected_doc_count}',
        )
    missing = required_doc_ids - found_required
    if missing:
        raise ValueError(
            'qrel positives missing from BM25 posting cache: '
            f'{sorted(missing)[:10]}',
        )
    return {
        'materialized_positive_docs': len(found_required),
        'positive_docs_required': len(required_doc_ids),
        'positive_validation_docs_seen': docs_seen,
    }


def bm25_stats_from_metadata(
    metadata: dict[str, Any],
    *,
    path: Path,
) -> tuple[dict[str, int], float, int, int]:
    doc_count = int(metadata.get('doc_count', 0))
    total_len = int(metadata.get('total_len', 0))
    df_payload = metadata.get('df')
    if doc_count <= 0 or total_len < 0 or not isinstance(df_payload, dict):
        raise ValueError(f'invalid BM25 posting cache statistics: {path}')
    df = {
        str(term): int(count)
        for term, count in df_payload.items()
        if int(count) > 0
    }
    return df, total_len / max(1, doc_count), doc_count, total_len


def build_bm25_posting_cache(
    documents_path: Path,
    *,
    args: argparse.Namespace,
    query_vocab: set[str],
    required_doc_ids: set[str],
) -> tuple[dict[str, int], float, int, int, dict[str, Any]]:
    if args.bm25_posting_cache is None:
        raise ValueError('bm25_posting_cache is required')
    path = args.bm25_posting_cache
    tmp_path = path.with_name(f'{path.name}.tmp')
    tmp_meta_path = bm25_posting_cache_meta_path(tmp_path)
    final_meta_path = bm25_posting_cache_meta_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()
    if tmp_meta_path.exists():
        tmp_meta_path.unlink()

    df: Counter[str] = Counter()
    found_required: set[str] = set()
    docs_seen = 0
    total_len = 0
    with tmp_path.open('w', encoding='utf-8') as handle:
        for row in read_jsonl(documents_path):
            doc_id = str(row.get('id'))
            if doc_id in required_doc_ids:
                found_required.add(doc_id)
            counts = Counter(tokenize(str(row.get('text') or '')))
            doc_len = sum(counts.values())
            filtered = {
                term: int(count)
                for term, count in counts.items()
                if term in query_vocab and int(count) > 0
            }
            total_len += doc_len
            df.update(filtered.keys())
            docs_seen += 1
            handle.write(
                json.dumps(
                    {
                        'id': doc_id,
                        'len': doc_len,
                        'terms': [
                            [term, int(count)]
                            for term, count in sorted(filtered.items())
                        ],
                    },
                    sort_keys=True,
                )
                + '\n',
            )
            if docs_seen % 500000 == 0:
                log(f'bm25 posting cache build docs={docs_seen}')

    if docs_seen <= 0:
        raise ValueError(f'no documents found: {documents_path}')
    missing = required_doc_ids - found_required
    if missing:
        raise ValueError(
            'qrel positives missing from materialized documents: '
            f'{sorted(missing)[:10]}',
        )
    metadata = {
        **bm25_posting_cache_metadata(args, query_vocab=query_vocab),
        'df': {
            term: int(count)
            for term, count in sorted(df.items())
        },
        'doc_count': docs_seen,
        'term_df_count': len(df),
        'total_len': total_len,
    }
    tmp_meta_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    tmp_path.replace(path)
    tmp_meta_path.replace(final_meta_path)
    log(
        f'bm25 posting cache wrote path={path} '
        f'docs={docs_seen} terms={len(df)}',
    )
    positive_info = {
        'materialized_positive_docs': len(found_required),
        'positive_docs_required': len(required_doc_ids),
        'positive_validation_docs_seen': docs_seen,
    }
    return (
        dict(df),
        total_len / max(1, docs_seen),
        docs_seen,
        total_len,
        positive_info,
    )


def load_or_collect_bm25_stats(
    documents_path: Path,
    *,
    args: argparse.Namespace,
    query_vocab: set[str],
    required_doc_ids: set[str],
    k1: float,
    b: float,
) -> tuple[dict[str, int], float, int, int, dict[str, Any]]:
    if args.bm25_posting_cache is not None:
        metadata = validate_bm25_posting_cache(
            path=args.bm25_posting_cache,
            args=args,
            query_vocab=query_vocab,
        )
        if metadata is None:
            return build_bm25_posting_cache(
                documents_path,
                args=args,
                query_vocab=query_vocab,
                required_doc_ids=required_doc_ids,
            )
        bm25_df, bm25_avgdl, doc_count, total_len = bm25_stats_from_metadata(
            metadata,
            path=args.bm25_posting_cache,
        )
        log(
            f'bm25 posting cache hit path={args.bm25_posting_cache} '
            f'docs={doc_count} terms={len(bm25_df)}',
        )
        positive_info = bm25_cache_positive_info(
            path=args.bm25_posting_cache,
            args=args,
            query_vocab=query_vocab,
            required_doc_ids=required_doc_ids,
            expected_doc_count=doc_count,
        )
        return bm25_df, bm25_avgdl, doc_count, total_len, positive_info
    return collect_bm25_stats(
        documents_path,
        query_vocab=query_vocab,
        required_doc_ids=required_doc_ids,
        k1=k1,
        b=b,
    )


def collect_bm25_stats(
    documents_path: Path,
    *,
    query_vocab: set[str],
    required_doc_ids: set[str],
    k1: float,
    b: float,
) -> tuple[dict[str, int], float, int, int, dict[str, Any]]:
    df: Counter[str] = Counter()
    found_required: set[str] = set()
    docs_seen = 0
    total_len = 0
    for row in read_jsonl(documents_path):
        doc_id = str(row.get('id'))
        if doc_id in required_doc_ids:
            found_required.add(doc_id)
        tokens = tokenize(str(row.get('text') or ''))
        counts = Counter(tokens)
        total_len += sum(counts.values())
        df.update(set(counts) & query_vocab)
        docs_seen += 1
        if docs_seen % 500000 == 0:
            log(f'bm25 stats docs={docs_seen}')
    _ = k1, b
    if docs_seen <= 0:
        raise ValueError(f'no documents found: {documents_path}')
    missing = required_doc_ids - found_required
    if missing:
        raise ValueError(
            'qrel positives missing from materialized documents: '
            f'{sorted(missing)[:10]}',
        )
    positive_info = {
        'materialized_positive_docs': len(found_required),
        'positive_docs_required': len(required_doc_ids),
        'positive_validation_docs_seen': docs_seen,
    }
    return (
        dict(df),
        total_len / max(1, docs_seen),
        docs_seen,
        total_len,
        positive_info,
    )


def bm25_idf(df: int, doc_count: int) -> float:
    return math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))


def bm25_impact(
    *,
    tf: int,
    doc_len: int,
    avgdl: float,
    idf: float,
    k1: float,
    b: float,
) -> float:
    denom = tf + k1 * (1.0 - b + b * doc_len / max(1.0e-6, avgdl))
    return idf * (tf * (k1 + 1.0)) / denom


def latent_query_tf(*, query_value: float, k3: float) -> float:
    query_value = max(0.0, float(query_value))
    if query_value <= 0.0:
        return 0.0
    return (query_value * (k3 + 1.0)) / max(1.0e-9, query_value + k3)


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


def sae_posting_cache_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'checkpoint': str(args.checkpoint),
        'dataset': str(args.dataset),
        'dataset_root': str(args.dataset_root),
        'doc_active_k': int(args.doc_active_k),
        'encode_doc_feature_k': int(args.encode_doc_feature_k),
        'encode_query_feature_k': int(args.encode_query_feature_k),
        'expected_dim': int(args.expected_dim),
        'expected_features': int(args.expected_features),
        'format_version': 1,
        'sparse_dot_score_scale': 20.0,
        'writer': 'research_sae_m307_build_posting_surface',
    }


def sae_posting_cache_meta_path(path: Path) -> Path:
    return path.with_name(f'{path.name}.meta.json')


def validate_sae_posting_cache(
    *,
    path: Path,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    metadata_path = sae_posting_cache_meta_path(path)
    if not metadata_path.exists():
        raise ValueError(f'missing SAE posting cache metadata: {metadata_path}')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if not isinstance(metadata, dict):
        raise ValueError(f'invalid SAE posting cache metadata: {metadata_path}')
    expected = sae_posting_cache_metadata(args)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(
                f'SAE posting cache metadata mismatch for {key}: '
                f'{metadata.get(key)!r} != {value!r} at {metadata_path}',
            )
    return metadata


def read_sae_posting_cache(
    *,
    path: Path,
    args: argparse.Namespace,
) -> Iterable[tuple[str, list[tuple[int, float]]]]:
    validate_sae_posting_cache(path=path, args=args)
    for row in read_jsonl(path):
        doc_id = str(row.get('id'))
        atoms = row.get('atoms')
        if not isinstance(atoms, list):
            raise ValueError(f'invalid SAE posting cache row: {doc_id}')
        pairs: list[tuple[int, float]] = []
        for item in atoms:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f'invalid SAE atom payload for {doc_id}')
            pairs.append((int(item[0]), float(item[1])))
        yield doc_id, pairs


def collect_sae_df_from_posting_cache(
    *,
    path: Path,
    args: argparse.Namespace,
) -> Counter[int]:
    sae_df: Counter[int] = Counter()
    docs_seen = 0
    for _doc_id, pairs in read_sae_posting_cache(path=path, args=args):
        sae_df.update(atom for atom, _value in pairs)
        docs_seen += 1
        if docs_seen % 500000 == 0:
            log(f'sae posting cache df docs={docs_seen}')
    if docs_seen <= 0:
        raise ValueError(f'empty SAE posting cache: {path}')
    log(
        f'sae posting cache df complete docs={docs_seen} '
        f'atoms={len(sae_df)}',
    )
    return sae_df


def build_sae_posting_cache(
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> Counter[int]:
    if args.sae_posting_cache is None:
        raise ValueError('sae_posting_cache is required')

    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    path = args.sae_posting_cache
    tmp_path = path.with_name(f'{path.name}.tmp')
    tmp_meta_path = sae_posting_cache_meta_path(tmp_path)
    final_meta_path = sae_posting_cache_meta_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()
    if tmp_meta_path.exists():
        tmp_meta_path.unlink()

    retriever = load_retriever_for_args(args, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    doc_sae = retriever.doc_sae or retriever.query_sae
    sae_df: Counter[int] = Counter()
    doc_ids: list[str] = []
    doc_embeddings: list[torch.Tensor] = []
    docs_seen = 0

    def flush(handle: Any) -> None:
        nonlocal doc_ids, doc_embeddings
        if not doc_ids:
            return
        vectors = encode_sparse_vectors(
            doc_sae,
            torch.stack(doc_embeddings),
            scoring=scoring,
            mode='hard',
            batch_size=args.encode_batch_size,
            device=device,
        )
        vectors = clip_sparse_vectors(vectors, active_k=args.doc_active_k)
        for doc_id, vector in zip(doc_ids, vectors):
            pairs = sparse_to_pairs(vector)
            sae_df.update(atom for atom, _value in pairs)
            handle.write(
                json.dumps(
                    {
                        'atoms': [
                            [int(atom), float(value)]
                            for atom, value in pairs
                        ],
                        'id': doc_id,
                    },
                    sort_keys=True,
                )
                + '\n',
            )
        doc_ids = []
        doc_embeddings = []

    with tmp_path.open('w', encoding='utf-8') as handle:
        for row in read_jsonl(args.dataset_root / 'documents.jsonl'):
            doc_ids.append(str(row.get('id')))
            doc_embeddings.append(
                embedding_tensor(
                    row,
                    expected_dim=args.expected_dim,
                    row_kind='document',
                ),
            )
            docs_seen += 1
            if len(doc_ids) >= args.doc_batch_size:
                flush(handle)
            if docs_seen % 500000 == 0:
                log(f'sae posting cache build docs={docs_seen}')
        flush(handle)

    if docs_seen <= 0:
        raise ValueError(f'no documents found: {args.dataset_root}')
    metadata = {
        **sae_posting_cache_metadata(args),
        'atom_count': len(sae_df),
        'doc_count': docs_seen,
    }
    tmp_meta_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    tmp_path.replace(path)
    tmp_meta_path.replace(final_meta_path)
    log(
        f'sae posting cache wrote path={path} '
        f'docs={docs_seen} atoms={len(sae_df)}',
    )
    return sae_df


def collect_sae_df(
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> Counter[int]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    retriever = load_retriever_for_args(args, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    doc_sae = retriever.doc_sae or retriever.query_sae
    sae_df: Counter[int] = Counter()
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
            batch_size=args.encode_batch_size,
            device=device,
        )
        vectors = clip_sparse_vectors(vectors, active_k=args.doc_active_k)
        for vector in vectors:
            sae_df.update(atom for atom, _value in sparse_to_pairs(vector))
        doc_embeddings = []

    for row in read_jsonl(args.dataset_root / 'documents.jsonl'):
        doc_embeddings.append(
            embedding_tensor(
                row,
                expected_dim=args.expected_dim,
                row_kind='document',
            ),
        )
        docs_seen += 1
        if len(doc_embeddings) >= args.doc_batch_size:
            flush()
        if docs_seen % 500000 == 0:
            log(f'sae df prepass docs={docs_seen}')
    flush()
    if docs_seen <= 0:
        raise ValueError(f'no documents found: {args.dataset_root}')
    log(f'sae df prepass complete docs={docs_seen} atoms={len(sae_df)}')
    return sae_df


def sae_df_cache_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'checkpoint': str(args.checkpoint),
        'dataset': str(args.dataset),
        'dataset_root': str(args.dataset_root),
        'doc_active_k': int(args.doc_active_k),
        'encode_doc_feature_k': int(args.encode_doc_feature_k),
        'encode_query_feature_k': int(args.encode_query_feature_k),
        'expected_dim': int(args.expected_dim),
        'expected_features': int(args.expected_features),
        'latent_query_k3': float(args.latent_query_k3),
        'writer': 'research_sae_m307_build_posting_surface',
    }


def load_sae_df_cache(
    *,
    path: Path,
    args: argparse.Namespace,
) -> Counter[int] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding='utf-8'))
    metadata = payload.get('metadata')
    if not isinstance(metadata, dict):
        raise ValueError(f'invalid SAE DF cache metadata: {path}')
    expected = sae_df_cache_metadata(args)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(
                f'SAE DF cache metadata mismatch for {key}: '
                f'{metadata.get(key)!r} != {value!r} at {path}',
            )
    df_payload = payload.get('df')
    if not isinstance(df_payload, dict):
        raise ValueError(f'invalid SAE DF cache df payload: {path}')
    return Counter({
        int(atom): int(count)
        for atom, count in df_payload.items()
        if int(count) > 0
    })


def write_sae_df_cache(
    *,
    path: Path,
    args: argparse.Namespace,
    sae_df: Counter[int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'df': {
            str(int(atom)): int(count)
            for atom, count in sorted(sae_df.items())
        },
        'metadata': {
            **sae_df_cache_metadata(args),
            'atom_count': len(sae_df),
        },
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def load_or_collect_sae_df(
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> Counter[int]:
    if args.sae_df_cache is not None:
        cached = load_sae_df_cache(path=args.sae_df_cache, args=args)
        if cached is not None:
            log(
                f'sae df cache hit path={args.sae_df_cache} '
                f'atoms={len(cached)}',
            )
            return cached
    if args.sae_posting_cache is not None:
        posting_metadata = validate_sae_posting_cache(
            path=args.sae_posting_cache,
            args=args,
        )
        if posting_metadata is not None:
            log(
                f'sae posting cache hit path={args.sae_posting_cache} '
                f'docs={posting_metadata.get("doc_count")}',
            )
            sae_df = collect_sae_df_from_posting_cache(
                path=args.sae_posting_cache,
                args=args,
            )
        else:
            sae_df = build_sae_posting_cache(args=args, device=device)
        if args.sae_df_cache is not None:
            write_sae_df_cache(
                path=args.sae_df_cache,
                args=args,
                sae_df=sae_df,
            )
            log(
                f'sae df cache wrote path={args.sae_df_cache} '
                f'atoms={len(sae_df)}',
            )
        return sae_df
    sae_df = collect_sae_df(args=args, device=device)
    if args.sae_df_cache is not None:
        write_sae_df_cache(
            path=args.sae_df_cache,
            args=args,
            sae_df=sae_df,
        )
        log(
            f'sae df cache wrote path={args.sae_df_cache} '
            f'atoms={len(sae_df)}',
        )
    return sae_df


def stream_posting_candidates(
    *,
    args: argparse.Namespace,
    device: torch.device,
    query_ids: Sequence[str],
    term_to_queries: dict[str, list[tuple[int, str]]],
    atom_to_queries: dict[int, list[tuple[int, float]]],
    bm25_df: dict[str, int],
    bm25_avgdl: float,
    bm25_doc_count: int,
    sae_df_seed: Counter[int] | None = None,
) -> tuple[
    dict[str, list[list[tuple[float, str]]]],
    list[dict[str, float]],
    Counter[int],
]:
    query_vocab = set(term_to_queries)
    bm25_iter = None
    if args.bm25_posting_cache is not None:
        metadata = validate_bm25_posting_cache(
            path=args.bm25_posting_cache,
            args=args,
            query_vocab=query_vocab,
        )
        if metadata is not None:
            log(
                f'bm25 posting traversal cache hit '
                f'path={args.bm25_posting_cache} '
                f'docs={metadata.get("doc_count")}',
            )
            bm25_iter = iter(
                read_bm25_posting_cache(
                    path=args.bm25_posting_cache,
                    args=args,
                    query_vocab=query_vocab,
                ),
            )
    cache_iter = None
    if args.sae_posting_cache is not None:
        metadata = validate_sae_posting_cache(
            path=args.sae_posting_cache,
            args=args,
        )
        if metadata is not None:
            log(
                f'sae posting traversal cache hit '
                f'path={args.sae_posting_cache} '
                f'docs={metadata.get("doc_count")}',
            )
            cache_iter = iter(
                read_sae_posting_cache(path=args.sae_posting_cache, args=args),
            )
    doc_sae = None
    encode_sparse_vectors = None
    scoring = None
    if cache_iter is None:
        from diffsae import SparseDotConfig
        from diffsae.index import encode_sparse_vectors as encode_sparse_fn

        retriever = load_retriever_for_args(args, device=device)
        scoring = SparseDotConfig(normalize=True, score_scale=20.0)
        doc_sae = retriever.doc_sae or retriever.query_sae
        encode_sparse_vectors = encode_sparse_fn
    heaps: list[list[tuple[float, str]]] = [[] for _query_id in query_ids]
    bm25_heaps: list[list[tuple[float, str]]] = [
        [] for _query_id in query_ids
    ]
    sae_heaps: list[list[tuple[float, str]]] = [
        [] for _query_id in query_ids
    ]
    latent_heaps: list[list[tuple[float, str]]] = [
        [] for _query_id in query_ids
    ]
    latent_fused_heaps: list[list[tuple[float, str]]] = [
        [] for _query_id in query_ids
    ]
    stats: list[dict[str, float]] = [
        defaultdict(float) for _query_id in query_ids
    ]
    sae_df: Counter[int] = Counter(sae_df_seed or {})
    update_sae_df = sae_df_seed is None
    doc_ids: list[str] = []
    doc_embeddings: list[torch.Tensor] = []
    doc_counts_batch: list[Counter[str]] = []
    doc_lens: list[int] = []
    docs_seen = 0

    def process_doc(
        *,
        doc_id: str,
        counts: Counter[str],
        doc_len: int,
        vector_pairs: list[tuple[int, float]],
    ) -> None:
        bm25_scores: dict[int, float] = defaultdict(float)
        sae_scores: dict[int, float] = defaultdict(float)
        for term, tf in counts.items():
            query_refs = term_to_queries.get(term)
            if not query_refs:
                continue
            idf = bm25_idf(
                bm25_df.get(term, 0),
                bm25_doc_count,
            )
            impact = bm25_impact(
                tf=int(tf),
                doc_len=doc_len,
                avgdl=bm25_avgdl,
                idf=idf,
                k1=args.bm25_k1,
                b=args.bm25_b,
            )
            for query_index, _query_id in query_refs:
                bm25_scores[query_index] += impact
                stats[query_index]['bm25_posting_updates'] += 1.0
        if update_sae_df:
            sae_df.update(atom for atom, _value in vector_pairs)
        latent_scores: dict[int, float] = defaultdict(float)
        for atom, doc_value in vector_pairs:
            query_refs = atom_to_queries.get(atom)
            if not query_refs:
                continue
            idf = bm25_idf(sae_df.get(int(atom), 0), bm25_doc_count)
            for query_index, query_value in query_refs:
                sae_scores[query_index] += (
                    args.sae_score_scale
                    * float(query_value)
                    * float(doc_value)
                )
                latent_scores[query_index] += (
                    idf
                    * latent_query_tf(
                        query_value=float(query_value),
                        k3=args.latent_query_k3,
                    )
                )
                stats[query_index]['sae_posting_updates'] += 1.0
                stats[query_index]['latent_posting_updates'] += 1.0
        touched = set(bm25_scores) | set(sae_scores) | set(latent_scores)
        for query_index in touched:
            bm25_score = bm25_scores.get(query_index, 0.0)
            sae_score = sae_scores.get(query_index, 0.0)
            latent_score = latent_scores.get(query_index, 0.0)
            score = (
                args.bm25_weight * bm25_score
                + args.sae_weight * sae_score
            )
            latent_fused_score = (
                args.bm25_weight * bm25_score
                + args.latent_weight * latent_score
            )
            if score > 0.0:
                update_heap(
                    heaps[query_index],
                    score=score,
                    doc_id=doc_id,
                    top_k=args.candidate_k,
                )
            if args.bm25_candidate_k > 0 and bm25_score > 0.0:
                update_heap(
                    bm25_heaps[query_index],
                    score=bm25_score,
                    doc_id=doc_id,
                    top_k=args.bm25_candidate_k,
                )
            if args.sae_candidate_k > 0 and sae_score > 0.0:
                update_heap(
                    sae_heaps[query_index],
                    score=sae_score,
                    doc_id=doc_id,
                    top_k=args.sae_candidate_k,
                )
            if args.latent_candidate_k > 0 and latent_score > 0.0:
                update_heap(
                    latent_heaps[query_index],
                    score=latent_score,
                    doc_id=doc_id,
                    top_k=args.latent_candidate_k,
                )
            if (
                args.latent_fused_candidate_k > 0
                and latent_fused_score > 0.0
            ):
                update_heap(
                    latent_fused_heaps[query_index],
                    score=latent_fused_score,
                    doc_id=doc_id,
                    top_k=args.latent_fused_candidate_k,
                )
            stats[query_index]['accumulator_entries'] += 1.0

    def flush() -> None:
        nonlocal doc_ids, doc_embeddings, doc_counts_batch, doc_lens
        if not doc_ids:
            return
        if doc_sae is None or encode_sparse_vectors is None:
            raise ValueError('SAE encoder is not initialized')
        vectors = encode_sparse_vectors(
            doc_sae,
            torch.stack(doc_embeddings),
            scoring=scoring,
            mode='hard',
            batch_size=args.encode_batch_size,
            device=device,
        )
        vectors = clip_sparse_vectors(vectors, active_k=args.doc_active_k)
        for doc_id, counts, doc_len, vector in zip(
            doc_ids,
            doc_counts_batch,
            doc_lens,
            vectors,
        ):
            vector_pairs = sparse_to_pairs(vector)
            process_doc(
                doc_id=doc_id,
                counts=counts,
                doc_len=doc_len,
                vector_pairs=vector_pairs,
            )
        doc_ids = []
        doc_embeddings = []
        doc_counts_batch = []
        doc_lens = []

    need_document_rows = bm25_iter is None or cache_iter is None
    document_iter = (
        iter(read_jsonl(args.dataset_root / 'documents.jsonl'))
        if need_document_rows
        else None
    )

    while True:
        row = None
        if document_iter is not None:
            try:
                row = next(document_iter)
            except StopIteration:
                break
        if bm25_iter is not None:
            try:
                doc_id, counts, doc_len = next(bm25_iter)
            except StopIteration as exc:
                if row is not None:
                    raise ValueError(
                        'BM25 posting cache ended before document: '
                        f'{str(row.get("id"))}',
                    ) from exc
                break
            if row is not None and str(row.get('id')) != doc_id:
                raise ValueError(
                    f'BM25 posting cache/doc mismatch: '
                    f'{doc_id} != {str(row.get("id"))}',
                )
        else:
            if row is None:
                break
            doc_id = str(row.get('id'))
            text = str(row.get('text') or '')
            counts = Counter(tokenize(text))
            doc_len = sum(counts.values())
        if cache_iter is None:
            if row is None:
                raise ValueError(
                    'document rows are required when SAE posting cache is '
                    'not available',
                )
            doc_ids.append(doc_id)
            doc_counts_batch.append(counts)
            doc_lens.append(doc_len)
            doc_embeddings.append(
                embedding_tensor(
                    row,
                    expected_dim=args.expected_dim,
                    row_kind='document',
                ),
            )
            if len(doc_ids) >= args.doc_batch_size:
                flush()
        else:
            try:
                cache_doc_id, vector_pairs = next(cache_iter)
            except StopIteration as exc:
                raise ValueError(
                    f'SAE posting cache ended before document: {doc_id}',
                ) from exc
            if cache_doc_id != doc_id:
                raise ValueError(
                    f'SAE posting cache/doc mismatch: '
                    f'{cache_doc_id} != {doc_id}',
                )
            process_doc(
                doc_id=doc_id,
                counts=counts,
                doc_len=doc_len,
                vector_pairs=vector_pairs,
            )
        docs_seen += 1
        if docs_seen % 500000 == 0:
            log(f'posting traversal docs={docs_seen}')
    flush()
    if bm25_iter is not None:
        try:
            extra_doc_id, _counts, _doc_len = next(bm25_iter)
        except StopIteration:
            pass
        else:
            raise ValueError(f'BM25 posting cache has extra doc: {extra_doc_id}')
    if document_iter is not None and bm25_iter is not None:
        try:
            extra_row = next(document_iter)
        except StopIteration:
            pass
        else:
            raise ValueError(
                f'documents have extra doc beyond BM25 cache: '
                f'{str(extra_row.get("id"))}',
            )
    if cache_iter is not None:
        try:
            extra_doc_id, _pairs = next(cache_iter)
        except StopIteration:
            pass
        else:
            raise ValueError(f'SAE posting cache has extra doc: {extra_doc_id}')
    for row in stats:
        row['documents_seen'] = float(docs_seen)
    return {
        'fused': heaps,
        'bm25': bm25_heaps,
        'sae': sae_heaps,
        'latent': latent_heaps,
        'latent_fused': latent_fused_heaps,
    }, [dict(row) for row in stats], sae_df


def load_selected_documents(
    documents_path: Path,
    *,
    selected_doc_ids: set[str],
    expected_dim: int,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(documents_path):
        doc_id = str(row.get('id'))
        if doc_id not in selected_doc_ids:
            continue
        embedding_tensor(row, expected_dim=expected_dim, row_kind='document')
        output[doc_id] = row
        if len(output) == len(selected_doc_ids):
            break
    missing = selected_doc_ids - set(output)
    if missing:
        raise ValueError(f'missing selected docs: {sorted(missing)[:10]}')
    return output


def encode_selected_docs(
    *,
    args: argparse.Namespace,
    rows: dict[str, dict[str, Any]],
    active_k: int,
    batch_size: int,
    expected_dim: int,
    device: torch.device,
) -> dict[str, list[tuple[int, float]]]:
    from diffsae import SparseDotConfig
    from diffsae.index import encode_sparse_vectors

    retriever = load_retriever_for_args(args, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    doc_sae = retriever.doc_sae or retriever.query_sae
    doc_ids = list(rows)
    matrix = torch.stack([
        embedding_tensor(
            rows[doc_id],
            expected_dim=expected_dim,
            row_kind='selected document',
        )
        for doc_id in doc_ids
    ])
    vectors = encode_sparse_vectors(
        doc_sae,
        matrix,
        scoring=scoring,
        mode='hard',
        batch_size=batch_size,
        device=device,
    )
    vectors = clip_sparse_vectors(vectors, active_k=active_k)
    return {
        doc_id: sparse_to_pairs(vector)
        for doc_id, vector in zip(doc_ids, vectors)
    }


def selected_candidates(
    *,
    heap: Sequence[tuple[float, str]],
    relevant: set[str],
    force_positive_limit: int,
    no_force_positives: bool,
) -> tuple[list[str], set[str]]:
    ranked = [doc_id for _score, doc_id in sorted(heap, reverse=True)]
    seen = set(ranked)
    forced: set[str] = set()
    if no_force_positives:
        return ranked, forced
    positives = sorted(relevant)
    if force_positive_limit > 0:
        positives = positives[:force_positive_limit]
    for doc_id in positives:
        if doc_id not in seen:
            ranked.append(doc_id)
            seen.add(doc_id)
            forced.add(doc_id)
    return ranked, forced


def ranked_doc_ids(heap: Sequence[tuple[float, str]]) -> list[str]:
    return [doc_id for _score, doc_id in sorted(heap, reverse=True)]


def detail_bm25_tokens(
    *,
    query_terms: Sequence[str],
    doc_counts: Counter[str],
    doc_len: int,
    bm25_df: dict[str, int],
    bm25_avgdl: float,
    bm25_doc_count: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float]:
    rows: list[dict[str, Any]] = []
    score = 0.0
    for term in sorted(set(query_terms)):
        tf = int(doc_counts.get(term, 0))
        if tf <= 0:
            continue
        df = int(bm25_df.get(term, 0))
        idf = bm25_idf(df, bm25_doc_count)
        impact = bm25_impact(
            tf=tf,
            doc_len=doc_len,
            avgdl=bm25_avgdl,
            idf=idf,
            k1=args.bm25_k1,
            b=args.bm25_b,
        )
        score += impact
        rows.append({
            'df': df,
            'df_ratio': df / max(1.0, float(bm25_doc_count)),
            'idf': idf,
            'impact': impact,
            'term': term,
            'tf': tf,
        })
    rows.sort(key=lambda row: float(row['impact']), reverse=True)
    return rows[:args.max_token_evidence], score


def detail_sae_atoms(
    *,
    query_atoms: Sequence[tuple[int, float]],
    doc_atoms: Sequence[tuple[int, float]],
    sae_df: Counter[int],
    total_docs: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float, float]:
    doc_map = {int(atom): float(value) for atom, value in doc_atoms}
    rows: list[dict[str, Any]] = []
    score = 0.0
    latent_score = 0.0
    for atom, query_value in query_atoms:
        doc_value = doc_map.get(int(atom))
        if doc_value is None:
            continue
        df = int(sae_df.get(int(atom), 0))
        idf = bm25_idf(df, total_docs)
        raw = float(query_value) * float(doc_value)
        impact = args.sae_score_scale * raw
        idf_impact = impact * idf
        score += impact
        latent_score += (
            idf
            * latent_query_tf(
                query_value=float(query_value),
                k3=args.latent_query_k3,
            )
        )
        rows.append({
            'atom': int(atom),
            'df': df,
            'df_ratio': df / max(1.0, float(total_docs)),
            'doc_value': float(doc_value),
            'idf': idf,
            'idf_impact': idf_impact,
            'impact': impact,
            'query_value': float(query_value),
        })
    rows.sort(key=lambda row: abs(float(row['impact'])), reverse=True)
    return rows[:args.max_atom_evidence], score, latent_score


def build_output_rows(
    *,
    args: argparse.Namespace,
    query_ids: Sequence[str],
    query_terms: dict[str, list[str]],
    query_sae: dict[str, list[tuple[int, float]]],
    qrels: dict[str, dict[str, float]],
    heaps: dict[str, Sequence[Sequence[tuple[float, str]]]],
    traversal_stats: Sequence[dict[str, float]],
    bm25_df: dict[str, int],
    bm25_avgdl: float,
    bm25_doc_count: int,
    sae_df: Counter[int],
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected_doc_ids: set[str] = set()
    forced_by_query: dict[str, set[str]] = {}
    candidates_by_query: dict[str, list[str]] = {}
    top_posting_by_query: dict[str, set[str]] = {}
    score_by_query_doc: dict[str, dict[str, float]] = {}
    fused_heaps = heaps['fused']
    bm25_heaps = heaps.get('bm25') or [[] for _query_id in query_ids]
    sae_heaps = heaps.get('sae') or [[] for _query_id in query_ids]
    latent_heaps = heaps.get('latent') or [[] for _query_id in query_ids]
    latent_fused_heaps = (
        heaps.get('latent_fused') or [[] for _query_id in query_ids]
    )
    for query_index, query_id in enumerate(query_ids):
        heap = fused_heaps[query_index]
        relevant = set(qrels.get(query_id, {}))
        candidates, forced = selected_candidates(
            heap=heap,
            relevant=relevant,
            force_positive_limit=args.force_positive_limit,
            no_force_positives=args.no_force_positives,
        )
        candidate_seen = set(candidates)
        for source_heap in (
            bm25_heaps[query_index],
            sae_heaps[query_index],
            latent_heaps[query_index],
            latent_fused_heaps[query_index],
        ):
            for doc_id in ranked_doc_ids(source_heap):
                if doc_id in candidate_seen:
                    continue
                candidates.append(doc_id)
                candidate_seen.add(doc_id)
        candidates_by_query[query_id] = candidates
        forced_by_query[query_id] = forced
        top_source_docs = (
            set(ranked_doc_ids(heap))
            | set(ranked_doc_ids(bm25_heaps[query_index]))
            | set(ranked_doc_ids(sae_heaps[query_index]))
            | set(ranked_doc_ids(latent_heaps[query_index]))
            | set(ranked_doc_ids(latent_fused_heaps[query_index]))
        )
        top_posting_by_query[query_id] = {
            doc_id for doc_id in top_source_docs
        }
        score_by_query_doc[query_id] = {
            doc_id: float(score)
            for score, doc_id in sorted(heap, reverse=True)
        }
        selected_doc_ids.update(candidates)
    selected_docs = load_selected_documents(
        args.dataset_root / 'documents.jsonl',
        selected_doc_ids=selected_doc_ids,
        expected_dim=args.expected_dim,
    )
    selected_sae = encode_selected_docs(
        args=args,
        rows=selected_docs,
        active_k=args.doc_active_k,
        batch_size=args.encode_batch_size,
        expected_dim=args.expected_dim,
        device=device,
    )
    selected_doc_counts: dict[str, Counter[str]] = {}
    selected_doc_lens: dict[str, int] = {}
    for doc_id, doc in selected_docs.items():
        counts = Counter(tokenize(str(doc.get('text') or '')))
        selected_doc_counts[doc_id] = counts
        selected_doc_lens[doc_id] = sum(counts.values())
    log(f'prepared selected doc token counts docs={len(selected_docs)}')

    output: list[dict[str, Any]] = []
    total_positive = 0
    total_positive_candidates = 0
    for query_index, query_id in enumerate(query_ids):
        relevant = set(qrels.get(query_id, {}))
        total_positive += len(relevant)
        candidates = candidates_by_query[query_id]
        latent_docs = set(ranked_doc_ids(latent_heaps[query_index]))
        latent_fused_docs = set(
            ranked_doc_ids(latent_fused_heaps[query_index]),
        )
        positives_in_candidates = relevant & set(candidates)
        total_positive_candidates += len(positives_in_candidates)
        candidate_rows: list[dict[str, Any]] = []
        for doc_id in candidates:
            doc_counts = selected_doc_counts[doc_id]
            doc_len = selected_doc_lens[doc_id]
            bm25_tokens, bm25_score = detail_bm25_tokens(
                query_terms=query_terms[query_id],
                doc_counts=doc_counts,
                doc_len=doc_len,
                bm25_df=bm25_df,
                bm25_avgdl=bm25_avgdl,
                bm25_doc_count=bm25_doc_count,
                args=args,
            )
            sae_atoms, sae_score, latent_score = detail_sae_atoms(
                query_atoms=query_sae[query_id],
                doc_atoms=selected_sae[doc_id],
                sae_df=sae_df,
                total_docs=bm25_doc_count,
                args=args,
            )
            posting_score = (
                args.bm25_weight * bm25_score
                + args.sae_weight * sae_score
            )
            latent_posting_score = (
                args.bm25_weight * bm25_score
                + args.latent_weight * latent_score
            )
            candidate_rows.append({
                'bm25_score': bm25_score,
                'bm25_tokens': bm25_tokens,
                'doc_id': doc_id,
                'label': 1.0 if doc_id in relevant else 0.0,
                'latent_posting_score': latent_posting_score,
                'latent_score': latent_score,
                'posting_score': posting_score,
                'posting_traversal_score': (
                    score_by_query_doc[query_id].get(doc_id, 0.0)
                ),
                'sae_atoms': sae_atoms,
                'sae_score': sae_score,
                'source_flags': {
                    'forced_positive': doc_id in forced_by_query[query_id],
                    'from_top_posting': (
                        doc_id in top_posting_by_query[query_id]
                    ),
                    'from_latent': doc_id in latent_docs,
                    'from_latent_fused': doc_id in latent_fused_docs,
                },
            })
        candidate_rows.sort(
            key=lambda row: (
                float(row['posting_score']),
                str(row['doc_id']),
            ),
            reverse=True,
        )
        output.append({
            'candidates': candidate_rows,
            'dataset': args.dataset,
            'diagnostics': {
                **traversal_stats[query_index],
                'candidate_count': len(candidate_rows),
                'forced_positive_count': len(forced_by_query[query_id]),
                'positive_candidate_count': len(positives_in_candidates),
                'positive_count': len(relevant),
                'top_posting_count': len(top_posting_by_query[query_id]),
            },
            'query_id': query_id,
            'query_sae_atoms': [
                [int(atom), float(value)]
                for atom, value in query_sae[query_id]
            ],
            'query_terms': query_terms[query_id],
            'relevant': sorted(relevant),
        })
    summary = {
        'positive_candidate_count': total_positive_candidates,
        'positive_count': total_positive,
        'positive_coverage': (
            total_positive_candidates / max(1.0, float(total_positive))
        ),
        'query_count': len(query_ids),
        'selected_doc_count': len(selected_doc_ids),
    }
    return output, summary


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    args.output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_info = validate_checkpoint(
        args.checkpoint,
        expected_dim=args.expected_dim,
        expected_features=args.expected_features,
    )
    qrels_path = args.qrels_path or (args.dataset_root / 'quality_qrels.json')
    raw_qrels = load_qrels(qrels_path)
    query_aliases = load_id_aliases(args.dataset_root / 'queries.jsonl')
    if args.doc_id_alias_mode == 'materialized':
        doc_aliases = load_id_aliases(args.dataset_root / 'documents.jsonl')
    else:
        doc_aliases = build_beir_doc_aliases_from_qrels(
            dataset=args.dataset,
            qrels=raw_qrels,
        )
    qrels = normalize_qrels(
        raw_qrels,
        query_aliases=query_aliases,
        doc_aliases=doc_aliases,
    )
    query_ids = select_query_ids(
        qrels=qrels,
        selected_query_ids=args.selected_query_ids,
        query_aliases=query_aliases,
        max_queries=args.max_queries,
        shard_index=args.query_shard_index,
        shard_count=args.query_shard_count,
    )
    query_texts, query_embeddings = load_queries(
        args.dataset_root / 'queries.jsonl',
        query_ids=query_ids,
        expected_dim=args.expected_dim,
    )
    query_sae = encode_query_sae(
        args=args,
        query_embeddings=query_embeddings,
        query_ids=query_ids,
        active_k=args.query_active_k,
        batch_size=args.encode_batch_size,
        device=device,
    )
    term_to_queries, atom_to_queries, query_terms = build_query_indexes(
        query_ids=query_ids,
        query_texts=query_texts,
        query_sae=query_sae,
    )
    query_vocab = set(term_to_queries)
    log(
        f'collecting BM25 stats dataset={args.dataset} '
        f'queries={len(query_ids)} vocab={len(query_vocab)}',
    )
    positive_doc_ids = required_positive_doc_ids(
        qrels=qrels,
        query_ids=query_ids,
    )
    (
        bm25_df,
        bm25_avgdl,
        bm25_doc_count,
        token_count,
        positive_doc_info,
    ) = load_or_collect_bm25_stats(
        args.dataset_root / 'documents.jsonl',
        args=args,
        query_vocab=query_vocab,
        required_doc_ids=positive_doc_ids,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    sae_df_seed: Counter[int] | None = None
    if args.latent_candidate_k > 0 or args.latent_fused_candidate_k > 0:
        log(f'sae df prepass for latent BM25 dataset={args.dataset}')
        sae_df_seed = load_or_collect_sae_df(args=args, device=device)
    log(f'posting traversal dataset={args.dataset}')
    heaps, traversal_stats, sae_df = stream_posting_candidates(
        args=args,
        device=device,
        query_ids=query_ids,
        term_to_queries=term_to_queries,
        atom_to_queries=atom_to_queries,
        bm25_df=bm25_df,
        bm25_avgdl=bm25_avgdl,
        bm25_doc_count=bm25_doc_count,
        sae_df_seed=sae_df_seed,
    )
    log(f'building detailed rows dataset={args.dataset}')
    rows, row_summary = build_output_rows(
        args=args,
        query_ids=query_ids,
        query_terms=query_terms,
        query_sae=query_sae,
        qrels=qrels,
        heaps=heaps,
        traversal_stats=traversal_stats,
        bm25_df=bm25_df,
        bm25_avgdl=bm25_avgdl,
        bm25_doc_count=bm25_doc_count,
        sae_df=sae_df,
        device=device,
    )
    if not rows:
        raise ValueError('M307 builder produced no rows')
    empty_rows = [
        row['query_id']
        for row in rows
        if not row.get('candidates')
    ]
    if empty_rows:
        raise ValueError(f'empty candidate rows: {empty_rows[:10]}')
    row_count = write_jsonl(args.output_root / 'posting_surface.jsonl', rows)
    summary = {
        **row_summary,
        **positive_doc_info,
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'bm25_avgdl': bm25_avgdl,
        'bm25_doc_count': bm25_doc_count,
        'bm25_posting_cache': (
            str(args.bm25_posting_cache)
            if args.bm25_posting_cache is not None
            else None
        ),
        'checkpoint': checkpoint_info,
        'dataset': args.dataset,
        'doc_aliases': len(doc_aliases),
        'doc_alias_mode': 'beir_qrels_materialized_fast_path',
        'output_rows': row_count,
        'query_aliases': len(query_aliases),
        'qrels_path': str(qrels_path),
        'sae_df_cache': (
            str(args.sae_df_cache)
            if args.sae_df_cache is not None
            else None
        ),
        'sae_df_atoms': len(sae_df),
        'sae_posting_cache': (
            str(args.sae_posting_cache)
            if args.sae_posting_cache is not None
            else None
        ),
        'token_count': token_count,
        'writer': 'research_sae_m307_build_posting_surface',
    }
    write_json(args.output_root / 'posting_surface_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
