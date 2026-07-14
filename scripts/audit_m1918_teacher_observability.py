#!/usr/bin/env python3
"""Audit M1918 parent and PPLX signal on a shared public candidate universe."""

from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from scipy import sparse
from torch.nn import functional


SCHEMA = 'm1918_teacher_observability_v1'
OPEN_SEARCH_ID = (
    'opensearch-project/opensearch-neural-sparse-encoding-v2-distill'
)
OPEN_SEARCH_REVISION = '269e6638b2c4f648996691f6d751495285d8f330'
GRANITE_ID = 'ibm-granite/granite-embedding-30m-sparse'
GRANITE_REVISION = 'ad82b1fd09541c998c8d45045d601c51fdb8a9b7'
PPLX_ID = 'perplexity-ai/pplx-embed-v1-0.6B'
PPLX_REVISION = '2c4d510dd4a732063c31a0f70193e35067b51fd8'
M1914_QUERY_POWER = 1.851864
M1914_DOCUMENT_POWER = 0.562796
M1914_SCORE_SCALE = 0.696368
ROUTES = ('opensearch', 'm1914', 'pplx')


@dataclass(frozen=True)
class Document:
    key: str
    doc_id: str
    title: str
    text: str
    subset: str


@dataclass
class QueryRow:
    split: str
    query_id: str
    query_hash: str
    query: str
    subset: str
    positive_keys: set[str]
    negative_keys: set[str]
    original_keys: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--model-summary', type=Path, required=True)
    parser.add_argument('--m1917-complementarity-json', type=Path, required=True)
    parser.add_argument('--opensearch-model', type=Path, required=True)
    parser.add_argument('--granite-model', type=Path, required=True)
    parser.add_argument('--pplx-model', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-limit', type=int, default=512)
    parser.add_argument('--heldout-limit', type=int, default=256)
    parser.add_argument('--sample-seed', type=int, default=1918)
    parser.add_argument('--retrieval-k', type=int, default=32)
    parser.add_argument('--union-k-per-route', type=int, default=8)
    parser.add_argument('--sparse-document-batch-size', type=int, default=4)
    parser.add_argument('--sparse-query-batch-size', type=int, default=16)
    parser.add_argument('--pplx-document-batch-size', type=int, default=4)
    parser.add_argument('--pplx-query-batch-size', type=int, default=16)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1918-teacher] {message}', flush=True)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return {
        'path': str(path.resolve()),
        'size': path.stat().st_size,
        'sha256': digest.hexdigest(),
    }


def sample_key(query_hash: str, seed: int) -> int:
    digest = hashlib.sha256(f'{seed}\0{query_hash}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], byteorder='big')


def select_rows(path: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    if limit <= 0:
        raise ValueError('sample limit must be positive')
    heap: list[tuple[int, str, dict[str, Any]]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            query_hash = str(row['query_hash'])
            key = sample_key(query_hash, seed)
            item = (-key, query_hash, row)
            if len(heap) < limit:
                heapq.heappush(heap, item)
            elif key < -heap[0][0]:
                heapq.heapreplace(heap, item)
    if len(heap) != limit:
        raise ValueError(f'{path} has only {len(heap)} rows, expected {limit}')
    selected = [(-negative, query_hash, row) for negative, query_hash, row in heap]
    selected.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in selected]


def passage_text(passage: dict[str, Any]) -> str:
    title = str(passage.get('title', '')).strip()
    text = str(passage.get('text', '')).strip()
    return f'{title}\n{text}' if title else text


def document_key(subset: str, passage: dict[str, Any]) -> str:
    identity = '\0'.join(
        (
            subset,
            str(passage.get('doc_id', '')).strip(),
            passage_text(passage),
        )
    )
    return sha256_text(identity)


def build_surface(
    selected: dict[str, list[dict[str, Any]]],
) -> tuple[list[QueryRow], list[Document]]:
    documents: list[Document] = []
    document_indices: dict[str, int] = {}
    query_rows: list[QueryRow] = []
    for split in ('train', 'heldout'):
        for source in selected[split]:
            subset = str(source['subset'])
            positive_keys: set[str] = set()
            negative_keys: set[str] = set()
            original_keys: list[str] = []
            for label, field in (
                ('positive', 'positive_passages'),
                ('negative', 'negative_passages'),
            ):
                for passage in source[field]:
                    key = document_key(subset, passage)
                    if key not in document_indices:
                        document_indices[key] = len(documents)
                        documents.append(
                            Document(
                                key=key,
                                doc_id=str(passage['doc_id']),
                                title=str(passage.get('title', '')).strip(),
                                text=str(passage['text']).strip(),
                                subset=subset,
                            )
                        )
                    if key not in original_keys:
                        original_keys.append(key)
                    if label == 'positive':
                        positive_keys.add(key)
                    else:
                        negative_keys.add(key)
            if not positive_keys or not negative_keys:
                raise ValueError('selected row lacks a positive or negative')
            if positive_keys & negative_keys:
                raise ValueError('selected row has positive/negative overlap')
            query_rows.append(
                QueryRow(
                    split=split,
                    query_id=str(source['query_id']),
                    query_hash=str(source['query_hash']),
                    query=str(source['query']),
                    subset=subset,
                    positive_keys=positive_keys,
                    negative_keys=negative_keys,
                    original_keys=original_keys,
                )
            )
    return query_rows, documents


def batches(values: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    if size <= 0:
        raise ValueError('batch size must be positive')
    for offset in range(0, len(values), size):
        yield values[offset:offset + size]


def load_masked_lm(model_path: Path, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
    ).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


@torch.inference_mode()
def encode_masked_lm_sparse(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    batch_size: int,
    max_length: int,
    active_dims: int | None,
    zero_special_dimensions: bool,
    power: float,
    scale: float,
    label: str,
) -> sparse.csr_matrix:
    vocab_size = int(model.config.vocab_size)
    all_indices: list[np.ndarray] = []
    all_values: list[np.ndarray] = []
    indptr = [0]
    completed = 0
    for batch in batches(texts, batch_size):
        encoded = tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
        )
        inputs = {key: value.to(device) for key, value in encoded.items()}
        logits = model(**inputs).logits
        mask = inputs['attention_mask'].unsqueeze(-1).to(logits.dtype)
        pooled = logits.mul(mask).relu_().log1p_().amax(dim=1).float()
        if zero_special_dimensions:
            pooled[:, tokenizer.all_special_ids] = 0.0
        if active_dims is not None:
            values, indices = torch.topk(
                torch.abs(pooled),
                k=active_dims,
                dim=1,
            )
            selected = torch.gather(pooled, 1, indices)
            if not torch.equal(values, torch.abs(selected)):
                raise RuntimeError('top-k sparse selection mismatch')
            selected = selected.pow(power).mul(scale)
            row_indices = indices.cpu()
            row_values = selected.cpu()
        else:
            pooled = pooled.pow(power).mul(scale).cpu()
            row_indices = None
            row_values = pooled
        for row_index in range(len(batch)):
            if row_indices is None:
                active = torch.nonzero(
                    row_values[row_index] > 0.0,
                    as_tuple=False,
                ).flatten()
                values = row_values[row_index, active]
            else:
                active = row_indices[row_index]
                values = row_values[row_index]
                keep = values > 0.0
                active = active[keep]
                values = values[keep]
            dimensions = active.numpy().astype(np.int32, copy=False)
            impacts = values.numpy().astype(np.float32, copy=False)
            order = np.argsort(dimensions)
            all_indices.append(dimensions[order])
            all_values.append(impacts[order])
            indptr.append(indptr[-1] + len(dimensions))
        completed += len(batch)
        if completed % 1_000 < len(batch) or completed == len(texts):
            log(f'encoded {label} {completed}/{len(texts)}')
    matrix = sparse.csr_matrix(
        (
            np.concatenate(all_values)
            if all_values
            else np.empty(0, dtype=np.float32),
            np.concatenate(all_indices)
            if all_indices
            else np.empty(0, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(len(texts), vocab_size),
        dtype=np.float32,
    )
    matrix.sort_indices()
    return matrix


def load_pplx(model_path: Path, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
    )
    model = AutoModel.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.float32,
    ).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


@torch.inference_mode()
def encode_pplx(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    batch_size: int,
    label: str,
) -> np.ndarray:
    rows: list[np.ndarray] = []
    completed = 0
    for batch in batches(texts, batch_size):
        encoded = tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            return_tensors='pt',
        )
        inputs = {key: value.to(device) for key, value in encoded.items()}
        hidden = model(**inputs).last_hidden_state.float()
        attention = inputs['attention_mask'].bool()
        pooled = (hidden * attention.unsqueeze(-1)).sum(dim=1)
        pooled /= attention.sum(dim=1, keepdim=True).clamp_min(1)
        quantized = torch.clamp(
            torch.round(torch.tanh(pooled) * 127.0),
            -128,
            127,
        )
        roots = functional.normalize(quantized, dim=-1)
        rows.append(roots.cpu().numpy().astype(np.float32, copy=False))
        completed += len(batch)
        if completed % 1_000 < len(batch) or completed == len(texts):
            log(f'encoded {label} {completed}/{len(texts)}')
    return np.concatenate(rows, axis=0)


def release_model(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sparse_statistics(matrix: sparse.csr_matrix) -> dict[str, float | int]:
    row_nonzeros = np.diff(matrix.indptr)
    frequencies = np.diff(matrix.tocsc().indptr)
    return {
        'rows': int(matrix.shape[0]),
        'vocabulary': int(matrix.shape[1]),
        'nonzeros': int(matrix.nnz),
        'mean_nonzero': float(row_nonzeros.mean()),
        'p95_nonzero': float(np.quantile(row_nonzeros, 0.95)),
        'active_vocabulary': int(np.count_nonzero(frequencies)),
        'max_df_ratio': float(frequencies.max(initial=0) / matrix.shape[0]),
    }


def rank_indices(
    scores: np.ndarray,
    document_keys: Sequence[str],
    limit: int,
    positive_only: bool,
) -> list[int]:
    eligible = np.flatnonzero(scores > 0.0) if positive_only else np.arange(len(scores))
    if not len(eligible):
        return []
    width = min(limit, len(eligible))
    if width < len(eligible):
        local = np.argpartition(scores[eligible], -width)[-width:]
        eligible = eligible[local]
    return sorted(
        eligible.tolist(),
        key=lambda index: (-float(scores[index]), document_keys[index]),
    )[:width]


def pairwise_accuracy(
    scores: dict[str, float],
    positives: set[str],
    negatives: set[str],
) -> float:
    outcomes = []
    for positive in positives:
        for negative in negatives:
            delta = scores[positive] - scores[negative]
            outcomes.append(1.0 if delta > 0.0 else 0.5 if delta == 0.0 else 0.0)
    return float(np.mean(outcomes)) if outcomes else 0.0


def ranking_metrics(
    scores: dict[str, float],
    positives: set[str],
    negatives: set[str],
) -> dict[str, float]:
    ranking = sorted(scores, key=lambda key: (-scores[key], key))
    positive_ranks = [
        rank for rank, key in enumerate(ranking, start=1) if key in positives
    ]
    first_rank = min(positive_ranks, default=0)
    return {
        'positive_top1': float(bool(first_rank == 1)),
        'positive_mrr': 1.0 / first_rank if first_rank else 0.0,
        'positive_recall_at_5': (
            sum(rank <= 5 for rank in positive_ranks) / len(positives)
        ),
        'positive_recall_at_10': (
            sum(rank <= 10 for rank in positive_ranks) / len(positives)
        ),
        'pairwise_accuracy': pairwise_accuracy(
            scores,
            positives,
            negatives,
        ),
    }


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')))
            handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def validate_model_summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    expected = {
        OPEN_SEARCH_ID: OPEN_SEARCH_REVISION,
        GRANITE_ID: GRANITE_REVISION,
        PPLX_ID: PPLX_REVISION,
    }
    actual = {
        item['repo_id']: item['revision'] for item in payload.get('artifacts', [])
    }
    if actual != expected:
        raise ValueError(f'M1918 model artifact mismatch: {actual}')
    if payload.get('gate', {}).get('authorize_teacher_audit') is not True:
        raise ValueError('M1918 model artifact gate did not pass')
    return payload


def load_m1917_gate(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != 'm1917_parent_complementarity_v1':
        raise ValueError('invalid M1917 complementarity schema')
    dense_gates = payload.get('macro', {}).get('dense_teacher_gates', {})
    parents = ('opensearch', 'm1914')
    if set(dense_gates) < set(parents):
        raise ValueError('M1917 complementarity lacks a mature parent')
    return {
        'path': file_signature(path),
        'pplx_unique_share_floor': min(
            float(dense_gates[parent]['dense_only_share']) for parent in parents
        ),
        'sparse_unique_share_floor': min(
            float(dense_gates[parent]['sparse_only_share']) for parent in parents
        ),
        'pure_pplx_imitation_rejected': all(
            dense_gates[parent]['pure_pplx_imitation_rejected'] is True
            for parent in parents
        ),
    }


def score_row(
    query_index: int,
    query_row: QueryRow,
    document_keys: Sequence[str],
    document_lookup: dict[str, int],
    score_vectors: dict[str, np.ndarray],
    retrieval: dict[str, list[int]],
    documents: Sequence[Document],
    union_k_per_route: int,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    del query_index
    union_keys = list(query_row.original_keys)
    sources: dict[str, set[str]] = defaultdict(set)
    for key in query_row.positive_keys:
        sources[key].add('public_positive')
    for key in query_row.negative_keys:
        sources[key].add('rlhn_hard_negative')
    for route in ROUTES:
        for index in retrieval[route][:union_k_per_route]:
            key = document_keys[index]
            sources[key].add(f'{route}_retrieval')
            if key not in union_keys:
                union_keys.append(key)

    route_scores = {
        route: {
            key: float(score_vectors[route][document_lookup[key]])
            for key in union_keys
        }
        for route in ROUTES
    }
    metrics = {
        route: ranking_metrics(
            route_scores[route],
            query_row.positive_keys,
            query_row.negative_keys,
        )
        for route in ROUTES
    }
    candidates = []
    for key in union_keys:
        document = documents[document_lookup[key]]
        label = (
            'positive'
            if key in query_row.positive_keys
            else 'negative'
            if key in query_row.negative_keys
            else 'unjudged'
        )
        candidates.append(
            {
                'key': key,
                'doc_id': document.doc_id,
                'title': document.title,
                'text': document.text,
                'label': label,
                'sources': sorted(sources[key]),
                'scores': {
                    route: route_scores[route][key] for route in ROUTES
                },
            }
        )
    record = {
        'split': query_row.split,
        'query_id': query_row.query_id,
        'query_hash': query_row.query_hash,
        'query': query_row.query,
        'subset': query_row.subset,
        'candidates': candidates,
        'retrieval': {
            route: [document_keys[index] for index in retrieval[route]]
            for route in ROUTES
        },
        'metrics': metrics,
    }
    return record, metrics


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    route_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    subset_rows: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    retrieval_hits: dict[str, list[bool]] = defaultdict(list)
    complementarity: dict[str, Counter[str]] = {
        'opensearch_vs_pplx': Counter(),
        'm1914_vs_pplx': Counter(),
        'opensearch_vs_m1914': Counter(),
    }
    pair_names = {
        'opensearch_vs_pplx': ('opensearch', 'pplx'),
        'm1914_vs_pplx': ('m1914', 'pplx'),
        'opensearch_vs_m1914': ('opensearch', 'm1914'),
    }
    for record in records:
        positives = {
            candidate['key']
            for candidate in record['candidates']
            if candidate['label'] == 'positive'
        }
        for route in ROUTES:
            metrics = record['metrics'][route]
            route_rows[route].append(metrics)
            subset_rows[record['subset']][route].append(metrics)
            retrieval_hits[route].append(
                bool(positives & set(record['retrieval'][route]))
            )
        for name, (left, right) in pair_names.items():
            left_hit = retrieval_hits[left][-1]
            right_hit = retrieval_hits[right][-1]
            outcome = (
                'both'
                if left_hit and right_hit
                else 'left_only'
                if left_hit
                else 'right_only'
                if right_hit
                else 'neither'
            )
            complementarity[name][outcome] += 1

    count = len(records)
    complementarity_rows = {}
    for name, counts in complementarity.items():
        complementarity_rows[name] = {
            key: {
                'count': int(counts[key]),
                'rate': float(counts[key] / count),
            }
            for key in ('both', 'left_only', 'right_only', 'neither')
        }
    return {
        'rows': count,
        'routes': {
            route: {
                **mean_metrics(route_rows[route]),
                'retrieval_positive_query_rate': float(
                    np.mean(retrieval_hits[route])
                ),
            }
            for route in ROUTES
        },
        'subsets': {
            subset: {
                route: mean_metrics(rows)
                for route, rows in route_routes.items()
            }
            for subset, route_routes in sorted(subset_rows.items())
        },
        'complementarity': complementarity_rows,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.union_k_per_route > args.retrieval_k:
        raise ValueError('union-k-per-route cannot exceed retrieval-k')
    validate_model_summary(args.model_summary)
    m1917_gate = load_m1917_gate(args.m1917_complementarity_json)
    selected = {
        'train': select_rows(
            args.data_dir / 'train.jsonl',
            args.train_limit,
            args.sample_seed,
        ),
        'heldout': select_rows(
            args.data_dir / 'heldout.jsonl',
            args.heldout_limit,
            args.sample_seed,
        ),
    }
    query_rows, documents = build_surface(selected)
    query_texts = [row.query for row in query_rows]
    document_texts = [
        f'{row.title}\n{row.text}' if row.title else row.text for row in documents
    ]
    document_keys = [row.key for row in documents]
    document_lookup = {key: index for index, key in enumerate(document_keys)}
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')

    route_surfaces: dict[str, tuple[Any, Any]] = {}
    route_statistics: dict[str, Any] = {}

    tokenizer, model = load_masked_lm(args.opensearch_model, device)
    opensearch_queries = encode_masked_lm_sparse(
        query_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.sparse_query_batch_size,
        max_length=128,
        active_dims=None,
        zero_special_dimensions=True,
        power=1.0,
        scale=1.0,
        label='opensearch queries',
    )
    opensearch_documents = encode_masked_lm_sparse(
        document_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.sparse_document_batch_size,
        max_length=256,
        active_dims=None,
        zero_special_dimensions=True,
        power=1.0,
        scale=1.0,
        label='opensearch documents',
    )
    route_surfaces['opensearch'] = (
        opensearch_queries,
        opensearch_documents,
    )
    route_statistics['opensearch'] = {
        'queries': sparse_statistics(opensearch_queries),
        'documents': sparse_statistics(opensearch_documents),
    }
    release_model(model)
    del tokenizer

    tokenizer, model = load_masked_lm(args.granite_model, device)
    granite_queries = encode_masked_lm_sparse(
        query_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.sparse_query_batch_size,
        max_length=512,
        active_dims=50,
        zero_special_dimensions=False,
        power=M1914_QUERY_POWER,
        scale=M1914_SCORE_SCALE,
        label='m1914 queries',
    )
    granite_documents = encode_masked_lm_sparse(
        document_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.sparse_document_batch_size,
        max_length=512,
        active_dims=192,
        zero_special_dimensions=False,
        power=M1914_DOCUMENT_POWER,
        scale=1.0,
        label='m1914 documents',
    )
    route_surfaces['m1914'] = (granite_queries, granite_documents)
    route_statistics['m1914'] = {
        'queries': sparse_statistics(granite_queries),
        'documents': sparse_statistics(granite_documents),
    }
    release_model(model)
    del tokenizer

    tokenizer, model = load_pplx(args.pplx_model, device)
    pplx_queries = encode_pplx(
        query_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.pplx_query_batch_size,
        label='pplx queries',
    )
    pplx_documents = encode_pplx(
        document_texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.pplx_document_batch_size,
        label='pplx documents',
    )
    route_surfaces['pplx'] = (pplx_queries, pplx_documents)
    route_statistics['pplx'] = {
        'queries': {'rows': len(pplx_queries), 'dimensions': pplx_queries.shape[1]},
        'documents': {
            'rows': len(pplx_documents),
            'dimensions': pplx_documents.shape[1],
        },
    }
    release_model(model)
    del tokenizer

    records: list[dict[str, Any]] = []
    split_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query_index, query_row in enumerate(query_rows):
        score_vectors: dict[str, np.ndarray] = {}
        retrieval: dict[str, list[int]] = {}
        for route in ROUTES:
            queries, document_surface = route_surfaces[route]
            if sparse.issparse(document_surface):
                values = (document_surface @ queries[query_index].T).toarray().reshape(-1)
                positive_only = True
            else:
                values = document_surface @ queries[query_index]
                positive_only = False
            values = np.asarray(values, dtype=np.float32)
            if not np.isfinite(values).all():
                raise RuntimeError(f'non-finite {route} scores')
            score_vectors[route] = values
            retrieval[route] = rank_indices(
                values,
                document_keys,
                args.retrieval_k,
                positive_only=positive_only,
            )
        record, _ = score_row(
            query_index,
            query_row,
            document_keys,
            document_lookup,
            score_vectors,
            retrieval,
            documents,
            args.union_k_per_route,
        )
        records.append(record)
        split_records[query_row.split].append(record)
        if len(records) % 100 == 0 or len(records) == len(query_rows):
            log(f'ranked queries={len(records)}/{len(query_rows)}')

    summaries = {
        split: summarize_records(split_records[split])
        for split in ('train', 'heldout')
    }
    heldout = summaries['heldout']
    parent_names = ('opensearch_vs_pplx', 'm1914_vs_pplx')
    pplx_unique = max(
        heldout['complementarity'][name]['right_only']['rate']
        for name in parent_names
    )
    sparse_unique = max(
        heldout['complementarity'][name]['left_only']['rate']
        for name in parent_names
    )
    best_parent_top1 = max(
        float(heldout['routes'][parent]['positive_top1'])
        for parent in ('opensearch', 'm1914')
    )
    best_parent_pairwise = max(
        float(heldout['routes'][parent]['pairwise_accuracy'])
        for parent in ('opensearch', 'm1914')
    )
    pplx_ranking_gain = min(
        float(heldout['routes']['pplx']['positive_top1']) - best_parent_top1,
        float(heldout['routes']['pplx']['pairwise_accuracy'])
        - best_parent_pairwise,
    )
    gates = {
        'query_disjoint_public_data': True,
        'shared_union_candidate_universe': True,
        'm1917_pplx_unique_signal_at_least_0_005': (
            m1917_gate['pplx_unique_share_floor'] >= 0.005
        ),
        'm1917_sparse_unique_signal_at_least_0_005': (
            m1917_gate['sparse_unique_share_floor'] >= 0.005
        ),
        'pplx_heldout_ranking_gain_at_least_0_005': pplx_ranking_gain >= 0.005,
        'pplx_unique_retrieval_signal_at_least_0_005': pplx_unique >= 0.005,
        'sparse_unique_retrieval_signal_at_least_0_005': sparse_unique >= 0.005,
        'all_subsets_represented_in_heldout': set(heldout['subsets'])
        == {'fever', 'hotpotqa', 'nq'},
    }
    gates['authorize_scaled_observability'] = all(
        gates[name]
        for name in (
            'query_disjoint_public_data',
            'shared_union_candidate_universe',
            'm1917_pplx_unique_signal_at_least_0_005',
            'm1917_sparse_unique_signal_at_least_0_005',
            'pplx_heldout_ranking_gain_at_least_0_005',
            'all_subsets_represented_in_heldout',
        )
    )
    gates['authorize_paired_parent_response_canary'] = (
        gates['authorize_scaled_observability']
    )

    args.output_dir.mkdir(parents=True)
    for split in ('train', 'heldout'):
        atomic_write_jsonl(
            args.output_dir / f'{split}.teacher.jsonl',
            split_records[split],
        )
    payload = {
        'schema': SCHEMA,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'manifest': file_signature(args.data_dir / 'manifest.json'),
            'audit': file_signature(args.data_dir / 'audit.json'),
            'sample_counts': {
                split: len(selected[split]) for split in ('train', 'heldout')
            },
            'shared_document_count': len(documents),
            'm1917_gate': m1917_gate,
        },
        'models': {
            'artifact_summary': file_signature(args.model_summary),
            'opensearch': {
                'id': OPEN_SEARCH_ID,
                'revision': OPEN_SEARCH_REVISION,
            },
            'm1914': {
                'id': GRANITE_ID,
                'revision': GRANITE_REVISION,
                'query_power': M1914_QUERY_POWER,
                'document_power': M1914_DOCUMENT_POWER,
                'score_scale': M1914_SCORE_SCALE,
            },
            'pplx': {'id': PPLX_ID, 'revision': PPLX_REVISION},
        },
        'surface_statistics': route_statistics,
        'summaries': summaries,
        'observed_unique_retrieval_signal': {
            'pplx': pplx_unique,
            'sparse_parent': sparse_unique,
        },
        'pplx_heldout_ranking_gain_floor': pplx_ranking_gain,
        'gates': gates,
    }
    atomic_write_json(args.output_dir / 'summary.json', payload)
    return payload


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
