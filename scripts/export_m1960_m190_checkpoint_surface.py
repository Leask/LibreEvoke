#!/usr/bin/env python3
"""Export an audited M190 checkpoint as native sparse posting surfaces."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import sparse


DEFAULT_CHECKPOINT_SHA256 = (
    '49dfd1e8de9cbbe270c1f98793157101f1892cf3dd32d10033ead66d47e2360b'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--document-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=512)
    parser.add_argument('--document-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--input-dim', type=int, default=1024)
    parser.add_argument('--feature-dim', type=int, default=16384)
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument(
        '--expected-checkpoint-sha256',
        default=DEFAULT_CHECKPOINT_SHA256,
    )
    parser.add_argument('--reuse', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1960-export] {message}', flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'sha256': sha256_file(path),
        'size': int(stat.st_size),
    }


def output_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'name': path.name,
        'sha256': sha256_file(path),
        'size': int(stat.st_size),
    }


def bm25_idf(df: int, document_count: int) -> float:
    if document_count <= 0:
        raise ValueError('document_count must be positive')
    if df < 0 or df > document_count:
        raise ValueError('df must be between zero and document_count')
    return math.log(
        1.0 + (document_count - df + 0.5) / (df + 0.5)
    )


def query_tf(value: float, k3: float) -> float:
    if k3 <= 0.0:
        raise ValueError('k3 must be positive')
    value = max(0.0, float(value))
    if value == 0.0:
        return 0.0
    return value * (k3 + 1.0) / (value + k3)


def query_tf_array(values: np.ndarray, k3: float) -> np.ndarray:
    if k3 <= 0.0:
        raise ValueError('k3 must be positive')
    clipped = np.maximum(values.astype(np.float32, copy=False), 0.0)
    return clipped * np.float32(k3 + 1.0) / (clipped + np.float32(k3))


def read_positive_qrels(
    path: Path,
) -> tuple[set[str], set[str], int]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError('qrels payload must be a mapping')
    query_ids: set[str] = set()
    document_ids: set[str] = set()
    pair_count = 0
    for raw_query_id, raw_documents in payload.items():
        if not isinstance(raw_documents, dict):
            raise ValueError('qrels document payload must be a mapping')
        positive_documents = {
            str(document_id)
            for document_id, score in raw_documents.items()
            if float(score) > 0.0
        }
        if not positive_documents:
            continue
        query_ids.add(str(raw_query_id))
        document_ids.update(positive_documents)
        pair_count += len(positive_documents)
    if not query_ids:
        raise ValueError('qrels contain no positive query-document pairs')
    return query_ids, document_ids, pair_count


def vectors_to_csr(
    vectors: Sequence[Any],
    *,
    feature_dim: int,
) -> sparse.csr_matrix:
    if feature_dim <= 0:
        raise ValueError('feature_dim must be positive')
    indptr = np.zeros(len(vectors) + 1, dtype=np.int64)
    index_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    offset = 0
    for row_index, vector in enumerate(vectors):
        indices = np.asarray(vector.indices.cpu(), dtype=np.int32)
        values = np.asarray(vector.values.cpu(), dtype=np.float32)
        if indices.ndim != 1 or values.ndim != 1:
            raise ValueError('sparse vectors must be one-dimensional')
        if indices.shape != values.shape:
            raise ValueError('sparse indices and values differ in length')
        if indices.size and (
            int(indices.min()) < 0 or int(indices.max()) >= feature_dim
        ):
            raise ValueError('sparse vector contains an invalid atom ID')
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError('sparse vector contains a non-positive impact')
        if len(set(indices.tolist())) != indices.size:
            raise ValueError('sparse vector contains duplicate atom IDs')
        order = np.argsort(indices, kind='stable')
        index_parts.append(indices[order])
        value_parts.append(values[order])
        offset += indices.size
        indptr[row_index + 1] = offset
    indices = (
        np.concatenate(index_parts)
        if index_parts
        else np.empty(0, dtype=np.int32)
    )
    values = (
        np.concatenate(value_parts)
        if value_parts
        else np.empty(0, dtype=np.float32)
    )
    return sparse.csr_matrix(
        (values, indices, indptr),
        shape=(len(vectors), feature_dim),
        dtype=np.float32,
    )


def build_latent_binary_surfaces(
    documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    *,
    query_k3: float,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    documents = documents.tocsr(copy=True)
    queries = queries.tocsr(copy=True)
    if documents.shape[1] != queries.shape[1]:
        raise ValueError('document and query feature dimensions differ')
    if documents.shape[0] == 0:
        raise ValueError('document matrix is empty')
    documents.sum_duplicates()
    queries.sum_duplicates()
    if documents.nnz == 0 or queries.nnz == 0:
        raise ValueError('raw sparse surface contains an empty matrix')
    if np.any(documents.data <= 0.0) or np.any(queries.data <= 0.0):
        raise ValueError('raw sparse surface contains non-positive impacts')

    document_frequency = np.bincount(
        documents.indices,
        minlength=documents.shape[1],
    ).astype(np.int64, copy=False)
    document_count = documents.shape[0]
    if np.any(document_frequency > document_count):
        raise ValueError('duplicate document atoms corrupted DF counts')
    idf = np.asarray(
        [
            bm25_idf(int(df), document_count)
            for df in document_frequency
        ],
        dtype=np.float32,
    )

    latent_documents = documents.copy()
    latent_documents.data = idf[latent_documents.indices]
    latent_queries = queries.copy()
    latent_queries.data = query_tf_array(latent_queries.data, query_k3)
    return latent_documents, latent_queries, document_frequency


def matrix_stats(
    matrix: sparse.csr_matrix,
    *,
    document_frequency: np.ndarray | None = None,
) -> dict[str, Any]:
    rows = int(matrix.shape[0])
    row_nnz = np.diff(matrix.indptr)
    payload: dict[str, Any] = {
        'columns': int(matrix.shape[1]),
        'empty_rows': int(np.count_nonzero(row_nnz == 0)),
        'max_nnz': int(row_nnz.max(initial=0)),
        'mean_nnz': float(matrix.nnz / max(rows, 1)),
        'nnz': int(matrix.nnz),
        'rows': rows,
    }
    if document_frequency is not None:
        max_df = int(document_frequency.max(initial=0))
        payload.update({
            'active_atoms': int(np.count_nonzero(document_frequency)),
            'max_df': max_df,
            'max_df_ratio': float(max_df / max(rows, 1)),
        })
    return payload


def write_ids(path: Path, values: Iterable[str]) -> None:
    path.write_text(
        ''.join(f'{value}\n' for value in values),
        encoding='utf-8',
    )


def write_query_atoms(
    path: Path,
    *,
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    matrix: sparse.csr_matrix,
    dataset: str,
    route: str,
) -> None:
    if len(query_ids) != len(query_texts) or len(query_ids) != matrix.shape[0]:
        raise ValueError('query IDs, texts, and matrix rows differ')
    with path.open('w', encoding='utf-8') as handle:
        for row_index, (query_id, text) in enumerate(
            zip(query_ids, query_texts)
        ):
            start = int(matrix.indptr[row_index])
            end = int(matrix.indptr[row_index + 1])
            row = {
                'atom_ids': matrix.indices[start:end].astype(int).tolist(),
                'atom_impacts': (
                    matrix.data[start:end].astype(float).tolist()
                ),
                'id': query_id,
                'metadata': {
                    'dataset': dataset,
                    'route': route,
                },
                'text': text,
            }
            handle.write(json.dumps(row, separators=(',', ':')) + '\n')


def encode_jsonl(
    *,
    path: Path,
    encoder: Any,
    scoring: Any,
    device: Any,
    batch_size: int,
    active_k: int,
    input_dim: int,
    feature_dim: int,
    allowed_ids: set[str] | None,
    label: str,
    include_texts: bool = False,
) -> tuple[list[str], sparse.csr_matrix, list[str]]:
    import torch
    from diffsae.index import encode_sparse_vectors
    from research_sae_m110_full_corpus_index_eval import clip_sparse_vectors

    if batch_size <= 0 or active_k <= 0:
        raise ValueError('batch_size and active_k must be positive')
    ids: list[str] = []
    texts: list[str] = []
    seen: set[str] = set()
    matrices: list[sparse.csr_matrix] = []
    batch_ids: list[str] = []
    batch_embeddings: list[list[float]] = []

    def flush() -> None:
        if not batch_ids:
            return
        embeddings = np.asarray(batch_embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != input_dim:
            raise ValueError(
                f'{label} embedding batch has shape {embeddings.shape}'
            )
        if not np.isfinite(embeddings).all():
            raise ValueError(f'{label} embeddings contain non-finite values')
        tensor = torch.from_numpy(embeddings)
        vectors = encode_sparse_vectors(
            encoder,
            tensor,
            scoring=scoring,
            mode='hard',
            batch_size=len(batch_ids),
            device=device,
        )
        vectors = clip_sparse_vectors(vectors, active_k=active_k)
        matrix = vectors_to_csr(vectors, feature_dim=feature_dim)
        if matrix.shape[0] != len(batch_ids):
            raise ValueError(f'{label} encoder returned the wrong row count')
        matrices.append(matrix)
        ids.extend(batch_ids)
        batch_ids.clear()
        batch_embeddings.clear()

    with path.open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row['id'])
            if allowed_ids is not None and row_id not in allowed_ids:
                continue
            if row_id in seen:
                raise ValueError(
                    f'duplicate {label} ID at line {line_number}: {row_id}'
                )
            embedding = row.get('embedding')
            if embedding is None:
                raise ValueError(
                    f'{label} row has no embedding at line {line_number}'
                )
            seen.add(row_id)
            batch_ids.append(row_id)
            batch_embeddings.append(embedding)
            if include_texts:
                texts.append(str(row.get('text') or ''))
            if len(batch_ids) >= batch_size:
                flush()
                log(f'{label} rows={len(ids)}')
    flush()

    if allowed_ids is not None and seen != allowed_ids:
        missing = sorted(allowed_ids - seen)[:10]
        extra = sorted(seen - allowed_ids)[:10]
        raise ValueError(
            f'{label} IDs do not match qrels; missing={missing} extra={extra}'
        )
    if not matrices:
        raise ValueError(f'no {label} embeddings were encoded')
    matrix = sparse.vstack(matrices, format='csr', dtype=np.float32)
    if include_texts and len(texts) != len(ids):
        raise ValueError(f'{label} text and ID counts differ')
    return ids, matrix, texts


def validate_checkpoint(
    *,
    checkpoint: Path,
    expected_sha256: str,
    input_dim: int,
    feature_dim: int,
) -> dict[str, Any]:
    import torch

    signature = file_signature(checkpoint)
    if expected_sha256 and signature['sha256'] != expected_sha256:
        raise ValueError(
            'checkpoint SHA-256 mismatch: '
            f"{signature['sha256']} != {expected_sha256}"
        )
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    state = payload.get('model') or {}
    weight = state.get('query_sae.encoder.weight')
    if weight is None:
        raise ValueError('checkpoint has no query SAE encoder')
    actual_shape = [int(value) for value in weight.shape]
    if actual_shape != [feature_dim, input_dim]:
        raise ValueError(
            f'checkpoint SAE shape {actual_shape} != '
            f'[{feature_dim}, {input_dim}]'
        )
    return {
        'config': config,
        'query_encoder_shape': actual_shape,
        'signature': signature,
    }


def reusable_manifest(
    output_dir: Path,
    *,
    checkpoint_sha256: str,
) -> dict[str, Any] | None:
    manifest_path = output_dir / 'manifest.json'
    if not manifest_path.is_file():
        return None
    payload = json.loads(manifest_path.read_text(encoding='utf-8'))
    checkpoint = payload.get('checkpoint') or {}
    signature = checkpoint.get('signature') or {}
    if signature.get('sha256') != checkpoint_sha256:
        raise ValueError('existing M1960 manifest uses another checkpoint')
    for output in payload.get('outputs') or []:
        path = output_dir / str(output['name'])
        if not path.is_file() or output_signature(path) != output:
            raise ValueError('existing M1960 output is stale or incomplete')
    return payload


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    dataset_dir = args.output_root / args.dataset
    if dataset_dir.exists():
        if not args.reuse:
            raise ValueError(
                f'output directory already exists: {dataset_dir}; use --reuse'
            )
        checkpoint_sha = sha256_file(args.checkpoint)
        reused = reusable_manifest(
            dataset_dir,
            checkpoint_sha256=checkpoint_sha,
        )
        if reused is None:
            raise ValueError('existing output has no reusable manifest')
        return reused

    documents_path = args.dataset_root / 'documents.jsonl'
    queries_path = args.dataset_root / 'queries.jsonl'
    qrels_path = args.dataset_root / 'quality_qrels.json'
    for path in (documents_path, queries_path, qrels_path, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    checkpoint = validate_checkpoint(
        checkpoint=args.checkpoint,
        expected_sha256=args.expected_checkpoint_sha256,
        input_dim=args.input_dim,
        feature_dim=args.feature_dim,
    )
    query_qrel_ids, positive_document_ids, qrel_pairs = read_positive_qrels(
        qrels_path
    )

    import torch
    from diffsae import SparseDotConfig
    from research_sae_m110_full_corpus_index_eval import load_retriever

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable')
    device = torch.device(args.device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)
    retriever = load_retriever(args.checkpoint, device=device)

    temporary = args.output_root / f'.{args.dataset}.m1960-{os.getpid()}'
    if temporary.exists():
        raise ValueError(f'temporary output already exists: {temporary}')
    temporary.mkdir(parents=True)
    try:
        log(f'encoding complete {args.dataset} document corpus')
        document_ids, raw_documents, _ = encode_jsonl(
            path=documents_path,
            encoder=retriever.doc_sae,
            scoring=scoring,
            device=device,
            batch_size=args.document_batch_size,
            active_k=args.document_active_k,
            input_dim=args.input_dim,
            feature_dim=args.feature_dim,
            allowed_ids=None,
            label='document',
        )
        document_id_set = set(document_ids)
        missing_positive_documents = positive_document_ids - document_id_set
        if missing_positive_documents:
            sample = sorted(missing_positive_documents)[:10]
            raise ValueError(
                f'qrels reference missing documents: {sample}'
            )

        log(f'encoding {len(query_qrel_ids)} evaluable queries')
        query_ids, raw_queries, query_texts = encode_jsonl(
            path=queries_path,
            encoder=retriever.query_sae,
            scoring=scoring,
            device=device,
            batch_size=args.query_batch_size,
            active_k=args.query_active_k,
            input_dim=args.input_dim,
            feature_dim=args.feature_dim,
            allowed_ids=query_qrel_ids,
            label='query',
            include_texts=True,
        )
        latent_documents, latent_queries, document_frequency = (
            build_latent_binary_surfaces(
                raw_documents,
                raw_queries,
                query_k3=args.query_k3,
            )
        )

        paths = {
            'document_ids': temporary / f'{args.dataset}.document_ids.txt',
            'latent_documents': temporary
            / f'{args.dataset}.latent_bm25.documents.npz',
            'latent_queries': temporary
            / f'{args.dataset}.latent_bm25.queries.npz',
            'latent_query_jsonl': temporary
            / f'{args.dataset}.latent_bm25.queries.jsonl',
            'query_ids': temporary / f'{args.dataset}.query_ids.txt',
            'raw_documents': temporary / f'{args.dataset}.sae.documents.npz',
            'raw_queries': temporary / f'{args.dataset}.sae.queries.npz',
            'raw_query_jsonl': temporary
            / f'{args.dataset}.sae.queries.jsonl',
        }
        write_ids(paths['document_ids'], document_ids)
        write_ids(paths['query_ids'], query_ids)
        sparse.save_npz(paths['raw_documents'], raw_documents, compressed=True)
        sparse.save_npz(paths['raw_queries'], raw_queries, compressed=True)
        sparse.save_npz(
            paths['latent_documents'],
            latent_documents,
            compressed=True,
        )
        sparse.save_npz(
            paths['latent_queries'],
            latent_queries,
            compressed=True,
        )
        write_query_atoms(
            paths['raw_query_jsonl'],
            query_ids=query_ids,
            query_texts=query_texts,
            matrix=raw_queries,
            dataset=args.dataset,
            route='m1960_m190_raw_sae',
        )
        write_query_atoms(
            paths['latent_query_jsonl'],
            query_ids=query_ids,
            query_texts=query_texts,
            matrix=latent_queries,
            dataset=args.dataset,
            route='m1960_m190_latent_binary_bm25',
        )

        outputs = [
            output_signature(path)
            for path in sorted(paths.values(), key=lambda value: value.name)
        ]
        manifest = {
            'checkpoint': checkpoint,
            'config': {
                'dataset': args.dataset,
                'document_active_k': args.document_active_k,
                'feature_dim': args.feature_dim,
                'input_dim': args.input_dim,
                'pplx_model': 'perplexity-ai/pplx-embed-v1-0.6B',
                'pplx_prefix': '',
                'query_active_k': args.query_active_k,
                'query_k3': args.query_k3,
            },
            'elapsed_sec': float(time.monotonic() - started),
            'inputs': {
                'documents': file_signature(documents_path),
                'qrels': file_signature(qrels_path),
                'queries': file_signature(queries_path),
            },
            'outputs': outputs,
            'qrels': {
                'positive_document_count': len(positive_document_ids),
                'positive_pair_count': qrel_pairs,
                'query_count': len(query_qrel_ids),
                'usage': 'identity validation and final evaluation only',
            },
            'schema': 'm1960_m190_checkpoint_surface_v1',
            'stats': {
                'latent_documents': matrix_stats(
                    latent_documents,
                    document_frequency=document_frequency,
                ),
                'latent_queries': matrix_stats(latent_queries),
                'raw_documents': matrix_stats(
                    raw_documents,
                    document_frequency=document_frequency,
                ),
                'raw_queries': matrix_stats(raw_queries),
            },
        }
        (temporary / 'manifest.json').write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        args.output_root.mkdir(parents=True, exist_ok=True)
        temporary.replace(dataset_dir)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
