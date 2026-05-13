#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
from bm25v_vector_sources import AUTO_FILE_FORMAT
from bm25v_vector_sources import BIGANN_DTYPES
from bm25v_vector_sources import HDF5_BASE_KEY
from bm25v_vector_sources import HDF5_QUERY_KEY
from bm25v_vector_sources import VALID_FILE_FORMATS
from bm25v_vector_sources import detect_file_format
from bm25v_vector_sources import ensure_source_file
from bm25v_vector_sources import load_bigann_binary_matrix
from bm25v_vector_sources import load_vector_matrix
from benchmark_beir_official import download_and_unpack_dataset


DEFAULT_OUTPUT_ROOT = oracle.DEFAULT_FIXTURE_DIR
DEFAULT_EMBEDDING_MODEL = 'Snowflake/snowflake-arctic-embed-m-v2.0'
DEFAULT_EMBEDDING_DIM = 256
DEFAULT_QUERY_PREFIX = 'query: '
DEFAULT_BEIR_DIR = oracle.DEFAULT_BEIR_DIR
DEFAULT_DOCS_LIMIT = 5000
DEFAULT_QUERY_LIMIT = 100
DEFAULT_BATCH_SIZE = 64
DEFAULT_PROGRESS_EVERY_BATCHES = 10
BGE_M3_MODEL = 'BAAI/bge-m3'


@dataclass(frozen=True)
class DatasetProfile:
    name: str
    family: str
    source: str
    vector_metric: str
    status: str
    note: str
    beir_dataset: str | None = None
    embedding_model: str | None = None
    embedding_dim: int | None = None
    document_prefix: str = ''
    query_prefix: str = ''


def beir_profile(
    dataset: str,
    model_slug: str,
    model_name: str,
    source_name: str,
    note: str,
    *,
    embedding_dim: int | None,
    document_prefix: str = '',
    query_prefix: str = '',
) -> DatasetProfile:
    return DatasetProfile(
        name=f'beir-{dataset}-{model_slug}',
        family='beir-hybrid',
        source=f'BEIR official + {source_name}',
        vector_metric='cosine',
        status='ready',
        note=note,
        beir_dataset=dataset,
        embedding_model=model_name,
        embedding_dim=embedding_dim,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )


PROFILES: dict[str, DatasetProfile] = {}
for beir_dataset in ('scifact', 'fiqa', 'scidocs', 'quora'):
    PROFILES[f'beir-{beir_dataset}-snowflake-256'] = beir_profile(
        beir_dataset,
        'snowflake-256',
        DEFAULT_EMBEDDING_MODEL,
        'Snowflake Arctic Embed v2.0, Commons 256d path',
        'Commons-aligned primary hybrid baseline.',
        embedding_dim=DEFAULT_EMBEDDING_DIM,
        query_prefix=DEFAULT_QUERY_PREFIX,
    )
    PROFILES[f'beir-{beir_dataset}-bge-m3-256'] = beir_profile(
        beir_dataset,
        'bge-m3-256',
        BGE_M3_MODEL,
        'BGE-M3 truncated to Commons 256d path',
        'Embedding-model sensitivity baseline with Commons vector shape.',
        embedding_dim=DEFAULT_EMBEDDING_DIM,
    )
    PROFILES[f'beir-{beir_dataset}-bge-m3'] = beir_profile(
        beir_dataset,
        'bge-m3',
        BGE_M3_MODEL,
        'BGE-M3',
        'Legacy full-dimensional standard hybrid baseline.',
        embedding_dim=None,
    )

PROFILES.update({
    'gist1m': DatasetProfile(
        name='gist1m',
        family='big-ann-vector',
        source='ANN Benchmarks / Big ANN style binaries',
        vector_metric='l2',
        status='ready_with_source',
        note='Prep supported from HDF5 or BigANN binary sources.',
    ),
    'laion-5m': DatasetProfile(
        name='laion-5m',
        family='big-ann-vector',
        source='VectorChord benchmark family',
        vector_metric='cosine',
        status='ready_with_source',
        note='Prep supported from normalized vector binaries.',
    ),
    'laion-100m': DatasetProfile(
        name='laion-100m',
        family='big-ann-vector',
        source='VectorChord benchmark family',
        vector_metric='cosine',
        status='ready_with_source',
        note='Prep supported from normalized vector binaries.',
    ),
    'laion-400m': DatasetProfile(
        name='laion-400m',
        family='big-ann-vector',
        source='VectorChord benchmark family',
        vector_metric='cosine',
        status='ready_with_source',
        note='Prep supported from normalized vector binaries.',
    ),
    'deep-1b': DatasetProfile(
        name='deep-1b',
        family='big-ann-vector',
        source='BIGANN',
        vector_metric='l2',
        status='ready_with_source',
        note='Prep supported from HDF5 or BigANN binary sources.',
    ),
})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Prepare standard BM25v benchmark fixtures.'
    )
    parser.add_argument(
        '--profile',
        default='beir-scifact-snowflake-256',
        choices=sorted(PROFILES.keys()),
        help='Named standard dataset profile to prepare or inspect.',
    )
    parser.add_argument(
        '--action',
        default='prepare',
        choices=['prepare', 'describe', 'list'],
        help='Prepare fixtures, describe one profile, or list all profiles.',
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help='Root directory for generated standard fixtures.',
    )
    parser.add_argument(
        '--beir-dir',
        type=Path,
        default=DEFAULT_BEIR_DIR,
        help='Cache directory for official BEIR downloads.',
    )
    parser.add_argument(
        '--embedding-model',
        default=None,
        help='SentenceTransformers model used for dense query/document vectors.',
    )
    parser.add_argument(
        '--embedding-dim',
        type=int,
        default=None,
        help=(
            'Optional output embedding dimensions after truncation and '
            'renormalization. Defaults to the profile setting.'
        ),
    )
    parser.add_argument(
        '--query-prefix',
        default=None,
        help=(
            'Optional prefix applied only to query text before embedding. '
            'Defaults to the profile setting.'
        ),
    )
    parser.add_argument(
        '--document-prefix',
        default=None,
        help=(
            'Optional prefix applied only to document text before embedding. '
            'Defaults to the profile setting.'
        ),
    )
    parser.add_argument(
        '--qrels-aware',
        action='store_true',
        help=(
            'For BEIR profiles, select queries first and force all positive '
            'qrels documents for those queries into the fixture before '
            'adding deterministic distractors.'
        ),
    )
    parser.add_argument(
        '--qrels-split',
        default='test',
        help='BEIR qrels split used by --qrels-aware.',
    )
    parser.add_argument(
        '--embedding-device',
        default='auto',
        choices=('auto', 'cpu', 'cuda', 'mps'),
        help=(
            'Torch device for SentenceTransformers embedding. auto prefers '
            'CUDA, then Apple MPS, then CPU.'
        ),
    )
    parser.add_argument(
        '--docs-limit',
        type=int,
        default=DEFAULT_DOCS_LIMIT,
        help='Maximum number of documents to include in the prepared fixture.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=DEFAULT_QUERY_LIMIT,
        help='Maximum number of queries to include in the prepared fixture.',
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help='Embedding batch size for SentenceTransformers encoding.',
    )
    parser.add_argument(
        '--batch-sleep-seconds',
        type=float,
        default=0.0,
        help='Sleep this many seconds after each embedding batch.',
    )
    parser.add_argument(
        '--max-text-chars',
        type=int,
        default=0,
        help=(
            'Optional character cap before embedding BEIR document/query text. '
            '0 keeps the full text.'
        ),
    )
    parser.add_argument(
        '--progress-every-batches',
        type=int,
        default=DEFAULT_PROGRESS_EVERY_BATCHES,
        help='Print progress after this many embedding batches; 0 disables.',
    )
    parser.add_argument(
        '--torch-threads',
        type=int,
        help='Limit PyTorch CPU threads before loading the embedding model.',
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=oracle.DEFAULT_TOP_K,
        help='Default top-k written into prepared query fixtures.',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing fixture files if they already exist.',
    )
    parser.add_argument(
        '--base-file',
        type=Path,
        help='Base/document vector source for big-ann-vector profiles.',
    )
    parser.add_argument(
        '--query-file',
        type=Path,
        help='Query vector source for big-ann-vector profiles.',
    )
    parser.add_argument(
        '--base-format',
        default=AUTO_FILE_FORMAT,
        choices=VALID_FILE_FORMATS,
        help='Input format for --base-file.',
    )
    parser.add_argument(
        '--query-format',
        default=AUTO_FILE_FORMAT,
        choices=VALID_FILE_FORMATS,
        help='Input format for --query-file.',
    )
    parser.add_argument(
        '--hdf5-base-key',
        default=HDF5_BASE_KEY,
        help='Dataset key inside HDF5 used for document vectors.',
    )
    parser.add_argument(
        '--hdf5-query-key',
        default=HDF5_QUERY_KEY,
        help='Dataset key inside HDF5 used for query vectors.',
    )
    return parser.parse_args()


def profile_output_dir(root: Path, profile: DatasetProfile) -> Path:
    return root / profile.name


def resolve_embedding_device(device: str) -> str:
    if device != 'auto':
        return device
    try:
        import torch
    except ImportError:
        return 'cpu'
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_sentence_transformer(model_name: str, device: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            'Preparing embedding fixtures requires sentence-transformers.'
        ) from exc
    if 'snowflake-arctic-embed' in model_name.lower():
        os.environ.setdefault('XFORMERS_DISABLED', '1')
        try:
            return SentenceTransformer(
                model_name,
                device=device,
                trust_remote_code=True,
                config_kwargs={'use_memory_efficient_attention': False},
                model_kwargs={'attn_implementation': 'eager'},
            )
        except TypeError:
            return SentenceTransformer(
                model_name,
                device=device,
                trust_remote_code=True,
                config_kwargs={'use_memory_efficient_attention': False},
            )
    return SentenceTransformer(model_name, device=device)


def configure_torch_threads(threads: int | None) -> None:
    if threads is None:
        return
    if threads <= 0:
        raise ValueError('--torch-threads must be positive')
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            '--torch-threads requires torch to be installed'
        ) from exc
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(threads)
    except RuntimeError:
        # PyTorch allows setting interop threads only before parallel work
        # starts.  The intra-op limit above is still useful when this happens.
        pass


def maybe_sleep_after_batch(args: argparse.Namespace) -> None:
    if args.batch_sleep_seconds < 0:
        raise ValueError('--batch-sleep-seconds must be non-negative')
    if args.batch_sleep_seconds > 0:
        time.sleep(args.batch_sleep_seconds)


def maybe_truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def report_batch_progress(
    args: argparse.Namespace,
    label: str,
    batches_done: int,
    rows_done: int,
    total_rows: int,
) -> None:
    if args.progress_every_batches <= 0:
        return
    if batches_done % args.progress_every_batches != 0:
        return
    print(
        f'{label}: prepared {rows_done}/{total_rows} rows '
        f'after {batches_done} batches',
        file=sys.stderr,
        flush=True,
    )


def encode_texts(
    model: Any,
    texts: list[str],
    batch_size: int,
    embedding_dim: int | None,
) -> list[list[float]]:
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [
        truncate_normalize_vector(vector, embedding_dim)
        for vector in embeddings.tolist()
    ]


def truncate_normalize_vector(
    vector: list[float],
    embedding_dim: int | None,
) -> list[float]:
    if embedding_dim is not None:
        if embedding_dim <= 0:
            raise ValueError('--embedding-dim must be positive when set')
        vector = vector[:embedding_dim]
    norm = math.sqrt(sum(float(value) * float(value) for value in vector))
    if norm <= 0.0:
        return [float(value) for value in vector]
    inv = 1.0 / norm
    return [float(value) * inv for value in vector]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')


def write_jsonl_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row) + '\n')


def batched_rows(
    rows: list[dict[str, Any]],
    batch_size: int,
) -> Any:
    if batch_size <= 0:
        raise ValueError('--batch-size must be positive')
    for offset in range(0, len(rows), batch_size):
        yield offset, rows[offset:offset + batch_size]


def read_beir_rows(
    dataset_dir: Path,
    docs_limit: int,
    query_limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    corpus_rows = oracle.read_jsonl(dataset_dir / 'corpus.jsonl', docs_limit)
    query_rows = oracle.read_jsonl(dataset_dir / 'queries.jsonl', query_limit)
    return corpus_rows, query_rows


def read_beir_qrels(
    dataset_dir: Path,
    split: str,
) -> dict[str, dict[str, float]]:
    qrels_path = dataset_dir / 'qrels' / f'{split}.tsv'
    if not qrels_path.exists():
        raise FileNotFoundError(f'Missing BEIR qrels: {qrels_path}')
    qrels: dict[str, dict[str, float]] = {}
    with qrels_path.open('r', encoding='utf-8') as handle:
        header = next(handle, '').rstrip('\n').split('\t')
        if len(header) < 3:
            raise ValueError(f'Invalid BEIR qrels header in {qrels_path}')
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            query_id, corpus_id, score_text = parts[:3]
            score = float(score_text)
            qrels.setdefault(query_id, {})
            current = qrels[query_id].get(corpus_id)
            if current is None or score > current:
                qrels[query_id][corpus_id] = score
    return qrels


def read_beir_rows_qrels_aware(
    dataset_dir: Path,
    docs_limit: int,
    query_limit: int,
    qrels_split: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    corpus_rows = oracle.read_jsonl(dataset_dir / 'corpus.jsonl', None)
    query_rows = oracle.read_jsonl(dataset_dir / 'queries.jsonl', None)
    qrels = read_beir_qrels(dataset_dir, qrels_split)
    corpus_by_id = {
        str(row.get('_id')): row
        for row in corpus_rows
        if row.get('_id') is not None
    }

    required_doc_ids: set[str] = set()
    selected_queries: list[dict[str, Any]] = []
    for query in query_rows:
        query_id = str(query.get('_id') or '')
        positives = {
            corpus_id
            for corpus_id, score in qrels.get(query_id, {}).items()
            if score > 0.0 and corpus_id in corpus_by_id
        }
        if not positives:
            continue
        new_positives = positives - required_doc_ids
        if len(required_doc_ids) + len(new_positives) > docs_limit:
            continue
        selected_queries.append(query)
        required_doc_ids.update(positives)
        if len(selected_queries) >= query_limit:
            break

    selected_doc_ids: list[str] = []
    for row in corpus_rows:
        corpus_id = str(row.get('_id') or '')
        if corpus_id in required_doc_ids:
            selected_doc_ids.append(corpus_id)
    for row in corpus_rows:
        if len(selected_doc_ids) >= docs_limit:
            break
        corpus_id = str(row.get('_id') or '')
        if corpus_id and corpus_id not in required_doc_ids:
            selected_doc_ids.append(corpus_id)

    selected_docs = [corpus_by_id[corpus_id] for corpus_id in selected_doc_ids]
    coverage = {
        'qrels_split': qrels_split,
        'full_corpus_documents': len(corpus_rows),
        'full_queries': len(query_rows),
        'selected_positive_documents': len(required_doc_ids),
        'selected_queries': len(selected_queries),
        'selected_documents': len(selected_docs),
        'requested_documents': docs_limit,
        'requested_queries': query_limit,
    }
    return selected_docs, selected_queries, coverage


def prepare_bigann_fixture(
    profile: DatasetProfile,
    args: argparse.Namespace,
) -> dict[str, Any]:
    base_path = ensure_source_file(args.base_file, '--base-file')
    base_format = detect_file_format(base_path, args.base_format)

    query_path = args.query_file
    if query_path is None and base_format == 'hdf5':
        query_path = base_path
    query_path = ensure_source_file(query_path, '--query-file')
    query_format = detect_file_format(query_path, args.query_format)

    doc_matrix = load_vector_matrix(
        base_path,
        base_format,
        args.docs_limit,
        args.hdf5_base_key,
    )
    query_matrix = load_vector_matrix(
        query_path,
        query_format,
        args.query_limit,
        args.hdf5_query_key,
    )
    if doc_matrix.size == 0 or query_matrix.size == 0:
        raise ValueError('vector source produced no rows')
    if doc_matrix.shape[1] != query_matrix.shape[1]:
        raise ValueError(
            'document/query vector dimensions do not match: '
            f'{doc_matrix.shape[1]} vs {query_matrix.shape[1]}'
        )

    output_dir = profile_output_dir(args.output_root, profile)
    docs_path = output_dir / 'docs.jsonl'
    queries_path = output_dir / 'queries.jsonl'
    metadata_path = output_dir / 'metadata.json'
    if not args.overwrite and (
        docs_path.exists() or queries_path.exists() or metadata_path.exists()
    ):
        raise FileExistsError(
            f'{output_dir} already contains fixture files; pass --overwrite '
            'to replace them'
        )

    docs_rows: list[dict[str, Any]] = []
    for index, vector in enumerate(doc_matrix.tolist(), start=1):
        docs_rows.append(
            {
                'doc_id': index,
                'title': '',
                'body': '',
                'vector': vector,
                'year': 2024,
                'category': profile.name,
                'deleted': False,
            }
        )

    query_rows_out: list[dict[str, Any]] = []
    for index, vector in enumerate(query_matrix.tolist(), start=1):
        query_rows_out.append(
            {
                'name': f'{profile.name}_query_{index}',
                'query_tokens': [],
                'query_vector': vector,
                'title_weight': 0.0,
                'body_weight': 0.0,
                'bm25_weight': 0.0,
                'vector_weight': 1.0,
                'k': args.top_k,
            }
        )

    write_jsonl(docs_path, docs_rows)
    write_jsonl(queries_path, query_rows_out)
    metadata = {
        'profile': asdict(profile),
        'prepared_at_source': {
            'base_file': str(base_path),
            'query_file': str(query_path),
            'base_format': base_format,
            'query_format': query_format,
            'hdf5_base_key': (
                args.hdf5_base_key if base_format == 'hdf5' else None
            ),
            'hdf5_query_key': (
                args.hdf5_query_key if query_format == 'hdf5' else None
            ),
        },
        'documents': len(docs_rows),
        'queries': len(query_rows_out),
        'vector_dim': int(doc_matrix.shape[1]),
        'vector_metric': profile.vector_metric,
        'docs_path': str(docs_path),
        'queries_path': str(queries_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', 'utf-8')
    return metadata


def prepare_beir_fixture(
    profile: DatasetProfile,
    args: argparse.Namespace,
) -> dict[str, Any]:
    assert profile.beir_dataset is not None
    dataset_dir = download_and_unpack_dataset(profile.beir_dataset, args.beir_dir)
    qrels_coverage = None
    if args.qrels_aware:
        corpus_rows, query_rows, qrels_coverage = read_beir_rows_qrels_aware(
            dataset_dir,
            args.docs_limit,
            args.query_limit,
            args.qrels_split,
        )
    else:
        corpus_rows, query_rows = read_beir_rows(
            dataset_dir,
            args.docs_limit,
            args.query_limit,
        )
    output_dir = profile_output_dir(args.output_root, profile)
    docs_path = output_dir / 'docs.jsonl'
    queries_path = output_dir / 'queries.jsonl'
    metadata_path = output_dir / 'metadata.json'
    if not args.overwrite and (
        docs_path.exists() or queries_path.exists() or metadata_path.exists()
    ):
        raise FileExistsError(
            f'{output_dir} already contains fixture files; pass --overwrite '
            'to replace them'
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    docs_tmp_path = docs_path.with_suffix(docs_path.suffix + '.tmp')
    queries_tmp_path = queries_path.with_suffix(queries_path.suffix + '.tmp')
    metadata_tmp_path = metadata_path.with_suffix(metadata_path.suffix + '.tmp')
    configure_torch_threads(args.torch_threads)
    embedding_device = resolve_embedding_device(args.embedding_device)
    embedding_model = (
        args.embedding_model or
        profile.embedding_model or
        DEFAULT_EMBEDDING_MODEL
    )
    embedding_dim = (
        args.embedding_dim
        if args.embedding_dim is not None
        else profile.embedding_dim
    )
    query_prefix = (
        args.query_prefix
        if args.query_prefix is not None
        else profile.query_prefix
    )
    document_prefix = (
        args.document_prefix
        if args.document_prefix is not None
        else profile.document_prefix
    )
    model = load_sentence_transformer(embedding_model, embedding_device)
    dimension_fn = getattr(model, 'get_sentence_embedding_dimension', None)
    source_vector_dim = (
        int(dimension_fn() or 0)
        if callable(dimension_fn)
        else 0
    )
    documents = 0
    queries = 0
    vector_dim = 0
    with docs_tmp_path.open('w', encoding='utf-8') as docs_handle:
        doc_batches = 0
        for offset, batch in batched_rows(corpus_rows, args.batch_size):
            texts: list[str] = []
            combined_rows: list[tuple[dict[str, Any], str, str]] = []
            for row in batch:
                title, body = oracle.combine_beir_text(row)
                text = maybe_truncate_text(
                    f'{title}\n{body}'.strip(),
                    args.max_text_chars,
                )
                texts.append(f'{document_prefix}{text}')
                combined_rows.append((row, title, body))
            vectors = encode_texts(
                model,
                texts,
                args.batch_size,
                embedding_dim,
            )
            for inner_index, (row, title, body) in enumerate(combined_rows):
                vector = vectors[inner_index]
                vector_dim = vector_dim or len(vector)
                index = offset + inner_index + 1
                write_jsonl_row(
                    docs_handle,
                    {
                        'doc_id': index,
                        'source_doc_id': row.get('_id'),
                        'title': title,
                        'body': body,
                        'vector': vector,
                        'year': 2020 + (index % 5),
                        'category': f'beir:{profile.beir_dataset}',
                        'deleted': False,
                    },
                )
                documents += 1
            doc_batches += 1
            report_batch_progress(
                args,
                'documents',
                doc_batches,
                documents,
                len(corpus_rows),
            )
            maybe_sleep_after_batch(args)

    with queries_tmp_path.open('w', encoding='utf-8') as queries_handle:
        query_batches = 0
        for offset, batch in batched_rows(query_rows, args.batch_size):
            texts: list[str] = []
            embed_texts: list[str] = []
            for row in batch:
                text = maybe_truncate_text(
                    str(row.get('text') or '').strip(),
                    args.max_text_chars,
                )
                texts.append(text)
                embed_texts.append(f'{query_prefix}{text}')
            vectors = encode_texts(
                model,
                embed_texts,
                args.batch_size,
                embedding_dim,
            )
            for inner_index, row in enumerate(batch):
                vector = vectors[inner_index]
                vector_dim = vector_dim or len(vector)
                index = offset + inner_index + 1
                write_jsonl_row(
                    queries_handle,
                    {
                        'name': f'beir_{profile.beir_dataset}_{index}',
                        'source_query_id': row.get('_id'),
                        'query_text': texts[inner_index],
                        'query_vector': vector,
                        'title_weight': 1.5,
                        'body_weight': 1.0,
                        'bm25_weight': 1.0,
                        'vector_weight': 1.0,
                        'k': args.top_k,
                    },
                )
                queries += 1
            query_batches += 1
            report_batch_progress(
                args,
                'queries',
                query_batches,
                queries,
                len(query_rows),
            )
            maybe_sleep_after_batch(args)

    metadata = {
        'profile': asdict(profile),
        'prepared_at_source': str(dataset_dir),
        'embedding_model': embedding_model,
        'embedding_device': str(model.device),
        'embedding_dim': embedding_dim,
        'source_vector_dim': source_vector_dim or vector_dim,
        'document_prefix': document_prefix,
        'query_prefix': query_prefix,
        'qrels_aware': bool(args.qrels_aware),
        'qrels_coverage': qrels_coverage,
        'max_text_chars': args.max_text_chars,
        'documents': documents,
        'queries': queries,
        'vector_dim': vector_dim,
        'vector_metric': profile.vector_metric,
        'docs_path': str(docs_path),
        'queries_path': str(queries_path),
    }
    metadata_tmp_path.write_text(
        json.dumps(metadata, indent=2) + '\n',
        'utf-8',
    )
    docs_tmp_path.replace(docs_path)
    queries_tmp_path.replace(queries_path)
    metadata_tmp_path.replace(metadata_path)
    return metadata


def profile_payload(profile: DatasetProfile) -> dict[str, Any]:
    return asdict(profile)


def main() -> None:
    args = parse_args()
    if args.action == 'list':
        payload = [profile_payload(PROFILES[name]) for name in sorted(PROFILES)]
        print(json.dumps(payload, indent=2))
        return

    profile = PROFILES[args.profile]
    if args.action == 'describe':
        print(json.dumps(profile_payload(profile), indent=2))
        return

    if profile.family == 'beir-hybrid':
        metadata = prepare_beir_fixture(profile, args)
    elif profile.family == 'big-ann-vector':
        metadata = prepare_bigann_fixture(profile, args)
    else:
        raise SystemExit(
            f'{profile.name} is registered but not yet implemented: '
            f'{profile.note}'
        )
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
