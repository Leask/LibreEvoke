#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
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
DEFAULT_EMBEDDING_MODEL = 'BAAI/bge-m3'
DEFAULT_BEIR_DIR = oracle.DEFAULT_BEIR_DIR
DEFAULT_DOCS_LIMIT = 5000
DEFAULT_QUERY_LIMIT = 100
DEFAULT_BATCH_SIZE = 64


@dataclass(frozen=True)
class DatasetProfile:
    name: str
    family: str
    source: str
    vector_metric: str
    status: str
    note: str
    beir_dataset: str | None = None


PROFILES: dict[str, DatasetProfile] = {
    'beir-scifact-bge-m3': DatasetProfile(
        name='beir-scifact-bge-m3',
        family='beir-hybrid',
        source='BEIR official + BGE-M3',
        vector_metric='cosine',
        status='ready',
        note='Runnable locally; recommended first standard hybrid baseline.',
        beir_dataset='scifact',
    ),
    'beir-fiqa-bge-m3': DatasetProfile(
        name='beir-fiqa-bge-m3',
        family='beir-hybrid',
        source='BEIR official + BGE-M3',
        vector_metric='cosine',
        status='ready',
        note='Runnable locally; useful medium-scale financial retrieval set.',
        beir_dataset='fiqa',
    ),
    'beir-scidocs-bge-m3': DatasetProfile(
        name='beir-scidocs-bge-m3',
        family='beir-hybrid',
        source='BEIR official + BGE-M3',
        vector_metric='cosine',
        status='ready',
        note='Runnable locally; science-domain hybrid baseline.',
        beir_dataset='scidocs',
    ),
    'beir-quora-bge-m3': DatasetProfile(
        name='beir-quora-bge-m3',
        family='beir-hybrid',
        source='BEIR official + BGE-M3',
        vector_metric='cosine',
        status='ready',
        note='Runnable locally; duplicate-question retrieval baseline.',
        beir_dataset='quora',
    ),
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
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Prepare standard BM25v benchmark fixtures.'
    )
    parser.add_argument(
        '--profile',
        default='beir-scifact-bge-m3',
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
        default=DEFAULT_EMBEDDING_MODEL,
        help='SentenceTransformers model used for dense query/document vectors.',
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


def load_sentence_transformer(model_name: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            'Preparing BGE-M3 fixtures requires sentence-transformers.'
        ) from exc
    return SentenceTransformer(model_name)


def encode_texts(
    model: Any,
    texts: list[str],
    batch_size: int,
) -> list[list[float]]:
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return embeddings.tolist()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')


def read_beir_rows(
    dataset_dir: Path,
    docs_limit: int,
    query_limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    corpus_rows = oracle.read_jsonl(dataset_dir / 'corpus.jsonl', docs_limit)
    query_rows = oracle.read_jsonl(dataset_dir / 'queries.jsonl', query_limit)
    return corpus_rows, query_rows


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
    corpus_rows, query_rows = read_beir_rows(
        dataset_dir,
        args.docs_limit,
        args.query_limit,
    )
    doc_texts: list[str] = []
    query_texts: list[str] = []
    for row in corpus_rows:
        title, body = oracle.combine_beir_text(row)
        combined = f'{title}\n{body}'.strip()
        doc_texts.append(combined)
    for row in query_rows:
        query_texts.append(str(row.get('text') or '').strip())

    model = load_sentence_transformer(args.embedding_model)
    doc_vectors = encode_texts(model, doc_texts, args.batch_size)
    query_vectors = encode_texts(model, query_texts, args.batch_size)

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
    for index, (row, vector) in enumerate(
        zip(corpus_rows, doc_vectors, strict=True),
        start=1,
    ):
        title, body = oracle.combine_beir_text(row)
        docs_rows.append(
            {
                'doc_id': index,
                'source_doc_id': row.get('_id'),
                'title': title,
                'body': body,
                'vector': vector,
                'year': 2020 + (index % 5),
                'category': f'beir:{profile.beir_dataset}',
                'deleted': False,
            }
        )

    query_rows_out: list[dict[str, Any]] = []
    for index, (row, vector) in enumerate(
        zip(query_rows, query_vectors, strict=True),
        start=1,
    ):
        text = str(row.get('text') or '').strip()
        query_rows_out.append(
            {
                'name': f'beir_{profile.beir_dataset}_{index}',
                'source_query_id': row.get('_id'),
                'query_text': text,
                'query_vector': vector,
                'title_weight': 1.5,
                'body_weight': 1.0,
                'bm25_weight': 1.0,
                'vector_weight': 1.0,
                'k': args.top_k,
            }
        )

    write_jsonl(docs_path, docs_rows)
    write_jsonl(queries_path, query_rows_out)
    metadata = {
        'profile': asdict(profile),
        'prepared_at_source': str(dataset_dir),
        'embedding_model': args.embedding_model,
        'documents': len(docs_rows),
        'queries': len(query_rows_out),
        'vector_dim': len(doc_vectors[0]) if doc_vectors else 0,
        'vector_metric': profile.vector_metric,
        'docs_path': str(docs_path),
        'queries_path': str(queries_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', 'utf-8')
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
