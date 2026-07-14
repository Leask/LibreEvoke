#!/usr/bin/env python3
"""Build exact II42 lexical posting matrices for M1930 closure tests."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import psycopg
from psycopg import sql
from scipy import sparse


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ii42_plain_query import plain_text_to_raw_terms  # noqa: E402


DEFAULT_DATASETS = ('fiqa', 'arguana', 'nfcorpus', 'scifact')
DEFAULT_DSN = 'dbname=postgres'
K1 = 1.5
B = 0.75


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--semantic-root',
        type=Path,
        default=Path(
            'runs/m1916_p1_m1914_common_native_v1/m1914_surfaces'
        ),
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=Path('runs/m1930_lexical_posting_cache_v1'),
    )
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument('--base-schema', default='ii42_beir15')
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--progress-every', type=int, default=10000)
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def parse_datasets(value: str) -> tuple[str, ...]:
    datasets = tuple(item.strip() for item in value.split(',') if item.strip())
    if not datasets:
        raise ValueError('at least one dataset is required')
    if len(datasets) != len(set(datasets)):
        raise ValueError('datasets must be unique')
    return datasets


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'sha256': digest.hexdigest(),
        'size': stat.st_size,
    }


def read_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if len(values) != len(set(values)):
        raise ValueError(f'duplicate IDs: {path}')
    return values


def canonical_id(value: str, dataset: str, kind: str) -> str:
    prefix = f'beir15:{dataset}:{kind}:'
    return value.removeprefix(prefix)


def lucene_idf(document_count: int, document_frequency: np.ndarray) -> np.ndarray:
    frequencies = document_frequency.astype(np.float64, copy=False)
    return np.log1p(
        (document_count - frequencies + 0.5) / (frequencies + 0.5)
    )


def lucene_tfc(
    term_frequency: np.ndarray,
    document_length: np.ndarray,
    average_document_length: float,
) -> np.ndarray:
    frequencies = term_frequency.astype(np.float64, copy=False)
    lengths = document_length.astype(np.float64, copy=False)
    denominator = K1 * (
        (1.0 - B) + B * lengths / average_document_length
    ) + frequencies
    return frequencies / denominator


def matrix_from_tokenized_documents(
    rows: Iterable[tuple[str, Sequence[str]]],
    *,
    expected_ids: Sequence[str],
    dataset: str,
    progress_every: int = 0,
) -> tuple[sparse.csr_matrix, list[str], dict[str, Any]]:
    id_to_row = {value: offset for offset, value in enumerate(expected_ids)}
    vocabulary: dict[str, int] = {}
    tokens_by_id: list[str] = []
    document_frequency = array('I')
    posting_rows = array('I')
    posting_columns = array('I')
    term_frequencies = array('I')
    document_lengths = np.zeros(len(expected_ids), dtype=np.uint32)
    seen = np.zeros(len(expected_ids), dtype=np.bool_)

    for count, (raw_id, tokens) in enumerate(rows, start=1):
        document_id = canonical_id(str(raw_id), dataset, 'd')
        row_index = id_to_row.get(document_id)
        if row_index is None:
            raise ValueError(f'unexpected document ID: {raw_id}')
        if seen[row_index]:
            raise ValueError(f'duplicate document ID: {raw_id}')
        seen[row_index] = True
        token_counts = Counter(str(token) for token in tokens)
        document_lengths[row_index] = sum(token_counts.values())
        for token, frequency in token_counts.items():
            token_id = vocabulary.get(token)
            if token_id is None:
                token_id = len(tokens_by_id)
                vocabulary[token] = token_id
                tokens_by_id.append(token)
                document_frequency.append(0)
            document_frequency[token_id] += 1
            posting_rows.append(row_index)
            posting_columns.append(token_id)
            term_frequencies.append(frequency)
        if progress_every and count % progress_every == 0:
            print(f'[m1930-lexical] documents={count}', flush=True)

    if not bool(seen.all()):
        missing = [
            expected_ids[offset]
            for offset in np.flatnonzero(~seen)[:5]
        ]
        raise ValueError(f'missing documents: {missing}')
    average_length = float(document_lengths.mean())
    if not math.isfinite(average_length) or average_length <= 0.0:
        raise ValueError('average document length must be positive')

    rows_array = np.frombuffer(posting_rows, dtype=np.uint32).astype(
        np.int64,
        copy=False,
    )
    columns_array = np.frombuffer(
        posting_columns,
        dtype=np.uint32,
    ).astype(np.int64, copy=False)
    frequencies_array = np.frombuffer(
        term_frequencies,
        dtype=np.uint32,
    )
    df_array = np.frombuffer(document_frequency, dtype=np.uint32)
    impacts = lucene_idf(len(expected_ids), df_array[columns_array])
    impacts *= lucene_tfc(
        frequencies_array,
        document_lengths[rows_array],
        average_length,
    )
    matrix = sparse.coo_matrix(
        (
            impacts.astype(np.float32),
            (rows_array, columns_array),
        ),
        shape=(len(expected_ids), len(tokens_by_id)),
        dtype=np.float32,
    ).tocsr()
    matrix.sort_indices()
    stats = {
        'average_document_length': average_length,
        'document_count': len(expected_ids),
        'empty_documents': int(np.count_nonzero(document_lengths == 0)),
        'max_document_frequency': int(df_array.max(initial=0)),
        'max_document_frequency_ratio': (
            float(df_array.max(initial=0)) / len(expected_ids)
        ),
        'posting_count': int(matrix.nnz),
        'vocabulary_size': len(tokens_by_id),
    }
    return matrix, tokens_by_id, stats


def matrix_from_tokenized_queries(
    rows: Iterable[tuple[str, Sequence[str]]],
    *,
    expected_ids: Sequence[str],
    dataset: str,
    vocabulary: dict[str, int],
) -> tuple[sparse.csr_matrix, dict[str, Any]]:
    id_to_row = {value: offset for offset, value in enumerate(expected_ids)}
    posting_rows: list[int] = []
    posting_columns: list[int] = []
    weights: list[float] = []
    seen = np.zeros(len(expected_ids), dtype=np.bool_)
    unknown_tokens = 0

    for raw_id, tokens in rows:
        query_id = canonical_id(str(raw_id), dataset, 'q')
        row_index = id_to_row.get(query_id)
        if row_index is None:
            raise ValueError(f'unexpected query ID: {raw_id}')
        if seen[row_index]:
            raise ValueError(f'duplicate query ID: {raw_id}')
        seen[row_index] = True
        for token, frequency in Counter(str(token) for token in tokens).items():
            token_id = vocabulary.get(token)
            if token_id is None:
                unknown_tokens += frequency
                continue
            posting_rows.append(row_index)
            posting_columns.append(token_id)
            weights.append(float(frequency))

    if not bool(seen.all()):
        missing = [
            expected_ids[offset]
            for offset in np.flatnonzero(~seen)[:5]
        ]
        raise ValueError(f'missing queries: {missing}')
    matrix = sparse.coo_matrix(
        (
            np.asarray(weights, dtype=np.float32),
            (
                np.asarray(posting_rows, dtype=np.int64),
                np.asarray(posting_columns, dtype=np.int64),
            ),
        ),
        shape=(len(expected_ids), len(vocabulary)),
        dtype=np.float32,
    ).tocsr()
    matrix.sort_indices()
    return matrix, {
        'empty_queries': int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
        'posting_count': int(matrix.nnz),
        'query_count': len(expected_ids),
        'unknown_token_occurrences': unknown_tokens,
    }


def tokenized_rows(
    conn: psycopg.Connection[Any],
    *,
    relation: str,
    id_column: str,
    where_dataset: str | None = None,
) -> Iterator[tuple[str, Sequence[str]]]:
    schema, table = relation.split('.', maxsplit=1)
    where_sql = sql.SQL('WHERE dataset = %s') if where_dataset else sql.SQL('')
    query = sql.SQL("""
        SELECT {}, ii42_tokenize_text(
            text_content,
            true,
            NULL,
            false,
            false
        )
        FROM {}.{}
        {}
        ORDER BY {}
    """).format(
        sql.Identifier(id_column),
        sql.Identifier(schema),
        sql.Identifier(table),
        where_sql,
        sql.Identifier(id_column),
    )
    cursor_name = f'm1930_{table}_{id_column}'[:60]
    with conn.cursor(name=cursor_name) as cursor:
        cursor.itersize = 1000
        cursor.execute(query, (where_dataset,) if where_dataset else ())
        for row_id, tokens in cursor:
            yield str(row_id), tuple(tokens or ())


def raw_query_rows(
    conn: psycopg.Connection[Any],
    *,
    relation: str,
    dataset: str,
) -> Iterator[tuple[str, Sequence[str]]]:
    schema, table = relation.split('.', maxsplit=1)
    query = sql.SQL("""
        SELECT query_id, text_content
        FROM {}.{}
        WHERE dataset = %s
        ORDER BY query_id
    """).format(
        sql.Identifier(schema),
        sql.Identifier(table),
    )
    for query_id, text_content in conn.execute(query, (dataset,)):
        raw_terms = plain_text_to_raw_terms(str(text_content))
        yield str(query_id), tuple(raw_terms.split())


def expected_contract(
    *,
    dataset: str,
    semantic_root: Path,
    base_schema: str,
) -> dict[str, Any]:
    dataset_root = semantic_root / dataset
    document_ids = dataset_root / f'{dataset}.document_ids.txt'
    query_ids = dataset_root / f'{dataset}.query_ids.txt'
    return {
        'base_schema': base_schema,
        'dataset': dataset,
        'document_ids': file_signature(document_ids),
        'query_ids': file_signature(query_ids),
        'schema': 'm1930_lexical_posting_cache_v1',
        'tokenizer': {
            'documents': {
                'fold_diacritics': False,
                'lowercase': True,
                'stemming': False,
                'stopwords': None,
            },
            'queries': 'ii42_plain_query_v1',
        },
        'weighting': {
            'b': B,
            'idf_method': 'lucene',
            'k1': K1,
            'method': 'lucene',
        },
    }


def output_paths(output_root: Path, dataset: str) -> dict[str, Path]:
    root = output_root / dataset
    return {
        'documents': root / f'{dataset}.lexical.documents.npz',
        'manifest': root / 'manifest.json',
        'queries': root / f'{dataset}.lexical.queries.npz',
        'tokens': root / f'{dataset}.lexical.tokens.json',
    }


def prepare_dataset(
    conn: psycopg.Connection[Any],
    *,
    dataset: str,
    semantic_root: Path,
    output_root: Path,
    base_schema: str,
    progress_every: int,
    force: bool,
) -> dict[str, Any]:
    paths = output_paths(output_root, dataset)
    contract = expected_contract(
        dataset=dataset,
        semantic_root=semantic_root,
        base_schema=base_schema,
    )
    if paths['manifest'].is_file() and not force:
        payload = json.loads(paths['manifest'].read_text(encoding='utf-8'))
        if payload.get('contract') != contract:
            raise ValueError(f'{dataset}: existing lexical cache is stale')
        for key in ('documents', 'queries', 'tokens'):
            if payload.get('outputs', {}).get(key) != file_signature(paths[key]):
                raise ValueError(f'{dataset}: incomplete lexical cache')
        print(f'[m1930-lexical] dataset={dataset} reused=true', flush=True)
        return payload

    dataset_root = semantic_root / dataset
    document_ids = read_ids(dataset_root / f'{dataset}.document_ids.txt')
    query_ids = read_ids(dataset_root / f'{dataset}.query_ids.txt')
    table_dataset = dataset.replace('-', '_')
    documents, tokens, document_stats = matrix_from_tokenized_documents(
        tokenized_rows(
            conn,
            relation=f'{base_schema}.docs_{table_dataset}',
            id_column='doc_id',
        ),
        expected_ids=document_ids,
        dataset=dataset,
        progress_every=progress_every,
    )
    vocabulary = {token: offset for offset, token in enumerate(tokens)}
    queries, query_stats = matrix_from_tokenized_queries(
        raw_query_rows(
            conn,
            relation=f'{base_schema}.queries',
            dataset=dataset,
        ),
        expected_ids=query_ids,
        dataset=dataset,
        vocabulary=vocabulary,
    )
    paths['manifest'].parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(paths['documents'], documents, compressed=True)
    sparse.save_npz(paths['queries'], queries, compressed=True)
    paths['tokens'].write_text(
        json.dumps(tokens, ensure_ascii=False, separators=(',', ':')) + '\n',
        encoding='utf-8',
    )
    payload = {
        'contract': contract,
        'document_stats': document_stats,
        'outputs': {
            key: file_signature(paths[key])
            for key in ('documents', 'queries', 'tokens')
        },
        'query_stats': query_stats,
    }
    paths['manifest'].write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(
        f'[m1930-lexical] dataset={dataset} '
        f'documents={documents.shape[0]} postings={documents.nnz} '
        f'vocabulary={documents.shape[1]}',
        flush=True,
    )
    return payload


def main() -> int:
    args = parse_args()
    if args.progress_every <= 0:
        raise ValueError('--progress-every must be positive')
    datasets = parse_datasets(args.datasets)
    summaries: dict[str, Any] = {}
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            summaries[dataset] = prepare_dataset(
                conn,
                dataset=dataset,
                semantic_root=args.semantic_root,
                output_root=args.output_root,
                base_schema=args.base_schema,
                progress_every=args.progress_every,
                force=args.force,
            )
    print(json.dumps(summaries, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
