#!/usr/bin/env python3
"""Build a full-corpus P2.1 B1.125 source without materializing giant CSR."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import numpy as np
import psycopg
from psycopg import sql
from scipy import sparse


SCRIPT_DIR = Path(__file__).resolve().parent

from audit_m1930b_one_index_additive_closure import top_indices  # noqa: E402
from ii42_plain_query import plain_text_to_raw_terms  # noqa: E402
from prepare_m1930_lexical_posting_cache import (  # noqa: E402
    B,
    K1,
    lucene_idf,
    lucene_tfc,
)
from prepare_m1934_granite_transfer_surface import (  # noqa: E402
    VOCABULARY_SIZE,
    file_signature,
)


SCHEMA = 'p2_b1125_streaming_pg_v1'
LEXICAL_SCHEMA = 'p2_b1125_streaming_lexical_v1'
STATE_SCHEMA = 'p2_b1125_streaming_pg_state_v1'
SHARDED_SEMANTIC_SCHEMA = 'p2_b1125_m1914_semantic_shards_v1'
ROUTE = 'm1934_b1.125_rms_m4'
GLOBAL_SCALE = 6.281606583836263
SCALE_MULTIPLIER = 4.0
CLIP_MIN = 0.5
CLIP_MAX = 4.0


@dataclass(frozen=True)
class SemanticShard:
    ids_path: Path
    matrix_path: Path
    row_count: int
    start: int


@dataclass(frozen=True)
class SemanticSurface:
    identity: dict[str, Any]
    query_ids_path: Path
    query_matrix_path: Path
    qrels_path: Path
    row_count: int
    shards: tuple[SemanticShard, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--semantic-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--atom-relation', required=True)
    parser.add_argument('--base-schema', default='ii42_beir15')
    parser.add_argument('--base-doc-table', default='')
    parser.add_argument(
        '--id-policy',
        choices=('beir15', 'exact'),
        default='beir15',
        help=(
            'Map semantic IDs to database IDs. Use exact for already '
            'namespaced product datasets such as MTEB.'
        ),
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--tablespace', default='ii42_m603_betty')
    parser.add_argument('--budget-ratio', type=float, default=1.125)
    parser.add_argument(
        '--partition-postings',
        type=int,
        default=20_000_000,
    )
    parser.add_argument('--progress-every', type=int, default=100_000)
    parser.add_argument('--replace', action='store_true')
    return parser.parse_args()


def parse_relation(value: str) -> tuple[str, str]:
    parts = value.split('.')
    if len(parts) != 2 or not all(parts):
        raise ValueError(f'expected schema.table relation, got {value!r}')
    return parts[0], parts[1]


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    os.replace(temporary, path)


def atomic_save_npy(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + '.partial')
    with temporary.open('wb') as handle:
        np.save(handle, values, allow_pickle=False)
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if len(values) != len(set(values)):
        raise ValueError(f'duplicate IDs: {path}')
    return values


def database_id(
    value: str,
    dataset: str,
    kind: str,
    *,
    policy: str,
) -> str:
    if policy == 'exact':
        return value
    if policy != 'beir15':
        raise ValueError(f'unsupported ID policy: {policy}')
    prefix = f'beir15:{dataset}:{kind}:'
    return value if value.startswith(prefix) else f'{prefix}{value}'


def signature_identity(path: Path) -> dict[str, Any]:
    signature = file_signature(path)
    return {
        'sha256': signature['sha256'],
        'size': signature['size'],
    }


def load_semantic_surface(
    semantic_dir: Path,
    dataset: str,
) -> SemanticSurface:
    manifest_path = semantic_dir / 'manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('schema') != SHARDED_SEMANTIC_SCHEMA:
            raise ValueError(f'unsupported semantic manifest: {manifest_path}')
        contract = manifest.get('contract', {})
        if contract.get('dataset') != dataset:
            raise ValueError('semantic manifest dataset mismatch')
        shards: list[SemanticShard] = []
        start = 0
        for row in manifest['documents']['shards']:
            matrix_path = semantic_dir / row['matrix']
            ids_path = semantic_dir / row['ids']
            for path, expected in (
                (matrix_path, row['matrix_signature']),
                (ids_path, row['ids_signature']),
            ):
                if path.stat().st_size != int(expected['size']):
                    raise ValueError(f'semantic shard size mismatch: {path}')
                if sha256_file(path) != expected['sha256']:
                    raise ValueError(f'semantic shard digest mismatch: {path}')
            row_count = int(row['row_count'])
            shards.append(SemanticShard(
                ids_path=ids_path,
                matrix_path=matrix_path,
                row_count=row_count,
                start=start,
            ))
            start += row_count
        query_matrix_path = semantic_dir / manifest['queries']['matrix']
        query_ids_path = semantic_dir / manifest['queries']['ids']
        qrels_path = semantic_dir / manifest['queries']['qrels']
        return SemanticSurface(
            identity={
                'manifest': signature_identity(manifest_path),
                'schema': SHARDED_SEMANTIC_SCHEMA,
            },
            query_ids_path=query_ids_path,
            query_matrix_path=query_matrix_path,
            qrels_path=qrels_path,
            row_count=start,
            shards=tuple(shards),
        )

    matrix_path = semantic_dir / f'{dataset}.documents.npz'
    ids_path = semantic_dir / f'{dataset}.document_ids.txt'
    query_matrix_path = semantic_dir / f'{dataset}.queries.npz'
    query_ids_path = semantic_dir / f'{dataset}.query_ids.txt'
    qrels_path = semantic_dir / f'{dataset}.quality_qrels.json'
    summary_path = semantic_dir / 'summary.json'
    for path in (
        matrix_path,
        ids_path,
        query_matrix_path,
        query_ids_path,
        qrels_path,
        summary_path,
    ):
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError(path)
    matrix = sparse.load_npz(matrix_path)
    ids = read_ids(ids_path)
    if matrix.shape != (len(ids), VOCABULARY_SIZE):
        raise ValueError('legacy semantic surface shape mismatch')
    return SemanticSurface(
        identity={
            'documents': signature_identity(matrix_path),
            'document_ids': signature_identity(ids_path),
            'schema': 'legacy_m1914_semantic_surface',
            'summary': signature_identity(summary_path),
        },
        query_ids_path=query_ids_path,
        query_matrix_path=query_matrix_path,
        qrels_path=qrels_path,
        row_count=len(ids),
        shards=(SemanticShard(
            ids_path=ids_path,
            matrix_path=matrix_path,
            row_count=len(ids),
            start=0,
        ),),
    )


def relation_exists(
    conn: psycopg.Connection[Any],
    relation: str,
) -> bool:
    row = conn.execute(
        'SELECT to_regclass(%s) IS NOT NULL',
        (relation,),
    ).fetchone()
    return row is not None and bool(row[0])


def relation_count(
    conn: psycopg.Connection[Any],
    relation: str,
) -> int:
    schema_name, table_name = parse_relation(relation)
    row = conn.execute(
        sql.SQL('SELECT count(*) FROM {}.{}').format(
            sql.Identifier(schema_name),
            sql.Identifier(table_name),
        ),
    ).fetchone()
    if row is None:
        raise RuntimeError(f'cannot count relation: {relation}')
    return int(row[0])


def base_doc_table(args: argparse.Namespace) -> str:
    if args.base_doc_table:
        return args.base_doc_table
    return f'docs_{args.dataset.replace("-", "_")}'


def lexical_contract(
    args: argparse.Namespace,
    surface: SemanticSurface,
    document_count: int,
) -> dict[str, Any]:
    return {
        'base_doc_table': base_doc_table(args),
        'base_schema': args.base_schema,
        'dataset': args.dataset,
        'id_policy': args.id_policy,
        'document_count': document_count,
        'schema': LEXICAL_SCHEMA,
        'semantic_identity': surface.identity,
        'tokenizer': {
            'fold_diacritics': False,
            'lowercase': True,
            'stemming': False,
            'stopwords': None,
        },
        'weighting': {
            'b': B,
            'idf_method': 'lucene',
            'k1': K1,
        },
    }


def tokenized_document_rows(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
) -> Iterator[tuple[str, Sequence[str]]]:
    table_name = base_doc_table(args)
    query = sql.SQL("""
        SELECT doc_id, ii42_tokenize_text(
            text_content,
            true,
            NULL,
            false,
            false
        )
        FROM {}.{}
        ORDER BY doc_id
    """).format(
        sql.Identifier(args.base_schema),
        sql.Identifier(table_name),
    )
    cursor_name = f'p2_lexical_{table_name}'[:60]
    with conn.cursor(name=cursor_name) as cursor:
        cursor.itersize = 2_000
        cursor.execute(query)
        for doc_id, tokens in cursor:
            yield str(doc_id), tuple(tokens or ())


def load_or_build_lexical_statistics(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    surface: SemanticSurface,
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    output = args.output_root / 'lexical'
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    tokens_path = output / 'tokens.json'
    df_path = output / 'document_frequency.npy'
    document_count = relation_count(
        conn,
        f'{args.base_schema}.{base_doc_table(args)}',
    )
    if document_count != surface.row_count:
        raise ValueError(
            f'document count mismatch: database={document_count} '
            f'semantic={surface.row_count}',
        )
    contract = lexical_contract(args, surface, document_count)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('contract') != contract:
            raise ValueError(f'stale lexical cache: {manifest_path}')
        tokens = json.loads(tokens_path.read_text(encoding='utf-8'))
        document_frequency = np.load(df_path, allow_pickle=False)
        if len(tokens) != document_frequency.size:
            raise ValueError('lexical cache vocabulary mismatch')
        return tokens, document_frequency, manifest['statistics']

    vocabulary: dict[str, int] = {}
    tokens: list[str] = []
    document_frequency = array('I')
    total_document_length = 0
    lexical_postings = 0
    empty_documents = 0
    started = time.monotonic()
    rows = 0
    for rows, (_doc_id, raw_tokens) in enumerate(
        tokenized_document_rows(conn, args),
        start=1,
    ):
        counts = Counter(str(token) for token in raw_tokens)
        length = sum(counts.values())
        total_document_length += length
        lexical_postings += len(counts)
        empty_documents += int(length == 0)
        for token in counts:
            token_id = vocabulary.get(token)
            if token_id is None:
                token_id = len(tokens)
                vocabulary[token] = token_id
                tokens.append(token)
                document_frequency.append(0)
            document_frequency[token_id] += 1
        if rows % args.progress_every == 0:
            elapsed = max(time.monotonic() - started, 1.0e-9)
            print(
                f'[p2-stream] lexical documents={rows}/{document_count} '
                f'rows_per_s={rows / elapsed:.1f}',
                flush=True,
            )
    if rows != document_count:
        raise ValueError('lexical scan document count changed')
    if total_document_length <= 0:
        raise ValueError('average document length must be positive')
    df = np.frombuffer(document_frequency, dtype=np.uint32).copy()
    statistics = {
        'average_document_length': (
            float(total_document_length) / document_count
        ),
        'document_count': document_count,
        'empty_documents': empty_documents,
        'lexical_postings': lexical_postings,
        'max_document_frequency': int(df.max(initial=0)),
        'vocabulary_size': len(tokens),
    }
    tokens_path.write_text(
        json.dumps(tokens, ensure_ascii=False, separators=(',', ':')) + '\n',
        encoding='utf-8',
    )
    atomic_save_npy(df_path, df)
    manifest = {
        'contract': contract,
        'outputs': {
            'document_frequency': signature_identity(df_path),
            'tokens': signature_identity(tokens_path),
        },
        'statistics': statistics,
    }
    atomic_write_json(manifest_path, manifest)
    return tokens, df, statistics


def semantic_length_histogram(
    surface: SemanticSurface,
) -> tuple[np.ndarray, int]:
    histogram = np.zeros(VOCABULARY_SIZE + 1, dtype=np.int64)
    nonzeros = 0
    for shard in surface.shards:
        matrix = sparse.load_npz(shard.matrix_path).tocsr()
        lengths = np.diff(matrix.indptr)
        if matrix.shape != (shard.row_count, VOCABULARY_SIZE):
            raise ValueError(f'semantic shard shape mismatch: {shard.matrix_path}')
        histogram += np.bincount(
            lengths,
            minlength=histogram.size,
        )[:histogram.size]
        nonzeros += matrix.nnz
    if int(histogram.sum()) != surface.row_count:
        raise ValueError('semantic row histogram mismatch')
    return histogram, nonzeros


def base_pruning_count(histogram: np.ndarray, target: int) -> int:
    active_lengths = np.flatnonzero(histogram)
    high = int(active_lengths.max(initial=0))
    low = 0
    while low < high:
        middle = (low + high + 1) // 2
        required = int(
            np.dot(
                np.minimum(active_lengths, middle),
                histogram[active_lengths],
            ),
        )
        if required <= target:
            low = middle
        else:
            high = middle - 1
    return low


def ranked_offsets_uniform(
    matrix: sparse.csr_matrix,
    count: int,
) -> np.ndarray:
    rows = matrix.shape[0]
    if rows == 0 or count <= 0:
        return np.empty((rows, 0), dtype=np.int32)
    lengths = np.diff(matrix.indptr)
    width = int(lengths[0])
    if not bool(np.all(lengths == width)):
        raise ValueError('semantic shard rows are not uniform')
    values = matrix.data.reshape(rows, width)
    if count >= width:
        return np.argsort(-values, axis=1, kind='stable').astype(
            np.int32,
            copy=False,
        )
    candidates = np.argpartition(
        values,
        width - count,
        axis=1,
    )[:, -count:]
    candidate_values = np.take_along_axis(values, candidates, axis=1)
    order = np.argsort(-candidate_values, axis=1, kind='stable')
    return np.take_along_axis(candidates, order, axis=1).astype(
        np.int32,
        copy=False,
    )


def row_ranked_offsets(
    matrix: sparse.csr_matrix,
    count: int,
) -> list[np.ndarray] | np.ndarray:
    lengths = np.diff(matrix.indptr)
    if lengths.size and bool(np.all(lengths == lengths[0])):
        return ranked_offsets_uniform(matrix, count)
    rows: list[np.ndarray] = []
    for row_index in range(matrix.shape[0]):
        start = matrix.indptr[row_index]
        end = matrix.indptr[row_index + 1]
        rows.append(top_indices(matrix.data[start:end], min(count, end - start)))
    return rows


def prepare_semantic_plan(
    args: argparse.Namespace,
    surface: SemanticSurface,
    lexical_postings: int,
) -> dict[str, Any]:
    plan_path = args.output_root / 'semantic_plan.json'
    extras_path = args.output_root / 'semantic_extras.npy'
    histogram, source_nonzeros = semantic_length_histogram(surface)
    target = min(
        source_nonzeros,
        max(1, round(lexical_postings * args.budget_ratio)),
    )
    contract = {
        'budget_ratio': args.budget_ratio,
        'lexical_postings': lexical_postings,
        'semantic_identity': surface.identity,
        'source_nonzeros': source_nonzeros,
        'target_postings': target,
    }
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        if plan.get('contract') != contract:
            raise ValueError(f'stale semantic plan: {plan_path}')
        extras = np.load(extras_path, mmap_mode='r', allow_pickle=False)
        if extras.shape != (surface.row_count,):
            raise ValueError('semantic extra mask shape mismatch')
        return plan

    base_k = base_pruning_count(histogram, target)
    active_lengths = np.flatnonzero(histogram)
    base_count = int(np.dot(
        np.minimum(active_lengths, base_k),
        histogram[active_lengths],
    ))
    remainder = target - base_count
    extra_scores_path = args.output_root / 'semantic_extra_scores.npy'
    extra_scores = np.lib.format.open_memmap(
        extra_scores_path,
        mode='w+',
        dtype=np.float32,
        shape=(surface.row_count,),
    )
    extra_scores.fill(-np.inf)
    for shard in surface.shards:
        matrix = sparse.load_npz(shard.matrix_path).tocsr()
        lengths = np.diff(matrix.indptr)
        ranked = row_ranked_offsets(matrix, base_k + 1)
        for local_row in range(matrix.shape[0]):
            if lengths[local_row] <= base_k:
                continue
            offsets = ranked[local_row]
            row_start = matrix.indptr[local_row]
            extra_scores[shard.start + local_row] = matrix.data[
                row_start + int(offsets[base_k])
            ]
    extra_scores.flush()
    valid_extras = int(np.count_nonzero(np.isfinite(extra_scores)))
    if remainder > valid_extras:
        raise ValueError('balanced pruning cannot satisfy semantic budget')
    extras = np.zeros(surface.row_count, dtype=np.bool_)
    if remainder:
        order = np.argsort(-extra_scores, kind='stable')
        extras[order[:remainder]] = True
    atomic_save_npy(extras_path, extras)
    del extra_scores
    extra_scores_path.unlink()
    plan = {
        'base_k': base_k,
        'base_postings': base_count,
        'contract': contract,
        'extra_rows': remainder,
        'row_count': surface.row_count,
        'schema': 'p2_b1125_semantic_plan_v1',
    }
    atomic_write_json(plan_path, plan)
    return plan


def create_source_relation(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
) -> None:
    schema_name, table_name = parse_relation(args.atom_relation)
    with conn.transaction():
        conn.execute(
            sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(
                sql.Identifier(schema_name),
            ),
        )
        tablespace = (
            sql.SQL(' TABLESPACE {}').format(
                sql.Identifier(args.tablespace),
            )
            if args.tablespace
            else sql.SQL('')
        )
        conn.execute(sql.SQL("""
            CREATE UNLOGGED TABLE {}.{} (
                source_ordinal int8 NOT NULL,
                partition_id int4 NOT NULL,
                doc_id text NOT NULL,
                atom_ids int4[] NOT NULL,
                atom_impacts real[] NOT NULL
            ){}
        """).format(
            sql.Identifier(schema_name),
            sql.Identifier(table_name),
            tablespace,
        ))


def partition_table_name(table_name: str, partition_id: int) -> str:
    return f'{table_name[:48]}_p{partition_id:04d}'


def ensure_partition(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    partition_id: int,
) -> str:
    schema_name, table_name = parse_relation(args.atom_relation)
    child_name = partition_table_name(table_name, partition_id)
    tablespace = (
        sql.SQL(' TABLESPACE {}').format(sql.Identifier(args.tablespace))
        if args.tablespace
        else sql.SQL('')
    )
    with conn.transaction():
        conn.execute(sql.SQL("""
            CREATE UNLOGGED TABLE IF NOT EXISTS {}.{}
            (
                CHECK (partition_id = {})
            ) INHERITS ({}.{}){}
        """).format(
            sql.Identifier(schema_name),
            sql.Identifier(child_name),
            sql.Literal(partition_id),
            sql.Identifier(schema_name),
            sql.Identifier(table_name),
            tablespace,
        ))
    return f'{schema_name}.{child_name}'


def fetch_shard_tokens(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    document_ids: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    query = sql.SQL("""
        SELECT doc_id, ii42_tokenize_text(
            text_content,
            true,
            NULL,
            false,
            false
        )
        FROM {}.{}
        WHERE doc_id = ANY(%s)
    """).format(
        sql.Identifier(args.base_schema),
        sql.Identifier(base_doc_table(args)),
    )
    rows = conn.execute(query, (list(document_ids),)).fetchall()
    result = {
        str(doc_id): tuple(str(token) for token in (tokens or ()))
        for doc_id, tokens in rows
    }
    if len(result) != len(document_ids):
        missing = [value for value in document_ids if value not in result]
        raise ValueError(f'missing database documents: {missing[:5]}')
    return result


def semantic_offsets_for_shard(
    matrix: sparse.csr_matrix,
    *,
    base_k: int,
    extras: np.ndarray,
) -> list[np.ndarray]:
    lengths = np.diff(matrix.indptr)
    ranked = row_ranked_offsets(matrix, base_k + 1)
    selected: list[np.ndarray] = []
    for row_index, length in enumerate(lengths):
        count = min(base_k, int(length))
        if extras[row_index] and length > count:
            count += 1
        selected.append(np.asarray(ranked[row_index][:count], dtype=np.int32))
    return selected


def lexical_row(
    raw_tokens: Sequence[str],
    *,
    vocabulary: dict[str, int],
    idf: np.ndarray,
    average_document_length: float,
) -> tuple[np.ndarray, np.ndarray]:
    counts = Counter(str(token) for token in raw_tokens)
    if not counts:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )
    pairs = sorted(
        (vocabulary[token], frequency)
        for token, frequency in counts.items()
    )
    atom_ids = np.asarray([pair[0] for pair in pairs], dtype=np.int32)
    frequencies = np.asarray([pair[1] for pair in pairs], dtype=np.uint32)
    document_length = np.full(
        atom_ids.size,
        sum(counts.values()),
        dtype=np.uint32,
    )
    impacts = idf[atom_ids] * lucene_tfc(
        frequencies,
        document_length,
        average_document_length,
    )
    return atom_ids, impacts.astype(np.float32)


def source_state_contract(
    args: argparse.Namespace,
    surface: SemanticSurface,
    lexical_manifest: dict[str, Any],
    plan: dict[str, Any],
) -> dict[str, Any]:
    return {
        'atom_relation': args.atom_relation,
        'base_doc_table': base_doc_table(args),
        'base_schema': args.base_schema,
        'dataset': args.dataset,
        'lexical_contract': lexical_manifest['contract'],
        'partition_postings': args.partition_postings,
        'schema': SCHEMA,
        'semantic_identity': surface.identity,
        'semantic_plan': plan,
        'tablespace': args.tablespace,
    }


def open_source_state(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    contract: dict[str, Any],
) -> dict[str, Any]:
    state_path = args.output_root / 'source_state.json'
    if args.replace and relation_exists(conn, args.atom_relation):
        schema_name, table_name = parse_relation(args.atom_relation)
        with conn.transaction():
            conn.execute(sql.SQL('DROP TABLE {}.{} CASCADE').format(
                sql.Identifier(schema_name),
                sql.Identifier(table_name),
            ))
        if state_path.exists():
            state_path.unlink()
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('schema') != STATE_SCHEMA:
            raise ValueError(f'unowned P2 source state: {state_path}')
        if state.get('contract') != contract:
            raise ValueError(f'stale P2 source state: {state_path}')
        if not relation_exists(conn, args.atom_relation):
            raise ValueError('P2 source state exists without source table')
        expected_rows = int(state['completed_rows'])
        actual_rows = relation_count(conn, args.atom_relation)
        if actual_rows < expected_rows:
            raise ValueError('P2 source table lost committed rows')
        if actual_rows > expected_rows:
            schema_name, table_name = parse_relation(args.atom_relation)
            with conn.transaction():
                conn.execute(sql.SQL(
                    'DELETE FROM {}.{} WHERE source_ordinal >= %s'
                ).format(
                    sql.Identifier(schema_name),
                    sql.Identifier(table_name),
                ), (expected_rows,))
        return state
    if relation_exists(conn, args.atom_relation):
        raise ValueError(f'source relation already exists: {args.atom_relation}')
    create_source_relation(conn, args)
    state = {
        'completed_rows': 0,
        'completed_semantic_shards': 0,
        'contract': contract,
        'current_partition': 0,
        'current_partition_postings': 0,
        'partitions': [],
        'schema': STATE_SCHEMA,
    }
    atomic_write_json(state_path, state)
    return state


def copy_semantic_shard(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    *,
    shard: SemanticShard,
    matrix: sparse.csr_matrix,
    document_ids: Sequence[str],
    token_rows: dict[str, tuple[str, ...]],
    selected_offsets: Sequence[np.ndarray],
    vocabulary: dict[str, int],
    idf: np.ndarray,
    average_document_length: float,
    lexical_dims: int,
    state: dict[str, Any],
) -> None:
    schema_name, table_name = parse_relation(args.atom_relation)
    partitions = state['partitions']
    partition_id = int(state['current_partition'])
    partition_postings = int(state['current_partition_postings'])
    ensure_partition(conn, args, partition_id)
    rows_by_partition: dict[
        int,
        list[tuple[int, int, str, list[int], list[float]]],
    ] = {}
    for local_row, raw_id in enumerate(document_ids):
        full_id = database_id(
            raw_id,
            args.dataset,
            'd',
            policy=args.id_policy,
        )
        lexical_ids, lexical_impacts = lexical_row(
            token_rows[full_id],
            vocabulary=vocabulary,
            idf=idf,
            average_document_length=average_document_length,
        )
        row_start = matrix.indptr[local_row]
        offsets = selected_offsets[local_row]
        semantic_ids = matrix.indices[row_start + offsets]
        semantic_impacts = matrix.data[row_start + offsets]
        semantic_order = np.argsort(semantic_ids)
        semantic_ids = semantic_ids[semantic_order] + lexical_dims
        semantic_impacts = semantic_impacts[semantic_order]
        atom_ids = np.concatenate((lexical_ids, semantic_ids))
        atom_impacts = np.concatenate((lexical_impacts, semantic_impacts))
        posting_count = int(atom_ids.size)
        if posting_count <= 0:
            raise ValueError(f'P2 source row has no atoms: {full_id}')
        if (
            partition_postings > 0
            and partition_postings + posting_count > args.partition_postings
        ):
            partition_id += 1
            partition_postings = 0
            ensure_partition(conn, args, partition_id)
        while len(partitions) <= partition_id:
            relation = ensure_partition(conn, args, len(partitions))
            partitions.append({
                'document_count': 0,
                'partition_id': len(partitions),
                'postings': 0,
                'relation': relation,
            })
        partitions[partition_id]['document_count'] += 1
        partitions[partition_id]['postings'] += posting_count
        partition_postings += posting_count
        ordinal = shard.start + local_row
        rows_by_partition.setdefault(partition_id, []).append((
            ordinal,
            partition_id,
            full_id,
            atom_ids.astype(np.int64).tolist(),
            atom_impacts.astype(np.float64).tolist(),
        ))
    with conn.transaction():
        with conn.cursor() as cursor:
            for target_partition, rows_payload in rows_by_partition.items():
                child_name = partition_table_name(
                    table_name,
                    target_partition,
                )
                copy_sql = sql.SQL("""
                    COPY {}.{} (
                        source_ordinal,
                        partition_id,
                        doc_id,
                        atom_ids,
                        atom_impacts
                    ) FROM STDIN
                """).format(
                    sql.Identifier(schema_name),
                    sql.Identifier(child_name),
                )
                with cursor.copy(copy_sql) as copy:
                    for row in rows_payload:
                        copy.write_row(row)
    state['current_partition'] = partition_id
    state['current_partition_postings'] = partition_postings


def build_source(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    *,
    surface: SemanticSurface,
    tokens: list[str],
    document_frequency: np.ndarray,
    lexical_manifest: dict[str, Any],
    plan: dict[str, Any],
) -> dict[str, Any]:
    contract = source_state_contract(
        args,
        surface,
        lexical_manifest,
        plan,
    )
    state = open_source_state(conn, args, contract)
    vocabulary = {token: index for index, token in enumerate(tokens)}
    idf = lucene_idf(surface.row_count, document_frequency)
    extras = np.load(
        args.output_root / 'semantic_extras.npy',
        mmap_mode='r',
        allow_pickle=False,
    )
    started = time.monotonic()
    first_shard = int(state['completed_semantic_shards'])
    for shard_index, shard in enumerate(surface.shards[first_shard:], start=first_shard):
        matrix = sparse.load_npz(shard.matrix_path).tocsr()
        raw_ids = read_ids(shard.ids_path)
        if len(raw_ids) != shard.row_count:
            raise ValueError(f'semantic shard ID mismatch: {shard.ids_path}')
        full_ids = [
            database_id(
                value,
                args.dataset,
                'd',
                policy=args.id_policy,
            )
            for value in raw_ids
        ]
        token_rows = fetch_shard_tokens(conn, args, full_ids)
        selected = semantic_offsets_for_shard(
            matrix,
            base_k=int(plan['base_k']),
            extras=extras[shard.start:shard.start + shard.row_count],
        )
        copy_semantic_shard(
            conn,
            args,
            shard=shard,
            matrix=matrix,
            document_ids=raw_ids,
            token_rows=token_rows,
            selected_offsets=selected,
            vocabulary=vocabulary,
            idf=idf,
            average_document_length=float(
                lexical_manifest['statistics']['average_document_length'],
            ),
            lexical_dims=len(tokens),
            state=state,
        )
        state['completed_semantic_shards'] = shard_index + 1
        state['completed_rows'] = shard.start + shard.row_count
        atomic_write_json(args.output_root / 'source_state.json', state)
        elapsed = max(time.monotonic() - started, 1.0e-9)
        print(
            f'[p2-stream] source shards={shard_index + 1}/'
            f'{len(surface.shards)} documents={state["completed_rows"]}/'
            f'{surface.row_count} rows_per_s='
            f'{(state["completed_rows"] - surface.shards[first_shard].start) / elapsed:.1f}',
            flush=True,
        )
    if int(state['completed_rows']) != surface.row_count:
        raise ValueError('P2 source build did not complete all documents')
    return state


def finalize_source_indexes(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    state: dict[str, Any],
) -> None:
    with conn.transaction():
        for partition in state['partitions']:
            schema_name, table_name = parse_relation(partition['relation'])
            conn.execute(sql.SQL('ANALYZE {}.{}').format(
                sql.Identifier(schema_name),
                sql.Identifier(table_name),
            ))


def compute_rms_from_source(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    *,
    total_dims: int,
    document_count: int,
) -> np.ndarray:
    output = args.output_root / 'query_calibration_stats.npz'
    if output.is_file():
        with np.load(output) as payload:
            rms = payload['rms'].astype(np.float32, copy=True)
            count = int(payload['document_count'])
            dims = int(payload['total_dims'])
        if count != document_count or dims != total_dims:
            raise ValueError('stale P2 query calibration statistics')
        return rms
    squared_sum = np.zeros(total_dims, dtype=np.float64)
    schema_name, table_name = parse_relation(args.atom_relation)
    cursor_name = f'p2_rms_{table_name}'[:60]
    rows = 0
    with conn.cursor(name=cursor_name) as cursor:
        cursor.itersize = 512
        cursor.execute(sql.SQL(
            'SELECT atom_ids, atom_impacts FROM {}.{}'
        ).format(
            sql.Identifier(schema_name),
            sql.Identifier(table_name),
        ))
        for atom_ids, atom_impacts in cursor:
            ids = np.asarray(atom_ids, dtype=np.int64)
            impacts = np.asarray(atom_impacts, dtype=np.float64)
            np.add.at(squared_sum, ids, impacts * impacts)
            rows += 1
            if rows % args.progress_every == 0:
                print(
                    f'[p2-stream] rms documents={rows}/{document_count}',
                    flush=True,
                )
    if rows != document_count:
        raise ValueError('P2 RMS source document count mismatch')
    rms = np.sqrt(squared_sum / document_count).astype(np.float32)
    temporary = output.with_suffix('.npz.partial')
    with temporary.open('wb') as handle:
        np.savez_compressed(
            handle,
            document_count=np.asarray(document_count, dtype=np.int64),
            rms=rms,
            total_dims=np.asarray(total_dims, dtype=np.int64),
        )
    os.replace(temporary, output)
    return rms


def load_query_texts(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
) -> dict[str, str]:
    rows = conn.execute(
        sql.SQL("""
            SELECT query_row.query_id, query_row.text_content
            FROM {}.queries AS query_row
            WHERE query_row.dataset = %s
              AND EXISTS (
                  SELECT 1
                  FROM {}.qrels AS qrel
                  WHERE qrel.dataset = %s
                    AND qrel.query_id = query_row.query_id
                    AND qrel.score > 0
              )
        """).format(
            sql.Identifier(args.base_schema),
            sql.Identifier(args.base_schema),
        ),
        (args.dataset, args.dataset),
    ).fetchall()
    return {str(query_id): str(text) for query_id, text in rows}


def write_query_atoms(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    *,
    surface: SemanticSurface,
    tokens: list[str],
    rms: np.ndarray,
) -> Path:
    output = args.output_root / 'queries.jsonl'
    if output.is_file():
        return output
    query_matrix = sparse.load_npz(surface.query_matrix_path).tocsr()
    query_ids = read_ids(surface.query_ids_path)
    if query_matrix.shape != (len(query_ids), VOCABULARY_SIZE):
        raise ValueError('semantic query surface shape mismatch')
    query_texts = load_query_texts(conn, args)
    token_to_id = {token: index for index, token in enumerate(tokens)}
    lexical_dims = len(tokens)
    temporary = output.with_suffix('.jsonl.partial')
    with temporary.open('w', encoding='utf-8') as handle:
        for row_index, raw_id in enumerate(query_ids):
            full_id = database_id(
                raw_id,
                args.dataset,
                'q',
                policy=args.id_policy,
            )
            text = query_texts.get(full_id)
            if text is None:
                raise ValueError(f'missing query text: {full_id}')
            counts = Counter(plain_text_to_raw_terms(text).split())
            lexical_pairs = sorted(
                (token_to_id[token], float(frequency))
                for token, frequency in counts.items()
                if token in token_to_id
            )
            start = query_matrix.indptr[row_index]
            end = query_matrix.indptr[row_index + 1]
            semantic_ids = query_matrix.indices[start:end]
            semantic_impacts = query_matrix.data[start:end].astype(
                np.float32,
                copy=True,
            )
            lexical_proxy = sum(
                impact * float(rms[atom_id])
                for atom_id, impact in lexical_pairs
            )
            semantic_proxy = float(np.dot(
                semantic_impacts.astype(np.float64),
                rms[lexical_dims + semantic_ids].astype(np.float64),
            ))
            raw_scale = (
                lexical_proxy / semantic_proxy
                if lexical_proxy > 0.0 and semantic_proxy > 0.0
                else GLOBAL_SCALE
            )
            query_scale = float(np.clip(
                raw_scale * SCALE_MULTIPLIER,
                GLOBAL_SCALE * CLIP_MIN,
                GLOBAL_SCALE * CLIP_MAX,
            ))
            semantic_impacts *= np.float32(query_scale)
            atom_ids = [atom_id for atom_id, _value in lexical_pairs]
            atom_impacts = [value for _atom_id, value in lexical_pairs]
            atom_ids.extend(
                int(lexical_dims + atom_id) for atom_id in semantic_ids
            )
            atom_impacts.extend(float(value) for value in semantic_impacts)
            order = np.argsort(np.asarray(atom_ids, dtype=np.int64))
            handle.write(json.dumps({
                'atom_ids': [atom_ids[int(index)] for index in order],
                'atom_impacts': [
                    atom_impacts[int(index)] for index in order
                ],
                'id': full_id,
                'metadata': {
                    'dataset': args.dataset,
                    'route': ROUTE,
                },
            }, separators=(',', ':')) + '\n')
    os.replace(temporary, output)
    return output


def source_manifest(
    args: argparse.Namespace,
    *,
    surface: SemanticSurface,
    tokens: list[str],
    lexical_manifest: dict[str, Any],
    plan: dict[str, Any],
    state: dict[str, Any],
    query_atoms: Path,
) -> dict[str, Any]:
    return {
        'contract': {
            'atom_relation': args.atom_relation,
            'base_doc_table': (
                f'{args.base_schema}.{base_doc_table(args)}'
            ),
            'budget_ratio': args.budget_ratio,
            'dataset': args.dataset,
            'id_policy': args.id_policy,
            'lexical_dimensions': len(tokens),
            'route': ROUTE,
            'semantic_dimensions': VOCABULARY_SIZE,
            'semantic_identity': surface.identity,
            'tablespace': args.tablespace,
            'total_dimensions': len(tokens) + VOCABULARY_SIZE,
        },
        'outputs': {
            'lexical_vocabulary': str(
                (args.output_root / 'lexical/tokens.json').resolve(),
            ),
            'query_atoms': str(query_atoms.resolve()),
            'query_calibration_stats': str(
                (args.output_root / 'query_calibration_stats.npz').resolve(),
            ),
        },
        'partitions': state['partitions'],
        'schema': SCHEMA,
        'semantic_plan': plan,
        'statistics': {
            **lexical_manifest['statistics'],
            'combined_postings': sum(
                int(row['postings']) for row in state['partitions']
            ),
            'semantic_postings': int(
                plan['contract']['target_postings'],
            ),
        },
    }


def validate_args(args: argparse.Namespace) -> None:
    if not args.dataset.strip():
        raise ValueError('dataset must not be empty')
    if not math.isclose(args.budget_ratio, 1.125):
        raise ValueError('P2.1 budget ratio is locked to 1.125')
    if args.partition_postings <= 0:
        raise ValueError('--partition-postings must be positive')
    if args.progress_every <= 0:
        raise ValueError('--progress-every must be positive')


def main() -> int:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    surface = load_semantic_surface(args.semantic_dir, args.dataset)
    with psycopg.connect(args.dsn) as conn:
        conn.execute('SELECT set_config(%s, %s, false)', (
            'statement_timeout',
            '0',
        ))
        tokens, document_frequency, lexical_statistics = (
            load_or_build_lexical_statistics(conn, args, surface)
        )
        lexical_manifest = json.loads(
            (args.output_root / 'lexical/manifest.json').read_text(
                encoding='utf-8',
            ),
        )
        plan = prepare_semantic_plan(
            args,
            surface,
            int(lexical_statistics['lexical_postings']),
        )
        state = build_source(
            conn,
            args,
            surface=surface,
            tokens=tokens,
            document_frequency=document_frequency,
            lexical_manifest=lexical_manifest,
            plan=plan,
        )
        finalize_source_indexes(conn, args, state)
        rms = compute_rms_from_source(
            conn,
            args,
            total_dims=len(tokens) + VOCABULARY_SIZE,
            document_count=surface.row_count,
        )
        query_atoms = write_query_atoms(
            conn,
            args,
            surface=surface,
            tokens=tokens,
            rms=rms,
        )
    manifest = source_manifest(
        args,
        surface=surface,
        tokens=tokens,
        lexical_manifest=lexical_manifest,
        plan=plan,
        state=state,
        query_atoms=query_atoms,
    )
    atomic_write_json(args.output_root / 'manifest.json', manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
