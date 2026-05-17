#!/usr/bin/env python3

from __future__ import annotations

from argparse import Namespace
from dataclasses import replace

import benchmark_bm25v_oracle as oracle
import benchmark_bm25v_pg_readiness_matrix as readiness


def main() -> None:
    docs = [
        oracle.Document(
            doc_id=index,
            title_tokens=tuple(title.split()),
            body_tokens=tuple(body.split()),
            vector=vector,
            year=2024,
            category='test',
        )
        for index, title, body, vector in (
            (1, 'neural search', 'vector bm25 hybrid', (1.0, 0.0, 0.0)),
            (2, 'database index', 'postgres bm25 extension', (0.9, 0.1, 0.0)),
            (3, 'image retrieval', 'vision vector search', (0.0, 1.0, 0.0)),
            (4, 'policy document', 'legal text search', (0.0, 0.0, 1.0)),
            (5, 'hybrid rag', 'neural sparse dense retrieval', (0.8, 0.2, 0.0)),
            (6, 'random note', 'unrelated content', (0.0, 0.1, 0.9)),
        )
    ]
    query = oracle.QuerySpec(
        name='q1',
        query_tokens=('bm25', 'vector', 'search'),
        query_vector=(1.0, 0.0, 0.0),
        title_weight=1.5,
        body_weight=1.0,
        bm25_weight=1.0,
        vector_weight=1.0,
        k=3,
    )
    context = readiness.build_context(
        dataset='synthetic',
        model='unit',
        docs=docs,
        queries=[query],
        doc_source_ids={doc.doc_id: str(doc.doc_id) for doc in docs},
        query_source_ids={query.name: query.name},
        qrels={query.name: {'1': 1.0}},
    )
    exact_ids, hits_by_doc_id, _elapsed_ms = readiness.deep.exact_rank_map(
        context,
        query,
        3,
    )
    directory = readiness.build_field_term_shard_directory(context, 4)
    ranked, runtime = readiness.rank_field_term_fused_frontier(
        directory,
        query,
        hits_by_doc_id,
        exact_ids,
        Namespace(top_k=3),
    )

    if ranked != exact_ids:
        raise AssertionError(f'frontier mismatch: {ranked} != {exact_ids}')
    if runtime['missing_exact_count'] != 0:
        raise AssertionError('frontier must cover exact top-k')
    if runtime['opened_shards'] <= 0 or runtime['scored_rows'] <= 0:
        raise AssertionError('frontier telemetry did not record work')
    if runtime['upper_bound_rows'] != len(docs):
        raise AssertionError('diagnostic exact upper pass should cover docs')

    stored_ranked, stored_runtime = (
        readiness.rank_field_term_stored_bound_frontier(
            directory,
            query,
            hits_by_doc_id,
            exact_ids,
            Namespace(top_k=3),
        )
    )
    if stored_ranked != exact_ids:
        raise AssertionError(
            f'stored-bound frontier mismatch: {stored_ranked} != {exact_ids}'
        )
    if stored_runtime['missing_exact_count'] != 0:
        raise AssertionError('stored-bound frontier must cover exact top-k')
    if stored_runtime['upper_bound_rows'] != 0:
        raise AssertionError('stored-bound query path must not scan rows for bounds')
    if stored_runtime['vector_bound_work'] <= 0:
        raise AssertionError('stored-bound telemetry did not record bound work')

    cell_directory = readiness.build_field_term_shard_directory(
        context,
        1,
        cell_target_size=2,
        cell_max_per_shard=4,
        cell_refinement_iterations=3,
        microballs_per_cell=2,
    )
    readiness.assert_stored_cell_bounds_cover_query(
        cell_directory,
        query,
        hits_by_doc_id,
    )
    stored_cell_ranked, stored_cell_runtime = (
        readiness.rank_field_term_stored_cell_frontier(
            cell_directory,
            query,
            hits_by_doc_id,
            exact_ids,
            Namespace(top_k=3),
        )
    )
    if stored_cell_ranked != exact_ids:
        raise AssertionError(
            'stored-cell frontier mismatch: '
            f'{stored_cell_ranked} != {exact_ids}'
        )
    if stored_cell_runtime['missing_exact_count'] != 0:
        raise AssertionError('stored-cell frontier must cover exact top-k')
    if stored_cell_runtime['upper_bound_rows'] != 0:
        raise AssertionError('stored-cell query path must not scan bounds')
    if stored_cell_runtime['opened_cells'] <= 0:
        raise AssertionError('stored-cell telemetry did not record work')

    query_active_ranked, query_active_runtime = (
        readiness.rank_field_term_query_active_frontier(
            cell_directory,
            query,
            hits_by_doc_id,
            exact_ids,
            Namespace(top_k=3),
        )
    )
    if query_active_ranked != exact_ids:
        raise AssertionError(
            'query-active frontier mismatch: '
            f'{query_active_ranked} != {exact_ids}'
        )
    if query_active_runtime['missing_exact_count'] != 0:
        raise AssertionError('query-active frontier must cover exact top-k')

    readiness.assert_microball_bounds_cover_query(
        cell_directory,
        query,
        hits_by_doc_id,
    )
    multiball_ranked, multiball_runtime = (
        readiness.rank_field_term_multiball_frontier(
            cell_directory,
            query,
            hits_by_doc_id,
            exact_ids,
            Namespace(top_k=3),
        )
    )
    if multiball_ranked != exact_ids:
        raise AssertionError(
            'multiball frontier mismatch: '
            f'{multiball_ranked} != {exact_ids}'
        )
    if multiball_runtime['missing_exact_count'] != 0:
        raise AssertionError('multiball frontier must cover exact top-k')
    if multiball_runtime['opened_microballs'] <= 0:
        raise AssertionError('multiball telemetry did not record work')

    readiness.assert_sparse_cell_bounds_cover_query(
        cell_directory,
        query,
        hits_by_doc_id,
        top_n=1,
    )
    sparse_ranked, sparse_runtime = (
        readiness.rank_field_term_sparse_lexical_frontier(
            cell_directory,
            query,
            hits_by_doc_id,
            exact_ids,
            Namespace(top_k=3, field_term_sparse_lexical_top_n=1),
        )
    )
    if sparse_ranked != exact_ids:
        raise AssertionError(
            'sparse lexical frontier mismatch: '
            f'{sparse_ranked} != {exact_ids}'
        )
    if sparse_runtime['missing_exact_count'] != 0:
        raise AssertionError('sparse lexical frontier must cover exact top-k')
    if sparse_runtime['lexical_bound_bytes'] <= 0:
        raise AssertionError('sparse lexical telemetry did not record bytes')

    density_docs = {exact_ids[0]}
    density_ranked, density_runtime = (
        readiness.rank_field_term_density_allocator_frontier(
            cell_directory,
            query,
            hits_by_doc_id,
            exact_ids,
            density_docs,
            Namespace(top_k=3),
        )
    )
    if density_ranked != exact_ids:
        raise AssertionError(
            'density allocator frontier mismatch: '
            f'{density_ranked} != {exact_ids}'
        )
    if density_runtime['missing_exact_count'] != 0:
        raise AssertionError('density allocator must cover exact top-k')

    bad_range = replace(
        directory,
        shards=(
            replace(directory.shards[0], doc_ids=(9999,)),
            *directory.shards[1:],
        ),
    )
    expect_validation_error(
        bad_range,
        context,
        'invalid shard range',
    )

    bad_upper = replace(
        directory,
        shards=(
            replace(directory.shards[0], vector_radius=-1.0),
            *directory.shards[1:],
        ),
    )
    expect_validation_error(
        bad_upper,
        context,
        'invalid upper section',
    )

    bad_allocator = replace(
        directory,
        metadata={
            **directory.metadata,
            'actual_shard_count': len(directory.shards) + 1,
        },
    )
    expect_validation_error(
        bad_allocator,
        context,
        'inconsistent allocator metadata',
    )

    duplicate_doc = cell_directory.cells[1].doc_ids[0]
    bad_duplicate_cell = replace(
        cell_directory,
        cells=(
            replace(
                cell_directory.cells[0],
                doc_ids=cell_directory.cells[0].doc_ids + (duplicate_doc,),
            ),
            *cell_directory.cells[1:],
        ),
    )
    expect_validation_error(
        bad_duplicate_cell,
        context,
        'inconsistent allocator metadata',
    )

    bad_missing_cell = replace(
        cell_directory,
        cells=(
            replace(
                cell_directory.cells[0],
                doc_ids=cell_directory.cells[0].doc_ids[1:],
            ),
            *cell_directory.cells[1:],
        ),
    )
    expect_validation_error(
        bad_missing_cell,
        context,
        'missing cell doc',
    )

    bad_cell_radius = replace(
        cell_directory,
        cells=(
            replace(cell_directory.cells[0], vector_radius=-1.0),
            *cell_directory.cells[1:],
        ),
    )
    expect_validation_error(
        bad_cell_radius,
        context,
        'invalid cell upper section',
    )

    bad_cell_dim = replace(
        cell_directory,
        cells=(
            replace(cell_directory.cells[0], vector_centroid=(1.0,)),
            *cell_directory.cells[1:],
        ),
    )
    expect_validation_error(
        bad_cell_dim,
        context,
        'invalid cell upper section',
    )

    bad_cell_bytes = replace(
        cell_directory,
        cells=(
            replace(
                cell_directory.cells[0],
                metadata_bytes=cell_directory.cells[0].metadata_bytes + 1,
            ),
            *cell_directory.cells[1:],
        ),
    )
    expect_validation_error(
        bad_cell_bytes,
        context,
        'invalid cell upper section',
    )

    print('BM25v PostgreSQL field/term frontier unit smoke passed')


def expect_validation_error(
    directory: readiness.FieldTermShardDirectory,
    context: readiness.deep.DatasetContext,
    message_part: str,
) -> None:
    try:
        readiness.validate_field_term_shard_directory(directory, context)
    except ValueError as exc:
        if message_part not in str(exc):
            raise AssertionError(
                f'wrong validation error: {exc!s}'
            ) from exc
        return
    raise AssertionError(f'expected validation error containing {message_part}')


if __name__ == '__main__':
    main()
