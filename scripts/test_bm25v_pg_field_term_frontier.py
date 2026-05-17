#!/usr/bin/env python3

from __future__ import annotations

from argparse import Namespace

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

    print('BM25v PostgreSQL field/term frontier unit smoke passed')


if __name__ == '__main__':
    main()
