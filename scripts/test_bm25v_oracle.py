#!/usr/bin/env python3

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path

import benchmark_bm25v_oracle as oracle


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_candidate_window_miss() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    query = oracle.make_queries(10)[0]
    exact = oracle.exact_oracle(
        docs,
        query,
        stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    candidate = oracle.candidate_window(
        docs,
        query,
        stats,
        3,
        exact,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    metrics = oracle.quality_metrics(exact, candidate)

    assert_true(len(exact.hits) == 10, 'exact oracle should return top 10')
    assert_true(
        metrics['oracle_miss_count'] > 0,
        'candidate_k=3 should miss exact fused top-k rows',
    )
    assert_true(
        metrics['recall_at_k'] < 1.0,
        'candidate_k=3 should not be fully recalled',
    )


def test_adaptive_window_reaches_exact_oracle() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    query = oracle.make_queries(10)[0]
    exact = oracle.exact_oracle(
        docs,
        query,
        stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    adaptive = oracle.adaptive_candidate_window(
        docs,
        query,
        stats,
        initial_candidate_k=3,
        max_candidate_k=200,
        growth_factor=2.0,
        exact=exact,
        vector_metric=oracle.DEFAULT_VECTOR_METRIC,
    )
    metrics = oracle.quality_metrics(exact, adaptive.result)

    assert_true(
        metrics['oracle_miss_count'] == 0,
        'adaptive window should expand until exact top-k is recovered',
    )
    assert_true(
        adaptive.final_candidate_k >= adaptive.initial_candidate_k,
        'adaptive final candidate_k should not shrink',
    )
    assert_true(
        adaptive.expansions > 0,
        'adaptive window should record at least one expansion',
    )


def test_stable_adaptive_window_reports_stop_reason() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    query = oracle.make_queries(10)[0]
    exact = oracle.exact_oracle(
        docs,
        query,
        stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    adaptive = oracle.stable_adaptive_candidate_window(
        docs,
        query,
        stats,
        initial_candidate_k=3,
        max_candidate_k=200,
        growth_factor=2.0,
        stable_rounds_required=1,
        exact=exact,
        vector_metric=oracle.DEFAULT_VECTOR_METRIC,
    )

    assert_true(
        adaptive.stop_reason in {'stable_topk', 'max_candidate_k'},
        'stable adaptive window should report a production-like stop reason',
    )
    assert_true(
        adaptive.final_candidate_k >= adaptive.initial_candidate_k,
        'stable adaptive final candidate_k should not shrink',
    )


def test_bound_adaptive_window_certifies_exact_oracle() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    query = oracle.make_queries(10)[0]
    exact = oracle.exact_oracle(
        docs,
        query,
        stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    adaptive = oracle.bound_adaptive_candidate_window(
        docs,
        query,
        stats,
        initial_candidate_k=3,
        max_candidate_k=200,
        growth_factor=2.0,
        exact=exact,
        vector_metric=oracle.DEFAULT_VECTOR_METRIC,
    )
    metrics = oracle.quality_metrics(exact, adaptive.result)

    assert_true(
        adaptive.certified,
        'bound adaptive window should report certified stop',
    )
    assert_true(
        adaptive.stop_reason == 'frontier_bound_certified',
        'bound adaptive window should stop on frontier certification',
    )
    assert_true(
        metrics['oracle_miss_count'] == 0,
        'certified bound adaptive window should recover exact top-k',
    )


def test_bound_adaptive_certification_across_seeds() -> None:
    for seed in range(oracle.DEFAULT_SEED, oracle.DEFAULT_SEED + 5):
        docs = oracle.make_fixture(160, seed)
        stats = oracle.build_bm25_stats(docs)
        for query in oracle.make_queries(10):
            exact = oracle.exact_oracle(
                docs,
                query,
                stats,
                oracle.DEFAULT_VECTOR_METRIC,
            )
            adaptive = oracle.bound_adaptive_candidate_window(
                docs,
                query,
                stats,
                initial_candidate_k=3,
                max_candidate_k=160,
                growth_factor=2.0,
                exact=exact,
                vector_metric=oracle.DEFAULT_VECTOR_METRIC,
            )
            metrics = oracle.quality_metrics(exact, adaptive.result)

            if adaptive.certified:
                assert_true(
                    metrics['oracle_miss_count'] == 0,
                    'certified bound adaptive result should not miss oracle',
                )


def test_frontier_state_matches_candidate_window() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    query = oracle.make_queries(10)[0]
    exact = oracle.exact_oracle(
        docs,
        query,
        stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    frontier = oracle.build_frontier_state(
        docs,
        query,
        stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    baseline = oracle.candidate_window(
        docs,
        query,
        stats,
        20,
        exact,
        oracle.DEFAULT_VECTOR_METRIC,
    )
    from_frontier = oracle.candidate_window_from_frontier(
        frontier,
        query,
        20,
        exact,
    )

    assert_true(
        baseline.bm25_candidate_ids == from_frontier.bm25_candidate_ids,
        'frontier BM25 candidates should match baseline window',
    )
    assert_true(
        baseline.vector_candidate_ids == from_frontier.vector_candidate_ids,
        'frontier vector candidates should match baseline window',
    )
    assert_true(
        [hit.doc_id for hit in baseline.hits] ==
        [hit.doc_id for hit in from_frontier.hits],
        'frontier candidate window should preserve top-k ordering',
    )


def test_block_bound_executor_matches_exact_oracle() -> None:
    docs = oracle.make_fixture(320, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    for query in oracle.make_queries(10):
        exact = oracle.exact_oracle(
            docs,
            query,
            stats,
            oracle.DEFAULT_VECTOR_METRIC,
        )
        block_result = oracle.block_bound_executor(
            docs,
            query,
            stats,
            oracle.DEFAULT_VECTOR_METRIC,
            block_size=32,
        )
        candidate = oracle.block_bound_candidate(block_result)
        metrics = oracle.quality_metrics(exact, candidate)

        assert_true(
            metrics['oracle_miss_count'] == 0,
            f'block-bound executor should match exact oracle for {query.name}',
        )
        assert_true(
            block_result.certified,
            'block-bound executor should report a certified result',
        )
        assert_true(
            block_result.stop_reason in {
                'block_bound_certified',
                'all_blocks_scored',
            },
            'block-bound executor should report a certified stop reason',
        )
        assert_true(
            block_result.scored_documents <= len(exact.all_hits),
            'block-bound executor must not score more rows than exact oracle',
        )
        assert_true(
            len(block_result.scored_block_ids) ==
            block_result.blocks_scored,
            'block-bound explain data should track scored blocks',
        )
        assert_true(
            len(block_result.skipped_block_ids) ==
            block_result.blocks_skipped,
            'block-bound explain data should track skipped blocks',
        )


def test_block_bound_certification_across_seeds() -> None:
    for seed in range(oracle.DEFAULT_SEED, oracle.DEFAULT_SEED + 5):
        docs = oracle.make_fixture(256, seed)
        stats = oracle.build_bm25_stats(docs)
        for query in oracle.make_queries(10):
            exact = oracle.exact_oracle(
                docs,
                query,
                stats,
                oracle.DEFAULT_VECTOR_METRIC,
            )
            block_result = oracle.block_bound_executor(
                docs,
                query,
                stats,
                oracle.DEFAULT_VECTOR_METRIC,
                block_size=32,
            )
            candidate = oracle.block_bound_candidate(block_result)
            metrics = oracle.quality_metrics(exact, candidate)

            assert_true(
                block_result.certified,
                'block-bound executor should always produce a certificate',
            )
            assert_true(
                metrics['oracle_miss_count'] == 0,
                'certified block-bound result should not miss oracle rows',
            )


def test_fixed_block_bound_executor_matches_fixed_oracle() -> None:
    docs = oracle.make_fixture(320, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    metadata = oracle.build_block_metadata_index(docs, stats, block_size=32)
    for query in oracle.make_queries(10):
        fixed_exact = oracle.fixed_oracle(
            docs,
            query,
            stats,
            oracle.DEFAULT_VECTOR_METRIC,
        )
        block_result = oracle.fixed_block_bound_executor(
            metadata,
            query,
            stats,
            oracle.DEFAULT_VECTOR_METRIC,
        )
        candidate = oracle.block_bound_candidate(block_result)
        metrics = oracle.quality_metrics(fixed_exact, candidate)

        assert_true(
            metrics['oracle_miss_count'] == 0,
            'fixed block-bound executor should match fixed oracle',
        )
        assert_true(
            block_result.certified,
            'fixed block-bound executor should report a certificate',
        )
        assert_true(
            metadata.build_ms >= 0.0,
            'block metadata build time should be recorded',
        )


def test_fixed_block_bound_vector_only_l2_order() -> None:
    docs = [
        oracle.Document(1, (), (), (0.0, 0.0), 2024, 'vector'),
        oracle.Document(2, (), (), (1.0, 1.0), 2024, 'vector'),
        oracle.Document(3, (), (), (3.0, 3.0), 2024, 'vector'),
    ]
    query = oracle.QuerySpec(
        name='fixed_block_l2',
        query_tokens=(),
        query_vector=(1.2, 1.2),
        bm25_weight=0.0,
        vector_weight=1.0,
        k=2,
    )
    stats = oracle.build_bm25_stats(docs)
    metadata = oracle.build_block_metadata_index(docs, stats, block_size=2)
    block_result = oracle.fixed_block_bound_executor(
        metadata,
        query,
        stats,
        'l2',
    )

    assert_true(
        [hit.doc_id for hit in block_result.hits] == [2, 1],
        'fixed block-bound l2 path should preserve nearest-neighbor order',
    )
    centroid_metadata = oracle.build_block_metadata_index(
        docs,
        stats,
        block_size=2,
        include_vector_centroid=True,
    )
    centroid_result = oracle.fixed_block_bound_executor(
        centroid_metadata,
        query,
        stats,
        'l2',
        vector_bound_mode='l2-centroid-radius',
    )
    assert_true(
        [hit.doc_id for hit in centroid_result.hits] == [2, 1],
        'centroid/radius l2 bound should preserve nearest-neighbor order',
    )
    cell_metadata = oracle.build_block_metadata_index(
        docs,
        stats,
        block_size=2,
        vector_cell_count=2,
    )
    cell_result = oracle.fixed_block_bound_executor(
        cell_metadata,
        query,
        stats,
        'l2',
        vector_bound_mode='l2-cells',
    )
    assert_true(
        [hit.doc_id for hit in cell_result.hits] == [2, 1],
        'cell l2 bound should preserve nearest-neighbor order',
    )
    clustered_metadata = oracle.build_block_metadata_index(
        docs,
        stats,
        block_size=2,
        include_vector_centroid=True,
        partition_mode='l2-clustered',
    )
    clustered_result = oracle.fixed_block_bound_executor(
        clustered_metadata,
        query,
        stats,
        'l2',
        vector_bound_mode='l2-centroid-radius',
    )
    assert_true(
        [hit.doc_id for hit in clustered_result.hits] == [2, 1],
        'clustered l2 block bound should preserve nearest-neighbor order',
    )
    assert_true(
        clustered_metadata.partition_mode == 'l2-clustered',
        'clustered metadata should record its partition mode',
    )
    aabb_metadata = oracle.build_block_metadata_index(
        docs,
        stats,
        block_size=2,
        include_vector_aabb=True,
        partition_mode='l2-clustered',
    )
    aabb_result = oracle.fixed_block_bound_executor(
        aabb_metadata,
        query,
        stats,
        'l2',
        vector_bound_mode='l2-aabb',
    )
    assert_true(
        [hit.doc_id for hit in aabb_result.hits] == [2, 1],
        'aabb l2 block bound should preserve nearest-neighbor order',
    )
    pivot_metadata = oracle.build_block_metadata_index(
        docs,
        stats,
        block_size=2,
        partition_mode='l2-clustered',
        vector_pivot_count=2,
    )
    pivot_result = oracle.fixed_block_bound_executor(
        pivot_metadata,
        query,
        stats,
        'l2',
        vector_bound_mode='l2-pivot-ranges',
    )
    assert_true(
        [hit.doc_id for hit in pivot_result.hits] == [2, 1],
        'pivot-range l2 bound should preserve nearest-neighbor order',
    )
    subvector_metadata = oracle.build_block_metadata_index(
        docs,
        stats,
        block_size=2,
        partition_mode='l2-clustered',
        vector_subvector_count=2,
    )
    subvector_result = oracle.fixed_block_bound_executor(
        subvector_metadata,
        query,
        stats,
        'l2',
        vector_bound_mode='l2-subvector-balls',
    )
    assert_true(
        [hit.doc_id for hit in subvector_result.hits] == [2, 1],
        'subvector-ball l2 bound should preserve nearest-neighbor order',
    )


def test_filtered_query_contract() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    query = oracle.make_queries(10)[1]
    exact = oracle.exact_oracle(
        docs,
        query,
        stats,
        oracle.DEFAULT_VECTOR_METRIC,
    )

    for hit in exact.hits:
        assert_true(hit.year >= 2022, 'year_start filter was not applied')
        assert_true(hit.year < 2025, 'year_end filter was not applied')
        assert_true(hit.category == 'science', 'category filter was not applied')


def test_quantized_vector_bound_matches_fixed_oracle() -> None:
    docs = [
        oracle.Document(1, (), (), (0.0, 0.0), 2024, 'vector'),
        oracle.Document(2, (), (), (1.0, 1.0), 2024, 'vector'),
        oracle.Document(3, (), (), (3.0, 3.0), 2024, 'vector'),
        oracle.Document(4, (), (), (8.0, 8.0), 2024, 'vector'),
    ]
    query = oracle.QuerySpec(
        name='quantized_l2',
        query_tokens=(),
        query_vector=(1.2, 1.2),
        bm25_weight=0.0,
        vector_weight=1.0,
        k=2,
    )
    stats = oracle.build_bm25_stats(docs)
    fixed_exact = oracle.fixed_oracle(docs, query, stats, 'l2')
    index = oracle.build_scalar_quantized_vector_index(docs, levels=16)
    result = oracle.quantized_vector_bound_executor(
        index,
        query,
        stats,
        'l2',
    )
    candidate = oracle.quantized_vector_bound_candidate(result)
    metrics = oracle.quality_metrics(fixed_exact, candidate)

    assert_true(
        metrics['oracle_miss_count'] == 0,
        'quantized vector bound should match fixed vector oracle',
    )
    assert_true(result.certified, 'quantized vector result should certify')

    gate_result = oracle.quantized_vector_upper_gate_executor(
        index,
        query,
        stats,
        'l2',
    )
    gate_candidate = oracle.quantized_vector_bound_candidate(gate_result)
    gate_metrics = oracle.quality_metrics(fixed_exact, gate_candidate)

    assert_true(
        gate_metrics['oracle_miss_count'] == 0,
        'upper-gate quantized vector bound should match fixed vector oracle',
    )
    assert_true(
        gate_result.stop_reason == 'quantized_upper_gate_certified',
        'upper-gate quantized vector result should certify',
    )
    packed_gate_result = oracle.packed_quantized_vector_upper_gate_executor(
        index,
        query,
        stats,
        'l2',
    )
    packed_gate_candidate = oracle.quantized_vector_bound_candidate(
        packed_gate_result,
    )
    packed_gate_metrics = oracle.quality_metrics(
        fixed_exact,
        packed_gate_candidate,
    )

    assert_true(
        packed_gate_metrics['oracle_miss_count'] == 0,
        'packed upper-gate quantized vector bound should match fixed oracle',
    )
    assert_true(
        packed_gate_result.stop_reason ==
        'packed_quantized_upper_gate_certified',
        'packed upper-gate quantized vector result should certify',
    )

    generation = oracle.build_quantized_vector_generation(
        docs[:3],
        [docs[3], oracle.Document(5, (), (), (1.1, 1.1), 2024, 'vector')],
        deleted_doc_ids={2},
        levels=16,
        generation_id=7,
    )
    generation_exact = oracle.fixed_oracle(
        oracle.generation_searchable_docs(generation),
        query,
        stats,
        'l2',
    )
    generation_result = (
        oracle.generation_packed_quantized_vector_upper_gate_executor(
            generation,
            query,
            stats,
            'l2',
        )
    )
    generation_candidate = oracle.quantized_vector_bound_candidate(
        generation_result,
    )
    generation_metrics = oracle.quality_metrics(
        generation_exact,
        generation_candidate,
    )

    assert_true(
        generation_metrics['oracle_miss_count'] == 0,
        'generation packed upper-gate should match selected generation',
    )
    assert_true(
        generation_result.stop_reason ==
        'generation_packed_quantized_upper_gate_certified',
        'generation packed upper-gate should certify',
    )
    assert_true(
        generation_result.generation_id == 7,
        'generation result should report the selected generation id',
    )
    assert_true(
        generation_result.delta_records > 0,
        'generation result should exact-rerank the delta tail',
    )
    assert_true(
        2 not in {hit.doc_id for hit in generation_result.hits},
        'generation result should honor base tombstones',
    )

    compacted = oracle.compact_quantized_vector_generation(generation)
    compacted_result = (
        oracle.generation_packed_quantized_vector_upper_gate_executor(
            compacted,
            query,
            stats,
            'l2',
        )
    )
    compacted_candidate = oracle.quantized_vector_bound_candidate(
        compacted_result,
    )
    compacted_metrics = oracle.quality_metrics(
        generation_exact,
        compacted_candidate,
    )

    assert_true(
        compacted.generation_id == 8,
        'compaction should publish the next generation id',
    )
    assert_true(
        len(compacted.delta_docs) == 0,
        'compaction should fold delta records into the base generation',
    )
    assert_true(
        len(compacted.deleted_doc_ids) == 0,
        'compaction should clear base tombstones in the new generation',
    )
    assert_true(
        len(generation.delta_docs) > 0,
        'compaction should not mutate the old generation',
    )
    assert_true(
        compacted_metrics['oracle_miss_count'] == 0,
        'compacted generation should preserve selected-generation top-k',
    )


def test_benchmark_payload_is_json_safe() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    queries = oracle.make_queries(10)
    result = oracle.run_benchmark(
        docs,
        queries,
        [3, 10],
        repeats=2,
        vector_metric=oracle.DEFAULT_VECTOR_METRIC,
        include_block_bound_executor=True,
        include_fixed_block_bound_executor=True,
        include_quantized_vector_bound_executor=True,
        include_quantized_vector_gate_executor=True,
        include_packed_quantized_vector_gate_executor=True,
        include_generation_packed_quantized_vector_gate_executor=True,
        block_size=32,
    )

    assert_true('oracle' in result, 'missing oracle result section')
    assert_true('candidate_windows' in result, 'missing candidate windows')
    assert_true('3' in result['candidate_windows'], 'missing candidate_k=3')
    assert_true(
        'block_bound_executor' in result,
        'missing block-bound executor section',
    )
    assert_true(
        'fixed_block_bound_executor' in result,
        'missing fixed block-bound executor section',
    )
    assert_true(
        'quantized_vector_bound_executor' in result,
        'missing quantized vector-bound executor section',
    )
    assert_true(
        'quantized_vector_gate_executor' in result,
        'missing quantized vector gate executor section',
    )
    assert_true(
        'packed_quantized_vector_gate_executor' in result,
        'missing packed quantized vector gate executor section',
    )
    assert_true(
        'generation_packed_quantized_vector_gate_executor' in result,
        'missing generation packed quantized vector gate executor section',
    )

    payload = {
        'dataset': oracle.dataset_payload(
            docs,
            queries,
            'bm25v_deterministic_fixture',
            oracle.DEFAULT_VECTOR_METRIC,
        ),
        **result,
    }
    json.dumps(payload, allow_nan=False)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )


def write_fbin(path: Path, rows: list[list[float]]) -> None:
    if not rows:
        raise ValueError('rows must not be empty')
    dim = len(rows[0])
    with path.open('wb') as handle:
        handle.write(struct.pack('<ii', len(rows), dim))
        for row in rows:
            if len(row) != dim:
                raise ValueError('all rows must have the same dimension')
            handle.write(struct.pack(f'<{dim}f', *row))


def test_fixture_jsonl_vector_only_path() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        docs_path = Path(temp_dir) / 'docs.jsonl'
        queries_path = Path(temp_dir) / 'queries.jsonl'
        write_jsonl(
            docs_path,
            [
                {
                    'doc_id': 1,
                    'title': '',
                    'body': '',
                    'vector': [1.0, 0.0, 0.0],
                    'year': 2023,
                    'category': 'gist',
                },
                {
                    'doc_id': 2,
                    'title': '',
                    'body': '',
                    'vector': [0.9, 0.1, 0.0],
                    'year': 2023,
                    'category': 'gist',
                },
                {
                    'doc_id': 3,
                    'title': '',
                    'body': '',
                    'vector': [-1.0, 0.0, 0.0],
                    'year': 2023,
                    'category': 'gist',
                },
            ],
        )
        write_jsonl(
            queries_path,
            [
                {
                    'name': 'vector_only',
                    'query_tokens': [],
                    'query_vector': [1.0, 0.0, 0.0],
                    'bm25_weight': 0.0,
                    'vector_weight': 1.0,
                    'k': 2,
                }
            ],
        )
        docs, queries, dataset_name = oracle.load_fixture_jsonl(
            docs_path,
            queries_path,
            docs_limit=10,
            query_limit=10,
            default_k=2,
        )
        docs, queries, dataset_name, vector_metric = oracle.validate_dataset(
            docs,
            queries,
            dataset_name,
            oracle.DEFAULT_VECTOR_METRIC,
        )
        stats = oracle.build_bm25_stats(docs)
        exact = oracle.exact_oracle(docs, queries[0], stats, vector_metric)
        candidate = oracle.candidate_window(
            docs,
            queries[0],
            stats,
            2,
            exact,
            vector_metric,
        )

        assert_true(
            not oracle.has_lexical_component(queries[0]),
            'vector-only query should disable the lexical path',
        )
        assert_true(
            oracle.has_vector_component(queries[0]),
            'vector-only query should keep the vector path enabled',
        )
        assert_true(
            candidate.bm25_candidate_ids == [],
            'vector-only query should not produce BM25 candidates',
        )
        assert_true(
            [hit.doc_id for hit in exact.hits] == [1, 2],
            'vector-only exact ranking should follow cosine similarity',
        )


def test_fixture_jsonl_lexical_only_path() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        docs_path = Path(temp_dir) / 'docs.jsonl'
        queries_path = Path(temp_dir) / 'queries.jsonl'
        write_jsonl(
            docs_path,
            [
                {
                    'doc_id': 1,
                    'title_tokens': ['policy', 'climate'],
                    'body_tokens': ['policy', 'policy', 'energy'],
                    'vector': [1.0, 0.0, 0.0],
                    'year': 2022,
                    'category': 'policy',
                },
                {
                    'doc_id': 2,
                    'title_tokens': ['policy'],
                    'body_tokens': ['energy'],
                    'vector': [0.0, 1.0, 0.0],
                    'year': 2022,
                    'category': 'policy',
                },
            ],
        )
        write_jsonl(
            queries_path,
            [
                {
                    'name': 'lexical_only',
                    'query_text': 'policy climate',
                    'query_vector': [0.0, 0.0, 0.0],
                    'bm25_weight': 1.0,
                    'vector_weight': 0.0,
                    'k': 1,
                }
            ],
        )
        docs, queries, dataset_name = oracle.load_fixture_jsonl(
            docs_path,
            queries_path,
            docs_limit=10,
            query_limit=10,
            default_k=1,
        )
        docs, queries, dataset_name, vector_metric = oracle.validate_dataset(
            docs,
            queries,
            dataset_name,
            oracle.DEFAULT_VECTOR_METRIC,
        )
        stats = oracle.build_bm25_stats(docs)
        exact = oracle.exact_oracle(docs, queries[0], stats, vector_metric)
        candidate = oracle.candidate_window(
            docs,
            queries[0],
            stats,
            1,
            exact,
            vector_metric,
        )

        assert_true(
            oracle.has_lexical_component(queries[0]),
            'lexical-only query should keep the BM25 path enabled',
        )
        assert_true(
            not oracle.has_vector_component(queries[0]),
            'lexical-only query should disable the vector path',
        )
        assert_true(
            candidate.vector_candidate_ids == [],
            'lexical-only query should not produce vector candidates',
        )
        assert_true(
            [hit.doc_id for hit in exact.hits] == [1],
            'lexical-only exact ranking should prefer the stronger BM25 match',
        )


def test_fixture_jsonl_l2_vector_metric_path() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        docs_path = temp_root / 'docs.jsonl'
        queries_path = temp_root / 'queries.jsonl'
        metadata_path = temp_root / 'metadata.json'
        write_jsonl(
            docs_path,
            [
                {
                    'doc_id': 1,
                    'title': '',
                    'body': '',
                    'vector': [0.0, 0.0],
                    'year': 2024,
                    'category': 'gist',
                },
                {
                    'doc_id': 2,
                    'title': '',
                    'body': '',
                    'vector': [1.0, 1.0],
                    'year': 2024,
                    'category': 'gist',
                },
                {
                    'doc_id': 3,
                    'title': '',
                    'body': '',
                    'vector': [3.0, 3.0],
                    'year': 2024,
                    'category': 'gist',
                },
            ],
        )
        write_jsonl(
            queries_path,
            [
                {
                    'name': 'vector_l2',
                    'query_tokens': [],
                    'query_vector': [1.2, 1.2],
                    'bm25_weight': 0.0,
                    'vector_weight': 1.0,
                    'k': 2,
                }
            ],
        )
        metadata_path.write_text(
            json.dumps(
                {
                    'vector_metric': 'l2',
                }
            ) + '\n',
            encoding='utf-8',
        )

        class Args:
            dataset_mode = 'fixture-jsonl'
            fixture_docs = docs_path
            vector_metric = oracle.AUTO_VECTOR_METRIC

        docs, queries, dataset_name = oracle.load_fixture_jsonl(
            docs_path,
            queries_path,
            docs_limit=10,
            query_limit=10,
            default_k=2,
        )
        resolved_metric = oracle.resolve_vector_metric(Args())
        docs, queries, dataset_name, vector_metric = oracle.validate_dataset(
            docs,
            queries,
            dataset_name,
            resolved_metric,
        )
        stats = oracle.build_bm25_stats(docs)
        exact = oracle.exact_oracle(docs, queries[0], stats, vector_metric)
        candidate = oracle.candidate_window(
            docs,
            queries[0],
            stats,
            2,
            exact,
            vector_metric,
        )

        assert_true(
            vector_metric == 'l2',
            'fixture metadata should auto-resolve the vector metric',
        )
        assert_true(
            [hit.doc_id for hit in exact.hits] == [2, 1],
            'l2 ranking should prefer the nearest vectors',
        )
        assert_true(
            candidate.vector_candidate_ids == [2, 1],
            'l2 candidate ordering should be ascending distance',
        )


def test_vector_source_fbin_path() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        base_path = temp_root / 'base.fbin'
        query_path = temp_root / 'query.fbin'
        write_fbin(
            base_path,
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [3.0, 3.0],
            ],
        )
        write_fbin(query_path, [[1.2, 1.2]])

        docs, queries, dataset_name = oracle.load_vector_source_fixture(
            'tiny_fbin',
            base_path,
            query_path,
            'auto',
            'auto',
            'train',
            'test',
            docs_limit=10,
            query_limit=10,
            default_k=2,
        )
        docs, queries, dataset_name, vector_metric = oracle.validate_dataset(
            docs,
            queries,
            dataset_name,
            'l2',
        )
        stats = oracle.build_bm25_stats(docs)
        exact = oracle.exact_oracle(docs, queries[0], stats, vector_metric)

        assert_true(dataset_name == 'tiny_fbin', 'source name should carry')
        assert_true(
            not oracle.has_lexical_component(queries[0]),
            'direct vector-source queries should disable lexical scoring',
        )
        assert_true(
            [hit.doc_id for hit in exact.hits] == [2, 1],
            'direct fbin source should preserve l2 ranking',
        )


def test_internal_fusion_matches_exact_oracle() -> None:
    docs = oracle.make_fixture(300, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    for query in oracle.make_queries(10):
        exact = oracle.exact_oracle(
            docs,
            query,
            stats,
            oracle.DEFAULT_VECTOR_METRIC,
        )
        internal = oracle.internal_fusion_exact(
            docs,
            query,
            stats,
            oracle.DEFAULT_VECTOR_METRIC,
        )
        exact_ids = [hit.doc_id for hit in exact.hits]
        internal_ids = [hit.doc_id for hit in internal.hits]

        assert_true(
            internal_ids == exact_ids,
            f'internal fusion ids differ for {query.name}',
        )
        assert_true(
            internal.scored_documents == len(exact.all_hits),
            'internal fusion should score every filtered exact row',
        )
        assert_true(
            internal.passes == 2,
            'internal fusion prototype should use two exact passes',
        )
        buffered = oracle.internal_fusion_buffered(
            docs,
            query,
            stats,
            oracle.DEFAULT_VECTOR_METRIC,
        )
        assert_true(
            [hit.doc_id for hit in buffered.hits] == exact_ids,
            f'buffered internal fusion ids differ for {query.name}',
        )
        assert_true(
            buffered.buffered_records == len(exact.all_hits),
            'buffered internal fusion should buffer every filtered row',
        )
        expected_memory = oracle.estimate_buffered_executor_memory(
            len(exact.all_hits),
            query.k,
        )
        assert_true(
            buffered.raw_buffer_bytes == expected_memory['raw_buffer_bytes'],
            'buffered raw buffer estimate should match filtered rows',
        )
        assert_true(
            buffered.topk_heap_bytes == expected_memory['topk_heap_bytes'],
            'buffered top-k heap estimate should match query k',
        )
        assert_true(
            buffered.estimated_workspace_bytes ==
            expected_memory['estimated_workspace_bytes'],
            'buffered workspace estimate should include buffer and heap',
        )
        bounded = oracle.internal_fusion_buffered(
            docs,
            query,
            stats,
            oracle.DEFAULT_VECTOR_METRIC,
            expected_memory['estimated_workspace_bytes'] - 1,
        )
        assert_true(
            bounded.workspace_budget_exceeded,
            'buffered fusion should report workspace budget overflow',
        )
        assert_true(
            buffered.passes == 1,
            'buffered internal fusion should score documents once',
        )


def test_fixed_internal_fusion_vector_only_l2_order() -> None:
    docs = [
        oracle.Document(1, (), (), (0.0, 0.0), 2024, 'vector'),
        oracle.Document(2, (), (), (1.0, 1.0), 2024, 'vector'),
        oracle.Document(3, (), (), (3.0, 3.0), 2024, 'vector'),
    ]
    query = oracle.QuerySpec(
        name='fixed_l2',
        query_tokens=(),
        query_vector=(1.2, 1.2),
        bm25_weight=0.0,
        vector_weight=1.0,
        k=2,
    )
    stats = oracle.build_bm25_stats(docs)
    fixed = oracle.internal_fusion_fixed(docs, query, stats, 'l2')

    assert_true(
        [hit.doc_id for hit in fixed.hits] == [2, 1],
        'fixed l2 normalization should preserve nearest-neighbor order',
    )
    assert_true(
        fixed.passes == 1,
        'fixed normalization should support one-pass streaming',
    )


def main() -> None:
    test_candidate_window_miss()
    test_adaptive_window_reaches_exact_oracle()
    test_stable_adaptive_window_reports_stop_reason()
    test_bound_adaptive_window_certifies_exact_oracle()
    test_bound_adaptive_certification_across_seeds()
    test_frontier_state_matches_candidate_window()
    test_block_bound_executor_matches_exact_oracle()
    test_block_bound_certification_across_seeds()
    test_fixed_block_bound_executor_matches_fixed_oracle()
    test_fixed_block_bound_vector_only_l2_order()
    test_filtered_query_contract()
    test_benchmark_payload_is_json_safe()
    test_fixture_jsonl_vector_only_path()
    test_fixture_jsonl_lexical_only_path()
    test_fixture_jsonl_l2_vector_metric_path()
    test_vector_source_fbin_path()
    test_internal_fusion_matches_exact_oracle()
    test_fixed_internal_fusion_vector_only_l2_order()
    print('bm25v oracle smoke tests passed')


if __name__ == '__main__':
    main()
