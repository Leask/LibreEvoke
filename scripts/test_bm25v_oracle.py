#!/usr/bin/env python3

from __future__ import annotations

import json

import benchmark_bm25v_oracle as oracle


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_candidate_window_miss() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    query = oracle.make_queries(10)[0]
    exact = oracle.exact_oracle(docs, query, stats)
    candidate = oracle.candidate_window(docs, query, stats, 3, exact)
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


def test_filtered_query_contract() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    stats = oracle.build_bm25_stats(docs)
    query = oracle.make_queries(10)[1]
    exact = oracle.exact_oracle(docs, query, stats)

    for hit in exact.hits:
        assert_true(hit.year >= 2022, 'year_start filter was not applied')
        assert_true(hit.year < 2025, 'year_end filter was not applied')
        assert_true(hit.category == 'science', 'category filter was not applied')


def test_benchmark_payload_is_json_safe() -> None:
    docs = oracle.make_fixture(200, oracle.DEFAULT_SEED)
    queries = oracle.make_queries(10)
    result = oracle.run_benchmark(docs, queries, [3, 10], repeats=2)

    assert_true('oracle' in result, 'missing oracle result section')
    assert_true('candidate_windows' in result, 'missing candidate windows')
    assert_true('3' in result['candidate_windows'], 'missing candidate_k=3')

    payload = {
        'dataset': oracle.dataset_payload(
            docs,
            queries,
            'bm25v_deterministic_fixture',
        ),
        **result,
    }
    json.dumps(payload, allow_nan=False)


def main() -> None:
    test_candidate_window_miss()
    test_filtered_query_contract()
    test_benchmark_payload_is_json_safe()
    print('bm25v oracle smoke tests passed')


if __name__ == '__main__':
    main()
