# BM25v Source-Union V0 Engineering Report

Generated at: `2026-05-17T18:31:37.205546+00:00`

## Scope

This report is the engineering gate for BM25v Source-Union V0. It checks C/SQL diagnostic implementation parity against the Python fixed-L2 source-union oracle. It is not a public recall matrix and does not define the final BM25v SQL API.

The default diagnostic path must read generation-owned `BM25VP1` vector metadata and `BM25VR2` lexical row metadata. Missing required sections are hard failures in the C path; `BM25VS1` is diagnostic only and must not hide production metadata gaps.

## Input

- JSON artifact: `docs/performance/data/diagnostics/bm25v-source-union-v0-parity-smoke.json`
- Query artifacts: `/private/tmp/bm25v-su-v0-repo-smoke-artifacts`

## Gate Summary

| Metric | Value |
| --- | --- |
| Gate passed | true |
| Expected queries | 3 |
| Completed queries | 3 |
| Failures | 0 |
| C/Python exact matches | 3 |
| C/exact fused matches | 3 |
| Mean C/Python overlap | 1.000000 |
| Mean C/exact overlap | 1.000000 |
| Mean Python candidates | 23.666667 |
| Mean C union candidates | 20.000000 |
| Mean C exact rerank rows | 20.000000 |
| Mean elapsed ms/query | 6003.843181 |

## Parameters

| Parameter | Value |
| --- | --- |
| dsn | dbname=bm25v_snowflake_full |
| schema | bm25v |
| datasets | scifact |
| docs_limit | 500 |
| query_limit | 3 |
| query_indices | 0, 1, 2 |
| top_k | 10 |
| scheduler | source_aware_verify |
| initial_multiplier | 1.0 |
| max_multiplier | 64.0 |
| growth | 2.0 |
| pq_subvectors | 16 |
| pq_centroids | 64 |
| pq_iterations | 2 |
| shard_forest_source | vector-hivf |
| shard_selector_config | 8x1x1 |
| shard_hivf_config | 4x2x16 |
| full_vector_rerank | True |
| artifact_dir | /private/tmp/bm25v-su-v0-repo-smoke-artifacts |

## Dataset Breakdown

| Dataset | Rows | Failures | C/Python overlap | C/exact overlap | Python candidates | C candidates | C rerank rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | 3 | 0 | 1.000000 | 1.000000 | 23.666667 | 20.000000 | 20.000000 |

## Stop Reasons

| Stop reason | Count |
| --- | --- |
| source_aware_vector_bm25_bound_verified | 3 |

## Next Gate

- Run q100 with the default 15-dataset, 5k-doc, top-100 profile.
- Run q300 only after q100 has `C/Python overlap = 1.0` and `C/exact overlap = 1.0` for every completed query.
- If q100 mismatches, stop q300 and fix the C source scheduler, score setup, or generation metadata reader before widening.
- Keep field/term frontier frozen as research-only until a certified bound model beats source-union materialization.

