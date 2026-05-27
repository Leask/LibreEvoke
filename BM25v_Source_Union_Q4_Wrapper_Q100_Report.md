# BM25v Source-Union V0 Engineering Report

Generated at: `2026-05-26T22:25:26.287748+00:00`

## Scope

This report is the engineering gate for BM25v Source-Union V0. It checks C/SQL diagnostic implementation parity against the Python fixed-L2 exact fused reference. The C path is accepted when the generation-owned source-union executor covers the exact top-k set. Strict list order is retained as tie-diagnostic telemetry because float32 score ties may order equal-score rows differently. It is not a public recall matrix and does not define the final BM25v SQL API.

The default diagnostic path must read generation-owned `BM25VP1` vector metadata and `BM25VR2` lexical row metadata. Missing required sections are hard failures in the C path; `BM25VS1` is diagnostic only and must not hide production metadata gaps.

## Input

- JSON artifact: `docs/performance/data/diagnostics/bm25v-source-union-v0-affine-q4-wrapper-q100-current.json`
- Query artifacts: `/private/tmp/bm25v-source-union-v0-affine-q4-wrapper-q100-artifacts`

## Gate Summary

| Metric | Value |
| --- | --- |
| Gate passed | true |
| Expected queries | 1342 |
| Completed queries | 1342 |
| Failures | 0 |
| Command failures with diagnostic payload | 11 |
| Gate-passed rows | 1342 |
| C/Python exact matches | 1341 |
| C/exact fused matches | 1341 |
| C/Python set matches | 1342 |
| C/exact set matches | 1342 |
| Short C results | 0 |
| Mean C/Python overlap | 1.000000 |
| Mean C/exact overlap | 1.000000 |
| Mean C/Python recall | 1.000000 |
| Mean C/exact recall | 1.000000 |
| Mean Python candidates | 312.418778 |
| Mean C union candidates | 334.030551 |
| Mean C exact rerank rows | 334.030551 |
| Mean elapsed ms/query | 30973.154806 |

`Command failures with diagnostic payload` means the lower-level segment benchmark returned a non-zero process exit, but still wrote a usable Source-Union diagnostic payload. The Source-Union V0 gate uses that payload and evaluates doc-set parity explicitly.

## Parameters

| Parameter | Value |
| --- | --- |
| dsn | dbname=bm25v_snowflake_full |
| schema | bm25v |
| datasets | arguana, climate-fever, cqadupstack, dbpedia-entity, fever, fiqa, hotpotqa, msmarco, nfcorpus, nq, quora, scidocs, scifact, trec-covid, webis-touche2020 |
| docs_limit | 5000 |
| query_limit | 100 |
| query_indices | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99 |
| top_k | 100 |
| scheduler | source_aware_verify_rq_affine |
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
| artifact_dir | /private/tmp/bm25v-source-union-v0-affine-q4-wrapper-q100-artifacts |

## Dataset Breakdown

| Dataset | Rows | Failures | Gate rows | C/exact order | C/exact set | Short C | C/Python overlap | C/exact overlap | C/exact recall | Python candidates | C candidates | C rerank rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 311.130000 | 322.280000 | 322.280000 |
| climate-fever | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 307.600000 | 349.730000 | 349.730000 |
| cqadupstack | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 320.290000 | 330.690000 | 330.690000 |
| dbpedia-entity | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 238.070000 | 295.090000 | 295.090000 |
| fever | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 357.250000 | 371.700000 | 371.700000 |
| fiqa | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 336.340000 | 340.260000 | 340.260000 |
| hotpotqa | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 360.730000 | 367.450000 | 367.450000 |
| msmarco | 43 | 0 | 43 | 43 | 43 | 0 | 1.000000 | 1.000000 | 1.000000 | 273.279070 | 307.348837 | 307.348837 |
| nfcorpus | 100 | 0 | 100 | 99 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 216.740000 | 278.300000 | 278.300000 |
| nq | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 328.770000 | 344.400000 | 344.400000 |
| quora | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 345.080000 | 350.090000 | 350.090000 |
| scidocs | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 317.020000 | 333.890000 | 333.890000 |
| scifact | 100 | 0 | 100 | 100 | 100 | 0 | 1.000000 | 1.000000 | 1.000000 | 337.400000 | 345.450000 | 345.450000 |
| trec-covid | 50 | 0 | 50 | 50 | 50 | 0 | 1.000000 | 1.000000 | 1.000000 | 303.260000 | 323.320000 | 323.320000 |
| webis-touche2020 | 49 | 0 | 49 | 49 | 49 | 0 | 1.000000 | 1.000000 | 1.000000 | 300.204082 | 325.591837 | 325.591837 |

## Stop Reasons

| Stop reason | Count |
| --- | --- |
| adaptive_source_axis_stable | 1342 |

## Next Gate

- q100 Source-Union V0 parity is complete.
- Next run q300 with the same 15-dataset, 5k-doc, top-100 profile and `--query-limit 300`.
- If q300 mismatches, stop API/storage promotion and fix the C source scheduler, score setup, or generation metadata reader.
- Keep field/term frontier frozen as research-only until a certified bound model beats source-union materialization.
