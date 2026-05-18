# BM25v Source-Union V0 Engineering Report

Generated at: `2026-05-18T18:51:42.960245+00:00`

## Scope

This report is the engineering gate for BM25v Source-Union V0. It checks C/SQL diagnostic implementation parity against the Python fixed-L2 source-union oracle. The gate is top-k doc-set parity; strict list order is retained as tie-diagnostic telemetry because float32 score ties may order equal-score rows differently. It is not a public recall matrix and does not define the final BM25v SQL API.

The default diagnostic path must read generation-owned `BM25VP1` vector metadata and `BM25VR2` lexical row metadata. Missing required sections are hard failures in the C path; `BM25VS1` is diagnostic only and must not hide production metadata gaps.

## Input

- JSON artifact: `docs/performance/data/diagnostics/bm25v-source-union-v0-focused-regression-current.json`
- Query artifacts: `/private/tmp/bm25v-su-v0-focused-gate-precise`

## Artifact Note

Focused regression artifact for prior Source-Union V0 q100 failures. Full q100 matrix must be rerun separately after this checkpoint.

## Gate Summary

| Metric | Value |
| --- | --- |
| Gate passed | true |
| Expected queries | 31 |
| Completed queries | 31 |
| Failures | 0 |
| Command failures with diagnostic payload | 11 |
| Gate-passed rows | 31 |
| C/Python exact matches | 30 |
| C/exact fused matches | 30 |
| C/Python set matches | 31 |
| C/exact set matches | 31 |
| Short C results | 0 |
| Mean C/Python overlap | 1.000000 |
| Mean C/exact overlap | 1.000000 |
| Mean C/Python recall | 1.000000 |
| Mean C/exact recall | 1.000000 |
| Mean Python candidates | 243.774194 |
| Mean C union candidates | 292.193548 |
| Mean C exact rerank rows | 292.193548 |
| Mean elapsed ms/query | 26415.843097 |

`Command failures with diagnostic payload` means the lower-level segment benchmark returned a non-zero process exit, but still wrote a usable Source-Union diagnostic payload. The Source-Union V0 gate uses that payload and evaluates doc-set parity explicitly.

## Parameters

| Parameter | Value |
| --- | --- |
| dsn | dbname=bm25v_snowflake_full |
| schema | bm25v |
| datasets | arguana, dbpedia-entity, fever, fiqa, hotpotqa, msmarco, nfcorpus, nq, quora, scidocs, scifact, trec-covid, webis-touche2020 |
| docs_limit | 5000 |
| query_limit | 100 |
| query_indices | focused-old-failure-regression |
| top_k | 100 |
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
| artifact_dir | /private/tmp/bm25v-su-v0-focused-gate-precise |

## Dataset Breakdown

| Dataset | Rows | Failures | Gate rows | C/exact order | C/exact set | Short C | C/Python overlap | C/exact overlap | C/exact recall | Python candidates | C candidates | C rerank rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | 3 | 0 | 3 | 3 | 3 | 0 | 1.000000 | 1.000000 | 1.000000 | 318.666667 | 318.666667 | 318.666667 |
| dbpedia-entity | 3 | 0 | 3 | 3 | 3 | 0 | 1.000000 | 1.000000 | 1.000000 | 139.666667 | 235.333333 | 235.333333 |
| fever | 5 | 0 | 5 | 5 | 5 | 0 | 1.000000 | 1.000000 | 1.000000 | 224.800000 | 280.200000 | 280.200000 |
| fiqa | 2 | 0 | 2 | 2 | 2 | 0 | 1.000000 | 1.000000 | 1.000000 | 233.500000 | 309.500000 | 309.500000 |
| hotpotqa | 1 | 0 | 1 | 1 | 1 | 0 | 1.000000 | 1.000000 | 1.000000 | 350.000000 | 350.000000 | 350.000000 |
| msmarco | 1 | 0 | 1 | 1 | 1 | 0 | 1.000000 | 1.000000 | 1.000000 | 115.000000 | 214.000000 | 214.000000 |
| nfcorpus | 6 | 0 | 6 | 5 | 6 | 0 | 1.000000 | 1.000000 | 1.000000 | 152.500000 | 238.666667 | 238.666667 |
| nq | 1 | 0 | 1 | 1 | 1 | 0 | 1.000000 | 1.000000 | 1.000000 | 334.000000 | 334.000000 | 334.000000 |
| quora | 2 | 0 | 2 | 2 | 2 | 0 | 1.000000 | 1.000000 | 1.000000 | 360.000000 | 360.000000 | 360.000000 |
| scidocs | 2 | 0 | 2 | 2 | 2 | 0 | 1.000000 | 1.000000 | 1.000000 | 247.500000 | 332.000000 | 332.000000 |
| scifact | 1 | 0 | 1 | 1 | 1 | 0 | 1.000000 | 1.000000 | 1.000000 | 357.000000 | 357.000000 | 357.000000 |
| trec-covid | 2 | 0 | 2 | 2 | 2 | 0 | 1.000000 | 1.000000 | 1.000000 | 313.500000 | 313.500000 | 313.500000 |
| webis-touche2020 | 2 | 0 | 2 | 2 | 2 | 0 | 1.000000 | 1.000000 | 1.000000 | 339.000000 | 339.000000 | 339.000000 |

## Stop Reasons

| Stop reason | Count |
| --- | --- |
| adaptive_source_axis_stable | 31 |

## Next Gate

- Run q100 with the default 15-dataset, 5k-doc, top-100 profile.
- Run q300 only after q100 has `C/Python overlap = 1.0` and `C/exact overlap = 1.0` for every completed query.
- If q100 mismatches, stop q300 and fix the C source scheduler, score setup, or generation metadata reader before widening.
- Keep field/term frontier frozen as research-only until a certified bound model beats source-union materialization.

