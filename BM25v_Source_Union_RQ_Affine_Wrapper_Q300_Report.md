# BM25v Source-Union V0 Engineering Report

Generated at: `2026-05-27T00:49:30.027510+00:00`

## Scope

This report is the engineering gate for BM25v Source-Union V0. It checks C/SQL diagnostic implementation parity against the Python fixed-L2 exact fused reference. The C path is accepted when the generation-owned source-union executor covers the exact top-k set. Strict list order is retained as tie-diagnostic telemetry because float32 score ties may order equal-score rows differently. It is not a public recall matrix and does not define the final BM25v SQL API.

The default diagnostic path must read generation-owned `BM25VP1` vector metadata and `BM25VR2` lexical row metadata. Missing required sections are hard failures in the C path; `BM25VS1` is diagnostic only and must not hide production metadata gaps.

## Input

- JSON artifact: `docs/performance/data/diagnostics/bm25v-source-union-v0-rq-affine-wrapper-q300-current.json`
- Query artifacts: `/private/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts`

## Gate Summary

| Metric | Value |
| --- | --- |
| Gate passed | false |
| Expected queries | 3742 |
| Completed queries | 3732 |
| Failures | 10 |
| Command failures with diagnostic payload | 46 |
| Gate-passed rows | 3732 |
| C/Python exact matches | 3728 |
| C/exact fused matches | 3728 |
| C/Python set matches | 3732 |
| C/exact set matches | 3732 |
| Short C results | 0 |
| Mean C/Python overlap | 1.000000 |
| Mean C/exact overlap | 1.000000 |
| Mean C/Python recall | 1.000000 |
| Mean C/exact recall | 1.000000 |
| Mean Python candidates | 316.983387 |
| Mean C union candidates | 336.162647 |
| Mean C exact rerank rows | 336.162647 |
| Mean elapsed ms/query | 30350.817604 |

`Command failures with diagnostic payload` means the lower-level segment benchmark returned a non-zero process exit, but still wrote a usable Source-Union diagnostic payload. The Source-Union V0 gate uses that payload and evaluates doc-set parity explicitly.

## Parameters

| Parameter | Value |
| --- | --- |
| dsn | dbname=bm25v_snowflake_full |
| schema | bm25v |
| datasets | arguana, climate-fever, cqadupstack, dbpedia-entity, fever |
| docs_limit | 5000 |
| query_limit | 300 |
| query_indices | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299 |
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
| artifact_dir | /private/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts |

## Dataset Breakdown

| Dataset | Rows | Failures | Gate rows | C/exact order | C/exact set | Short C | C/Python overlap | C/exact overlap | C/exact recall | Python candidates | C candidates | C rerank rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | 300 | 0 | 300 | 300 | 300 | 0 | 1.000000 | 1.000000 | 1.000000 | 325.726667 | 329.840000 | 329.840000 |
| climate-fever | 296 | 4 | 296 | 296 | 296 | 0 | 1.000000 | 1.000000 | 1.000000 | 308.773649 | 333.121622 | 333.121622 |
| cqadupstack | 300 | 0 | 300 | 300 | 300 | 0 | 1.000000 | 1.000000 | 1.000000 | 314.160000 | 330.546667 | 330.546667 |
| dbpedia-entity | 300 | 0 | 300 | 300 | 300 | 0 | 1.000000 | 1.000000 | 1.000000 | 280.683333 | 318.373333 | 318.373333 |
| fever | 300 | 0 | 300 | 300 | 300 | 0 | 1.000000 | 1.000000 | 1.000000 | 349.340000 | 364.433333 | 364.433333 |
| fiqa | 300 | 0 | 300 | 300 | 300 | 0 | 1.000000 | 1.000000 | 1.000000 | 330.593333 | 337.936667 | 337.936667 |
| hotpotqa | 296 | 4 | 296 | 295 | 296 | 0 | 1.000000 | 1.000000 | 1.000000 | 358.236486 | 363.212838 | 363.212838 |
| msmarco | 43 | 0 | 43 | 43 | 43 | 0 | 1.000000 | 1.000000 | 1.000000 | 273.279070 | 307.348837 | 307.348837 |
| nfcorpus | 300 | 0 | 300 | 298 | 300 | 0 | 1.000000 | 1.000000 | 1.000000 | 222.346667 | 281.576667 | 281.576667 |
| nq | 300 | 0 | 300 | 300 | 300 | 0 | 1.000000 | 1.000000 | 1.000000 | 343.703333 | 354.416667 | 354.416667 |
| quora | 300 | 0 | 300 | 300 | 300 | 0 | 1.000000 | 1.000000 | 1.000000 | 338.076667 | 350.926667 | 350.926667 |
| scidocs | 298 | 2 | 298 | 297 | 298 | 0 | 1.000000 | 1.000000 | 1.000000 | 313.167785 | 333.976510 | 333.976510 |
| scifact | 300 | 0 | 300 | 300 | 300 | 0 | 1.000000 | 1.000000 | 1.000000 | 330.700000 | 343.893333 | 343.893333 |
| trec-covid | 50 | 0 | 50 | 50 | 50 | 0 | 1.000000 | 1.000000 | 1.000000 | 303.260000 | 323.320000 | 323.320000 |
| webis-touche2020 | 49 | 0 | 49 | 49 | 49 | 0 | 1.000000 | 1.000000 | 1.000000 | 300.204082 | 325.591837 | 325.591837 |

## Stop Reasons

| Stop reason | Count |
| --- | --- |
| adaptive_source_axis_stable | 3732 |

## Failures

| Dataset | Query | Type | Error |
| --- | --- | --- | --- |
| climate-fever | 58 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_climate-fever_58_dd2a2061', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-kci_zxza/fixtures/beir-climate-fever-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-kci_zxza/fixtures/beir-climate-fever-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '58', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/climate-fever/query-results/climate-fever-q58.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |
| climate-fever | 59 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_climate-fever_59_7c649d91', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-kci_zxza/fixtures/beir-climate-fever-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-kci_zxza/fixtures/beir-climate-fever-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '59', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/climate-fever/query-results/climate-fever-q59.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |
| climate-fever | 60 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_climate-fever_60_2d66b75d', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-kci_zxza/fixtures/beir-climate-fever-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-kci_zxza/fixtures/beir-climate-fever-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '60', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/climate-fever/query-results/climate-fever-q60.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |
| climate-fever | 72 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_climate-fever_72_1562a589', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-kci_zxza/fixtures/beir-climate-fever-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-kci_zxza/fixtures/beir-climate-fever-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '72', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/climate-fever/query-results/climate-fever-q72.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |
| hotpotqa | 137 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_hotpotqa_137_638632ed', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-vugqq87u/fixtures/beir-hotpotqa-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-vugqq87u/fixtures/beir-hotpotqa-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '137', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/hotpotqa/query-results/hotpotqa-q137.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |
| hotpotqa | 138 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_hotpotqa_138_16f9826a', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-vugqq87u/fixtures/beir-hotpotqa-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-vugqq87u/fixtures/beir-hotpotqa-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '138', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/hotpotqa/query-results/hotpotqa-q138.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |
| hotpotqa | 139 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_hotpotqa_139_45e9a0f9', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-vugqq87u/fixtures/beir-hotpotqa-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-vugqq87u/fixtures/beir-hotpotqa-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '139', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/hotpotqa/query-results/hotpotqa-q139.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |
| hotpotqa | 150 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_hotpotqa_150_6bf54013', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-vugqq87u/fixtures/beir-hotpotqa-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-vugqq87u/fixtures/beir-hotpotqa-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '150', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/hotpotqa/query-results/hotpotqa-q150.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |
| scidocs | 231 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_scidocs_231_ccfaf93b', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-krh4pbb7/fixtures/beir-scidocs-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-krh4pbb7/fixtures/beir-scidocs-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '231', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/scidocs/query-results/scidocs-q231.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |
| scidocs | 238 | CommandFailedError | command failed with exit code 1: ['/opt/homebrew/opt/python@3.14/bin/python3.14', '/Users/leask/Documents/II/psql_bm25s/scripts/benchmark_bm25v_postgres_segment.py', '--admin-dsn', 'dbname=postgres', '--database', 'psql_bm25s_bm25v_su_v0_scidocs_238_5b11487d', '--dataset-mode', 'fixture-jsonl', '--fixture-docs', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-krh4pbb7/fixtures/beir-scidocs-snowflake-256/docs.jsonl', '--fixture-queries', '/var/folders/d6/j_bw829j50dc21f_98rtdslh0000gn/T/bm25v-source-union-v0-krh4pbb7/fixtures/beir-scidocs-snowflake-256/queries.jsonl', '--docs', '5000', '--query-limit', '300', '--query-index', '238', '--k', '100', '--segment-block-size', '128', '--shard-forest-metadata', '--shard-forest-source', 'vector-hivf', '--shard-selector-config', '8x1x1', '--shard-hivf-config', '4x2x16', '--index-source-union-diagnostic', '--index-source-union-scheduler', 'source_aware_verify_rq_affine', '--index-source-union-initial-multiplier', '1.0', '--index-source-union-max-multiplier', '64.0', '--index-source-union-growth', '2.0', '--index-source-union-pq-subvectors', '16', '--index-source-union-pq-centroids', '64', '--index-source-union-pq-iterations', '2', '--warmup', '1', '--repeats', '1', '--output', '/tmp/bm25v-source-union-v0-rq-affine-wrapper-q300-artifacts/scidocs/query-results/scidocs-q238.json', '--index-source-union-full-vector-rerank', '--index-source-union-rq-affine', '--index-source-union-public-wrapper'] |

## Next Gate

- Do not widen this gate or start API work.
- Fix the C source scheduler, score setup, or generation metadata reader, then rerun the same parity gate.
- Keep field/term frontier frozen as research-only until a certified bound model beats source-union materialization.
