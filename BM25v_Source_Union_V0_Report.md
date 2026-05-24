# BM25v Source-Union V0 Engineering Report

Generated at: `2026-05-23`

## Scope

This report records the BM25v V0 productization line after the field/term frontier experiments were frozen. The field/term stored-bound family remains correct, but it is not promotable because q100 materialization is still far above the source-union baseline.

The current V0 target is PostgreSQL-owned source-union:

- vector candidates come from generation-owned `BM25VP1`;
- lexical row scoring comes from generation-owned `BM25VR2`;
- block-upper source-order pruning uses generation-owned `BM25RW1`;
- `BM25VS1` remains diagnostic-only and must not hide missing production metadata;
- final ranking remains exact fixed-score rerank over the source union.

## Current Checkpoint

The frontier-next checkpoint is frozen in commit `294c7b6 Add BM25v frontier-next hold checkpoint`.

Frontier-next q100 result:

| Variant | Recall@100 | Overlap | Candidate rows | Decision |
| --- | ---: | ---: | ---: | --- |
| Source-union exact gate | 0.834483 | 1.000000 | 360.465 | V0 baseline |
| Query-active frontier | 0.834483 | 1.000000 | 4877.724 | hold |
| Multiball frontier | 0.834483 | 1.000000 | 4530.149 | hold |
| Sparse-lexical frontier | 0.834483 | 1.000000 | 4905.968 | hold |
| Density allocator | 0.840815 | 1.000000 | 4882.898 | hold; held-out diagnostic |

The q300 frontier-next matrix was intentionally skipped because q100 produced no field/term promotion candidate. Source-union V0 has now completed the full q100 and q300 batch parity gates and passed PostgreSQL-owned storage safety smokes.

## Source-Union V0 Gate Status

| Gate | Result | Evidence |
| --- | --- | --- |
| q100 base-generation batch parity | pass: `1342 / 1342` gate rows, `0` failures | `docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q100-current.json` |
| q300 base-generation batch parity | pass: `3742 / 3742` gate rows, `0` failures | `docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q300-current.json` |
| Generation MVCC publish | pass | `scripts/test_bm25v_postgres_generation_mvcc.py` |
| Generation crash recovery | pass | `scripts/test_bm25v_postgres_generation_crash.py` |
| Index-relation generation storage | pass | `scripts/test_bm25v_postgres_index_relation.py` |
| Index-relation crash recovery | pass | `scripts/test_bm25v_postgres_index_relation_crash.py` |
| BM25 main-path regression | pass: same-machine 10-run `origin/main` vs `bm25v` | `docs/performance/data/diagnostics/bm25v-main-vs-branch-bm25-regression-nfcorpus-10run-current.json` |

The q300 gate keeps top-k doc-set parity strict. Eight rows differ only by strict list order under equal-score/tie conditions; their doc-id sets, overlap, and recall match exactly. This remains diagnostic telemetry, not a gate failure.

## Batch Parity Harness

`scripts/benchmark_bm25v_source_union_v0_batch_parity.py` is the current Source-Union V0 C/Python gate runner. It wraps `scripts/benchmark_bm25v_source_union_batch.py` in base-generation mode.

The current product-shaped sequence is:

1. Read qrels-aware Snowflake fixtures from the local full-corpus fixture cache.
2. Publish one PostgreSQL-owned BM25v generation per dataset.
3. Run every query against that same generation using generation-owned `BM25VP1`, `BM25VR2`, and `BM25RW1`.
4. Compare C top-k doc ids against the Python fixed-L2 exact fused reference.
5. Record source multipliers, union candidate count, exact rerank count, stop reason, and elapsed SQL time.

This replaces the older per-query segment harness for productization gating. The older harness remains useful for narrow smoke/debug work, but it rebuilt query-specific segment metadata for every query and was not a realistic V0 execution shape.

The batch runner supports:

- default 15-dataset Snowflake profile with `docs_limit=5000`, `query_limit=100` or `300`, and `top_k=100`;
- one generation per dataset through `--base-generation-only`;
- resumable per-dataset artifacts under `--artifact-dir`;
- `--continue-on-failure` for broad failure collection;
- `--max-load1` and `--min-memory-free-percent` resource gates;
- compact output for long q100/q300 matrix runs;
- CLI `--top-k` overriding fixture query `k`, so gate shape is explicit.

`scripts/report_bm25v_source_union_v0_parity.py` renders the runner JSON into `BM25v_Source_Union_V0_Parity_Report.md`. That report is intentionally separate from Python full-store recall reports so implementation parity does not get mixed with public recall or quality claims.

## q100 / q300 Gate Commands

q100:

```bash
python3 scripts/benchmark_bm25v_source_union_v0_batch_parity.py \
  --fixture-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_snowflake_pg_phase4_15x20k_q300 \
  --artifact-dir /tmp/bm25v-source-union-v0-batch-q100-artifacts \
  --output docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q100-current.json \
  --continue-on-failure \
  --max-load1 12 \
  --min-memory-free-percent 10

python3 scripts/report_bm25v_source_union_v0_parity.py \
  --input docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q100-current.json \
  --output BM25v_Source_Union_V0_Parity_Report.md
```

q300:

```bash
python3 scripts/benchmark_bm25v_source_union_v0_batch_parity.py \
  --fixture-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_snowflake_pg_phase4_15x20k_q300 \
  --query-limit 300 \
  --artifact-dir /tmp/bm25v-source-union-v0-batch-q300-artifacts \
  --output docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q300-current.json \
  --continue-on-failure \
  --max-load1 12 \
  --min-memory-free-percent 10

python3 scripts/report_bm25v_source_union_v0_parity.py \
  --input docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q300-current.json \
  --output BM25v_Source_Union_V0_Parity_Report.md
```

## Gate Interpretation

The q100/q300 gates prove the current C SQL diagnostic path can align with the Python fixed-L2 exact fused reference on the 15-dataset Snowflake baseline while using one PostgreSQL-owned generation per dataset.

| Gate | Queries | Failures | C/exact set overlap | Mean C candidates | Mean SQL ms/query |
| --- | ---: | ---: | ---: | ---: | ---: |
| q100 | 1342 | 0 | 1.000000 | 332.492548 | 25.238518 |
| q300 | 3742 | 0 | 1.000000 | 336.157670 | 27.271801 |

The result is product-shaped enough to move forward: source-union is still internally two sources, but both are owned by one immutable BM25v generation and final ranking remains exact fused rerank. The deeper fused-frontier routes remain research-only because none beat source-union materialization while preserving exact top-k parity.

## BM25 Main-Path Regression

The BM25 main-path regression gate compares `origin/main` against the current `bm25v` branch in the same local PostgreSQL 18 instance. Both sides are installed and benchmarked in the same time window on `nfcorpus` over `psql_bm25s_ids` and `psql_bm25s_text`.

| Path | Metric | main mean | bm25v mean | Delta |
| --- | --- | ---: | ---: | ---: |
| `psql_bm25s_ids` | build ms | 165.206467 | 143.814479 | -12.95% |
| `psql_bm25s_ids` | query avg ms | 0.326049 | 0.305772 | -6.22% |
| `psql_bm25s_ids` | query p95 ms | 0.511614 | 0.492262 | -3.78% |
| `psql_bm25s_ids` | query qps | 3076.627112 | 3288.645626 | +6.89% |
| `psql_bm25s_text` | build ms | 149.121779 | 144.950358 | -2.80% |
| `psql_bm25s_text` | query avg ms | 0.336217 | 0.316726 | -5.80% |
| `psql_bm25s_text` | query p95 ms | 0.521502 | 0.508061 | -2.58% |
| `psql_bm25s_text` | query qps | 2986.536538 | 3172.675458 | +6.23% |

The BM25 regression artifact was produced before the latest Python/report-only harness cleanup. No later C/SQL/AM change was made after that gate.

## Productization Boundary

BM25v can now move to the experimental product/API gate:

- keep Source-Union V0 as the default engine;
- expose only the product-shaped query/explain surface;
- keep scheduler constants, field/term frontier variants, and VU labels diagnostic-only;
- keep `BM25VS1` diagnostic-only;
- document the feature as experimental until real production workload validation.

The next implementation plan is tracked in `BM25v_Productization_Plan.md` and `BM25v_Productization_Readiness.md`.
