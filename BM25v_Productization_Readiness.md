# BM25v Productization Readiness

Generated at: `2026-05-23T21:27:08+00:00`

## Decision

BM25v Source-Union V0 is ready for the next engineering step: the experimental product/API gate. It is still not a stable public feature.

The current gate says:

- Source-Union V0 base-generation batch parity is stable on q100 and q300.
- The C path uses one PostgreSQL-owned generation per dataset and generation-owned `BM25VP2`, `BM25VP1`, `BM25VR2`, and `BM25RW1` metadata.
- External VectorChord/rabitq8 remains diagnostic-only. The BM25v-owned RQ-affine variant has been integrated as `BM25VP2`, keeps exact fused rerank semantics, and is the current default wrapper vector source after local C/Python smoke.
- The newer vector precision work adds `BM25VX1` field declarations and
  `BM25VQ1` q4/q8 affine payloads. That path is still a diagnostic candidate:
  `BM25VP2` remains the readiness baseline until the q100/q300 `BM25VQ1`
  gates pass.
- Immutable generation storage safety smoke passes locally.
- Existing BM25 main paths do not show a repeatable regression against `origin/main`.
- A small local `USING bm25v` user-table smoke passes with the current installed branch.

The next phase should focus on a minimal experimental API and documentation, not more deep-fusion research.

## Source-Union V0 Batch Gate

Artifacts:

- `docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q100-current.json`
- `docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q300-current.json`
- `BM25v_Source_Union_V0_Parity_Report.md`
- `BM25v_Source_Union_V0_Report.md`

Summary:

| Gate | Queries | Failures | C/Python set overlap | C/exact set overlap | Mean C candidates | Mean SQL ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q100 | 1342 | 0 | 1.000000 | 1.000000 | 332.492548 | 25.238518 |
| q300 | 3742 | 0 | 1.000000 | 1.000000 | 336.157670 | 27.271801 |

Strict row order is retained as tie telemetry. The productization gate is top-k doc-set parity because equal float32 scores can produce harmless ordering differences.

The previous wrapper-only q100/q300 gates remain useful historical evidence, but the current product-shaped storage gate is the base-generation batch gate above: it publishes one index-owned generation per dataset and runs all queries against that generation.

## Storage Safety Gate

Validated commands:

```bash
python3 scripts/test_bm25v_postgres_index_relation.py \
  --admin-dsn dbname=postgres
python3 scripts/test_bm25v_postgres_index_relation_crash.py \
  --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config
python3 scripts/test_bm25v_postgres_generation_mvcc.py \
  --admin-dsn dbname=postgres
python3 scripts/test_bm25v_postgres_generation_crash.py \
  --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config
```

Covered behavior:

- rollback publish remains invisible;
- old reader sees the old generation after a new generation commits;
- new reader sees the new generation;
- compaction does not reclaim pages while an old reader pins the previous generation;
- compaction reclaims pages after the old reader releases its snapshot;
- crash before publish commit preserves the previous generation;
- crash after publish commit preserves the new generation;
- committed compaction survives restart.

## BM25 Main-Path Regression Gate

Artifact:

- `docs/performance/data/diagnostics/bm25v-main-vs-branch-bm25-regression-nfcorpus-10run-current.json`

Profile:

- dataset: `nfcorpus`
- paths: `psql_bm25s_ids`, `psql_bm25s_text`
- top-k: `1000`
- repeats: `10`
- baseline: `origin/main` at `ba1dcb526fd3`
- candidate: dirty-ref checkpoint `c7f7f60ff5ca`

Summary:

| Path | Metric | Main mean | Branch mean | Mean delta | Median delta |
| --- | --- | ---: | ---: | ---: | ---: |
| `psql_bm25s_ids` | query qps | 3076.627 | 3288.646 | +6.89% | +9.24% |
| `psql_bm25s_ids` | query avg ms | 0.326 | 0.306 | -6.22% | -8.43% |
| `psql_bm25s_ids` | build ms | 165.206 | 143.814 | -12.95% | -11.33% |
| `psql_bm25s_text` | query qps | 2986.537 | 3172.675 | +6.23% | +6.75% |
| `psql_bm25s_text` | query avg ms | 0.336 | 0.317 | -5.80% | -6.31% |
| `psql_bm25s_text` | build ms | 149.122 | 144.950 | -2.80% | +7.31% |

Interpretation:

- `psql_bm25s_ids` is safely non-regressed in this run.
- `psql_bm25s_text` query metrics are non-regressed; build mean is slightly faster and median is slower by `7.31%`, which is within the observed local build noise.
- No C/SQL/AM changes were made after this regression gate; subsequent changes were Python harness, report, and documentation updates.

Latest small regression after the table-builder integration gate:

- artifact: `docs/performance/data/diagnostics/bm25v-main-vs-branch-bm25-regression-nfcorpus-3run-current.json`
- install command required `PG_SYSROOT=$(xcrun --show-sdk-path)` because the local Homebrew PostgreSQL 18 `pg_config` still references a removed `MacOSX26.sdk` CommandLineTools sysroot.
- repeats: `3`
- result: query QPS mean stayed non-regressed for both main BM25 paths.

| Path | Metric | Main mean | Branch mean | Mean delta | Median delta |
| --- | --- | ---: | ---: | ---: | ---: |
| `psql_bm25s_ids` | query qps | 3417.997 | 3456.462 | +1.13% | +3.19% |
| `psql_bm25s_ids` | query avg ms | 0.293 | 0.289 | -1.19% | -3.09% |
| `psql_bm25s_ids` | query p95 ms | 0.448 | 0.469 | +4.60% | +5.29% |
| `psql_bm25s_text` | query qps | 3268.001 | 3312.738 | +1.37% | +0.66% |
| `psql_bm25s_text` | query avg ms | 0.306 | 0.302 | -1.25% | -0.65% |
| `psql_bm25s_text` | query p95 ms | 0.461 | 0.479 | +3.91% | +7.01% |

Latest 10-run regression after the scalar-bound vector-source diagnostic:

- artifact: `docs/performance/data/diagnostics/bm25v-main-vs-branch-bm25-regression-nfcorpus-scalar-bound-10run-current.json`
- repeats: `10`
- result: query QPS and latency stayed non-regressed for both main BM25 paths.
- build timing was slower on this local run, but the changed code is isolated to
  `psql_bm25s_bm25v.c` and the query-path metrics are the relevant regression
  guard for this BM25v-only diagnostic scheduler. Treat build timing as local
  noise unless it repeats in a dedicated build-only gate.

| Path | Metric | Main mean | Branch mean | Mean delta | Median delta |
| --- | --- | ---: | ---: | ---: | ---: |
| `psql_bm25s_ids` | query qps | 3171.563 | 3250.469 | +2.49% | +1.13% |
| `psql_bm25s_ids` | query avg ms | 0.316 | 0.308 | -2.66% | -1.12% |
| `psql_bm25s_ids` | query p95 ms | 0.502 | 0.499 | -0.50% | +0.83% |
| `psql_bm25s_text` | query qps | 2907.358 | 3008.331 | +3.47% | +1.81% |
| `psql_bm25s_text` | query avg ms | 0.345 | 0.333 | -3.43% | -1.78% |
| `psql_bm25s_text` | query p95 ms | 0.539 | 0.532 | -1.16% | -1.76% |

Interpretation:

- The Python/table-builder changes do not introduce a measured BM25 main-path regression.
- The p95 rows are local latency noise indicators rather than a functional blocker; qps and avg latency both stayed slightly better than `origin/main` in this run.

## Local User-Table Smoke

Validated command:

```bash
python3 scripts/test_bm25v_table_builder.py \
  --admin-dsn 'dbname=postgres user=leask'
```

This integration smoke creates a local application-style table, runs
`scripts/bm25v_build_index_from_table.py`, publishes generation bytes into the
PostgreSQL-owned index relation, and verifies that
`psql_bm25s_bm25v_query(...)` rows can join back to the source table by the
generation-owned `BM25VI1` heap `ctid` map. It also checks top-k ranks,
component score sums, generation ids, and `psql_bm25s_bm25v_explain(...)`
telemetry.

The lower-level storage smoke remains:

```bash
python3 scripts/test_bm25v_postgres_index_relation.py \
  --admin-dsn 'dbname=postgres user=leask'
```

Medium rebuild validation:

```bash
python3 scripts/test_bm25v_table_builder.py \
  --admin-dsn 'dbname=postgres user=leask' \
  --database psql_bm25s_bm25v_table_builder_medium \
  --docs 512 \
  --top-k 20 \
  --rebuild-check
```

This publishes a 512-row synthetic generation, validates weighted query rows
through `ctid`, updates one heap row, reruns the builder, and confirms the next
visible generation returns the refreshed heap `ctid` map.

## Remaining Productization Work

The next phase should implement only the minimal experimental user surface:

1. Keep Source-Union V0 as the default BM25v engine.
2. Finalize the narrow `CREATE INDEX USING bm25v` story around the existing generation-owned segment path.
3. Finalize one weighted query function and one explain/inspect path.
4. Document the feature as experimental/internal-first.
5. Keep field/term frontier, scheduler constants, and Deep Fusion variants research-only.
6. Keep vector precision experiments behind the Source-Union V0 exact-rerank
   contract until q100/q300 parity is complete.

Do not expose source-window knobs, field/term frontier variants, VU labels, or approximate ANN shortcuts in the public API.
