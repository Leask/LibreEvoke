# psql_bm25s Performance Status

Date: 2026-03-21

Commit under test:

- `92f4d7c`

Primary benchmark raw data:

- `benchmarks/canonical/official-beir-ids-current-2026-03-21.json`
- `benchmarks/diagnostics/scifact-ids-spotcheck-2026-03-21.json`
- `benchmarks/diagnostics/scifact-text-spotcheck-2026-03-21.json`
- `benchmarks/diagnostics/scifact-upstream-spotcheck-2026-03-21.json`

Historical provenance:

- `benchmarks/archive/official-beir-ids-legacy-2026-03-20.json`

## Executive Summary

This project now has one complete current benchmark story for the
performance-critical path that matters most today:

- official upstream-aligned BEIR suite
- current `HEAD`
- `localhost`
- PostgreSQL 17.9
- `int4[]` / `ids` query path
- lower-overhead `psql_bm25s_search_ids_result(...)` API
- `top_k = 1000`

On that canonical benchmark, `psql_bm25s` now covers all 15 official
BEIR subsets and beats the public upstream single-threaded BM25S
baseline on all 15 of them.

Current official-baseline comparison:

- minimum ratio vs official public baseline: `1.33x`
- median ratio vs official public baseline: `3.03x`
- maximum ratio vs official public baseline: `17.69x`

The lowest current ratios are:

- `scifact`: `1.33x`
- `scidocs`: `1.37x`
- `fiqa`: `1.54x`
- `webis-touche2020`: `1.70x`

The largest corpora are also comfortably above the public target:

- `msmarco`: `8.26x`
- `fever`: `7.37x`
- `climate-fever`: `6.51x`
- `hotpotqa`: `5.58x`
- `nq`: `5.24x`

The canonical `ids` run built about `9.16 GiB` of index data across the
15 official datasets and spent about `177.6 seconds` in total index
build time.

The same-machine diagnostic spot-check on BEIR `scifact` explains the
remaining integration cost more honestly than the public upstream table
does:

- local upstream `bm25s`: `3179.18 QPS`
- local `psql_bm25s ids`: `3249.22 QPS`
- local `psql_bm25s text`: `2905.68 QPS`

That means:

- `ids` is already at local upstream parity on a representative workload
- `text[]` is still below local upstream, but only by about `9%` on that
  spot-check
- the remaining performance loss is mostly PostgreSQL integration
  overhead, not BM25 scoring math

The short practical read is:

- `int4[]` plus `psql_bm25s_search_ids_result(...)` is ready to be
  treated as meeting the public upstream performance target
- `text[]` looks viable and competitive, but it does not yet have a full
  15-dataset official rerun
- the current benchmark story is strong for the `ids` path and still
  incomplete for full-suite `text[]`

## Scope And Benchmark Policy

This report separates benchmark material into three classes.

### 1. Canonical

These are the numbers that should be cited for current project status:

- official BEIR subset list from upstream `bm25-benchmarks`
- current `HEAD` on `localhost`
- PostgreSQL 17.9
- query path: `ids`
- SQL surface: `psql_bm25s_search_ids_result(...)`
- top-k: `1000`

This is the strongest current answer to:
"Does the PostgreSQL port meet the public upstream performance target?"

### 2. Diagnostic

These numbers are important for engineering judgment, but they are not
the primary ship criterion:

- same-machine `scifact` spot-checks
- `text[]` spot-checks
- local upstream reruns

This is the strongest current answer to:
"How much performance is still left on the table relative to pure
upstream on the same machine?"

### 3. Archive

Archived data is retained only for historical provenance:

- earlier full-suite runs before the current harness cleanup

Archived data is not part of the current ship-status claim.

## Test Environment

All canonical numbers in this report were collected on the local host:

- OS: `macOS 26.4`
- Kernel: `Darwin 25.4.0`
- CPU: `Apple M2 Ultra`
- Memory: `64 GiB`
- PostgreSQL: `17.9`

Important environment note:

- these results are useful and reproducible as local engineering
  reference points
- they are not universal production guarantees
- large gaps vs public upstream README numbers are often dominated by
  environment differences, not by algorithmic superiority

## Canonical Official BEIR Result

Reference source:

- `https://github.com/xhluca/bm25-benchmarks`

Method:

- datasets: all 15 official BEIR subsets
- path: `ids`
- query API: `psql_bm25s_search_ids_result(...)`
- top-k: `1000`
- benchmark database: local PostgreSQL instance
- warm-cache, single-client function-call benchmark

Current status:

- datasets attempted: `15`
- current valid measurements: `15`
- current benchmark-environment failures: `0`
- current measurements below official target: `0`

### Official BEIR Table

| Dataset | Official QPS | Current ids QPS | Ratio | Build ms | Index bytes | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `arguana` | 573.91 | 1115.73 | 1.94x | 74.69 | 5,947,392 | pass |
| `climate-fever` | 13.09 | 85.18 | 6.51x | 20,293.11 | 1,899,151,360 | pass |
| `cqadupstack` | 170.91 | 518.05 | 3.03x | 2,423.12 | 226,123,776 | pass |
| `dbpedia-entity` | 13.44 | 237.78 | 17.69x | 9,894.59 | 1,072,111,616 | pass |
| `fever` | 20.19 | 148.83 | 7.37x | 31,034.13 | 1,899,126,784 | pass |
| `fiqa` | 717.78 | 1102.06 | 1.54x | 487.72 | 29,999,104 | pass |
| `hotpotqa` | 20.88 | 116.48 | 5.58x | 24,388.24 | 1,111,736,320 | pass |
| `msmarco` | 12.20 | 100.79 | 8.26x | 54,716.74 | 2,130,583,552 | pass |
| `nfcorpus` | 1196.16 | 4878.90 | 4.08x | 68.78 | 3,219,456 | pass |
| `nq` | 41.85 | 219.31 | 5.24x | 22,020.50 | 957,800,448 | pass |
| `quora` | 272.04 | 532.31 | 1.96x | 770.25 | 36,208,640 | pass |
| `scidocs` | 767.05 | 1054.34 | 1.37x | 424.80 | 17,334,272 | pass |
| `scifact` | 1317.12 | 1746.35 | 1.33x | 1,368.97 | 4,259,840 | pass |
| `trec-covid` | 85.64 | 188.37 | 2.20x | 2,388.12 | 106,110,976 | pass |
| `webis-touche2020` | 60.59 | 103.15 | 1.70x | 7,203.63 | 338,108,416 | pass |

### Current Canonical Read

The official-table conclusion is now simple:

- the current `ids` path passes `15/15`
- the current lower bound is still above target at `1.33x`
- there is no remaining current canonical benchmark failure to explain

The most useful low-end reference points are:

- `scifact` at `1.33x`
- `scidocs` at `1.37x`
- `fiqa` at `1.54x`
- `webis-touche2020` at `1.70x`

These matter more than the maximum-ratio rows, because they define the
practical safety margin against the official baseline.

The build/storage cost is also clear enough to be actionable:

- total canonical build time: about `177.6 seconds`
- total canonical stored index size: about `9.16 GiB`
- dominant build/storage workloads:
  - `msmarco`: `2.13 GiB`, `54.7 s`
  - `climate-fever`: `1.90 GiB`, `20.3 s`
  - `fever`: `1.90 GiB`, `31.0 s`
  - `hotpotqa`: `1.11 GiB`, `24.4 s`
  - `dbpedia-entity`: `1.07 GiB`, `9.9 s`

That means the project's query story is strong, but large-corpus build
cost is still a real part of the operational profile and should not be
hidden behind QPS-only summaries.

### `fever` Status

`fever` is now back in the canonical set.

The earlier missing row was a benchmark-environment problem caused by an
invalid local PostgreSQL benchmark database left behind by an interrupted
run. That state was cleaned up, `fever` was rerun successfully, and the
current canonical result is:

- `148.83 QPS`
- `7.37x` the official public baseline
- `1,899,126,784` bytes of index storage
- `31.0 s` build time

There is no current evidence of a `fever`-specific retrieval or
throughput regression.

## Same-Machine `scifact` Spot-Check

This is the most useful current diagnostic comparison for integration
overhead:

- same machine
- same dataset
- same top-k (`1000`)
- current lower-overhead result API

These three spot-checks were collected in separate runs, so they should
be read as representative rather than bit-for-bit synchronized.

| Path | Build ms | Avg ms | P50 ms | P95 ms | QPS | Vs official | Vs local upstream |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| upstream `bm25s` | 206.02 | n/a | n/a | n/a | 3179.18 | 2.41x | 1.00x |
| `psql_bm25s ids` | 64.57 | 0.3078 | 0.3007 | 0.3696 | 3249.22 | 2.47x | 1.02x |
| `psql_bm25s text` | 101.31 | 0.3442 | 0.3214 | 0.3982 | 2905.68 | 2.21x | 0.91x |

What this means:

- the `ids` path is already close enough to treat as solved for this
  representative workload
- the `text[]` path is no longer dramatically behind, but it still pays
  a measurable PostgreSQL/text-handling tax
- the public upstream baseline is a weaker reference than the
  same-machine upstream spot-check when the question is "what overhead is
  left in the PostgreSQL wrapper?"

## What Performance Claims Are Justified Today

### 1. Public upstream target for the `ids` path

Yes.

This is now a strong claim, not a provisional one. The current official
localhost-aligned `ids` run covers all 15 official datasets and all 15
beat the public upstream baseline.

### 2. Same-machine parity with pure upstream for the `ids` path

Mostly yes, based on the current representative `scifact` spot-check.

That is a much stricter test than the public official table. On that
test, `psql_bm25s ids` is at `1.02x` local upstream throughput.

### 3. Full-suite official claim for the `text[]` path

Not yet.

The `text[]` path looks good on representative diagnostics, but it does
not yet have a full 15-dataset official rerun using the cleaned-up
current harness. That means it should be described as promising and
competitive, not yet as fully benchmark-closed in the same way as
`ids`.

### 4. Native planner/operator performance

Not yet.

The current canonical benchmark measures the function-call query API.
That is the right surface for the current project state, but it is not
the same thing as final planner-driven operator/index-scan performance.

## Where Performance Is Still Lost

The remaining cost is no longer in BM25 scoring math itself. The main
loss points are PostgreSQL-side integration costs:

1. Function-call overhead.
   Querying through SQL functions is still more expensive than calling a
   pure in-memory library function directly.

2. Array marshalling.
   PostgreSQL array input/output and conversion still add fixed cost on
   every query, especially on the `text[]` path.

3. Visibility filtering.
   Returned hits still go through PostgreSQL visibility checks so that
   dead or invisible tuples are not returned incorrectly.

4. Text token decoding and lookup.
   `text[]` still pays additional work to decode text datums and map
   tokens back to vocabulary IDs.

5. Non-planner query path.
   The current benchmark exercises the function API, not true
   planner-driven index scans. That means the project has not yet
   measured its final "native SQL operator" performance envelope.

6. Build-path SQL and storage overhead.
   PostgreSQL index build is not a pure algorithm comparison with the
   upstream in-memory library. It includes heap reads, relation writes,
   WAL-related storage behavior, and PostgreSQL object-management cost.

These are the current reasons performance can still differ from a pure
library benchmark even after the earlier large wins from payload cache
reuse and result-path cleanup.

## Most Useful Metrics

If someone only reads a few numbers, the most decision-useful ones are:

1. Canonical `ids` ratio vs official baseline.
   This is the project-level "are we already good enough?" metric.

2. Same-machine `scifact` vs local upstream.
   This is the best current measure of remaining wrapper overhead.

3. Build bytes and build time on the largest corpora.
   These are the most important numbers for operational planning.

4. API surface used in the benchmark.
   The project should be judged on the result API for current throughput
   claims, not on older SRF-heavy query paths.

## Practical Guidance

If performance is the main concern today:

- prefer `int4[]`
- prefer `psql_bm25s_search_ids_result(...)`
- treat `text[]` as competitive but still more overhead-sensitive
- do not use older SRF-based numbers as current references

If the main requirement is "match or beat the public upstream benchmark
table":

- the `ids` path already satisfies that requirement

If the main requirement is "match pure upstream locally on every path":

- `ids` is already close enough to treat as largely solved on current
  evidence
- `text[]` still deserves one full official-suite rerun and possibly
  more hot-path trimming

## Retired Material

The following material is intentionally retired from the main
performance story:

- transitional smoke reports
- synthetic Linux throughput reports as primary performance claims
- old pre-result-API BEIR reports
- old partial official BEIR reruns
- older public-upstream comparison docs that predate the current harness

Those artifacts were useful during iteration, but they are no longer the
best reference for current project status.
