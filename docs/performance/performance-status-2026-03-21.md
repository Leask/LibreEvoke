# psql_bm25s Performance Status

Date: 2026-03-21

Current benchmark/reference commits:

- extension/query-path state under measurement: `92f4d7c`
- benchmark harness hardening for rerun/resume: `065a882`

Primary benchmark raw data:

- `benchmarks/canonical/official-beir-ids-current-2026-03-21.json`
- `benchmarks/canonical/official-beir-text-current-2026-03-21.json`
- `benchmarks/diagnostics/official-beir-local-upstream-current-2026-03-21.json`
- `benchmarks/diagnostics/official-beir-local-machine-comparison-current-2026-03-21.json`
- `benchmarks/diagnostics/scifact-ids-spotcheck-2026-03-21.json`
- `benchmarks/diagnostics/scifact-text-spotcheck-2026-03-21.json`
- `benchmarks/diagnostics/scifact-upstream-spotcheck-2026-03-21.json`

Historical provenance:

- `benchmarks/archive/official-beir-ids-legacy-2026-03-20.json`

## Executive Summary

This project now has two complete current benchmark stories on
`localhost` against the official upstream BEIR subset list:

- `ids` path: `15/15` official datasets above the public upstream BM25S
  baseline
- `text[]` path: `15/15` official datasets above the public upstream
  BM25S baseline
- full same-machine upstream rerun: all 15 official datasets rerun
  locally for apples-to-apples comparison

Current official-baseline comparison:

| Path | Datasets | Min ratio | Median ratio | Max ratio |
| --- | ---: | ---: | ---: | ---: |
| `ids` | 15/15 | `1.33x` | `3.03x` | `17.69x` |
| `text[]` | 15/15 | `1.05x` | `2.60x` | `8.72x` |

The practical read is now clear:

- both canonical paths beat the public upstream target on the full
  official suite
- `ids` is still the better performance path and has the larger safety
  margin
- `text[]` is now benchmark-closed relative to the public target, but
  it runs closer to the floor and pays materially higher build-path cost

Current same-machine full-suite comparison:

| Path | Datasets >= local upstream | Min ratio | Median ratio | Max ratio |
| --- | ---: | ---: | ---: | ---: |
| `ids` | `8/15` | `0.29x` | `1.88x` | `4.46x` |
| `text[]` | `8/15` | `0.37x` | `1.33x` | `3.66x` |

That means:

- the public official table is the right answer to "did we clear the
  published target?"
- the same-machine full-suite run is the right answer to "how much
  PostgreSQL integration overhead is still visible locally?"
- `psql_bm25s` is not universally faster than local upstream on every
  workload
- the remaining losses are concentrated on lighter or very high-QPS
  workloads where fixed PostgreSQL overhead dominates

The most decision-useful conclusion is:

- public official target: met on both `ids` and `text[]`
- highest-throughput recommendation today: still `int4[]` plus
  `psql_bm25s_search_ids_result(...)`
- strongest remaining caveat: the public ratios can overstate how far
  ahead the project is, because same-machine local-upstream comparison is
  materially tighter

## Scope And Benchmark Policy

This report separates benchmark material into three classes.

### 1. Canonical

These are the numbers that should be cited for current project status:

- official BEIR subset list from upstream `bm25-benchmarks`
- current `HEAD` on `localhost`
- PostgreSQL 17.9
- query paths: `ids` and `text[]`
- SQL surface: `psql_bm25s_search_ids_result(...)` and
  `psql_bm25s_search_tokens_result(...)`
- top-k: `1000`

This is the strongest current answer to:
"Does the PostgreSQL port meet the public upstream performance target?"

### 2. Diagnostic

These numbers are important for engineering judgment, but they are not
the primary ship criterion:

- full same-machine local-upstream rerun on the official 15-dataset set
- merged local-machine comparison for `ids`, `text[]`, and upstream
- older same-machine `scifact` spot-checks kept only as supporting
  diagnostics
- cross-path observations where `ids` and `text[]` were collected in
  separate long benchmark runs

This is the strongest current answer to:
"How much performance is still left on the table relative to local
upstream and relative to the cheaper `ids` path?"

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

## Canonical Official BEIR Result: `ids`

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

### Official BEIR Table: `ids`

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

### Current Canonical Read: `ids`

`ids` remains the strongest path in the project.

- lower bound: `scifact` at `1.33x`
- next closest rows: `scidocs` at `1.37x`, `fiqa` at `1.54x`
- total canonical build time: about `177.6 seconds`
- total canonical stored index size: about `9.16 GiB`

Largest `ids` build/storage workloads:

- `msmarco`: `2.13 GiB`, `54.7 s`
- `climate-fever`: `1.90 GiB`, `20.3 s`
- `fever`: `1.90 GiB`, `31.0 s`
- `hotpotqa`: `1.11 GiB`, `24.4 s`
- `dbpedia-entity`: `1.07 GiB`, `9.9 s`

## Canonical Official BEIR Result: `text[]`

Method:

- datasets: all 15 official BEIR subsets
- path: `text[]`
- query API: `psql_bm25s_search_tokens_result(...)`
- top-k: `1000`
- benchmark database: local PostgreSQL instance
- warm-cache, single-client function-call benchmark

Current status:

- datasets attempted: `15`
- current valid measurements: `15`
- current benchmark-environment failures: `0`
- current measurements below official target: `0`

### Official BEIR Table: `text[]`

| Dataset | Official QPS | Current text QPS | Ratio | Build ms | Index bytes | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `arguana` | 573.91 | 602.43 | 1.05x | 125.14 | 6,184,960 | pass |
| `climate-fever` | 13.09 | 53.43 | 4.08x | 105,603.47 | 1,938,309,120 | pass |
| `cqadupstack` | 170.91 | 388.60 | 2.27x | 7,359.28 | 237,551,616 | pass |
| `dbpedia-entity` | 13.44 | 117.22 | 8.72x | 22,977.62 | 1,107,836,928 | pass |
| `fever` | 20.19 | 137.58 | 6.81x | 62,807.24 | 1,938,284,544 | pass |
| `fiqa` | 717.78 | 794.43 | 1.11x | 777.59 | 30,695,424 | pass |
| `hotpotqa` | 20.88 | 102.91 | 4.93x | 29,183.01 | 1,144,209,408 | pass |
| `msmarco` | 12.20 | 51.38 | 4.21x | 114,013.69 | 2,147,868,672 | pass |
| `nfcorpus` | 1196.16 | 1834.45 | 1.53x | 85.26 | 3,424,256 | pass |
| `nq` | 41.85 | 198.47 | 4.74x | 26,200.29 | 968,310,784 | pass |
| `quora` | 272.04 | 498.26 | 1.83x | 554.27 | 36,896,768 | pass |
| `scidocs` | 767.05 | 1728.96 | 2.25x | 370.02 | 17,973,248 | pass |
| `scifact` | 1317.12 | 2795.01 | 2.12x | 96.88 | 4,538,368 | pass |
| `trec-covid` | 85.64 | 287.02 | 3.35x | 2,319.58 | 108,158,976 | pass |
| `webis-touche2020` | 60.59 | 157.71 | 2.60x | 8,754.58 | 342,736,896 | pass |

### Current Canonical Read: `text[]`

`text[]` now also passes the public target on the full suite, but the
margin is thinner and the build path is heavier.

- lower bound: `arguana` at `1.05x`
- next closest rows: `fiqa` at `1.11x`, `nfcorpus` at `1.53x`
- median ratio: `2.60x`
- total canonical build time: about `381.2 seconds`
- total canonical stored index size: about `9.35 GiB`

Largest `text[]` build/storage workloads:

- `msmarco`: `2.15 GiB`, `114.0 s`
- `climate-fever`: `1.94 GiB`, `105.6 s`
- `fever`: `1.94 GiB`, `62.8 s`
- `hotpotqa`: `1.14 GiB`, `29.2 s`
- `dbpedia-entity`: `1.11 GiB`, `23.0 s`

This is the main reason `text[]` should now be described as "good
enough and fully benchmarked against the public target", not as the
fastest path in the system.

## Same-Machine Full-Suite Comparison

This is now the primary diagnostic comparison for integration overhead:

- same machine
- same official 15-dataset BEIR subset list
- same top-k (`1000`)
- local upstream rerun, not just the public published table

Reference report:

- `docs/performance/local-machine-comparison-2026-03-21.md`

Summary:

| Path | Datasets >= local upstream | Min ratio vs local upstream | Median ratio | Max ratio |
| --- | ---: | ---: | ---: | ---: |
| `ids` | `8/15` | `0.29x` | `1.88x` | `4.46x` |
| `text[]` | `8/15` | `0.37x` | `1.33x` | `3.66x` |

This replaces the older `scifact` spot-check as the main efficiency
reference, because it covers the whole official suite instead of a
single representative dataset.

The same seven datasets are below local upstream on both PostgreSQL
paths:

- `arguana`
- `fiqa`
- `nfcorpus`
- `scidocs`
- `scifact`
- `trec-covid`
- `webis-touche2020`

The same eight datasets are above local upstream on both PostgreSQL
paths:

- `climate-fever`
- `cqadupstack`
- `dbpedia-entity`
- `fever`
- `hotpotqa`
- `msmarco`
- `nq`
- `quora`

This is a more useful statement than the older spot-check claim:

- public-target success is real and complete
- same-machine local-upstream superiority is workload-dependent
- the remaining cost is still concentrated in PostgreSQL-side query
  integration, especially on lighter workloads

## Benchmark Reliability Note

The final `text[]` canonical set is complete and successful, but one
real harness reliability issue did show up during collection:

- the first `dbpedia-entity` `text[]` full-sweep run hit a transient
  PostgreSQL error:
  `could not read blocks ... Bad address`
- the failing relation was `bench.docs_tokens`, not the serialized BM25
  index relation itself
- the table remained readable afterward
- an isolated manual `CREATE INDEX` rerun succeeded
- a dataset-only rerun also succeeded and produced the final canonical
  row

To make long-running sweeps recoverable, the benchmark harness now:

- reruns failed datasets under `--resume` instead of treating any
  present row as complete
- supports `--retry-failures N`, which resets the affected benchmark DBs
  before retry

This issue should be treated as a benchmark-infrastructure reliability
problem under long macOS runs, not as current evidence of a deterministic
BM25 scoring or storage regression.

## What Performance Claims Are Justified Today

### 1. Public upstream target for the `ids` path

Yes.

This is now a strong claim. The current official localhost-aligned
`ids` run covers all 15 official datasets and all 15 beat the public
upstream baseline.

### 2. Public upstream target for the `text[]` path

Also yes.

This is new. The current official localhost-aligned `text[]` run also
covers all 15 official datasets and all 15 beat the public upstream
baseline.

### 3. Same-machine parity with pure upstream

Not universally.

This is a stricter question than the public official table, and it is
still the right one when deciding whether obvious PostgreSQL wrapper
overhead remains.

Current full-suite answer:

- `ids`: `8/15` datasets at or above local upstream, median `1.88x`, but
  with real losses down to `0.29x`
- `text[]`: `8/15` datasets at or above local upstream, median `1.33x`,
  but with real losses down to `0.37x`

So the project cannot honestly claim blanket same-machine upstream
dominance today.

### 4. Native planner/operator performance

Not yet.

The canonical benchmark still measures the function-call query API. That
is the right surface for current project status, but it is not the same
thing as final planner-driven operator/index-scan performance.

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

1. Canonical `ids` and `text[]` ratio vs official baseline.
   This answers "are we already good enough?" for both supported public
   query paths.

2. Same-machine full-suite comparison vs local upstream.
   This is now the best measure of remaining wrapper overhead.

3. Build bytes and build time on the largest corpora.
   These are the most important numbers for operational planning.

4. API surface used in the benchmark.
   The project should be judged on the result API for current throughput
   claims, not on older SRF-heavy query paths.

## Practical Guidance

If performance is the main concern today:

- prefer `int4[]`
- prefer `psql_bm25s_search_ids_result(...)`
- treat `text[]` as fully benchmarked and acceptable, but still not the
  first choice for maximum throughput
- do not use older SRF-based numbers as current references

If the main requirement is "match or beat the public upstream benchmark
table":

- both `ids` and `text[]` now satisfy that requirement

If the main requirement is "match pure upstream locally on every path":

- neither path does this universally today
- `ids` is the stronger local-efficiency path
- `text[]` is viable, but still carries a more visible integration tax

## Retired Material

The following material is intentionally retired from the main
performance story:

- transitional smoke reports
- synthetic Linux throughput reports as primary performance claims
- old pre-result-API BEIR reports
- old partial official BEIR reruns
- older public-upstream comparison docs that predate the current harness
- old single-dataset `scifact` spot-checks as the main efficiency claim

Those artifacts were useful during iteration, but they are no longer the
best reference for current project status.
