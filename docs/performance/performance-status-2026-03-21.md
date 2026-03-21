# psql_bm25s Performance Status

Date: 2026-03-21

Commit under test:

- `92f4d7c`

Canonical raw data:

- `benchmarks/canonical/official-beir-ids-current-2026-03-21.json`
- `benchmarks/diagnostics/scifact-ids-spotcheck-2026-03-21.json`
- `benchmarks/diagnostics/scifact-text-spotcheck-2026-03-21.json`
- `benchmarks/diagnostics/scifact-upstream-spotcheck-2026-03-21.json`

Archived reference data:

- `benchmarks/archive/official-beir-ids-legacy-2026-03-20.json`

## Executive Summary

This project now has one clear performance story.

The canonical benchmark is the official upstream-aligned BEIR suite on
`localhost`, using the current `psql_bm25s` build, the `ids` query
path, and the lower-overhead `psql_bm25s_search_ids_result(...)` API.
That run attempted all 15 official BEIR subsets. 14 datasets produced
valid current measurements, and all 14 exceeded the upstream public
reference throughput. The current measured range is:

- minimum ratio vs official public baseline: `1.33x`
- median ratio vs official public baseline: `2.62x`
- maximum ratio vs official public baseline: `17.69x`

One dataset, `fever`, did not fail for scoring or throughput reasons.
Its benchmark database was left in an invalid local PostgreSQL state
from an interrupted run, and the current rerun could not reconnect to
that database. The last successful archived full-suite run measured
`fever` at `121.60 QPS`, or `6.02x` the official public baseline.

The representative same-machine spot-check on BEIR `scifact` shows what
the remaining PostgreSQL integration cost looks like today:

- local upstream `bm25s`: `3179.18 QPS`
- local `psql_bm25s ids`: `3249.22 QPS`
- local `psql_bm25s text`: `2905.68 QPS`

That means the `ids` path is effectively at local upstream parity on
this workload, while the `text[]` path is still somewhat below local
upstream but remains above the public official reference.

The short practical read is:

- `int4[]` plus `psql_bm25s_search_ids_result(...)` already meets the
  public upstream target comfortably
- `text[]` looks usable and competitive on representative data, but it
  does not yet have a full 15-dataset official rerun
- the remaining meaningful overhead is PostgreSQL integration overhead,
  not BM25 scoring math

## Scope And Benchmark Policy

This report separates benchmark material into three classes.

### 1. Canonical

These numbers are the ones that should be cited for current project
status:

- official BEIR subset list from upstream `bm25-benchmarks`
- current `HEAD` on `localhost`
- PostgreSQL 17.9
- query path: `ids`
- SQL surface: `psql_bm25s_search_ids_result(...)`
- top-k: `1000`

This is the strongest current answer to the question:
"Does the PostgreSQL port meet the upstream public performance target?"

### 2. Diagnostic

These numbers are useful for explanation, but they are not the primary
ship decision metric:

- same-machine `scifact` spot-checks
- `text[]` spot-checks
- local upstream reruns

These are the strongest current answer to:
"How much performance is left on the table relative to pure upstream?"

### 3. Archived

Archived data is kept only when it still provides context:

- last successful full official sweep before the current harness rewrite
- historical fallback for the current `fever` benchmark-db failure

Old smoke runs, partial reruns, transitional synthetic reports, and
obsolete pre-result-API reports are intentionally removed from the main
documentation path.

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
- large gaps vs upstream public README numbers are often dominated by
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
- current valid measurements: `14`
- current benchmark-environment failures: `1`
- current valid measurements below official target: `0`

### Official BEIR Table

| Dataset | Official QPS | Current ids QPS | Ratio | Build ms | Index bytes | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `arguana` | 573.91 | 1115.73 | 1.94x | 74.69 | 5,947,392 | pass |
| `climate-fever` | 13.09 | 85.18 | 6.51x | 20,293.11 | 1,899,151,360 | pass |
| `cqadupstack` | 170.91 | 518.05 | 3.03x | 2,423.12 | 226,123,776 | pass |
| `dbpedia-entity` | 13.44 | 237.78 | 17.69x | 9,894.59 | 1,072,111,616 | pass |
| `fever` | 20.19 | current rerun invalid | n/a | n/a | n/a | benchmark-db failure |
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

Useful summary points:

- current measured lower bound is `scifact` at `1.33x`
- next two lowest measured ratios are `scidocs` at `1.37x` and `fiqa`
  at `1.54x`
- the largest corpora are also comfortably above target:
  - `msmarco`: `8.26x`
  - `climate-fever`: `6.51x`
  - `hotpotqa`: `5.58x`
  - `nq`: `5.24x`

The build/storage cost is also now clear enough to be useful:

- the 14 currently valid canonical datasets sum to about `7.94 GiB` of
  index storage
- the 14 currently valid canonical index builds sum to about
  `146.5 seconds`
- the dominant build/storage workloads are `msmarco`,
  `climate-fever`, `hotpotqa`, `nq`, and `dbpedia-entity`

### `fever` Status

The current `fever` row is not missing because of a performance problem.
It is missing because a previous interrupted local run left
`psql_bm25s_official_fever` in an invalid PostgreSQL database state.
The current rerun therefore failed before a valid measurement could be
collected.

Last successful archived full-suite measurement:

- source:
  `benchmarks/archive/official-beir-ids-legacy-2026-03-20.json`
- `fever` ids QPS: `121.60`
- ratio vs official public baseline: `6.02x`

This archived row should not be mixed into the current canonical
aggregate statistics, but it is useful evidence that the current issue
is an environment hygiene problem, not a known `fever` retrieval
regression.

## Same-Machine `scifact` Spot-Check

This is the most useful diagnostic comparison for the current project:

- same machine
- same dataset
- same top-k (`1000`)
- current `HEAD`
- current lower-overhead result API

Because the three spot-checks were collected in separate runs, they are
best read as representative, not bit-for-bit synchronized.

| Path | Build ms | Avg ms | P50 ms | P95 ms | QPS | Vs official | Vs local upstream |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| upstream `bm25s` | 206.02 | n/a | n/a | n/a | 3179.18 | 2.41x | 1.00x |
| `psql_bm25s ids` | 64.57 | 0.3078 | 0.3007 | 0.3696 | 3249.22 | 2.47x | 1.02x |
| `psql_bm25s text` | 101.31 | 0.3442 | 0.3214 | 0.3982 | 2905.68 | 2.21x | 0.91x |

What this means:

- the `ids` path is effectively at local upstream parity on this
  workload
- the `text[]` path is no longer far behind, but it still pays a real
  PostgreSQL/text-handling tax
- the public upstream baseline remains much lower than all local
  measurements, which is why "vs official" alone is not enough to
  understand integration overhead

## Current Performance Status

### If the question is "Does it meet the upstream public target?"

For the `ids` path, yes.

On the current canonical run, every successful official-dataset
measurement is above the upstream public baseline, and the current lower
bound is still `1.33x`.

### If the question is "Is it close to pure upstream on the same machine?"

For the `ids` path, mostly yes on the representative `scifact`
spot-check.

For the `text[]` path, almost, but not completely.

This is a much stricter test than the public official table, and it is
the right test to use when deciding whether the PostgreSQL wrapper is
still leaving obvious performance on the floor.

### If the question is "Is the whole project done?"

Not yet.

What is good enough already:

- official upstream-aligned `ids` path performance
- storage format and cache design
- query path after moving to backend-local cache and result API

What is still incomplete:

- full official 15-dataset `text[]` rerun
- clean rerun of `fever` in the corrected harness
- planner/operator integration instead of function-call-only search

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
   collected the final form of "native SQL operator" performance.

6. Build-path SQL overhead.
   Comparing PostgreSQL index build to upstream in-memory build is not a
   pure algorithm comparison, because the PostgreSQL side includes table
   storage and index relation work.

## Practical Guidance

If performance is the main concern today:

- prefer `int4[]`
- prefer `psql_bm25s_search_ids_result(...)`
- treat `text[]` as acceptable but still more overhead-sensitive
- do not use old SRF-based benchmark numbers as canonical references

If the main requirement is "public benchmark target":

- current `ids` performance is already good enough

If the main requirement is "parity with pure upstream on every path":

- `ids` is close enough to treat as largely solved on representative
  data
- `text[]` still deserves one more full official-suite pass and possibly
  additional hot-path trimming

## Retired Material

The following material is intentionally retired from the main
performance story:

- transitional smoke reports
- synthetic Linux throughput report as a primary performance claim
- old pre-result-API BEIR `scifact` report
- old partial official BEIR reruns
- old public-upstream comparison docs that predate the current harness

Those artifacts were useful during iteration, but they are no longer the
best reference for project status.
