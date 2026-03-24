# V2 Churn Benchmark

Date: 2026-03-24

## Scope

This benchmark measures sustained mixed write churn on the
`v2/index-maintenance` branch using the same local PostgreSQL instance
 and the same `psql_bm25s` build.

Workload:

- 5,000 initial documents
- 6 churn cycles
- each cycle:
  - 50 inserts
  - 50 updates
  - 50 deletes
  - one `VACUUM`
- 100 measured BM25 queries after each cycle
- `int4[]` / `psql_bm25s_search_ids_result(...)`

Compared maintenance modes:

- `docs_auto_eager`
  - exact eager rebuilds at commit
- `docs_auto_threshold_count`
  - `auto_rebuild_threshold = 1000`
- `docs_auto_threshold_tuned`
  - `auto_rebuild_threshold = 1000`
  - `auto_rebuild_delta_bytes = 50000`
  - `auto_rebuild_churn_ratio = 0.05`

Raw data is stored in
[`benchmarks/diagnostics/v2-churn-2026-03-24.json`](/Users/leask/Documents/II/psql_bm25s/benchmarks/diagnostics/v2-churn-2026-03-24.json).

## Summary

| Mode | Median QPS | Min QPS | Max QPS | Avg commit ms | Avg vacuum ms | Final rebuilds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager auto | 17384.87 | 7067.16 | 22304.21 | 12.11 | 22.08 | 13 |
| Threshold count | 11789.28 | 8409.63 | 19941.54 | 2.46 | 9.27 | 2 |
| Threshold tuned | 19066.24 | 9255.44 | 20503.74 | 10.79 | 5.66 | 4 |

## Interpretation

The current tuned deferred policy is the strongest balance in this run.

- `docs_auto_threshold_tuned` kept the highest median query throughput.
- It rebuilt more often than the count-only policy, but far less often
  than eager maintenance.
- Its average vacuum cost was much lower than eager maintenance, and its
  steady-state QPS stayed closer to the best cycles.

The count-only deferred policy is cheaper on writes, but lets the
overlay grow too long.

- `docs_auto_threshold_count` had the lowest average commit cost.
- But it allowed pending state to accumulate for several cycles:
  - cycle 4 state:
    `pending_writes=400, pending_deletes=400, delta_records=800, delta_bytes=49600`
- That reduced median QPS relative to the tuned mode.

Eager maintenance still gives the cleanest state, but pays for it.

- `docs_auto_eager` rebuilt on every cycle and after every vacuum path.
- It kept exactness simple, but average commit and vacuum times were the
  highest.
- Its read throughput was also the least stable in this run.

## Main Finding

The new consolidation controls are doing useful work.

- `auto_rebuild_delta_bytes` and `auto_rebuild_churn_ratio` help prevent
  long-lived deferred state from growing until it drags the query path
  down.
- The tuned mode consolidated every two cycles in this run, which was a
  better balance than either rebuilding constantly or letting the delta
  state grow for five cycles.

That is the current practical takeaway for v2:

- the bounded deferred overlay path is good enough for mixed churn
- consolidation policy matters materially
- a small number of well-chosen rebuilds is better than either extreme

## Next Step

The next useful benchmark work is not another one-off run. It is a
broader matrix:

- larger corpora
- different insert/update/delete ratios
- different threshold and churn-ratio settings
- longer cycle counts

That should tell us whether the current tuned policy is generally good,
or just good for this local workload.
