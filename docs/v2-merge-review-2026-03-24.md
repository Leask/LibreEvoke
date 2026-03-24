# V2 Merge Review

Date: 2026-03-24

## Scope

This report reviews `v2/index-maintenance` against the current local
`main` branch before merge.

Compared revisions:

- `main`: `186aac4`
- `v2/index-maintenance`: `14aebe8`

This review focuses on:

- functional delta
- query-path risk
- write-maintenance improvement
- durability and stability validation
- merge readiness

## Functional Delta

Relative to `main`, the v2 branch adds:

- exact persisted insert overlays
- exact persisted update overlays
- exact vacuum-driven delete tombstones
- bounded deferred maintenance with tuple-count, delta-byte, and
  churn-ratio thresholds
- maintenance introspection:
  - `psql_bm25s_index_maintenance_state(regclass)`
  - `psql_bm25s_index_maintenance_policy(regclass)`
- maintenance recommendation helper:
  - `psql_bm25s_recommend_maintenance_policy(regclass, profile text)`
- restart / crash / local physical-replication smoke coverage
- concurrent heavy-churn stability stress harnesses
- broader policy, long-run, and production-shaped churn benchmarks

This is a real maintenance-engine upgrade, not only benchmark or
documentation work.

## Validation Run

On the v2 branch I revalidated:

- `cmake --build build_tmp`
- `ctest --test-dir build_tmp --output-on-failure`
- `make installcheck PG_CONFIG=/opt/homebrew/opt/postgresql@17/bin/pg_config`
- [`scripts/test_v2_restart_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_restart_smoke.py)
- [`scripts/test_v2_crash_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_crash_smoke.py)
- [`scripts/test_v2_replication_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_replication_smoke.py)
- [`scripts/test_v2_concurrent_stability_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_concurrent_stability_smoke.py)

Broader stability evidence already recorded on the branch also includes:

- concurrent stress:
  - `rounds=2, repeat_count=2`
  - `rounds=3, repeat_count=3`
  - `rounds=5, repeat_count=3`
  - `rounds=6, repeat_count=4`
- cross-skew stress:
  - `heavy_delete_skew,heavy_insert_skew`
  - `heavy_update_skew,heavy_mixed`
- full family soak:
  - `matrix_default_soak`
  - `matrix_cross_skew`
  - `longrun_pair`

## Fair Local Benchmark

I ran one same-script local comparison to avoid mixing branch-specific
benchmark harness changes.

Common shape:

- 5,000 initial docs
- 100 inserts
- 100 updates
- 100 deletes
- 200 queries
- `top_k = 20`

Comparison target:

- `main`: default exact auto-maintain path
- `v2`: exact path with `auto_rebuild_threshold = 0`
- `v2`: deferred path with:
  - `auto_rebuild_threshold = 1000`
  - `auto_rebuild_delta_bytes = 50000`
  - `auto_rebuild_churn_ratio = 0.05`

### Exact Path vs Main

Query QPS:

| Stage | `main` | `v2 exact` | `v2/main` |
|---|---:|---:|---:|
| Before writes | 9825.88 | 8421.66 | 0.86x |
| After insert | 5199.91 | 8222.91 | 1.58x |
| After update | 8672.46 | 9322.49 | 1.08x |
| After delete + vacuum | 11218.10 | 9686.93 | 0.86x |

Write / maintenance cost:

| Cost | `main` | `v2 exact` | `v2/main` |
|---|---:|---:|---:|
| Insert commit | 1112.49 ms | 15.67 ms | 0.01x |
| Update commit | 904.22 ms | 15.66 ms | 0.02x |
| Delete commit | 0.95 ms | 0.82 ms | 0.87x |
| Vacuum | 25.17 ms | 26.34 ms | 1.05x |

Interpretation:

- exact-mode read throughput stayed in the same general class
- steady-state read QPS was not uniformly better than `main`
- but write amplification improved by roughly two orders of magnitude
  for insert and update commit cost in this review workload

### Deferred V2 Path

Deferred-path QPS:

- before writes: `10634.81`
- after insert: `9273.95`
- after update: `8939.21`
- after delete + vacuum: `10395.55`

Deferred write / maintenance cost:

- insert commit: `2.85 ms`
- update commit: `3.26 ms`
- delete commit: `1.15 ms`
- vacuum: `21.32 ms`

Deferred state stayed exact and introspectable:

- after insert:
  - `pending_writes=100`
  - `delta_records=100`
- after update:
  - `pending_writes=200`
  - `delta_records=200`
- after delete + vacuum:
  - rebuilt to clean state

## Stability Assessment

The branch looks strong enough for merge on stability.

Important nuance:

- an earlier intermittent metapage concern was real enough to justify
  hardening and stress coverage
- the current branch now has maintenance-writer serialization and much
  broader stress evidence
- one later failure class was traced to benchmark-harness DB-name
  collisions, not a new engine corruption

I did not find an active unresolved stability blocker in the current
branch state.

## Merge Readiness

I also ran a merge precheck in a temporary `main` worktree:

- `git merge --no-commit --no-ff v2/index-maintenance`

Result:

- merge applied cleanly
- no conflict was encountered

## Recommendation

Recommendation: merge-ready with one explicit caveat.

Why merge-ready:

- functionality is materially better than `main`
- write-maintenance cost is dramatically improved
- durability / replication / restart validation exists
- stability coverage is much stronger than on `main`
- merge is clean

Caveat:

- the current exact-path read benchmark does not show a uniform read-QPS
  win over `main`
- instead, read performance is workload-sensitive and in the same
  general class, while write behavior is much better
- after merge, query-path benchmarks should continue to stay under
  watch when maintenance-path changes are made

This is not a blocker. It is the right caution for future follow-up
work, not a reason to hold the merge itself.
