# Index Maintenance TODO

This file tracks the short-term closeout for the
`codex/query-first-eventual-maintenance` branch. It no longer lists the original
brainstorming plan as open work; completed items are separated from the
remaining acceptance gates.

## Short-Term Target

Ship an opt-in maintenance policy for large knowledge-base workloads where:

- foreground queries do not wait behind active writer maintenance;
- foreground writes do not trigger full BM25 rebuilds;
- stale query results are allowed only for explicitly opted-in indexes;
- committed maintenance debt eventually converges into a correct base index;
- canceled maintenance before the final swap leaves a readable old index plus
  retryable debt;
- background convergence can be self-triggered without requiring pg_cron when
  an opted-in workload still has write or query traffic.

This target is the staged-maintenance V2 design. The larger generationed
shadow-payload design is future work, documented in
[Online Maintenance Future Plan](docs/online-maintenance-future-plan.md).
That future design is the path to crash-boring publish semantics during every
phase of the final swap.

## Completed Milestones

- [x] Add opt-in `consistency = 'eventual'`.
- [x] Gate stale query fallback behind the explicit eventual consistency
      setting.
- [x] Add internal consistency plumbing.
- [x] Keep default realtime/eager behavior unchanged.
- [x] Make `consistency = 'eventual'` keep foreground queries and writers from
      doing long rebuild work.
- [x] Make eventual consistency skip full delta payloads for
      non-indexed-column backfills where PostgreSQL reports
      `indexUnchanged = true`.
- [x] Record lightweight durable maintenance debt when unchanged-key delta is
      skipped.
- [x] Add query overlay budgets:
      `query_overlay_max_records`, `query_overlay_max_bytes`, and
      `query_overlay_timeout_ms`.
- [x] Use bounded text-like overlays when committed delta stays within budget.
- [x] Return base-only results under eventual policy when writer state is
      unstable or overlay budget is exceeded.
- [x] Preserve realtime behavior for non-eventual policies.
- [x] Add explicit convergence:
      `psql_bm25s_maintain_index(regclass)`.
- [x] Add non-blocking scheduler primitive:
      `psql_bm25s_try_maintain_index(regclass)`.
- [x] Add database-wide scheduler helper:
      `psql_bm25s_maintain_due_indexes(max_indexes integer DEFAULT 1)`.
- [x] Implement staged online-ish rebuild for query-first eventual indexes.
- [x] Use a short non-blocking final swap lock.
- [x] Return retryable no-op results for lock-busy and non-tail-compatible
      concurrent-change cases.
- [x] Preserve append-only delta tails created during staging so sustained
      writes do not force every staged rebuild to be discarded.
- [x] Document the operational policy in
      [Index Policy](docs/index_policy.md).
- [x] Document the larger future online-maintenance design in
      [Online Maintenance Future Plan](docs/online-maintenance-future-plan.md).

## Current Milestone: Self-Triggered Background Maintenance

The next short-term improvement is a no-pg_cron convergence path for the
query-first eventual policy.

Design constraints:

- keep realtime/default indexes unchanged;
- derive self-triggered background work from `consistency = 'eventual'`;
- never make foreground queries or writes wait for the worker;
- wake the worker from committed write/VACUUM debt only after transaction
  commit, so the worker never rebuilds from an uncommitted heap snapshot;
- allow query traffic to wake the worker when it observes pending maintenance
  debt, so an index can converge even if no new writes arrive;
- keep worker execution bounded, non-blocking, and retryable;
- tolerate duplicate worker launches by using the existing short-lock
  `try_maintain` path and per-backend cooldown;
- leave pg_cron and external schedulers as optional production tools, not hard
  dependencies.

Planned implementation steps:

- [x] Add reloptions for self-triggered background maintenance limits:
      `maintenance_worker_cooldown_ms` and
      `maintenance_worker_max_indexes`.
- [x] Add a dynamic background worker entry point that connects back to the
      current database and runs bounded due-index maintenance with existing
      online/staged primitives.
- [x] Add write/VACUUM commit-time wakeups for opted-in query-first eventual
      indexes.
- [x] Add query-path wakeups when a query observes committed pending debt,
      including the stale/base-result fallback case.
- [x] Add regression coverage for reloption parsing and policy reporting.
- [x] Add a local smoke script that proves query-triggered background
      maintenance converges an index after writes stop.
- [x] Batch skipped unchanged-key update debt until commit so large backfills
      do not pay one metapage/WAL update per row.
- [x] Run build, install, installcheck, the new smoke, and a medium benchmark
      gate before treating the milestone as complete.

## Short-Term Acceptance Gates

The branch should be considered short-term complete when these gates are true:

- [x] `make -j8` passes with PostgreSQL 18.
- [x] `make install` passes with PostgreSQL 18.
- [x] `make installcheck` passes.
- [x] Upgrade SQL exposes the new functions and reloptions.
- [x] Regression tests cover option parsing, maintenance helpers, and
      no-pending/no-tail helper behavior.
- [x] Local tail/convergence smoke proves query-first eventual maintenance
      remains retryable when explicit maintenance races the self-triggered
      worker.
- [x] Dedicated tail/convergence smoke script is checked in and runnable.
- [ ] Low-load clean benchmark confirms no stable regression on
      `psql_bm25s_ids` and `psql_bm25s_text`.
- [x] New query-first automatic-maintenance benchmark confirms the intended
      operational win under non-indexed-column backfill pressure. This is not
      the older auto-rebuild threshold tuning matrix; it specifically validates
      the new opt-in combination:
      `consistency = 'eventual'`, bounded stale query behavior, and explicit or
      scheduled convergence. The current measured path validates no-pg_cron
      self-triggered convergence.
- [x] Write-heavy eventual-policy benchmark script is checked in and runnable.
- [x] Dedicated staged-maintenance cancellation smoke is checked in and runnable.

## Current Verification Status

Verified locally on PostgreSQL 18:

- build passed;
- install passed;
- `installcheck` passed;
- self-triggered background maintenance smoke passed and converged committed
  debt without an explicit pg_cron call;
- `scripts/test_query_first_eventual_tail_smoke.py` passed with 250k documents:
  concurrent inserts remained searchable, and retryable maintenance converged
  the index to a clean state even when a self-triggered worker raced the
  explicit maintenance call;
- `scripts/test_query_first_eventual_cancel_smoke.py` passed with 250k
  documents: terminating the maintenance backend before the final swap left the
  old index readable with retryable debt, then a second maintenance pass
  converged the index to a clean state;
- `scripts/benchmark_query_first_eventual_backfill.py` completed the measured
  100k-document / 20k-update no-pg_cron validation:
  query-first eventual writer `120.89 ms`, eager writer `172.26 ms`,
  query-first eventual query p95 `0.93 ms`, p99 `2.11 ms`,
  `0` timeouts, `0` errors, and background convergence `257.80 ms`;
- skipped unchanged-key update debt is now transaction-batched before commit,
  avoiding the previous per-row metapage/WAL update cost;
- the report is recorded in
  [Query-First Eventual Background Maintenance Report](docs/performance/reports/query-first-eventual-background-maintenance.md).

Benchmark caveat:

- the first three current `trec-covid` clean benchmark runs were stable against
  `/tmp/psql_bm25s_eventual_bench/online_v2_trec`:
  `ids` avg latency `-1.30%`, qps `+1.57%`; `text` avg latency `-2.86%`,
  qps `+2.82%`;
- a fourth clean run after the final write-path batching patch had p95 outliers
  while Syncthing and other desktop processes were active;
- the final batching patch only changes the eventual-consistency
  unchanged-update write path, but a low-load five-run clean benchmark remains
  the right release-quality confirmation.

## Remaining Short-Term Work

### 1. Low-load benchmark confirmation

When the machine is idle enough for benchmark conclusions:

- target load: preferably below `3` on this 24-core machine;
- pause heavy sync, backup, browser, and agent workloads if possible;
- run at least five measured `trec-covid` repeats for:
  `psql_bm25s_ids` and `psql_bm25s_text`;
- compare against `/tmp/psql_bm25s_eventual_bench/online_v2_trec`;
- require no unexplained query regression above `3%`;
- require no persistent build regression above `5%` without explicit review.

### 2. Query-first automatic-maintenance benchmark

Use `scripts/benchmark_query_first_eventual_backfill.py` to measure the actual
production target:

- large updates to non-indexed columns;
- concurrent BM25 queries against the indexed column;
- old realtime/eager automatic maintenance versus the new query-first automatic
  maintenance policy;
- writer elapsed time;
- query p50, p95, p99, and timeout count;
- pending writes/deletes, delta records, delta bytes;
- maintenance convergence time.

This benchmark is more important for the feature's value than the clean
`consistency = 'manual'` retrieval benchmark, but it does not replace the clean
benchmark regression gate.

This is distinct from the older policy/reloption tuning benchmarks such as
`benchmark_v2_policy_matrix.py`, which compare eager and deferred rebuild
threshold parameters. The new script validates the full query-first eventual
maintenance path for PubMed-like backfills where the indexed title column is not
changed.

Status: completed for the self-triggered background-maintenance milestone with
100k documents and 20k non-indexed-column updates. Re-run it for release notes
if the write path, staged maintenance path, or background-worker scheduling
changes again.

### 3. Cancellation and interruption smoke

Add and run a focused staged-maintenance interruption check:

- [x] start staged maintenance on a large enough local table;
- [x] terminate the maintenance backend before final swap;
- [x] verify the old base index remains readable;
- [x] verify maintenance debt remains retryable;
- [x] rerun maintenance and verify convergence.

The existing restart/crash smoke validates persisted mutable state. The focused
cancellation smoke targets the staged online-ish maintenance path.

## Deferred Near-Term Enhancements

These are useful but not required for the short-term feature closeout:

- add per-run budget parameters to `psql_bm25s_maintain_due_indexes(...)`
  beyond `max_indexes`;
- add SQL-visible query-decision instrumentation:
  base-only, bounded-overlay, exact-overlay, rebuild-triggered,
  stale-budget-exceeded;
- expand active-writer tests across `text[]`, scalar `text`, scalar `varchar`,
  and fused multi-column text-like indexes;
- decide whether raw operator index scans should expose the same eventual
  behavior or remain exact-only until a later version;
- split exact deferred policy into a named `deferred_exact` mode if the current
  policy vocabulary becomes ambiguous.

## Future Storage Work

Generationed shadow-payload maintenance is intentionally not part of this
short-term branch. It likely requires:

- active and building generation metadata;
- generation-tagged pages;
- a short metadata publish step;
- old-generation garbage collection;
- reader lifetime or epoch rules;
- crash/restart validation for abandoned shadow generations.

Continue from
[Online Maintenance Future Plan](docs/online-maintenance-future-plan.md) when
starting that storage-format iteration.
