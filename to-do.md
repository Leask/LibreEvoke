# Query-First Eventual Maintenance TODO

This document turns the current bounded fast-overlay discussion into an
implementation plan.

Implementation status on `codex/query-first-eventual-maintenance`:

- opt-in `query_first_eventual` policy plumbing is implemented;
- stale query fallback is gated behind `maintenance_mode` and
  `stale_queries`;
- bounded overlay record/byte/time budgets are implemented for text-like
  inline overlays, with record/byte budgets also gating int4 overlay loads;
- unchanged-key update delta skipping is implemented behind
  `unchanged_update_delta = 'skip'`;
- `foreground_rebuild = false` prevents foreground writer/query rebuilds
  under the stale-tolerant policy;
- `psql_bm25s_maintain_index(regclass)` provides an explicit convergence
  entry point;
- local regression and repeated `trec-covid` medium benchmarks were run at
  each implementation stage.

## Goal

Support large knowledge-base ingest and backfill workloads where query
latency and write throughput matter more than immediate real-time BM25
freshness.

The target behavior is:

- foreground writes stay cheap and do not run full index rebuilds;
- foreground queries stay fast and do not wait on active writer
  maintenance locks;
- query results may be temporarily stale only when the index explicitly
  opts into the new policy;
- committed maintenance debt is eventually reconciled into a correct base
  index;
- interruption during maintenance is safe: a crash, shutdown, or canceled
  maintenance job must not corrupt table data or the BM25 index structure.

## Non-Goals

- Do not change the default strong/exact maintenance behavior.
- Do not make existing eager or exact deferred policies silently stale.
- Do not hide query staleness for callers that selected exact behavior.
- Do not put heavyweight rebuild work back into normal query execution.
- Do not rely on one specific scheduler implementation in the core design.

## Compatibility Contract

The new behavior must be opt-in. Existing indexes keep their current
semantics unless a new policy or reloption is explicitly set.

Required compatibility rules:

- `auto_rebuild_threshold = 0` and equivalent eager policies keep exact
  query-first behavior as today.
- Existing deferred policies keep their current semantics unless migrated
  to the new eventual policy.
- Existing SQL functions and operators keep their output shape.
- Existing benchmark paths using `auto_maintain = false` must remain
  performance-neutral.
- Existing index storage remains readable; any new metadata must be
  additive and versioned.

Candidate policy shape:

```sql
WITH (
    auto_maintain = true,
    maintenance_mode = 'query_first_eventual',
    stale_queries = true,
    unchanged_update_delta = 'skip',
    foreground_rebuild = false,
    query_overlay_max_records = 50000,
    query_overlay_max_bytes = 16777216,
    query_overlay_timeout_ms = 25
)
```

Names are placeholders. Final naming should match PostgreSQL reloption
style and the current `auto_rebuild_*` vocabulary.

## Layer 1: Query-First Safety

Purpose: queries should not block behind active writer maintenance.

Current V1 state:

- `psql_bm25s_am_wait_for_pending_maintenance()` can avoid blocking when
  another transaction owns the maintenance pin.
- text-like helper search paths can fall back to base-only when writer
  state is unstable.
- PubMed title query under a held abstract writer no longer waits for the
  writer transaction to finish.

TODO:

- [ ] Formalize this as a policy-gated behavior, not an unconditional
      semantic change for all exact policies.
- [ ] Expose an internal enum for maintenance mode instead of scattering
      boolean checks.
- [ ] Add a clear query decision matrix:
      exact mode waits or rebuilds according to existing semantics;
      eventual mode returns base-only when maintenance state is unstable.
- [ ] Ensure all main helper paths have the same lock behavior:
      `psql_bm25s_search_tokens_result(...)`,
      `psql_bm25s_search_query_result(...)`,
      `psql_bm25s_query_hits(...)`, and prepared-query wrappers.
- [ ] Decide whether raw operator index scans should expose the same
      eventual behavior or remain exact-only until a later version.
- [ ] Add test coverage for active writer + query on:
      `text[]`, scalar `text`, scalar `varchar`, and fused multi-column
      text-like indexes.

Correctness requirement:

- In exact policies, no stale fallback is allowed unless that was already
  the existing behavior.
- In eventual policies, stale fallback must be intentional and bounded.

## Layer 2: Bounded Overlay

Purpose: committed delta should be queryable without rebuilding the full
index, but query cost must stay bounded.

Current V1 state:

- text-like delta can be queried by building a small delta-only index and
  merging top-k results with the base result.
- `int4[]` currently keeps the old exact full-overlay path.
- query-side hard budgets are not yet configurable.

TODO:

- [ ] Add reloptions for query-side overlay budgets:
      `query_overlay_max_records`,
      `query_overlay_max_bytes`, and optionally
      `query_overlay_timeout_ms`.
- [ ] When committed delta is within budget, use bounded overlay.
- [ ] When committed delta exceeds budget under eventual policy, return
      base-only and mark the index as needing background refresh.
- [ ] Keep exact policies exact: if exact mode cannot use bounded overlay
      safely, it may keep the current rebuild/wait behavior.
- [ ] Extend bounded overlay to scalar `text` and `varchar` through the
      same tokenizer path used at build time.
- [ ] Evaluate whether `int4[]` should get a bounded delta path or remain
      exact full-overlay in this release.
- [ ] Add explicit instrumentation for query decisions:
      base-only, bounded-overlay, exact-overlay, rebuild-triggered,
      stale-budget-exceeded.
- [ ] Add SQL-visible maintenance state fields or helper output only if it
      does not break existing result formats.

Correctness requirement:

- Eventual policy may return stale results only when overlay budget is
  exceeded or writer state is unstable.
- A successful background refresh must reconcile all committed delta into
  the base index.

## Layer 3: Silent Convergence

Purpose: maintenance debt should converge without making foreground
queries or writes pay full rebuild cost.

Current state:

- The extension can refresh/rebuild indexes.
- Current automatic maintenance can still be tied to foreground writer or
  reader paths.
- There is no dedicated background maintenance runner in the extension.

TODO:

- [ ] Separate foreground debt recording from foreground rebuild.
- [ ] Add policy support for `foreground_rebuild = false`.
- [ ] Record committed maintenance debt durably in index metadata.
- [ ] Provide a maintenance function that can be called by a scheduler:
      `psql_bm25s_maintain_index(index regclass, budget ...)`.
- [ ] Provide a database-wide helper:
      `psql_bm25s_maintain_due_indexes(...)`.
- [ ] Make the scheduler optional:
      pg_cron, systemd timer, application cron, or future background
      worker can call the same SQL helper.
- [ ] Ensure maintenance work uses transactional staging:
      build replacement payload first, then atomically swap metadata/pages.
- [ ] Ensure aborted or interrupted maintenance leaves either:
      the previous valid base index plus debt, or the new valid base index;
      never a half-swapped index.
- [ ] Add stale/debt state transitions:
      `clean`, `debt_pending`, `maintenance_running`,
      `maintenance_failed_retryable`.
- [ ] Add retry behavior that avoids tight failure loops.

Crash-safety requirement:

- A crash during maintenance must not corrupt heap data.
- A crash during maintenance must not make the BM25 index unreadable.
- After restart, the index must either be queryable in stale/base mode or
  marked as requiring rebuild.
- Any temporary pages/files used for rebuild must be discoverable and
  safely discardable or reusable.

## Unchanged-Key Update Policy

Purpose: avoid making unrelated column updates expensive for BM25 indexes.

Problem:

PostgreSQL may call `aminsert()` even when `indexUnchanged = true`.
For large knowledge-base backfills, a title BM25 index should not copy and
delta-index title text just because `abstract` or `introduction` changed.

TODO:

- [ ] Add opt-in policy for unchanged-key updates:
      `unchanged_update_delta = 'skip'`.
- [ ] Under this policy, if `indexUnchanged = true`, do not write a full
      delta record.
- [ ] Record lightweight refresh debt instead.
- [ ] Ensure exact policies keep the existing behavior.
- [ ] Verify MVCC visibility implications:
      old TID may become invisible before refresh, so eventual policy may
      miss the updated row until background convergence.
- [ ] Document this as stale-but-safe behavior.
- [ ] Add tests where a non-indexed column update creates no full delta in
      eventual mode.
- [ ] Add tests proving a later maintenance pass restores exact results.

Acceptable behavior:

- Eventual mode may temporarily omit rows whose indexed value is unchanged
  but whose heap TID changed.
- Eventual mode must not return wrong heap data for a visible TID.
- Exact mode must not silently adopt this relaxed behavior.

## Benchmark Plan

Every implementation step must be gated by benchmark comparison against
`main` or the previous accepted step.

Primary benchmark path:

- Use `scripts/benchmark_pg18_matrix.py`.
- Use `psql_bm25s_ids` and `psql_bm25s_text`.
- Use `top_k = 1000`.
- Use `auto_maintain = false` benchmark indexes for baseline regression
  protection.

Datasets:

- default medium dataset: `trec-covid`
  - 171,332 docs
  - 50 queries
  - larger than `fiqa` in corpus size, still quick enough locally
- secondary stability dataset: `fiqa`
  - 57,638 docs
  - 6,648 queries
  - better query-count stability
- optional larger validation: `webis-touche2020`
  - 382,545 docs
  - 49 queries

Minimum benchmark gate per implementation step:

- [ ] run one warmup and at least five measured repeats on `fiqa`;
- [ ] run at least three measured repeats on `trec-covid`;
- [ ] compare mean and median for:
      `build_ms`, `avg_ms`, `p50_ms`, `p95_ms`, and `qps`;
- [ ] no unexplained regression above 3% on clean benchmark query paths;
- [ ] no persistent build regression above 5% without explicit review;
- [ ] store raw JSON outputs under `/tmp` or `docs/performance/data/raw`
      if the result will support a PR claim.

Eventual-policy benchmark path:

- [ ] create a write-heavy benchmark with large non-indexed-column updates.
- [ ] compare exact/eager policy versus query-first eventual policy.
- [ ] measure writer elapsed time, query p50/p95/p99, timeout count,
      pending delta records, pending bytes, and refresh time.
- [ ] include a crash/interruption simulation:
      terminate maintenance midway, restart PostgreSQL, verify queryability,
      then rerun maintenance.

## Suggested Implementation Sequence

### Step 0: Baseline

- [ ] Capture clean `main` benchmark on `fiqa` and `trec-covid`.
- [ ] Capture current V1 branch benchmark on the same datasets.
- [ ] Record the results before further changes.

### Step 1: Policy Plumbing

- [ ] Add reloptions and internal maintenance-mode enum.
- [ ] Keep all existing policies mapped to current behavior.
- [ ] Add SQL describe function output for policy state if useful.
- [ ] Regression tests: option parsing and compatibility.
- [ ] Benchmark gate: clean benchmark must stay neutral.

### Step 2: Query-First Safety Gate

- [ ] Restrict stale fallback to eventual policy.
- [ ] Keep exact policies exact.
- [ ] Add active-writer concurrency tests for eventual mode.
- [ ] Benchmark gate: clean benchmark must stay neutral.

### Step 3: Query Overlay Budgets

- [ ] Add configurable query overlay budgets.
- [ ] Add base-only fallback when budget is exceeded in eventual mode.
- [ ] Add decision instrumentation.
- [ ] Benchmark gate: clean benchmark must stay neutral; pending-delta
      benchmark must avoid timeout.

### Step 4: Unchanged-Key Skip Delta

- [ ] Implement `indexUnchanged` skip behavior only for eventual policy.
- [ ] Record lightweight debt.
- [ ] Add tests for non-indexed-column bulk update.
- [ ] Benchmark gate: write-heavy benchmark should improve materially;
      clean benchmark must stay neutral.

### Step 5: Maintenance Helper

- [ ] Implement `psql_bm25s_maintain_index(...)`.
- [ ] Add budgeted maintenance runs.
- [ ] Add resumable or retryable state transitions.
- [ ] Test cancellation and retry.
- [ ] Benchmark gate: maintenance converges without foreground query/write
      stalls.

### Step 6: Crash/Interruption Safety

- [ ] Add test harness for maintenance interruption.
- [ ] Kill backend during maintenance.
- [ ] Restart PostgreSQL.
- [ ] Verify index remains readable or clearly marked for rebuild.
- [ ] Verify rerun maintenance restores clean state.

### Step 7: Documentation

- [ ] Document exact policy versus eventual policy.
- [ ] Document staleness semantics.
- [ ] Document operational scheduler examples.
- [ ] Document recommended settings for large RAG/AI knowledge bases.
- [ ] Document how to monitor pending debt and refresh failures.

## Open Design Questions

- Should exact deferred policy keep full-overlay exactness, or should it
  be split into `deferred_exact` and `query_first_eventual`?
- Should bounded overlay use delta-local BM25 scoring, approximate global
  scoring, or exact merged scoring under a larger budget?
- Should stale query decisions be visible to SQL callers through optional
  metadata, logs, or a debug function?
- Should background maintenance live inside the extension eventually, or
  remain an external scheduler contract for operational simplicity?
- How aggressive should `unchanged_update_delta = 'skip'` be for HOT versus
  non-HOT updates?
- Should rollback-generated maintenance debt be prevented at source or
  treated as harmless debt that later refresh clears?

## Current Status Snapshot

As of the bounded fast-overlay V1 branch:

- branch: `codex/bounded-fast-overlay`
- commit: `58e31e5 Add bounded fast overlay for text deltas`
- verified:
  - local regression passed;
  - local bounded fast-overlay concurrency smoke passed;
  - `elm` PubMed title query with pending delta returned without timeout;
  - `elm` title query during held abstract writer returned without waiting
    for the writer transaction;
  - clean `fiqa` benchmark showed no query regression on the primary
    benchmark paths.

Remaining gap:

- V1 improves query safety but does not yet implement the full opt-in
  query-first eventual maintenance policy described above.
