# Index Maintenance Remaining Work

This file tracks only the remaining work for the
`codex/query-first-eventual-maintenance` branch. Completed design history,
implementation notes, and validation details have been moved into the main
documentation:

- [Index Policy](docs/index_policy.md)
- [Testing and Validation](docs/testing-and-validation.md)
- [Online Maintenance Future Plan](docs/online-maintenance-future-plan.md)
- [Query-First Eventual Background Maintenance Report](docs/performance/reports/query-first-eventual-background-maintenance.md)

## Open Short-Term Gate

Remaining count: 0.

- [x] Same-machine benchmark confirmation.

  Completed on 2026-04-11 with a same-machine `origin/main` versus
  `codex/query-first-eventual-maintenance` FIQA A/B run for the two primary
  benchmark paths: `psql_bm25s_ids` and `psql_bm25s_text`.

  Result summary:

  - `psql_bm25s_ids`: branch QPS was `+1.63%` versus main, build time was
    `-18.24%`, and index bytes matched exactly.
  - `psql_bm25s_text`: branch QPS was `+2.46%` versus main, build time was
    `-10.85%`, and index bytes matched exactly.
  - Query-first eventual backfill was also benchmarked with `50,000` docs and
    `5,000` non-indexed-column updates. `eventual` had no query errors or
    timeouts and converged through background maintenance.

  Raw local outputs:

  - `/tmp/psql_bm25s_fiqa_main_benchmark.json`
  - `/tmp/psql_bm25s_fiqa_branch_rerun_benchmark.json`
  - `/tmp/psql_bm25s_eventual_backfill_branch_benchmark.json`

## Deferred Enhancements

Remaining count: 5.

- [ ] Add per-run budget parameters to
  `psql_bm25s_maintain_due_indexes(...)` beyond `max_indexes`.

- [ ] Add SQL-visible query-decision instrumentation:
  base-only, bounded-overlay, exact-overlay, rebuild-triggered, and
  stale-budget-exceeded.

- [ ] Expand active-writer tests across `text[]`, scalar `text`, scalar
  `varchar`, and fused multi-column text-like indexes.

- [ ] Decide whether raw operator index scans should expose the same eventual
  behavior or remain exact-only until a later version.

- [ ] Revisit whether a named exact deferred policy is needed if the current
  `realtime` / `eventual` / `manual` vocabulary becomes ambiguous.

## Future Storage Track

Remaining count: 1.

- [ ] Design and implement generationed shadow-payload maintenance.

  This is intentionally outside the current short-term branch. Continue from
  [Online Maintenance Future Plan](docs/online-maintenance-future-plan.md) when
  starting that storage-format iteration.

## Summary

Total remaining items: 6.

- Short-term merge/release gate: 0
- Deferred enhancements: 5
- Future storage track: 1
