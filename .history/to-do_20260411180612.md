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

Remaining count: 1.

- [ ] Low-load clean benchmark confirmation.

  Run at least five measured `trec-covid` repeats for `psql_bm25s_ids` and
  `psql_bm25s_text` when the machine is idle enough for stable conclusions.
  Compare against `/tmp/psql_bm25s_eventual_bench/online_v2_trec`.

  Acceptance criteria:

  - no unexplained query regression above `3%`;
  - no persistent build regression above `5%` without explicit review.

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

Total remaining items: 7.

- Short-term merge/release gate: 1
- Deferred enhancements: 5
- Future storage track: 1
