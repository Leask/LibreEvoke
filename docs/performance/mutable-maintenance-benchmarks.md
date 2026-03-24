# Mutable Maintenance Benchmarks

This page summarizes the current write/read maintenance tradeoff for the
mainline mutable-maintenance design.

## Scope

Representative maintenance checkpoint:

- 5,000 initial documents
- 100 inserts
- 100 updates
- 100 deletes
- 200 measured exact BM25 queries
- canonical query path:
  `psql_bm25s_search_ids_result(...)`

Primary source report:

- This page is the curated summary entry for the current maintenance
  checkpoint.

## Summary Table

| Slice | Result |
| --- | --- |
| Automatic read path before writes | `23.4k QPS` |
| Deferred insert commit | `2.26 ms` |
| First exact read after deferred insert | `2.79 ms` |
| Deferred update commit | `2.55 ms` |
| First exact read after deferred update | `2.70 ms` |
| Deferred delete commit | `0.83 ms` |
| Delete vacuum | `5.87 ms` |
| First exact read after deferred delete | `3.03 ms` |

## Interpretation

The mainline maintenance design now achieves the intended tradeoff:

- exact reads remain available
- write cost is far lower than eager rebuild-only maintenance
- deferred state stays bounded and introspectable
- `DELETE` remains visibility-correct immediately and becomes
  corpus-statistics-exact through normal `VACUUM`

This is not a claim that every workload is universally faster. It is a
claim that the mainline design now offers a practical exact maintenance
path without forcing full rebuilds on every write.

## Related Stability Coverage

The same maintenance path has dedicated validation for:

- restart
- crash recovery
- physical replication
- concurrent writer stress

See:

- [Testing and Validation](../testing-and-validation.md)
- [Maintenance Policy Tuning](maintenance-policy-tuning.md)

Supporting archived material is stored in:

- [`reports/index-maintenance-benchmark.md`](reports/index-maintenance-benchmark.md)
- [`data/diagnostics/auto-maintenance-2026-03-23.json`](data/diagnostics/auto-maintenance-2026-03-23.json)
