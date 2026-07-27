# Unified Delta Cache Design And Acceptance

Date: 2026-07-26

## Product Decision

The product owns one `ii42` index relation, one durable mutation delta, and one
generation, transaction, maintenance, and publication lifecycle.

The query acceleration layer is reconstructible:

- `LEXICAL_DELTA_CACHE` serves `sae=false`.
- `UNIFIED_DELTA_CACHE` serves `sae=true`.

Neither cache is a sidecar index. A cache has no relation, WAL stream,
scheduler, generation number, or publication lifecycle of its own. Its exact
identity is derived from the owning index locator, generation, cache epoch,
delta extent and counters, and runtime contract signature.

The cache may be published in the optional shared-preload arena or built as a
bounded backend-local value. The relation remains the only durable source of
truth in both cases.

## Durable And Volatile Data

The compacted unified base stores the atom-oriented metadata needed to evaluate
new mutations without enumerating every base document:

- total document length and live-document metadata;
- lexical posting rows containing document ordinal and term frequency;
- semantic frontier postings and rank-level candidates;
- exact impact heads, document vectors, TIDs, and document lengths.

The existing relation-owned mutation delta stores complete versioned records:

- document TID, length, lexical term frequencies, and semantic frontier;
- tombstones and replacement-version information;
- the owning generation and delta extent.

The reconstructible unified cache contains mutation-proportional decoded data:

- live delta ordinals, TIDs, lengths, and document-local values;
- lexical and semantic atom posting lists;
- semantic rank-level candidates;
- tombstoned base ordinals;
- rank counts, effective document metadata, and bounded head patches.

The cache does not copy the base document set. Tombstone adjustments inspect
only referenced base documents.

## Exact Query Path

For an exact visible delta identity, a query:

1. attaches the current shared cache or builds a bounded local cache;
2. computes effective live counts, document lengths, lexical document
   frequencies, and semantic rank budgets;
3. traverses compacted base and delta postings into one score accumulator;
4. filters tombstones and stale tuple versions;
5. selects the exact top-k with the native score, TID, and document-ordinal
   tie-break.

The base path reuses monotonic semantic heads where the exact cutoff permits it.
Lexical head patches and semantic additions are stored in the same unified
cache payload. The final top-k uses a bounded best-first heap rather than
sorting every scored document.

The former full-corpus overlay is not a product fallback. It is available only
behind the explicit differential-test oracle used by the acceptance suite.

## Consistency And Failure Semantics

- `realtime`: committed changes are immediately searchable; transaction
  completion may converge the generation in the foreground.
- `eventual`: committed complete mutation records remain exactly searchable
  through the unified cache while maintenance compacts them later.
- `manual`: changes mark the index stale and become visible after explicit
  maintenance, matching the existing product contract.

Cache publication is immutable and single-flight. An identity change makes an
old entry ineligible; leases protect it until readers release it. A PostgreSQL
restart or physical standby never replays cache bytes. The first query rebuilds
the cache from the relation-owned delta.

With no shared arena, correctness is preserved through a backend-local
delta-only cache. This is the zero-configuration fallback, not the recommended
high-concurrency deployment: each backend may build its own copy.

If a shared payload cannot be admitted, diagnostics expose the admission miss.
The product does not silently omit mutations or switch to a base full scan.

## Performance Acceptance

The final benchmark used 4,096 compacted base documents, one fixed query,
`top_k=20`, three independent latency trials, and 101 warm queries per trial.
Each row was compared with a freshly compacted exact reference.

| Delta docs | Warm p50 ms | Warm p95 ms | p95/compacted | Base full scans | Exact |
|---:|---:|---:|---:|---:|:---:|
| 0 | 0.886 | 1.085 | 1.015x | 0 | yes |
| 1 | 0.966 | 1.204 | 1.1005x | 0 | yes |
| 32 | 0.882 | 1.141 | 0.9845x | 0 | yes |
| 256 | 0.887 | 1.227 | 1.1074x | 0 | yes |
| 1000 | 0.988 | 1.372 | 1.0880x | 0 | yes |

The old full-overlay oracle scanned all 4,096 base documents at
`delta=1000` and measured 15.171 ms warm p95. The accepted query path measured
1.372 ms, a 11.0576x speedup. Maximum observed score error was
`1.7881393432617188e-7`, below the `1e-6` gate, with identical IDs and order.

All hard performance gates passed:

- base-only p95 regression: `1.015x`, limit `1.03x`;
- delta 1-32 maximum p95 ratio: `1.1005x`, limit `1.15x`;
- threshold p95 ratio: `1.088x`, limit `1.30x`;
- full-overlay speedup: `11.0576x`, minimum `10x`;
- base full-scan counter: zero at every delta level.

The memory scaling probe used 256, 1,024, and 4,096 base documents with
32 delta documents. Retained backend memory growth was zero for every size,
exactness passed, and no base full scan occurred.

## Concurrency And Lifecycle Acceptance

- 32 cold backends produced one shared cache build, 31 shared hits, and one
  exact ranking digest.
- A PostgreSQL restart cleared volatile cache state; one cold query rebuilt the
  exact cache and the following query attached it.
- The mutable lifecycle suite passed 47/47 gates, including INSERT, indexed
  UPDATE, HOT update, DELETE, VACUUM, maintenance, REINDEX, restart, immediate
  crash recovery, rollback, savepoints, failed rebuild rollback, and DROP.
- Physical replication passed for BM25 and SAE. A hot standby rebuilt the
  unified cache from replicated relation pages and returned the same results.
- Shared-preload oversized admission and pressure eviction lifecycle tests
  passed.
- With a zero-byte shared arena, exact local fallback passed; four concurrent
  backends correctly built four local copies and no shared entry.

## Build And Product Validation

- The PostgreSQL 18 production build and install completed successfully.
- Normal CTest and the ASAN/UBSAN CTest build both passed.
- The staged-package product maturity suite passed all 17 steps, including the
  50,000-document lifecycle, physical replication, corruption fail-closed,
  concurrent DDL/rewrite, resource soak, and production model lifecycle.
- Python compilation, extension schema smoke, temporary-cluster regression,
  convergence inventory, and `git diff --check` passed.

Valgrind is not installed on the validation host. Apple's AddressSanitizer does
not implement LeakSanitizer, so the sanitizer run used
`detect_leaks=0:halt_on_error=1`; address and undefined-behavior checks passed.
The lifecycle and resource-soak suites remain the retained-memory evidence on
this host.

## Operational Diagnostics

`ii42_generation_cache_state_json(...)` exposes:

- `shared_unified_delta_cache_current` and loading state;
- unified cache entry count and arena bytes;
- exact relation debt and generation identity;
- cache admission state, misses, and eviction counters;
- query trace counters for cache build/hit/miss, decoded postings, candidate
  postings, scored documents, and prohibited base/full scans.

These are read-only diagnostics. No additional public search or lifecycle API
was added.

## Raw Evidence

The immutable acceptance artifacts and manifest are stored under:

`docs/performance/data/raw/unified-delta-cache-2026-07-26/`

The directory includes the old oracle, final product gate, memory, local
fallback, lifecycle, replication, and shared-preload lifecycle evidence.
