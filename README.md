# psql_bm25s

`psql_bm25s` is a PostgreSQL extension that ports the core indexing and
retrieval logic from [`bm25s`](https://github.com/xhluca/bm25s) into a
PostgreSQL-native implementation.

The goal of this project is to preserve the upstream BM25S scoring
behavior, data layout, and efficiency characteristics while making the
index persistent inside PostgreSQL and manageable through normal
PostgreSQL DDL.

## Upstream Origin

This project is a port of the `bm25s` library from:

- `git@github.com:xhluca/bm25s.git`
- <https://github.com/xhluca/bm25s>

The port keeps the core retrieval semantics aligned with upstream:

- BM25 methods: `robertson`, `lucene`, `atire`, `bm25l`, `bm25+`
- eager sparse scoring
- CSC-style postings layout
- top-k retrieval over precomputed sparse scores
- non-occurrence correction for `bm25l` and `bm25+`

The extension does not reimplement the upstream Python surface area. It
focuses on the BM25S core, binary storage, and PostgreSQL integration.

## Current Status

The extension is now usable as a real PostgreSQL index access method for
array-valued token corpora:

- `CREATE INDEX USING psql_bm25s` works
- supported indexed column types:
  - `text[]`
  - `int4[]`
- SQL search entry points are implemented:
  - `psql_bm25s_search_tokens(regclass, text[], ...)`
  - `psql_bm25s_search_ids(regclass, int4[], ...)`
  - `psql_bm25s_search_tokens_result(regclass, text[], ...)`
  - `psql_bm25s_search_ids_result(regclass, int4[], ...)`
  - `psql_bm25s_search_query(regclass, text, ...)`
  - `psql_bm25s_search_query_result(regclass, text, ...)`
  - `psql_bm25s_search_query_cfg(regclass, text, ..., lowercase, stopwords)`
  - `psql_bm25s_search_query_result_cfg(regclass, text, ..., lowercase, stopwords)`
- SQL document-match predicate is implemented for `text[]`:
  - `tokens @@ 'query text'`
- explicit configurable document-match helper is implemented for `text[]`:
  - `psql_bm25s_match_query_tokens(text[], text, ..., lowercase, stopwords)`
- token-stream highlight helpers are implemented:
  - `psql_bm25s_highlight_tokens(text[], text, ...)`
  - `psql_bm25s_snippet_tokens(text[], text, ...)`
  - `psql_bm25s_highlight_tokens_cfg(text[], text, ..., lowercase, stopwords)`
  - `psql_bm25s_snippet_tokens_cfg(text[], text, ..., lowercase, stopwords)`
- explicit text preprocessing helpers are implemented:
  - `psql_bm25s_tokenize_text(text, ...)`
  - `psql_bm25s_normalize_tokens(text[], ...)`
- native ordered retrieval is implemented through `<=>`:
  - `ORDER BY token_ids <=> ARRAY[...] ASC LIMIT k`
  - `ORDER BY tokens <=> ARRAY[...] ASC LIMIT k`
- direct builder and top-k APIs are also available for standalone values:
  - `psql_bm25s_build_tokens(jsonb, ...)`
  - `psql_bm25s_build_ids(jsonb, ...)`
  - `psql_bm25s_topk_tokens(psql_bm25s_index, text[], ...)`
  - `psql_bm25s_topk_ids(psql_bm25s_index, int4[], ...)`
- custom type round-trip is implemented:
  - text I/O
  - binary I/O
  - `bytea` conversion helpers
- index introspection helpers are implemented:
  - `psql_bm25s_index_value(regclass)`
  - `psql_bm25s_index_describe(regclass)`
  - `psql_bm25s_index_maintenance_state(regclass)`
  - `psql_bm25s_index_maintenance_policy(regclass)`
  - `psql_bm25s_recommend_maintenance_policy(regclass, profile text)`
  - `psql_bm25s_describe(psql_bm25s_index)`
- rebuild and maintenance helpers are implemented:
  - `psql_bm25s_refresh_index(regclass)`
  - automatic exact rebuild for `INSERT` and `UPDATE`, batched across a
    top-level transaction on `v2/index-maintenance`

The current query model is mixed:

- function-driven retrieval through `psql_bm25s_search_*`
- native ranked index scans through `<=>` plus `ORDER BY ... ASC LIMIT k`

The extension now implements `amgettuple` for ordered scans, index-aware
`@@` predicate scans for `text[]`, and token-stream highlight/snippet
helpers.

The `<=>` path is opt-in. It is used only when a query explicitly asks
for ordered retrieval through expressions such as:

- `ORDER BY token_ids <=> ARRAY[...] ASC LIMIT k`
- `ORDER BY tokens <=> ARRAY[...] ASC LIMIT k`

It does not replace or slow down the existing function-driven retrieval
paths. `psql_bm25s_search_ids_result(...)`,
`psql_bm25s_search_tokens_result(...)`, and the corresponding SRF search
functions continue to use their original execution paths.

The semantic boundary is important:

- `psql_bm25s_search_ids_result(...)` and
  `psql_bm25s_search_tokens_result(...)` are the canonical exact BM25
  query APIs
- `psql_bm25s_search_query_result(...)` routes into the same cached BM25
  core for `text[]` indexes, but its raw-query surface is currently more
  conservative:
  - exact token matching only
  - no implicit case folding or stemming yet
  - legacy raw-query syntax is still supported:
    `term`, `+required`, `-excluded`, and `prefix*`
  - explicit boolean syntax now uses a real precedence-aware AST:
    `AND`, `OR`, `NOT`, and parenthesized grouping
  - whitespace-separated legacy terms still behave like the older
    BM25-oriented convenience surface, which is kept for compatibility
  - grouped boolean and phrase queries execute through an exact bounded
    verification path over BM25-ranked candidates
  - this verification path is exact for returned hits, but
    intentionally slower than simple non-phrase raw-query retrieval
    because it fetches and verifies candidate rows from the heap
  - the canonical high-throughput APIs remain the array-based
    `_result(...)` entry points
- `psql_bm25s_search_query_cfg(...)` and
  `psql_bm25s_search_query_result_cfg(...)` expose optional query-time
  normalization without changing the default raw-query semantics:
  - `lowercase = false` by default
  - `stopwords = NULL` by default
  - `stem_english = false` by default
  - `fold_diacritics = false` by default
  - the existing `psql_bm25s_search_query(...)` and
    `psql_bm25s_search_query_result(...)` behavior remains unchanged
  - these cfg variants support ASCII lowercasing, stopword filtering,
    optional English Porter stemming, and opt-in Latin-script
    diacritic folding
- `psql_bm25s_tokenize_text(...)` and
  `psql_bm25s_normalize_tokens(...)` are explicit preprocessing helpers:
  - they support ASCII lowercasing, stopword filtering, optional
    English Porter stemming, and opt-in Latin-script diacritic folding
  - they are intended for ingestion, generated columns, and explicit
    client-side preprocessing
  - they do not change the default semantics of
    `psql_bm25s_search_query_result(...)`
- `psql_bm25s_match_query_tokens(...)`,
  `psql_bm25s_highlight_tokens_cfg(...)`, and
  `psql_bm25s_snippet_tokens_cfg(...)` expose the same optional query
  normalization controls for explicit document-level text processing:
  - `lowercase = false` by default
  - `stopwords = NULL` by default
  - `stem_english = false` by default
  - `fold_diacritics = false` by default
  - the existing `@@`, `psql_bm25s_highlight_tokens(...)`, and
    `psql_bm25s_snippet_tokens(...)` behavior remains unchanged
  - these cfg/helper variants are document-level utilities, not ranking
    APIs
- `tokens @@ 'query text'` is a local document-match predicate for
  `text[]`, not a BM25 ranking surface:
  - it evaluates one parsed query against one document
  - it supports `term`, `+required`, `-excluded`, `prefix*`, phrase,
    precedence-aware `AND` / `OR` / `NOT`, and parenthesized grouping
  - it does not depend on corpus statistics
  - standalone `WHERE tokens @@ 'query text'` predicates can now use the
    `psql_bm25s` index through normal PostgreSQL scan planning
  - `WHERE tokens @@ ... ORDER BY tokens <=> ... ASC LIMIT k` can now
    execute as a single `psql_bm25s` index scan for `text[]`
  - `@@` remains a boolean filter surface; it does not define BM25
    ranking by itself
- `psql_bm25s_highlight_tokens(...)` and
  `psql_bm25s_snippet_tokens(...)` are post-retrieval helpers over
  `text[]` token streams:
  - they reuse the same raw-query parsing semantics as `@@`
  - they highlight positive matches only
  - they do not participate in ranking or planner decisions
- `ORDER BY ... <=> ...` uses true BM25 ordering only when PostgreSQL
  chooses a `psql_bm25s` index scan
- if `<=>` is evaluated outside the `psql_bm25s` access method, the
  fallback operator function is only a simplified overlap-based distance,
  not a full BM25 computation

So `<=>` is a planner/operator integration surface, not the canonical
definition of BM25 query semantics in all execution contexts.

For SQL ergonomics, the set-returning `psql_bm25s_search_*` entry points
are useful when the result needs to be joined back to table rows inside
PostgreSQL. For lower-overhead client consumption, the
`psql_bm25s_search_*_result` entry points avoid per-row SRF
materialization and remain the preferred interface for high-throughput
benchmarking. The raw-query result path is built on the same cached core
and is intended as the canonical SQL convenience surface for `text[]`
indexes, but the array-based `_result(...)` interfaces remain the most
explicit retrieval APIs. The `<=>` path is mainly for SQL-native ranked
retrieval and planner integration, not the fastest benchmark path.

## Design

The implementation is split into four layers.

### 1. BM25 core

`src/psql_bm25s_core.c` contains the pure C implementation of the BM25S
indexing and retrieval logic. This layer is responsible for:

- term statistics
- document length normalization
- sparse postings and score storage
- top-k retrieval
- method-specific scoring behavior

This is the layer that is intended to remain semantically closest to the
upstream `bm25s` project.

### 2. Stable binary storage

`src/psql_bm25s_storage.c` defines a stable little-endian serialized
format for the in-memory BM25 index. That format is used both for the
standalone `psql_bm25s_index` SQL type and for the payload stored inside
the PostgreSQL index relation.

### 3. PostgreSQL type and function bindings

`src/psql_bm25s_pg.c` exposes the serialized index as the
`psql_bm25s_index` SQL type and implements standalone builders,
describers, and top-k APIs.

This layer is useful for:

- correctness testing against upstream behavior
- round-trip testing
- direct SQL experimentation without building a table index

### 4. PostgreSQL index access method

`src/psql_bm25s_am.c` implements the `psql_bm25s` access method.

The access method stores:

- a metadata page with source type, document count, byte sizes, and
  stale flags
- a `doc_id -> ctid` mapping
- the serialized BM25 payload produced by the core layer

This lets PostgreSQL persist the BM25 index as a normal index relation
instead of backend-local state.

For query performance, the access method also keeps a backend-local cache
of the deserialized BM25 payload, token lookup structures, and sparse
query workspaces so repeated searches do not re-read and re-decode the
index on every call.

For ordinary SQL, the access method can also serve ordered scans through
`<=>`. That path reuses the same cached index core and returns tuples in
BM25 rank order directly through PostgreSQL's index-scan API. Outside an
actual `psql_bm25s` index scan, `<=>` falls back to a simplified
overlap-based operator implementation and should not be treated as
semantically identical to `psql_bm25s_search_*_result(...)`.

## Replication and Durability

The current design is compatible with PostgreSQL physical durability and
physical replication:

- index pages are persisted as ordinary PostgreSQL index storage
- new pages are WAL-logged during writes
- the index survives restart, crash recovery, base backup, and physical
  streaming replication like other PostgreSQL indexes

Logical replication follows normal PostgreSQL index behavior:

- table changes replicate
- index relations do not replicate as logical data objects
- the index should be created or rebuilt on the subscriber side

This is an important difference from the earlier prototype, which stored
the BM25 blob as a table value. The current implementation is a native
index relation.

## Automatic Maintenance, Staleness, and Refresh

BM25 scoring depends on global corpus statistics, so incremental tuple
maintenance is not exact in the same way as B-tree maintenance.

Current behavior on `main` and the current `v2/index-maintenance`
branch:

- default indexes use `auto_maintain = true`
- on `main`, `INSERT` and `UPDATE` trigger a statement-end full rebuild
  of the BM25 index
- on `v2/index-maintenance`, `INSERT`, `UPDATE`, and `DELETE` stay exact
  through a mix of top-level batching, bounded persisted overlays, and
  vacuum-driven tombstones
- threshold-deferred `INSERT` and `UPDATE` commits can now remain
  deferred across later canonical reads without forcing a rebuild, as
  long as the bounded overlay state is still representable
- threshold-deferred `DELETE` remains visibility-correct immediately and
  becomes overlay-exact after normal `VACUUM` materializes tombstones
- with `auto_maintain = true`, `DELETE` remains visibility-correct
  immediately, and a normal `VACUUM` materializes exact tombstones so
  delete-driven corpus statistics catch up automatically through the
  same bounded overlay path
- backend-local caches are invalidated through a persisted cache epoch,
  so repeated queries safely reload the rebuilt index state
- `auto_maintain = false` keeps the old manual mode:
  - `INSERT` and `UPDATE` mark the index as `stale=true`
  - search functions refuse to query a stale index
  - `DELETE` stays queryable until `VACUUM`, and `VACUUM` marks the
    index stale
- `psql_bm25s_refresh_index(regclass)` rebuilds the index
- `REINDEX INDEX` also rebuilds the index and produces the same result

Known limitation:

- PostgreSQL index AM callbacks still do not provide an immediate delete
  hook that lets this extension do exact delete maintenance at statement
  end
- deleted tuples are filtered at query time via heap visibility checks
- exact post-delete corpus statistics are synchronized by a later normal
  `VACUUM`, not by the delete statement itself

In practice, this means the extension currently fails safe for
`INSERT`/`UPDATE` immediately, becomes exact after `DELETE` once vacuum
runs in the default maintenance mode, and still offers an explicit
manual mode when write latency matters more than automatic freshness.

## V2 Index Storage Direction

The `v2/index-maintenance` branch is the current design track for making
`psql_bm25s` friendlier to database workloads with frequent inserts,
updates, and deletes.

This work is intentionally framed as a storage and maintenance evolution,
not as a replacement of the `bm25s`-aligned BM25 contract.

### Design invariants

The v2 work keeps these rules fixed:

- BM25 query semantics must stay aligned with the current core:
  - same BM25 variants
  - same corpus-statistics-driven ranking semantics
  - no approximate query answers in the canonical `_result(...)` path
- query throughput remains the top priority
- if a tradeoff is necessary, write-side maintenance may get slower
  before the read path is allowed to regress
- physical durability and physical replication must continue to work via
  ordinary PostgreSQL index storage and WAL
- the hot query path must remain native C code without SQL/SPI fallback

### Why a new storage direction is needed

The current serialized index stores precomputed BM25 weights in CSC form.
That is excellent for read-mostly workloads, but it makes exact
automatic maintenance expensive because insert, update, and delete all
change corpus-wide statistics.

For a database workload with frequent row churn, the long-term goal is a
storage layout that can absorb changes automatically without forcing a
manual refresh and without giving up the current query-speed advantage.

### V2 milestone 1: exact-stats storage foundation

This first v2 milestone is already implemented on the branch.

It adds exact corpus-statistics payload to the serialized index format:

- per-posting term frequency
- per-document document length
- per-term document frequency

The current storage version is now `2`, and the deserializer accepts
both version `1` and version `2` payloads.

Important scope boundary:

- the query path still uses the existing precomputed CSC BM25 data
- the new exact-stats payload is not yet used to answer queries
- the current maintenance strategy still uses exact full rebuilds, but
  it now batches auto-maintain `INSERT` / `UPDATE` work across one
  top-level transaction
- if the same transaction writes and then reads through the index
  before commit, the pending rebuild is flushed before the query runs
- delete maintenance is still vacuum-driven for exact corpus statistics

So this milestone is a foundation step:

- it preserves the current fast query path
- it preserves current semantics
- it increases the stored information needed for future exact
  maintenance work
- the core layer can now re-score from stored exact stats and reproduce
  the same scores as the current precomputed path in unit tests

Representative size impact from the current integration corpus:

- `text[]` example index: `186 -> 246` bytes
- `int4[]` example index: `172 -> 236` bytes

### V2 milestone 2: persisted maintenance-state groundwork

The branch now also has the first piece of explicit maintenance-state
tracking on the index metapage.

It persists:

- `pending_write_tuples`
- `pending_delete_tuples`
- `rebuild_count`

This metadata is exposed through:

- `psql_bm25s_index_maintenance_state(regclass)`

Current scope boundary:

- this metadata is observational and scheduling-oriented
- it does not yet change the canonical query path
- it does not yet replace the current rebuild-heavy maintenance policy

The practical purpose of this step is to make future dirty-state and
merge scheduling explicit instead of implicit. It also lets
`psql_bm25s_refresh_index(...)` rebuild in place while preserving
maintenance counters such as `rebuild_count`.

### V2 milestone 3: top-level transaction batching

The branch now batches automatic `INSERT` / `UPDATE` rebuild work across
one top-level transaction instead of rebuilding after every write
statement.

Current behavior:

- repeated auto-maintain writes in the same top-level transaction queue
  one pending rebuild per index
- commit flushes that rebuild once for the affected index
- if the same transaction runs a BM25 query before commit, the pending
  rebuild is flushed first so canonical query semantics stay exact
- manual mode remains unchanged and still marks the index stale instead
  of rebuilding

This is still deliberately conservative:

- it does not yet introduce base-plus-delta storage
- it does not yet change delete handling beyond vacuum-driven rebuilds
- it only reduces rebuild amplification where exact semantics remain
  explicit

### V2 milestone 4: threshold-based deferred exact rebuilds

The branch now also supports threshold-based deferred rebuild scheduling
through the index reloption:

- `auto_rebuild_threshold = N`
- `auto_rebuild_delta_bytes = N`
- `auto_rebuild_churn_ratio = R`

Current behavior:

- the default `auto_rebuild_threshold = 0` keeps exact rebuilds at
  commit
- if the threshold is set above zero, commit is allowed to leave
  persisted pending write/delete counters on the metapage until the
  threshold is crossed
- if `auto_rebuild_delta_bytes` is set above zero, commit is also
  allowed to defer only while the persisted delta payload stays under
  that byte limit
- if `auto_rebuild_churn_ratio` is set above zero, commit is also
  allowed to defer only while the pending write/delete count stays below
  that fraction of the current indexed corpus size
- a later canonical BM25 query flushes that deferred rebuild first, so
  query results remain exact
- the maintenance state is visible through
  `psql_bm25s_index_maintenance_state(regclass)`
- the active maintenance policy is visible through
  `psql_bm25s_index_maintenance_policy(regclass)`
- a read-only recommendation helper is available through
  `psql_bm25s_recommend_maintenance_policy(regclass, profile text)`
  with the current profiles:
  - `query_first`
  - `balanced`
  - `small_mixed_churn`
  - `heavy_mixed_churn`
  - `heavy_insert_skew`
  - `longrun_mixed_churn`
  - `write_tolerant_query_first`
  - `balanced` currently maps to the tuned deferred preset that won the
    broader local policy matrix most often
  - the helper also returns a confidence level because repeat runs show
    that deferred-policy winners are workload-sensitive

This is still a scheduling optimization, not a new storage format. It
reduces write amplification for workloads that batch many small writes
before the next read, while keeping the read contract exact.

The current v2 branch also serializes maintenance writers and rebuilds
with a maintenance-only relation lock. That hardening is aimed at
stability under concurrent heavy churn and does not change the canonical
read path.

There are now two local stability checks for that path:

- a focused smoke:
  - [`scripts/test_v2_concurrent_stability_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_concurrent_stability_smoke.py)
- a broader stress runner:
  - [`scripts/test_v2_concurrent_stability_stress.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_concurrent_stability_stress.py)
  - the current branch passed:
    - `rounds=2, repeat_count=2`
    - `rounds=3, repeat_count=3`
    - `rounds=5, repeat_count=3`
    - `rounds=6, repeat_count=4`
  - additional cross-skew stress also passed with:
    - `--pair heavy_delete_skew,heavy_insert_skew`
    - `--pair heavy_update_skew,heavy_mixed`
    - `rounds=3, repeat_count=3`
  - a later failure during even heavier concurrent runs was traced to
    benchmark-database name collisions in the stress harness, not a new
    metapage corruption. The harness now adds a unique `run_id` to
    concurrent matrix runs.
- a broader family runner:
  - [`scripts/test_v2_concurrent_stability_families.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_concurrent_stability_families.py)
  - the current branch passed the full default family set:
    - `matrix_default_soak`
    - `matrix_cross_skew`
    - `longrun_pair`

Current local benchmark guidance for these reloptions is now based on
the broader local policy matrix rather than only the earlier point
benchmarks:

- if read throughput is the only goal and higher write cost is
  acceptable, `auto_rebuild_threshold = 0` is still the strongest local
  query-first setting
- the current benchmark-backed default deferred preset is:
  - `auto_rebuild_threshold = 1000`
  - `auto_rebuild_delta_bytes = 50000`
  - `auto_rebuild_churn_ratio = 0.05`
- this tuned preset currently wins most often across the local policy
  matrix for small mixed churn, heavy mixed churn, and heavy
  update-skewed churn
- repeatability checks show that this guidance is still heuristic, not a
  universal winner, especially for heavier mixed churn
- for repeatable heavy insert-skew churn, the strongest deferred preset
  is currently the simpler bytes-bounded policy:
  - `auto_rebuild_threshold = 1000`
  - `auto_rebuild_delta_bytes = 40000`
- targeted 5-repeat follow-ups did not justify more skew-specific
  profiles:
  - heavy update skew still favored `tuned_current`
  - heavy delete skew split cleanly between `query_first/eager` and
    deferred `tuned_current`
- for heavier long-run mixed churn, a more relaxed deferred preset was
  stronger in two of three repeats:
  - `auto_rebuild_threshold = 1000`
  - `auto_rebuild_delta_bytes = 50000`
  - `auto_rebuild_churn_ratio = 0.09`
- `write_tolerant_query_first` remains more permissive and maps to the
  count-only deferred policy
- production-shaped trace profiles now also exist for:
  - read-heavy micro-batches
  - bursty ingest
  - hotset mutation
  - retention cleanup
- those traces did not justify another broad recommendation profile:
  - `eager` stayed the overall winner in `3/4`
  - deferred winners split across `bytes_40000`, `tuned_current`, and
    `tuned_relaxed`
- this is still local guidance, not a universal rule

See
[`docs/v2-policy-matrix-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-policy-matrix-2026-03-24.md)
for the current multi-scenario local comparison, and
[`docs/v2-policy-repeatability-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-policy-repeatability-2026-03-24.md)
for the repeatability follow-up, and
[`docs/v2-longrun-benchmark-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-longrun-benchmark-2026-03-24.md)
for the heavier long-run mixed-churn checkpoint, and
[`docs/v2-trace-profiles-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-trace-profiles-2026-03-24.md)
for production-shaped churn traces, and
[`docs/v2-final-status-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-final-status-2026-03-24.md)
for the final v2 closure summary.

### V2 milestone 5: persisted bounded overlays

The branch now has the first safe base-plus-delta slice for append-style
writes, update churn, and vacuum-driven deletes.

Current behavior:

- threshold-deferred pure inserts persist raw delta records inside the
  index relation
- canonical BM25 reads no longer rebuild on the first query when the
  pending state is an insert-only delta
- instead, the backend builds an exact in-memory base-plus-delta overlay
  from the stored base payload plus the bounded pending delta
- the overlay stays on the same native C retrieval path used by the
  canonical `_result(...)` APIs and ordered scans
- threshold-deferred updates now persist the new-version document value
  in the same delta area
- canonical BM25 reads no longer rebuild on first read when the pending
  state is a bounded update overlay
- the overlay identifies replaced older documents by following heap
  update chains to their latest tuple versions during overlay build
- threshold-deferred deletes now persist exact tombstone records during
  normal `VACUUM`
- canonical BM25 reads no longer rebuild on first read when the pending
  state is a bounded pure-delete, insert-plus-delete, or
  update-plus-delete overlay

This is the current v2 compromise:

- inserts, updates, and vacuum-materialized deletes all use the same
  exact bounded overlay path when the pending state remains within the
  configured threshold
- query performance remains the highest-priority constraint

### Planned v2 stages

The current working plan is:

1. exact-stats storage foundation
   - status: completed on `v2/index-maintenance`
2. safer maintenance scheduling and dirty-state control
   - status: completed on `v2/index-maintenance`
   - persisted maintenance-state metadata is implemented
   - top-level transaction batching is implemented
   - threshold-based deferred rebuild scheduling is implemented
   - reduce rebuild amplification only when correctness and cache
     invalidation remain explicit
3. immutable base index plus mergeable delta design
   - status: completed for bounded insert, update, and delete overlays
   - persisted insert/update deltas and vacuum-driven tombstones now
     build exact in-memory overlays instead of forcing first-read
     rebuilds
4. threshold merge / consolidation and delete-aware compaction
   - status: completed for threshold-bounded overlay consolidation
   - `auto_rebuild_threshold` now bounds persisted
     insert/update/delete overlay growth
   - `auto_rebuild_delta_bytes` can now force earlier consolidation when
     the persisted delta payload grows faster than tuple counts suggest
   - `auto_rebuild_churn_ratio` can now force earlier consolidation on
     small or high-churn corpora before either raw tuple count or byte
     size becomes large
   - update-aware compaction still remains future work
5. replication, crash-recovery, and restart validation for the new
   format
   - status: completed for the current deferred insert/update/delete v2
     slice
   - clean restart smoke is implemented
   - immediate crash-recovery smoke is implemented
   - local physical replication smoke is implemented

The current branch now has the first safe persisted-overlay slice for
insert/update/delete-heavy maintenance, but it is not yet a fully
mutable segment engine.

## Index Maintenance Benchmark

`scripts/benchmark_auto_maintenance.py` compares the default automatic
maintenance mode against the legacy manual stale/refresh mode on a local
PostgreSQL 17 instance with:

- 5,000 initial documents
- 100 inserted documents
- 100 updated documents
- 100 deleted documents
- 200 measured queries
- `top_k = 20`

Representative results from the current `v2/index-maintenance`
checkpoint:

- query throughput stayed in the same range:
  - manual mode before writes: `14.0k QPS`
  - automatic mode before writes: `23.4k QPS`
  - automatic mode after insert: `19.8k QPS`
  - automatic mode after update: `25.3k QPS`
  - automatic mode after delete: `23.1k QPS`
  - automatic mode after delete + vacuum: `21.3k QPS`
- the query hot path did not require any SQL/SPI fallback or extra
  per-query rebuild work
- maintenance cost increased sharply, by design:
  - manual mode insert batch + commit: `2.34 ms`
  - automatic mode insert batch + commit: `14.44 ms`
  - manual mode update batch + commit: `7.88 ms`
  - automatic mode update batch + commit: `12.81 ms`
  - manual mode delete batch + commit: `0.76 ms`
  - automatic mode delete batch + commit: `0.96 ms`
  - manual mode vacuum after deletes: `4.88 ms`
  - automatic mode vacuum after deletes: `23.89 ms`
- transaction batching reduces rebuild amplification for grouped writes:
  - one auto-maintain transaction with insert + update: `18.15 ms`
  - the same work as two separate auto-maintain batches would cost about
    `27.25 ms`
  - the post-transaction maintenance state is exact:
    `rebuilds=2, pending_writes=0, pending_deletes=0, delta_records=0, delta_bytes=0, stale=false`
- threshold scheduling now keeps insert, update, and delete overlays
  bounded while preserving exact canonical reads:
  - thresholded insert batch + commit: `2.26 ms`
  - maintenance state after commit:
    `rebuilds=1, pending_writes=100, pending_deletes=0, delta_records=100, delta_bytes=12000, stale=false`
  - first canonical query after that deferred insert commit:
    `3.21 ms`
  - maintenance state after the query remains deferred:
    `rebuilds=1, pending_writes=100, pending_deletes=0, delta_records=100, delta_bytes=12000, stale=false`
  - thresholded update batch + commit: `2.55 ms`
  - maintenance state after that deferred update commit:
    `rebuilds=1, pending_writes=98, pending_deletes=0, delta_records=98, delta_bytes=11760, stale=false`
  - first canonical query after that deferred update commit:
    `2.70 ms`
  - maintenance state after the query remains deferred:
    `rebuilds=1, pending_writes=98, pending_deletes=0, delta_records=98, delta_bytes=11760, stale=false`
  - thresholded delete batch + commit: `4.41 ms`
  - vacuum to materialize exact tombstones: `5.87 ms`
  - maintenance state after vacuum:
    `rebuilds=1, pending_writes=0, pending_deletes=95, delta_records=95, delta_bytes=380, stale=false`
  - first canonical query after that deferred delete maintenance:
    `3.03 ms`
  - maintenance state after the query remains deferred:
    `rebuilds=1, pending_writes=0, pending_deletes=95, delta_records=95, delta_bytes=380, stale=false`
- manual mode still fails safe after writes:
  - query after insert: `psql_bm25s index is stale`
  - query after update: `psql_bm25s index is stale`
  - query after delete + vacuum: `psql_bm25s index is stale`

This is still the intended first-stage tradeoff:

- preserve the existing fast query path
- accept slower write-side and vacuum-side maintenance
- keep replication-safe ordinary index storage
- keep delete semantics visibility-correct immediately and exact after
  vacuum
- batch insert/update rebuilds across a top-level transaction without
  changing canonical read semantics
- add the exact-stats payload required for future v2 maintenance work
  without regressing the read path
- allow bounded deferred insert/update/delete maintenance to stay exact
  without forcing an immediate rebuild

For the current deferred insert/update/delete v2 slice, the branch now
has
smoke
coverage for:

- clean restart for persisted inserts, updates, and vacuum-driven
  tombstones
- immediate crash recovery for persisted inserts and updates, plus
  checkpointed immediate crash coverage for vacuum-materialized
  tombstones
- local physical replication for persisted inserts, updates, and
  vacuum-driven tombstones

The remaining future work is no longer about basic durability or basic
update awareness for the current slice. It is about longer-run churn
benchmarking and more aggressive consolidation policies without giving
back query-path performance.

The benchmark summary is recorded in
`docs/index-maintenance-2026-03-23.md`, with raw data in
`benchmarks/diagnostics/auto-maintenance-2026-03-23.json`.

## What Is Tested

### Unit tests

Standalone unit tests cover the core and binary storage layers:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

### PostgreSQL integration tests

`pg_regress` coverage currently includes:

- extension installation
- `CREATE INDEX USING psql_bm25s`
- `text[]` and `int4[]` indexing
- live search through `psql_bm25s_search_tokens` and
  `psql_bm25s_search_ids`
- live raw-query search through `psql_bm25s_search_query` and
  `psql_bm25s_search_query_result`
- boolean raw-query clauses for required, excluded, and prefix terms
- local `text[] @@ text` document-match predicate, including phrase
  matching
- token-stream highlight and snippet helpers
- native ordered scans through `ORDER BY ... <=> ... ASC LIMIT ...`
- `psql_bm25s_index` text round-trip
- `psql_bm25s_index` binary and `bytea` round-trip
- automatic index maintenance after `INSERT` and `UPDATE` on default
  indexes
- threshold-based deferred rebuild scheduling with exact flush-on-read
- automatic exact maintenance after `DELETE + VACUUM` on default indexes
- manual stale marking with `auto_maintain = false`
- rebuild through `psql_bm25s_refresh_index`
- maintenance-state introspection through
  `psql_bm25s_index_maintenance_state`
- maintenance-policy introspection through
  `psql_bm25s_index_maintenance_policy`
- maintenance-policy recommendation through
  `psql_bm25s_recommend_maintenance_policy`

For Linux and other Unix-like environments, build against the target
PostgreSQL installation by using the matching `pg_config`.

If `pg_config` is already on `PATH`, use:

```bash
make
make install
make installcheck
```

If `pg_config` is not on `PATH`, pass it explicitly:

```bash
make PG_CONFIG=/path/to/pg_config
make install PG_CONFIG=/path/to/pg_config
make installcheck PG_CONFIG=/path/to/pg_config
```

You will need the PostgreSQL server development headers for the target
major version installed on the build machine.

## Example

```sql
CREATE EXTENSION psql_bm25s;

CREATE TABLE docs (
    id bigint primary key,
    tokens text[] not null
);

CREATE INDEX docs_bm25_idx
    ON docs USING psql_bm25s (tokens)
    WITH (
        method = 'lucene',
        idf_method = 'lucene',
        k1 = 1.5,
        b = 0.75,
        delta = 0.5
    );

SELECT d.id, h.score
FROM psql_bm25s_search_tokens(
    'docs_bm25_idx'::regclass,
    ARRAY['bird', 'cat'],
    10,
    NULL
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

By default, `INSERT` and `UPDATE` are reflected automatically. On the
`v2/index-maintenance` branch, repeated writes in the same top-level
transaction are batched into one rebuild at commit, and an intervening
query flushes the pending rebuild first.

If you prefer the old explicit-refresh behavior:

```sql
CREATE INDEX docs_bm25_idx
    ON docs USING psql_bm25s (tokens)
    WITH (
        method = 'lucene',
        idf_method = 'lucene',
        auto_maintain = false
    );
```

If a manual-mode index becomes stale after table changes:

```sql
SELECT psql_bm25s_refresh_index('docs_bm25_idx'::regclass);
```

## File Layout

- `src/psql_bm25s_core.c`: BM25S core port
- `src/psql_bm25s_storage.c`: serialized binary format
- `src/psql_bm25s_pg.c`: SQL type and standalone function bindings
- `src/psql_bm25s_am.c`: PostgreSQL access method implementation
- `tests/test_main.c`: standalone unit tests
- `sql/psql_bm25s--0.1.0.sql`: extension SQL definitions
- `sql/psql_bm25s_integration.sql`: `pg_regress` integration test

## Implementation State

Implemented:

- faithful BM25 core port
- stable serialization
- PostgreSQL custom type bindings
- native PostgreSQL access method
- persistence, restart, and physical replication compatibility
- function-based search APIs over stored BM25 indexes
- planner-visible operator surfaces through `@@` and `<=>`
- native ordered scans through `amgettuple` and predicate scans through
  `amgetbitmap`
- combined `@@` filtering plus ordered `<=>` scans for `text[]`
- raw-query parsing, boolean grouping, phrase verification, and
  configurable query normalization
- token-stream highlight and snippet helpers
- automatic insert/update maintenance with explicit manual-mode opt-out
- automatic delete maintenance through normal `VACUUM` in default mode
- stale detection and explicit rebuild helper
- unit tests and PostgreSQL integration tests

Not yet implemented:

- a fully general mutable segment engine beyond the current bounded
  insert/update/delete overlay path
- unconstrained long-running delta compaction beyond the current
  threshold-bounded consolidation model
- immediate delete-driven corpus-statistics maintenance without vacuum
- delete-triggered eager invalidation before vacuum
- generic filtered ranked scans beyond the current `@@`-centered path
- prepared or index-bound query values for repeated-search efficiency
- optional sparse term-frequency input type for pretokenized corpora
- richer multilingual normalization beyond the current English +
  Latin-diacritic slice
- phrase-optimized positional storage
- raw-text fragment extraction beyond the current token-stream
  presentation helpers
- broader end-to-end churn automation for the v2 maintenance path

This is a usable extension for controlled environments and further
integration work, but it is not yet a fully transparent drop-in text
search index in the PostgreSQL planner.

## Future Work

The staged feature-completion roadmap for `psql_bm25s` is complete. The
remaining work is future-oriented rather than unfinished core
functionality.

The list below is ordered by a combination of:

- relevance to the current architecture
- likely user-visible value
- performance impact
- implementation risk and difficulty

Recent comparative studies against VectorChord-BM25 and ParadeDB refined
these priorities. The list below keeps only ideas that improve
`psql_bm25s` without abandoning its current `bm25s`-aligned core.

### 1. V2 index maintenance for mutable database workloads

Priority: highest  
Difficulty: high  
Why first:

- this is now the most important architectural gap for database-style
  workloads with frequent churn
- the current branch already has the exact-stats storage foundation
- it is the most likely place to improve write behavior without giving
  up the current query-speed advantage

The preferred direction remains:

- immutable base index
- small delta segment
- threshold merge / consolidation

This must stay `bm25s`-aligned at the ranking-semantic level and should
only proceed if `_result(...)` query performance remains first-class.

### 2. Stronger differential fuzzing and randomized correctness tests

Priority: highest  
Difficulty: low to medium  
Why first:

- it is the safest next investment before deeper AM work
- it directly protects ranked scans, phrase verification, and filtered
  retrieval from planner/executor edge-case regressions
- it improves confidence without changing query semantics or hot-path
  performance

This should compare indexed paths against brute-force or index-disabled
reference execution across randomized insert, delete, refresh, filter,
and phrase scenarios.

### 3. Prepared and index-bound query values

Priority: very high  
Difficulty: medium  
Why next:

- it is the cleanest API improvement suggested by both ParadeDB and
  VectorChord-BM25
- it can reduce repeated parsing and marshalling on repeated searches
- it makes corpus-dependent BM25 semantics more explicit
- it creates a better foundation for future SQL/operator work

The goal is to add prepared query values and explicit index-bound query
objects without changing the canonical exact BM25 path. The
`_result(...)` family should remain the ground-truth retrieval API.

### 4. Broader filtered ranked scans and clearer Top-K diagnostics

Priority: very high  
Difficulty: medium to high  
Why next:

- it is the most valuable performance-facing SQL improvement still close
  to the current design
- it extends work that already exists for `@@` plus ordered `<=>` scans
- it can improve `ORDER BY ... LIMIT k` correctness and efficiency when
  extra quals are present
- ParadeDB in particular shows the value of making Top-K requirements
  and filtered fast paths visible to users

The goal is to broaden filtering inside the native AM/executor path
without falling back to SQL/SPI-heavy execution, and to expose clearer
introspection for when ordered and filtered ranked scans are active.

### 5. Better native APIs for pretokenized corpora

Priority: high  
Difficulty: medium  
Why it matters:

- large pretokenized corpora are awkward when represented only as
  repeated-token arrays
- an optional sparse term-frequency SQL type could reduce ingestion
  overhead and make external preprocessing pipelines cleaner

This should be optional. `int4[]` and `text[]` should remain the simple
default APIs.

### 6. Richer tokenizer and normalization profiles

Priority: medium  
Difficulty: medium to high  
Why later:

- it is useful, but less central than retrieval-path and API work
- ParadeDB demonstrates real value in richer tokenizer configuration and
  query-time preprocessing
- language-specific stemming and stopword handling expand the surface
  area quickly, so this must remain incremental

The likely direction is incremental expansion beyond the current
English + Latin-diacritic slice, along with cleaner tokenizer-profile
style APIs. External tokenizer ecosystems should remain optional rather
than mandatory.

### 7. Future index-format research for phrase-heavy
workloads

Priority: medium  
Difficulty: high  
Why later:

- current phrase support is exact and usable
- its main cost is bounded heap verification, not correctness
- improving phrase throughput significantly likely requires positional
  storage or another format-level change
- mutable storage is now its own top-priority v2 workstream above
- phrase-heavy optimization remains a separate format question

If a future format revision is explored for phrase-heavy workloads, it
is the right point to evaluate positional storage or block-max style
pruning ideas. That should remain explicit research, not a silent
replacement for the current `bm25s`-aligned core.

### 8. Richer presentation helpers beyond token-stream output

Priority: lower  
Difficulty: medium  
Why last:

- current highlight/snippet helpers already cover the token-stream case
- raw-text fragment extraction is useful, but it is less central than
  ranking correctness, ranked-scan behavior, and query/API work

Any expansion here should avoid polluting the retrieval hot path.
