# Index Policy

`ii42` uses one public maintenance switch:
`consistency`. The option selects the contract between write cost, query
freshness, and automatic convergence.

For the complete `CREATE INDEX ... WITH (...)` parameter reference, see
[Index Parameters](index-parameters.md).

## Exact-BM25 Consistency Policies

This table describes `sae=false`, where exact lexical and tombstone delta
layers can preserve committed BM25 behavior before consolidation.

| Policy | Best Fit | Query Contract | Write And Convergence | Optional Parameters |
| --- | --- | --- | --- | --- |
| `realtime` | Default for ordinary mutable tables.<br>Committed writes should be searchable immediately. | Exact committed BM25 semantics through snapshot-filtered base-plus-delta reads.<br>Unrepresentable same-transaction state fails closed. | Appends exact delta/debt in transaction callbacks; replacement is post-transaction maintenance.<br>`INSERT`, `UPDATE`, `DELETE`, and `VACUUM` participate automatically. | `auto_rebuild_threshold`<br>`auto_rebuild_delta_bytes`<br>`auto_rebuild_churn_ratio` |
| `eventual` | Large RAG and AI knowledge-base tables.<br>Read/write latency matters more than immediate BM25 freshness. | Query-first and responsive.<br>May return stable base-index results while maintenance catches up. | Records durable debt.<br>Bounded workers or schedulers converge the index later. | `auto_rebuild_threshold`<br>`auto_rebuild_delta_bytes`<br>`query_overlay_max_records`<br>`query_overlay_max_bytes` |
| `manual` | Mostly static corpora, benchmarks, and explicit refresh jobs. | Reads the current base index.<br>Emits a stale-index `NOTICE` when pending stale state exists. | Marks stale with lightweight counters.<br>No self-triggered maintenance. | Usually none.<br>Use explicit maintenance APIs or an external scheduler. |

## Semantic-Enabled Policy Specialization

`sae=true` uses the same three `consistency` values, relation, tombstones,
manifest, generation state, and maintenance APIs. Automatic policies use the
same relation-owned unified delta. Realtime records are complete when appended;
eventual records progress from lexical-pending to a matching semantic
completion. Neither policy creates a semantic side delta:

| Policy | Semantic-enabled contract | Valid maintenance parameters |
| --- | --- | --- |
| `realtime` | A changed row is compiled into one complete unified delta record. Committed records are immediately exact through heap-MVCC-filtered base-plus-delta reads; bounded background maintenance compacts them without re-encoding. | `auto_rebuild_threshold`, `auto_rebuild_delta_bytes` |
| `eventual` | A changed row appends an exact lexical-pending record without model inference. Lexical results are query-visible after commit; the worker completes semantic postings in bounded batches, then compacts base, delta, and tombstones into one generation. | `auto_rebuild_threshold`, `auto_rebuild_delta_bytes` |
| `manual` | Like manual BM25, writes mark the generation stale without storing a query overlay. Explicit maintenance rebuilds the complete index. | none |

When the active SAE generation is healthy and its runtime contract still
matches, automatic compaction reads the immutable base, unified delta, and
tombstones directly. It does not scan source text or invoke the document
encoder again. The compactor still rebuilds corpus-derived IDF, semantic
budget, impact-head, rank, and inverted-posting structures from the persisted
per-document rows. Explicit full rebuilds and recovery from stale, corrupt, or
contract-incompatible state use the heap and infer every live document.

Semantic candidate traversal validates physical TIDs against the active PostgreSQL
snapshot. A committed delete therefore cannot consume a returned top-k slot
before VACUUM records delete debt. This visibility check is candidate-bounded;
it does not allocate a corpus-sized TID array per query.

## Policy Details

### `realtime`

Use `realtime` for mutable tables where results must reflect committed writes
immediately. This is the default and is closest to PostgreSQL's usual index
freshness expectation.

Internally, the index appends exact mutation records and maintenance debt.
`PRE_COMMIT` and `PRE_PREPARE` never publish a replacement generation.
Canonical reads apply the statement snapshot to base plus delta, then perform
replacement-chain pruning. Ordinary post-transaction maintenance publishes
shared delta layers or folds committed debt. If a text-like payload cannot fit
the compact BM25 delta format, the transaction records stale counter debt. A
same-transaction query cannot reconstruct that state exactly and fails closed;
after commit, maintenance rebuilds it from the heap.

For `sae=true, consistency=realtime`, the write path first compiles one
complete unified posting record. For `sae=true, consistency=eventual`, it
instead appends an exact lexical-pending record and leaves semantic encoding to
maintenance. In both modes, committed records become externally visible
through the exact shared unified delta; uncommitted, aborted, and prepared
records remain hidden by heap MVCC. Foreground commits never rewrite the full
generation.

`INSERT`, `UPDATE`, `DELETE`, and `VACUUM` participate in automatic
maintenance. Repeated writes in one top-level transaction are encoded in
bounded batches. The physical delta remains append-only across abort and
savepoint rollback, while later compaction reclaims records that have no live
heap tuple. Pending document copies use independently reclaimable transaction
contexts; a failed savepoint drops them immediately rather than retaining
inactive rows until the outer transaction ends.

### `eventual`

Use `eventual` for large RAG and AI knowledge-base tables where foreground
read/write latency matters more than immediate compaction.

Internally, the index is query-first. Writes record durable maintenance debt,
but foreground queries and writers do not perform long rebuilds. Small pending
deltas can be overlaid; larger or unstable pending state returns the stable
base index and converges later. For `sae=false`, if one changed row is too
large for the delta page format, `eventual` skips that exact payload, marks the
index stale, and leaves convergence to background or explicit maintenance.

Queries stay responsive by design. They use bounded overlays when cheap and
otherwise return base-index results with maintenance debt left for convergence.
`query_overlay_max_records` and `query_overlay_max_bytes` are foreground query
budgets only; exceeding them does not by itself trigger a full background
rebuild. Use `auto_rebuild_threshold` and `auto_rebuild_delta_bytes` to control
when background workers should consolidate the durable delta. Short-term stale
BM25 results are allowed.

That base-only fallback applies to `sae=false`. For `sae=true`, every committed
lexical-pending record, semantic completion, and tombstone is part of the
current progressive query surface. Queries traverse an exact shared unified
delta cache and never silently drop that declared state or scan the complete
base corpus. Every insert, delete, update, or completion requires the complete
current delta identity; an older prefix is never accepted as current. A miss
wakes a targeted bounded publisher and waits up to
`ii42.sae_delta_cache_wait_timeout`, then fails closed instead of building a
backend-local copy.

The only local semantic exception is read-your-writes inside the transaction
that modified the index. That transaction builds an exact, snapshot-pinned
local view and never publishes it. Other backends still require the shared
arena and cannot observe uncommitted records.

SAE deployments must load `ii42` through `shared_preload_libraries` and
configure a positive `ii42.shared_generation_cache_size`. That starts the
shared runtime, arena, and timer-based catch-up supervisor. Each worker
maintains at most one due index, exits, and uses advisory locks to avoid
duplicate work on the same index. Urgent and stale work is considered first;
within that state, query visibility precedes semantic completion, structural
convergence, and optional workload folds. A database-local fairness cursor
rotates service within each action class. BM25-only deployments may still use
lightweight touch wakeups without shared preload. External schedulers use the
same classifier and comparator through the maintenance helpers. Canceled
maintenance before the final swap is retryable and leaves the old index plus
debt intact.

For `sae=true`, every changed text value appends its exact lexical posting map
and a semantic-pending identity before commit, without invoking the document
model. Queries score the active base plus visible lexical-pending records,
matching semantic completions, and tombstones. The worker drains pending
semantic work first; larger compaction runs only after the eligible prefix is
complete and may require a later committed maintenance phase. An obsolete
completion is retired rather than attached to a newer tuple version.
`auto_rebuild_threshold` and `auto_rebuild_delta_bytes` control compaction, not
foreground encoding. When the byte threshold is unset, it self-sizes to the
smaller of 256 MB and one sixteenth of arena capacity, with a 64 KB floor. This
leaves headroom for the observed 7x-12x expansion from durable delta bytes to
the compiled shared-cache representation. Admission failure also forces
compaction so an oversized volatile cache cannot starve queries indefinitely.
An SAE mutation whose lexical-pending record cannot fit the durable record
format fails the write; it is never committed without its declared lexical
state and semantic-pending identity.

### `manual`

Use `manual` for mostly static corpora, benchmark runs, one-shot imports, or
deployments that refresh indexes explicitly.

Internally, writes do not record queryable delta payloads or delete tombstones.
`INSERT` and `UPDATE` mark the index stale and may increment lightweight
pending-write counters. `VACUUM` marks stale for deletes. The base index remains
readable until an explicit maintenance job rebuilds it.

Queries return the current base-index result and emit a stale-index `NOTICE`
when the index has pending stale state. Results are usable, but they are not
fresh until maintenance runs.

No self-triggered background maintenance runs for this policy. Use
`ii42_index_maintain(...)`, `ii42_index_try_maintain(...)`,
`ii42_index_refresh(...)`, or `REINDEX INDEX` on an explicit schedule.

## Defaults and Valid Parameters

When `consistency` is omitted, `ii42` uses `realtime`. This matches the
PostgreSQL default expectation that committed writes should be visible to later
queries without opting into stale results.

Maintenance reloptions are validated against the selected consistency policy.
Only explicitly supplied reloptions are checked; internal default values do not
make unrelated parameters active.

For `sae=false` the validation matrix is:

| Policy | Valid maintenance parameters | Invalid maintenance parameters |
| --- | --- | --- |
| `realtime` | `auto_rebuild_threshold`, `auto_rebuild_delta_bytes`, `auto_rebuild_churn_ratio` | `query_overlay_max_records`, `query_overlay_max_bytes` |
| `eventual` | `auto_rebuild_threshold`, `auto_rebuild_delta_bytes`, `query_overlay_max_records`, `query_overlay_max_bytes` | `auto_rebuild_churn_ratio` |
| `manual` | none | all automatic-maintenance, overlay, and worker parameters |

For `sae=false`, the default realtime thresholds are all disabled:

- `auto_rebuild_threshold = 0`
- `auto_rebuild_delta_bytes = 0`
- `auto_rebuild_churn_ratio = 0.0`

That preserves the original eager strong-consistency behavior unless the user
explicitly chooses deferred realtime consolidation.

For `sae=true`, both automatic policies default to:

- `auto_rebuild_threshold = 50000`
- a self-sized `auto_rebuild_delta_bytes` threshold, capped at 256 MB and one
  sixteenth of the shared arena, with a 64 KB floor

An explicit count or byte threshold overrides the corresponding default.
`auto_rebuild_churn_ratio` remains BM25-only.

The default eventual overlay limits are intentionally conservative:

- `auto_rebuild_threshold = 50000`
- `auto_rebuild_delta_bytes = 0`
- `query_overlay_max_records = 50000`
- `query_overlay_max_bytes = 16777216`

For `sae=false`, these defaults allow bounded committed deltas to stay searchable before
convergence and bound foreground query work by record and byte size. The
rebuild thresholds are deliberately separate from the query overlay limits so
large indexes do not rebuild a multi-gigabyte active generation merely because
a small delta became too expensive to merge inline. Global maintenance scheduling is
controlled by `ii42.maintenance_worker_limit` and
`ii42.maintenance_timer_interval_ms`; shared-preload startup warmup is
controlled separately by `ii42.preload_timer_interval_ms` so maintenance
throttling does not delay resident-cache warmup. Set them in
`postgresql.conf` and reload or restart PostgreSQL. Set
`auto_rebuild_threshold = 0` explicitly only when the lowest write-path payload
cost is more important than short-term delta searchability.

## Scenario Presets

Default realtime index:

```sql
CREATE INDEX docs_body_bm25_idx
    ON docs USING ii42 (body)
    WITH (
        consistency = 'realtime'
    );
```

Query-first knowledge-base index:

```sql
CREATE INDEX docs_body_bm25_idx
    ON docs USING ii42 (body)
    WITH (
        consistency = 'eventual'
    );
```

Manual-refresh index:

```sql
CREATE INDEX docs_body_bm25_idx
    ON docs USING ii42 (body)
    WITH (
        consistency = 'manual'
    );
```

## Maintenance Mechanics

Every index stores maintenance metadata on its metapage:

- `pending_write_tuples`
- `pending_delete_tuples`
- `delta_records`
- `delta_bytes`
- `stale`
- `rebuild_count`

Realtime and eventual policies may also store exact relation-owned delta
payloads. BM25-only records contain the source representation needed for an
exact lexical overlay. Semantic-enabled realtime records contain complete
lexical-plus-semantic posting maps. Eventual records progress through exact
lexical-pending, semantic-completion, quarantine, and retirement states. All
use the same outer delta pages, tombstones, counters, and generation ownership.
Manual policy does not store queryable delta payloads or materialize delete
tombstones; its counters are only stale-state signals for explicit refresh
tooling.

Each automatic-policy append updates the delta page and metapage counters in
one PostgreSQL Generic WAL record. Their matching page LSN is a lifecycle gate:
crash recovery cannot expose delta bytes without the corresponding extent,
record count, byte count, and maintenance debt.

Query acceleration does not change this ownership. BM25 may derive a
`LEXICAL_DELTA_CACHE`; semantic-enabled indexes derive a
`UNIFIED_DELTA_CACHE` containing lexical and semantic postings together. These
immutable local/shared values are keyed by the exact relation generation and
delta identity, contain mutation-proportional data, and are discarded across
restart. They are not relations, WAL state, scheduler targets, or independent
publication generations.

For BM25-only text-like indexes, eventual consistency has an important write-path
optimization: when PostgreSQL reports that an indexed value is unchanged,
`ii42` can skip storing a full delta payload and batch lightweight debt
until commit. This is the path intended for large backfills that update
non-indexed columns on knowledge-base tables.

`DELETE` cleanup is synchronized through normal PostgreSQL `VACUUM`. Automatic
policies use the relation-owned tombstone stream. Semantic-enabled queries also
check candidate TIDs against the current snapshot immediately, so deleted rows
cannot consume top-k slots before VACUUM materializes the tombstone. In manual
policy, VACUUM marks the index stale.

The VACUUM callback reads only the generation's ordinal-to-TID identity prefix
and existing tombstone identifiers. It does not decode the BM25 payload,
unified posting pages, or allocate a corpus-sized deleted-row bitmap. The
identity pass is still O(indexed documents), so delete-heavy, very large
indexes should budget autovacuum time accordingly and use eventual maintenance
to keep foreground compaction out of the write path. VACUUM pins the generation
writer barrier before reading that identity prefix and keeps it through
tombstone publication. PostgreSQL cannot recycle a dead tuple's TID before the
corresponding old posting is hidden.

## Parameters

Core policy parameter:

| Parameter | Default | Applies to | Meaning |
| --- | --- | --- | --- |
| `consistency` | `'realtime'` | all indexes | Selects the maintenance contract: `'realtime'`, `'eventual'`, or `'manual'`. |

Automatic maintenance debt parameters:

| Parameter | Default | Applies to | Meaning |
| --- | --- | --- | --- |
| `auto_rebuild_threshold` | `0` for BM25 realtime, `50000` for eventual and automatic SAE | BM25 realtime/eventual; semantic-enabled realtime/eventual | Pending write/delete count that makes consolidation due. |
| `auto_rebuild_delta_bytes` | `0` for BM25; self-sized for automatic SAE | BM25 realtime/eventual; semantic-enabled realtime/eventual | Pending durable-delta byte threshold. An unset automatic SAE value derives from shared arena capacity; an explicit value overrides it. |
| `auto_rebuild_churn_ratio` | `0.0` | BM25 realtime | Pending changes divided by indexed document count. |

Eventual query parameters:

| Parameter | Default | Applies to | Meaning |
| --- | --- | --- | --- |
| `query_overlay_max_records` | `50000` | BM25 eventual | Maximum pending delta records a query may merge inline. `0` disables inline overlay. |
| `query_overlay_max_bytes` | `16777216` | BM25 eventual | Maximum pending delta bytes a query may merge inline. `0` disables inline overlay. |

These parameters can only be explicitly set when
`consistency = 'eventual'`. They do not weaken realtime query behavior.

Shared-preload parameters:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `auto_preload` | `0` | Best-effort shared-preload priority. `0` disables proactive background preload only. Positive values mark the index for background preload when `ii42` is loaded through `shared_preload_libraries` and `ii42.shared_generation_cache_size` is positive. Larger values are attempted first; equal values have no ordering guarantee. |

`auto_preload` is independent of `consistency`: it controls proactive immutable
generation residency, not write/query freshness. For BM25-only indexes in a
shared-preload deployment, frontend queries first try the shared-preload tier.
DSM-eligible large generations remain required-share and error if no shared
tier can publish them, which avoids one large private copy per backend in
connection-pool deployments. Small non-DSM BM25 generations still prefer
shared-preload, but may fall back to backend-local decoding only after shared
attach/wait/publish plus eligible pressure eviction cannot admit them. Marked
BM25 indexes wait for the background preloader when possible; unmarked indexes
wait for an active shared publisher when one exists or publish a first-use
generation into the shared tier themselves. Without shared-preload, this
ordinary lazy DSM/backend-local behavior applies only to BM25-only indexes.
SAE indexes require shared-preload and a positive arena; they never use this
private fallback.
The shared-preload resident registry is sized automatically from the configured
arena, so there is no separate startup preload batch limit beyond arena
admission.

Global maintenance GUCs:

| GUC | Default | Meaning |
| --- | --- | --- |
| `ii42.maintenance_worker_limit` | `1` | Extension-level worker cap, clamped to PostgreSQL `max_worker_processes`. |
| `ii42.preload_timer_interval_ms` | `1000` | Shared-preload warmup interval. Each warmup cycle drains all currently due marked indexes in priority order; values below `1000` are clamped to one second. |
| `ii42.maintenance_timer_interval_ms` | `60000` | Rebuild/catch-up interval and no-preload touch cooldown; values below `1000` are clamped to one second. |
| `ii42.maintenance_rebuild_memory_budget` | `32768MB` | Automatic rebuild memory admission budget. Workers use the standard in-memory builder only when its estimate has substantial headroom and the active payload is small enough for the in-memory path, fall back to compact for smaller medium payloads, then to the spill builder, and skip with `reason=memory_budget` when no estimate fits. |
| `ii42.sae_delta_cache_wait_timeout` | `30000ms` | Bounded semantic-query wait for the exact shared delta cache; timeout fails closed. |

These GUCs are global `SIGHUP` settings. Configure them through PostgreSQL
configuration and reload or restart the server; they are not per-index
reloptions and are not meant to be adjusted per query session.

Example service configuration:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_generation_cache_size = '64GB'
ii42.maintenance_worker_limit = 1
ii42.preload_timer_interval_ms = 1000
ii42.maintenance_timer_interval_ms = 60000
ii42.maintenance_rebuild_memory_budget = '32768MB'
```

Equivalent SQL configuration for a running cluster:

```sql
ALTER SYSTEM SET ii42.shared_generation_cache_size = '64GB';
ALTER SYSTEM SET ii42.maintenance_worker_limit = '1';
ALTER SYSTEM SET ii42.preload_timer_interval_ms = '1000';
ALTER SYSTEM SET ii42.maintenance_timer_interval_ms = '60000';
ALTER SYSTEM SET ii42.maintenance_rebuild_memory_budget = '32768MB';
SELECT pg_reload_conf();
```

`pg_reload_conf()` applies the four maintenance and timer settings. The
`shared_generation_cache_size` value is recorded by `ALTER SYSTEM` but does not
take effect until PostgreSQL restarts. It also requires `ii42` in
`shared_preload_libraries`, which is itself a restart-level deployment change.

Indexes opt into proactive warmup with a reloption:

```sql
ALTER INDEX docs_bm25_idx SET (auto_preload = 1);
```

`auto_preload` changes residency priority only. It does not make an index
fresher or change scoring. Rebuild eligibility still comes from stale/pending
maintenance state plus the automatic builder admission rules below.

## Automatic Builder Selection

`maintenance_rebuild_memory_budget` deliberately prefers query stability over
automatic convergence. Automatic maintenance evaluates builders in this order:

| Builder | Automatic admission condition | Operational intent |
| --- | --- | --- |
| `incremental_unified` | The SAE base is healthy, complete, and compatible with the current runtime contract. | Rebuilds one generation from persisted base rows, delta rows, tombstones, and MVCC TID visibility. It performs no document inference or source-text scan. |
| `semantic_stream` | Model-backed retained document maps, `work_mem`, and bounded encoder state fit the budget. | Unified posting pairs, impact-head starts, sort runs, and compact payload use PostgreSQL temporary files; publication is page-streamed. |
| `standard` | `standard_estimated_bytes <= budget_bytes * 0.60` and active payload is below the standard-builder payload cap. | Fast path for genuinely small indexes with large memory headroom. |
| `compact` | Standard was rejected, `compact_estimated_bytes <= budget_bytes * 0.75`, and active payload is below the compact-builder payload cap. | Lower-memory in-memory path for smaller medium indexes. |
| `spill` | Compact was rejected and `spill_estimated_bytes <= budget_bytes`. | Default safe path for large indexes; spills term entries to PostgreSQL temp files and streams publish. |
| skip | Spill estimate also exceeds `budget_bytes`. | Keep the readable resident generation and report `reason=memory_budget`. |

`incremental_unified` uses the same bounded semantic-stream workspace admission
but consumes persisted posting rows instead of encoder output.
`semantic_stream` is selected independently of the BM25 builder ladder. The
standard and compact payload caps are hard-coded safety rails in addition
to the budget headroom. They prevent large payloads from entering builders with
known live-memory overlap or PostgreSQL single-allocation risk. The current
code uses a standard-builder cap of `1GB` active payload and a compact-builder
cap of `512MB` active payload. Larger payloads go directly to spill when the
spill estimate fits.

The estimates are coarse by design:

| Estimate field | Formula | What it approximates |
| --- | --- | --- |
| `spill_estimated_bytes` with `semantic_stream` | `2 * (identity bytes + document-start bytes) + work_mem + 32MB` | Power-of-two growth of retained O(documents) maps, external-sort memory, and bounded batch/SPI state. Semantic posting bytes are spilled, not multiplied as resident memory. |
| `standard_estimated_bytes` | `active_payload_bytes * 6` | Raw docs, term stats, COO arrays, CSC arrays, serialized bytes, and allocator overhead. |
| `compact_estimated_bytes` | `active_payload_bytes * 4` | Compact term entries plus final arrays and publish state. |
| `spill_estimated_bytes` | `active_payload_bytes * 2` | Final arrays and streaming publish state after term entries move to PostgreSQL temp files. |

The extra `40%` standard-builder and `25%` compact-builder budget headroom is
intentional. Rebuild RSS includes allocator fragmentation, PostgreSQL executor
state, shared-buffer effects, and resident shared-preload pressure that are
not perfectly captured by the payload multipliers. If a host shows rebuild RSS
too close to the configured budget, lower the budget or let the headroom push
more work to spill.

Automatic maintenance and explicit operator rebuilds differ in two important
ways. Automatic workers skip when no builder fits the budget, and healthy SAE
indexes use `incremental_unified` without re-encoding the corpus. Explicit
`CREATE INDEX` / `REINDEX` always scans and derives the complete live corpus
because the operator requested a controlled rebuild; if no builder is
admitted, it emits a `NOTICE` and uses the bounded `semantic_stream` or BM25
spill builder.

The skip result includes `standard_estimated_bytes`,
`compact_estimated_bytes`, `spill_estimated_bytes`, and `budget_bytes`; use
those fields to decide whether the configured budget is intentionally
protective or too low for the deployment. For `semantic_stream`, the spill
estimate is the semantic workspace estimate and the standard/compact fields are
zero. BM25 spill moves term entries to PostgreSQL temp files and streams
publication; semantic stream spills posting pairs, head starts, sort runs, and
the compact payload.

Inspect current state and the selected automatic builder with:

```sql
SELECT ii42_generation_cache_state('docs_bm25_idx'::regclass);
```

For a compact fleet view:

```sql
SELECT
    n.nspname || '.' || c.relname AS index_name,
    ii42_generation_cache_state(c.oid) AS state
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_am am ON am.oid = c.relam
WHERE am.amname = 'ii42'
ORDER BY n.nspname, c.relname;
```

The state string includes `rebuild_builder`, `standard_estimated_bytes`,
`compact_estimated_bytes`, `spill_estimated_bytes`, `rebuild_budget_bytes`,
`payload_health`, `shared_preload_resident`, `active_background_workers`,
`active_preload_workers`, and `active_index_maintenance_workers`.
`active_background_workers` is the shared worker-slot count;
`active_index_maintenance_workers` counts only workers currently rebuilding or
maintaining an index.
Maintenance API results include the same builder name when a rebuild actually
runs.

Online publish distinguishes true stale data from heap-TID freshness debt.
Concurrent `indexUnchanged` updates can advance pending counters without
materialized delta text because the indexed values did not change. Automatic
SAE compaction resolves the old base TID through its HOT chain and folds that
counter-only debt into the replacement without source-text inference.
BM25-only eventual indexes may also carry oversized text payloads as pending
freshness debt for the next threshold-driven rebuild. SAE changes never use
that lossy fallback: realtime must durably append the complete unified record,
while eventual must durably append the exact lexical state and
semantic-pending identity before commit.

## Maintenance APIs

- `ii42_index_details(regclass)` reports index metadata, consistency
  mode, pending writes, pending deletes, delta records, delta bytes, rebuild
  count, stale state, and active maintenance policy parameters as structured
  columns.
- `ii42_index_policy_recommend(regclass, profile text DEFAULT
  'balanced')` returns a structured recommendation for a workload profile. It
  is advisory only and does not mutate the index.
- `ii42_index_maintain(regclass)` rebuilds when pending or stale state
  exists, and otherwise returns a no-op result.
- `ii42_index_try_maintain(regclass)` is the non-blocking scheduler
  primitive. It returns retryable no-op results when locks are busy or the
  staged payload is invalidated by non-tail-compatible concurrent changes.
- `ii42_index_maintain_due(max_indexes integer DEFAULT 1)` scans due
  automatic-policy (`realtime` and `eventual`) indexes owned by the current
  role in the current database and calls the same non-blocking maintenance
  primitive. It shares the built-in worker's native classifier and order:
  query visibility, semantic completion, structural convergence, then optional
  workload fold, with urgent/stale state and database-local fairness applied
  consistently.
- `ii42_index_refresh(regclass)` forces a refresh of the named index.
- `ii42_generation_cache_clear()` clears backend-local cache state and
  best-effort volatile shared-generation descriptors.
- `ii42_generation_cache_state(regclass)` reports the observable
  generation key, shared-cache eligibility, descriptor validity, and mapped
  shared memory size for one index.
- `ii42_generation_cache_preload(regclass)` warms the best available
  generation-cache tier for one index before application traffic arrives.

For query-first eventual indexes, `ii42_index_try_maintain(...)` uses staged
generation maintenance. BM25 and SAE recovery/full-rebuild paths derive the
replacement from a normal MVCC heap snapshot. A healthy compatible SAE index
instead derives it from the persisted immutable generation plus the starting
unified delta, using the snapshot only to resolve live TIDs and tombstones.
Both paths stage the new generation in PostgreSQL-managed relation pages and
publish it with a small metapage switch. A crash before publish keeps the old
generation active; a crash after publish sees a complete new generation.
Maintenance first tries to reuse retired front pages behind a non-blocking
`AccessExclusiveLock` fence. Only this fenced retired prefix may receive a
replacement before the publication locks are acquired. If the fence is busy,
maintenance writes no staged pages; after obtaining the publication and
writer-barrier locks it uses the locked replacement path instead. Losing a
later non-blocking publication lock therefore cannot orphan an appended
replacement tail. The locked path writes the complete replacement and carried
tail before one manifest switch; it does not publish a base and then replay
tail records. Tail records, bytes, and pending debt consequently become visible
once and are not double-counted. If uncommitted writer deltas already exist, maintenance
skips and retries later so the build snapshot cannot accidentally clear
invisible delta records. If concurrent writes arrive during the build, online
maintenance carries the segmented delta tail forward when it can map the
records safely. The new base then remains non-stale and queries use the normal
bounded overlay. If tail mapping is not safe, the published base is marked
stale and a later full pass repairs it.

The same tail-handoff fence applies to semantic-enabled indexes. Realtime
unified records plus eventual lexical-pending, semantic-completion, quarantine,
retirement, and tombstone records that arrived after the replacement snapshot
are carried after the new base when they can be mapped safely. The metapage
switch publishes the identity map, unified posting base, carried delta,
tombstones, and metadata together. Unsafe or incompatible tails make the
attempt retryable or fail closed; they are never split into lexical and
semantic generations.

## Shared Generation Cache

Large immutable BM25 payloads may be decoded into a server-wide DSM-backed
generation cache. SAE base postings remain relation-owned and use PostgreSQL
shared buffers; their reconstructible mutable unified-delta cache and model
runtime use the postmaster-owned shared arena. The durable source of truth
always remains the PostgreSQL index relation.

For the full deployment model, connection-pool guidance, DSM behavior, and the
`shared_preload_libraries` arena, see
[Shared Generation Cache](shared-generation-cache.md).

The generation key includes:

- database OID
- index OID
- relfilenode locator
- index metapage version and flags
- `cache_epoch`
- payload sizes, document counts, pending-delta counters, and exact delta page
  extent
- runtime contract signature for semantic-enabled payloads

Backends attach to a shared generation only when the current metapage still
matches the descriptor. BM25-only small indexes may use a selected
backend-local path when no shared-preload arena is configured. DSM-eligible
large BM25 generations are share-required and never silently multiply private
copies across a connection pool. SAE is stricter: creation and query require a
postmaster-owned shared runtime and positive shared arena. Its base posting
pages use shared buffers, and its mutable unified-delta cache has no
ordinary backend-local or DSM fallback. A modifying transaction may construct
one exact non-published local read-your-writes view because a shared publisher
cannot see that transaction's uncommitted heap tuple.

Unified delta cache publication is single-flight per exact identity. A bounded
background publisher briefly fences append-only writers while it builds one
shared payload. Foreground queries attach that exact identity; if an append
advanced their prefix while they were waiting, they refresh the identity under
the same generation barrier and move to the new waiter. They never accept an
older prefix, build a private semantic cache, or scan the corpus. The accepted
32-backend cold-start gate records zero foreground builds and zero overlay full
scans.

An SAE reader opens the relation, acquires the shared generation barrier, and
only then reads the base manifest and exact delta identity. It retains that
barrier through cache acquisition. Online replacement follows the same lock
order and retries when the generation barrier is busy, so no query can combine
an old base with a new delta manifest. VACUUM XID normalization also tries this
barrier without waiting and safely defers when readers are active.

`REINDEX`, `ii42_index_refresh(...)`, blocking maintenance, and staged
eventual maintenance all publish a new observable generation key. Existing
readers keep using the generation they already attached to; new readers attach
the latest valid generation. BM25-only readers may reconstruct an eligible
local view from the relation. SAE readers use the relation-owned base pages and
an exact shared mutable cache. When shared-preload is enabled for BM25, or
required for SAE, old resident entries are retired after a rebuild and the
background worker warms marked `auto_preload` indexes again on a later preload
cycle. Standby servers use the same preload path for replicated generations,
but skip durable maintenance while in recovery. In recovery,
`ii42_index_refresh(...)`,
`ii42_index_maintain(...)`, `ii42_index_try_maintain(...)`, and
`ii42_index_maintain_due(...)` are no-op maintenance surfaces; this keeps
read-only replicas useful for hot shared-holder queries without letting a
backend or scheduler attempt primary-side rebuild work. Since replay does not
emit foreground work hints, the standby reconciles only `auto_preload` catalog
metadata at the greater of five seconds and the configured preload interval;
source rows are never scanned and relation pages remain read-only.

Operational notes:

- BM25 uses shared caching automatically for sufficiently large payloads;
  small BM25 indexes may retain the selected local path.
- SAE always requires shared-preload. Its relation-owned base remains in shared
  buffers, while mutable unified-delta entries occupy the bounded arena.
- `ii42_generation_cache_state(...)` is for diagnostics and tests; it is
  not needed in normal query paths.
- `ii42_generation_cache_state_json(...)` is the preferred scheduler and ops
  surface. Its `shared_holder_effective.*_covered` and
  `shared_holder_effective.*_publish_due` fields distinguish debt already
  served by current shared delta/tombstone generations from debt that still
  needs maintenance publication.
- For SAE, monitor `unified_delta_admission_misses`,
  `unified_delta_admission_miss_bytes`, and
  `last_unified_delta_admission_miss`. Admission pressure schedules compaction;
  it never enables a private-cache or full-scan fallback.
- Field-aware multicolumn indexes created with `field_aware = true` follow the
  same eventual shared-holder rules as ordinary token indexes. A hot resident
  field-aware base can serve weighted queries through the current shared
  lexical delta cache and tombstone entries. Uncovered debt wakes maintenance;
  if it remains within `query_overlay_max_*`, the current statement may also
  build one bounded lexical mini-index while the reusable shared cache
  publishes. Larger debt stays on the stable base path.
- `ii42_generation_cache_preload(...)` is useful in deployment hooks,
  rolling restarts, or scheduled warmup jobs for large connection pools.
- `ii42_generation_cache_clear()` is an operational cleanup tool. It can
  remove descriptors, but the next reader can always reconstruct from the
  index relation.
- For BM25, the first backend may still pay the cost to publish a generation,
  and DSM attach/mapping can dominate first-query latency.
- SAE foreground queries delegate missing exact mutable-cache publication to a
  bounded worker and wait or fail closed. Size the arena and maintenance worker
  capacity from observed write debt and admission diagnostics.
- Large BM25 connection pools may use DSM as the zero-configuration sharing
  tier. SAE has no zero-configuration product mode.

## Scheduling With pg_cron

`pg_cron` is optional. The extension can already wake a dynamic worker for
`eventual` indexes when committed write debt, VACUUM cleanup, or later query
traffic is observed. Use pg_cron only when you want a time-based maintenance
wakeup.

Minimal setup:

1. Add `pg_cron` to `shared_preload_libraries` and restart PostgreSQL.
2. Create `pg_cron` in the scheduling database.
3. Schedule one lightweight SQL maintenance command per target database.

For automatic-policy indexes, schedule the due-index helper:

```sql
SELECT ii42_index_maintain_due(2);
```

For `manual` indexes, schedule explicit index maintenance:

```sql
SELECT ii42_index_try_maintain('docs_body_bm25_idx'::regclass);
```

Use `ii42_index_maintain(...)` instead of
`ii42_index_try_maintain(...)` only when the scheduled job is allowed to
wait for the required locks. Manual indexes are not discovered by
`ii42_index_maintain_due(...)`; list them explicitly in the scheduled
SQL.

## Operational Guidance

- Use `realtime` unless there is a clear reason to trade freshness for
  foreground latency.
- Use `eventual` for large knowledge-base tables where short-term stale search
  results are acceptable and automatic convergence is desired.
- Use `manual` for static benchmark paths, one-shot imports, or systems where
  index refresh is controlled by an external job.
- Monitor maintenance with
  `ii42_index_details('index_name'::regclass)`.
- Prefer `ii42_index_try_maintain(...)` in unattended jobs because it is
  retryable and avoids waiting on busy locks.

Representative benchmark summaries are collected in
[Mutable Maintenance Benchmarks](performance/mutable-maintenance-benchmarks.md).
The archived detailed checkpoint report is stored in
[Index Maintenance Benchmark](performance/reports/index-maintenance-benchmark.md).
For the implemented segmented publish, catch-up, crash, preload, and
lower-memory rebuild design, see
[Reliable Maintenance and Generation Lifecycle](reliable-maintenance-preload-generations.md).
