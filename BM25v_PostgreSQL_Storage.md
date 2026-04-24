# BM25v PostgreSQL Storage Plan

Status: storage design gate with first database-owned prototype slice

Branch: `bm25v`

Related:

- [BM25v Design](BM25v_Design.md)
- [BM25v PostgreSQL-Facing Prototype](BM25v_PostgreSQL_Prototype.md)
- [BM25v Index-Relation Storage](BM25v_Index_Relation_Storage.md)

## Purpose

The external `.bm25vseg` diagnostic SQL prototype proves the scanner ABI and
the serialized segment contract. It deliberately does not solve ownership,
WAL, replication, crash recovery, or concurrent reader lifetime inside
PostgreSQL.

This document defines the next storage design gate before BM25v grows a real
index access method.

## Non-Negotiable Invariants

- A committed index generation is immutable.
- Readers always see one complete committed generation.
- Publishing a new generation is crash-atomic.
- An interrupted build can leave discarded work, but not a half-published
  generation.
- Old generations are not removed while a reader can still reference them.
- The storage path must not require external filesystem files for ordinary
  database use.
- Existing `psql_bm25s` BM25 indexes and benchmarks must remain unaffected.

## Storage Options

### Option A: Extension-Owned External Files

This is closest to the current harness.

Pros:

- Simple scanner reuse.
- Easy large sequential reads.
- Easy to inspect with external tools.

Cons:

- PostgreSQL WAL does not automatically cover the segment bytes.
- Replication and base backups need custom integration.
- Crash recovery needs its own committed/uncommitted file protocol.
- Reader pinning and old-file cleanup need custom lifecycle management.

Decision:

Do not use this as the production storage path. Keep it for engineering
diagnostics only.

### Option B: Catalog Table With `bytea` Segments

A small internal table stores one row per generation:

```sql
generation_id bigint
index_oid oid
segment bytea
state text
created_at timestamptz
```

Publishing is ordinary PostgreSQL MVCC:

1. Insert a new generation row.
2. Validate the segment.
3. Mark it active in the same transaction, or insert an active-generation
   pointer row.
4. Commit.

Pros:

- WAL, crash recovery, replication, and backups are handled by PostgreSQL.
- Readers can use MVCC snapshots to see a complete generation.
- Failed builds roll back naturally.
- It is the smallest safe relation-backed prototype.

Cons:

- Large `bytea` values go through TOAST and may not match the final memory map
  or page layout.
- It can add extra copy/decode cost.
- It is a correctness prototype, not the final high-performance storage shape.

Decision:

Use this as the first relation-backed correctness prototype if we need a
database-owned storage step before the real index AM layout.

### Option C: BM25v Segment Pages Inside The Index Relation

The index relation stores segment bytes in ordinary PostgreSQL pages:

- metapage with active generation id and active segment root;
- generation directory pages;
- segment payload pages;
- optional block metadata pages;
- optional delta-tail pages.

Publishing writes all new generation pages first and updates the metapage last.
The metapage update is the publish boundary.

Pros:

- No external files.
- WAL, base backup, and replication can use normal relation storage.
- The layout can be optimized for sequential scan and future block skipping.
- It is the likely production target.

Cons:

- Requires careful buffer/page/WAL discipline inside the index AM.
- Reader pinning and old generation cleanup need explicit design.
- Page-level layout must handle segment sizes much larger than one page.
- More implementation surface than the external diagnostic prototype.

Decision:

This is the production target, but it should follow the diagnostic SQL
prototype and, if needed, a catalog-table correctness prototype.

## Recommended Sequencing

### Phase 1: External Diagnostic SQL

Current status: implemented.

This phase proves:

- strict segment validation;
- SQL ABI shape;
- SQL/native/Python parity;
- explain output;
- superuser-only file access boundaries.

It does not own storage.

### Phase 2: Database-Owned Correctness Prototype

Use a PostgreSQL-owned relation before implementing custom index pages.

Current status: implemented as a table-backed correctness prototype.

Recommended shape:

- internal extension table or index-local catalog table;
- `bytea` segment payload;
- active generation pointer;
- MVCC-visible publish;
- SQL function that reads from the stored generation instead of a file path.

The implemented diagnostic slice adds `bytea` reader/query/explain functions
that reuse the same strict segment parser and scanner as the external file
prototype:

- `psql_bm25s_bm25v_segment_inspect_bytes(...)`
- `psql_bm25s_bm25v_segment_query_l2_bytes(...)`
- `psql_bm25s_bm25v_segment_query_l2_explain_bytes(...)`

The smoke tests now cover two levels:

- `scripts/test_bm25v_postgres_diagnostic.py` creates a temporary
  PostgreSQL-owned generation table, inserts an active generation row, verifies
  file and `bytea` scans match the Python reader, then inserts a second
  generation and rolls it back to prove ordinary MVCC keeps the uncommitted
  generation invisible.
- `scripts/test_bm25v_postgres_generation_mvcc.py` uses a persistent
  generation table inside an isolated local database. It tests active
  generation replacement, uncommitted writer invisibility, repeatable-read
  readers continuing to see the old generation after commit, rollback publish,
  and connection-drop rollback.
- `scripts/test_bm25v_postgres_generation_crash.py` starts a temporary
  isolated PostgreSQL cluster, publishes generations into the same table
  shape, stops the postmaster with `pg_ctl -m immediate`, restarts it, and
  verifies committed generations survive while an in-flight replacement rolls
  back to the previous active generation.

Completion gate:

- a transaction rollback leaves no active generation for the rolled-back
  generation;
- crash during generation insert recovers to the previous active generation;
- concurrent readers see either old or new generation, never partial bytes;
- SQL/native/Python candidate parity remains true;
- existing BM25 benchmark paths do not change.

The current code satisfies the rollback, client-drop rollback, postmaster
crash/restart rollback, concurrent reader visibility, and SQL/native/Python
parity parts of this gate.

### Phase 3: Index-Relation Segment Pages

Move the same immutable generation concept into index pages.

Detailed design: [BM25v Index-Relation Storage](BM25v_Index_Relation_Storage.md)

Current status: V1 implemented as an experimental `bm25v` access method and
index-relation storage shell.

Implemented shape:

- `CREATE INDEX ... USING bm25v(segment)` creates a PostgreSQL-owned index
  relation with a BM25v metapage;
- `psql_bm25s_bm25v_index_publish(...)` writes immutable generation payload
  pages, a generation directory page, and finally publishes the metapage
  pointer;
- each generation directory records `publish_xid`, so readers can reject
  in-flight or aborted active generations and fall back to the previous visible
  generation;
- `psql_bm25s_bm25v_index_query_l2(...)` and explain variants read the visible
  generation from index pages and reuse the same strict scanner as the bytea
  prototype;
- `psql_bm25s_bm25v_index_compact(...)` rewrites the visible generation into a
  new relfilenode, so unreachable aborted-publish pages and older generation
  pages can be reclaimed without page-level free-list logic;
- smoke tests validate rollback, connection-drop rollback, committed publish,
  committed and rolled-back compaction, VACUUM safety, bytea/index query
  parity, and immediate-stop crash recovery.

Still required before this becomes a product path:

- page-level free-list cleanup or background asynchronous cleanup;
- replication/base-backup behavior;
- online rebuild and cancellation semantics.

Completion gate:

- metapage points only to committed generations;
- interrupted builds leave unreachable pages that explicit compaction can
  reclaim;
- readers pin or otherwise safely reference a generation until scan end;
- old generation cleanup is conservative and repeatable;
- benchmark parity holds against the external diagnostic scanner.

## Reader Lifetime Model

The hardest part is not writing the bytes. It is deciding when old bytes can be
removed.

The first safe design should be conservative:

- readers open the index and read the active generation id once;
- the generation id is held in scan-local state;
- cleanup never removes the newest previous generation immediately;
- cleanup only removes old generations older than a configured retention
  window or after a maintenance pass confirms no active backend can reference
  them.

The implemented V1 query functions hold an `AccessShareLock` on the index and
stream the selected generation through bounded page-range chunks. Header and
small quantization metadata are loaded once; record payloads are copied in
fixed-size chunks for the two-pass upper/lower-bound scan. Explicit compaction
takes `AccessExclusiveLock`, so it waits for active readers and cannot remove
the selected generation during a scan. This is deliberately conservative; it
avoids shared-memory reader counters in V1.

For the production index-page design, a better model may use shared-memory
reader counters by index OID and generation id. That should remain optional
until we know cleanup pressure is real.

## Publish Boundary

For index-relation pages, the publish boundary should be:

1. Write new generation payload pages.
2. Write generation directory pages.
3. Validate checksums/counts.
4. WAL-log or otherwise safely write the new pages.
5. Update the metapage active generation pointer last.

If PostgreSQL crashes before the metapage update, recovery sees the old
generation. If it crashes after the metapage update, recovery must see a
complete new generation.

## Current Recommendation

Do not jump from external `.bm25vseg` diagnostics directly to a production
index AM.

The next coding step should be one of:

- a persistent extension-owned `bytea` generation prototype if we want to
  prove catalog ownership and cleanup before index pages;
- the first index-relation skeleton described in
  [BM25v Index-Relation Storage](BM25v_Index_Relation_Storage.md) if we decide
  to move directly toward the production layout.

The high-performance target remains index-relation segment pages, not TOASTed
`bytea`. The current `bytea` diagnostic path is justified because it reduces
transactional-ownership risk before touching the index AM storage layer.
