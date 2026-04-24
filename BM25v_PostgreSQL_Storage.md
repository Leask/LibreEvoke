# BM25v PostgreSQL Storage Plan

Status: storage design gate

Branch: `bm25v`

Related:

- [BM25v Design](BM25v_Design.md)
- [BM25v PostgreSQL-Facing Prototype](BM25v_PostgreSQL_Prototype.md)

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

Recommended shape:

- internal extension table or index-local catalog table;
- `bytea` segment payload;
- active generation pointer;
- MVCC-visible publish;
- SQL function that reads from the stored generation instead of a file path.

Completion gate:

- a transaction rollback leaves no active generation;
- crash during generation insert recovers to the previous active generation;
- concurrent readers see either old or new generation, never partial bytes;
- SQL/native/Python candidate parity remains true;
- existing BM25 benchmark paths do not change.

### Phase 3: Index-Relation Segment Pages

Move the same immutable generation concept into index pages.

Required design before code:

- exact page types and headers;
- metapage publish record;
- generation directory format;
- old generation retention and cleanup;
- reader lifetime model;
- VACUUM interaction;
- WAL expectations;
- replication/base-backup behavior;
- online rebuild and cancellation semantics.

Completion gate:

- metapage points only to committed generations;
- interrupted builds leave unreachable pages that cleanup can reclaim;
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

- a catalog-table `bytea` generation prototype if we want to prove PostgreSQL
  transactional ownership first;
- a more complete index-page design document if we decide to skip the
  catalog-table prototype and go directly to production layout.

The high-performance target remains index-relation segment pages, not TOASTed
`bytea`. The `bytea` step is only justified if it reduces correctness risk
before touching the index AM storage layer.
