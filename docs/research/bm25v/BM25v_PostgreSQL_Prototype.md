# BM25v PostgreSQL-Facing Prototype Plan

Status: external and `bytea` diagnostic SQL prototypes implemented

Branch: `bm25v`

Related design: [BM25v Design](BM25v_Design.md)

Storage follow-up: [BM25v PostgreSQL Storage](BM25v_PostgreSQL_Storage.md)

## Decision

The first PostgreSQL-facing BM25v prototype should be a diagnostic SQL surface
over an external `.bm25vseg` file, not an internal relation-backed storage
experiment.

This is a deliberate sequencing choice. The current harness already proves a
canonical segment format, strict header/layout validation, native file-backed
scan telemetry, all-query Python/native candidate-count parity, and
crash-atomic manifest publish/recovery. The next risk is PostgreSQL extension
integration, not catalog storage.

The first prototype should therefore answer:

- Can PostgreSQL call the native segment scanner safely?
- Can it validate the exact segment header/layout contract?
- Can it return rowsets with stable doc ids, scores, and diagnostics?
- Can it expose explain-style certificate details without planner coupling?
- Can it preserve the existing benchmark and correctness gates?

It should not yet answer:

- How should a BM25v index AM store segment files?
- How should BM25v WAL-log a generation publish?
- How should PostgreSQL pin old generations across concurrent readers?
- How should VACUUM, checkpoints, and catalog dependencies own the files?

Those are the next layer, after the diagnostic SQL prototype proves the native
scan and SQL ABI shape.

The first external-file prototype is now complemented by a narrow `bytea`
prototype. The `bytea` functions do not define the final storage layout; they
prove that PostgreSQL-owned bytes can flow through the same parser, scanner,
and SQL rowset contract without relying on server filesystem reads.

## Why External Segment First

### Lower Failure Surface

An external segment diagnostic function can reuse the existing `.bm25vseg`
writer, validator, inspector, and native scanner. It does not require a new
relfilenode layout, WAL resource manager, custom relation fork, or index AM
catalog contract.

That keeps the first PostgreSQL-facing step small enough to debug.

### Better Isolation

If the diagnostic function fails, the failure is local:

- invalid segment path;
- invalid header;
- unsupported segment version;
- scanner error;
- SQL result-shape bug.

If a relation-backed prototype fails, the failure can corrupt catalog state,
leak storage files, confuse VACUUM/checkpoint behavior, or create hard-to-debug
visibility and concurrency bugs before the scan contract is fully proven.

### Cleaner Benchmark Continuity

The native scanner already has a throughput guardrail. The diagnostic SQL
function can run against exactly the same segment file and query vector. That
makes regression simple:

```text
Python oracle -> serialized segment -> native scanner -> SQL diagnostic scan
```

The candidate-count and certificate checks should remain identical across the
chain before BM25v grows a physical index AM.

## Proposed Prototype Surface

```sql
SELECT *
FROM psql_bm25s_bm25v_segment_inspect('/tmp/generation.bm25vseg');
```

Expected shape:

- `generation_id bigint`
- `base_records bigint`
- `dimensions int`
- `levels int`
- `code_bytes_per_record int`
- `total_bytes bigint`
- `segment_to_full_vector_ratio double precision`

```sql
SELECT *
FROM psql_bm25s_bm25v_segment_query_l2(
    '/tmp/generation.bm25vseg',
    ARRAY[... ]::real[],
    10
);
```

Expected shape:

- `doc_id bigint`
- `rank int`
- `lower_bound real`
- `gate real`
- `generation_id bigint`

The query function should also expose aggregate diagnostics through a sibling
or optional explain function:

```sql
SELECT *
FROM psql_bm25s_bm25v_segment_query_l2_explain(
    '/tmp/generation.bm25vseg',
    ARRAY[... ]::real[],
    10
);
```

Expected diagnostics:

- scanned records;
- compressed bytes scanned;
- exact rerank count;
- full-vector bytes reranked;
- scalar/SIMD path used;
- certificate state;
- stop reason.

The same row shapes are available for database-owned bytes:

```sql
SELECT *
FROM psql_bm25s_bm25v_segment_query_l2_bytes(
    segment_bytes,
    ARRAY[... ]::real[],
    10
);
```

The `_bytes` inspect/query/explain functions accept a canonical V1 segment
payload stored in `bytea`. They are used by the storage prototype harness to
model an active generation table under normal PostgreSQL MVCC.

## Security And Deployment Constraints

External segment access must not become an unrestricted file-read primitive.

The diagnostic prototype should start with one of these constraints:

- superuser-only function;
- controlled directory GUC;
- extension-owned temporary directory;
- local development-only SQL not installed by default.

The implemented first prototype is superuser-only. The point is to validate
the storage and scanner contract, not to ship a general file API.

The functions are installed with the extension but are intentionally named with
the `psql_bm25s_bm25v_*` prefix to keep them separate from the stable BM25 API.
They should be treated as an engineering harness surface.

## Crash-Atomic Publish Model

The harness model is:

1. Write a generation segment to a temporary file.
2. Validate and fsync the segment.
3. Atomically rename the segment into place.
4. Write and fsync a manifest temporary file.
5. Atomically replace the active manifest.
6. Recover by trusting only the active manifest and removing uncommitted files.

Current crash points covered by tests:

- crash after segment temp write;
- crash after segment publish but before manifest publish;
- crash after manifest temp write.

All three recover to the old active generation. A normal replacement recovers
to the new generation and retires the old segment in the harness.

## PostgreSQL Storage Questions Deferred

The relation-backed design must answer these before implementation:

- Should segment bytes live in a relation fork, large object, TOAST table, or
  extension-owned file under PostgreSQL storage?
- What WAL record or transactional mechanism publishes the manifest?
- How do readers pin the old generation while a new one is published?
- When is it safe to remove old segment files?
- How does crash recovery distinguish committed and uncommitted generations?
- How do checkpoints and replication interact with segment files?
- What is the catalog state for dimensions, levels, metric, and generation id?

Until these are answered, relation-backed storage is premature.

## Completion Gate For This Stage

This stage is complete at the first smoke-test level:

- `psql_bm25s_bm25v_segment_inspect(...)` validates and reports the canonical
  V1 segment header/layout.
- `psql_bm25s_bm25v_segment_query_l2(...)` runs the same upper-gate candidate
  scan over the external segment file and returns stable rowsets.
- `psql_bm25s_bm25v_segment_query_l2_explain(...)` reports candidate count,
  compressed bytes scanned, rerank bytes, gate, path, certificate state, and
  stop reason.
- `scripts/test_bm25v_postgres_diagnostic.py` creates an isolated local
  PostgreSQL database, installs the extension, generates a temporary segment,
  checks SQL output against a Python reader over the same segment file, then
  checks the `bytea` path through a temporary generation table.
- `scripts/test_bm25v_postgres_generation_mvcc.py` checks the persistent-table
  MVCC publish model: uncommitted writers stay invisible, old repeatable-read
  readers keep their old generation, committed readers see the new generation,
  and rollback or connection-drop publish attempts leave the previous active
  generation intact.
- `scripts/test_bm25v_postgres_generation_crash.py` runs the same generation
  table shape inside a temporary PostgreSQL cluster and uses immediate
  postmaster stop/restart to prove committed generations survive while an
  in-flight replacement rolls back.
- `scripts/benchmark_bm25v_postgres_segment.py` records repeatable
  SQL/native/Python parity and timing for both external-file and `bytea`
  segment contracts.
- Invalid or non-canonical segments are rejected by both the Python validator
  and the SQL diagnostic reader.
- The implementation is optional and does not affect existing BM25 paths.

Only after this gate should BM25v move toward relation-backed storage or a
physical index AM. The next PostgreSQL-facing step is to decide whether the
`bytea` generation table should become an extension-owned catalog prototype
for cleanup/lifecycle testing, or whether the same immutable generation
contract should move directly into an index-relation page design.
