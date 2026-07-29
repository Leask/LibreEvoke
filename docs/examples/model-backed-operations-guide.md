# Unified Semantic Index Operations

The semantic-enabled route is one `ii42` index, not a model service plus a
corpus generation. PostgreSQL owns its complete lifecycle.

## Product Surface

| Operation | Interface |
| --- | --- |
| Build | `CREATE INDEX ... USING ii42 ... WITH (sae = true)` |
| Query | `ii42_search(...)` |
| Inspect | `ii42_index_options(...)`, `ii42_index_status(...)` |
| Maintain (index owner) | `ii42_index_maintain(...)` |
| Schedule (maintenance role) | `ii42_index_maintain_due(...)` |
| Rebuild | PostgreSQL `REINDEX` |
| Remove (index owner) | `ii42_index_drop(...)` or PostgreSQL `DROP INDEX` |

The extension keeps lower-level encoder and payload helpers private. An
application must not create or maintain semantic state outside the index.
Per-index maintenance and removal enforce PostgreSQL index ownership. The
global scheduler function is revoked from `PUBLIC` and should be granted only
to a trusted maintenance role that can satisfy those ownership checks.

## Build Policy

```sql
CREATE INDEX docs_search_idx
ON docs
USING ii42 (body)
WITH (
    sae = true,
    consistency = eventual,
    auto_rebuild_threshold = 1000,
    auto_preload = 1
);
```

The index uses `ii42.sae_model_path` unless `model_path` is supplied. Optional
`model`, `atom_space`, and `scoring_profile` values are validation overrides;
they must match the model manifest. They do not select another lifecycle.
The server must load `ii42` through `shared_preload_libraries` and configure a
positive `ii42.shared_generation_cache_size`. This is mandatory for SAE:
model sessions live only in the runtime worker pool, and mutable compiled delta
caches live only in the shared arena.

An ordinary `CREATE INDEX` holds PostgreSQL's normal table-level build lock and
blocks writes while it encodes the corpus. Use it for an offline initial load.
For an already writable table, use the same definition with `CONCURRENTLY`:

```sql
CREATE INDEX CONCURRENTLY docs_search_idx
ON docs
USING ii42 (body)
WITH (
    sae = true,
    consistency = eventual,
    auto_rebuild_threshold = 1000,
    auto_preload = 1
);
```

As with every PostgreSQL concurrent index build, run this statement outside an
explicit transaction block. It takes additional validation phases but permits
ordinary reads and writes while the initial generation is built.

### Monitor Long Builds

Semantic corpus encoding can make `CREATE INDEX` and `REINDEX` long-running
operations. Monitor them through PostgreSQL's standard progress view rather
than a separate ii42 publisher:

```sql
SELECT
    pid,
    relid::regclass AS source_table,
    index_relid::regclass AS index_name,
    phase,
    blocks_done,
    blocks_total
FROM pg_stat_progress_create_index
WHERE relid = 'docs'::regclass;
```

For an ii42 build, `blocks_done / blocks_total` is the portable progress
measure. PostgreSQL may report tuple counters as zero for a custom access
method, and a newly created `index_relid` may remain null until the transaction
publishes the index. The runtime-service status is an additional privileged
diagnostic for batch size and inference failures; it is not required by an
application or deployment monitor.

## Consistency

`realtime` encodes changed documents in bounded transaction batches and appends
complete unified records. Committed changes are exact through shared
base-plus-delta reads; background maintenance later compacts the relation
without re-encoding unchanged documents. Full builds and explicit `REINDEX`
use checkout-bounded encoder batches. One builder keeps at most two requests in
flight and applies completed results in source-row order; an error cancels both
before PostgreSQL unwinds the build. Individual application queries remain
immediate single-text runtime requests.

Transaction callbacks append complete records and debt only; neither
`PRE_COMMIT` nor `PRE_PREPARE` publishes a replacement generation. A semantic
reader opens the relation, pins one generation barrier, and then acquires the
matching base manifest and unified delta cache. It refreshes append-only delta
identity while retaining that generation. Online replacement retries rather
than mixing generations when the barrier is active.

Build batching is a throughput/latency deployment choice, not a query API
change. A healthy inference batch is not preempted merely because a query
arrives; cancellation and the liveness guard are failure recovery, not queue
priority. An offline build can therefore use the throughput-optimal checkout,
while an online `CREATE INDEX CONCURRENTLY` should use a checkout whose
`runtime_parameters.max_batch_size` keeps the measured inference window within
the application's latency budget. The pool reserves one healthy worker from
document work and one response slot from document admission, so queries can
execute concurrently rather than waiting behind every build batch. With the
default two workers, one document batch executes and the second in-flight
request waits. Three workers are the minimum for both build batches to execute
concurrently while preserving the query lane. The
model artifacts and scoring contract may be identical across these checkouts;
only the immutable runtime profile differs.

`eventual` makes foreground writes fast: it appends one relation-owned record
with the exact lexical posting map and a semantic-pending mutation identity,
without invoking the document model. Committed inserts and updates are
therefore briefly searchable through lexical evidence first. The ordinary
maintenance worker then encodes a bounded pending batch, appends matching
semantic completions to the same delta, and only afterward performs larger
compaction. Queries compose the published base, lexical-pending records,
semantic completions, and tombstones as one logical unified surface.

This is progressive consistency, not a lexical and semantic side-index design.
A newer update, delete, `REINDEX`, or model-contract change prevents an older
completion from becoming active. Healthy compaction reads the persisted
completed posting rows and performs no inference for unchanged documents.
Unresolved pending records are carried forward rather than discarded or
encoded synchronously by the writer.

`manual` never schedules background convergence. Use it only when an operator
always calls `ii42_index_maintain(...)`.

## CRUD And Rebuild

No application hook is required:

```sql
INSERT INTO docs VALUES (42, 'new semantic document');
UPDATE docs SET body = 'updated semantic document' WHERE id = 42;
DELETE FROM docs WHERE id = 42;
VACUUM docs;
REINDEX INDEX docs_search_idx;
```

The active metapage points to one generation containing an ordinal-to-TID
identity map and one merged lexical/model posting payload. Publication switches
them together. There is no independently searchable exact-BM25 payload in an
SAE index.

Index type and model checkout describe the bytes that SAE `REINDEX` must build;
they do not reinterpret existing pages. BM25 scorer and scalar tokenizer
reloptions apply only to `sae=false` and are rejected for SAE. If an operator
changes the effective type or checkout, status and search fail closed until
`REINDEX` publishes the matching generation. When disabling SAE, reset
model-only reloptions before setting `sae = false`.

Online eventual maintenance stages the replacement identity map and posting
payload together. Successive rebuilds reuse retired relation pages when safe
and truncate obsolete tail pages, keeping storage bounded without a sidecar.
Normal automatic maintenance does not rescan or re-encode unchanged source
rows. Explicit `CREATE INDEX` / `REINDEX`, model-contract changes, and
corrupt/incomplete generation recovery are the full-corpus inference paths.

## Health

```sql
SELECT ii42_index_status('docs_search_idx'::regclass);
```

Send traffic only when `query_ready` is true. Useful fields include:

- `index_type`: `bm25s` or `bm25s_sae`;
- `sae_enabled`: authoritative route selection;
- `options.payload_owner`: `index_relation` for a model index;
- `options.lifecycle`: `postgresql_index`;
- `generation.primary.role`: `identity_map` for an SAE index;
- `generation.primary.payload_bytes`: always `0` for an SAE index;
- `generation.contract_signature`: the physical generation contract;
- `generation.posting.active` and `generation.posting.record_count`;
- `generation.delta.semantic_completion.pending`, `pending_bytes`,
  `oldest_age_ms`, and `converged`;
- `generation.delta.semantic_completion.backlog_record_limit` and
  `backlog_byte_limit`, the physical-delta write-admission limits;
- `generation.delta.semantic_completion.telemetry`, including bounded attempts,
  completions, retirements, retries, failures, throughput, and last error;
- `runtime_signature_matches`: whether current options match physical pages;
- `model_artifacts_valid`: whether every checkout artifact passes its declared
  SHA-256 digest audit;
- `blocker` and `status_error`.

Privileged runtime diagnostics additionally report the exact eight-request
queue/response capacity, configured control database, liveness limit, busy
document workers, per-worker processing timestamps, cooperative terminations,
and liveness timeouts. These are operational evidence; applications still use
only `ii42_search(...)` and index-bound status.

Artifact corruption is a hard readiness failure. Status reports
`model_artifact_invalid`, and search fails closed until the exact valid checkout
is restored. Restoring the checkout does not require a rebuild when its
canonical contract signature still matches the physical generation.

If semantic completion is unavailable long enough to reach either backlog
limit, the next foreground mutation batch fails with SQLSTATE `54000` rather
than allowing unbounded delta growth. Restore the maintenance worker or call
`ii42_index_maintain(...)` until pending semantic work has drained, completed
debt has compacted, and the reported admission limits have headroom.

## Backup, Restart, And Replication

Semantic bytes live in index pages and follow PostgreSQL WAL, backup, restore,
physical replication, crash recovery, `REINDEX`, and `DROP INDEX`. The model
checkout must also be installed at the configured server path before queries or
rebuilds can encode text.

Every primary and physical standby must use the same II-42 package, pinned ONNX
Runtime, server GUCs, and immutable model checkout. Restart a node after
replacing a preloaded binary. A mismatch fails readiness or query encoding
closed; it never changes the scoring route or falls back to BM25.

The primary is the only writer and generation publisher. Physical WAL replays
the metapage, identity map, unified posting pages, relation-owned mutation
delta, tombstones, `REINDEX` replacement, and index drop on each standby.
Maintenance workers do not build a competing generation while a server is in
recovery. Shared-arena caches are derived acceleration state, not WAL state; a
standby reconstructs them from replayed relation pages with a preload-only
worker. Query backends do not construct private SAE caches.
The transaction that modified an SAE index may construct one exact,
non-published local read-your-writes view; this is not a cross-backend cache or
another lifecycle.

After initial sync, CRUD, maintenance, or `REINDEX`, wait for replay and compare
both status and representative results:

```sql
SELECT
    pg_is_in_recovery(),
    pg_last_wal_replay_lsn(),
    ii42_index_status('docs_search_idx'::regclass);
```

Require the same generation contract, document count, physical layout,
`query_ready = true`, and ordered `ii42_search(...)` results before admitting
standby traffic. After promotion, ordinary worker maintenance may resume using
the same relation-owned debt. Logical replication copies source rows, not index
relations; create or rebuild II-42 indexes independently on a logical
subscriber.

The release regression for this contract is
`scripts/test_replication_lifecycle_smoke.py`. It exercises BM25-only,
model-backed, and same-relation type conversion through CRUD, maintenance,
`REINDEX`, and drop.

## Security

Server-local model paths require a superuser-owned index. Grant applications
access to the source relation and `ii42_search(...)`; do not grant lower-level
runtime or payload primitives.

## Teardown

```sql
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

No cleanup job follows the drop because no sidecar object exists.
