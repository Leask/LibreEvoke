# Migrating BM25 Indexes

II-42 ships only its current extension catalog. Historical II-42 runtime,
payload, and catalog transitions are not installed or accepted by the current
package.

The supported compatibility boundary is narrower:

- a current `sae = false` II-42 index can be rebuilt as `sae = true`;
- an existing `psql_bm25s` deployment can keep its source table while a new
  II-42 index is built and validated beside the old index.

Both paths preserve source data. They do not preserve retired experimental
runtime APIs or reinterpret an intermediate semantic payload.
The current SAE target is eventual-only; a BM25-to-SAE conversion must replace
any explicitly stored BM25 realtime/manual policy together with `sae=true`.

## Convert A Current II-42 BM25 Index

Install the same current II-42 package, pinned ONNX Runtime, and effective
model checkout on every PostgreSQL node. The package milestone needs no
explicit path; custom checkouts must be provisioned identically. Back up the
database and record current status and representative results before changing
reloptions.

Reset explicitly stored BM25-only options, enable the model contract, and
rebuild the same index relation in one transaction:

```sql
BEGIN;

ALTER INDEX docs_search_idx RESET (k1, text_lowercase);
ALTER INDEX docs_search_idx SET (
    sae = true,
    runtime_precision = fp16,
    consistency = eventual
);

REINDEX INDEX docs_search_idx;
COMMIT;

SELECT ii42_index_status('docs_search_idx'::regclass);
```

Reset every explicitly stored BM25-only scoring, tokenizer, field, and delta
option before enabling SAE. `runtime_precision` defaults to `fp16`; set
`runtime_precision = fp32` only when the deployment must build and query the
index through the fp32 runtime path. Until `REINDEX` publishes a matching
checked root, status reports a physical-layout mismatch and
`ii42_search(...)` fails closed. Keeping the reloption change and rebuild in
one transaction avoids exposing a committed `sae=true` catalog entry before the
matching physical generation exists.

During the rebuild, monitor the active backend through
`pg_stat_progress_create_index` and runtime health surfaces. Avoid calling
size helpers such as `pg_relation_size(...)` on the actively rebuilt index;
they may wait behind the `REINDEX` relation lock. Capture relation size before
the transaction starts and again only after `REINDEX` commits.

Validate a real application query before restoring traffic:

```sql
SELECT source.id, hit.score
FROM ii42_search(
    'docs_search_idx'::regclass,
    'migration verification query',
    20
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

To return the relation to exact BM25, reset model-only options, set
`sae = false` plus the desired BM25 consistency policy, and `REINDEX` again.
The mutable lifecycle and public query API do not change in either direction.
When retiring either current index type, use the same relation-owned teardown:

```sql
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

## Migrate From `psql_bm25s`

There is no in-place catalog rename from the historical `psql_bm25s`
extension. Use a side-by-side index migration:

1. Keep the source table, old extension schema, and old index online.
2. Install II-42 into a different schema. Both extensions define some
   same-signature operators, so they cannot coexist in one schema:

   ```sql
   CREATE SCHEMA ii42_ext;
   CREATE EXTENSION ii42 WITH SCHEMA ii42_ext;
   ```

3. Build a new `USING ii42` index, preferably with
   `CREATE INDEX CONCURRENTLY` on a populated writable table.
4. Validate `ii42_ext.ii42_index_status(...)`, representative result
   identities, and scores.
5. Switch application queries to `ii42_ext.ii42_search(...)`, or put
   `ii42_ext` before the application schema in a controlled `search_path`.
6. Drop the old index and extension only after validation and dependency
   checks pass.

This is the only supported historical product migration. It preserves source
rows and allows rollback before cutover without carrying old runtime symbols,
catalog objects, or semantic payload readers in the current extension.
The `ii42` access method name is cluster-global, so `USING ii42` remains
unchanged even when its SQL API is installed in `ii42_ext`.

## Deployment Boundary

PostgreSQL extensions are installed per database. Package files and model
checkouts must be identical on every primary and physical standby, while WAL
carries relation changes. Restart nodes after replacing a binary loaded
through `shared_preload_libraries`.

Before creating or querying `sae=true` indexes, every primary and standby must
load `ii42` through `shared_preload_libraries` and configure a positive
`ii42.shared_runtime_size`. Model sessions, tokenizers, request queues,
and runtime health are intentionally unavailable as backend-local fallbacks.
Postings and linked L0 remain relation-owned and queries use PostgreSQL shared
buffers plus bounded page-native scratch.

Do not combine a current catalog with an older binary. If validation fails,
keep traffic disabled and either rebuild the current index with corrected
configuration or return to the independently retained old index before
cutover.
