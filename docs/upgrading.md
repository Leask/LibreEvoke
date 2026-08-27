# Migrating BM25 Indexes

II-42 ships one current install catalog and, when the public SQL surface
changes without changing the physical root, one reviewed adjacent catalog
upgrade. Version 0.2.5 supports a catalog-only update from 0.2.4:

```sql
ALTER EXTENSION ii42 UPDATE TO '0.2.5';
```

This update installs the scalar planner-native `ii42_search(...)` overloads;
it does not rewrite or rebuild an index. Explicit-hit calls must pass `k` so
their arity remains distinct from scalar ranked SQL.
Package files must be installed on the primary and every physical standby
before the command runs on the primary. PostgreSQL WAL carries the catalog
change to standbys.

A database older than the explicitly shipped adjacent upgrade must preserve
its source tables, remove dependent II42 indexes, drop the old extension,
install the current package, and create current indexes. II42 does not retain a
chain of experimental beta catalog transitions.

The runtime accepts only the current semantic accelerator directory and
forward-row formats. It does not retain readers for retired pre-scope or
pre-adaptive generations. Rebuild every older `sae=true` index with the new
binary before restoring traffic; an old physical generation fails closed
rather than silently using a compatibility path.

The supported compatibility boundary is narrower:

- a current `sae = false` II-42 index can be rebuilt as `sae = true`;
- an existing `psql_bm25s` deployment can keep its source table while a new
  II-42 index is built and validated beside the old index.

Both paths preserve source data. They do not preserve retired experimental
runtime APIs or reinterpret an intermediate semantic payload.
The current SAE target is eventual-only; a BM25-to-SAE conversion must replace
any explicitly stored BM25 realtime/manual policy together with `sae=true`.

## Replace An Unsupported Older II-42 Beta Catalog

Do not reconstruct current indexes from a handwritten list. Generate a
versioned plan from the live catalog before stopping traffic:

```bash
python3 scripts/rebuild_ii42_indexes.py \
    --inventory-output /secure/path/ii42-rebuild-plan.json \
    --database application_database

python3 scripts/rebuild_ii42_indexes.py \
    --plan /secure/path/ii42-rebuild-plan.json \
    --refresh-extension \
    --dry-run \
    --jobs 1
```

Review every entry and retain the plan with deployment evidence. It records
indexed keys, INCLUDE scope columns, partial predicates, reloptions, relation
sizes, and source tables. The refresh preflight compares that topology with the
live catalog and refuses to proceed if a live II42 index is missing or changed.

After quiescing workers, stopping PostgreSQL, installing one coherent current
package, and restarting with its binary and pinned runtime, execute the same
plan without `--dry-run`:

```bash
python3 scripts/rebuild_ii42_indexes.py \
    --plan /secure/path/ii42-rebuild-plan.json \
    --refresh-extension \
    --stop-on-error \
    --jobs 1
```

Catalog replacement is atomic: the runner explicitly drops only the inventoried
II42 indexes, uses restrictive `DROP EXTENSION`, recreates the extension in its
existing schema, and verifies the current catalog identity before commit. A
stale installed SQL package, an unplanned dependent object, or an incomplete
plan aborts and rolls the transaction back. Index builds occur after the
catalog transition and remain restartable from the retained plan.

## Convert A Current II-42 BM25 Index

Install the same current II-42 package and verify the installed version on
every database before index work:

```sql
SELECT extversion FROM pg_extension WHERE extname = 'ii42';
```

Use the same pinned ONNX Runtime and effective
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
checked root, operational and status surfaces reject the unsupported physical
format. Keeping the reloption change and rebuild in
one transaction avoids exposing a committed `sae=true` catalog entry before the
matching physical generation exists.

During the rebuild, monitor the active backend through
`pg_stat_progress_create_index` and runtime health surfaces. Avoid calling
size helpers such as `pg_relation_size(...)` on the actively rebuilt index;
they may wait behind the `REINDEX` relation lock. Capture relation size before
the transaction starts and again only after `REINDEX` commits.

Validate a real application query before restoring traffic:

```sql
SELECT source.id,
       ii42_search(
           'docs_search_idx'::regclass,
           'migration verification query'
       ) AS score
FROM docs AS source
ORDER BY score DESC
LIMIT 20;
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
5. Switch semantic table queries to the scalar
   `ii42_ext.ii42_search(index, query [, fields, weights])` overload. Use a
   `k`-bearing overload only where explicit hit rows are required, or put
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

Never copy a new `ii42.so` over a file that a running postmaster has mapped.
Either stop PostgreSQL before installation, or write the new binary to a
temporary file in the same directory and atomically rename it into place before
restarting PostgreSQL. A non-atomic in-place copy can expose a truncated mapped
object and crash active or standby processes. The package must still be
fingerprinted and installed identically on every node.

Before creating or querying `sae=true` indexes, every primary and standby must
load `ii42` through `shared_preload_libraries` and configure a positive
`ii42.shared_runtime_size`. Model sessions, tokenizers, request queues,
and runtime health are intentionally unavailable as backend-local fallbacks.
Postings and linked L0 remain relation-owned and queries use PostgreSQL shared
buffers plus bounded page-native scratch.

Before replacing a shared-preloaded binary, stop admission of new maintenance
workers and wait for bounded work already in progress to drain:

```sql
ALTER SYSTEM SET ii42.maintenance_worker_limit = 0;
SELECT pg_reload_conf();

SELECT pid, backend_type, query
FROM pg_stat_activity
WHERE backend_type = 'ii42 background';
```

Restart PostgreSQL only after the second query returns no rows. This avoids
interrupting relation publication or WAL-critical maintenance. After the new
binary and catalog are validated, restore the deployment's positive worker
limit and reload the configuration. The zero value is an operational quiesce
control, not a steady-state maintenance policy.

Do not combine catalogs and binaries from different packages. If validation
fails, keep traffic disabled and either rebuild the current index with corrected
configuration or return to an independently retained old deployment before
cutover.
