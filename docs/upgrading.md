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

## Convert A Current II-42 BM25 Index

Install the same current II-42 package, pinned ONNX Runtime, and immutable
model checkout on every PostgreSQL node. Back up the database and record
current status and representative results before changing reloptions.

Reset explicitly stored BM25-only options, enable the model contract, and
rebuild the same index relation:

```sql
ALTER INDEX docs_search_idx RESET (k1, text_lowercase);
ALTER INDEX docs_search_idx SET (
    sae = true,
    model_path = '/srv/ii42/models/current'
);

SELECT ii42_index_status('docs_search_idx'::regclass);
REINDEX INDEX docs_search_idx;
SELECT ii42_index_status('docs_search_idx'::regclass);
```

Reset every explicitly stored BM25-only scoring, tokenizer, field, delta, and
overlay option before enabling SAE. Until `REINDEX` publishes a matching
generation, status reports a physical-layout mismatch and `ii42_search(...)`
fails closed.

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
`sae = false`, and `REINDEX` again. The mutable lifecycle and public query API
do not change in either direction. When retiring either current index type,
use the same relation-owned teardown:

```sql
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

## Migrate From `psql_bm25s`

There is no in-place catalog rename from the historical `psql_bm25s`
extension. Use a side-by-side index migration:

1. Keep the source table and old index online.
2. Install the current II-42 package and run `CREATE EXTENSION ii42`.
3. Build a new `USING ii42` index, preferably with
   `CREATE INDEX CONCURRENTLY` on a populated writable table.
4. Validate `ii42_index_status(...)`, representative result identities, and
   scores.
5. Switch application queries to `ii42_search(...)`.
6. Drop the old index and extension only after validation and dependency
   checks pass.

This is the only supported historical product migration. It preserves source
rows and allows rollback before cutover without carrying old runtime symbols,
catalog objects, or semantic payload readers in the current extension.

## Deployment Boundary

PostgreSQL extensions are installed per database. Package files and model
checkouts must be identical on every primary and physical standby, while WAL
carries relation changes. Restart nodes after replacing a binary loaded
through `shared_preload_libraries`.

Do not combine a current catalog with an older binary. If validation fails,
keep traffic disabled and either rebuild the current index with corrected
configuration or return to the independently retained old index before
cutover.
