# Upgrading II-42

This guide covers the supported `0.1.2 -> 0.2.0` extension upgrade. II-42 uses
one versioned catalog migration and preserves the PostgreSQL index relations
that remain compatible with the installed binary.

## Before The Upgrade

1. Take and verify the normal PostgreSQL backup for the deployment.
2. Build or obtain the package for the exact PostgreSQL major and architecture.
3. Install the same II-42 binary and pinned ONNX Runtime on the primary and
   every physical standby.
4. Install the same immutable model checkout at the configured server path on
   every node that may serve or rebuild `sae = true` indexes.
5. Record the extension version and index health:

```sql
SELECT extversion
FROM pg_extension
WHERE extname = 'ii42';

SELECT
    indexrelid::regclass AS index_name,
    ii42_index_status(indexrelid::regclass)
FROM pg_index
WHERE indexrelid IN (
    SELECT class.oid
    FROM pg_class AS class
    JOIN pg_am AS access_method
      ON access_method.oid = class.relam
    WHERE access_method.amname = 'ii42'
);
```

Restart PostgreSQL after replacing a binary loaded through
`shared_preload_libraries`. Do not run a new binary on only one member of a
physical-replication deployment.

## Upgrade Each Database

Run the catalog migration on the writable primary:

```sql
BEGIN;
ALTER EXTENSION ii42 UPDATE TO '0.2.0';
COMMIT;
```

PostgreSQL extensions are installed per database. Repeat the statement for
every database that has `ii42`, but do not execute it independently on a
physical standby. WAL carries the primary's catalog and index changes; package
files and model checkouts must be deployed separately.

The migration is transactional. A failed `ALTER EXTENSION` rolls back its
catalog changes. It removes retired research functions and installs the
current common product API:

- `ii42_search(...)`;
- `ii42_index_options(...)`;
- `ii42_index_status(...)`;
- `ii42_index_maintain(...)` and related common maintenance helpers;
- `ii42_index_drop(...)`.

The migration does not publish a corpus, create a sidecar, or rewrite an index
generation.

## Verify Before Traffic

Verify the catalog version, every index readiness gate, and a real application
query:

```sql
SELECT extversion
FROM pg_extension
WHERE extname = 'ii42';

SELECT ii42_index_status('docs_search_idx'::regclass);

SELECT source.id, hit.score
FROM ii42_search(
    'docs_search_idx'::regclass,
    'upgrade verification query',
    20
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

Do not send traffic unless `ii42_index_status(...)->>'query_ready'` is
`true`. Compare representative result IDs and scores with the pre-upgrade
record.

## When Reindexing Is Required

The catalog upgrade intentionally does not reinterpret physical pages. Run
`REINDEX` when status reports an incompatible storage layout, a generation
contract mismatch, or a model/runtime mismatch:

```sql
REINDEX INDEX docs_search_idx;
SELECT ii42_index_status('docs_search_idx'::regclass);
```

Changing `sae`, a model checkout, BM25 scoring options, tokenizer options, or
other generation-bound reloptions also requires `REINDEX`. Status and
`ii42_search(...)` fail closed between the reloption change and publication of
the matching generation.

An ordinary `0.1.2 -> 0.2.0` catalog upgrade does not require dropping and
recreating healthy indexes. The automated upgrade smoke requires preserved
index OIDs and ranked results, and identical fresh-versus-upgraded `0.2.0`
function catalogs.

## Rollback Boundary

There is no in-place `0.2.0 -> 0.1.2` catalog downgrade. If validation fails:

1. keep traffic disabled;
2. restore the last compatible package/model files when the catalog migration
   did not commit;
3. otherwise restore the database backup or fix forward with a corrected
   `0.2.0` package.

Do not combine a committed `0.2.0` catalog with an older extension binary.
`ii42_index_drop(...)` is teardown, not an upgrade or rollback mechanism.
