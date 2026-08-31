# ii42 Rebrand Plan

## Summary

The product name should move from `psql_bm25s` to `ii42`.

This is not a cosmetic-only rename. The current name is embedded in the
PostgreSQL extension identity, access method name, SQL function/type names,
GUCs, C symbols, packaging artifacts, product docs, benchmark docs, tests, and
example SQL. Since compatibility is not required, the cleanest route is a
breaking rename with a fresh install/reindex path instead of a long-lived
compatibility layer.

Historical exploration documents may keep their original names and wording.
Product documentation, performance documentation, API references, examples,
packaging, tests, and current operational docs should move to `ii42` unless a
specific historical artifact would become misleading or hard to verify.

## Decisions

- Product name: `ii42`.
- No backward compatibility requirement.
- Existing deployments may drop the old extension, reinstall the new one, and
  rebuild indexes.
- Historical exploration and research reports do not need to be renamed.
- Current product, API, performance, installation, operation, and testing docs
  should be renamed or rewritten to use `ii42`.
- The public product goal is string-first search managed by the SQL extension:
  users should not need to handle dense vectors or raw atom arrays for normal
  product queries.

## Target Product Shape

The final external shape should be coherent around `ii42`:

```sql
CREATE EXTENSION ii42;
```

```sql
CREATE INDEX documents_search_idx
ON documents
USING ii42 (title, body)
WITH (
    sae = true,
    consistency = eventual,
    model = 'm150',
    model_path = '/opt/ii42/models/m150'
);
```

```sql
SELECT *
FROM ii42_search(
    'documents_search_idx'::regclass,
    'CUDA graph neural network optimization',
    20
);
```

Debug or advanced APIs may expose atom-level entrypoints, but the product docs
should present string query as the default path.

## Rename Scope

### Must Rename

- Extension identity:
  - `psql_bm25s.control` -> `ii42.control`
  - `sql/psql_bm25s--*.sql` current install path -> `sql/ii42--*.sql`
  - `CREATE EXTENSION psql_bm25s` -> `CREATE EXTENSION ii42`
- PostgreSQL access method:
  - `USING psql_bm25s` -> `USING ii42`
  - AM handler should become `ii42_handler`
  - AM validation must accept `ii42` as the canonical name
- Public SQL API:
  - `psql_bm25s_*` functions -> `ii42_*`
  - `psql_bm25s_*` composite types -> `ii42_*`
  - `psql_bm25s_*` operator classes -> `ii42_*`
  - Product-facing helper names should prefer concise `ii42_*` names over
    mechanically translated legacy names
- GUCs and configuration:
  - `psql_bm25s.*` -> `ii42.*`
  - `shared_preload_libraries = 'psql_bm25s'` ->
    `shared_preload_libraries = 'ii42'`
  - Background worker names, log prefixes, and status output should use `ii42`
- Build and packaging:
  - `EXTENSION = psql_bm25s` -> `EXTENSION = ii42`
  - `MODULE_big = psql_bm25s` -> `MODULE_big = ii42`
  - Release archives and install scripts should produce `ii42-*` artifacts
- Tests and examples:
  - Regression SQL/output files
  - PostgreSQL smoke tests
  - Benchmark harness names visible to users
  - Example index names and model registry examples
- Product docs:
  - `README.md`
  - API reference
  - install and configuration docs
  - index parameter docs
  - query semantics docs
  - performance docs that describe the current product
  - blog/technical-report style product-facing docs

### Keep or Archive Without Rename

- Old research reports whose purpose is to preserve exploration history.
- Raw benchmark data files where changing names would falsify historical
  evidence.
- Old migration SQL files only if they are kept as historical artifacts. The new
  `ii42` install path should not depend on rewriting every old `psql_bm25s`
  migration.

### Review Manually

- Files under `docs/performance/data/**`: many contain historical benchmark
  method names. Rename only generated current summaries and product-facing
  performance docs; do not rewrite raw historical data unless regenerated.
- Root `sae-*plan.md` and `sae-*report.md`: these are exploration artifacts.
  Rename only if they are promoted into product docs.
- `A150` wording: this is an internal checkpoint/API generation label. It may
  remain if it denotes a model contract version, but product docs should explain
  it under the `ii42` brand or replace it with a clearer model-contract term.

## Implementation Phases

### Phase 0: Freeze and Inventory

- Commit or branch the current A150/M150/M160 work before starting rename.
- Generate an inventory of all `psql_bm25s`, `bm25s`, and `A150` occurrences.
- Classify files as:
  - product/current docs
  - historical exploration docs
  - source code
  - SQL install files
  - tests
  - benchmark raw data
  - packaging/release
- Decide the first new version number for `ii42`. Because compatibility is not
  required, this can start at `0.1.0` even if the legacy extension was at a
  later version.

### Phase 1: Extension Identity Rename

- Rename build metadata:
  - `psql_bm25s.control` -> `ii42.control`
  - `EXTENSION = ii42`
  - `MODULE_big = ii42`
- Create a fresh canonical SQL install file:
  - `sql/ii42--0.1.0.sql`
- Do not try to preserve the full old upgrade chain in the new extension.
- Keep old SQL files only as historical references until the repository is
  cleaned further.
- Verify:
  - `make clean`
  - `make`
  - `make install`
  - fresh `CREATE EXTENSION ii42`

### Phase 2: Access Method and Public SQL API Rename

- Rename the access method from `psql_bm25s` to `ii42`.
- Replace hard-coded AM name checks in C and SQL catalog queries.
- Rename public SQL functions, types, operator classes, and diagnostics.
- Keep operator symbols such as `<=>` and `@@@` only if they still make sense
  semantically; operators are not brand names.
- Update smoke tests to use `USING ii42`.
- Verify:
  - create table
  - create `USING ii42` index
  - run SQL-native order-by query
  - run field-aware/multicolumn query
  - run maintenance/preload diagnostics

### Phase 3: Configuration and Worker Rename

- Rename GUCs to `ii42.*`.
- Rename shared preload and maintenance worker identifiers.
- Update docs and test fixtures for:
  - shared preload cache
  - maintenance worker policy
  - auto preload
  - memory budget
  - timer interval
- Verify PostgreSQL restart path:
  - `shared_preload_libraries = 'ii42'`
  - shared cache initializes
  - background maintenance worker starts
  - auto preload state is visible through `ii42_*` diagnostics

### Phase 4: Product Docs and Examples

- Rewrite product-facing docs around `ii42`.
- Replace old examples with the new canonical SQL shape.
- Make the default product story clear:
  - SQL-native install
  - model checkout/manifest registration
  - `CREATE INDEX ... USING ii42`
  - string-first search
  - internal BM25+SAE/evidence-atom implementation
  - no query-time dense vector dependency in the intended product path
- Leave exploration reports alone unless they are explicitly promoted.

### Phase 5: Packaging, Release, and Deployment

- Rename release artifacts to `ii42`.
- Update install packaging and CI scripts.
- Update local, Elm, and AWS deployment instructions.
- Since compatibility is not required, deployment can be:
  - stop application traffic
  - drop old extension/indexes
  - install `ii42`
  - recreate extension
  - rebuild indexes
  - reconfigure shared preload/GUCs
  - restart PostgreSQL
  - run smoke and performance checks

### Phase 6: Cleanup

- Remove stale compatibility leftovers if they are not needed.
- Archive old `psql_bm25s` product docs or convert them to historical notes.
- Keep only one canonical product entrypoint:
  - `README.md`
  - current API reference
  - current configuration docs
  - current examples
  - current performance report

## Validation Checklist

- Fresh install:
  - `CREATE EXTENSION ii42`
  - extension version matches the new control file
- Index creation:
  - single-column text index
  - multicolumn field-aware index
  - BM25+SAE/model-backed index
- Query:
  - SQL-native `ORDER BY`
  - field-aware helper
  - string-first `ii42_search`
  - debug atom query if still exposed
- Maintenance:
  - eventual consistency build
  - explicit maintain
  - background maintain
  - shared preload
  - auto preload
- Model registry:
  - create registry table
  - register model checkout
  - read manifest
  - build index with model reloptions
- Packaging:
  - install from source
  - install from binary artifact
  - PostgreSQL restart with shared preload
- Docs:
  - README examples execute
  - API reference examples execute
  - configuration docs match actual GUC names
  - performance docs clearly label any historical `psql_bm25s` data

## Known Risks

- A direct extension rename is breaking by design. Existing databases cannot
  `ALTER EXTENSION psql_bm25s UPDATE` into `ii42`; they need a drop/reinstall or
  custom migration path.
- Existing indexes using access method `psql_bm25s` should be rebuilt with
  `USING ii42`.
- Old client code calling `psql_bm25s_*` will fail after the breaking rename
  unless wrappers are intentionally kept. The current decision is not to keep
  compatibility wrappers.
- GUC rename requires PostgreSQL config changes and restart if shared preload is
  enabled.
- Raw benchmark and historical documents can become misleading if mechanically
  rewritten. Product-facing summaries should be updated; raw evidence should
  either stay unchanged or be regenerated.
- Some historical reports and runnable snippets still contain absolute repo,
  artifact, or container paths. During the broad text rename these may point at
  `ii42_sae`-style paths even when the local checkout directory is still
  `psql_bm25s_sae`. This is not a broken Markdown link, but copied commands can
  fail if the target host has not created the matching directory. Defer this to
  a dedicated documentation-command cleanup pass and prefer `$REPO_DIR`,
  `$ARTIFACT_ROOT`, or relative paths instead of hard-coded checkout names.
- The current worktree has unrelated training/research changes. The rebrand
  should happen on a clean branch after current work is committed or explicitly
  parked.

## Suggested First Pull Request

The first rebrand PR should be narrow:

- Add `ii42.control`.
- Add `sql/ii42--0.1.0.sql` generated from the current install SQL.
- Rename build metadata to produce an `ii42` extension/module.
- Rename the access method and the minimum public SQL API needed for smoke.
- Add one smoke test that creates `CREATE EXTENSION ii42`, builds a small
  `USING ii42` index, and runs one query.
- Add product-facing docs for the new install/query path.
- Do not touch historical exploration docs in the first PR.

This keeps the breaking rename testable before the full documentation and
benchmark cleanup.
