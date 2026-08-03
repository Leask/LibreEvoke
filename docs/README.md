# II-42 Documentation

II-42 exposes one PostgreSQL access method and one product lifecycle. The index
contract is selected at `CREATE INDEX` time:

- `sae = false` (default): exact BM25;
- `sae = true`: lexical and semantic atoms in one unified posting index.

Both modes use `ii42_search(...)`, `ii42_index_status(...)`, common maintenance
functions, and `ii42_index_drop(...)`. The current implementation is
page-native v3. SAE is eventual-only and lexical-first; shared workers complete
semantic postings without creating a second index or mutation lifecycle.

## Start

- [Main README](../README.md): installation and minimal BM25/semantic examples.
- [Semantic index quickstart](examples/model-backed-index-quickstart.md): model
  runtime setup, index creation, search, health, maintenance, and drop.
- [Supported input types](input-types.md): scalar, token-array, and multicolumn
  choices.

## Understand

- [Architecture](architecture-and-design.md): product boundaries, storage,
  query, mutation, maintenance, and process ownership.
- [Convergent segmented index design](convergent-segmented-index-design.md):
  detailed page and algorithm design.
- [Query semantics](query-semantics.md): ranking, operators, result identity,
  and filtering boundaries.
- [Field-aware indexes](field-aware-indexes.md): one-index multicolumn field
  identity and weighting.
- [Multicolumn indexes](multicolumn-fusion-indexes.md): supported combined
  column shapes.

## Use

- [API reference](api-reference.md): authoritative public, owner, and
  diagnostic SQL surfaces.
- [Function index](functions.md): compact function lookup.
- [Index parameters](index-parameters.md): reloptions and server settings.
- [Index policy](index-policy.md): BM25 consistency and eventual-only SAE.
- [Semantic query API](examples/model-backed-query-api-reference.md): how the
  unified application route dispatches.

## Operate

- [Semantic index operations](examples/model-backed-operations-guide.md): CRUD,
  completion, health, rebuild, backup, restart, and replication.
- [Shared runtime and residency](shared-generation-cache.md): model-session,
  shared-memory, backend-memory, and warmup ownership.
- [Maintenance lifecycle](reliable-maintenance-preload-generations.md): linked
  L0, COW publication, compaction, fold, and reclamation.
- [Connection memory](connection-memory.md): build, query, worker, and backend
  memory controls.
- [Migration](upgrading.md): `psql_bm25s` to II-42 and BM25 to semantic mode.

## Develop

- [Contribution](contribution.md): build, test, and release workflow.
- [Testing and validation](testing-and-validation.md): qualification layers and
  exactness boundaries.
- [Engineering plan and issue ledger](convergent-segmented-index-implementation-plan.md):
  the sole active engineering plan.

## Evidence Archives

- [SAE research archive](research-sae/README.md)
- [Performance archive](performance/README.md)
- [Technical report](technical-report.md)

These are evidence surfaces, not substitutes for the current API and
operations documents. Performance and technical conclusions remain frozen
until a new experiment design and current datasets are deliberately validated.
