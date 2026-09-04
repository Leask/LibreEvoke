# II-42 Documentation

II-42 exposes one PostgreSQL access method and one product lifecycle. The index
contract is selected at `CREATE INDEX` time:

- `sae = false` (default): exact BM25;
- `sae = true`: lexical and semantic atoms in one unified posting index.

Both modes share `ii42_index_status(...)` and common maintenance functions.
PostgreSQL `DROP INDEX` owns teardown for both modes. BM25 keeps its ordinary
index-scan surface. Semantic ranking uses one overloaded `ii42_query(...)`
family for both ordinary ranked table SQL and explicit hit rows. The current
implementation is page-native v3.
SAE is eventual-only and lexical-first; shared workers complete semantic
postings without creating a second index or mutation lifecycle.

## Start

- [Getting started](getting-started.md): canonical first BM25 index, search,
  optional semantic step, readiness, rebuild, and teardown.
- [Main README](../README.md): installation and minimal BM25/semantic examples.
- [Semantic quickstart](examples/semantic-index-quickstart.md): focused
  unified BM25-plus-semantic setup after the basic BM25 flow.
- [Supported input types](input-types.md): scalar, token-array, and multicolumn
  choices.

## Understand

- [System technical report](system-technical-report.md)
  ([Traditional Chinese](system-technical-report-zh.md)): overall Beta 1
  design, COW storage, model integration, accelerators, lifecycle, and evidence.
- [Model technical report](model-technical-report.md)
  ([Traditional Chinese](model-technical-report-zh.md)): Beta 1 model design,
  current package identity, frozen evaluation evidence, and limits.
- [Architecture](architecture-and-design.md): product boundaries, storage,
  query, mutation, maintenance, and process ownership.
- [Convergent segmented index](convergent-segmented-index.md): current product
  design for incremental mutation, bounded convergence, exact query, semantic
  completion, and reclamation.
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
- [Semantic query API](examples/semantic-query-api.md): how the
  unified application route dispatches.
- [Commons natural-search handoff](commons-natural-search-handoff.md):
  application migration syntax, supported query shapes, and acceptance gates.
- [Multi-field search](multi-field-search.md): public composition of separate
  II-42 indexes.
- [Hybrid search](hybrid-search.md): public composition of II-42 and external
  vector candidates.
- [Hybrid fusion engine](hybrid-fusion-engine.md): normalization, fusion, and
  execution contract.

## Operate

- [Semantic index operations](examples/semantic-index-operations.md): CRUD,
  completion, health, rebuild, backup, restart, and replication.
- [Shared runtime and residency](shared-runtime-and-residency.md): model-session,
  shared-memory, backend-memory, and warmup ownership.
- [Maintenance lifecycle](maintenance-lifecycle.md): linked
  L0, COW publication, compaction, fold, and reclamation.
- [Connection memory](connection-memory.md): build, query, worker, and backend
  memory controls.
- [Migration](upgrading.md): `psql_bm25s` to II-42 and BM25 to semantic mode.

## Develop

- [Contributing](../CONTRIBUTING.md): build, test, and release workflow.
- [Testing and validation](testing-and-validation.md): qualification layers and
  exactness boundaries.
- [Product roadmap](product-roadmap.md): current release state and deferred
  post-beta work.
- [Model planning](model-planning.md): detailed model-evidence and efficiency
  follow-up under the product roadmap, separate from the release reports.

## Evidence Archives

- [SAE research archive](research-sae/README.md)
- [Performance archive](performance/README.md)
- [Competitive analyses](analysis/README.md)
- [Closed engineering plans](archive/engineering/README.md)
- [Lexical foundation technical report](technical-report.md)
- [Project narrative](blog.md)

These are evidence surfaces, not substitutes for the current API and
operations documents. Performance and technical conclusions remain frozen
until a new experiment design and current datasets are deliberately validated.
