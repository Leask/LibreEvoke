# II-42 Documentation

II-42 is one PostgreSQL access method with two index contracts:

- exact BM25 with `sae = false`, the default;
- a model-backed unified posting index with `sae = true`.

Both use `CREATE INDEX ... USING ii42`, `ii42_search(...)`,
`ii42_index_status(...)`, the common maintenance functions, and
`ii42_index_drop(...)`. Applications do not publish a separate corpus,
semantic sidecar, or model generation.

The current product path is page-native v3. SAE is eventual-only: foreground
writes publish exact lexical state first and shared-runtime workers complete
semantic postings without introducing a second query or mutation lifecycle.

## Start Here

- [Main README](../README.md): installation and minimal BM25 example.
- [Model-backed quickstart](examples/model-backed-index-quickstart.md):
  configure a checkout, build with `sae = true`, query, maintain, and drop.
- [API reference](api-reference.md): public versus owner-only SQL surfaces.
- [Functions](functions.md): signatures and result contracts.
- [Index parameters](index-parameters.md): complete reloption and GUC
  reference.
- [Query semantics](query-semantics.md): predicates, ordering, prepared
  queries, and exact-BM25 diagnostics.

## Operate II-42

- [Architecture and design](architecture-and-design.md): one manifest-owned
  segmented relation and unified query/build/mutation lifecycle.
- [Convergent segmented index design](convergent-segmented-index-design.md):
  implemented architecture for incremental segments, bounded fragmented reads,
  asynchronous semantic completion, and peak-performance fold.
- [Convergent segmented implementation plan](convergent-segmented-index-implementation-plan.md):
  completed phase, issue, decision, and evidence ledger for that redesign.
- [Index policy](index-policy.md): BM25 consistency and eventual-only SAE.
- [Model-backed operations](examples/model-backed-operations-guide.md):
  concurrent build, progress, CRUD, health, replication, and teardown.
- [Shared runtime and residency](shared-generation-cache.md): process-owned
  model execution, exact-root markers, and shared-buffer residency.
- [Migration guide](upgrading.md): BM25-to-model index conversion,
  side-by-side `psql_bm25s` migration, verification, and rollback boundary.
- [Testing and validation](testing-and-validation.md): local, lifecycle,
  replication, package, and quality gates.

## Develop And Release

- [Contribution](contribution.md): build and release workflow.
- [Release readiness](release-readiness-plan.md): current release stop
  conditions.
- [Performance](performance/README.md): benchmark scope and evidence.
- [Security policy](../SECURITY.md): private vulnerability reporting.
- [Changelog](../CHANGELOG.md): user-visible release history.

## Research Archive

Research reports are historical evidence, not additional product APIs:

- [Research reports](research-reports/README.md);
- [machine artifact manifest](research-artifacts/README.md);
- [historical source manifest](research-source/README.md).

The current product contract is authoritative when an older report mentions a
retired publisher, sidecar, model-prefixed function, or split lifecycle.
