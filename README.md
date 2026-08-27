# II-42

II-42 is a PostgreSQL-native inverted-index access method for exact BM25 and
model-assisted sparse retrieval.

<img width="1500" height="600" alt="commons-banner-github" src="docs/banner.png" />

One `USING ii42` index can run in either of two modes:

- **BM25** is the default. It provides exact corpus-statistics-based ranking.
- **Unified semantic posting** is enabled with `sae = true`. A model emits
  semantic atoms that share one posting space, scorer, relation, and lifecycle
  with lexical evidence.

Both modes use the same index and lifecycle APIs. BM25 keeps its ordinary
PostgreSQL operator/index-scan surface. Semantic applications use one
`ii42_search(...)` family: two- and four-argument scalar overloads mark natural
ranked SQL, while overloads with an explicit `k` return hit rows. Both modes use
`ii42_index_status(...)`, the `ii42_index_maintain*` functions, and
`ii42_index_drop(...)`.

## Product Shape

```text
table rows
    |
    v
CREATE INDEX ... USING ii42
    |
    +-- BM25: lexical postings
    |
    `-- sae=true: lexical + semantic atoms
                 in one posting namespace
    |
    v
one relation-owned page-native index
    |
    v
ii42_search(...): natural SQL or explicit hit rows
```

The current storage path is page-native v3:

- one checked root owns document versions, postings, mutation state, and
  maintenance state;
- committed changes append to a relation-owned linked L0 and are visible under
  PostgreSQL MVCC;
- bounded background work seals, compacts, folds, completes semantic rows, and
  reclaims retired pages;
- query backends normally read relation pages through PostgreSQL shared buffers
  and keep only query-bounded scratch; selected converged indexes may expose one
  exact-root fold shared by all backends;
- `CREATE INDEX` and explicit `REINDEX` are the only normal whole-corpus
  derivation operations.

There is no semantic side table, external ANN index, application-managed
publish step, or second mutation lifecycle.

The detailed storage, mutation, convergence, reclamation, and performance
contract is defined in the
[Convergent Segmented Index design](docs/convergent-segmented-index.md).

## Capabilities

- PostgreSQL 17 and 18 extension packages; PostgreSQL 18 is the primary
  development target.
- `text`, `varchar`, `text[]`, `varchar[]`, and `int4[]` index inputs.
- Single-column and supported multicolumn text-like indexes.
- Optional field-aware multicolumn lexical and semantic posting namespaces,
  including public whole-field weighting.
- Lucene, Robertson, ATIRE, BM25L, and BM25+ scoring variants in BM25 mode.
- Built-in token normalization, stopwords, English stemming, and diacritic
  folding for raw-text BM25 indexes.
- Planner-visible natural SQL for semantic ranking, including ordinary
  PostgreSQL predicates and field-aware weights.
- One explicit `ii42_search(...)` hit API for BM25, semantic, diagnostics, and
  compatibility.
- Transactional `INSERT`, `UPDATE`, and `DELETE` with MVCC-correct reads.
- WAL durability, restart/crash recovery, `VACUUM`, `REINDEX`, and physical
  replication support.
- Lexical-first, eventual-only semantic mutation so foreground writes do not
  run document inference.
- Shared-runtime model execution; application backends do not own model
  sessions or index-sized semantic state.
- Public multi-index fusion and II-42/vector hybrid composition above the
  single-index product path.

## Semantic Retrieval Model

With `sae = true`, a sparse encoder converts query and document text into
weighted semantic atoms. Those atoms and lexical terms occupy one posting
namespace and are accumulated by one page-native scorer. Foreground writes
remain fast because lexical evidence is published first; shared workers encode
only changed document versions and complete semantic evidence later.

Release packages ship the digest-locked P2.2 ABI-v2 successor to the P2.1
milestone as their default checkout. It uses the same 30.3M-parameter Granite
sparse route and is lifecycle-qualified for full-text document and query
encoding. Its lexical vocabulary and calibration are frozen from NFCorpus, so
deployments may override it with their own qualified checkout. The P2.1 report
provides the BEIR15/MTEB10 single-index evidence behind this default:
[English technical report](docs/research-sae/reports/m1900-m1999/ii42-p2.1-initial-product-technical-report-en.md) and
[Traditional Chinese original](docs/research-sae/reports/m1900-m1999/ii42-p2.1-initial-product-technical-report.md).

## Install

### Release package

Install only a package matching the target operating system, architecture,
PostgreSQL major, and dependency ABI. Verify the checksum and compare
`BUILD-INFO.txt` with the target `pg_config` directories before copying files.
For a fresh installation, copy the package before starting PostgreSQL. When
replacing an installation loaded through `shared_preload_libraries`, first
quiesce II-42 maintenance and stop PostgreSQL; never overwrite `ii42` or its
bundled ONNX Runtime beneath a running postmaster. Follow the complete
[deployment boundary](docs/upgrading.md#deployment-boundary), including the
required restart and installed-package validation.

```bash
shasum -a 256 -c ii42-*.zip.sha256
unzip ii42-*.zip
sudo rsync -a ii42-*/ /
```

On Linux, use `sha256sum -c`. Then create the extension in each database that
will own II-42 indexes:

```sql
CREATE EXTENSION ii42;
```

To install SQL objects outside `public`, choose the schema at creation time:

```sql
CREATE SCHEMA search_ext;
CREATE EXTENSION ii42 WITH SCHEMA search_ext;
```

The extension is intentionally not relocatable after creation.

### Docker

Build the PostgreSQL 18 image used by the release workflow:

```bash
scripts/build_release_docker_image.sh \
    --version 0.2.5 \
    --image-tag ii42:local-pg18

docker run -d \
    --name ii42-pg18 \
    -e POSTGRES_PASSWORD=postgres \
    -p 5432:5432 \
    ii42:local-pg18
```

### Source build

```bash
make PG_CONFIG=/path/to/pg_config
make PG_CONFIG=/path/to/pg_config install
make PG_CONFIG=/path/to/pg_config installcheck
```

Source builds require ONNX Runtime by default so a query-serving installation
cannot silently omit SAE inference. A lexical-only diagnostic build must opt
out explicitly with `II42_ENABLE_ONNXRUNTIME=0`; do not install that build on a
PostgreSQL server that serves `sae = true` indexes. See
[Contribution](docs/contribution.md) for build and validation details.
Source installs do not download a model implicitly; install a checkout at the
compiled shared-data path or configure an override before using SAE.

## BM25 Quickstart

For single-column, multicolumn, field-aware, and semantic variants in one
beginner flow, see [Getting Started](docs/getting-started.md).

```sql
CREATE EXTENSION IF NOT EXISTS ii42;

CREATE TABLE docs (
    id bigint PRIMARY KEY,
    title text NOT NULL,
    body text NOT NULL
);

INSERT INTO docs (id, title, body) VALUES
    (1, 'Red apple', 'fresh red apple fruit'),
    (2, 'Green apple', 'green apple slices'),
    (3, 'Orange', 'orange citrus fruit'),
    (4, 'Cat guide', 'small cat animal care');

CREATE INDEX docs_body_idx ON docs USING ii42 (body);

SELECT d.id, d.title, hit.score
FROM ii42_search(
    'docs_body_idx'::regclass,
    'apple fruit',
    10
) AS hit
JOIN docs AS d ON d.ctid = hit.ctid
ORDER BY hit.score DESC, d.id;
```

The default index uses Lucene-style BM25 and `realtime` consistency.

## Semantic Quickstart

Release packages include the locked milestone checkout. Configure the shared
runtime before starting PostgreSQL:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_runtime_size = '64MB'
```

`64MB` is the minimal semantic setup, not a residency ceiling. Deployments may
reserve a measured GB-scale arena and set `auto_preload > 0` on selected BM25
or SAE indexes. When a complete converged fold fits, all backends attach one
shared exact image; larger indexes retain the page-native route.

Restart PostgreSQL, then create the index:

```sql
CREATE INDEX docs_semantic_idx
ON docs USING ii42 (body)
WITH (sae = true);

SELECT d.id,
       d.title,
       ii42_search(
           'docs_semantic_idx'::regclass,
           'database search architecture'
       ) AS score
FROM docs AS d
ORDER BY score DESC
LIMIT 10;
```

To accelerate exact metadata filters inside the same root, declare non-scoring
scope columns with `INCLUDE`, for example
`INCLUDE (publish_date, categories)`. Converged SAE roots use these postings for
scalar `eq`/`in`/`range` and array `overlap`; active mutations and other filter
shapes retain the exact PostgreSQL predicate path.

Workers use the standard `postgres` database as their connection anchor by
default. Set `ii42.control_database` only when that database is unavailable or
when the deployment requires a different stable, connectable database.

SAE is eventual-only. A foreground write publishes lexical evidence and a
semantic-pending document version without running model inference. Shared
workers later add semantic atoms in bounded batches. Both states are read by
the same page-native scorer.

`model_path` on `CREATE INDEX` selects a custom checkout. The server-level
`ii42.sae_model_path` setting can override the package default for all indexes.

See the [semantic index quickstart](docs/examples/semantic-index-quickstart.md)
and [operations guide](docs/examples/semantic-index-operations.md).

## Product API

| Task | API |
| --- | --- |
| Create | `CREATE INDEX ... USING ii42` |
| Natural semantic search | `ORDER BY ii42_search(index, query, ...) DESC LIMIT k` |
| Explicit hit search | `ii42_search(index, query, k, ...)` |
| Options | `ii42_index_options(index)` |
| Status | `ii42_index_status(index)` |
| Details | `ii42_index_details(index)` |
| Maintain | `ii42_index_maintain(index)` |
| Non-blocking maintain | `ii42_index_try_maintain(index)` |
| Maintain due indexes | `ii42_index_maintain_due(max_indexes)` |
| Drop | `ii42_index_drop(index)` |
| Compose II-42 indexes | `ii42_fusion_query(...)` |
| Compose II-42 and vector candidates | `ii42_hybrid_fuse_candidates(...)` |

Exact-BM25 rowset functions, token-level diagnostic helpers, and runtime
diagnostics remain owner surfaces. Prefer ordinary SQL plus `ii42_search(...)`
for one semantic index when its supported query shape applies. Fusion and
hybrid APIs compose independently retrieved sources without changing any
source index.

## Consistency And Maintenance

BM25 supports:

- `realtime`: committed lexical changes are query-visible immediately;
- `eventual`: lower foreground cost with automatic convergence;
- `manual`: explicitly maintained static or externally scheduled indexes.

Semantic-enabled indexes accept only `eventual`. They are still lexical-first:
new text is searchable through lexical postings before semantic completion.
Maintenance always operates on the same index root and mutation stream; it
does not build a side index.

Use:

```sql
SELECT ii42_index_status('docs_body_idx'::regclass);
SELECT ii42_index_maintain('docs_body_idx'::regclass);
SELECT ii42_index_drop('docs_body_idx'::regclass);
```

## Current Boundaries

- The planner-native semantic path accepts one base table, ordinary `WHERE`
  predicates, descending rank, and a bounded `LIMIT`. Joins, RLS, row locking,
  secondary ordering, and partitioned-parent global ranking fail closed.
- `ii42_search(...)` retains structured
  `eq`/`in`/`overlap`/`ilike`/`ilike_any`/`range` predicates as a compatibility
  route. Statement-local `tid[]` remains a low-level exact-set route.
- A partitioned parent does not provide one globally ranked corpus. Query child
  indexes independently or use one unpartitioned search relation.
- Parallel heap build, parallel AM scan, and parallel VACUUM discovery are not
  implemented in the first beta.
- Physical standbys need the same extension binary, ONNX Runtime, and model
  checkout. Logical replication copies table rows, not index relations.

## Documentation

- [Getting started](docs/getting-started.md)
- [Documentation map](docs/README.md)
- [Architecture](docs/architecture-and-design.md)
- [Convergent segmented index](docs/convergent-segmented-index.md)
- [API reference](docs/api-reference.md)
- [Index parameters](docs/index-parameters.md)
- [Query semantics](docs/query-semantics.md)
- [Index policy](docs/index-policy.md)
- [Shared runtime and residency](docs/shared-runtime-and-residency.md)
- [Maintenance lifecycle](docs/maintenance-lifecycle.md)
- [Migration](docs/upgrading.md)
- [Testing](docs/testing-and-validation.md)
- [Contribution](docs/contribution.md)

Research reports, performance reports, and the technical report are preserved
as evidence archives. Their conclusions are not refreshed in this documentation
pass; new product claims require a deliberately designed, reproducible
experiment and current data.

## License

II-42 is licensed under the [Apache License 2.0](LICENSE). Release packages
also include required third-party notices under `LICENSES/`.
