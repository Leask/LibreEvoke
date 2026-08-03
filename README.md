# 🐿️ II-42

`II-42` ([Technical Report](docs/technical-report.md)) is a PostgreSQL extension inspired by
[`bm25s`](https://github.com/xhluca/bm25s) and implemented as a
PostgreSQL-native access method.

<img width="360" height="360" alt="II-42 logo" src="docs/logo.png" />

The project keeps the upstream BM25 core aligned where it matters most:

- the same BM25 family semantics
- the same corpus-statistics-driven ranking model
- the same query-first bias toward fast exact top-k retrieval

The mainline extension also adds something upstream `bm25s` does not
need to solve on its own: a more maintainable index storage design for
database workloads with frequent `INSERT`, `UPDATE`, and `DELETE`.

## What It Does

Current mainline capabilities:

- native `CREATE INDEX USING ii42`
- indexed column types:
  - `text`
  - `varchar`
  - `text[]`
  - `varchar[]`
  - `int4[]`
- multicolumn fusion indexes over `text[]`, `varchar[]`, `text`, or
  `varchar` columns
- opt-in field-aware multicolumn indexes with query-time field
  weights
- one product retrieval API:
  - `ii42_search(...)`
- one model-backed unified posting mode selected by `sae = true`
- owner-only exact BM25 engine and diagnostic APIs, not alternate product
  routes:
  - `ii42_query(...)`
  - `ii42_query_tokens(...)`
  - `ii42_query_ids(...)`
- planner/operator integration:
  - `tokens @@ 'query text'` for `text[]` and `varchar[]`
  - `ORDER BY tokens <=> ... ASC LIMIT k`
  - `ORDER BY token_ids <=> ... ASC LIMIT k`
- owner-only prepared-query diagnostics:
  - `ii42_query_prepared(...)`
- text preprocessing helpers:
  - tokenization
  - normalization
  - optional stopwords
  - optional English stemming
  - optional Latin-diacritic folding
- token-stream and raw-text highlight and snippet helpers
- automatic mutable-workload maintenance:
  - immediate heap-visible `INSERT` / indexed-column `UPDATE`
  - immediate MVCC filtering of superseded or deleted rows
  - exact retirement statistics after PostgreSQL heap cleanup and index
    maintenance
  - bounded BM25 deferred overlays for lower write cost
- maintenance introspection and recommendation helpers
- PostgreSQL-native durability and physical replication compatibility
- weighted multi-index query fusion helpers for field-aware retrieval
- C-backed hybrid BM25/vector late-fusion helpers without a hard vector
  extension dependency

## Upstream Inspiration

This project is heavily informed by:

- <https://github.com/xhluca/bm25s>

Upstream-aligned core behavior includes:

- `robertson`
- `lucene`
- `atire`
- `bm25l`
- `bm25+`
- eager sparse scoring
- CSC-style postings layout
- top-k retrieval over precomputed sparse scores

The extension does not try to reproduce the upstream Python interface.
It takes inspiration from the BM25 core ideas and extends them into a
PostgreSQL-native storage, access-method, and maintenance design.

## Why This Extension Exists

`bm25s` is excellent for fast BM25 retrieval over static or externally
managed corpora. PostgreSQL adds different requirements:

- index persistence inside the database
- transactional writes
- crash recovery
- physical replication
- planner-visible SQL access
- operationally manageable index maintenance under row churn

`ii42` keeps the BM25 semantics aligned while extending the
storage and maintenance layers so the index behaves more like a database
index and less like a one-shot offline artifact.

## Performance Status

Current high-level read:

- the canonical rowset query path is the main performance path
- the current cross-engine authority is the PG18 `15 x 5` BEIR matrix
- public upstream BEIR targets have been covered and exceeded in the
  project benchmark suite
- historical same-machine studies remain useful background, but they
  are no longer the default benchmark reference
- the mutable-maintenance design dramatically improves write-side
  maintenance cost relative to eager full rebuilds, while keeping exact
  reads and PostgreSQL durability/replication guarantees

Current performance matrix, with dataset size and QPS:

| Dataset | Docs | Queries | upstream `bm25s` QPS | `ii42 ids` QPS | `ii42 text[]` QPS | `pg_search` QPS | `vchord_bm25` QPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arguana` | 8,674 | 1,406 | 1158.34 | 1402.63 | 1112.01 | 115.94 | 78.77 |
| `climate-fever` | 5,416,593 | 1,535 | 3.04 | 57.78 | 50.75 | 2.84 | 5.25 |
| `cqadupstack` | 457,199 | 13,145 | 111.56 | 443.13 | 438.42 | 13.99 | 60.51 |
| `dbpedia-entity` | 4,635,922 | 467 | 3.47 | 128.19 | 91.19 | 5.21 | 23.66 |
| `fever` | 5,416,568 | 123,142 | 3.15 | 97.56 | 80.15 | 5.62 | 12.13 |
| `fiqa` | 57,638 | 6,648 | 810.51 | 1409.52 | 1186.41 | 17.76 | 190.57 |
| `hotpotqa` | 5,233,329 | 97,852 | 4.16 | 55.40 | 49.86 | 3.42 | 9.31 |
| `msmarco` | 8,841,823 | 509,962 | 1.61 | 96.67 | 82.13 | 4.44 | 18.20 |
| `nfcorpus` | 3,633 | 3,237 | 3155.35 | 3373.94 | 3326.96 | 1132.17 | 1252.75 |
| `nq` | 2,681,468 | 3,452 | 10.55 | 174.34 | 176.69 | 6.28 | 21.96 |
| `quora` | 522,931 | 15,000 | 90.56 | 637.98 | 619.64 | 13.26 | 154.36 |
| `scidocs` | 25,657 | 1,000 | 1203.09 | 1835.85 | 1614.92 | 17.89 | 367.04 |
| `scifact` | 5,183 | 1,109 | 2964.86 | 2557.47 | 2240.18 | 500.04 | 629.42 |
| `trec-covid` | 171,332 | 50 | 210.50 | 191.94 | 154.48 | 8.75 | 75.66 |
| `webis-touche2020` | 382,545 | 49 | 240.36 | 82.97 | 74.10 | 8.14 | 86.04 |

Trend view by dataset scale:

![QPS vs dataset scale](docs/performance/reports/pg18-qps-vs-dataset-scale-2026-04-02.svg)

Current matrix readout:

- `ii42 ids` is the strongest current PostgreSQL path. It beats
  upstream on `12/15` datasets and has the strongest suite median.
- `ii42 text[]` is also strong. It beats upstream on `11/15`
  datasets and now sits nearly level with `ids` on the suite median,
  while still staying well ahead of the other database-engine paths.
- `vchord_bm25` is materially stronger than `pg_search`, but still
  trails both `ii42` paths on the suite median.
- `pg_search` remains the weakest engine in the current full-suite
  comparison.
- The largest workload remains the clearest signal: on `msmarco`,
  `ii42 ids` reached `96.67` QPS, `ii42 text[]` reached
  `82.13` QPS, `vchord_bm25` reached `18.20` QPS, `pg_search` reached
  `4.44` QPS, and upstream Python `bm25s` reached `1.61` QPS.
- Mutable-maintenance results are still important, but they are a
  separate dimension from this cross-engine read-performance matrix.

[More Performance and Benchmark detail](docs/performance/README.md)

## Quick Start

You can get started in three common ways:

### 1. Install a release ZIP

The private development repository builds and validates ZIP packages for
PostgreSQL 17 and 18. Team members can download those workflow artifacts, or
build the same package locally with `scripts/build_release_zip.sh`.

The planned public repository, `Intelligent-Internet/ii42`, is not yet a
published distribution surface. Do not automate installation against that URL
until the repository and its release workflow have been provisioned.

Each release `.zip` is built with the PostgreSQL extension files staged
under their final install paths. A simple install flow is:

```bash
cd /path/to/release
shasum -a 256 -c <package>.zip.sha256
unzip /path/to/<package>.zip
sudo rsync -a <package>/ /
```

Replace `<package>` with the actual archive directory name from the
release, for example `ii42-v0.2.0-linux-x86_64-pg18`.
On Linux, use `sha256sum -c` instead of `shasum -a 256 -c`. Install only a
package whose operating system, architecture, PostgreSQL major, installation
layout, and dependency ABI match the target server. Check `BUILD-INFO.txt`;
its PostgreSQL `pkglibdir` and `sharedir` must match the target
`pg_config --pkglibdir` and `pg_config --sharedir`.

After copying the files, restart PostgreSQL if needed, then enable the
extension in the target database:

```sql
CREATE EXTENSION ii42;
```

Historical catalogs are not installed by the current package. To move an
existing BM25 deployment forward, keep its source table online, build and
validate the current II-42 index beside it, then cut over and remove the old
index. A current `sae = false` II-42 index can switch to `sae = true` with
reloptions plus `REINDEX`; see the [migration guide](docs/upgrading.md).

If you want a non-`public` extension schema, choose it at creation time with
`CREATE EXTENSION ii42 WITH SCHEMA ext;`. The extension is not
relocatable after creation because SQL helper functions capture the extension
schema for safe wrapper resolution.

### 2. Run the PostgreSQL 18 Docker image

Build the same PostgreSQL 18 image used by the release dry run:

```bash
scripts/build_release_docker_image.sh \
  --version 0.2.0 \
  --image-tag ii42:local-pg18
```

The planned GHCR target is `ghcr.io/intelligent-internet/ii42`; it is not a
published distribution surface until the public repository is provisioned.

The PostgreSQL 18 image includes the official ONNX Runtime CPU C library
and enables both the `ii42` shared runtime worker pool and a 64 MB shared arena at
cluster initialization. Semantic indexes require both services so ONNX
sessions and mutable compiled posting caches are never duplicated across
application backends. They still require a compatible model checkout mounted
into the container and selected with `ii42.sae_model_path` or the index
`model_path` option. BM25-only indexes require neither a model checkout nor a
positive shared arena.

Start PostgreSQL with the extension preinstalled:

```bash
docker run -d \
  --name ii42-pg18 \
  -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 \
  ii42:local-pg18
```

The image init scripts create `ii42` in `postgres`, `template1`,
and the optional `POSTGRES_DB` database on first boot.

### 3. Build from source

For source builds, local validation, and release workflow notes, see
[Contribution](docs/contribution.md).

ONNX Runtime is optional for ordinary development builds but required for
`sae=true` and release artifacts. Install its C SDK so `pkg-config
libonnxruntime` resolves before building. Release zip files bundle the pinned
CPU shared library beside `ii42` in PostgreSQL's library directory. The Docker
image contains the same pinned runtime. The SDK installer verifies each
download against `packaging/onnxruntime.sha256`; release `BUILD-INFO.txt`
records both the source commit and whether the source tree was clean.

After installing the extension, open `psql` and run the smallest useful
example: insert rows, index a `text` column with default options, and
run a top-k BM25 query.

```sql
CREATE EXTENSION ii42;

DROP TABLE IF EXISTS docs;

CREATE TABLE docs (
    id integer primary key,
    title text not null,
    body text not null
);

INSERT INTO docs (id, title, body) VALUES
    (1, 'red apple', 'fresh red apple fruit'),
    (2, 'green apple', 'green apple slices'),
    (3, 'orange citrus', 'orange citrus fruit'),
    (4, 'cat guide', 'small cat animal care');

CREATE INDEX docs_bm25_idx
    ON docs USING ii42 (body);

SELECT d.id, d.title, h.score
FROM ii42_search(
    'docs_bm25_idx'::regclass,
    'apple fruit',
    5
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

With no `WITH (...)` options, the index uses Lucene-style BM25 and IDF
defaults with the `realtime` consistency policy.

The extension also supports `varchar`, pretokenized `text[]` and
`varchar[]`, and integer token id arrays for applications that own
tokenization. Eventual and manual consistency are available for write-heavy
or batch-maintained corpora.
For SQL operators, multi-field search, hybrid vector/BM25 fusion, and
maintenance policy examples, start with:

- [Supported Input Types](docs/input-types.md)
- [Query Semantics](docs/query-semantics.md)
- [Owner-Only Multi-Field Diagnostics](docs/multi-field-search.md)
- [Field-Aware Indexes](docs/field-aware-indexes.md)
- [Owner-Only Hybrid Vector/BM25 Diagnostics](docs/hybrid-search.md)
- [Index Policy](docs/index-policy.md)

## Product API Matrix

Applications and operators use the same entrypoints for both index types:

| Operation | BM25S | BM25S + SAE |
| --- | --- | --- |
| Create | `CREATE INDEX ... USING ii42 ...` | `CREATE INDEX ... USING ii42 ... WITH (sae=true)` |
| Search | `ii42_search(...)` | `ii42_search(...)` |
| Status | `ii42_index_status(...)` | `ii42_index_status(...)` |
| Maintain | `ii42_index_maintain*` | `ii42_index_maintain*` |
| Drop | `ii42_index_drop(...)` | `ii42_index_drop(...)` |

`sae=false` is the default and can be omitted. `sae=true` uses the deployment
checkout configured by `ii42.sae_model_path`; `model_path` is an optional
per-index override. Model identity, atom space, runtime, and scorer defaults
come from the checkout manifest. `CREATE INDEX` publishes one relation-owned
generation; there is no separate corpus generation or publish step. A BM25
index stores its exact BM25 payload, while an SAE index stores one merged
lexical/model posting payload and does not duplicate exact BM25 bytes. Every
later operation dispatches automatically from the stored `sae` flag.

## Query Model

The extension retains three implementation layers, but only the first is a
cross-index application route selector:

1. Unified application retrieval
   - `ii42_search(...)`
2. Owner-only exact BM25 diagnostics and benchmark APIs
   - `ii42_query_ids(...)`
   - `ii42_query_tokens(...)`
   - `ii42_query(...)`
   - `ii42_query_prepared(...)`
3. Exact-BM25 planner/operator integration
   - array-document `@@`
   - `<=>`

`ii42_search(...)` dispatches from the index contract established by
`CREATE INDEX`: `sae=false` uses exact BM25, while `sae=true` uses the
unified-posting runtime and scorer. Applications never select an internal
scorer. Exact BM25 rowset APIs remain installed for the extension owner,
regression tests, and benchmark isolation. `PUBLIC` cannot execute them. They
reject SAE indexes rather than silently searching a second physical payload.
Raw planner operators remain available for PostgreSQL BM25 integration, but
they do not dispatch to SAE scoring and are not a second cross-index product
route.

Important semantic boundaries:

- `@@` is an array-document match predicate, not a ranking API; scalar
  `text` and `varchar` use `@@@ ii42_prepared_query(...)`
- `<=>` aligns with true BM25 ordering only when PostgreSQL executes a
  real `ii42` index scan
- raw-query retrieval is exact for the supported surface, but grouped
  boolean and phrase queries may use bounded heap verification and are
  intentionally slower than simple array-based retrieval

## Semantic-Enabled Unified Posting Index

The converged P2 route uses the same application query API as an ordinary ii42
index. A shared runtime encodes query text into semantic and lexical atoms, and
the model scorer reads one unified posting index. There is no separate ANN
query or post-hoc BM25/vector fusion in this route.

Use one public query and one lifecycle contract:

```sql
SELECT *
FROM ii42_search(
    'docs_body_ii42_idx'::regclass,
    'postgres full text search',
    20
);

SELECT ii42_index_status('docs_body_ii42_idx'::regclass);
```

`CREATE INDEX ... WITH (sae = true)` selects this route. Deployments normally
configure one default checkout with `ii42.sae_model_path`; a particular index
may override `model_path` and advanced scoring/generation parameters.
PostgreSQL must load `ii42` through `shared_preload_libraries` and configure a
positive `ii42.shared_generation_cache_size`. SAE is eventual-only: foreground
writes publish exact lexical evidence and semantic-pending identities without
running document inference, then bounded runtime workers complete semantic
postings. Omitting `consistency` selects `eventual`; explicit SAE `realtime`
or `manual` definitions are rejected. Pure BM25 retains its existing
`realtime`, `eventual`, and `manual` policies.

The bounded shared runtime owns all product ONNX sessions, request queues, and
exact-root residency markers. Ordinary queries read the checked page-native v3
root through PostgreSQL shared buffers and keep only query-bounded scratch; no
complete decoded index or mutable unified-delta cache is query authority.
BM25-only query overrides are rejected for semantic-enabled indexes; model
normalization and weighting belong to the registered manifest and scoring
profile. No model- or SAE-prefixed lifecycle API is installed.

Execution-provider selection is also part of the model contract. CPU is the
portable fallback. `auto` selects CUDA or CoreML only when the checkout's
semantic runtime records successful validation for that provider and the
provider is available. An explicit unvalidated provider is rejected before an
ONNX Runtime session is created.

There are no mutable semantic sidecars and no duplicate exact-BM25 copy inside
an SAE index. Its COW document authority, unified posting pages, linked L0, and
maintenance counters belong to one relation-owned lifecycle.
`ii42_index_drop(...)` removes either index type through the same PostgreSQL
`DROP INDEX` lifecycle.
Model-specific status, search, and drop helpers are not supported application
entrypoints.

See [Unified Query API](docs/examples/model-backed-query-api-reference.md)
and [Unified Index Operations](docs/examples/model-backed-operations-guide.md).

## Owner-Only Hybrid BM25/Vector Diagnostics

The extension retains a C-backed late-fusion engine for owner-run regression,
benchmark, and migration diagnostics. It can combine BM25, vector, and other
ranked SQL candidate sources, but it is not granted to `PUBLIC` and is not an
alternate product route. Applications use `ii42_search(...)`; an SAE-enabled
index stores lexical and semantic postings in one physical index rather than
combining BM25 and ANN result sets at query time.

See [Hybrid Vector/BM25 Diagnostics](docs/hybrid-search.md) for owner-only
examples and [Hybrid Fusion Engine](docs/hybrid-fusion-engine.md) for
implementation boundaries and validation coverage.

## Mutable-Workload Index Design

`ii42` extends the original static `bm25s` storage idea with
PostgreSQL-native mutable-index maintenance. The goal is to keep BM25
semantics stable while making `INSERT`, `UPDATE`, `DELETE`, `VACUUM`,
restart, crash recovery, and physical replication operationally manageable.

The public maintenance switch is `consistency`:

- `realtime`: default strong-freshness behavior for ordinary mutable tables
- `eventual`: query-first behavior for large knowledge bases. BM25-only indexes
  may tolerate short-term stale lexical results; SAE indexes make writes fast
  by publishing lexical postings first, then completing semantic postings in
  bounded background batches before larger maintenance. If completion cannot
  progress, bounded record/byte admission limits reject further writes instead
  of allowing unbounded delta growth
- `manual`: explicit-refresh behavior for static corpora, benchmarks, and
  externally scheduled maintenance

The implementation records maintenance debt on the index, batches repeated
writes, supports bounded overlays where appropriate, follows PostgreSQL's
normal delete-cleanup lifecycle, and exposes automatic worker plus explicit
maintenance helpers for operators. Returned rows follow the statement snapshot
immediately. Because PostgreSQL reports obsolete index tuples to an access
method during `VACUUM`, an old tuple may still contribute to BM25 corpus
statistics before cleanup even though it cannot be returned. Convergent
storage reports this contract as
`generation.retirement_statistics = "vacuum_convergent"`; after
`VACUUM (INDEX_CLEANUP ON)`, scores and rank converge exactly without a
whole-table query overlay.

For details:

- [Index Policy](docs/index-policy.md) explains BM25 consistency policies, the
  eventual-only SAE contract, maintenance helpers, and scheduler guidance.
- [Shared Runtime and Residency](docs/shared-generation-cache.md) explains
  page-native v3 memory ownership, runtime preload, exact-root markers, and
  optional HOT_FOLD residency.
- [Index Parameters](docs/index-parameters.md) is the compact reference for
  `CREATE INDEX ... WITH (...)` reloptions.
- [Architecture and Design](docs/architecture-and-design.md) summarizes the
  storage and access-method design behind mutable indexes.
- [Reliable Maintenance and Generation Lifecycle](docs/reliable-maintenance-preload-generations.md)
  records the implemented segmented publish, crash, preload, and rebuild
  contract.

## Durability and Replication

The current implementation is a native PostgreSQL index relation.

That means:

- index pages live in ordinary PostgreSQL index storage
- writes are WAL-logged
- the index survives restart and crash recovery
- the index participates in physical replication like other PostgreSQL
  indexes
- physical standbys replay the same document COW, unified posting pages,
  linked L0, retirements, root publication, rebuild, and drop lifecycle

Each node must run the same extension package, pinned ONNX Runtime, and model
checkout. Exact-root markers and optional derived residency are reconstructed
from relation pages rather than replicated as a second lifecycle. See
[Unified Semantic Index Operations](docs/examples/model-backed-operations-guide.md#backup-restart-and-replication)
for deployment and failover checks.

Logical replication follows normal PostgreSQL behavior:

- table rows replicate
- index relations do not replicate as logical data objects
- indexes should be created or rebuilt on the subscriber side

## Documentation

Check these links for detailed documentation:

- [Documentation Root](docs/README.md)
- [Upgrade Guide](docs/upgrading.md)
- [Contribution](docs/contribution.md)
- [Architecture and Design](docs/architecture-and-design.md)
- [Engineering blog draft](docs/blog.md)
- [Technical Report](docs/technical-report.md)
- [API Reference](docs/api-reference.md)
- [Functions](docs/functions.md)
- [Index Parameters](docs/index-parameters.md)
- [Supported Input Types](docs/input-types.md)
- [Hybrid Vector/BM25 Search](docs/hybrid-search.md)
- [Hybrid Fusion Engine](docs/hybrid-fusion-engine.md)
- [Query Semantics](docs/query-semantics.md)
- [Multi-Field Search](docs/multi-field-search.md)
- [Field-Aware Indexes](docs/field-aware-indexes.md)
- [Index Policy](docs/index-policy.md)
- [Shared Runtime and Residency](docs/shared-generation-cache.md)
- [Reliable Maintenance and Generation Lifecycle](docs/reliable-maintenance-preload-generations.md)
- [Performance and Benchmarks](docs/performance/README.md)
- [Testing and Validation](docs/testing-and-validation.md)
- [Engineering Plan And Issue Ledger](docs/convergent-segmented-index-implementation-plan.md)
- [Changelog](CHANGELOG.md)
- [Security Policy](SECURITY.md)

## License

II-42 is available under the
[Apache License 2.0](LICENSE). Release packages also carry the pinned ONNX
Runtime license under `LICENSES/`.

## Future Work

The remaining roadmap is broader project work rather than another round of
local collector tweaks:

1. deeper storage and representation work for lower read-path overhead
2. stronger heap and `text[]` fetch redesign, especially for phrase- and
   verification-heavy paths
3. more architectural query-state reuse where it can be made exact and
   stable
4. stronger differential fuzzing and randomized correctness checks
5. broader filtered ranked scans and clearer top-k diagnostics
6. better native APIs for pretokenized corpora
7. richer tokenizer and normalization profiles
8. longer-run maintenance policy tuning and workload replay
9. richer presentation helpers beyond token-stream output
