# 🐿️ psql_bm25s

`psql_bm25s` ([Technical Report](docs/technical-report.md)) is a PostgreSQL extension inspired by
[`bm25s`](https://github.com/xhluca/bm25s) and implemented as a
PostgreSQL-native access method.

<img width="360" height="360" alt="logo" src="https://github.com/user-attachments/assets/b7741de3-42b7-4af7-b0f1-b42588b47e6f" />

The project keeps the upstream BM25 core aligned where it matters most:

- the same BM25 family semantics
- the same corpus-statistics-driven ranking model
- the same query-first bias toward fast exact top-k retrieval

The mainline extension also adds something upstream `bm25s` does not
need to solve on its own: a more maintainable index storage design for
database workloads with frequent `INSERT`, `UPDATE`, and `DELETE`.

## What It Does

Current mainline capabilities:

- native `CREATE INDEX USING psql_bm25s`
- indexed column types:
  - `text`
  - `varchar`
  - `text[]`
  - `varchar[]`
  - `int4[]`
- multicolumn fusion indexes over `text[]`, `varchar[]`, `text`, or
  `varchar` columns
- canonical exact BM25 retrieval APIs:
  - `psql_bm25s_search_tokens_result(...)`
  - `psql_bm25s_search_ids_result(...)`
- SQL-facing convenience surfaces:
  - `psql_bm25s_search_query(...)`
  - `psql_bm25s_search_query_result(...)`
  - `tokens @@ 'query text'`
  - `ORDER BY tokens <=> ... ASC LIMIT k`
  - `ORDER BY token_ids <=> ... ASC LIMIT k`
- text preprocessing helpers:
  - tokenization
  - normalization
  - optional stopwords
  - optional English stemming
  - optional Latin-diacritic folding
- token-stream and raw-text highlight and snippet helpers
- automatic mutable-workload maintenance:
  - exact `INSERT` / `UPDATE`
  - exact `DELETE + VACUUM`
  - bounded deferred overlays for lower write cost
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

`psql_bm25s` keeps the BM25 semantics aligned while extending the
storage and maintenance layers so the index behaves more like a database
index and less like a one-shot offline artifact.

## Performance Status

Current high-level read:

- the canonical `_result(...)` query path is the main performance path
- the current cross-engine authority is the PG18 `15 x 5` BEIR matrix
- public upstream BEIR targets have been covered and exceeded in the
  project benchmark suite
- historical same-machine studies remain useful background, but they
  are no longer the default benchmark reference
- the mutable-maintenance design dramatically improves write-side
  maintenance cost relative to eager full rebuilds, while keeping exact
  reads and PostgreSQL durability/replication guarantees

Current performance matrix, with dataset size and QPS:

| Dataset | Docs | Queries | upstream `bm25s` QPS | `psql_bm25s ids` QPS | `psql_bm25s text[]` QPS | `pg_search` QPS | `vchord_bm25` QPS |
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

- `psql_bm25s ids` is the strongest current PostgreSQL path. It beats
  upstream on `12/15` datasets and has the strongest suite median.
- `psql_bm25s text[]` is also strong. It beats upstream on `11/15`
  datasets and now sits nearly level with `ids` on the suite median,
  while still staying well ahead of the other database-engine paths.
- `vchord_bm25` is materially stronger than `pg_search`, but still
  trails both `psql_bm25s` paths on the suite median.
- `pg_search` remains the weakest engine in the current full-suite
  comparison.
- The largest workload remains the clearest signal: on `msmarco`,
  `psql_bm25s ids` reached `96.67` QPS, `psql_bm25s text[]` reached
  `82.13` QPS, `vchord_bm25` reached `18.20` QPS, `pg_search` reached
  `4.44` QPS, and upstream Python `bm25s` reached `1.61` QPS.
- Mutable-maintenance results are still important, but they are a
  separate dimension from this cross-engine read-performance matrix.

[More Performance and Benchmark detail](docs/performance/README.md)

## Quick Start

You can get started in three ways:

### 1. Install from GitHub Releases

Download the package that matches your PostgreSQL major, OS, and
architecture from:

- <https://github.com/Intelligent-Internet/psql_bm25s/releases>

Each release `.zip` is built with the PostgreSQL extension files staged
under their final install paths. A simple install flow is:

```bash
curl -L -o psql_bm25s.zip \
  https://github.com/Intelligent-Internet/psql_bm25s/releases/latest/download/<package>.zip
unzip psql_bm25s.zip
sudo rsync -a <package>/ /
```

Replace `<package>` with the actual archive directory name from the
release, for example `psql_bm25s-v0.3.0-linux-x86_64-pg18`.

After copying the files, restart PostgreSQL if needed, then enable the
extension in the target database:

```sql
CREATE EXTENSION psql_bm25s;
```

If you want a non-`public` extension schema, choose it at creation time with
`CREATE EXTENSION psql_bm25s WITH SCHEMA ext;`. The extension is not
relocatable after creation because SQL helper functions capture the extension
schema for safe wrapper resolution.

### 2. Run the Docker image from GitHub Packages

Prebuilt PostgreSQL 18 images are published to:

- <https://github.com/orgs/Intelligent-Internet/packages?repo_name=psql_bm25s>

Pull either the floating PG18 tag or a versioned release tag:

```bash
docker pull ghcr.io/intelligent-internet/psql_bm25s:pg18
# or:
docker pull ghcr.io/intelligent-internet/psql_bm25s:pg18-v0.3.0
```

Start PostgreSQL with the extension preinstalled:

```bash
docker run -d \
  --name psql-bm25s-pg18 \
  -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 \
  ghcr.io/intelligent-internet/psql_bm25s:pg18
```

The image init scripts create `psql_bm25s` in `postgres`, `template1`,
and the optional `POSTGRES_DB` database on first boot.

### 3. Build from source

```bash
make
make install
make installcheck
```

If `pg_config` is not on `PATH`:

```bash
make PG_CONFIG=/path/to/pg_config
make install PG_CONFIG=/path/to/pg_config
make installcheck PG_CONFIG=/path/to/pg_config
```

Then open `psql` and run a small reproducible example.

This example starts from a plain `text` column so the first index can
look like a typical PostgreSQL schema instead of a pretokenized
pipeline.

```sql
CREATE EXTENSION psql_bm25s;

DROP TABLE IF EXISTS docs;

CREATE TABLE docs (
    id integer primary key,
    title text not null,
    body text not null
);

INSERT INTO docs (id, title, body) VALUES
    (1, 'red apple', 'red apple fruit salad'),
    (2, 'green apple', 'green apple fruit slices'),
    (3, 'orange citrus', 'orange citrus fruit bowl'),
    (4, 'yellow banana', 'yellow banana fruit smoothie'),
    (5, 'berry basket', 'berry strawberry fruit dessert'),
    (6, 'black cat', 'black cat animal pet'),
    (7, 'brown dog', 'brown dog animal pet'),
    (8, 'small bird', 'small bird animal'),
    (9, 'cat and dog', 'cat dog animal pet'),
    (10, 'fruit smoothie', 'apple banana fruit drink');

CREATE INDEX docs_bm25_idx
    ON docs USING psql_bm25s (body)
    WITH (
        method = 'lucene',
        idf_method = 'lucene'
    );

SELECT d.id, d.title, h.score
FROM psql_bm25s_search_query_result(
    'docs_bm25_idx'::regclass,
    'apple fruit',
    5
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

This is the simplest entry point when your source column is raw `text`
or `varchar`. If your application already owns tokenization, see
[Supported Input Types](docs/input-types.md) for the pretokenized
`text[]`, `varchar[]`, and `int4[]` paths.

If you want a more SQL-native query shape, start with `<=>`. It is
natural when the goal is "search and sort by relevance" inside a normal
`SELECT`:

```sql
SELECT id, title
FROM docs
ORDER BY body <=> psql_bm25s_order_tokens(
    'docs_bm25_idx'::regclass,
    'apple fruit'
) ASC, id
LIMIT 5;
```

Use `@@` when you want a boolean filter, then combine it with `<=>` if
you also want relevance ordering inside the filtered set:

```sql
SELECT id, title
FROM docs
WHERE body @@ 'cat OR dog OR pet'
ORDER BY body <=> psql_bm25s_order_tokens(
    'docs_bm25_idx'::regclass,
    'pet animal'
) ASC, id
LIMIT 5;
```

Semantic note:

- `psql_bm25s_search_tokens_result(...)` is the canonical exact BM25 API
- `psql_bm25s_search_query_result(...)` is the simplest onboarding path
  for raw `text` or `varchar` columns
- `<=>` is the SQL-facing ranking operator, and it only matches true
  BM25 ordering when PostgreSQL chooses a real `psql_bm25s` index scan
- `@@` is a boolean document-match predicate, not a ranking API

The practical rule is:

- use `psql_bm25s_search_query_result(...)` when you want the most
  direct raw-text start
- use `psql_bm25s_search_tokens_result(...)` or
  `psql_bm25s_search_ids_result(...)` for the clearest exact BM25 path
- use `<=>` when you want SQL-native ranking
- use `@@` when you want SQL-native boolean filtering
- combine `@@` and `<=>` when you want both filtering and ranking

Related docs:

- [Supported Input Types](docs/input-types.md)
- [Multi-Column Fusion Indexes](docs/multicolumn-fusion-indexes.md)
- [Multi-Field Search](docs/multi-field-search.md)
- [Hybrid Vector/BM25 Search](docs/hybrid-search.md)
- [Hybrid Fusion Engine](docs/hybrid-fusion-engine.md)
- [Index Policy](docs/index-policy.md)

If you want the highest and most stable search-path performance for a mostly
static benchmark or batch-refreshed corpus, use manual consistency and refresh
explicitly:

```sql
DROP INDEX IF EXISTS docs_bm25_idx;

CREATE INDEX docs_bm25_idx
    ON docs USING psql_bm25s (body)
    WITH (
        method = 'lucene',
        idf_method = 'lucene',
        consistency = 'manual'
    );

SELECT psql_bm25s_refresh_index('docs_bm25_idx'::regclass);
```

## Canonical Retrieval APIs

Use these as the default exact BM25 entry points:

- `psql_bm25s_search_ids_result(...)`
- `psql_bm25s_search_tokens_result(...)`

These are the clearest semantic surface and the main benchmark path.

## Query Model

The extension exposes three layers of query surface:

1. Canonical exact BM25 APIs
   - `psql_bm25s_search_ids_result(...)`
   - `psql_bm25s_search_tokens_result(...)`
2. SQL convenience retrieval
   - `psql_bm25s_search_query(...)`
   - `psql_bm25s_search_query_result(...)`
3. Planner/operator integration
   - `@@`
   - `<=>`

The canonical exact BM25 contract is defined by the `_result(...)`
retrieval APIs. They are the main benchmark path and the clearest
semantic surface.

Important semantic boundaries:

- `@@` is a document-match predicate, not a ranking API
- `<=>` aligns with true BM25 ordering only when PostgreSQL executes a
  real `psql_bm25s` index scan
- raw-query retrieval is exact for the supported surface, but grouped
  boolean and phrase queries may use bounded heap verification and are
  intentionally slower than simple array-based retrieval

## Hybrid BM25/Vector Fusion

For RAG-style ranking, `psql_bm25s` can combine BM25 candidates, vector
candidates, and other ranked SQL candidate sources into one weighted top-k
inside PostgreSQL. The fusion path is C-backed and keeps vector support
optional: `pgvector`, VectorChord, or another vector extension can own vector
retrieval, while `psql_bm25s` owns normalization, weighting, de-duplication,
and final ordering.

Use [Hybrid Vector/BM25 Search](docs/hybrid-search.md) for query examples and
[Hybrid Fusion Engine](docs/hybrid-fusion-engine.md) for implementation
boundaries, performance guidance, and validation coverage.

## Mutable-Workload Index Design

The mainline extension now includes a PostgreSQL-native maintenance
design that extends the original `bm25s` storage model.

The goal is not to change BM25 semantics. The goal is to make the index
more maintainable and operationally useful for database workloads.

Current design highlights:

- exact-stats storage payload in the serialized format
- persisted maintenance metadata on the index metapage
- top-level transaction batching for repeated writes
- threshold-bounded deferred maintenance
- exact base-plus-delta overlays for bounded deferred `INSERT` /
  `UPDATE`
- opt-in query-first eventual maintenance for stale-tolerant large
  knowledge-base workloads
- exact vacuum-driven tombstones for `DELETE`
- maintenance-state introspection and policy recommendation
- restart, crash-recovery, and physical-replication-safe storage

This is the main architectural enhancement over the original
single-payload `bm25s`-style storage approach.

Current maintenance reloptions:

- `consistency`
- `auto_rebuild_threshold`
- `auto_rebuild_delta_bytes`
- `auto_rebuild_churn_ratio`
- `query_overlay_max_records`
- `query_overlay_max_bytes`
- `query_overlay_timeout_ms`
- `maintenance_worker_cooldown_ms`
- `maintenance_worker_max_indexes`

For the full `CREATE INDEX ... WITH (...)` parameter reference, including
scoring, scalar-text tokenization, exact maintenance, and query-first eventual
presets, see [Index Parameters](docs/index-parameters.md).

Current maintenance helpers:

- `psql_bm25s_index_maintenance_state(regclass)`
- `psql_bm25s_index_maintenance_policy(regclass)`
- `psql_bm25s_index_maintenance_policy_details(regclass)`
- `psql_bm25s_recommend_maintenance_policy(regclass, profile text)`
- `psql_bm25s_refresh_index(regclass)`
- `psql_bm25s_maintain_index(regclass)`
- `psql_bm25s_try_maintain_index(regclass)`
- `psql_bm25s_maintain_due_indexes(max_indexes integer DEFAULT 1)`

## Durability and Replication

The current implementation is a native PostgreSQL index relation.

That means:

- index pages live in ordinary PostgreSQL index storage
- writes are WAL-logged
- the index survives restart and crash recovery
- the index participates in physical replication like other PostgreSQL
  indexes

Logical replication follows normal PostgreSQL behavior:

- table rows replicate
- index relations do not replicate as logical data objects
- indexes should be created or rebuilt on the subscriber side

## Testing

Current validation coverage includes:

- standalone unit tests
- PostgreSQL `pg_regress` integration tests
- maintenance-state and policy regression coverage
- restart smoke
- crash-recovery smoke
- physical-replication smoke
- concurrent maintenance stability smoke and broader stress runs

Run the main validation suite with:

```bash
ctest --test-dir build_tmp --output-on-failure
make installcheck
```

## Release Automation

Current release line:

- extension version: `0.3.0`
- supported release targets:
  - PostgreSQL `17`
  - PostgreSQL `18`
  - Docker image based on official `postgres:18`
- release artifact formats:
  - `.zip`
  - GitHub Packages container image at `ghcr.io/intelligent-internet/psql_bm25s`

Automation model:

- pushes and pull requests build and test on GitHub Actions
- versioned releases are created from Git tags such as `v0.3.0`
- GitHub Releases use autogenerated release notes based on commits since
  the previous tag
- release assets are built per PostgreSQL major and uploaded as zip
  packages plus checksum files
- each release also publishes a PostgreSQL 18 Docker image to GitHub
  Packages

Current workflows:

- `CI`
  - runs on push to `main` and on pull requests
  - builds, tests, and packages for PostgreSQL `17` and `18`
  - pushes the PostgreSQL `18` Docker image to GitHub Packages on
    successful `main` pushes
- `Release`
  - runs on tag push matching `v*`
  - rebuilds, retests, packages, publishes a GitHub Release, and
    pushes the versioned PostgreSQL `18` Docker image to GitHub Packages
- `Prepare Release`
  - manual workflow-dispatch helper
  - takes a human-chosen `major.minor` series such as `0.1`
  - auto-increments the patch version, updates extension version files,
    creates the tag, and pushes it

The intended release practice is:

1. merge validated changes to `main`
2. run `Prepare Release` with the intended release series
3. let the tag-triggered `Release` workflow publish `vX.Y.Z`

## Documentation

Check these links for detailed documentation:

- [Documentation Root](docs/)
- [Architecture and Design](docs/architecture-and-design.md)
- [Engineering blog draft](docs/blog.md)
- [Technical Report](docs/technical-report.md)
- [API Reference](docs/api-reference.md)
- [Index Parameters](docs/index-parameters.md)
- [Supported Input Types](docs/input-types.md)
- [Hybrid Vector/BM25 Search](docs/hybrid-search.md)
- [Hybrid Fusion Engine](docs/hybrid-fusion-engine.md)
- [Query Semantics](docs/query-semantics.md)
- [Multi-Field Search](docs/multi-field-search.md)
- [Field-Aware Index Planning](docs/field-aware-index-planning.md)
- [Index Policy](docs/index-policy.md)
- [Online Maintenance Future Plan](docs/online-maintenance-future-plan.md)
- [Performance and Benchmarks](docs/performance/README.md)
- [Testing and Validation](docs/testing-and-validation.md)
- [Competitive Analysis](docs/analysis/README.md)

## Future Work

The current branch-local Tantivy-inspired fast-path work is effectively
closed out. The remaining roadmap is broader project work rather than
one more round of local collector tweaks:

See also:

- [Field-Aware Index Planning](docs/field-aware-index-planning.md)
- [Online Maintenance Future Plan](docs/online-maintenance-future-plan.md)

1. deeper storage and representation work for lower read-path overhead
2. stronger heap and `text[]` fetch redesign, especially for phrase- and
   verification-heavy paths
3. more architectural query-state reuse where it can be made exact and
   stable
4. stronger differential fuzzing and randomized correctness checks
5. prepared and index-bound query values
6. broader filtered ranked scans and clearer top-k diagnostics
7. better native APIs for pretokenized corpora
8. richer tokenizer and normalization profiles
9. longer-run maintenance policy tuning and workload replay
10. future index-format research for phrase-heavy workloads
11. richer presentation helpers beyond token-stream output
