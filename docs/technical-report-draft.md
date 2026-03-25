# psql_bm25s Technical Report (Draft)

Date: 2026-03-24
Status: Draft

## Abstract

`psql_bm25s` is a PostgreSQL extension for exact BM25-family lexical
retrieval. The project is inspired by the `bm25s` technical report and
its central observation: much of BM25 retrieval cost can be moved from
query time to index time by eagerly computing per-term document
contributions and storing them in sparse form. This project keeps that
core ranking contract where it matters most, then extends it into a
database-native setting with native PostgreSQL index storage, SQL
query surfaces, crash recovery, physical replication, and maintenance
mechanisms for mutable workloads. This draft describes the algorithmic
foundation inherited from `bm25s`, the PostgreSQL-specific design
choices in `psql_bm25s`, and the main architectural enhancement over
the original static-corpus model: a more maintainable storage and
maintenance design for frequent `INSERT`, `UPDATE`, and `DELETE`.

## 1. Introduction

Lexical retrieval remains important because it is exact, transparent,
training-free, and operationally predictable. The `bm25s` report shows
that a Python implementation can become dramatically faster if it
reformulates BM25 retrieval around eager sparse scoring rather than
computing token contributions only at query time.

That result is important, but a database extension faces an additional
set of constraints that are mostly outside the scope of the original
report:

- indexes must live inside PostgreSQL storage
- writes must interact with transactions
- restart and crash recovery must preserve index state
- physical replication must reproduce index state correctly
- SQL users need explicit query surfaces and operational controls
- row churn must be handled without collapsing read performance

`psql_bm25s` is designed around those database constraints while
keeping the BM25 scoring model aligned with the `bm25s` family.

## 2. Algorithmic Foundation from BM25S

The `bm25s` report describes two core implementation ideas that are
directly relevant here.

### 2.1 Eager sparse scoring

Instead of waiting for a query to arrive and then computing all token
contributions on demand, `bm25s` precomputes the score contribution of
each indexed term for each document at index time. Terms that do not
occur in a document contribute zero for the sparse variants, so the
result can be stored sparsely.

At retrieval time, a query is evaluated by:

- selecting the sparse rows corresponding to query terms
- summing those rows across the query dimension
- applying top-k selection to the resulting document score vector

This changes the hot path from repeated BM25 arithmetic toward sparse
row access plus summation.

### 2.2 Sparse storage and top-k retrieval

The `bm25s` report uses sparse matrix storage and specifically notes
the practicality of CSC-style storage for efficient access. The report
also emphasizes that top-k selection does not need a full sort; a
selection strategy such as partial partitioning is sufficient for the
exact top-k set.

These two ideas are central to the present project:

- sparse storage remains the core representation
- exact top-k remains the default contract
- the retrieval hot path is still designed around sparse access rather
  than SQL/SPI execution

### 2.3 Variant support and non-occurrence adjustments

The `bm25s` report also describes how sparsity extends naturally to
Lucene, Robertson, and ATIRE style variants, and how BM25L and BM25+
can still be supported exactly by shifting scores relative to a
non-occurrence baseline. That observation matters because it means the
project can preserve exact variant semantics without giving up sparse
retrieval.

`psql_bm25s` keeps this alignment for the supported variants:

- `robertson`
- `lucene`
- `atire`
- `bm25l`
- `bm25+`

## 3. Project Scope and Design Goals

The goal of `psql_bm25s` is not to reproduce the original Python API.
The goal is to preserve the retrieval contract while embedding it into
PostgreSQL as a first-class index access method.

The main design goals are:

1. exact BM25-family semantics on the canonical retrieval path
2. PostgreSQL-native durability and physical replication
3. SQL-visible indexing and retrieval
4. high read performance as the top priority
5. more maintainable behavior under row churn than a purely static
   offline artifact

The design explicitly accepts that write-side maintenance may be more
expensive if that is required to protect exact reads and stable query
throughput.

## 4. System Architecture

The implementation is organized as four layers.

### 4.1 BM25 core

Files:

- `src/psql_bm25s_core.c`
- `src/psql_bm25s_core.h`

Responsibilities:

- BM25-family scoring logic
- corpus statistics
- sparse postings and score storage
- top-k retrieval
- exact-score rescoring support for mutable maintenance

This is the layer that stays closest to the `bm25s` retrieval model.

### 4.2 Stable binary storage

Files:

- `src/psql_bm25s_storage.c`

Responsibilities:

- portable little-endian serialization
- storage for the `psql_bm25s_index` SQL type
- storage for payloads inside PostgreSQL index relations

The mainline design extends the earlier single-payload model with the
exact statistics needed for more maintainable mutable workloads:

- per-posting term frequency
- per-document document length
- per-term document frequency

These are not a change in retrieval semantics. They are extra state
needed to keep exact scoring possible while maintenance becomes more
database-friendly.

### 4.3 PostgreSQL bindings

Files:

- `src/psql_bm25s_pg.c`

Responsibilities:

- SQL type I/O
- standalone builder helpers
- standalone top-k helpers
- utility functions around the serialized storage type

### 4.4 PostgreSQL access method

Files:

- `src/psql_bm25s_am.c`

Responsibilities:

- `CREATE INDEX USING psql_bm25s`
- canonical exact retrieval over stored indexes
- ordered scans through `<=>`
- predicate scans through `@@`
- mutable-workload maintenance
- maintenance introspection and recommendation

## 5. PostgreSQL Adaptation of the Retrieval Model

### 5.1 Native index relation

Unlike an offline matrix stored outside the database, `psql_bm25s`
stores its state inside a PostgreSQL index relation. This makes the
index participate in ordinary PostgreSQL durability mechanisms:

- WAL logging
- crash recovery
- restart persistence
- physical replication

This is the main structural step from a fast retrieval library toward a
database index.

### 5.2 Canonical retrieval APIs

The extension defines two canonical exact retrieval surfaces:

- `psql_bm25s_search_ids_result(...)`
- `psql_bm25s_search_tokens_result(...)`

These functions are the clearest definition of the exact BM25 contract
in this project and are the primary performance path. Other SQL
surfaces exist for usability, but the `_result(...)` functions are the
right reference point for exactness and benchmarking.

### 5.3 SQL convenience surfaces

On top of the canonical path, the extension adds:

- raw-query retrieval
- grouped boolean parsing
- prefix handling
- bounded phrase verification
- document-match predicates through `@@`
- ordered scan integration through `<=>`
- tokenization, normalization, stemming, and highlighting helpers

These surfaces are designed so that convenience features do not replace
the exact canonical path as the semantic center of the system.

## 6. Mainline Enhancement: Maintainable Mutable Indexes

The most important architectural enhancement over the original static
`bm25s` storage model is mutable-workload maintenance.

### 6.1 Problem

The original eager sparse idea is strongest when the corpus is stable.
Inside PostgreSQL, however, indexes must survive frequent:

- `INSERT`
- `UPDATE`
- `DELETE`

If every change forced a full rebuild immediately, operational cost
would be too high. If changes were ignored, the index would stop
behaving like a real database index.

### 6.2 Exact-stats payload

To support more flexible maintenance without changing BM25 semantics,
the payload stores enough exact statistics to support exact rescoring
and exact overlays:

- posting-level term frequency
- document length
- term-level document frequency

This is the key storage extension that turns a static sparse payload
into something that can support exact maintenance decisions.

### 6.3 Persisted maintenance metadata

The index metapage tracks maintenance state such as:

- pending writes
- pending deletes
- rebuild count

This metadata lets the index expose its state through SQL and survive
restart or replication with the rest of the relation.

### 6.4 Threshold-bounded deferred maintenance

The mainline index can run in either manual-refresh mode or automatic
maintenance mode. In automatic mode, maintenance can be bounded by
reloptions such as:

- `auto_rebuild_threshold`
- `auto_rebuild_delta_bytes`
- `auto_rebuild_churn_ratio`

The key idea is to defer some maintenance work when the pending state
is still small enough to preserve exact reads through a bounded overlay.

### 6.5 Exact base-plus-delta overlays

The project extends the static payload model with exact bounded
overlays for:

- inserted rows
- updated rows
- vacuum-materialized delete tombstones

Canonical reads remain exact by combining:

- the persisted base payload
- bounded deferred delta state
- visibility-aware delete handling

This keeps the read path exact without forcing immediate full rebuilds
for every small mutation.

### 6.6 Operational introspection

The extension exposes maintenance state and policy helpers, including:

- `psql_bm25s_index_maintenance_state(regclass)`
- `psql_bm25s_index_maintenance_policy(regclass)`
- `psql_bm25s_recommend_maintenance_policy(regclass, profile text)`
- `psql_bm25s_refresh_index(regclass)`

This is an explicitly database-oriented addition. The intent is to make
index maintenance observable and tunable rather than hidden.

## 7. Correctness, Durability, and Replication

The design treats PostgreSQL durability as a first-class requirement.

Current mainline behavior includes:

- persisted index pages in PostgreSQL storage
- WAL-logged index updates
- restart-safe maintenance metadata
- crash-recovery coverage
- physical replication coverage

The project also includes stress and smoke validation around:

- restart
- crash recovery
- physical replication
- concurrent maintenance behavior

This is a major difference from treating the retrieval structure as an
external artifact managed outside the database.

## 8. Performance Model

The project keeps the same general performance philosophy as `bm25s`:

- do expensive scoring work ahead of query time where possible
- keep the hot retrieval path in native code
- preserve exact top-k as the default behavior

At the same time, the database setting introduces overheads that do not
exist in a standalone retrieval library:

- executor and function-call overhead
- SQL marshalling and tuple materialization
- MVCC visibility checks
- maintenance coordination

The implementation therefore separates performance concerns into two
categories:

1. canonical read performance on `_result(...)` retrieval
2. write/maintenance cost under row churn

The project benchmarks both dimensions in the repository documentation.
Read performance remains the primary optimization target; maintenance is
designed to be more flexible, but not at the expense of collapsing the
exact read path.

## 9. Current Limitations

The present design still has boundaries.

- Canonical exact retrieval is strongest on the explicit `_result(...)`
  APIs; SQL convenience layers are broader but not always equally cheap.
- `<=>` only matches the exact BM25 ordering when PostgreSQL is
  executing a real `psql_bm25s` index scan.
- Post-delete exact corpus-statistics synchronization still relies on
  PostgreSQL `VACUUM`.
- The current text processing stack is practical and configurable, but
  it is not intended to replace a full external search-text ecosystem.
- Long-running same-machine benchmarking on slower hosts can be
  dominated by the upstream rerun rather than the PostgreSQL extension
  itself.

## 10. Conclusion

`psql_bm25s` should be understood as a PostgreSQL-native extension that
inherits the most important retrieval insight from `bm25s` and then
extends it for database reality.

The inherited idea is:

- eager sparse scoring with exact BM25-family semantics

The main project-specific contribution is:

- turning that retrieval model into a durable, replicated,
  SQL-addressable, and more maintainable PostgreSQL index

In that sense, `psql_bm25s` is not merely a wrapper around `bm25s`.
It is a database-oriented system design that preserves the BM25
contract while adding the storage, maintenance, and operational
properties that a PostgreSQL extension must have.

## References

- BM25S technical report:
  <https://arxiv.org/abs/2407.03618>
- BM25S codebase:
  <https://github.com/xhluca/bm25s>
- `psql_bm25s` project repository:
  <https://github.com/Intelligent-Internet/psql_bm25s>
