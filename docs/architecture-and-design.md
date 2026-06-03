# Architecture and Design

`ii42` is organized around four layers.

## 1. BM25 Core

Core file:

- `src/ii42_core.c`

Responsibilities:

- BM25 scoring variants
- corpus statistics
- sparse postings and score storage
- top-k retrieval
- upstream-aligned ranking semantics

This is the layer that stays closest to upstream `bm25s`.

## 2. Stable Binary Storage

Core file:

- `src/ii42_storage.c`

Responsibilities:

- stable little-endian serialization
- stored payload for the internal `ii42_index` SQL type
- stored payload for the PostgreSQL index relation

Current storage extends the earlier single-payload design with exact
stats required for maintainable mutable workloads:

- per-posting term frequency
- per-document document length
- per-term document frequency

## 3. PostgreSQL Type and Function Bindings

Core file:

- `src/ii42_pg.c`

Responsibilities:

- `ii42_index` I/O
- standalone builder and top-k functions
- SQL-visible helpers around the core storage type

## 4. PostgreSQL Access Method

Core file:

- `src/ii42_am.c`

Responsibilities:

- `CREATE INDEX USING ii42`
- ordered scans through `<=>`
- predicate scans through `@@`
- canonical retrieval APIs over stored indexes
- mutable-workload maintenance
- maintenance introspection and policy recommendation

## Main Design Rules

- canonical exact BM25 retrieval stays in native C
- no SQL/SPI fallback in the hot retrieval path
- PostgreSQL durability and physical replication are first-class
- write-side maintenance may be more expensive if needed to protect
  query throughput
- storage evolution may change maintenance mechanics, but not the BM25
  scoring contract

## Mainline Enhancement Over Original bm25s Storage

Original `bm25s` is optimized for fast retrieval over a static or
externally managed corpus. `ii42` adds the database-facing layer:

- persisted maintenance metadata
- transaction-aware batching
- threshold-bounded deferred maintenance
- exact base-plus-delta overlays
- vacuum-driven delete tombstones
- restart / crash / replication-safe storage inside PostgreSQL

This is the main architectural extension beyond upstream.
