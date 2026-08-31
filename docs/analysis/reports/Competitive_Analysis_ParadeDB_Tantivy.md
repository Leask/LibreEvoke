# ParadeDB Tantivy Fork Analysis

Date: 2026-04-01

This note reviews
[`paradedb/tantivy`](https://github.com/paradedb/tantivy) from the
perspective of `psql_bm25s`.

The goal is not to copy Tantivy or turn `psql_bm25s` into a Lucene-style
segment engine. The goal is to identify where Tantivy's speed comes from,
separate inherited Tantivy strengths from ParadeDB-specific changes, and
record what is worth learning.

No new benchmarks were run for this note. The conclusions below come from
source inspection only.

## Scope and Sources

Primary sources inspected:

- [`paradedb/tantivy` repository](https://github.com/paradedb/tantivy)
- [`README.md`](https://github.com/paradedb/tantivy/blob/main/README.md)
- [`ARCHITECTURE.md`](https://github.com/paradedb/tantivy/blob/main/ARCHITECTURE.md)
- [`CHANGELOG.md`](https://github.com/paradedb/tantivy/blob/main/CHANGELOG.md)
- [`Cargo.toml`](https://github.com/paradedb/tantivy/blob/main/Cargo.toml)
- [`src/collector/top_score_collector.rs`](https://github.com/paradedb/tantivy/blob/main/src/collector/top_score_collector.rs)
- [`src/collector/sort_key_top_collector.rs`](https://github.com/paradedb/tantivy/blob/main/src/collector/sort_key_top_collector.rs)
- [`src/collector/filter_collector_wrapper.rs`](https://github.com/paradedb/tantivy/blob/main/src/collector/filter_collector_wrapper.rs)
- [`src/query/range_query/range_query_fastfield.rs`](https://github.com/paradedb/tantivy/blob/main/src/query/range_query/range_query_fastfield.rs)
- [`src/index/merge_optimized_inverted_index_reader.rs`](https://github.com/paradedb/tantivy/blob/main/src/index/merge_optimized_inverted_index_reader.rs)
- [`src/schema/document/default_document.rs`](https://github.com/paradedb/tantivy/blob/main/src/schema/document/default_document.rs)

## First Clarification: What This Repository Actually Is

This repository presents itself as Tantivy. The package metadata still points
at Quickwit's Tantivy homepage and repository, and the README still describes
it as a Rust full-text search library strongly inspired by Lucene.

That matters because the main performance story here is not "ParadeDB added a
few local speed hacks". The main performance story is that this codebase
inherits the performance properties of Tantivy itself: segment-oriented
indexing, mmap-backed readers, block-compressed postings, fast fields,
specialized collectors, and aggressive query-path specialization.

I did not find evidence in the current repository metadata or docs that this
repository is specifically presented as a `bm_search` fork. The safer and
more accurate description is:

- it is a ParadeDB-maintained Tantivy fork
- it is used as part of ParadeDB's broader search stack
- most core search-performance advantages come from Tantivy's own
  architecture

## Executive Summary

The biggest performance levers visible in `paradedb/tantivy` are:

1. specialized top-k collectors instead of generic heap-heavy ranking
2. broad use of fast-field and columnar execution paths for sort, filter, and
   range operations
3. mmap-centric, compact on-disk reader design with low anonymous-memory cost
4. segment and merge engineering that keeps both search and indexing scalable
5. block-oriented compression and SIMD-friendly inner loops in low-level data
   structures

The most important competitive conclusion for `psql_bm25s` is:

- Tantivy is fast because it is engineered as a complete search engine core,
  not because of one isolated trick.
- The parts most worth learning from are not the full segment architecture,
  but the way it specializes execution for top-k, filtering, sorting, and
  range queries.
- The current ParadeDB fork does not appear to derive its speed from a large
  set of ParadeDB-only performance patches. Most of the important speed story
  is upstream Tantivy design.

## Where the Performance Mostly Comes From

### 1. Top-k collection is treated as a dedicated hot path

This is one of the clearest performance themes in the code and changelog.

The changelog explicitly calls out:

- "Faster TopN: replace BinaryHeap with TopNComputer"
- `collect_block`
- fast-field sorting in `TopDocs`
- string fast-field support in `TopDocs`

The collector implementation reflects this. In
`src/collector/top_score_collector.rs`, the top-k path is not a naive
"collect everything and sort later" design. The collector comment states that
it repeatedly truncates with a median-based strategy after `K * 2` documents
and uses pattern-defeating quicksort, targeting roughly `O(N + K)` behavior.

`src/collector/sort_key_top_collector.rs` extends the same idea to sort-key
collection. It uses `TopNComputer` directly and merges only bounded top-k
state across segments.

This matters because top-k is the core user-facing query shape. Tantivy makes
that path first-class instead of treating it as a generic collector problem.

What to learn:

- collector design matters as much as scoring speed
- top-k needs specialized bounded-state machinery
- sorted top-k should have dedicated code paths, not generic post-processing

### 2. Fast fields are used aggressively to avoid the text path when possible

Tantivy's fast fields are its equivalent of doc values / columnar
random-access structures. In the architecture doc, they are treated as
central to ranking, aggregation, and post-filtering.

The most concrete example is
`src/query/range_query/range_query_fastfield.rs`. The file explicitly says
that if a fast-field implementation is available, the range query should use
that path instead of the default term-dictionary plus postings path.

That is a major performance lever. It means Tantivy does not force every
filter-like operation through the inverted text machinery. It dispatches to a
cheaper execution engine when field layout permits it.

`src/collector/filter_collector_wrapper.rs` shows the same philosophy on the
collector side: filtering can be performed against fast-field values and even
uses `collect_block` to pass filtered doc blocks downstream.

The changelog reinforces this theme with items like:

- faster fast-field range queries using SIMD
- `FastFieldRangeQuery`
- string fast-field support for `TopDocs`
- faster aggregation block fetch / full-column fast paths
- optional indices for sparse multivalued columns

What to learn:

- build more explicit field-layout-aware execution paths
- keep filter/sort/range optimization separate from pure text scoring
- where possible, route work to side structures rather than the main posting
  path

### 3. Reader-side layout is optimized for mmap and compact access

The architecture doc is explicit that Tantivy readers are designed to use
very little anonymous memory and read data straight from mmapped files.

That yields several advantages:

- low startup cost
- cheap reader reloads
- reduced heap pressure
- better cache locality on repeated searches

The README highlights this directly with:

- mmap directory
- tiny startup time
- compressed document store
- fast fields
- SIMD integer compression

On top of that, the changelog notes:

- `CompactDoc` replacing `TantivyDocument` with much smaller storage and
  similar performance
- faster sstable loading using FST-backed indices

The code aligns with this:

- `src/schema/document/default_document.rs` aliases `TantivyDocument` to
  `CompactDoc`
- `src/index/merge_optimized_inverted_index_reader.rs` uses buffered slices to
  reduce merge-time I/O overhead without loading everything into memory

What to learn:

- performance is heavily affected by read-path layout and memory behavior
- compact intermediate and stored representations can matter even when scoring
  math is unchanged
- low-memory reader design is a real performance feature, not just an
  operational convenience

### 4. Segment and merge engineering are part of the speed story

Tantivy's architecture doc makes it clear that the engine is built around
immutable segments, cheap snapshot searchers, and background merge work.

This matters because search performance is not only about per-query scoring.
It is also about:

- keeping segment counts under control
- reducing tombstones
- avoiding reader and merge I/O pathologies
- making indexing and searching coexist without constant full rewrites

The code contains merge-specific reader implementations and substantial merger
logic. The changelog also mentions many indexing and merge improvements,
including:

- faster indexing via term hashmaps in fastfield writers
- reduced indexing allocations and memory usage
- merge-related optimizations in inverted and columnar paths
- shared search executor

What to learn:

- read performance and write/merge discipline are coupled
- keeping background maintenance efficient is part of keeping queries fast
- even a read-focused engine benefits from explicit merge-optimized readers and
  maintenance paths

### 5. SIMD and blockwise compression are useful, but they are not the whole story

The README advertises SIMD integer compression, and the changelog mentions:

- SIMD linear search within blocks
- faster fast-field range queries using SIMD

This absolutely helps. But the more important observation is that SIMD is only
one layer in a broader block-oriented design:

- postings are block-compressed
- fast fields are bitpacked / columnar
- collectors support block collection
- query paths are rewritten to use block-friendly side structures

So the speed story is not "SIMD made everything fast". The speed story is
more like:

- engineer the data layout and query plan so that hot loops become cheap,
  bounded, and SIMD-friendly

What to learn:

- SIMD is most effective after the execution path and data layout are already
  well-specialized
- do not mistake one low-level optimization for the entire engine advantage

## What Seems ParadeDB-Specific vs. Inherited From Tantivy

Based on the repository state inspected here, the fork currently looks much
closer to "ParadeDB-maintained Tantivy" than to "a heavily rewritten new
search engine core".

Notable evidence:

- package metadata still points to Quickwit's Tantivy repository
- README and architecture docs still describe Tantivy itself
- the latest visible commit on the fork was Czech stemmer / stopword support,
  not a performance-core rewrite

That does not mean ParadeDB gets no benefit from maintaining the fork. It
means the bulk of the performance advantage should be credited to Tantivy's
existing architecture and long-running upstream engineering, not assumed to
be ParadeDB-only invention.

For competitive analysis, this matters because it changes the lesson:

- if ParadeDB is fast, one big reason is that it is standing on a strong
  search-engine core
- the relevant comparison target is not just ParadeDB's SQL APIs but also the
  broader Tantivy engine design underneath them

## What `psql_bm25s` Can Learn

### 1. Specialize top-k harder

Tantivy treats top-k as a dedicated algorithmic problem. `psql_bm25s` should
continue moving in that direction for ranked scan paths.

Useful directions:

- tighter bounded top-k structures
- more dedicated sorted top-k paths
- more aggressive block-oriented collector interfaces

### 2. Be clearer about fast paths

Tantivy has a strong pattern of: if field layout enables a better path, use
it explicitly.

For `psql_bm25s`, the lesson is not "become a full fast-field engine". The
lesson is:

- make execution-path dispatch more explicit
- explain when a filtered/ranked path is hitting a cheaper plan
- keep pushing native filtered ranked scans where the AM can exploit structure

### 3. Improve filter/sort side-structure strategy

Tantivy's range, sort, and filter story is strong because it has side
structures designed for them. That suggests continued work on `psql_bm25s`
side data for:

- filtered top-k
- ordered retrieval
- query-shape-aware execution

without changing the core BM25 contract.

### 4. Keep storage-layout performance in scope

Tantivy gains from compact readers, compact documents, buffered merge readers,
and memory-mapped access. For `psql_bm25s`, this reinforces that:

- on-disk layout and deserialization shape are performance-critical
- index loading and scan-start costs deserve just as much attention as pure
  scoring loops

### 5. Separate worth learning from worth copying

Tantivy's whole design is coherent, but it is coherent for a segment-based
search engine library. `psql_bm25s` should learn from:

- execution specialization
- collector design
- side structures
- maintenance/read coupling

without trying to absorb:

- the full segment architecture
- the full docstore/fast-field system design
- the whole engine-level abstraction surface

## What `psql_bm25s` Should Not Copy

### 1. Do not turn into a Tantivy clone

`psql_bm25s` is valuable partly because it remains a `bm25s`-aligned,
PostgreSQL-native extension with explicit SQL retrieval APIs. Replacing that
with a Tantivy-shaped engine would dissolve the project into something else.

### 2. Do not import the whole segment engine as a default answer

Segments, merge policies, and searcher snapshots are powerful, but they carry
substantial architectural commitments. They should not be copied merely
because they work well in Tantivy.

### 3. Do not over-interpret SIMD as the main lesson

The main lesson is execution-path specialization and data layout. SIMD helps,
but only after the rest of the engine is already structured around hot,
block-oriented loops.

## Net Assessment

The main performance advantage visible in `paradedb/tantivy` comes from a
mature search-engine core with several reinforcing properties:

- specialized top-k collectors
- fast-field / columnar dispatch for non-text work
- mmap-friendly compact reader design
- disciplined segment and merge engineering
- low-level block and SIMD optimizations

The most important competitive takeaway for `psql_bm25s` is therefore not
"copy Tantivy". It is:

- keep the BM25 core contract
- keep the PostgreSQL-native explicit API model
- invest harder in top-k specialization, filter/sort fast paths, and
  storage-layout efficiency
- treat broader engine architecture differences as context, not a blueprint

In short: Tantivy is fast mostly because it is an aggressively engineered
search core. The useful lessons for `psql_bm25s` are execution specialization
and layout discipline, not wholesale architectural imitation.
