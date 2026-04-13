# Hybrid Vector/BM25 Fusion TODO

This branch adds database-native hybrid retrieval while keeping the core
`psql_bm25s` extension usable without `pgvector`, VectorChord, or any vector
extension installed.

The target shape is late fusion inside PostgreSQL:

- ordinary SQL predicates narrow the candidate universe when practical
- BM25 sources retrieve lexical candidates through `psql_bm25s`
- vector sources retrieve semantic candidates through optional extensions
- fusion combines the per-source candidates into one weighted top-k result

## Non-Negotiable Constraints

- [x] Core install must not require `vector`, `vchord`, VectorChord, or
  any non-core PostgreSQL extension.

- [x] Existing BM25 APIs and benchmarks must stay on their current path.
  Hybrid search must be additive, not a rewrite of the single-source or
  BM25-only multi-source path.

- [x] Fusion must be explicit. A user should be able to inspect per-source
  ranks, raw scores, normalized scores, and final fused scores.

- [x] The first production-ready design is late fusion, not a physical
  hybrid index.

## Public API Plan

- [x] Add a generic hybrid source type that can represent either BM25 or
  externally supplied vector hits without referencing vector types in the
  extension schema.

- [x] Add a generic hybrid hit/result type keyed by `tid` for same-table
  fusion:

  - `ctid tid`
  - `score real`
  - optional source/debug metadata

- [x] Add BM25 source constructors:

  - source name
  - BM25 index `regclass`
  - query text
  - weight
  - optional source-specific `candidate_k`
  - optional BM25 text options

- [x] Add vector source support through generic hit arrays or source SQL.
  The core extension must accept vector candidates as ordinary rows:

  - `ctid`
  - distance or similarity
  - rank
  - weight
  - normalization mode

- [x] Add convenience documentation showing VectorChord integration with
  SQL that uses `ORDER BY embedding <-> query_vector LIMIT candidate_k`.

## Normalization And Fusion Semantics

Normalized scoring is the important correctness boundary for hybrid search.
Raw BM25 scores and vector distances are not comparable.

- [x] Implement `rrf` as the default fusion method.

  RRF should use rank only:

  - source contribution: `weight / (rrf_k + rank)`
  - default `rrf_k`: `60`
  - rank starts at `1`
  - stable tie-breaker: fused score descending, then `ctid`

- [x] Implement weighted normalized score fusion for advanced users.

  Required normalization modes:

  - `identity`: higher raw score is better
  - `negative_distance`: lower raw distance is better, stored as `-distance`
  - `inverse_distance`: `1 / (epsilon + distance)`
  - `minmax`: per-source min/max normalization over retrieved candidates
  - `zscore`: per-source z-score over retrieved candidates
  - `rank`: rank-derived `1 / rank`

- [x] Add explicit direction handling:

  - `higher_is_better`
  - `lower_is_better`

  Vector distances should not rely on users remembering to negate values.

- [x] Handle degenerate normalization safely:

  - empty source returns no rows
  - single-row min/max returns `1.0`
  - zero standard deviation returns a neutral score
  - NULL, NaN, and infinite scores are ignored or rejected explicitly

- [x] Return enough debug data to explain final ordering:

  - source count
  - matched source names
  - raw source scores
  - normalized source scores
  - ranks
  - final fused score

## Filtering Strategy

- [x] Support SQL filters by allowing users to join the hybrid hits back to
  their table and apply normal predicates.

- [x] Document the recall tradeoff of post-retrieval filters: narrow filters
  require higher `candidate_k`.

- [x] Document that partitioning is the preferred path for high-selectivity
  time filters such as `2022-01-01 <= published_at < 2024-01-01`.

## Implementation Steps

- [x] Step 1: Add pure SQL fusion primitives over generic candidate rows.

  This should not call vector APIs and should be testable with synthetic
  candidates.

- [x] Step 2: Add BM25 adapter helpers that convert
  `psql_bm25s_query_hits(...)` into generic hybrid candidates.

- [x] Step 3: Add vector adapter examples that accept externally supplied
  candidates, without requiring `vector` in the extension schema.

- [x] Step 4: Add regression tests for:

  - RRF fusion
  - each normalization mode
  - mixed BM25-like and vector-distance-like sources
  - empty sources
  - degenerate min/max and z-score inputs
  - tie stability

- [x] Step 5: Add local integration smoke using synthetic vector-like data.

- [x] Step 6: Add optional VectorChord documentation and smoke instructions.
  Run them locally only when `vector` and `vchord` are installed.

- [x] Step 7: Benchmark:

  - existing BM25-only SQL field helper benchmark
  - synthetic hybrid fusion overhead
  - candidate counts: `100`, `500`, `1000`, `5000`

- [x] Step 8: Update docs:

  - README feature list
  - API reference
  - query semantics
  - new hybrid search guide
  - testing and validation notes

## Release Plan

- [x] Bump current `main` stable line to `0.2.0`.

- [x] Push `v0.2.0` tag so the release workflow can publish the stable
  maintenance release.

- [x] Implement hybrid fusion on this feature branch.

- [x] Bump the feature branch to the next extension version after the SQL
  surface is finalized.

- [x] Open a PR to `main` after local tests and benchmark checks pass.

## Follow-Up Optimization

- [x] Add a C-level hybrid fusion fast path while keeping the SQL reference
  implementation available for diagnostics.

- [ ] Consider a streaming/table-source hybrid API if production workloads
  need very high-QPS hybrid retrieval with candidate pools far above 5000 rows
  per source. The current public API still accepts one generic composite
  candidate array so the extension can stay independent from vector types.
