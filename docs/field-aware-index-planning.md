# Field-Aware Index Planning

This document summarizes the current state of multi-field retrieval in
`psql_bm25s`, the main implementation options for future field-aware
index work, and the tradeoffs that should guide later versions.

The goal is to keep future design work grounded in the current exact
retrieval model instead of drifting into a second, loosely defined
search system.

## Current State

`psql_bm25s` already supports two different multi-field shapes.

### 1. Multi-index field-aware retrieval

This is the current structured, exact, and recommended way to do
field-aware ranking.

- each field keeps its own single-column `psql_bm25s` index
- each field runs exact top-k retrieval independently
- scores are fused after retrieval
- query-time weighting is explicit

This is exposed through:

- `psql_bm25s_search_weighted_queries(...)`
- `psql_bm25s_search_field_queries(...)`
- `psql_bm25s_search_fields(...)`

This model already supports:

- field-specific weights such as `title^3 + body^1`
- field-isolated retrieval contracts
- exact post-retrieval score fusion
- clear SQL surfaces that do not depend on hidden planner behavior

### 2. Multicolumn fusion indexes

`psql_bm25s` also supports one physical index across multiple
homogeneous columns:

- `text[]`
- `varchar[]`
- `text`
- `varchar`

The current multicolumn implementation is a fused-document model:

- input columns are concatenated in index-definition order
- scalar `text` and `varchar` columns are tokenized first
- BM25 sees one fused token stream

That means the feature behaves like one logical document assembled from
multiple sources.

It does **not** currently preserve:

- per-field identity inside the index
- per-field weighting inside one physical index
- per-field explain
- per-field normalization
- field-isolated phrase semantics

For those cases, the recommended path remains multi-index field-aware
retrieval.

## The Core Design Question

The real question is no longer whether `psql_bm25s` can support
field-aware search. It already can.

The open question is whether field-aware retrieval should stay as:

- multiple physical indexes with explicit late fusion

or whether a future version should introduce:

- a field-aware physical index

That is a storage and maintenance design question, not just a query API
question.

## Option A: Keep The Current Multi-Index Design

This is the current mainline model for field-aware ranking.

### Advantages

- simplest exact model
- no new storage format
- no new posting layout
- per-field weighting already works
- failures and maintenance stay isolated per field
- phrase and verification semantics stay field-local
- easiest model to test and reason about

### Costs

- one physical index per field
- multiple build operations
- multiple index relations to maintain
- query-time fusion requires several retrieval calls
- some candidate work may repeat across fields

### When this is the right choice

Use this design when:

- field weights matter
- field-specific semantics matter
- query explainability matters
- operational simplicity matters more than index-count reduction

For the current extension, this remains the default recommendation for
serious field-aware retrieval.

## Option B: Keep Multicolumn Fusion As A Fused-Document Feature

This is the current `multicolumn fusion index` design.

### Advantages

- one physical index object
- one build orchestration path
- no extra field-aware posting design
- useful when several columns are already one logical search document

### Costs

- no per-field weighting within that index
- no per-field explain
- phrase matching can cross field boundaries
- operator surfaces remain intentionally limited

### When this is the right choice

Use this design when:

- several columns are really one document
- you want one index object instead of several
- field boundaries do not need to remain first-class

This feature should remain a fused-document convenience feature, not be
misrepresented as a field-aware retrieval engine.

## Option C: One Physical Index With Multiple Field Sub-Indexes

This is the most realistic next step if `psql_bm25s` ever moves toward a
field-aware physical index.

In this model:

- one index relation owns the whole object
- each field still has its own internal BM25 sub-index
- queries can target one or more fields
- fusion can happen inside the extension instead of through SQL helpers

### Advantages

- one logical index object for several fields
- cleaner application-facing API
- easier future support for per-field explain
- can preserve field-local phrase semantics
- keeps the current single-field BM25 core largely reusable

### Costs

- more complex build and maintenance logic
- more complex refresh and delta recording
- more complicated verification and operator planning
- still not the same as a single unified BM25F scorer

### Why this is the most plausible future physical design

It preserves the current exact retrieval model and reuses existing
single-field building blocks. It is much less disruptive than inventing
a fully new field-aware posting layout from scratch.

If the project ever decides to build a field-aware physical index, this
is the best starting point.

## Option D: Unified Field-Aware Posting Format

This is the deepest design change:

- one physical index
- one field-aware posting structure
- one unified scorer aware of field identity
- potentially BM25F-like scoring later

### Advantages

- strongest long-term optimization ceiling
- most compact conceptual representation
- cleanest route toward full field-aware scoring models

### Costs

- largest storage-layer rewrite
- hardest maintenance story
- highest correctness risk
- highest migration and testing burden

This should be treated as long-range research, not a short-term roadmap
item.

## Does Field-Aware Mean BM25F?

No.

`psql_bm25s` already has a field-aware retrieval model today through
late fusion across multiple exact field indexes.

BM25F is one specific scoring-family design for multi-field BM25. A
field-aware system does not need to become BM25F immediately.

For this project, the sequencing should stay:

1. exact and explicit field-aware retrieval first
2. optional physical-index consolidation later
3. unified BM25F-like scoring only if the storage and maintenance costs
   are justified

## Performance Tradeoff Summary

### Multi-index field-aware retrieval

- easiest to keep exact
- easiest to validate
- highest index-count cost
- most SQL-level fusion work

### Fused-document multicolumn index

- smallest implementation cost today
- one physical index
- not suitable for field weighting

### Field-aware physical index with sub-indexes

- likely the best balance if physical consolidation becomes necessary
- preserves field identity
- raises implementation complexity materially

### Unified field-aware posting format

- highest upside
- highest design and maintenance cost
- not a near-term step

## Recommended Near-Term Direction

For near-term product work:

- keep field-aware ranking on top of separate indexes
- improve wrapper APIs and configuration ergonomics
- do not redesign storage just to hide multiple indexes

For future research:

- revisit a field-aware physical index only if index-count, build cost,
  or query-time fusion overhead becomes a demonstrated bottleneck
- prefer a sub-index container design before considering a unified
  field-aware posting format

## Practical Rule

If the requirement is:

- "I need `title^3 + body^1`"

use:

- separate indexes
- weighted query fusion

If the requirement is:

- "these columns are really one search document"

use:

- a multicolumn fusion index

If a future requirement becomes:

- "I need one physical index and true field-aware semantics"

that is the point to revisit a field-aware physical-index design.
