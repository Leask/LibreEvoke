# ParadeDB-Oriented SQL Compatibility Report

Date: 2026-03-26
Branch: `codex/sql-enhancements`

## Purpose

This report records the current direction for adding more SQL-native
search surfaces to `psql_bm25s` after reviewing the strengths of
ParadeDB's API design.

The goal is not drop-in compatibility. The goal is to absorb the parts
of ParadeDB's SQL ergonomics that help real database applications while
preserving the current strengths of `psql_bm25s`:

- exact canonical BM25 retrieval through the current C core
- predictable PostgreSQL access-method behavior
- strong read-path performance
- explicit, controlled semantics instead of planner-only magic

## Scope

This report focuses on SQL-facing search capabilities:

- query entry points
- ranking and score projection
- boolean and field-aware query expression
- filtered top-k SQL shapes
- integration with application-side query builders

It does not propose replacing the current `bm25s`-aligned scoring core,
the storage format, or the maintenance model.

## Current `psql_bm25s` SQL Surface

Today the main SQL surfaces are:

- canonical exact retrieval:
  - `psql_bm25s_search_ids_result(...)`
  - `psql_bm25s_search_tokens_result(...)`
- convenience raw-query retrieval for `text[]`:
  - `psql_bm25s_search_query_result(...)`
  - `psql_bm25s_search_query_result_cfg(...)`
- operators:
  - `@@` for boolean match
  - `<=>` for ordered retrieval when PostgreSQL chooses a real
    `psql_bm25s` index path
- text helpers:
  - tokenization
  - normalization
  - highlight
  - snippet

Important semantic boundaries:

- `_result(...)` is the canonical exact BM25 contract.
- `@@` is a document-match predicate, not a scoring API.
- `<=>` is a planner/operator integration surface and only matches true
  BM25 ordering when it actually runs as a `psql_bm25s` index scan.

## Why Add More SQL Compatibility

Many database applications want a search extension to look and feel more
native inside SQL. The recurring needs are usually:

1. a concise query operator or helper
2. a way to retrieve scores with IDs in one SQL shape
3. a way to combine search, filters, sort, and limit
4. a way to express boosting or multiple query fields
5. a way to reuse prepared query values without reparsing
6. behavior that remains stable under replication and maintenance

`psql_bm25s` already covers the last point well. The largest gap is SQL
ergonomics, not BM25 correctness.

## Typical Database Requirements

Without relying on any one external application, a typical production
database search workload tends to require:

### 1. Direct SQL Retrieval

Applications often want SQL that looks like:

- find matching documents
- return IDs and scores
- limit to top-k

This is already possible in `psql_bm25s`, but the canonical surface is
function-oriented rather than operator-oriented.

### 2. Filtered Ranked Retrieval

A typical query is not just "search, then rank". It is:

- search
- filter by metadata
- order by relevance
- limit to top-k

This is one of the strongest reasons to improve SQL ergonomics while
protecting index fast paths.

### 3. Score Availability

Applications often want a score column for:

- fusion with vector scores
- thresholding
- UI/debug output
- ranking diagnostics

This need is legitimate, but the SQL design matters. A naive
row-by-row `score(id)` function would be convenient and dangerous.

### 4. Field-Aware Search

Typical text workloads separate:

- title
- abstract
- body
- introduction
- chunk text

Applications then fuse scores across fields or weight fields
differently. ParadeDB exposes a friendlier story here than
`psql_bm25s` currently does.

### 5. Bulk Load Versus Steady-State Querying

Applications need both:

- high-quality read performance
- operationally reasonable write behavior

`psql_bm25s` already has a strong story here through:

- automatic maintenance
- explicit refresh
- policy guidance

That part does not need to become ParadeDB-like.

## What ParadeDB Gets Right For SQL Design

ParadeDB suggests several useful design principles:

1. layer convenience syntax over a canonical internal query model
2. make top-k and filtered search first-class SQL concepts
3. provide a richer query-builder story than a single raw operator
4. expose score and ranking in a way that is practical for SQL users

The useful lesson is not the exact symbols. The useful lesson is the
shape of the API stack.

## What We Should Not Copy

The following would be bad fits for `psql_bm25s`:

### 1. Planner-Only Semantics

We should not introduce surfaces that are only correct when planner
rewriting happens to trigger.

If a surface has fallback behavior, that behavior must be explicit and
documented.

### 2. Row-By-Row Scoring Functions

A generic scalar function such as:

- `score(id)`

looks attractive, but it tends to push execution into per-row function
evaluation and away from the current exact top-k path.

This is the single biggest SQL compatibility trap.

### 3. Silent Semantic Drift

We should not silently change:

- normalization policy
- parser behavior
- canonical ranking semantics

just to imitate a friendlier surface.

### 4. Full Drop-In Query-Language Emulation

Complete drop-in emulation of another extension's SQL contract would add
substantial parser, planner, and execution burden while weakening the
clarity of the current API.

That is not the target.

## Compatibility Opportunities By Risk

### Low Risk: Safe To Add First

These are mostly SQL wrappers over existing capabilities.

#### A. More SQL-Native Query Wrappers

Add concise helper functions or operator aliases that still route to:

- `psql_bm25s_search_query_result(...)`
- `psql_bm25s_search_tokens_result(...)`

This is mainly API expansion, not execution redesign.

#### B. Prepared and Index-Bound Query Values

Add typed query values or helper constructors so SQL can express:

- "this parsed query belongs to this index"

Benefits:

- cleaner API layering
- less repeated parsing work
- closer alignment to real corpus-dependent ranking semantics

This is already listed in mainline future work and should move forward.

#### C. Explicit Filtered Ranked Retrieval Helpers

Add table-returning helpers that combine:

- query
- score
- rank order
- top-k

without requiring users to hand-assemble the SQL around lower-level
pieces.

This improves ergonomics without forcing row-by-row score evaluation.

### Medium Risk: Worth Doing With Care

#### A. `@@@`-Style Rich Query Entry Point

A richer operator-like surface is reasonable if it remains a front end
to the current raw-query parser and exact retrieval implementation.

This is acceptable only if:

- it is explicit about what object types it applies to
- it does not redefine the canonical BM25 contract
- fallback semantics remain documented

#### B. Field-Aware Query Builder Helpers

Field-aware helpers could add real value for applications that weight:

- title
- abstract
- introduction
- body

But this should start as:

- explicit helper functions
- limited structured builders

not as a full general-purpose mini-language.

#### C. Score-Carrying Result Surfaces

A SQL API that returns:

- `doc_id`
- `score`
- maybe `rank`

is valuable.

But it should be implemented as a table-returning search result surface,
not as a generic scalar `score(id)` function.

### High Risk: Avoid For Now

#### A. Generic Per-Row `score(id)` Compatibility

This has the highest risk of:

- breaking top-k fast paths
- encouraging slow SQL shapes
- hiding performance regressions under a familiar API

#### B. Full Fielded Query-Language Drop-In

Trying to clone another extension's exact query language too early would
move effort away from the stronger goal:

- preserving exact retrieval performance
- improving explicit SQL layering

#### C. Compatibility That Requires Core Executor Redesign

If a compatibility surface demands:

- new planner hooks everywhere
- row-local score reconstruction
- planner-magic semantics

it should be rejected or postponed.

## Performance Impact Assessment

The practical question is whether this work is only about functionality
or whether it endangers the current read-path advantage.

### Where Performance Risk Is Low

Risk is low when a new surface:

- ultimately calls the same exact retrieval code
- preserves the current top-k execution shape
- keeps query parsing separate from document-by-document scoring

Examples:

- prepared/index-bound query values
- helper wrappers over `_result(...)`
- table-returning score/result APIs built on the canonical path

### Where Performance Risk Is High

Risk becomes real when a new SQL surface causes:

- per-row score evaluation
- planner blindness to the index fast path
- search followed by SQL-side re-ranking of large candidate sets
- generic compatibility behavior outside the access method

That is why compatibility work must be organized around preserving the
existing canonical path instead of hiding it.

## Recommended Direction

The right direction is:

1. keep `_result(...)` as the exact BM25 ground truth
2. add richer SQL wrappers on top of the current core
3. add typed prepared/index-bound query values
4. add score-carrying table-returning APIs
5. add limited field-aware query helpers only after the previous layers
   are stable

This is not drop-in compatibility. It is capability alignment without
giving up the project's current performance model.

## Non-Goals

This branch should explicitly avoid:

- full ParadeDB emulation
- generic scalar `score(id)` compatibility
- planner-only hidden semantics
- silent normalization behavior changes
- changes that weaken the current exact retrieval contract

## Execution Principle

Start from the safest additions first:

- SQL wrappers
- prepared query values
- structured result surfaces

Only then move toward richer field-aware and compatibility-oriented SQL
features, and only if benchmarks stay green.

## Success Criteria

This direction is successful if:

1. common SQL search workflows become easier to express
2. no canonical exact retrieval path is weakened
3. benchmark-critical read performance stays within the current class
4. filtered ranked queries become easier to write and easier to reason
   about
5. compatibility gains come from layering, not from hiding execution
   costs

## Branch Outcome

This branch now satisfies the intended direction of the report:

- SQL ergonomics improved through layered helpers instead of hidden
  planner behavior
- `_result(...)` remained the canonical exact BM25 contract
- no generic scalar `score(id)` compatibility was introduced
- filtered/ranked SQL shapes gained explicit observability helpers
- limited field-aware helpers were added without changing the underlying
  retrieval model
- a focused field-helper benchmark slice was added to confirm exact
  result equivalence and bounded wrapper overhead

The practical outcome is:

- useful ParadeDB-style SQL ideas were absorbed
- drop-in compatibility was deliberately avoided
- the branch stayed inside the intended performance and semantic guard
  rails
