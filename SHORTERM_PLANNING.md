# Short-Term Planning

## Topic

Make scalar `text` / `varchar` `@@` behavior closer to the ideal
user-facing experience without introducing hidden or unstable index
selection rules.

## Current State

The branch now supports:

- scalar `text` / `varchar` indexed inputs
- scalar `@@`
- scalar `@@@`
- scalar `<=>`
- prepared queries that inherit omitted text options from the named
  scalar index reloptions

This means the strict path is already in place:

- `column @@@ psql_bm25s_query(index_name, ...)`
- `psql_bm25s_match_query(column, index_name, ...)`
- `psql_bm25s_score_query(column, index_name, ...)`

Those forms are stable even when PostgreSQL does not choose a real
`psql_bm25s` index scan.

The remaining gap is plain scalar:

- `column @@ 'query text'`

Outside a real index scan, that form still behaves only as a local raw
predicate and does not inherit hidden index reloptions.

## Desired Outcome

The ideal user experience is:

- `column @@ 'query text'` feels natural
- it stays semantically stable
- it does not depend on planner luck
- it does not silently guess among multiple possible indexes

In effect, the user-facing goal is to make:

- `column @@ 'query text'`

behave like:

- `column @@@ psql_bm25s_query(bound_index, 'query text')`

when the system has one explicit, unambiguous scalar BM25 index binding
for that column.

## Recommended Direction

### 1. Add an explicit default scalar index binding

Introduce one explicit binding concept for scalar `text` / `varchar`
match semantics.

Requirements:

- the binding must be opt-in
- it must name one concrete `psql_bm25s` index
- it must be attached to one table column
- at most one default scalar BM25 binding should exist per column

This should be a real catalog-visible or metadata-visible concept, not
an implicit heuristic.

### 2. Rewrite raw scalar `@@` through the bound prepared-query path

When a bound scalar BM25 index exists for the referenced column, the
system should lower:

- `column @@ 'query text'`

to the semantic equivalent of:

- `column @@@ psql_bm25s_query(bound_index, 'query text')`

That keeps query interpretation aligned to:

- the bound index reloptions
- the existing prepared-query machinery
- the explicit scalar text-option resolution already implemented

### 3. Keep raw scalar `@@` as convenience-only when no binding exists

If no explicit binding exists, raw scalar `@@` should remain a simple
local predicate and should not pretend to know index configuration.

That gives a clean contract:

- bound column: stable scalar BM25 predicate semantics
- unbound column: plain convenience predicate semantics

## Why This Is Better Than Guessing

The wrong approach would be to let raw `@@` inspect catalogs and guess
which index should control text options.

That would be unsafe because:

- the same column may have multiple `psql_bm25s` indexes
- different indexes may use different text reloptions
- planner shape could accidentally influence meaning
- behavior would become difficult to explain and debug

The project should avoid:

- silent index guessing
- planner-dependent query interpretation
- any fallback that chooses one of several candidate indexes implicitly

## Why This Direction Fits The Current Design

This plan builds on work that is already done:

- scalar `psql_bm25s_query(index_name, ...)` now resolves omitted text
  options from index reloptions
- scalar `psql_bm25s_match_query(...)` and
  `psql_bm25s_score_query(...)` already flow through that prepared-query
  path
- the strict path is already correct; only the short raw `@@` surface
  remains less ergonomic

So the remaining work is not a new scoring design. It is mainly:

- metadata and binding design
- planner or expression rewrite integration
- user-facing ergonomics

## Proposed Implementation Stages

### Stage 1: binding model

Decide where the explicit binding lives.

Candidates:

- relation metadata owned by the extension
- a helper table keyed by relation OID and attnum
- an index-level marker plus uniqueness validation

The first implementation should choose the simplest option with clear
validation rules.

### Stage 2: DDL / helper surface

Add explicit helpers such as:

- bind this scalar column to this `psql_bm25s` index
- inspect current bindings
- remove a binding

The binding must fail if:

- the index is not `psql_bm25s`
- the index is multicolumn fusion
- the source type is not scalar `text` or `varchar`
- another binding already exists for the same column

### Stage 3: scalar `@@` lowering

Teach the raw scalar `@@` path to use the binding when one exists.

The safest target behavior is:

- use the bound index to resolve prepared-query options
- reuse the already-correct prepared-query match path

### Stage 4: document the semantic split clearly

Document:

- bound scalar `@@`
- unbound scalar `@@`
- prepared-query path
- planner-independent strict usage

## Non-Goals

This short-term plan does not attempt to:

- guess a default index automatically
- support multiple competing defaults for one column
- change multicolumn fusion operator exposure
- redefine `<=>` fallback scoring semantics
- add a full analyzer registry

## Priority

This is a good short-term ergonomics improvement, but it is not a
correctness blocker. The strict scalar path is already available through
prepared-query helpers.

So the right priority is:

- useful next step
- not urgent
- worth doing only if we want raw scalar `@@` to feel first-class
