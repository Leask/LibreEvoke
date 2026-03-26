# SQL Enhancement TODO

Date: 2026-03-26
Branch: `codex/sql-enhancements`

This file tracks the SQL enhancement work that follows from
[PARADEDB_SQL_COMPATIBILITY_REPORT.md](/Users/leask/Documents/II/psql_bm25s/PARADEDB_SQL_COMPATIBILITY_REPORT.md).

The branch goal is:

- improve SQL ergonomics
- align with the useful parts of ParadeDB's API design
- avoid drop-in compatibility as the primary objective
- preserve the current exact-performance path

## Core Rules

Every milestone on this branch should satisfy all of the following:

1. `_result(...)` remains the canonical exact BM25 contract
2. no new feature silently changes ranking semantics
3. no feature introduces row-by-row score evaluation on the normal fast
   path
4. no feature depends on planner rewriting to remain correct
5. every meaningful SQL-surface addition is benchmarked

## Phase 0: Ground Rules And Observability

Status: complete

Goals:

- document the compatibility target
- define what must remain canonical
- define the benchmark shapes that protect the current read path

Tasks:

- [x] finalize the compatibility report and design constraints
- [x] define benchmark cases for any new SQL wrapper:
  - canonical `_result(...)`
  - `@@`
  - `<=>`
  - combined filtered ranked scans
- [x] define a short checklist for rejecting compatibility surfaces that
  degrade into per-row scoring

Completed on this branch so far:

- [x] write the compatibility report and design constraints
- [x] define the canonical-path guardrails and explicit non-goals
- [x] document filtered/ranked validation gates
- [x] add the focused benchmark slice for field-aware helper overhead

## Phase 1: Safe SQL Wrapper Layer

Status: active

Goals:

- add more SQL-native search entry points
- keep execution on the current exact retrieval core

Candidate work:

- [x] add explicit wrapper functions for common ranked query shapes
- [x] add a limited prepared-query `@@@` predicate surface
- [x] make wrapper naming and semantics explicit in docs so users know
  which surfaces are canonical and which are convenience layers

Completed on this branch so far:

- [x] add concise prepared-query constructor aliases
- [x] add concise prepared-query execution aliases
- [x] add document-local prepared-query match and score helpers
- [x] add index-aware prepared-query `@@@` filtering
- [x] add `psql_bm25s_order_tokens(prepared_query)` for SQL-native
  `@@@` plus `<=>` composition
- [x] add direct `psql_bm25s_order_tokens(index_name, query_text, ...)`
  for one-step SQL ordering
- [x] add `psql_bm25s_ranked_query(...)` plus accessor helpers for
  common filtered/ranked SQL composition
- [x] add direct `psql_bm25s_match_query(text[], regclass, text, ...)`
  and `psql_bm25s_score_query(text[], regclass, text, ...)` wrappers
- [x] fix prepared-query wrappers so nullable option arguments like
  `stopwords` do not collapse the whole helper to `NULL`

Performance notes:

- wrapper functions are acceptable if they route directly into the same
  exact C retrieval implementation
- no wrapper should trigger row-local score reconstruction

## Phase 2: Prepared And Index-Bound Query Values

Status: active

Goals:

- make query construction more structured
- reduce repeated parsing work
- support richer SQL composition without planner ambiguity

Candidate work:

- [x] design a typed query value for raw-query search
- [x] bind prepared query values to an explicit index context
- [x] add SQL constructors for prepared query values
- [x] expose result-returning search functions that accept prepared
  query values directly
- [x] add compact raw-query overloads for `hits(...)`, `search(...)`,
  and `search_result(...)`
- [x] provide a low-risk bridge from prepared query values into the
  existing `<=>` ordering path

Performance notes:

- this phase should be net-neutral or slightly positive for repeated
  query execution
- benchmark repeated-query workloads before and after

## Phase 3: Score-Carrying Table-Returning APIs

Status: active

Goals:

- give SQL users direct access to:
  - document ID
  - score
  - top-k ordering
- avoid generic scalar score functions

Candidate work:

- [x] design score-carrying result relations around the canonical path
- [x] expose SQL helpers that return score-carrying hits
- [x] document why this is preferred over any future scalar score API

Performance notes:

- must use the current top-k retrieval path directly
- must not require re-scoring each row outside the retrieval executor

## Phase 4: Richer Filtered Ranked SQL Shapes

Status: complete

Goals:

- make "search + filter + sort + limit" easier to express
- improve observability of when the fast path is active

Candidate work:

- [x] broaden index-aware filtered ranked execution where practical
- [x] add clearer diagnostics or helper functions for fast-path
  eligibility
- [x] add plan-observability helpers for concrete EXPLAIN output
- [x] expand docs around filtered ranked SQL shapes

Performance notes:

- benchmark combined filter/rank workloads
- do not broaden SQL surface at the cost of losing index-aware plans

Completed on this branch so far:

- [x] add `psql_bm25s_ranked_query(...)` as a structured filter/rank
  bundle
- [x] add fast-path advice helpers for recommended SQL shapes
- [x] add plan/explain observability helpers for concrete queries
- [x] document the recommended filtered/ranked SQL forms and the
  anti-patterns that would weaken the exact fast path

## Phase 5: Limited Field-Aware Query Helpers

Status: complete

Goals:

- support common multi-field search workflows
- avoid premature full query-language emulation

Candidate work:

- [x] define a minimal field-aware query builder surface
- [x] evaluate helpers for weighted title/abstract/body search
- [x] add low-risk weighted result fusion for post-retrieval composition
- [x] keep field-aware logic explicit and structured

Performance notes:

- prefer helper-driven composition over a large compatibility parser
- benchmark multi-field search workloads against the current canonical
  approach

Completed on this branch so far:

- [x] add weighted query bundles for post-retrieval fusion
- [x] add field/index convenience helpers for shared query text
- [x] add explicit `psql_bm25s_field_query(...)` and
  `psql_bm25s_search_field_queries(...)` so field-aware logic is named
  and structured instead of relying on positional arrays alone
- [x] add a focused benchmark slice for field-aware helper equivalence
  and overhead

## Explicit Non-Goals

These are out of scope unless future evidence changes:

- [ ] full ParadeDB query-language compatibility
- [ ] generic scalar `score(id)` compatibility
- [ ] planner-only hidden rewrite semantics
- [ ] raw drop-in DDL compatibility for another extension
- [ ] changes that weaken the current `_result(...)` exact contract

## Review Gate Before Implementation

Before each phase moves from design to code:

- [x] define the exact SQL contract
- [x] define the fallback semantics
- [x] define the benchmark cases
- [x] define what would count as an unacceptable regression

Current branch read:

- the planned SQL-enhancement phases are complete
- the branch stayed within the explicit non-goals
- regression and focused benchmark validation exist for the added
  helper layers

## Current Recommended Order

1. safe SQL wrapper layer
2. prepared and index-bound query values
3. score-carrying table-returning APIs
4. richer filtered ranked SQL shapes
5. limited field-aware helpers

That order is intentional. It starts with the lowest-risk additions and
keeps performance-sensitive compatibility work late enough to be judged
against real benchmark evidence.
