# psql_bm25s TODO

This file tracks the next feature-completion stages for `psql_bm25s`.

The goal is to make the extension more feature-complete than it is
today, without regressing the existing high-performance paths:

- `psql_bm25s_search_ids_result(...)`
- `psql_bm25s_search_tokens_result(...)`

Those two APIs remain the canonical exact BM25 retrieval interfaces.
New SQL/operator features must be built on top of that core, not by
replacing it with a slower architecture.

## Rules

1. Do not regress the current canonical performance paths.
2. Do not copy the `pg_bm25s` SPI-heavy retrieval design.
3. Keep BM25 semantics explicit:
   `_result(...)` remains the canonical exact BM25 API.
4. Add features in layers:
   parser/tokenizer first, query execution second, SQL surface third.
5. Every stage must end with tests, benchmark checks, and a commit.

## Stage 1: Query Foundation

Status: completed

Goal:

- add an internal query AST
- add a lightweight query parser
- keep this layer PostgreSQL-agnostic and unit-testable

Scope:

- terms
- required terms (`+term`)
- excluded terms (`-term`)
- prefix terms (`term*`)
- quoted phrases (`"exact phrase"`) as a parsed query form

Deliverables:

- query AST types
- query parser implementation
- AST cleanup helpers
- unit tests for parsing behavior

Performance gate:

- no change to existing benchmarked retrieval paths
- unit tests and integration tests must stay green

## Stage 2: Query Tokenization / Normalization

Status: completed (English stemming slice included)

Goal:

- add a reusable tokenizer / normalizer layer for raw query text
- do this without introducing query-time whole-table tokenization

Scope:

- configurable lowercasing / normalization
- stopword handling
- optional stemming
- conversion of parsed query text into token arrays / token ids

Design constraints:

- tokenize the query once
- keep indexed document representation as `text[]` / `int4[]`
- do not move retrieval into SQL joins or SPI

Deliverables:

- tokenizer config structures
- query normalization helpers
- unit tests

Performance gate:

- benchmark current `_result(...)` APIs before and after
- no meaningful regression on representative same-machine workloads

Current notes:

- the current reusable text layer now includes:
  - token normalization
  - raw text tokenization
  - SQL helpers:
    - `psql_bm25s_tokenize_text(...)`
    - `psql_bm25s_normalize_tokens(...)`
  - configurable raw-query variants:
    - `psql_bm25s_search_query_cfg(...)`
    - `psql_bm25s_search_query_result_cfg(...)`
  - configurable document-level helpers:
    - `psql_bm25s_match_query_tokens(...)`
    - `psql_bm25s_highlight_tokens_cfg(...)`
    - `psql_bm25s_snippet_tokens_cfg(...)`
- the current helper slice supports:
  - ASCII lowercasing
  - stopword filtering
  - optional English Porter stemming
  - optional Latin-script diacritic folding for broader multilingual
    normalization
- it still does not provide:
  - multilingual stemming
  - language-specific stemming selection outside the current English
    slice

## Stage 3: Canonical Raw-Query Search APIs

Status: completed

Goal:

- expose raw-query interfaces that still route into the canonical BM25
  engine

Scope:

- parse a raw query string
- tokenize / normalize it
- map it to token ids
- run canonical BM25 retrieval

Candidate APIs:

- `psql_bm25s_search_query_result(...)`
- `psql_bm25s_search_query(...)`

Deliverables:

- C execution path using the existing cached index core
- SQL bindings
- integration tests

Performance gate:

- compare raw-query API against current token-array APIs
- expected overhead must stay bounded to query parsing/tokenization only

Current notes:

- the first raw-query slice is implemented for `text[]` indexes through
  `psql_bm25s_search_query(...)` and
  `psql_bm25s_search_query_result(...)`
- current semantics are conservative:
  - exact token matching only
  - no implicit case folding or stemming by default

## Stage 4: Boolean Query Semantics

Status: completed

Goal:

- support required / excluded / optional query behavior in the canonical
  execution path

Scope:

- `must`
- `must_not`
- `should`
- prefix matching

Notes:

- this should stay index-aware and C-driven
- do not use a SQL fallback as the main execution engine

Deliverables:

- boolean query execution over the cached index
- correctness tests
- benchmark check on representative workloads

Current notes:

- supported raw-query clauses now include:
  - `term`
  - `+required`
  - `-excluded`
  - `prefix*`
  - precedence-aware boolean syntax:
    - `AND`
    - `OR`
    - `NOT`
    - parenthesized grouping
- backward-compatible whitespace and `+` / `-` syntax is still
  supported for the legacy convenience surface
- grouped boolean execution now stays on the C retrieval core and uses a
  bounded verification path when exact heap checks are required

## Stage 5: SQL Surface

Status: completed

Goal:

- expose the new query capabilities through PostgreSQL-native SQL
  interfaces

Scope:

- richer search functions
- `@@` operator semantics tied to index-aware execution
- possibly a stricter `<=>` surface for raw query text

Design constraints:

- document clearly when semantics are exact BM25
- do not let fallback operator behavior masquerade as canonical BM25

Deliverables:

- SQL definitions
- regression coverage
- planner/operator documentation

Performance gate:

- measure default plans and forced index plans
- keep `_result(...)` as the recommended throughput path

Current notes:

- an initial SQL predicate surface is now implemented for `text[]`:
  - `tokens @@ 'query text'`
- this `@@` operator is a per-document boolean match predicate, not a
  BM25 ranking operator
- it already supports phrase matching at the document level because that
  does not require global corpus statistics
- index-aware planner integration for standalone `@@` predicates is now
  implemented:
  - PostgreSQL can use `psql_bm25s` through plain index scans or bitmap
    index scans for `WHERE tokens @@ 'query text'`
- `@@` can also combine with native ordered BM25 scans for `text[]`:
  - `WHERE tokens @@ ... ORDER BY tokens <=> ARRAY[...] ASC LIMIT k`
    can execute through one `psql_bm25s` index scan
- a stricter raw-query `<=>` surface is still optional future work, not
  a blocker for the current SQL surface

## Stage 6: Highlight / Snippets

Status: completed (token-stream slice)

Goal:

- add highlighting without polluting the retrieval hot path

Scope:

- highlight only matched top-k rows
- query-aware snippets
- raw-query and token-query compatibility

Design constraints:

- highlighting must run after retrieval
- it must not become part of the main ranking loop

Deliverables:

- snippet/highlight helpers
- tests
- focused latency benchmark on highlight overhead

Current notes:

- implemented helpers operate on `text[]` token streams:
  - `psql_bm25s_highlight_tokens(...)`
  - `psql_bm25s_snippet_tokens(...)`
- they are post-retrieval helpers only and do not participate in BM25
  scoring
- phrase-aware highlighting is supported at the token-stream level
- current output is token-based rendering, not original raw-text
  fragment extraction

## Stage 7: Phrase Support Review

Status: completed (bounded verification slice)

Goal:

- decide whether exact phrase semantics need positional index support

Options:

- keep phrases parsed but unsupported for exact execution
- implement a slower bounded verification path for small top-k
- add positional storage in a later index-format revision

Decision rule:

- do not bolt on a globally slow phrase design just to match features

Current notes:

- exact phrase support is now implemented for
  `psql_bm25s_search_query(...)` and
  `psql_bm25s_search_query_result(...)` on `text[]` indexes
- the current design is a bounded verification path:
  - score candidate documents through the normal cached BM25 index
  - fetch candidate rows from the heap
  - verify exact phrase semantics against the indexed `text[]` column
- this keeps phrase support out of the non-phrase hot paths
- it is exact for returned hits, but it is not meant to be the new
  benchmark path for generic retrieval
- a future index-format revision can still add positional storage if we
  need faster phrase-heavy workloads

## Commit / Validation Discipline

For each stage:

1. implement the smallest useful slice
2. run unit tests
3. run `make installcheck`
4. run a focused performance check when query execution changes
5. commit before moving to the next stage

## Current Priority Order

1. future work: richer language-aware normalization beyond English
2. future work: richer raw-query language only if it stays on the
   existing C retrieval core
