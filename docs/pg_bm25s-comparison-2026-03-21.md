# psql_bm25s vs pg_bm25s

Date: 2026-03-21

Compared projects:

- `psql_bm25s`: `/Users/leask/Documents/II/psql_bm25s`
- `pg_bm25s`: `/Users/leask/Documents/II/pg_bm25s`

Upstream intent:

- both projects are PostgreSQL ports of `bm25s`
- both support the same five BM25 variants:
  `robertson`, `lucene`, `atire`, `bm25l`, `bm25+`

## Method

This comparison is based on:

- reading both codebases
- reading both SQL install scripts and READMEs
- checking build and test setup in both repos
- using the existing benchmark evidence already present in
  `psql_bm25s`
- attempting to build and test `pg_bm25s` on the same machine

Important fairness note:

- `psql_bm25s` already has working local benchmark infrastructure and
  published results in this repo
- `pg_bm25s` did not complete a successful build/install on this machine
  during this review, so the performance section for that project is
  partly inferred from architecture rather than measured end-to-end

## Executive Summary

`psql_bm25s` is the stronger implementation if the primary goal is a
faithful, high-performance BM25S port with PostgreSQL-native storage,
predictable replication semantics, and benchmarked retrieval
performance.

`pg_bm25s` is the broader SQL product today. It implements significantly
more end-user features on top of BM25:

- raw `text` indexing
- query syntax with required/excluded/prefix/phrase terms
- `@@` and `<=>` operators
- a real `amgettuple` path
- stemming and stopwords
- highlighting
- both native-AM and managed-index modes

The trade-off is that `pg_bm25s` pays for this breadth with a much
heavier SPI/SQL execution model and a less direct storage design. From a
systems perspective it is more feature-rich but less “native” in its hot
path than `psql_bm25s`.

## High-Level Comparison

| Area | `psql_bm25s` | `pg_bm25s` |
| --- | --- | --- |
| Core storage model | Serialized CSC payload stored inside the PostgreSQL index relation | Term/posting tables stored in ordinary heap tables (`pg_bm25s_indexes`, `pg_bm25s_terms`, `pg_bm25s_postings`) |
| Retrieval hot path | Pure C over in-memory deserialized BM25 state | SPI query over postings/terms tables plus SQL filtering |
| Upstream BM25S fidelity | High. Core retrieval layer stays close to upstream data layout and scoring flow | Medium-high for formulas, but overall system adds a lot of SQL-side behavior not present in upstream |
| Planner integration | Partial. Real AM exists, but search is currently function-driven | Broader. Supports `@@`, `<=>`, and `amgettuple` |
| Incremental maintenance | Conservative. `INSERT`/`UPDATE` mark stale and force refresh before search | Aggressive. Trigger/AM maintenance keeps serving approximate results and marks stale |
| Feature breadth | Narrower but cleaner | Much broader |
| Benchmark evidence | Strong and current in this repo | Weak on this machine because build/install did not complete |
| Storage inspectability | Lower; binary index payload | Higher; index tables are SQL-visible |

## Design Comparison

### 1. Storage architecture

`psql_bm25s` stores its search state as a serialized binary BM25 index in
the index relation itself. That makes it look like a true PostgreSQL
index implementation:

- one metadata page
- a `doc_id -> ctid` mapping
- a binary BM25 payload

Advantages:

- close to the mental model of a real index AM
- WAL / crash / physical replication behavior follows ordinary index
  storage
- no separate catalog-sized posting tables in user-visible SQL space
- retrieval can stay in C with dense or sparse in-memory structures

Disadvantages:

- payload is opaque to SQL
- harder to inspect manually
- incremental per-row maintenance is much harder

`pg_bm25s` stores all core index data in heap tables. This is the
opposite trade-off:

- easier to inspect
- easier to express operations in SQL
- easier to prototype query features

But it also means:

- index data lives outside the index relation
- the index AM is a wrapper over auxiliary tables, not the real storage
  owner
- search and maintenance pay SQL/SPI overhead repeatedly

For a long-term PostgreSQL-native port, `psql_bm25s` is the cleaner base.
For feature prototyping and SQL introspection, `pg_bm25s` is more
convenient.

### 2. Query execution model

`psql_bm25s` computes scores directly in C from a cached deserialized
index. The current performance work in this repo already removed:

- per-query payload reload
- per-query full deserialization
- dense full-doc top-k work for the common sparse path

The remaining hot costs are now mostly PostgreSQL-side:

- relation open/close
- array deconstruction
- visibility checks
- tuple/record materialization

`pg_bm25s` does much more work in SPI and SQL:

- fetch index metadata through SPI
- parse query text
- expand prefixes via SQL against the terms table
- run a SQL aggregation over the postings table
- use `EXISTS` against the source heap table to filter dead rows
- re-read and re-tokenize documents to verify phrases

That is flexible, but it is also much heavier. It is especially notable
that the AM path in `pg_bm25s` is still a thin wrapper: `amgettuple`
opens a SPI cursor on `SELECT row_ctid, score FROM bm25s_search($1, $2,
2147483647)`. In other words, the native AM does not appear to push true
top-k retrieval into a dedicated lower-level search engine. It delegates
back to the SQL search function.

This is one of the biggest architectural differences between the two
projects.

### 3. Maintenance model

`psql_bm25s` is deliberately conservative:

- `INSERT` / `UPDATE` mark the index stale
- search rejects stale indexes
- exact rebuild happens through refresh / reindex
- deletes are filtered at query time for correctness, but exact corpus
  statistics after deletes still require rebuild

This is operationally strict, but easy to reason about.

`pg_bm25s` is much more ambitious:

- triggers or `aminsert` try to maintain terms/postings incrementally
- affected postings are rescaled by new IDF ratios
- dead postings can be vacuumed out and terms rescored
- the index remains queryable while marked `stale = true`

Advantages:

- better availability under write traffic
- more “database-like” continuous maintenance story

Disadvantages:

- scores become approximate between exact rebuilds
- correctness is more nuanced
- more moving parts across triggers, SPI updates, and cleanup functions

If the requirement is exact BM25S behavior with clear failure modes,
`psql_bm25s` is preferable. If the requirement is continuous
best-effort search under writes, `pg_bm25s` is ahead.

### 4. Text and query UX

This is the area where `pg_bm25s` is clearly ahead today.

`pg_bm25s` includes:

- ICU tokenizer
- stopword lists
- Porter stemming
- mini query language
- prefix search
- phrase search
- excluded terms
- highlighting
- `@@` boolean filtering
- `<=>` ranking operator

`psql_bm25s` currently focuses on token-array retrieval and benchmarkable
BM25 behavior. It supports:

- `text[]` and `int4[]` indexing
- direct top-k APIs
- search by token arrays or id arrays
- standalone binary index values

So the trade-off is straightforward:

- `pg_bm25s` is more user-facing
- `psql_bm25s` is more retrieval-engine-facing

## Performance Comparison

### `psql_bm25s`

This repo has real benchmark evidence already:

- full official BEIR 15-dataset sweep
- all 15 datasets above the official upstream BM25S single-threaded
  reference
- latest `scifact` spot-check median on current `HEAD`: `2747.97 QPS`

This is strong evidence that the current implementation is already
performance-credible.

### `pg_bm25s`

I was not able to complete an apples-to-apples benchmark on this machine
because:

1. the default build failed at link time with:
   `ld: library 'icui18n' not found`
2. the default `installcheck` target assumed database `adamdev`, which
   does not exist here
3. rerunning `installcheck` against `contrib_regression` still failed
   because the extension had not been installed, which is downstream of
   the failed build

So I cannot honestly claim measured QPS for `pg_bm25s` from this review.

### Likely performance implications from architecture

Even without a successful benchmark, the code strongly suggests that
`pg_bm25s` will usually be slower than `psql_bm25s` on the core top-k
retrieval path for medium/large corpora:

1. Search is driven through SPI and SQL joins over heap tables, not over a
   preloaded CSC payload in C.
2. Phrase verification re-reads and re-tokenizes source rows.
3. Dead-row filtering is expressed as SQL `EXISTS` against the source
   table.
4. The AM path still routes through `bm25s_search(...)`, so it does not
   appear to have a dedicated low-level top-k executor.
5. The table-backed postings layout is much less cache-friendly than a
   compact in-memory sparse matrix representation.

That said, `pg_bm25s` may still perform adequately on:

- smaller corpora
- workloads dominated by SQL convenience rather than QPS
- use cases where operator integration is more important than raw search
  throughput

## Build, Test, and Maturity

### `psql_bm25s`

Current repo status is strong:

- local unit tests pass
- local `installcheck` passes
- local benchmarks and reports exist
- Linux smoke testing was already done in this repo

### `pg_bm25s`

What I observed on this machine:

- source files and regression suite are extensive
- test coverage breadth is better than `psql_bm25s` in terms of feature
  count
- default build/test ergonomics are weaker

Specific issues:

- default `PG_CONFIG` in the Makefile is Linux-specific
- default test database is `adamdev`, not a standard regression DB
- default build failed to find ICU link libraries here
- once build failed, the regression suite naturally failed because the
  extension was unavailable

So `pg_bm25s` looks broad in scope, but less polished in build/test
portability right now.

## Strengths and Weaknesses

### `psql_bm25s`

Strengths:

- closest to a true BM25S engine port
- strongest current performance evidence
- native storage design is cleaner
- replication and durability story is simpler
- search hot path is mostly C, not SPI
- benchmark and Linux validation are already in place

Weaknesses:

- feature surface is still narrow
- query UX is not yet comparable to a full-text product
- no operator/planner integration yet
- stale-on-write model is conservative and can be operationally awkward

### `pg_bm25s`

Strengths:

- better end-user SQL experience today
- richer query semantics
- more mature tokenizer/highlighter layer
- operator integration exists
- supports approximate incremental maintenance
- SQL-visible index internals are easy to inspect

Weaknesses:

- architecture is heavier and less likely to match `bm25s` peak retrieval
  efficiency
- AM integration is thinner than the README impression suggests
- table-backed storage is less elegant for a true native index
- build/test portability is currently weaker
- correctness and performance semantics are more nuanced because of
  approximate maintenance

## Recommendation

If the goal is:

### A high-performance, upstream-faithful PostgreSQL BM25S port

Use `psql_bm25s` as the main line.

### A more productized SQL UX for raw-text search

`pg_bm25s` has several ideas worth borrowing:

- ICU tokenizer and stopword/stemming configuration
- query parser with required/excluded/prefix/phrase terms
- highlight/snippet support
- operator surface (`@@`, `<=>`)

### What should not be copied directly

I would not recommend copying these `pg_bm25s` choices into
`psql_bm25s` unchanged:

- storing primary search state in heap catalog tables instead of the
  index relation
- routing the hot query path through SPI/SQL aggregation
- relying on approximate score maintenance as the default exactness model

## Best Hybrid Direction

The most promising combined direction is:

1. keep `psql_bm25s` as the storage and scoring core
2. keep the binary CSC/index-relation design
3. add a higher-level text layer inspired by `pg_bm25s`
4. add planner/operator integration on top of the existing fast core,
   rather than rebuilding search around SQL-side postings tables

That would preserve the strongest part of `psql_bm25s` — the retrieval
engine and performance profile — while importing the best user-facing
ideas from `pg_bm25s`.

## Bottom Line

`pg_bm25s` is broader.

`psql_bm25s` is deeper.

If I had to choose one codebase as the primary long-term foundation for a
serious PostgreSQL BM25S port, I would choose `psql_bm25s` and treat
`pg_bm25s` mainly as a source of feature ideas rather than as the better
core architecture.
